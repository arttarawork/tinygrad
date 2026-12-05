"""Q4.6b: the tail of a qwen4exp PREFILL chunk --
(1) Q8_0 on the int8 IMMA gemm (NV_IMMA_Q8_0) for the Linears qwen4exp marks, and the HC mixer's down projection as one launch over the
    whole merged weight (NV_HC_DOWN_ONE, rows clamped past the weight);
(2) the routed experts' counting sort as one NV kernel (NV_EXPERT_ORDER) and sub-warp rows for the 16-group ffn_down (NV_EXPERT_SUBWARP);
(3) the QSA prefill selection as qsa_score_nv over token tiles + qsa_bitmap_nv (NV_QSA_PREFILL_SELECT);
CPU / NULL / PYTHON emulator only: the NV gates are mocked open, nothing touches a device. Each lever is checked against its switch-off
graph or a numpy oracle, and every new kernel binds all of its parameters in order (the jit graph binds by position)."""
import contextlib, functools, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, UOp, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.llm.kernels import nv_gemm, nv_quant, nv_qsa
from tinygrad.llm.kernels.amd import Q8_0, Q6_K
from test.unit.test_llm_nv_gemm import _quantized_linear, _kernels, _emulated_lane_reduce
from test.unit.test_qwen4_prefill_glue import _globals, _prefill_gates_open, _census

def _q8_0_blocks(rng, out_features:int, groups:int) -> np.ndarray:
  blocks = rng.integers(0, 256, (out_features, groups, 34), dtype=np.uint8)
  blocks[..., :2] = rng.uniform(-0.05, 0.05, (out_features, groups, 1)).astype(np.float16).view(np.uint8)
  return blocks

def _q8_acts(rng, tokens:int, in_features:int) -> tuple[np.ndarray, np.ndarray]:
  x = rng.standard_normal((tokens, in_features // 32, 32)).astype(np.float32)
  xd = np.maximum(np.abs(x).max(-1) / np.float32(127), np.float32(1e-8)).astype(np.float32)
  return np.clip(np.rint(x / xd[..., None]), -127, 127).astype(np.int8).view(np.uint32), xd

def _np_q8_0_reference(blocks:np.ndarray, xq:np.ndarray, xd:np.ndarray, out_features:int) -> np.ndarray:
  """the kernel's math: int32 dot per (token, output, group), then acc = fma(float(c) * d, xd, acc) group by group (one rounding after
  the add: the card's FFMA, the emulator's MULACC); outputs past the weight's rows repeat its last row"""
  rows = np.minimum(np.arange(out_features), blocks.shape[0] - 1)
  b = blocks[rows]
  q, d = b[..., 2:].view(np.int8).astype(np.int64), b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
  c = np.einsum("tgk,ogk->tog", xq.view(np.int8).astype(np.int64), q).astype(np.float32)
  acc = np.zeros(c.shape[:2], np.float32)
  for grp in range(c.shape[2]): acc = ((c[:, :, grp] * d[None, :, grp]).astype(np.float64) * xd[:, None, grp] + acc).astype(np.float32)
  return acc

def _q8_0_sink(tokens:int, out_features:int, in_features:int, rows:int=0, splitk:int=1, token_tile:int=16, warps:int=3, out_tiles:int=1,
               stage:int=4, toks:bool=False) -> UOp:
  groups = in_features // 32
  n = rows or out_features
  srcs = [UOp.placeholder((splitk, tokens, out_features) if splitk > 1 else (tokens, out_features), dtypes.float32, slot=0),
          UOp.placeholder((n * groups * 17,), dtypes.uint16, slot=1), UOp.placeholder((tokens, groups, 8), dtypes.uint32, slot=2),
          UOp.placeholder((tokens, groups), dtypes.float32, slot=3)]
  tk = None
  if toks:
    from tinygrad.llm.kernels.amd import kernel_var
    tk = kernel_var(UOp.variable("toks", 1, tokens))
    srcs.append(UOp.placeholder_like(Tensor(UOp.variable("toks", 1, tokens).bind(5)).uop, slot=4))
  return nv_gemm._linear_imma_nv.__wrapped__(*srcs, ggml_type=Q8_0, out_features=out_features, in_features=in_features, token_tile=token_tile,
                                             warps=warps, out_tiles=out_tiles, stage=stage, minblocks=3, splitk=splitk, toks=tk, rows=rows)

class TestQ8_0Imma(unittest.TestCase):
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_kernel_on_emulator(self):
    """the kernel executed lane by lane on the PYTHON emulator (its m16n8k32 model is the PTX ISA's), bit-exact vs numpy: the default
    geometry, the mixer's 3-warp / 1-tile grid with clamped rows (rows 260 of a 264 grid: 34 -> 36 outputs here), split-K partials"""
    for tokens, out_f, rows, in_f, tt, warps, ot, stage, splitk in ((32, 64, 0, 128, 16, 2, 2, 4, 1), (32, 24, 22, 256, 16, 3, 1, 4, 1),
                                                                   (32, 16, 0, 256, 32, 1, 2, 2, 2), (16, 24, 20, 128, 16, 3, 1, 1, 4)):
      with self.subTest(out=out_f, rows=rows, splitk=splitk):
        rng = np.random.default_rng(out_f + rows)
        blocks, (xq, xd) = _q8_0_blocks(rng, rows or out_f, in_f // 32), _q8_acts(rng, tokens, in_f)
        fxn = functools.partial(nv_gemm._linear_imma_nv.__wrapped__, ggml_type=Q8_0, out_features=out_f, in_features=in_f, token_tile=tt,
                                warps=warps, out_tiles=ot, stage=stage, splitk=splitk, rows=rows)
        out = Tensor.empty(*((splitk,) if splitk > 1 else ()), tokens, out_f, dtype=dtypes.float32, device="PYTHON")
        srcs = [Tensor(a, device="PYTHON") for a in (blocks.reshape(-1).view(np.uint16), xq, xd)]
        res = out.custom_kernel(*srcs, fxn=fxn)[0].numpy()
        if splitk == 1: np.testing.assert_array_equal(res, _np_q8_0_reference(blocks, xq, xd, out_f))
        else:
          g = in_f // 32 // splitk
          for k in range(splitk):
            np.testing.assert_array_equal(res[k], _np_q8_0_reference(blocks[:, k*g:(k+1)*g], xq[:, k*g:(k+1)*g], xd[:, k*g:(k+1)*g], out_f))

  def test_renders_and_binds_every_parameter(self):
    """qwen4exp's Q8_0 shapes at 128 tokens (attn_q 8192, k/v 512, attn_output / ssm_out 2048 x 4096, shared experts, the merged mixer
    down 264 x 8192 with rows 260) and the symbolic toks parameter: every parameter rendered, in order"""
    from test.unit.test_llm_nv_scan import _render_cuda
    for out_f, in_f, rows, warps, ot, splitk in ((8192, 2048, 0, 4, 2, 1), (512, 2048, 0, 4, 2, 8), (2048, 4096, 0, 4, 2, 8),
                                                (2048, 512, 0, 4, 2, 4), (264, 8192, 260, 3, 1, 8), (256, 8192, 0, 4, 2, 8)):
      for toks in (False, True):
        with self.subTest(out=out_f, inp=in_f, toks=toks):
          sink = _q8_0_sink(128, out_f, in_f, rows, splitk, 16 if rows else 64, warps, ot, toks=toks)
          self.assertEqual(_globals(sink), tuple(range(4)))
          src = _render_cuda(sink)
          self.assertIn("linear_q8_0_imma_nv", src)
          self.assertIn("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", src)
          if rows: self.assertIn(f"-{rows}", src)  # the clamp, as min(n, rows-1) renders: ~max(~n, -rows)

  def _lin(self, out_f:int=256, in_f:int=256, mark:bool=True):
    lin = _quantized_linear(Q8_0, out_f, in_f)
    lin.imma_q8_0 = mark
    return lin

  def test_dispatch(self):
    """a marked Q8_0 Linear takes q8_quantize + the IMMA kernel; unmarked (every other model's Q8_0) or NV_IMMA_Q8_0=0 keeps the fp16
    WMMA kernel -- the very UOp it built before"""
    from test.unit.test_llm_nv_gemm import _sink
    x = Tensor.empty(1, 64, 256, dtype=dtypes.float32)
    with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True):
      on = _kernels(nv_gemm.nv_wmma_linear(self._lin(), x))
      self.assertEqual(set(on), {"q8_quantize_nv", "linear_q8_0_imma_nv"})
      self.assertEqual(sum(u.op is Ops.PARAM for u in on["q8_quantize_nv"].toposort()), 3)  # no group sums
      for lin, ctx in ((self._lin(mark=False), {}), (self._lin(), {"NV_IMMA_Q8_0": 0}), (self._lin(), {"NV_IMMA": 0})):
        with self.subTest(marked=lin.imma_q8_0, **ctx), Context(**ctx):
          k = _kernels(nv_gemm.nv_wmma_linear(lin, x))
          self.assertEqual(set(k), {"linear_q8_0_wmma_nv"})
          self.assertIs(k["linear_q8_0_wmma_nv"], _sink(Q8_0, 64, 256, 256))

  def test_geometry(self):
    """Q8_0's grid: the knob tile where it divides, else the largest warps/tiles pair that does (33 n-tiles: 3 warps x 1); the caller's
    token tile; split-K auto by default (NV_IMMA_Q8_0_SPLITK), the knob forcing it; other formats keep NV_IMMA_SPLITK"""
    lin = self._lin(260, 8192)
    g = nv_gemm._imma_geometry(lin, 128, 16, 264)
    assert g is not None
    self.assertEqual((g["warps"], g["out_tiles"], g["token_tile"], g["stage"], g["splitk"]), (3, 1, 16, 4, 8))
    g = nv_gemm._imma_geometry(self._lin(512, 2048), 128)
    assert g is not None
    self.assertEqual((g["warps"], g["out_tiles"], g["token_tile"], g["splitk"]), (4, 2, 64, 8))  # 16 blocks -> 8 splits of 2 steps
    with Context(NV_IMMA_Q8_0_SPLITK=1):
      self.assertEqual(cast_dict(nv_gemm._imma_geometry(self._lin(512, 2048), 128))["splitk"], 1)
    self.assertEqual(cast_dict(nv_gemm._imma_geometry(_quantized_linear(nv_gemm.Q4_0, 512, 2048), 128))["splitk"], 1)  # NV_IMMA_SPLITK=1
    self.assertIsNone(nv_gemm._imma_geometry(self._lin(mark=False), 128))

  def test_pad_rows(self):
    """pad_rows: the grid rounded up to 8 outputs over the layer's rows; None where the IMMA kernel would not run"""
    x = Tensor.empty(1, 64, 256, dtype=dtypes.float32)
    with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True):
      out = nv_gemm.nv_wmma_linear(self._lin(260, 256), x, 16, pad_rows=True)
      assert out is not None
      self.assertEqual(out.shape, (1, 64, 264))
      k = _kernels(out)["linear_q8_0_imma_nv"]
      self.assertEqual(next(u._shape for u in k.toposort() if u.op is Ops.PARAM and u.arg.slot == 1), (260 * 8 * 17,))
      self.assertIsNone(nv_gemm.nv_wmma_linear(self._lin(260, 256, mark=False), x, 16, pad_rows=True))
      with Context(NV_IMMA_Q8_0=0): self.assertIsNone(nv_gemm.nv_wmma_linear(self._lin(260, 256), x, 16, pad_rows=True))

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_linear_end_to_end_on_emulator(self):
    """Linear.set_quantized's real views -> nv_wmma_linear -> q8_quantize + the IMMA kernel, executed on the PYTHON emulator: bit-exact vs
    numpy fed the quantizer's own output, close to the fp32 matmul of the dequantized weight (q8 activations are the only approximation);
    a symbolic chunk with pad_rows (rows 20 of a 24 grid)"""
    from tinygrad import nn
    from tinygrad.llm.gguf import ggml_data_to_tensor
    from tinygrad.llm.kernels.amd import Linear
    tokens, in_f = 32, 128
    for out_f, sym in ((64, 0), (20, 27)):
      with self.subTest(out=out_f, sym=sym):
        rng = np.random.default_rng(out_f)
        blocks = _q8_0_blocks(rng, out_f, in_f // 32)
        raw = Tensor(np.pad(blocks.reshape(-1), (4, 0)), device="PYTHON").contiguous().realize()[4:]
        lin = Linear(in_f, out_f, bias=False)
        decoded = ggml_data_to_tensor(raw, out_f * in_f, Q8_0).reshape(out_f, in_f)
        nn.state.load_state_dict(lin, {"weight": decoded}, verbose=False, realize=False)
        lin.set_quantized(lin.weight)
        lin.imma_q8_0 = True
        x_np = rng.standard_normal((1, tokens, in_f)).astype(np.float32)
        x = Tensor(x_np, device="PYTHON")
        if sym: x = x[:, :UOp.variable("toks", 1, tokens).bind(sym)]
        with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda device: True), mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), \
             mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__), Context(NV_IMMA_WARPS=2):
          out = nv_gemm.nv_wmma_linear(lin, x, 16, pad_rows=bool(sym))
          assert out is not None
          self.assertIn("linear_q8_0_imma_nv", _kernels(out))
          xq, xd = (t.numpy() for t in nv_quant.q8_quantize(x.pad_to(x.max_shape) if sym else x, tokens, in_f))
          res = (out.pad_to(out.max_shape) if sym else out).numpy()[0]
        n = sym or tokens
        want = _np_q8_0_reference(blocks, xq, xd, res.shape[-1])
        splits = res.shape[-1] != out_f or n != tokens  # split-K auto: the generic reduce adds the partials (not bit-exact to one pass)
        if splits: np.testing.assert_allclose(res[:n], want[:n], rtol=1e-5, atol=1e-5)
        else: np.testing.assert_array_equal(res, want)
        ref = x_np[0] @ decoded.numpy().T
        np.testing.assert_allclose(res[:n, :out_f], ref[:n], rtol=0, atol=0.06 * np.abs(ref).mean())
        if sym: np.testing.assert_array_equal(res[:n, out_f:], np.repeat(res[:n, out_f - 1:out_f], res.shape[-1] - out_f, 1))

def cast_dict(d:dict|None) -> dict:
  assert d is not None
  return d

class TestHCMixerDownOne(unittest.TestCase):
  DIM, HC, RANK = 128, 4, 32
  def _mixer(self, inject:bool=True):
    from test.unit.test_qwen4_prefill_glue import TestHCMixerPrefill
    t = TestHCMixerPrefill()
    t.DIM, t.HC, t.RANK = self.DIM, self.HC, self.RANK
    return t._mixer(inject)

  def test_prepared(self):
    m = self._mixer()
    assert m.nv_down_all is not None and m.nv_down_rows is not None
    self.assertEqual((m.nv_down_all.ggml_type, m.nv_down_all.out_features), (Q8_0, self.RANK + self.HC))
    self.assertTrue(m.nv_down_all.imma_q8_0)
    self.assertFalse(m.nv_down_rows[0].imma_q8_0)  # NV_HC_DOWN_ONE=0 = the Q4.5b slices on the fp16 kernel
    np.testing.assert_array_equal(m.nv_down_all.dequant_weight.numpy(), m.down.weight.numpy())

  def test_routing(self):
    """one IMMA launch for the down projection (+ its q8 quantize) instead of two fp16 gemms; NV_HC_DOWN_ONE=0 / NV_IMMA_Q8_0=0 = the two
    row slices on the fp16 kernel; the final mixer (no inject rows) too"""
    for inject in (True, False):
      m = self._mixer(inject)
      def names(**ctx) -> list[str]:
        with _prefill_gates_open(), Context(**ctx):
          mixed, inj = m(Tensor.empty(1, 32, self.HC * self.DIM))
          return _census(mixed.contiguous() + (inj.sum() if inj is not None else 0))
      with self.subTest(inject=inject):
        on = names()
        self.assertEqual(on.count("linear_q8_0_imma_nv"), 1, on)
        self.assertEqual(on.count("linear_q8_0_wmma_nv"), 1, on)  # the up projection (the test's weights are Q8_0; the card's are Q6_K)
        for ctx in ({"NV_HC_DOWN_ONE": 0}, {"NV_IMMA_Q8_0": 0}):
          off = names(**ctx)
          self.assertEqual(off.count("linear_q8_0_imma_nv"), 0, off)
          self.assertEqual(off.count("linear_q8_0_wmma_nv"), 3 if inject else 2, off)

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_matches_two_slices_on_emulator(self):
    """the one-launch mixer (q8 activations, IMMA) and the two-slice form (fp16 kernel) both against the fp32 graph (NV_HC_PREFILL=0, the
    generic matmul off the gate): within the activation rounding of each, never a wiring slip (O(100 %)); the inject logits too"""
    m = self._mixer()
    res = Tensor(np.random.default_rng(4).standard_normal((1, 32, self.HC * self.DIM)).astype(np.float32), device="PYTHON")
    from tinygrad import nn
    for p in nn.state.get_parameters(m): p.replace(p.to("PYTHON")).realize()
    # the prepared views point at the CPU buffers: rebuild them on PYTHON
    with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
    with Context(NV_HC_PREFILL=0): ref, ref_inj = (t.numpy() for t in m(res))
    with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True), mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), \
         mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__), \
         mock.patch.object(nv_gemm, "WMMA_ARG", ((8, 16, 16), 'CUDA', 32)), \
         mock.patch.object(nv_gemm, "_wmma_kernel", nv_gemm._wmma_kernel.__wrapped__), \
         mock.patch.object(nv_gemm, "_linear_imma_nv", nv_gemm._linear_imma_nv.__wrapped__), Context(NV_IMMA_WARPS=2):
      got, got_inj = (t.numpy() for t in m(res))
      with Context(NV_HC_DOWN_ONE=0): two, two_inj = (t.numpy() for t in m(res))
    for name, (a, b) in {"one": (got, got_inj), "two slices": (two, two_inj)}.items():
      with self.subTest(name):
        self.assertFalse(np.array_equal(a, ref))  # the kernels ran
        np.testing.assert_allclose(a, ref, rtol=0, atol=0.05 * np.abs(ref).max())
        np.testing.assert_allclose(b, ref_inj, rtol=0, atol=0.05 * np.abs(ref_inj).max())
    self.assertLess(np.abs(got - ref).mean(), 0.01 * np.abs(ref).mean())

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestExpertOrderKernel(unittest.TestCase):
  def test_matches_stable_argsort_on_emulator(self):
    """expert_order_nv executed on the PYTHON emulator == numpy's stable argsort and searchsorted: random, one expert, two experts, every
    slot padding, several slots per thread (S > 256), a block narrower than S"""
    from test.unit.test_qwen4_prefill_experts import _sels
    rng = np.random.default_rng(0)
    E = 6
    for S, pad in ((16, 0), (128, 0), (37, 91), (300, 212), (0, 32)):
      for name, sel in _sels(rng, E, S, pad).items():
        with self.subTest(S=S, pad=pad, sel=name), mock.patch.object(nv_quant, "_expert_order_kernel", nv_quant._expert_order_kernel.__wrapped__):
          order, start = (t.numpy() for t in nv_quant.expert_order_nv(Tensor(sel, device="PYTHON"), E))
          np.testing.assert_array_equal(order, np.argsort(sel, kind="stable"))
          np.testing.assert_array_equal(start, np.searchsorted(np.sort(sel), np.arange(E + 1)))

class TestExpertOrderRender(unittest.TestCase):
  def test_renders_and_binds_every_parameter(self):
    """the card geometry (1024 slots of 256 experts at a 128-token chunk, 256 at 32): every parameter, one block, the staged row"""
    from test.unit.test_llm_nv_scan import _render_cuda
    for S in (1024, 256):
      ph = [UOp.placeholder((S,), dtypes.int32, slot=0), UOp.placeholder((257,), dtypes.int32, slot=1), UOp.placeholder((S,), dtypes.int32, slot=2)]
      sink = nv_quant._expert_order_kernel.__wrapped__(*ph, experts=256, threads=256)
      with self.subTest(S=S):
        self.assertEqual(_globals(sink), (0, 1, 2))
        src = _render_cuda(sink)
        self.assertIn("expert_order_nv", src)
        self.assertRegex(src, rf"__shared__ __align__\(16\) int buf\d+\[{S}\];")
        self.assertEqual(src.count("__syncthreads();"), 1)
        self.assertNotIn("blockIdx", src)

  def test_routing(self):
    """the MoE prefill branch takes the kernel; NV_EXPERT_ORDER=0 = the three generic reduces"""
    from test.unit.test_qwen4_prefill_experts import TestPrefillBranch
    t = TestPrefillBranch()
    on, off = t._names(t._block(), UOp.variable("toks", 1, 128).bind(77)), t._names(t._block(), UOp.variable("toks", 1, 128).bind(77),
                                                                                       NV_EXPERT_ORDER=0)
    self.assertEqual(on.count("expert_order_nv"), 1)
    self.assertNotIn("expert_order_nv", off)
    self.assertLess(len(on), len(off), (on, off))  # 3 generic reduces -> the sel copy + 1 kernel

class TestSubwarpRows(unittest.TestCase):
  """the grouped expert gemm with sub-warp rows (16 groups: two rows per warp) == the decode expert gemv up to fp32 rounding (the Q4.5a
  kernel is bit-exact: its first butterfly step adds zeros; here the first add is real and contracts into the dot's FMA)"""
  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_equals_decode_gemv_on_emulator(self):
    from test.unit.test_qwen4_prefill_experts import TestGroupedKernel
    from tinygrad.llm.kernels.amd import Q4_K, IQ4_XS
    t, rng = TestGroupedKernel(), np.random.default_rng(3)
    close = functools.partial(np.testing.assert_allclose, rtol=1e-5, atol=1e-3)
    for ggml_type in (Q4_K, IQ4_XS):
      with mock.patch.object(nv_quant, "_grouped_expert_kernel", functools.partial(nv_quant._grouped_expert_kernel, subwarp=1)), \
           mock.patch("test.unit.test_qwen4_prefill_experts.np.testing.assert_array_equal", close):
        t._run(ggml_type, E=3, O=32, I=512, S=6, pad=2, act_div=1, rng=rng)  # the down shape: 16 groups, one 16-lane row per half-warp

  def _sink(self, subwarp:int, I:int=512) -> UOp:
    from test.unit.test_qwen4_prefill_experts import TestRenders
    from tinygrad.llm.kernels.amd import Q4_K
    r = TestRenders()
    with mock.patch.object(nv_quant, "_grouped_expert_kernel", functools.partial(nv_quant._grouped_expert_kernel, subwarp=subwarp)):
      return r._sink(Q4_K, 2048, I, 1024)

  def test_renders_and_binds_every_parameter(self):
    """the card's ffn_down (Q4_K, 2048 x 512): half the grid, the 16-lane butterfly, every parameter; a 32-group matrix is unchanged"""
    from test.unit.test_llm_nv_scan import _render_cuda
    on, off = _render_cuda(self._sink(1)), _render_cuda(self._sink(0))
    self.assertEqual(_globals(self._sink(1)), tuple(range(6)))
    self.assertNotIn(", 16)", on)
    self.assertIn(", 16)", off)
    self.assertIn("int lidx0 = threadIdx.x; /* 32 */", on)
    self.assertEqual(_render_cuda(self._sink(1, 2048)), _render_cuda(self._sink(0, 2048)))

def _np_bitmap(scores:np.ndarray, sp:int, pool:int, n_top:int, n_words:int) -> np.ndarray:
  """update_and_bitmap's words: bit j%32 of word j//32 = pool j in the exact top-n_top of the visible pools (ties: lowest index) or j >= n_vis"""
  T = scores.shape[0]
  keep = np.zeros((T, n_words * 32), bool)
  for t in range(T):
    nv = (sp + t + 1) // pool
    bits = scores[t, :nv].view(np.int32)
    keep[t, sorted(range(nv), key=lambda j: (-int(bits[j]), j))[:n_top]] = True
    keep[t, nv:] = True
  return (keep.reshape(T, n_words, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)

@contextlib.contextmanager
def _qsa_emulated(warps:int):
  from test.unit.test_llm_nv_qsa import emulated
  with emulated(warps), mock.patch.object(nv_qsa, "_qsa_bitmap_kernel", functools.cache(nv_qsa._qsa_bitmap_kernel.__wrapped__)): yield

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestQSABitmapOnEmulator(unittest.TestCase):
  def _run(self, T:int, sp:int, n_top:int, NP:int=256, n_words:int=8, H:int=2, Dk:int=8, pool:int=4, warps:int=1, keys:str="random",
           sym:int=0, seed:int=0):
    from test.unit.test_llm_nv_qsa import np_scores
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((T, H, Dk)).astype(np.float32) * (0 if keys == "zero_q" else 1)
    kp = rng.standard_normal((NP * pool, Dk)).astype(np.float32)
    if keys == "dup": kp[pool - 1::pool] = rng.standard_normal((3, Dk)).astype(np.float32)[rng.integers(0, 3, NP)]
    n = sym or T
    with _qsa_emulated(warps):
      start = UOp.variable("start_pos", 0, NP * pool - 2 * T).bind(sp)
      qt = Tensor(q, device="PYTHON")
      if sym: qt = qt[:UOp.variable("toks", 1, T).bind(sym)]
      words = nv_qsa.qsa_bitmap(qt, Tensor(kp, device="PYTHON"), start, pool, n_top, n_words * 32 * pool)
      names = {u.arg.name for u in words.uop.toposort() if u.op is Ops.SINK and hasattr(u.arg, "name")}
      self.assertEqual(names, {"qsa_score_nv", "qsa_bitmap_nv"})
      got = (words.pad_to(words.max_shape) if sym else words).numpy()[:n]
    np.testing.assert_array_equal(got, _np_bitmap(np_scores(q[:n], kp, pool), sp, pool, n_top, n_words))

  def test_sparse(self): self._run(12, 500, 16)                       # 125-128 visible pools, top 16, one tile + a partial
  def test_below_budget(self): self._run(8, 40, 64)                   # every visible pool kept
  def test_ties(self):
    self._run(8, 500, 16, keys="dup", seed=3)
    self._run(4, 300, 16, keys="zero_q")
  def test_multi_step_sweep_and_ones(self): self._run(9, 700, 32, NP=512, n_words=16, seed=1)  # 1 warp: 128-pool steps; words past them
  def test_symbolic_chunk(self): self._run(16, 600, 16, sym=11, seed=2)
  def test_sweep_covers_every_word(self): self._run(16, 0, 2, NP=136, n_words=4)  # no all-ones words: the sweep alone is the sink

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestQSAIndexerBitmap(unittest.TestCase):
  def test_matches_generic_graph(self):
    """QSAIndexer.update_and_bitmap, kernels vs NV_QSA_PREFILL_SELECT=0 on the same cache: identical words over a few chunks, the last
    one symbolic"""
    from tinygrad.llm.qsa import QSAIndexer
    from test.unit.test_llm_nv_qsa import DIM, H, DK, ROPE, POOL, TOPK, THETA, EPS
    rng, MAXCTX = np.random.default_rng(4), 512  # 4 words: one 1-warp sweep step
    idx = QSAIndexer(DIM, H, DK, ROPE, THETA, POOL, TOPK, EPS)
    for lin in (idx.q_proj, idx.k_proj): lin.weight = Tensor(rng.standard_normal(lin.weight.shape).astype(np.float32) / np.sqrt(DIM), device="PYTHON")
    for nrm in (idx.q_norm, idx.k_norm): nrm.weight = Tensor((1 + 0.3 * rng.standard_normal(DK)).astype(np.float32), device="PYTHON")
    idx.init_state(MAXCTX, "PYTHON", max_chunk=32)
    xs = rng.standard_normal((64, DIM)).astype(np.float32)
    pos = Tensor.arange(MAXCTX + 32, dtype=dtypes.int32).to("PYTHON").contiguous().realize()
    n_keys = MAXCTX
    with _qsa_emulated(1):
      r = 0
      for T, sym in ((16, 0), (8, 0), (16, 13)):
        start = UOp.variable("start_pos", 0, MAXCTX - 1).bind(r)
        got = []
        for on in (1, 0):
          x = Tensor(xs[r:r + T][None], device="PYTHON")
          if sym: x = x[:, :UOp.variable("toks", 1, T).bind(sym)]
          with Context(NV_QSA_PREFILL_SELECT=on):
            w = idx.update_and_bitmap(x, start, pos, n_keys)
            self.assertEqual(any(getattr(u.arg, "name", "") == "qsa_bitmap_nv" for u in w.uop.toposort() if u.op is Ops.SINK), bool(on))
            got.append((w.pad_to(w.max_shape) if sym else w).numpy()[:sym or T])
        with self.subTest(start=r, T=T, sym=sym): np.testing.assert_array_equal(got[0], got[1])
        r += sym or T

class TestQSABitmapRender(unittest.TestCase):
  def test_renders_and_binds_every_parameter(self):
    """the card geometry (H 4, Dk 128, pool 4, top_k 2048, 262k window, 128-token chunk): every parameter in order (symbolic start_pos and
    toks included), the lane unsplit, the word stores"""
    from test.unit.test_llm_nv_attn import _lower_sm86
    NP, P, Tm = (262144 + 512) // 4, 4, 128
    NPpad = -(-NP // 2048) * 2048
    sp = nv_qsa._unbind(UOp.variable("start_pos", 0, 262143).bind(5))
    rows = nv_qsa._unbind(UOp.variable("toks", 1, Tm).bind(77))
    ph = lambda shape, dt, i: UOp.placeholder(shape, dt, slot=i)  # noqa: E731
    score = nv_qsa._qsa_score_kernel.__wrapped__(ph((Tm, NPpad), dtypes.int32, 0), ph((Tm * 4 * 128,), dtypes.float32, 1),
                                                 ph((NP * P, 128), dtypes.float32, 2), start_pos=sp, T=nv_qsa.SCORE_TILE, H=4, pool=P,
                                                 tiles=(rows + 7) // 8, end=sp + rows)
    pick = nv_qsa._qsa_bitmap_kernel.__wrapped__(ph((Tm, 262144 // 128), dtypes.uint32, 0), ph((Tm, NPpad), dtypes.int32, 1), start_pos=sp,
                                                 pool=P, n_top=512, rows=rows, end=sp + rows)
    for sink, n in ((score, 3), (pick, 2)):
      with self.subTest(sink.arg.name):
        self.assertEqual(_globals(sink)[:n], tuple(range(n)))
    s, p = _lower_sm86(score)[1], _lower_sm86(pick)[1]
    self.assertIn("__launch_bounds__(128)", s)
    self.assertIn("__launch_bounds__(512)", p)
    self.assertIn("int lidx0 = threadIdx.x; /* 32 */", p)
    self.assertIn("4294967295u", p)

if __name__ == "__main__":
  unittest.main()
