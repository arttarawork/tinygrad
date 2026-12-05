"""Q4.6b: the tail of a qwen4exp PREFILL chunk --
(1) Q8_0 on the int8 IMMA gemm (NV_IMMA_Q8_0) for the Linears qwen4exp marks, and the HC mixer's down projection as one launch over the
    whole merged weight (NV_HC_DOWN_ONE, rows clamped past the weight);
CPU / NULL / PYTHON emulator only: the NV gates are mocked open, nothing touches a device. Each lever is checked against its switch-off
graph or a numpy oracle, and every new kernel binds all of its parameters in order (the jit graph binds by position)."""
import functools, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, UOp, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.llm.kernels import nv_gemm, nv_quant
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

if __name__ == "__main__":
  unittest.main()
