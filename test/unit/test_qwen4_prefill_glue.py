"""Q4.5b: the non-expert part of a qwen4exp PREFILL chunk on the NV paths --
(1) the HC mixer's down projection as two row slices of the merged weight on the WMMA gemm,
(2) HCGatedDeltaNetBlock's prefill chunk on nv_gdn_prep's kernels (gdn_post's sigmoid gate),
(3) the BF16 projections (PLE key, the QSA indexer's q/k) on the fp16 WMMA gemm from prepared fp16 copies,
(4) QSA prefill attention as a key-pool bitmap on the NV prefill attention kernels.
CPU / NULL / PYTHON emulator only: the NV gates are mocked open, nothing touches a device. Each lever is checked against its switch-off
graph."""
import contextlib, math, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, UOp, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_gemm
from tinygrad.llm.model import HCMixer
from test.unit.test_qwen4_decode_glue import _raw, Q8_0

def _renderer():
  from tinygrad.renderer.cstyle import CUDARenderer
  from tinygrad.helpers import DEV
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None): return CUDARenderer(DEV.target("NV", arch="sm_86"))

def _globals(sink:UOp) -> tuple[int, ...]:
  """the parameters the rendered kernel keeps -- must be all of them, in order (the jit graph binds by position: Q4.4c's NaN lesson)"""
  from tinygrad.codegen import full_rewrite_to_sink, ProgramInfo
  r = _renderer()
  return ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals

@contextlib.contextmanager
def _prefill_gates_open():
  from test.unit.test_llm_nv_quant import _nv_gates_open
  with _nv_gates_open(), mock.patch("tinygrad.llm.kernels.nv_gemm._nv_wmma_ok", return_value=True): yield

def _census(t:Tensor) -> list[str]:
  from test.unit.test_llm_nv_quant import _decode_census
  return _decode_census(t)

class TestHCMixerPrefill(unittest.TestCase):
  DIM, HC, RANK = 128, 4, 32
  def _mixer(self, inject:bool=True) -> HCMixer:
    m = HCMixer(self.DIM, self.HC, self.RANK, 1e-6, inject=inject)
    rng = np.random.default_rng(0)
    for lin, rows, cols in ((m.down, self.RANK + (self.HC if inject else 0), self.HC * self.DIM), (m.up, self.HC * self.DIM, self.RANK)):
      # the loader's form: a lazy dequant view (Linear.__call__ probes the packed format from it on first use)
      lin.weight = ggml_data_to_tensor(_raw(rng, rows, cols, Q8_0), rows * cols, Q8_0).reshape(rows, cols)
    m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, self.HC * self.DIM).astype(np.float32)).realize()
    with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
    return m

  def test_row_slices(self):
    m = self._mixer()
    assert m.nv_down_rows is not None and m.nv_down_rows[1] is not None
    lo, inj = m.nv_down_rows
    self.assertEqual((lo.ggml_type, inj.ggml_type, lo.out_features, inj.out_features), (Q8_0, Q8_0, self.RANK, 8))
    w = m.down.weight.numpy()
    np.testing.assert_array_equal(lo.dequant_weight.numpy(), w[:self.RANK])
    np.testing.assert_array_equal(inj.dequant_weight.numpy(), w[-8:])
    self.assertIsNone(self._mixer(inject=False).nv_down_rows[1])

  def test_matches_generic(self):
    """off the card nv_wmma_linear declines and the slices take the generic matmul: the same numbers as the merged weight's"""
    for inject in (True, False):
      m = self._mixer(inject)
      res = Tensor(np.random.default_rng(1).standard_normal((1, 16, self.HC * self.DIM)).astype(np.float32)).realize()
      with self.subTest(inject=inject):
        with Context(NV_HC_PREFILL=0): want, want_inj = (None if t is None else t.numpy() for t in m(res))
        got, got_inj = (None if t is None else t.numpy() for t in m(res))
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        if inject: np.testing.assert_allclose(got_inj, want_inj, rtol=1e-5, atol=1e-6)
        else: self.assertIsNone(got_inj)

  def test_symbolic_chunk(self):
    m = self._mixer()
    v = UOp.variable("toks", 1, 32).bind(20)
    res = Tensor(np.random.default_rng(2).standard_normal((1, 32, self.HC * self.DIM)).astype(np.float32)).realize()
    def run(): return tuple(t.pad_to(t.max_shape)[:, :20].numpy() for t in m(res[:, :v]))
    with Context(NV_HC_PREFILL=0): want, want_inj = run()
    got, got_inj = run()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_inj, want_inj, rtol=1e-5, atol=1e-6)

  def test_routing(self):
    m = self._mixer()
    def names(T:int, **ctx) -> list[str]:
      with _prefill_gates_open(), Context(**{"NV_HC_DOWN_ONE": 0, **ctx}):  # Q4.6b's one-launch form: test_qwen4_prefill_tail
        mixed, inj = m(Tensor.empty(1, T, self.HC * self.DIM))
        return _census(mixed.contiguous() + inj.sum())
    on, off = names(32), names(32, NV_HC_PREFILL=0)
    self.assertEqual(on.count("linear_q8_0_wmma_nv"), 3, on)  # down rows, inject rows, up
    self.assertEqual(off.count("linear_q8_0_wmma_nv"), 1, off)  # up only: the merged down is the generic matmul
    self.assertFalse([k for k in names(4) if "wmma" in k])  # a decode-sized run keeps the decode path

  def test_tile_overrides_on_emulator(self):
    """nv_wmma_linear's fp16 kernel at the mixer's tiles (16 tokens x 2 / 1 n-tiles per warp) and the default, executed on the PYTHON
    emulator (its m16n8k16 fragment model is keyed on 'CUDA'; the renderer ignores the string): fp32 sums of the fp16-rounded operands"""
    for tokens, out_f, tt, ot in ((32, 16, 16, 2), (32, 8, 16, 1), (64, 64, 0, 0)):
      rng = np.random.default_rng(tokens + out_f)
      with self.subTest(out=out_f, tile=(tt, ot)), Context(DEV="PYTHON"):
        dec = ggml_data_to_tensor(_raw(rng, out_f, 64, Q8_0), out_f * 64, Q8_0).reshape(out_f, 64)
        from tinygrad.llm.kernels.amd import Linear
        lin = Linear(64, out_f, bias=False)
        lin.set_quantized(dec)
        x = Tensor(rng.standard_normal((1, tokens, 64)).astype(np.float32))
        with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True), mock.patch.object(nv_gemm, "WMMA_ARG", ((8, 16, 16), 'CUDA', 32)), \
             mock.patch.object(nv_gemm, "_wmma_kernel", nv_gemm._wmma_kernel.__wrapped__):
          out = nv_gemm.nv_wmma_linear(lin, x, tt, ot)
          self.assertIsNotNone(out)
          got = out.numpy()[0]
        h = np.float16
        np.testing.assert_allclose(got, x.numpy()[0].astype(h).astype(np.float32) @ dec.numpy().astype(h).astype(np.float32).T, rtol=1e-5, atol=1e-4)

  def test_down_kernels_render_and_bind_every_parameter(self):
    """the two down gemms at the card geometry (8192 inputs, 256 / 8 outputs, 128 tokens, tile 16 x 2 / 16 x 1 n-tiles)"""
    from test.unit.test_llm_nv_scan import _render_cuda
    for out, tiles in ((256, 2), (8, 1)):
      srcs = [Tensor.empty(128, out, dtype=dtypes.float32).uop, Tensor.empty(out * 8192 // 32 * 34, dtype=dtypes.uint8).uop,
              Tensor.empty(128, 8192, dtype=dtypes.float16).uop]
      params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs))
      sink = nv_gemm._wmma_kernel(*params, out_features=out, in_features=8192, ggml_type=Q8_0, token_tile=16, output_tiles=tiles)
      with self.subTest(out=out):
        src = _render_cuda(sink)
        self.assertIn("int lidx0 = threadIdx.x; /* 4 */", src)
        self.assertIn("int lidx1 = threadIdx.y; /* 8 */", src)
        self.assertEqual(sum(1 for u in sink.toposort() if u.op.name == "WMMA"), 2 * tiles)  # 2 K halves x n-tiles x 1 m-tile
        self.assertEqual(_globals(sink), (0, 1, 2))

class TestHCGDNPrefill(unittest.TestCase):
  """HCGatedDeltaNetBlock._attention on symbolic chunks through _nv_prefill (gdn_prep + fused scan + gdn_post with the sigmoid gate) against
  HC_GDN_PREP=0 (the generic glue around the same scan): output and both states after every call -- full chunks, a remainder, a restart"""
  def _run(self, device:str, emulate:bool, calls, width:int):
    from test.unit.test_qwen4_decode_glue import _gdn_block
    from test.unit.test_llm_nv_gdn_prep import prefill_gate, emulated_lanes
    from tinygrad import nn
    fused, generic = _gdn_block(0), _gdn_block(0)
    for b in (fused, generic): b.ssm_a.replace(-b.ssm_a.abs()).realize()  # A < 0 as trained: a bounded state
    if device != "CPU":
      for p in nn.state.get_parameters(fused): p.replace(p.to(device)).realize()
    lanes = emulated_lanes if emulate else contextlib.nullcontext
    with prefill_gate(), lanes(): fused.prepare_nv_decode()
    self.assertIsNotNone(fused.nv_decode_weights)
    xs = (Tensor.randn(1, 64 + width, 64) * 0.25).realize()  # mixer-output scale: raw randn rounds qkv's fp16 rows coarsely in both graphs
    v_toks, v_sp = UOp.variable("toks", 1, width), UOp.variable("start_pos", 0, 63)
    for i, (pos, n) in enumerate(calls):
      with self.subTest(call=i, start_pos=pos, toks=n):
        outs = []
        # the reference: HC_GDN_PREP=0 with the gate closed (generic glue + WY scan: the 32-lane fused scan does not run on CPU)
        for block, ctx, dev in ((generic, Context(HC_GDN_PREP=0), "CPU"), (fused, contextlib.ExitStack(), device)):
          x = xs[:, pos:pos+width].to(dev)[:, :v_toks.bind(n)]
          block._init_state(x)
          if block is fused: (ctx.enter_context(prefill_gate()), ctx.enter_context(lanes()))
          with ctx: outs.append(block._attention(x, v_sp.bind(pos)).pad_to((1, width, 64)).numpy()[:, :n])
        np.testing.assert_allclose(outs[1], outs[0], rtol=2e-3, atol=1e-3 * np.abs(outs[0]).max())
        np.testing.assert_allclose(fused.conv_state.numpy(), generic.conv_state.numpy(), rtol=2e-3, atol=5e-4)  # fp16 qkv rows, a few ulps
        # the same ~1e-3 relative gap as the dense GatedDeltaNetBlock's fused vs generic prefill on inputs like these (fp16 qkv rows)
        np.testing.assert_allclose(fused.recurrent_state.numpy(), generic.recurrent_state.numpy(), rtol=2e-3, atol=5e-4)

  def test_matches_generic_cpu(self): self._run("CPU", False, ((0, 8), (8, 8), (16, 3), (0, 5), (5, 8)), 8)
  def test_matches_generic_emulator(self): self._run("PYTHON", True, ((5, 32), (37, 11)), 32)

  def test_routing(self):
    from test.unit.test_qwen4_decode_glue import _gdn_block
    from test.unit.test_llm_nv_gdn_prep import prefill_gate
    from tinygrad.uop.ops import KernelInfo
    block = _gdn_block(0)
    with prefill_gate(): block.prepare_nv_decode()
    def names(**ctx) -> list[str]:
      x = Tensor.randn(1, 8, 64).realize()[:, :UOp.variable("toks", 1, 8).bind(5)]
      block._init_state(x)
      with prefill_gate(), Context(**ctx):
        return [u.src[0].arg.name for u in block._attention(x, 3).linear_with_vars()[0].src if isinstance(u.src[0].arg, KernelInfo)]
    on, off = names(), names(HC_GDN_PREP=0)
    for k in ("gdn_prep_nv", "gdn_conv_state_nv", "gdn_post_nv"): self.assertIn(k, on)
    self.assertNotIn("gdn_prep_nv", off)

  def test_post_sigmoid_renders_and_binds_every_parameter(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels.nv_gdn_prep import _gdn_post_kernel
    from tinygrad.llm.kernels.amd import kernel_var
    T, H, V = 128, 32, 128
    tk, F = kernel_var(UOp.variable("toks", 1, T)), H*V
    def ph(shape, dt, slot): return UOp.placeholder(shape, dt, slot=slot)
    srcs = (ph((1, T, F), dtypes.float16, 0), ph((T, F // 32, 8), dtypes.uint32, 1), ph((T, F // 32), dtypes.float32, 2),
            ph((T, F // 32), dtypes.float32, 3), ph((1, H, T, V), dtypes.float32, 4), ph((1, T, F), dtypes.float32, 5),
            ph((V,), dtypes.float32, 6), tk)
    sig, silu = (_gdn_post_kernel(*srcs, toks=tk, norm_eps=1e-6, sigmoid_gate=g) for g in (True, False))
    self.assertEqual(_globals(sig), tuple(range(7)))
    self.assertNotEqual(_render_cuda(sig), _render_cuda(silu))

class TestDenseWMMA(unittest.TestCase):
  """nv_wmma_f16: a prepared fp16 (out, in) weight through the fp16 WMMA kernel (the F16_DENSE fragment loader)"""
  def test_emulator_matches_fp16_matmul(self):
    for tokens, out_f, in_f, sym in ((32, 16, 64, 0), (16, 8, 96, 0), (32, 24, 64, 20)):
      rng = np.random.default_rng(out_f)
      with self.subTest(tokens=tokens, out=out_f, sym=sym), Context(DEV="PYTHON"):
        w = rng.standard_normal((out_f, in_f)).astype(np.float16)
        x_np = rng.standard_normal((1, tokens, in_f)).astype(np.float32)
        x = Tensor(x_np)
        if sym: x = x[:, :UOp.variable("toks", 1, tokens).bind(sym)]
        with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True), mock.patch.object(nv_gemm, "WMMA_ARG", ((8, 16, 16), 'CUDA', 32)), \
             mock.patch.object(nv_gemm, "_wmma_kernel", nv_gemm._wmma_kernel.__wrapped__):
          out = nv_gemm.nv_wmma_f16(nv_gemm.f16_weight(Tensor(w)), x)
          assert out is not None
          got = out.pad_to(out.max_shape).numpy()[0] if sym else out.numpy()[0]
        want = x_np[0].astype(np.float16).astype(np.float32) @ w.astype(np.float32).T
        n = sym or tokens
        np.testing.assert_allclose(got[:n], want[:n], rtol=1e-5, atol=1e-4)

  def test_declines(self):
    w = nv_gemm.f16_weight(Tensor.randn(16, 64))
    with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True):
      self.assertIsNone(nv_gemm.nv_wmma_f16(None, Tensor.empty(1, 32, 64)))
      self.assertIsNone(nv_gemm.nv_wmma_f16(w, Tensor.empty(1, 4, 64)))  # decode-sized
      self.assertIsNone(nv_gemm.nv_wmma_f16(w, Tensor.empty(1, 24, 64)))  # not a whole 16-token tile
      with Context(NV_DENSE_PREFILL=0): self.assertIsNone(nv_gemm.nv_wmma_f16(w, Tensor.empty(1, 32, 64)))
      self.assertIsNotNone(nv_gemm.nv_wmma_f16(w, Tensor.empty(1, 32, 64)))
    self.assertIsNone(nv_gemm.nv_wmma_f16(w, Tensor.empty(1, 32, 64)))  # the gate closed (CPU)

  def test_renders_and_binds_every_parameter(self):
    """the card's three shapes: PLE key 2048 -> 8192, indexer q 2048 -> 512, k 2048 -> 128, 128 tokens"""
    from test.unit.test_llm_nv_scan import _render_cuda
    for out in (8192, 512, 128):
      srcs = [Tensor.empty(128, out, dtype=dtypes.float32).uop, Tensor.empty(out, 2048, dtype=dtypes.float16).uop,
              Tensor.empty(128, 2048, dtype=dtypes.float16).uop]
      params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs))
      sink = nv_gemm._wmma_kernel(*params, out_features=out, in_features=2048, ggml_type=nv_gemm.F16_DENSE, token_tile=64, output_tiles=0)
      with self.subTest(out=out):
        src = _render_cuda(sink)
        self.assertIn("int lidx0 = threadIdx.x; /* 4 */", src)
        self.assertIn("linear_f16_wmma_nv", src)
        self.assertNotRegex(src, r"half(16|32|64|128|256|512|1024|2048)\b")  # 4 scalar weight loads per fragment, never a row vector
        self.assertEqual(_globals(sink), (0, 1, 2))

  def test_routing(self):
    """the indexer's q/k and the PLE key take the gemm at a prefill chunk once prepared; NV_DENSE_PREFILL=0 / decode = the generic matmul"""
    from tinygrad.llm.qsa import QSAIndexer
    idx = QSAIndexer(64, n_heads=2, head_dim=32, rope_dim=16, pool=4, top_k=16)
    idx.init_state(64, max_chunk=32)
    idx.prepare_nv()
    pos = Tensor.arange(256, dtype=dtypes.int32).realize()
    def names(T:int, **ctx) -> list[str]:
      with _prefill_gates_open(), Context(**ctx):
        k_pool, q, _ = idx._write_and_query(Tensor.empty(1, T, 64), 0, pos, 0)
        return _census(k_pool.sum() + q.sum())
    self.assertEqual(names(32).count("linear_f16_wmma_nv"), 2)
    self.assertNotIn("linear_f16_wmma_nv", names(32, NV_DENSE_PREFILL=0))
    self.assertNotIn("linear_f16_wmma_nv", names(4))

  def test_indexer_matches_generic(self):
    """off the card nv_wmma_f16 declines: the prepared indexer selects exactly what the unprepared one does"""
    from tinygrad.llm.qsa import QSAIndexer
    rng = np.random.default_rng(5)
    a, b = (QSAIndexer(64, n_heads=2, head_dim=32, rope_dim=16, pool=4, top_k=16) for _ in range(2))
    w_q, w_k = rng.standard_normal((64, 64)).astype(np.float32), rng.standard_normal((32, 64)).astype(np.float32)
    for m in (a, b):
      m.q_proj.weight, m.k_proj.weight = Tensor(w_q), Tensor(w_k)
      m.init_state(64, max_chunk=32)
    a.prepare_nv()
    pos = Tensor.arange(256, dtype=dtypes.int32).realize()
    x = Tensor(rng.standard_normal((1, 32, 64)).astype(np.float32)).realize()
    np.testing.assert_array_equal(a.update_and_mask(x, 0, pos).numpy(), b.update_and_mask(x, 0, pos).numpy())

def _np_masked_attention(q:np.ndarray, kv:np.ndarray, valid:int, q_start:int, bitmap:np.ndarray, P:int) -> np.ndarray:
  """(H,M,D): row r sees keys j <= q_start + r, j < valid, with bit (j//P)%32 of bitmap[r, j//(32P)] set"""
  Hq, M, Dh = q.shape
  G = Hq // kv.shape[1]
  out = np.zeros((Hq, M, Dh), np.float64)
  for h in range(Hq):
    k, v = kv[0, h // G].astype(np.float64), kv[1, h // G].astype(np.float64)
    for r in range(M):
      js = np.arange(min(q_start + r + 1, valid))
      js = js[(bitmap[r, js // (32 * P)] >> ((js // P) % 32).astype(np.uint32)) & 1 == 1]
      s_ = k[js] @ q[h, r].astype(np.float64) / math.sqrt(Dh)
      p_ = np.exp(s_ - s_.max())
      out[h, r] = (p_ / p_.sum()) @ v[js]
  return out

def _random_bitmap(rng, M:int, N:int, P:int) -> np.ndarray:
  bits = rng.integers(0, 2, (M, N // P)).astype(bool)
  bits[:, 0] = True  # every row keeps a key (a real selection always picks >= 1 visible pool, or the tail)
  return (bits.reshape(M, -1, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)

class TestQSAPrefillAttention(unittest.TestCase):
  P = 4
  def test_bitmap_equals_mask(self):
    """update_and_bitmap + the kernels' causal limit keeps exactly the cells update_and_mask keeps: dense regime, past the top-k budget,
    a remainder chunk, a chunk ending at the cache's end"""
    from tinygrad.llm.qsa import QSAIndexer
    rng = np.random.default_rng(7)
    N, Pl = 128, self.P
    a, b = (QSAIndexer(64, n_heads=2, head_dim=32, rope_dim=16, pool=Pl, top_k=16) for _ in range(2))
    w_q, w_k = rng.standard_normal((64, 64)).astype(np.float32), rng.standard_normal((32, 64)).astype(np.float32)
    for m in (a, b):
      m.q_proj.weight, m.k_proj.weight = Tensor(w_q), Tensor(w_k)
      m.init_state(N, max_chunk=32)
    pos = Tensor.arange(N + 64, dtype=dtypes.int32).realize()
    xs = Tensor(rng.standard_normal((1, N, 64)).astype(np.float32)).realize()
    v_t, v_sp = UOp.variable("toks", 1, 32), UOp.variable("start_pos", 0, N - 1)
    for sp, n in ((0, 32), (32, 32), (64, 21), (85, 32), (117, 11)):
      with self.subTest(start_pos=sp, toks=n):
        x = xs[:, sp:sp+32][:, :v_t.bind(n)]
        mask = a.update_and_mask(x, v_sp.bind(sp), pos)
        mask = mask.pad_to(mask.max_shape).numpy()[0, 0, :n, :sp + n]
        bm = b.update_and_bitmap(x, v_sp.bind(sp), pos, N)
        bm = bm.pad_to(bm.max_shape).numpy()[:n]
        js = np.arange(sp + n)
        bit = (bm[:, js // (32 * Pl)] >> ((js // Pl) % 32).astype(np.uint32)) & 1
        causal = js[None, :] <= (sp + np.arange(n))[:, None]
        np.testing.assert_array_equal(mask == 0, (bit == 1) & causal)
        if sp >= 85: self.assertTrue(((mask != 0) & causal).any(), "past the budget: some causal cells dropped")

  def test_partial_kernel_on_cpu(self):
    """the T4.107b kernel (lanes=1, the CPU form) with the bitmap against the masked numpy softmax, every cache dtype"""
    from test.unit.test_llm_nv_attn import _random_cache
    from tinygrad.llm.kernels import nv_attn
    rng = np.random.default_rng(3)
    Hq, KVH, Dh, N, M = 4, 2, 64, 256, 8
    for dtype in (dtypes.uint8, dtypes.int8, dtypes.float16):
      for q_start in (100, 0, 242):
        with self.subTest(dtype=dtype, q_start=q_start):
          kv, scale, ref_kv = _random_cache(rng, dtype, KVH, N, Dh, "CPU")
          q_np = (rng.standard_normal((1, Hq, M, Dh)) * 2).astype(np.float16)
          bm = _random_bitmap(rng, M, N, self.P)
          got = nv_attn.nv_prefill_attention(Tensor(q_np), kv, scale, q_start + M, q_start, lanes=1, pool_mask=Tensor(bm), pool=self.P).numpy()[0]
          np.testing.assert_allclose(got, _np_masked_attention(q_np[0], ref_kv, q_start + M, q_start, bm, self.P), rtol=2e-3, atol=2e-3)

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_gqa_kernel_on_emulator(self):
    """the shared-tile kernel (fp16 S and the int8 S path) with the bitmap, EXECUTED on the PYTHON emulator against numpy"""
    from test.unit.test_llm_nv_attn import _random_cache, _emulated_shfl_xor
    from tinygrad.llm.kernels import nv_attn
    for dtype, int8, Hq, KVH, Dh, N, T, q_start, warps, keys in ((dtypes.float16, 0, 2, 1, 32, 256, 16, 128, 1, 32),
                                                                  (dtypes.uint8, 1, 6, 1, 64, 512, 32, 300, 4, 32),
                                                                  (dtypes.uint8, 0, 4, 1, 64, 512, 32, 37, 2, 16)):
      with self.subTest(dtype=dtype, int8=int8, q_start=q_start):
        rng = np.random.default_rng(q_start)
        kv, scale, ref_kv = _random_cache(rng, dtype, KVH, N, Dh, "PYTHON")
        q_np = (rng.standard_normal((1, Hq, T, Dh)) * 2).astype(np.float16)
        bm = _random_bitmap(rng, T, N, self.P)
        with mock.patch.object(nv_attn, "_shfl_xor", _emulated_shfl_xor), \
             mock.patch.object(nv_attn, "_prefill_gqa_kernel", nv_attn._prefill_gqa_kernel.__wrapped__), \
             Context(NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_WARPS=warps, NV_ATTN_GQA_KEYS=keys, NV_ATTN_GQA_INT8=int8):
          got = nv_attn.nv_prefill_attention(Tensor(q_np, device="PYTHON"), kv, scale, q_start + T, q_start,
                                             pool_mask=Tensor(bm, device="PYTHON"), pool=self.P).numpy()[0]
        ref = _np_masked_attention(q_np[0], ref_kv, q_start + T, q_start, bm, self.P)
        np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3 * max(1.0, float(np.abs(ref_kv[1]).max())))

  def test_kernels_bind_every_parameter(self):
    """the card geometry (24 heads / 4 kv heads of 256, int4 cache, chunk 128): GQA int8 / fp16 S with and without toks, the T4.107b
    kernel -- the bitmap rides after the scale, every parameter rendered"""
    from test.unit.test_llm_nv_attn import _cache, B, H, D
    from tinygrad.llm.kernels import nv_attn
    from tinygrad.llm.kernels.amd import kernel_var
    N, M = 4096, 128
    kv, scale = _cache(dtypes.uint8, N)
    chunks = min(nv_attn.PREFILL_CHUNKS * 32 // M, N // nv_attn.BLOCK_N)
    srcs = [Tensor.empty(B, H, M, chunks, D, dtype=dtypes.float32).uop, Tensor.empty(B, H, M, chunks, 2, dtype=dtypes.float32).uop,
            Tensor.empty(B, H, M, D, dtype=dtypes.float16).uop, kv.uop, scale.uop, Tensor.empty(M, N // 128, dtype=dtypes.uint32).uop]
    toks = UOp.variable("toks", 1, M)
    for int8, tk in ((1, None), (0, None), (1, kernel_var(toks))):
      params = [UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs)]
      if tk is not None: params.append(UOp.placeholder_like(Tensor(toks.bind(5)).uop, slot=6))
      params[3] = UOp.placeholder((2, B, 4, N, D // 8), dtypes.uint32, slot=3)
      sink = nv_attn._prefill_gqa_kernel(*params, valid_kv_len=N, q_start=N - M, max_kv_len=N, warps=8, keys=32, int8=int8, toks=tk, pool=4)
      with self.subTest(kernel="gqa", int8=int8, toks=tk is not None):
        self.assertEqual(_globals(sink), tuple(range(len(params) - (1 if tk is not None else 0))))
    params = [UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs)]
    sink = nv_attn._prefill_partial_kernel(*params, valid_kv_len=N, q_start=N - M, max_kv_len=N, q_rows=1, pool=4)
    self.assertEqual(_globals(sink), tuple(range(6)))

if __name__ == "__main__":
  unittest.main()
