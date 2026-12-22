"""Q4.4c: the qwen4exp decode-step glue on the NV paths -- (1) Linear.set_quantized's row ranges (the merged attn_qkv_gate split into
attn_qkv/attn_gate keeps packed views of its own rows), (2) HCGatedDeltaNetBlock's decode step through nv.gdn_decode (sigmoid output gate,
CPU form) against the generic graph, (3) the routed experts' sel-indexed gemvs, (4) attn_prep_nv feeding the QSA gather-form attention,
(5) the HC mixer kernels (kernels/nv_hc.py). CPU / PYTHON emulator only: the NV gates are mocked open, nothing touches a device."""
import hashlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, UOp, nn, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels.amd import Linear, Q4_K, Q6_K
from tinygrad.llm.model import TransformerConfig, SSMConfig, HCGatedDeltaNetBlock
import tinygrad.llm.model as nv_model

Q8_0 = 8

def _raw(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int) -> Tensor:
  """random packed blocks with finite fp16 scales, as a realized byte buffer at a 4-byte offset (like gguf.py's staged batches)"""
  block_bytes, elems = {Q8_0: (34, 32), Q4_K: (144, 256), Q6_K: (210, 256)}[ggml_type]
  b = rng.integers(0, 256, (rows * in_features // elems, block_bytes), dtype=np.uint8)
  b[:, (208 if ggml_type == Q6_K else 0):(210 if ggml_type == Q6_K else 2)] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
  if ggml_type == Q4_K: b[:, 2:4] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
  return Tensor(np.pad(b.reshape(-1), (4, 0))).contiguous().realize()[4:]

class TestRowSlicedQuant(unittest.TestCase):
  def test_views_cover_their_rows(self):
    rng = np.random.default_rng(0)
    for ggml_type, in_features in ((Q8_0, 64), (Q4_K, 256)):
      R, r0, r1 = 12, 4, 10
      decoded = ggml_data_to_tensor(_raw(rng, R, in_features, ggml_type), R * in_features, ggml_type).reshape(R, in_features)
      lin = Linear(in_features, r1 - r0, bias=False)
      nn.state.load_state_dict(lin, {"weight": decoded[r0:r1]}, verbose=False, realize=False)
      u = lin.weight.uop
      lin.set_quantized(Tensor(u.src[0]), rows=(u.marg[0][0], u.marg[0][0] + u.marg[0][1]))
      with self.subTest(ggml_type=ggml_type):
        self.assertEqual(lin.ggml_type, ggml_type)
        packed = lin.packed_bytes if lin.packed_bytes is not None else lin.weight
        self.assertEqual(packed.dtype, dtypes.uint8)
        got = ggml_data_to_tensor(packed, (r1 - r0) * in_features, ggml_type).reshape(r1 - r0, in_features).numpy()
        want = decoded.numpy()[r0:r1]
        np.testing.assert_array_equal(got, want)
        x = Tensor(rng.standard_normal((1, 1, in_features)).astype(np.float32))
        np.testing.assert_allclose(lin(x).numpy()[0, 0], want @ x.numpy()[0, 0], rtol=1e-4, atol=1e-4)

  def test_unaligned_row_start_stays_generic(self):
    rng = np.random.default_rng(1)
    decoded = ggml_data_to_tensor(_raw(rng, 4, 32, Q8_0), 4 * 32, Q8_0).reshape(4, 32)  # 34-byte rows: row 1 starts at byte 34
    lin = Linear(32, 2, bias=False)
    lin.set_quantized(decoded, rows=(1, 3))
    self.assertIsNone(lin.ggml_type)

def _gdn_block(seed:int) -> HCGatedDeltaNetBlock:
  ssm = SSMConfig(conv_kernel=4, state_size=32, group_count=2, time_step_rank=4, inner_size=32*4)
  config = TransformerConfig(num_blocks=1, dim=64, hidden_dim=64, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32, head_dim=64,
                             rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=64, ssm_layers=(True,), ssm=ssm, hc=4, hc_rank=8,
                             gdn_sigmoid_gate=True)
  block = HCGatedDeltaNetBlock(config, ssm)
  Tensor.manual_seed(seed)
  params = nn.state.get_parameters(block)
  for p in params: p.replace(Tensor.randn(*p.shape) * 0.3)
  Tensor.realize(*params)
  return block

class TestHCGDNDecode(unittest.TestCase):
  def test_nv_decode_matches_generic(self):
    """decode steps from position 0 through gdn_decode's CPU form (sigmoid gate) == the generic graph (sigmoid(z) in model.py)"""
    xs = [Tensor(np.random.default_rng(i).standard_normal((1, 1, 256)).astype(np.float32)).realize() for i in range(4)]
    generic = _gdn_block(0)
    want = [generic(x, i).numpy() for i, x in enumerate(xs)]
    fused = _gdn_block(0)
    with mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True):
      fused.prepare_nv_decode()
      self.assertIsNotNone(fused.nv_decode_weights)
      got = [fused(x, i).numpy() for i, x in enumerate(xs)]
    for i, (g, w) in enumerate(zip(got, want)):
      np.testing.assert_allclose(g, w, rtol=2e-2, atol=2e-2, err_msg=f"step {i}")

  def test_silu_gate_differs(self):
    # the flag reaches the kernel: with silu the same steps give different outputs
    from tinygrad.llm.kernels import nv
    xs = [Tensor(np.random.default_rng(i).standard_normal((1, 1, 256)).astype(np.float32)).realize() for i in range(2)]
    generic = _gdn_block(0)
    want = [generic(x, i).numpy() for i, x in enumerate(xs)]
    fused = _gdn_block(0)
    orig = nv.gdn_decode
    with mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True), \
         mock.patch("tinygrad.llm.model.nv_gdn_decode", lambda *a, **kw: orig(*a, **{**kw, "sigmoid_gate": False})):
      fused.prepare_nv_decode()
      got = [fused(x, i).numpy() for i, x in enumerate(xs)]
    self.assertGreater(np.abs(got[1] - want[1]).max(), 1e-2)

class TestExpertGemv(unittest.TestCase):
  """nv_quant's MoE expert gemv (sel-indexed rows of an (E, out, in) ggml tensor): slot s of the expert kernel == the plain decode gemv over
  expert sel[s]'s rows and activation row s // act_div, bit for bit on the PYTHON emulator; and it renders for sm_86"""
  E, O, I = 3, 8, 512

  def _kernel(self, ggml_type:int, S:int, A:int, plain:bool=False):
    from test.unit.test_llm_nv_quant import TestKernelGraphAndRender
    from tinygrad.uop.ops import UOp
    from tinygrad.llm.kernels import nv_quant
    shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, self.O if plain else self.E*self.O, self.I)
    g = self.I // 32
    ph = [UOp.placeholder((S, self.O, 1), dtypes.float32, slot=0), UOp.placeholder(shape, dtype, slot=1),
          UOp.placeholder((A, g, 8), dtypes.uint32, slot=2), UOp.placeholder((A, g), dtypes.float32, slot=3)]
    if plain: return nv_quant._quant_decode_kernel.__wrapped__(*ph, out_features=self.O, in_features=self.I, ggml_type=ggml_type, rows_per_warp=4)
    return nv_quant._expert_decode_kernel(*ph, UOp.placeholder((S,), dtypes.int32, slot=4), out_features=self.O, in_features=self.I,
                                          ggml_type=ggml_type, rows_per_warp=4, act_div=S // A, experts=self.E)

  def test_renders_for_sm86(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels.amd import Q5_K, Q6_K
    for ggml_type in (Q4_K, Q5_K, Q6_K, Q8_0):
      with self.subTest(ggml_type=ggml_type):
        src = _render_cuda(self._kernel(ggml_type, 8, 1))
        self.assertIn("__dp4a", src)
        self.assertIn("__shfl_xor_sync(0xffffffff", src)

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_slots_equal_plain_gemv_on_emulator(self):
    import functools
    from tinygrad.llm.kernels import nv_quant
    from tinygrad.llm.kernels.amd import Q6_K
    from test.unit.test_llm_nv_quant import TestKernelGraphAndRender, _emulated_warp_reduce_one_warp
    from tinygrad.uop.ops import UOp
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    rng = np.random.default_rng(3)
    g = self.I // 32
    for ggml_type, S, A in ((Q4_K, 4, 2), (Q6_K, 4, 4), (Q8_0, 2, 1)):
      shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, self.E*self.O, self.I)
      raw = rng.integers(0, 256, int(np.prod(shape)) * dtype.itemsize, dtype=np.uint8)
      raw[1::2] &= 0x3b  # finite fp16 scales
      per_expert = raw.size // self.E
      sel = rng.integers(0, self.E, S).astype(np.int32)
      xq, xd = rng.integers(0, 2**32, (A, g, 8), dtype=np.uint32), rng.standard_normal((A, g)).astype(np.float32)
      def P(a): return Tensor(a, device="PYTHON")
      with self.subTest(ggml_type=ggml_type), mock.patch.object(nv_quant, "warp_reduce", _emulated_warp_reduce_one_warp), \
           mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a):
        fxn = functools.partial(nv_quant._expert_decode_kernel, out_features=self.O, in_features=self.I, ggml_type=ggml_type, rows_per_warp=4,
                                act_div=S // A, experts=self.E)
        got = Tensor.custom_kernel(Tensor.empty(S, self.O, 1, device="PYTHON"), P(raw).bitcast(dtype).reshape(shape), P(xq), P(xd), P(sel),
                                   fxn=fxn)[0].numpy()
        pshape, _ = TestKernelGraphAndRender._raw_shape(ggml_type, self.O, self.I)
        pfxn = functools.partial(nv_quant._quant_decode_kernel.__wrapped__, out_features=self.O, in_features=self.I, ggml_type=ggml_type,
                                 rows_per_warp=4)
        for s in range(S):
          w = P(raw[sel[s]*per_expert:(sel[s]+1)*per_expert].copy()).bitcast(dtype).reshape(pshape)
          a = s // (S // A)
          want = Tensor.custom_kernel(Tensor.empty(1, self.O, 1, device="PYTHON"), w, P(xq[a:a+1]), P(xd[a:a+1]), fxn=pfxn)[0].numpy()
          np.testing.assert_array_equal(got[s], want[0], err_msg=f"slot {s}")
        self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

class TestExpertRouting(unittest.TestCase):
  """FFNBlock._feed_forward's MoE branch at a decode step: prepared (ExpertWeights.prepare_nv) ggml experts take the three sel-indexed gemvs
  and ffn_act_q8 under the NV gates; NV_EXPERT_GEMV=0, a prefill-sized chunk and unprepared experts keep the generic graph"""
  def _block(self, prepare:bool=True, shexp:bool=False):
    from tinygrad.llm.model import FFNBlock, ExpertGating
    D, H, E = 256, 256, 4
    cfg = TransformerConfig(num_blocks=1, dim=D, hidden_dim=H, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32, head_dim=64, rope_theta=1e4,
                            rope_dim=64, v_head_dim=64, num_experts=E, num_experts_per_tok=2, norm_topk_prob=True,
                            expert_gating_func=ExpertGating.SOFTMAX, shared_expert_dim=256 if shexp else 0)
    b = FFNBlock(cfg)
    rng = np.random.default_rng(0)
    if shexp:  # Q8_0 shared expert (qwen4exp's format)
      for lin in (b.ffn_gate_shexp, b.ffn_up_shexp, b.ffn_down_shexp):
        lin.set_quantized(ggml_data_to_tensor(_raw(rng, 256, 256, Q8_0), 65536, Q8_0).reshape(256, 256))
    for w, o, i in ((b.ffn_gate_exps, H, D), (b.ffn_up_exps, H, D), (b.ffn_down_exps, D, H)):
      w.weight = ggml_data_to_tensor(_raw(rng, E * o, i, Q4_K), E * o * i, Q4_K).reshape(E, o, i)
    b.ffn_gate_inp.weight = Tensor(rng.standard_normal((E, D)).astype(np.float32)).realize()
    if prepare:
      with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True):
        for w in (b.ffn_gate_exps, b.ffn_up_exps, b.ffn_down_exps): w.prepare_nv()
    return b

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_matches_generic_on_emulator(self):
    from test.unit.test_qwen4_expert_subwarp import _emu_subwarp_sum
    """the whole routed-expert branch (2 tokens = VERIFY-shaped, k=2) on the PYTHON emulator vs NV_EXPERT_GEMV=0: q8 activations, so ~1%"""
    from tinygrad import Context
    from tinygrad.llm.kernels import nv_quant, nv_dense
    from test.unit.test_llm_nv_quant import _emulated_warp_reduce_one_warp, _nv_gates_open
    from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
    from tinygrad.uop.ops import UOp
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    with Context(DEV="PYTHON"):
      b = self._block()
      x = Tensor(np.random.default_rng(5).standard_normal((1, 2, 256)).astype(np.float16)).realize()
      want = b._feed_forward(x).numpy()
      with _nv_gates_open(), Context(NV_ACT_DECODE_WARPS=0), mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), \
           mock.patch.object(nv_quant, "_expert_gate_up_act_kernel", nv_quant._expert_gate_up_act_kernel.__wrapped__), \
           mock.patch.object(nv_dense, "warp_reduce", _emulated_warp_reduce_one_warp), mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a), \
           mock.patch.object(nv_quant, "_subwarp_sum", _emu_subwarp_sum):  # Q4.36: the sub-warp expert decode is on by default
        got = b._feed_forward(x).numpy()
    self.assertFalse(np.array_equal(got, want), "the q8 expert path did not run")
    np.testing.assert_allclose(got, want, rtol=0.05, atol=0.05 * np.abs(want).max())

  def _names(self, b, T:int=1, **ctx) -> list[str]:
    from tinygrad import Context
    from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
    with _nv_gates_open(), Context(**ctx):
      return _decode_census(b._feed_forward(Tensor.empty(1, T, 256, dtype=dtypes.float16)))

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_shared_expert_act_on_emulator(self):
    """NV_SHEXP_ACT: the shared expert's SiLU(gate)*up + q8 as one ffn_act_q8 (vs the generic act + q8_quantize: the same q8 bits up to fp
    order), experts generic here (NV_EXPERT_GEMV=0) to isolate it"""
    from tinygrad import Context
    from tinygrad.llm.kernels import nv_quant, nv_dense
    from test.unit.test_llm_nv_quant import _emulated_warp_reduce_one_warp, _nv_gates_open
    from tinygrad.uop.ops import UOp
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    with Context(DEV="PYTHON"), mock.patch.object(nv_dense, "warp_reduce", _emulated_warp_reduce_one_warp), \
         mock.patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__):  # the census tests cache a real shuffle
      b = self._block(shexp=True)
      x = Tensor(np.random.default_rng(6).standard_normal((1, 1, 256)).astype(np.float32)).realize()
      with _nv_gates_open(), Context(NV_ACT_DECODE_WARPS=0, NV_EXPERT_GEMV=0, NV_GEMV_ROWS=1), \
           mock.patch.object(nv_quant, "warp_reduce", _emulated_warp_reduce_one_warp), mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a):
        with Context(NV_SHEXP_ACT=0): want = b._feed_forward(x).numpy()
        got = b._feed_forward(x).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3 * np.abs(want).max())
    on, off = self._names(self._block(shexp=True)), self._names(self._block(shexp=True), NV_SHEXP_ACT=0)
    self.assertEqual(on.count("ffn_act_q8_nv"), 1)  # shared expert's (routed experts' folded into linear_q4_k_nv_exp_gu by Q4.22 #1)
    self.assertEqual(off.count("ffn_act_q8_nv"), 0)
    self.assertEqual(len(off) - len(on), 2)

  def test_shared_expert_act_stays_off_prefill_chunks(self):
    """Q4.14: a concrete chunk wider than NV_SMALL_T whose shared-expert gemms left IMMA k-first partials (C, tokens, hidden) must not take the
    decode-only ffn_act_q8 (it read them as (tokens, hidden, C)): NV_SHEXP_ACT on or off, the same ffn_act_q8 calls"""
    from tinygrad import Context
    from test.unit.test_llm_nv_quant import _decode_census
    from test.unit.test_qwen4_prefill_experts import TestSharedExpertFold
    from test.unit.test_qwen4_prefill_glue import _prefill_gates_open
    b = self._block(shexp=True)
    b.ffn_gate_shexp, b.ffn_up_shexp, _ = TestSharedExpertFold()._pair(np.random.default_rng(2))
    b.ffn_down_shexp.imma_q8_0, b.nv_shexp_gate_up = True, None
    real = nv_model.ffn_act_q8
    def calls(**ctx) -> list:
      seen: list = []
      def spy(*a, **k):
        seen.append((tuple(a[0].shape), a[2:]))
        return real(*a, **k)
      with mock.patch.object(nv_model, "ffn_act_q8", spy), _prefill_gates_open(), Context(**ctx):
        _decode_census(b._feed_forward(Tensor.empty(1, 128, 256, dtype=dtypes.float16)))
      return seen
    self.assertEqual(calls(), calls(NV_SHEXP_ACT=0))

  def test_decode_takes_the_expert_gemv(self):
    names = self._names(self._block())
    self.assertEqual(names.count("linear_q4_k_nv_exp_gu"), 1)
    self.assertEqual(names.count("linear_q4_k_nv_exp"), 1)
    self.assertEqual(names.count("ffn_act_q8_nv"), 0)
    unfused = self._names(self._block(), NV_EXPERT_GATE_UP_FOLD=0)
    self.assertEqual(unfused.count("linear_q4_k_nv_exp"), 3)
    self.assertEqual(unfused.count("ffn_act_q8_nv"), 1)
    for T, ctx, b in ((1, {"NV_EXPERT_GEMV": 0}, self._block()), (8, {}, self._block()), (1, {}, self._block(prepare=False))):
      with self.subTest(T=T, ctx=ctx):
        got = self._names(b, T, **ctx)
        self.assertNotIn("linear_q4_k_nv_exp", got)
        self.assertNotIn("linear_q4_k_nv_exp_gu", got)

@unittest.skipIf(__import__("sys").version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCAttnPrep(unittest.TestCase):
  """HCTransformerBlock: attn_prep_nv (one kernel: q/k norms, rope, gate split, KV_INT4 store) feeds the QSA gather-form attention
  (_sparse_attention) at decode/VERIFY steps -- on the PYTHON emulator against NV_ATTN_PREP=0, plain projections, sparse regime"""
  def _run(self, T:int, start:int, prep:bool, qsa_attn:bool=False):
    from unittest.mock import patch
    from tinygrad import Context
    from tinygrad.uop.ops import Ops, KernelInfo
    from tinygrad.llm import model
    from tinygrad.llm.model import HCTransformerBlock, precompute_freqs_cis
    from tinygrad.llm.kernels import nv_attn_prep
    from test.unit.test_llm_nv_attn import _emulated_shfl
    dev, rng = "PYTHON", np.random.default_rng(7)
    def f32(*shape, lo=None, hi=None, s=0.2):
      a = rng.uniform(lo, hi, shape) if lo is not None else rng.standard_normal(shape) * s
      return Tensor(a.astype(np.float32), device=dev).contiguous().realize()
    cfg = TransformerConfig(num_blocks=1, dim=64, hidden_dim=128, n_heads=4, n_kv_heads=2, norm_eps=1e-6, vocab_size=8, head_dim=64,
                            rope_theta=10000.0, rope_dim=32, v_head_dim=64, max_context=128, qk_norm=64, attn_output_gate=True, hc=4, hc_rank=8,
                            indexer_heads=2, indexer_head_dim=32, indexer_top_k=8, compress_ratio=4)
    b = HCTransformerBlock(cfg)
    for lin, out_f, in_f in ((b.attn_q, 512, 64), (b.attn_k, 128, 64), (b.attn_v, 128, 64), (b.attn_output, 64, 256),
                             (b.indexer.q_proj, 64, 64), (b.indexer.k_proj, 32, 64)):
      lin.weight = f32(out_f, in_f)
    b.attn_q_norm.weight, b.attn_k_norm.weight = f32(64, lo=0.5, hi=1.5), f32(64, lo=0.5, hi=1.5)
    b.indexer.q_norm.weight, b.indexer.k_norm.weight = f32(32, lo=0.5, hi=1.5), f32(32, lo=0.5, hi=1.5)
    with patch.object(model, "nv_quant_supported", lambda d: True): b.prepare_nv_norms()
    self.assertIsNotNone(b.nv_qk_norm_weights)
    b.freqs_cis = precompute_freqs_cis(32, 128, 10000.0, device=dev).realize()
    b.cache_kv = Tensor(rng.integers(0, 256, (2, 1, 2, 128, 32), dtype=np.uint8), device=dev).contiguous().realize()
    b.cache_kv_scale = Tensor(rng.uniform(0.01, 0.2, (2, 1, 2, 128, 2)).astype(np.float16), device=dev).contiguous().realize()
    b.indexer.init_state(128, dev)
    b.indexer.k_raw, b.indexer.k_pool = f32(*b.indexer.k_raw.shape, s=1.0), f32(*b.indexer.k_pool.shape, s=1.0)
    x = f32(1, T, 64, s=1.0)
    from tinygrad.llm.kernels import nv, nv_qsa
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    with patch.object(model, "nv_decode_attention_ok", lambda *a: True), patch.object(nv_attn_prep, "_shfl", _emulated_shfl(2)), \
         patch.object(nv_attn_prep, "_attn_prep_kernel", nv_attn_prep._attn_prep_kernel.__wrapped__), \
         patch.object(nv, "warp_reduce", _emulated_warp_reduce), patch.object(nv_qsa, "_qsa_attn_kernel", nv_qsa._qsa_attn_kernel.__wrapped__), \
         Context(NV_ATTN_PREP=int(prep), NV_QSA_ATTN=int(qsa_attn), NV_QSA_ATTN_KEYS=4):
      out = b._attention(x, start)
      names = {u.arg.name for u in out.uop.toposort() if u.op is Ops.SINK and isinstance(u.arg, KernelInfo)}
      self.assertEqual(prep, "attn_prep_nv" in names)
      self.assertEqual(qsa_attn, "qsa_attn_nv" in names)
      out = out.numpy()
    return out, b.cache_kv.numpy()

  def test_matches_generic_sparse_attention(self):
    for T, start in ((1, 61), (3, 90)):
      with self.subTest(T=T, start=start):
        (out_a, kv_a), (out_b, kv_b) = self._run(T, start, True), self._run(T, start, False)
        np.testing.assert_allclose(out_a, out_b, rtol=1e-4, atol=1e-4)
        self.assertLessEqual(int((kv_a != kv_b).sum()), 2, "only exact-tie rounding flips in the stored rows")

  def test_qsa_attn_matches_generic_gather(self):
    """Q4.6a: qsa_attn_nv's partials (4 rows per warp here: several slots, some all-invalid) merged == the generic gathered attention"""
    for T, start in ((1, 61), (3, 90), (2, 5)):
      with self.subTest(T=T, start=start):
        (out_a, _), (out_b, _) = self._run(T, start, True, qsa_attn=True), self._run(T, start, True)
        np.testing.assert_allclose(out_a, out_b, rtol=1e-4, atol=1e-5)

@unittest.skipIf(__import__("sys").version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCMixer(unittest.TestCase):
  """HCMixer at a decode/VERIFY step: hc_norm_q8 -> down q8 gemv -> hc_lo_q8 -> up q8 gemv -> hc_mix_q8 (kernels/nv_hc.py), executed on the
  PYTHON emulator (shuffles as shared exchanges, dp4a emulated) against NV_HC_MIX=0 (the generic mixer, same q8 gemvs): ~1 % (q8
  activations); the kernels against numpy; the sm_86 render; the routing"""
  DIM, HC, RANK = 128, 4, 32
  def _mixer(self, inject:bool=True):
    from tinygrad.llm.model import HCMixer
    m = HCMixer(self.DIM, self.HC, self.RANK, 1e-6, inject=inject)
    rng = np.random.default_rng(0)
    for lin, rows, cols in ((m.down, self.RANK + (self.HC if inject else 0), self.HC * self.DIM), (m.up, self.HC * self.DIM, self.RANK)):
      lin.set_quantized(ggml_data_to_tensor(_raw(rng, rows, cols, Q8_0), rows * cols, Q8_0).reshape(rows, cols))
    m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, self.HC * self.DIM).astype(np.float32)).realize()
    with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
    return m

  def _emulated(self):
    import contextlib
    from tinygrad import Context
    from tinygrad.uop.ops import UOp
    from tinygrad.llm.kernels import nv_quant, nv_hc
    from test.unit.test_llm_nv_quant import _emulated_warp_reduce_one_warp, _nv_gates_open
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    st = contextlib.ExitStack()
    st.enter_context(_nv_gates_open())
    st.enter_context(mock.patch.object(nv_quant, "warp_reduce", _emulated_warp_reduce_one_warp))
    st.enter_context(mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a))
    st.enter_context(mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce))
    for k in ("_hc_norm_q8_kernel", "_hc_lo_q8_kernel", "_hc_mix_q8_kernel"):  # bypass the caches: the patched shuffle is read at build
      st.enter_context(mock.patch.object(nv_hc, k, getattr(nv_hc, k).__wrapped__))
    st.enter_context(Context(NV_GEMV_ROWS=1))
    return st

  def test_matches_generic_on_emulator(self):
    from tinygrad import Context
    for T, inject, fp16 in ((1, True, False), (2, True, True), (1, False, False)):
      with self.subTest(T=T, inject=inject, fp16=fp16), Context(DEV="PYTHON"):
        m = self._mixer(inject)
        res = Tensor(np.random.default_rng(T).standard_normal((1, T, self.HC * self.DIM)).astype(np.float32)).realize()
        with self._emulated():
          with Context(NV_HC_MIX=0): want, want_inj = m(res, fp16)
          want, want_inj = want.numpy(), None if want_inj is None else want_inj.numpy()
          got, got_inj = m(res, fp16)
          self.assertEqual(got.dtype, dtypes.float16 if fp16 else dtypes.float32)
          got, got_inj = got.numpy(), None if got_inj is None else got_inj.numpy()
        self.assertFalse(np.array_equal(got, want), "the NV mixer did not run")
        np.testing.assert_allclose(got, want, rtol=0.05, atol=0.03 * np.abs(want).max())
        if inject: np.testing.assert_allclose(got_inj, want_inj, rtol=1e-5, atol=1e-6)
        else: self.assertIsNone(got_inj)

  def test_kernels_match_numpy(self):
    """the three kernels alone on the emulator, at the real geometry (dim 2048: 32 warps x 2 virtual warps) and the test one"""
    from tinygrad import Context
    from tinygrad.llm.kernels import nv_hc
    def deq(q, s): return (q.view(np.int8).reshape(*s.shape, 32) * s[..., None]).reshape(s.shape[0], -1)
    for T, dim, rank, C in ((1, 2048, 256, 8), (3, 128, 32, 2)):
      with self.subTest(dim=dim, T=T), Context(DEV="PYTHON"), self._emulated():
        rng, hc = np.random.default_rng(dim), self.HC
        res, w = rng.standard_normal((T, hc*dim)).astype(np.float32), rng.uniform(.5, 1.5, hc*dim).astype(np.float32)
        xs = res.reshape(T, hc, dim)
        inv = 1 / np.sqrt((xs*xs).mean(-1) + 1e-6)
        xn = (xs*inv[..., None]).reshape(T, -1) * w
        q, s, iv = (t.numpy() for t in nv_hc.hc_norm_q8(Tensor(res), Tensor(w), hc, 1e-6))
        np.testing.assert_allclose(iv, inv, rtol=1e-6)
        np.testing.assert_array_less(np.abs(deq(q, s) - xn), s.repeat(32, -1) * 0.5001)
        pd = rng.standard_normal((T, rank + hc, C)).astype(np.float32)
        lo = pd.sum(-1) / hc
        q, s, inj = (t.numpy() for t in nv_hc.hc_lo_q8(Tensor(pd), rank, hc))
        np.testing.assert_allclose(inj, lo[:, rank:], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_less(np.abs(deq(q, s) - lo[:, :rank] / (1 + np.exp(-lo[:, :rank]))), s.repeat(32, -1) * 0.5001)
        pg = rng.standard_normal((T, hc*dim, 1)).astype(np.float32)
        mixed = (xn / (1 + np.exp(-pg[..., 0]))).reshape(T, hc, dim).mean(1)
        m, q, s = (t.numpy() for t in nv_hc.hc_mix_q8(Tensor(res), Tensor(inv.astype(np.float32)), Tensor(w), Tensor(pg), hc)[:3])
        np.testing.assert_allclose(m, mixed, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_less(np.abs(deq(q, s) - mixed), s.repeat(32, -1) * 0.5001)

  def test_renders_for_sm86(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.uop.ops import UOp
    from tinygrad.llm.kernels import nv_hc
    def ph(shape, dt, slot): return UOp.placeholder(shape, dt, slot=slot)
    f32, u32, f16 = dtypes.float32, dtypes.uint32, dtypes.float16
    T, hc, dim, rank = 1, 4, 2048, 256
    sinks = [nv_hc._hc_norm_q8_kernel(ph((T, hc*dim//32, 8), u32, 0), ph((T, hc*dim//32), f32, 1), ph((T, hc), f32, 2), ph((T, hc*dim), f32, 3),
                                      ph((hc*dim,), f32, 4), tokens=T, hc=hc, dim=dim, eps=1e-6),
             nv_hc._hc_lo_q8_kernel(ph((T, rank//32, 8), u32, 0), ph((T, rank//32), f32, 1), ph((T, rank+hc, 8), f32, 2), ph((T, hc), f32, 3),
                                    tokens=T, rank=rank, n_inject=hc, hc=hc, C=8),
             nv_hc._hc_mix_q8_kernel(ph((T, dim), f32, 0), ph((T, dim//32, 8), u32, 1), ph((T, dim//32), f32, 2), ph((T, hc*dim), f32, 3),
                                     ph((T, hc), f32, 4), ph((hc*dim,), f32, 5), ph((T, hc*dim, 1), f32, 6), ph((T, dim), f16, 7), tokens=T, hc=hc,
                                     dim=dim, C=1)]
    # pinned: the lane (the AxisType.WARP range) is threadIdx.x, and the gated stores (wsum, inv, inject) keep their `if`
    pins = {"hc_norm_q8_nv": "3fa6a95fffef102556a38efbc0857cf5", "hc_lo_q8_nv": "0c3c74078319479de09de75cba02b3ca",
            "hc_mix_q8_nv": "29a8d706a1bb01d91905e9aac0f65a9a"}
    for sink in sinks:
      src = _render_cuda(sink)
      with self.subTest(kernel=sink.arg.name):
        self.assertIn("int lidx0 = threadIdx.x; /* 32 */", src)
        self.assertIn("__shfl_xor_sync", src)
        if sink.arg.name != "hc_mix_q8_nv": self.assertIn("if (", src)
        self.assertEqual(hashlib.md5(src.encode()).hexdigest(), pins[sink.arg.name])

  def test_every_parameter_bound(self):
    """the jit's graph runner (engine/jit.py GraphRunner -> HCQGraph fill_kernargs) binds a call's buffers to the kernel's parameters by
    POSITION, the eager runner by ProgramInfo.globals; the renderer drops a parameter nothing loads or stores. A dropped parameter before a
    used one shifts every later buffer on the card only (12-04: the final mixer's unused inject slot fed hc_lo the 4-byte inject buffer as
    its partials -> NaN logits; the emulator runs eagerly and never saw it). Every variant: globals == all its parameters."""
    from tinygrad.uop.ops import UOp
    from tinygrad.codegen import full_rewrite_to_sink, ProgramInfo
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    from tinygrad.llm.kernels import nv_hc
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None): r = CUDARenderer(DEV.target("NV", arch="sm_86"))
    def ph(shape, dt, slot): return UOp.placeholder(shape, dt, slot=slot)
    f32, u32, f16 = dtypes.float32, dtypes.uint32, dtypes.float16
    hc, dim, rank = 4, 2048, 256
    for T in (1, 3):
      norm = nv_hc._hc_norm_q8_kernel(ph((T, hc*dim//32, 8), u32, 0), ph((T, hc*dim//32), f32, 1), ph((T, hc), f32, 2), ph((T, hc*dim), f32, 3),
                                      ph((hc*dim,), f32, 4), tokens=T, hc=hc, dim=dim, eps=1e-6)
      los = [nv_hc._hc_lo_q8_kernel(ph((T, rank//32, 8), u32, 0), ph((T, rank//32), f32, 1), ph((T, rank+n, 8), f32, 2),
                                    *([ph((T, n), f32, 3)] if n else []), tokens=T, rank=rank, n_inject=n, hc=hc, C=8) for n in (hc, 0)]
      mixes = [nv_hc._hc_mix_q8_kernel(ph((T, dim), f32, 0), ph((T, dim//32, 8), u32, 1), ph((T, dim//32), f32, 2), ph((T, hc*dim), f32, 3),
                                       ph((T, hc), f32, 4), ph((hc*dim,), f32, 5), ph((T, hc*dim, 1), f32, 6),
                                       *([ph((T, dim), f16, 7)] if fp16 else []), tokens=T, hc=hc, dim=dim, C=1) for fp16 in (True, False)]
      for sink, n in zip([norm, *los, *mixes], (5, 4, 3, 8, 7)):
        with self.subTest(T=T, kernel=sink.arg.name, params=n):
          self.assertEqual(ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals, tuple(range(n)))

  def test_routing(self):
    from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
    from tinygrad import Context
    m = self._mixer()
    def names(T:int, **ctx) -> list[str]:
      with _nv_gates_open(), Context(**ctx): return _decode_census(m(Tensor.empty(1, T, self.HC * self.DIM))[0].contiguous())
    on = names(1)
    for k in ("hc_norm_q8_nv", "hc_lo_q8_nv", "hc_mix_q8_nv"): self.assertEqual(on.count(k), 1, on)
    for T, ctx in ((1, {"NV_HC_MIX": 0}), (8, {})):
      with self.subTest(T=T, ctx=ctx): self.assertFalse([k for k in names(T, **ctx) if k.startswith("hc_")])

def _bound_globals(sink) -> tuple[int, ...]:
  from tinygrad.codegen import full_rewrite_to_sink, ProgramInfo
  from tinygrad.renderer.cstyle import CUDARenderer
  from tinygrad.helpers import DEV
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None): r = CUDARenderer(DEV.target("NV", arch="sm_86"))
  return ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals

def _ph(shape, dt, slot):
  from tinygrad.uop.ops import UOp
  return UOp.placeholder(shape, dt, slot=slot)

@unittest.skipIf(__import__("sys").version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestQ46aKernels(unittest.TestCase):
  """Q4.6a: moe_route_nv (pairwise_topk + softmax over the k + the shared-expert gate) and hc_norm_q8's combine variant, on the PYTHON
  emulator against numpy; every parameter bound (the jit binds by position); the sm_86 render"""
  def _emulated(self):
    import contextlib
    from tinygrad.llm.kernels import nv_hc
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    st = contextlib.ExitStack()
    st.enter_context(mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce))
    for k in ("_hc_norm_q8_kernel", "_moe_route_kernel"): st.enter_context(mock.patch.object(nv_hc, k, getattr(nv_hc, k).__wrapped__))
    return st

  def test_route_matches_numpy(self):
    from tinygrad import Context
    from tinygrad.llm.kernels import nv_hc
    for tokens, E, k, D in ((1, 64, 8, 128), (3, 32, 4, 64)):
      with self.subTest(tokens=tokens, E=E), Context(DEV="PYTHON"), self._emulated():
        rng = np.random.default_rng(E)
        logits = np.round(rng.standard_normal((tokens, E)), 1).astype(np.float32)  # rounded: ties at the k-th place happen
        x, w = rng.standard_normal((tokens, D)).astype(np.float32), rng.standard_normal(D).astype(np.float32)
        sel, probs, sg = (t.numpy() for t in nv_hc.moe_route(Tensor(logits), Tensor(x), Tensor(w), k))
        for t in range(tokens):
          lt = logits[t]
          i = np.arange(E)
          rank = ((lt[:, None] > lt[None, :]) | ((lt[:, None] == lt[None, :]) & (i[:, None] < i[None, :]))).sum(1)
          want = np.argsort(rank)[E - k:]  # pairwise_topk: ascending rank, the top k last
          np.testing.assert_array_equal(sel[t], want)
          g = lt[want]
          e = np.exp(g - g.max())
          np.testing.assert_allclose(probs[t], e / e.sum(), rtol=1e-6, atol=1e-7)
          np.testing.assert_allclose(sg[t, 0], 1 / (1 + np.exp(-(x[t] @ w))), rtol=1e-5)

  def test_combine_norm_matches_numpy(self):
    from tinygrad import Context
    from tinygrad.llm.kernels import nv_hc
    def deq(q, s): return (q.view(np.int8).reshape(*s.shape, 32) * s[..., None]).reshape(s.shape[0], -1)
    for T, dim, C in ((1, 2048, 2), (3, 128, 4)):
      with self.subTest(T=T, dim=dim), Context(DEV="PYTHON"), self._emulated():
        rng, hc = np.random.default_rng(dim), 4
        res, w = rng.standard_normal((T, hc*dim)).astype(np.float32), rng.uniform(.5, 1.5, hc*dim).astype(np.float32)
        y, inj = rng.standard_normal((T, dim, C)).astype(np.float32), rng.standard_normal((T, hc)).astype(np.float32)
        new = (res.reshape(T, hc, dim) + y.sum(-1)[:, None, :] * (2 / (1 + np.exp(-inj)))[..., None]).reshape(T, -1)
        h, q, s, iv = (t.numpy() for t in nv_hc.hc_combine_norm_q8(Tensor(res), Tensor(y), Tensor(inj), Tensor(w), hc, 1e-6))
        np.testing.assert_allclose(h, new, rtol=1e-6, atol=1e-6)
        xs = new.reshape(T, hc, dim)
        inv = 1 / np.sqrt((xs*xs).mean(-1) + 1e-6)
        np.testing.assert_allclose(iv, inv, rtol=1e-5)
        np.testing.assert_array_less(np.abs(deq(q, s) - (xs*inv[..., None]).reshape(T, -1) * w), s.repeat(32, -1) * 0.5001)

  def test_every_parameter_bound_and_renders(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels import nv_hc
    f32, u32, i32 = dtypes.float32, dtypes.uint32, dtypes.int32
    hc, dim = 4, 2048
    for T in (1, 3):
      norm = nv_hc._hc_norm_q8_kernel(_ph((T, hc*dim//32, 8), u32, 0), _ph((T, hc*dim//32), f32, 1), _ph((T, hc), f32, 2),
                                      _ph((T, hc*dim), f32, 3), _ph((hc*dim,), f32, 4), _ph((T, hc*dim), f32, 5), _ph((T, dim, 4), f32, 6),
                                      _ph((T, hc), f32, 7), tokens=T, hc=hc, dim=dim, eps=1e-6)
      route = nv_hc._moe_route_kernel(_ph((T, 8), i32, 0), _ph((T, 8), f32, 1), _ph((T, 1), f32, 2), _ph((T, 256), f32, 3),
                                      _ph((T, dim), f32, 4), _ph((dim,), f32, 5), tokens=T, experts=256, k=8, dim=dim)
      from tinygrad.llm.kernels import nv_qsa
      S, slots = 2051, 36
      attn = nv_qsa._qsa_attn_kernel(_ph((1, 16*T, slots, 256), f32, 0), _ph((1, 16*T, slots, 2), f32, 1), _ph((1, 16, T, 256), f32, 2),
                                     _ph((2, 1, 2, 4096, 128), dtypes.uint8, 3), _ph((2, 1, 2, 4096, 8), dtypes.float16, 4),
                                     _ph((T, S), i32, 5), _ph((T, S), dtypes.bool, 6), keys=64)
      for sink, n in ((norm, 8), (route, 6), (attn, 7)):
        with self.subTest(T=T, kernel=sink.arg.name):
          self.assertEqual(_bound_globals(sink), tuple(range(n)))
          src = _render_cuda(sink)
          self.assertIn("int lidx0 = threadIdx.x; /* 32 */", src)
          self.assertIn("__shfl_xor_sync", src)
          if sink is route: self.assertIn("__syncthreads", src)

@unittest.skipIf(__import__("sys").version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCUpMix(unittest.TestCase):
  """Q4.8a: hc_up_mix_nv (hc_lo_q8 + the up gemv + hc_mix_q8 in one launch) at the real rank (256) on the PYTHON emulator against
  NV_HC_UP_MIX=0 -- bit-identical mixed, its q8 and the inject logits; every parameter bound; the sm_86 render; the routing"""
  DIM, HC, RANK = 128, 4, 256
  def _mixer(self, inject:bool, up_type:int):
    from tinygrad.llm.model import HCMixer
    m = HCMixer(self.DIM, self.HC, self.RANK, 1e-6, inject=inject)
    rng = np.random.default_rng(1)
    down_rows = self.RANK + (self.HC if inject else 0)
    for lin, rows, cols, t in ((m.down, down_rows, self.HC * self.DIM, Q8_0), (m.up, self.HC * self.DIM, self.RANK, up_type)):
      lin.set_quantized(ggml_data_to_tensor(_raw(rng, rows, cols, t), rows * cols, t).reshape(rows, cols))
    m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, self.HC * self.DIM).astype(np.float32)).realize()
    with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
    return m

  def _emulated(self):
    from tinygrad.llm.kernels import nv_hc
    st = TestHCMixer._emulated(self)
    st.enter_context(mock.patch.object(nv_hc, "_hc_up_mix_kernel", nv_hc._hc_up_mix_kernel.__wrapped__))
    st.enter_context(mock.patch.object(nv_hc, "_sum8", self._emulated_sum8))
    return st

  @staticmethod
  def _emulated_sum8(val):
    """_sum8 on the emulator: the first add reads the lane's own value back from the exchange buffer, as __fadd_rn keeps it from fusing with
    the dot's last multiply (the emulator fuses a*b+c into one MULACC: one rounding, as an nvcc fma would)"""
    from tinygrad.uop.ops import Ops, AxisType
    from tinygrad.dtype import AddrSpace
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce, _emu_slot
    rngs = {u.arg[-1]: u for u in val.toposort() if u.op is Ops.RANGE}
    tid = rngs[AxisType.LOCAL] * 32 + rngs[AxisType.WARP]
    buf = UOp.placeholder((rngs[AxisType.LOCAL].src[0].arg * 32,), dtypes.float32, slot=next(_emu_slot), addrspace=AddrSpace.LOCAL)
    ex = buf.after(buf[tid].store(val))
    return _emulated_warp_reduce(ex[tid].load() + ex[tid + 4 - (tid // 4) % 2 * 8].load(), offsets=(2, 1))

  def test_matches_three_kernels_on_emulator(self):
    from tinygrad import Context
    from tinygrad.llm.kernels.nv_quant import q8_quantize
    from tinygrad.uop.ops import Ops
    for T, inject, fp16, up_type in ((1, True, False, Q6_K), (2, True, True, Q8_0), (1, False, False, Q6_K)):
      with self.subTest(T=T, inject=inject, fp16=fp16, up_type=up_type), Context(DEV="PYTHON"):
        m = self._mixer(inject, up_type)
        res = Tensor(np.random.default_rng(T).standard_normal((1, T, self.HC * self.DIM)).astype(np.float32)).realize()
        outs = []
        for on in (0, 1):
          with self._emulated(), Context(NV_HC_UP_MIX=on):
            mixed, inj = m(res, fp16)
            self.assertEqual(bool(on), any(u.op is Ops.SINK and getattr(u.arg, "name", "") == "hc_up_mix_nv" for u in mixed.uop.toposort()))
            q, s = q8_quantize(mixed, T, self.DIM)  # the q8 the kernel registered for the block's consumers
            outs.append([t.numpy() for t in (mixed, q, s, *([] if inj is None else [inj]))])
        self.assertEqual(len(outs[0]), 3 + inject)
        for a, b in zip(*outs): np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(outs[1][0].astype(np.float32)).all() and np.abs(outs[1][0]).max() > 0)

  def test_routing(self):
    from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
    from tinygrad import Context
    m = self._mixer(True, Q6_K)
    def names(T:int, **ctx) -> list[str]:
      with _nv_gates_open(), Context(**ctx): return _decode_census(m(Tensor.empty(1, T, self.HC * self.DIM))[0].contiguous())
    on, off = names(1), names(1, NV_HC_UP_MIX=0)
    self.assertEqual([k for k in on if k.startswith(("hc_", "linear_"))], ["hc_norm_q8_nv", "linear_q8_0_nv", "hc_up_mix_nv"], on)
    for k in ("hc_lo_q8_nv", "linear_q6_nv", "hc_mix_q8_nv"): self.assertEqual(off.count(k), 1, off)
    self.assertEqual(len(off) - len(on), 2)

  def test_every_parameter_bound_and_renders(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels import nv_hc
    f32, u32, f16, u8, u16 = dtypes.float32, dtypes.uint32, dtypes.float16, dtypes.uint8, dtypes.uint16
    hc, dim, rank = 4, 2048, 256
    for T, fp16, n_inject, up_type in ((1, True, hc, Q6_K), (3, False, hc, Q8_0), (1, False, 0, Q8_0), (2, True, 0, Q6_K)):
      raw = _ph((hc*dim*210//2,), u16, 4) if up_type == Q6_K else _ph((hc*dim*rank//32*34,), u8, 4)
      ps = [_ph((T, dim), f32, 0), _ph((T, dim//32, 8), u32, 1), _ph((T, dim//32), f32, 2), _ph((T, rank+n_inject, 8), f32, 3), raw,
            _ph((T, hc*dim), f32, 5), _ph((T, hc), f32, 6), _ph((hc*dim,), f32, 7)]
      if fp16: ps.append(_ph((T, dim), f16, len(ps)))
      if n_inject: ps.append(_ph((T, n_inject), f32, len(ps)))
      sink = nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=up_type, n_inject=n_inject, fp16=fp16)
      with self.subTest(T=T, fp16=fp16, n_inject=n_inject, up_type=up_type):
        self.assertEqual(_bound_globals(sink), tuple(range(len(ps))))
        src = _render_cuda(sink)
        for frag in ("int lidx0 = threadIdx.x; /* 32 */", "__shfl_xor_sync", "__fadd_rn", "__syncthreads", "__dp4a"): self.assertIn(frag, src)

if __name__ == "__main__":
  unittest.main()

@unittest.skipIf(__import__("sys").version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestQSAPrep(unittest.TestCase):
  """Q4.6a: QSAIndexer._write_and_query at decode/VERIFY runs -- qsa_prep_nv (NV_QSA_PREP) and the fused fp16 [q; k] projection that also
  stores the raw keys (NV_QSA_PROJ) -- on the PYTHON emulator against the generic graph, two consecutive runs (the second reads the
  first's raw keys). Weights and x are fp16-representable, so the fp16 gemv sees the same values the generic fp32 reduce does."""
  def _run(self, mode:str, compact:int=1):
    from unittest.mock import patch
    from tinygrad import Context
    from tinygrad.llm.qsa import QSAIndexer
    from tinygrad.llm.kernels import nv_attn_prep, nv_dense, nv_qsa
    from tinygrad.llm.kernels.nv_hc import register_fp16_copy
    from tinygrad.uop.ops import Ops, KernelInfo
    from test.unit.test_llm_nv_attn import _emulated_shfl
    from test.unit.test_llm_nv_gdn_prep import _emulated_warp_reduce
    dev, rng = "PYTHON", np.random.default_rng(11)
    def f16v(*shape, s=0.2): return Tensor((rng.standard_normal(shape) * s).astype(np.float16).astype(np.float32), device=dev).contiguous().realize()
    ix = QSAIndexer(128, n_heads=2, head_dim=64, rope_dim=64, rope_theta=10000.0, pool=4, top_k=16)
    ix.q_proj.weight, ix.k_proj.weight = f16v(128, 128), f16v(64, 128)
    ix.q_norm.weight = Tensor(rng.uniform(0.5, 1.5, 64).astype(np.float32), device=dev).realize()
    ix.k_norm.weight = Tensor(rng.uniform(0.5, 1.5, 64).astype(np.float32), device=dev).realize()
    with Context(QSA_STATE_COMPACT=compact): ix.init_state(64, dev, max_chunk=8)
    ix.k_raw, ix.k_pool = f16v(*ix.k_raw.shape, s=1.0), f16v(*ix.k_pool.shape, s=1.0).cast(ix.k_pool.dtype).contiguous().realize()
    if mode != "generic": ix.prepare_nv()
    pos = Tensor.arange(80, dtype=dtypes.int32).clone(dev).realize()
    outs = []
    with patch.object(nv_attn_prep, "_shfl", _emulated_shfl(2)), patch.object(nv_qsa, "_qsa_prep_kernel", nv_qsa._qsa_prep_kernel.__wrapped__), \
         patch.object(nv_dense, "warp_reduce", _emulated_warp_reduce), \
         patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__), Context(NV_QSA_PROJ=int(mode == "proj")):
      for T, start in ((1, 9), (3, 10), (3, 13), (1, 16)):  # Q4.8c: a pool completed mid-run, the 16-row compact ring wrapped
        x = f16v(1, T, 128, s=1.0)
        if mode == "proj": register_fp16_copy(x, x.half().contiguous())
        k_pool, q, _ = ix._write_and_query(x, start, pos, 0, nv=mode != "generic")
        names = {u.arg.name for u in q.uop.toposort() if u.op is Ops.SINK and isinstance(u.arg, KernelInfo)}
        self.assertEqual(mode != "generic", "qsa_prep_nv" in names)
        self.assertEqual(mode == "proj", "linear_f16_gemv_nv" in names)
        Tensor.realize(q, k_pool)  # the stores land in ix.k_raw / ix.k_pool's own buffers
        outs.append(q.numpy())
    return outs, ix.k_raw.numpy()[:16], ix.k_pool.float().numpy()[:16]

  def test_matches_generic(self):
    for compact in (0, 1):
      gq, graw, gpool = self._run("generic", compact)
      for mode in ("prep", "proj"):
        with self.subTest(mode=mode, compact=compact):
          q, raw, pool = self._run(mode, compact)
          for a, b in zip(q, gq): np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
          np.testing.assert_allclose(raw, graw, rtol=1e-5, atol=1e-6)
          np.testing.assert_allclose(pool, gpool, rtol=1e-3 if compact else 1e-4, atol=1e-3 if compact else 1e-5)

  def test_every_parameter_bound_and_renders(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels import nv_qsa
    f32 = dtypes.float32
    for store_k, compact in ((False, False), (True, False), (False, True), (True, True)):
      with self.subTest(store_k=store_k, compact=compact):
        kp, kr = (_ph((16512, 128), dtypes.float16, 1), _ph((1024, 128), f32, 2)) if compact else \
          (_ph((66048, 128), f32, 1), _ph((66051, 128), f32, 2))
        sink = nv_qsa._qsa_prep_kernel(_ph((3, 4, 128), f32, 0), kp, kr,
                                       _ph((3, 640 if store_k else 512), f32, 3), _ph((128,), f32, 4), _ph((128,), f32, 5), _ph((32,), f32, 6),
                                       start_pos=5, rope_delta=0, pool=4, eps_q=1e-6, eps_k=1e-6, store_k=store_k, compact=compact)
        self.assertEqual(_bound_globals(sink), tuple(range(7)))
        src = _render_cuda(sink)
        self.assertIn("__shfl_sync", src)  # the butterfly: nv_attn._shfl from lane ^ off
        self.assertIn("if (", src)          # the k_pool (and raw key) stores issued from warp 0 only
