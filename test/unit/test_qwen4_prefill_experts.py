"""Q4.5a: qwen4exp's routed experts in a prefill chunk as expert-grouped NV q8 gemms (nv_quant._grouped_linear, expert_order,
FFNBlock._nv_experts_prefill). CPU / PYTHON emulator / NULL renders only: the NV gates are mocked open, nothing touches a device."""
import contextlib, functools, hashlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.uop.ops import UOp
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_dense
from tinygrad.llm.kernels.amd import Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL
from tinygrad.llm.model import TransformerConfig, FFNBlock, ExpertGating
from tinygrad.llm import model as nv_model
from test.unit.test_llm_nv_quant import TestKernelGraphAndRender, _decode_census, _nv_gates_open
from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
from test.unit.test_qwen4_expert_subwarp import _emu_subwarp_sum

def _emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
  return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))

def _emu_byte_perm(a:UOp, b:UOp, selectors:UOp) -> UOp:
  # nv_quant._nv_byte_perm's AMD-convention contract (v_perm_b32): selector byte-lane k picks byte k of b (k < 4) or byte k-4 of a
  a32, b32, sel = (x.cast(dtypes.uint32) for x in (a, b, selectors))
  def lane(i:int) -> UOp:
    k = (sel >> (8*i)) & 7
    return (k < 4).where((b32 >> (k*8)) & 0xff, (a32 >> ((k-4)*8)) & 0xff) << (8*i)
  return lane(0) | lane(1) | lane(2) | lane(3)

def _emu_prmt(x:UOp, y:UOp, selectors:UOp) -> UOp:
  # nv_quant._nv_prmt's CUDA contract: output byte n = byte (s_n & 7) of the 8-byte (x low, y high)
  x32, y32, sel = (v.cast(dtypes.uint32) for v in (x, y, selectors))
  def lane(i:int) -> UOp:
    k = (sel >> (4*i)) & 7
    return (((k < 4).where(x32, y32) >> ((k & 3)*8)) & 0xff) << (8*i)
  return lane(0) | lane(1) | lane(2) | lane(3)

@contextlib.contextmanager
def _emulated():
  # the shuffles as shared exchanges (one-warp and WARP+LOCAL layouts), dp4a in plain ops, the cached kernel builders bypassed
  with mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), mock.patch.object(nv_quant, "_nv_dp4a", _emu_dp4a), \
       mock.patch.object(nv_quant, "_nv_byte_perm", _emu_byte_perm), mock.patch.object(nv_quant, "_nv_prmt", _emu_prmt), \
       mock.patch.object(nv_quant, "_subwarp_sum", _emu_subwarp_sum), \
       mock.patch.object(nv_quant, "_quant_decode_kernel", nv_quant._quant_decode_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_ffn_act_q8_kernel", nv_quant._ffn_act_q8_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__):
    nv_quant._q8_quantize_cached.cache_clear()
    yield
  nv_quant._q8_quantize_cached.cache_clear()

def _sels(rng:np.random.Generator, E:int, S:int, pad:int) -> dict[str, np.ndarray]:
  """routed selections of S real slots + `pad` padding slots (expert E): random, every slot on one expert, experts left unused"""
  def with_pad(s:np.ndarray) -> np.ndarray: return np.concatenate([s, np.full(pad, E)]).astype(np.int32)
  return {"random": with_pad(rng.integers(0, E, S)), "one_expert": with_pad(np.full(S, E - 1)),
          "two_of_many": with_pad(rng.choice([1, E - 1], S))}

class TestExpertOrder(unittest.TestCase):
  def test_matches_stable_argsort(self):
    rng = np.random.default_rng(0)
    E = 6
    for S, pad in ((1, 0), (16, 9), (128, 0), (37, 91)):
      for name, sel in _sels(rng, E, S, pad).items():
        with self.subTest(S=S, pad=pad, sel=name):
          order, start = (t.numpy() for t in nv_quant.expert_order(Tensor(sel), E))
          np.testing.assert_array_equal(order, np.argsort(sel, kind="stable"))
          np.testing.assert_array_equal(start, np.searchsorted(np.sort(sel), np.arange(E + 1)))

class TestGroupedKernel(unittest.TestCase):
  """_grouped_linear == the decode expert gemv (_expert_decode_kernel, Q4.4c) slot by slot, bit for bit on the PYTHON emulator, for every
  expert format the two qwen4exp files use; padding slots are never written"""
  def _run(self, ggml_type:int, E:int, O:int, I:int, S:int, pad:int, act_div:int, rng:np.random.Generator, lut:int=0):
    shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, E*O, I)
    raw = rng.integers(0, 256, int(np.prod(shape)) * dtype.itemsize, dtype=np.uint8)
    raw[1::2] &= 0x3b  # finite fp16 scales
    g, St, A = I // 32, S + pad, (S + pad) // act_div
    xq, xd = rng.integers(0, 2**32, (A, g, 8), dtype=np.uint32), rng.standard_normal((A, g)).astype(np.float32)
    def P(a): return Tensor(a, device="PYTHON")
    w = P(raw).bitcast(dtype).reshape(shape)
    for name, sel in _sels(rng, E, S, pad).items():
      with self.subTest(ggml_type=ggml_type, O=O, I=I, S=S, pad=pad, act_div=act_div, sel=name), _emulated():
        order, start = (P(t.numpy()) for t in nv_quant.expert_order(Tensor(sel), E))
        fxn = functools.partial(nv_quant._grouped_expert_kernel, out_features=O, in_features=I, ggml_type=ggml_type, rows_per_warp=4,
                                act_div=act_div, experts=E, warps=2, iq4_lut=lut)
        C = (I + 1023) // 1024
        got = Tensor.custom_kernel(P(np.full((St, O, C), -7.0, np.float32)), w, P(xq), P(xd), order, start, fxn=fxn)[0].numpy()
        efxn = functools.partial(nv_quant._expert_decode_kernel, out_features=O, in_features=I, ggml_type=ggml_type, rows_per_warp=4,
                                 act_div=act_div, experts=E)
        real = sel[:S]
        want = Tensor.custom_kernel(Tensor.empty(S, O, C, device="PYTHON"), w, P(xq), P(xd), P(real), fxn=efxn)[0].numpy()
        if lut:  # Q4.8b: the decode gemv on the table decode too, against its _iq4_bytes self (want)
          lfxn = functools.partial(efxn, iq4_lut=1)
          np.testing.assert_array_equal(Tensor.custom_kernel(Tensor.empty(S, O, C, device="PYTHON"), w, P(xq), P(xd), P(real), fxn=lfxn)[0].numpy(),
                                        want)
        np.testing.assert_array_equal(got[:S], want)
        self.assertTrue((got[S:] == -7.0).all(), "a padding slot was written")
        self.assertTrue(np.isfinite(want).all() and np.abs(want).max() > 0)

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_formats_equal_decode_gemv(self):
    rng = np.random.default_rng(1)
    for ggml_type in (IQ4_XS, Q4_K, Q5_K, Q6_K):
      self._run(ggml_type, E=4, O=32, I=512, S=12, pad=4, act_div=2, rng=rng)  # gate/up shape: two slots per token
    self._run(Q4_K, E=3, O=16, I=2048, S=6, pad=0, act_div=1, rng=rng)  # two 32-group chunks (C=2), the down shape's act_div 1

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_iq4_table_decode_bit_identical(self):
    """Q4.8b (NV_EXPERT_IQ4_LUT): the grouped gemm and the decode gemv on _iq4_lut8 == the decode gemv on _iq4_bytes, bit for bit (random
    packed words: every nibble value in every position)"""
    rng = np.random.default_rng(5)
    for ggml_type in (IQ4_XS, IQ4_NL):
      self._run(ggml_type, E=4, O=32, I=512, S=12, pad=4, act_div=2, rng=rng, lut=1)

  def test_iq4_lut8_matches_kvalues(self):
    """_iq4_lut8 on single nibbles in every position (emulated prmt, plain ints): low word = byte i's low nibble, high word = its high"""
    from tinygrad.runtime.autogen.ggml_common import kvalues_iq4nl
    kv = [v & 0xff for v in kvalues_iq4nl]
    edge = np.array([0, 2**32-1, 0x88888888, 0x77777777], np.uint64)
    words = np.concatenate([np.random.default_rng(6).integers(0, 2**32, 64, dtype=np.uint64), edge])
    with mock.patch.object(nv_quant, "_nv_prmt", _emu_prmt):  # the emulated graph on a tensor of words, run on CPU
      lo, hi = (Tensor(u).numpy() for u in nv_quant._iq4_lut8(Tensor(words.astype(np.uint32)).uop))
    for word, l, h in zip(words.tolist(), lo.tolist(), hi.tolist()):
      nib = [(word >> (4*n)) & 0xf for n in range(8)]
      self.assertEqual(l, sum(kv[nib[2*i]] << (8*i) for i in range(4)), hex(word))
      self.assertEqual(h, sum(kv[nib[2*i+1]] << (8*i) for i in range(4)), hex(word))

class TestIQ4LutSwitch(unittest.TestCase):
  def test_knob(self):
    """NV_EXPERT_IQ4_LUT (default 1) reaches the expert kernels' cache key for IQ4_XS / IQ4_NL only; 0 = _iq4_bytes"""
    self.assertEqual([nv_quant._iq4_lut_knob(t) for t in (IQ4_XS, IQ4_NL, Q4_K, Q6_K)], [1, 1, 0, 0])
    with Context(NV_EXPERT_IQ4_LUT=0): self.assertEqual(nv_quant._iq4_lut_knob(IQ4_XS), 0)

class TestRenders(unittest.TestCase):
  E, S = 256, 1024
  GEOM = {IQ4_XS: (512, 2048, 128), Q4_K: (2048, 512, 1024), Q5_K: (512, 2048, 128), Q6_K: (2048, 512, 1024)}  # (out, in, act rows)

  def _sink(self, ggml_type:int, O:int, I:int, A:int, warps:int=4, iq4_lut:int=0) -> UOp:
    shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, self.E*O, I)
    ph = [UOp.placeholder((self.S, O, (I+1023)//1024), dtypes.float32, slot=0), UOp.placeholder(shape, dtype, slot=1),
          UOp.placeholder((A, I//32, 8), dtypes.uint32, slot=2), UOp.placeholder((A, I//32), dtypes.float32, slot=3),
          UOp.placeholder((self.S,), dtypes.int32, slot=4), UOp.placeholder((self.E+1,), dtypes.int32, slot=5)]
    return nv_quant._grouped_expert_kernel(*ph, out_features=O, in_features=I, ggml_type=ggml_type, rows_per_warp=4, act_div=self.S//A,
                                           experts=self.E, warps=warps, iq4_lut=iq4_lut)

  def test_renders_for_sm86(self):
    """the qwen4exp geometries: the lane is threadIdx.x, the weight words are loaded before the per-expert loop (gated on the expert having
    pairs), the stores are gated; the source md5 is pinned"""
    from test.unit.test_llm_nv_scan import _render_cuda
    pins = {IQ4_XS: "09a14b05d8dee74c2a0c971a88eb634f", Q4_K: "ea62dce01359e1f2729721845e862806", Q5_K: "745122cacb01c9d6aa2975e979942fba",
            Q6_K: "8137d3e40954523ddda6c556b7eb5566"}
    for ggml_type, (O, I, A) in self.GEOM.items():
      src = _render_cuda(self._sink(ggml_type, O, I, A))
      with self.subTest(ggml_type=ggml_type):
        self.assertIn("int lidx0 = threadIdx.x; /* 32 */", src)
        self.assertIn("__dp4a", src)
        self.assertIn("__shfl_xor_sync(0xffffffff", src)
        loop = src.index("for (")
        self.assertIn("data1_", src[:loop], "weight loads not hoisted out of the per-expert loop")
        self.assertNotIn("data1_", src[loop:], "a weight load inside the per-expert loop")
        self.assertIn("if (", src[loop:])
        self.assertIn("?*(", src[:loop], "the weight loads are not gated on the expert having pairs")
        self.assertEqual(hashlib.md5(src.encode()).hexdigest(), pins[ggml_type])

  def test_every_parameter_bound(self):
    """the jit graph binds buffers by position, eager by ProgramInfo.globals (Q4.4c's NV_HC_MIX NaN): every variant uses all 6 params"""
    from tinygrad.codegen import full_rewrite_to_sink, ProgramInfo
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None): r = CUDARenderer(DEV.target("NV", arch="sm_86"))
    for ggml_type, (O, I, A) in self.GEOM.items():
      for warps in (1, 4):
        with self.subTest(ggml_type=ggml_type, warps=warps):
          sink = self._sink(ggml_type, O, I, A, warps)
          self.assertEqual(ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals, tuple(range(6)))
    O, I, A = self.GEOM[IQ4_XS]  # Q4.8b: the table decode
    sink = self._sink(IQ4_XS, O, I, A, iq4_lut=1)
    self.assertEqual(ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals, tuple(range(6)))
    shape, dtype = TestKernelGraphAndRender._raw_shape(IQ4_XS, self.E*O, I)  # and the decode expert gemv (5 params) on it
    ph = [UOp.placeholder((16, O, (I+1023)//1024), dtypes.float32, slot=0), UOp.placeholder(shape, dtype, slot=1),
          UOp.placeholder((2, I//32, 8), dtypes.uint32, slot=2), UOp.placeholder((2, I//32), dtypes.float32, slot=3),
          UOp.placeholder((16,), dtypes.int32, slot=4)]
    sink = nv_quant._expert_decode_kernel(*ph, out_features=O, in_features=I, ggml_type=IQ4_XS, rows_per_warp=4, act_div=8, experts=self.E,
                                          iq4_lut=1)
    self.assertEqual(ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals, tuple(range(5)))

  def test_iq4_table_decode_render(self):
    """Q4.8b: the IQ4_XS gemm on _iq4_lut8 -- 8 prmt per packed word (_iq4_bytes: 6 plus three per-byte selector repacks, the `&3840u`
    masks), every prmt a named value before the per-expert loop (the loop body is dp4a + scale + shuffles); the weight loads still hoisted
    and gated; the switch-off render is the pinned Q4.5a/Q4.6b kernel above; the source md5 is pinned"""
    from test.unit.test_llm_nv_scan import _render_cuda
    O, I, A = self.GEOM[IQ4_XS]
    on, off = _render_cuda(self._sink(IQ4_XS, O, I, A, iq4_lut=1)), _render_cuda(self._sink(IQ4_XS, O, I, A))
    self.assertIn("&3840u", off)
    self.assertNotIn("&3840u", on)
    loop = on.index("for (")
    self.assertEqual(on[:loop].count("__byte_perm("), 4*4*8, "not 8 prmt per packed word (4 rows x 4 words), each once")
    self.assertNotIn("__byte_perm(", on[loop:], "the decode is not hoisted out of the per-expert loop")
    self.assertNotIn("data1_", on[loop:], "a weight load inside the per-expert loop")
    self.assertIn("?*(", on[:loop])
    self.assertEqual(hashlib.md5(on.encode()).hexdigest(), "4f61ae06062d01ea2be26bac2255add7")

class TestPrefillBranch(unittest.TestCase):
  """FFNBlock._feed_forward's MoE branch on a prefill chunk: the grouped kernels under the NV gates, == the decode path token by token
  (the same q8 numerics), close to the generic graph; NV_EXPERT_PREFILL=0, unprepared experts and decode steps keep their graphs"""
  D, H, E, K = 256, 256, 4, 2

  def _block(self, prepare:bool=True, device:str|None=None) -> FFNBlock:
    cfg = TransformerConfig(num_blocks=1, dim=self.D, hidden_dim=self.H, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32, head_dim=64,
                            rope_theta=1e4, rope_dim=64, v_head_dim=64, num_experts=self.E, num_experts_per_tok=self.K, norm_topk_prob=True,
                            expert_gating_func=ExpertGating.SOFTMAX)
    b, rng = FFNBlock(cfg), np.random.default_rng(0)
    for w, o, i, t in ((b.ffn_gate_exps, self.H, self.D, IQ4_XS), (b.ffn_up_exps, self.H, self.D, Q4_K), (b.ffn_down_exps, self.D, self.H, Q6_K)):
      w.weight = ggml_data_to_tensor(self._raw(rng, self.E * o, i, t, device), self.E * o * i, t).reshape(self.E, o, i)
    b.ffn_gate_inp.weight = Tensor(rng.standard_normal((self.E, self.D)).astype(np.float32), device=device).realize()
    if prepare:
      with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True):
        for w in (b.ffn_gate_exps, b.ffn_up_exps, b.ffn_down_exps): w.prepare_nv()
    return b

  @staticmethod
  def _raw(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int, device:str|None) -> Tensor:
    from tinygrad.llm.kernels.amd import QUANT_SIZES
    b = rng.integers(0, 256, (rows * in_features // 256, QUANT_SIZES[ggml_type]), dtype=np.uint8)
    d = {IQ4_XS: 0, Q4_K: 0, Q6_K: QUANT_SIZES[Q6_K] - 2}[ggml_type]  # the f16 d's byte offset
    b[:, d:d+2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    if ggml_type == Q4_K: b[:, 2:4] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
    if ggml_type == Q6_K: b[:, 192:208] &= 0x1f  # small int8 sub-scales
    return Tensor(np.pad(b.reshape(-1), (4, 0)), device=device).contiguous().realize()[4:]

  def _check(self, T:int, Tm:int, sym:bool, decode:bool):
    # one case per test method: the PYTHON emulator needs ~1-2 min per case and conftest.py aborts a test after 300 s
    with Context(DEV="PYTHON"):
      b = self._block()
      x = Tensor(np.random.default_rng(T).standard_normal((1, Tm, self.D)).astype(np.float16)).realize()
      xin = x[:, :UOp.variable("toks", 1, Tm).bind(T)] if sym else x
      want = None if decode else b._feed_forward(xin).pad_to(1, Tm, self.D).numpy()[0, :T]  # the generic graph (~30 s on the emulator)
      with _nv_gates_open(), _emulated(), mock.patch.object(nv_dense, "warp_reduce", _emulated_lane_reduce), \
           mock.patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__):  # the router's gemv
        # Q4.6b's sub-warp rows (the 16-group down) agree with the decode gemv to fp32 rounding only: test_qwen4_prefill_tail
        with Context(NV_EXPERT_SUBWARP=0 if decode else 1): got = b._feed_forward(xin).pad_to(1, Tm, self.D).numpy()[0, :T]
        steps = np.concatenate([b._feed_forward(x[:, t:t+1]).numpy()[0] for t in range(T)]) if decode else None
    if steps is not None: np.testing.assert_array_equal(got, steps)  # prefill == the decode steps (Q4.4c, itself checked vs generic), bit for bit
    if want is not None:
      self.assertFalse(np.array_equal(got, want), "the q8 expert path did not run")
      np.testing.assert_allclose(got, want, rtol=0.05, atol=0.05 * np.abs(want).max())

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  # Q4.43: 6 tokens (was 5): a concrete 5-token run is a VERIFY under NV_VERIFY_T5 and takes the decode gemvs itself
  def test_concrete_chunk_equals_decode_steps(self): self._check(6, 6, sym=False, decode=True)

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_symbolic_chunk_matches_generic(self): self._check(6, 8, sym=True, decode=False)

  def _names(self, b:FFNBlock, T, **ctx) -> list[str]:
    with _nv_gates_open(), Context(**ctx): return _decode_census(b._feed_forward(Tensor.empty(1, 128, self.D, dtype=dtypes.float16)[:, :T]))

  def test_routing(self):
    toks = UOp.variable("toks", 1, 128).bind(77)
    on = self._names(self._block(), toks)
    self.assertEqual(sorted(n for n in on if n.endswith("_grp")), ["linear_iq4_xs_nv_grp", "linear_q4_k_nv_grp", "linear_q6_nv_grp"], on)
    self.assertEqual(on.count("ffn_act_q8_nv"), 1)
    for T, ctx, b in ((toks, {"NV_EXPERT_PREFILL": 0}, self._block()), (toks, {}, self._block(prepare=False)), (1, {}, self._block()),
                      (4, {}, self._block())):
      with self.subTest(T=T, ctx=ctx):
        self.assertFalse([n for n in self._names(b, T, **ctx) if n.endswith("_grp")])
    self.assertIn("linear_q6_nv_exp", self._names(self._block(), 1))  # decode keeps the Q4.4c gemv
    print(f"prefill launches: grouped {len(on)}, generic {len(self._names(self._block(), toks, NV_EXPERT_PREFILL=0))}")

class TestSharedExpertFold(unittest.TestCase):
  """Q4.8b NV_SHEXP_FOLD: a prefill chunk's shared-expert gate + up as one Q8_0 IMMA gemm over their adjacent rows (merged_rows_linear) and
  SiLU(gate)*up + ffn_down_shexp's q8 as one ffn_act_q8 over its split-K partials"""
  D = H = 256

  def _pair(self, rng:np.random.Generator, adjacent:bool=True, device:str|None=None) -> tuple:
    from tinygrad.llm.kernels.amd import Linear, Q8_0
    from test.unit.test_qwen4_decode_glue import _raw
    parts = [_raw(rng, self.H, self.D, Q8_0).to(device).realize() for _ in range(2)]
    if adjacent:  # one loaded buffer, gate's blocks then up's (the GGUF order), at a 4-byte offset like gguf.py's staged batches
      both = np.concatenate([p.numpy() for p in parts])
      buf = Tensor(np.pad(both, (4, 0)), device=device).contiguous().realize()[4:]
      parts = [buf[:len(both)//2], buf[len(both)//2:]]
    lins = []
    for p in parts:
      (lin := Linear(self.D, self.H, bias=False)).set_quantized(ggml_data_to_tensor(p, self.H * self.D, Q8_0).reshape(self.H, self.D))
      lin.imma_q8_0 = True
      lins.append(lin)
    return lins[0], lins[1], nv_model.merged_rows_linear(lins[0], lins[1])

  def test_merged_rows_linear(self):
    """adjacent gate then up -> one Linear over both, views of the same bytes; up before gate, separate buffers -> None"""
    from tinygrad.llm.kernels.amd import Q8_0
    g, u, m = self._pair(np.random.default_rng(0))
    assert m is not None and m.packed_u16 is not None and g.packed_u16 is not None and u.packed_u16 is not None
    self.assertEqual((m.ggml_type, m.out_features, m.in_features, m.imma_q8_0), (Q8_0, 2 * self.H, self.D, True))
    np.testing.assert_array_equal(m.packed_u16.numpy(), np.concatenate([g.packed_u16.numpy(), u.packed_u16.numpy()]))
    np.testing.assert_array_equal(m.weight.numpy(), np.concatenate([g.weight.numpy(), u.weight.numpy()]))
    self.assertIsNone(nv_model.merged_rows_linear(u, g))
    self.assertIsNone(self._pair(np.random.default_rng(1), adjacent=False)[2])

  def test_census(self):
    """the MoE block's prefill chunk: one gate|up IMMA launch and an ffn_act_q8 replace two IMMA launches, their split-K reduces and the
    act's q8_quantize; NV_SHEXP_FOLD=0, no merged Linear, a decode step keep the separate path"""
    from test.unit.test_qwen4_decode_glue import TestExpertRouting
    from test.unit.test_qwen4_prefill_glue import _prefill_gates_open
    b = TestExpertRouting()._block(shexp=True)
    b.ffn_gate_shexp, b.ffn_up_shexp, b.nv_shexp_gate_up = self._pair(np.random.default_rng(2))
    b.ffn_down_shexp.imma_q8_0 = True
    def names(T, **ctx) -> list[str]:
      with _prefill_gates_open(), Context(**ctx): return _decode_census(b._feed_forward(Tensor.empty(1, 128, self.D, dtype=dtypes.float16)[:, :T]))
    toks = UOp.variable("toks", 1, 128).bind(77)
    on, off = names(toks), names(toks, NV_SHEXP_FOLD=0)
    self.assertEqual([on.count(k) for k in ("linear_q8_0_imma_nv", "ffn_act_q8_nv", "q8_quantize_nv")], [2, 2, 1])
    self.assertEqual([off.count(k) for k in ("linear_q8_0_imma_nv", "ffn_act_q8_nv", "q8_quantize_nv")], [3, 1, 2])
    self.assertEqual(len(off) - len(on), 2)  # -4 (gemm, two reduces, quantize) +1 (ffn_act_q8) +1 (the test block's unloaded gate-inp const)
    b.nv_shexp_gate_up = None
    self.assertEqual(names(toks), off)
    self.assertNotIn("linear_q8_0_imma_nv", names(1))

  def test_merged_act_kernel_binds_every_parameter(self):
    from test.unit.test_qwen4_prefill_glue import _globals
    C, T, H = 8, 128, 512
    ph = [UOp.placeholder((T, H//32, 8), dtypes.uint32, slot=0), UOp.placeholder((T, H//32), dtypes.float32, slot=1),
          UOp.placeholder((C, T, 2*H), dtypes.float32, slot=2), UOp.placeholder((C, T, 2*H), dtypes.float32, slot=3)]
    self.assertEqual(_globals(nv_quant._ffn_act_q8_kernel(*ph, tokens=T, hidden_dim=H, C=C, warps=8, kfirst=True, merged=True)), (0, 1, 2, 3))

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_fold_bit_identical_on_emulator(self):
    """the fold's q8 activations for ffn_down_shexp == q8_quantize(SiLU(gate)*up) of the separate gemms, bit for bit, and its gemm's halves ==
    the separate gemms (one split-K count for both widths here, as at every served chunk), on the PYTHON emulator"""
    from tinygrad.llm.kernels import nv_gemm
    T = 32
    with Context(DEV="PYTHON"):
      g, u, m = self._pair(np.random.default_rng(3), device="PYTHON")
      assert m is not None
      x = Tensor(np.random.default_rng(4).standard_normal((1, T, self.D)).astype(np.float32), device="PYTHON")
      with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda device: True), _emulated(), Context(NV_IMMA_WARPS=2, NV_IMMA_Q8_0_SPLITK=2):
        gu, sg, su = nv_gemm.nv_wmma_linear(m, x), nv_gemm.nv_wmma_linear(g, x), nv_gemm.nv_wmma_linear(u, x)
        assert gu is not None and sg is not None and su is not None
        p = nv_quant.split_k_partials(gu)
        assert p is not None and p.shape == (2, T, 2 * self.H)
        q, scale = nv_quant.ffn_act_q8(p, p, T, self.H, merged=True)
        wq, wscale = nv_quant.q8_quantize((sg.silu().contiguous() * su).contiguous(), T, self.H)
        np.testing.assert_array_equal(gu.numpy()[..., :self.H], sg.numpy())
        np.testing.assert_array_equal(gu.numpy()[..., self.H:], su.numpy())
        np.testing.assert_array_equal(scale.numpy(), wscale.numpy())
        np.testing.assert_array_equal(q.numpy(), wq.numpy())

if __name__ == "__main__":
  unittest.main()
