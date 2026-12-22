"""Q4.16: decode launch reductions on qwen4exp (CPU / PYTHON emulator / sm_86 render only, no GPU):
(1) Lever #3 (NV_SHEXP_DECODE_FOLD): shared-expert gate+up as one Q8_0 gemv over nv_shexp_gate_up + merged ffn_act_q8 at decode/VERIFY widths.
"""
import contextlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.uop.ops import UOp
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_dense
from tinygrad.llm.kernels.amd import Linear, Q4_K
from tinygrad.llm.model import TransformerConfig, FFNBlock, ExpertGating, merged_rows_linear
from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
from test.unit.test_qwen4_decode_glue import _raw, _bound_globals, _ph, Q8_0

def _emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
  return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))

@contextlib.contextmanager
def _emulated_quant():
  with mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), mock.patch.object(nv_quant, "_nv_dp4a", _emu_dp4a), \
       mock.patch.object(nv_dense, "warp_reduce", _emulated_lane_reduce), \
       mock.patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_quant_decode_kernel", nv_quant._quant_decode_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_ffn_act_q8_kernel", nv_quant._ffn_act_q8_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__):
    nv_quant.clear_step_caches()
    yield
  nv_quant.clear_step_caches()

def _adjacent_q8_pair(rng:np.random.Generator, H:int, D:int) -> tuple[Linear, Linear, Linear]:
  """Two Q8_0 Linears whose packed bytes sit back-to-back in one realized buffer (as GGUF stores ffn_gate_shexp + ffn_up_shexp)."""
  raw = _raw(rng, 2 * H, D, Q8_0)
  half = raw.numel() // 2
  g, u = Linear(D, H, bias=False), Linear(D, H, bias=False)
  g.set_quantized(ggml_data_to_tensor(raw[:half], H * D, Q8_0).reshape(H, D))
  u.set_quantized(ggml_data_to_tensor(raw[half:], H * D, Q8_0).reshape(H, D))
  m = merged_rows_linear(g, u)
  assert m is not None, "adjacent Q8_0 pair must merge"
  return g, u, m

class TestShexpDecodeFold(unittest.TestCase):
  """Lever #3 (NV_SHEXP_DECODE_FOLD): merged Q8_0 decode gemv over nv_shexp_gate_up + merged ffn_act_q8 == two separate gemvs bit-for-bit."""
  D, H, E = 256, 128, 4

  def _block(self, seed:int=0) -> FFNBlock:
    cfg = TransformerConfig(num_blocks=1, dim=self.D, hidden_dim=self.H, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32, head_dim=64,
                            rope_theta=1e4, rope_dim=64, v_head_dim=64, num_experts=self.E, num_experts_per_tok=2, norm_topk_prob=True,
                            expert_gating_func=ExpertGating.SOFTMAX, shared_expert_dim=self.H)
    b = FFNBlock(cfg)
    rng = np.random.default_rng(seed)
    b.ffn_gate_shexp, b.ffn_up_shexp, b.nv_shexp_gate_up = _adjacent_q8_pair(rng, self.H, self.D)
    b.ffn_down_shexp.set_quantized(ggml_data_to_tensor(_raw(rng, self.D, self.H, Q8_0), self.D * self.H, Q8_0).reshape(self.D, self.H))
    for w, o, i in ((b.ffn_gate_exps, self.H, self.D), (b.ffn_up_exps, self.H, self.D), (b.ffn_down_exps, self.D, self.H)):
      w.weight = ggml_data_to_tensor(_raw(rng, self.E * o, i, Q4_K), self.E * o * i, Q4_K).reshape(self.E, o, i)
    b.ffn_gate_inp.weight = Tensor(rng.standard_normal((self.E, self.D)).astype(np.float32)).realize()
    return b

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_bit_identical_on_emulator(self):
    """T=1 (decode) and T=3 (VERIFY), both NV_ACT_DECODE_WARPS=0 and 2: merged path == NV_SHEXP_DECODE_FOLD=0 bit-for-bit."""
    for T in (1, 3):
      for act_warps in (0, 2):
        with self.subTest(T=T, act_warps=act_warps), Context(DEV="PYTHON"):
          b = self._block(seed=T + act_warps)
          x = Tensor(np.random.default_rng(10 + T).standard_normal((1, T, self.D)).astype(np.float32)).realize()
          with _nv_gates_open(), _emulated_quant(), Context(NV_EXPERT_GEMV=0, NV_ACT_DECODE_WARPS=act_warps, NV_GEMV_ROWS=4):
            with Context(NV_SHEXP_DECODE_FOLD=0): want = b._feed_forward(x).numpy()
            nv_quant.clear_step_caches()
            with Context(NV_SHEXP_DECODE_FOLD=1): got = b._feed_forward(x).numpy()
          np.testing.assert_array_equal(got, want)
          self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

  def test_launch_count_and_switch(self):
    """NV_SHEXP_DECODE_FOLD=1 drops 1 linear_q8_0_nv launch per block (T=1 and T=3); =0 restores the exact old 3-gemv count."""
    for T in (1, 3):
      with self.subTest(T=T):
        with _nv_gates_open(), Context(NV_EXPERT_GEMV=0, NV_SHEXP_DECODE_FOLD=1):
          on = _decode_census(self._block(seed=7)._feed_forward(Tensor.empty(1, T, self.D, dtype=dtypes.float32)))
        with _nv_gates_open(), Context(NV_EXPERT_GEMV=0, NV_SHEXP_DECODE_FOLD=0):
          off = _decode_census(self._block(seed=7)._feed_forward(Tensor.empty(1, T, self.D, dtype=dtypes.float32)))
        self.assertEqual(off.count("linear_q8_0_nv"), 3, off)  # gate + up + down
        self.assertEqual(on.count("linear_q8_0_nv"), 2, on)    # gate_up + down
        self.assertEqual(on.count("ffn_act_q8_nv"), 1, on)
        self.assertEqual(len(off) - len(on), 1, (off, on))

  def test_merged_decode_ffn_act_renders_and_binds_globals(self):
    """Merged decode ffn_act_q8_nv renders cleanly for sm_86 with all 4 buffer slots bound for warps=0 and warps=2."""
    from test.unit.test_llm_nv_scan import _render_cuda
    f32, u32 = dtypes.float32, dtypes.uint32
    H, C = 512, 2
    for T in (1, 3):
      for warps in (0, 2):
        with self.subTest(T=T, warps=warps):
          p_g, p_u = _ph((T, 2 * H, C), f32, 2), _ph((T, 2 * H, C), f32, 3)
          sink = nv_quant._ffn_act_q8_kernel(_ph((T, H // 32, 8), u32, 0), _ph((T, H // 32), f32, 1), p_g, p_u,
                                             tokens=T, hidden_dim=H, C=C, warps=warps, kfirst=False, merged=True)
          self.assertEqual(_bound_globals(sink), (0, 1, 2, 3))
          src = _render_cuda(sink)
          self.assertIn("__shfl_xor_sync", src)

class TestGDNQkvGateFold(unittest.TestCase):
  """Lever #4 (NV_GDN_QKV_GATE_FOLD): unsplit attn_qkv_gate decode gemv == two separate attn_qkv/attn_gate gemvs bit-for-bit."""
  DIM, STATE, GROUPS, HEADS = 256, 32, 2, 4

  def _block(self, ggml_type:int, seed:int=0):
    from tinygrad import nn
    from tinygrad.llm.model import SSMConfig, HCGatedDeltaNetBlock
    ssm = SSMConfig(conv_kernel=4, state_size=self.STATE, group_count=self.GROUPS, time_step_rank=self.HEADS, inner_size=self.STATE*self.HEADS)
    cfg = TransformerConfig(num_blocks=1, dim=self.DIM, hidden_dim=self.DIM, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32,
                            head_dim=64, rope_theta=1e4, rope_dim=64, v_head_dim=64, max_context=64, ssm_layers=(True,), ssm=ssm, hc=4,
                            hc_rank=8, gdn_sigmoid_gate=True)
    b = HCGatedDeltaNetBlock(cfg, ssm)
    rng = np.random.default_rng(seed)
    Tensor.manual_seed(seed)
    for p in nn.state.get_parameters(b): p.replace(Tensor(rng.standard_normal(p.shape).astype(np.float32) * 0.2))
    Tensor.realize(*nn.state.get_parameters(b))
    # load a single merged attn_qkv_gate GGUF tensor and split via _qwen4_state_dict's exact slicing
    total_rows = b.conv_channels + ssm.inner_size
    merged = ggml_data_to_tensor(_raw(rng, total_rows, self.DIM, ggml_type), total_rows * self.DIM, ggml_type).reshape(total_rows, self.DIM)
    nn.state.load_state_dict(b, {"attn_qkv.weight": merged[:b.conv_channels], "attn_gate.weight": merged[b.conv_channels:]},
                             strict=False, verbose=False, realize=False)
    with _nv_gates_open(), mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True):
      b.prepare_nv_decode()
    self.assertIsNotNone(b.nv_qkv_gate)
    self.assertEqual(b.nv_qkv_gate.ggml_type, ggml_type)
    return b

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_bit_identical_on_emulator(self):
    """T=1 (two consecutive steps from start_pos=0) and T=3 (VERIFY capture=True): folded == NV_GDN_QKV_GATE_FOLD=0 bit-for-bit."""
    for ggml_type in (Q8_0, Q4_K):
      with self.subTest(ggml_type=ggml_type), Context(DEV="PYTHON"):
        rng = np.random.default_rng(20 + ggml_type)
        xs = [Tensor(rng.standard_normal((1, 1, self.DIM)).astype(np.float16)).realize() for _ in range(2)]
        x3 = Tensor(rng.standard_normal((1, 3, self.DIM)).astype(np.float16)).realize()
        outs = []
        for on in (0, 1):
          b = self._block(ggml_type, seed=3 + ggml_type)
          b._init_state(xs[0])
          b._init_spec_track(2)
          Tensor.realize(b.conv_state, b.recurrent_state, b.spec_track[0], b.spec_track[1])
          with _nv_gates_open(), _emulated_quant(), mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True), \
               Context(NV_GDN_QKV_GATE_FOLD=on, NV_GEMV_ROWS=4):
            y0 = b._attention(xs[0], 0).numpy()
            y1 = b._attention(xs[1], 1).numpy()
            y3 = b._attention(x3, 2, capture=True).numpy()
          outs.append((y0, y1, y3, b.conv_state.numpy(), b.recurrent_state.numpy(), b.spec_track[0].numpy(), b.spec_track[1].numpy()))
        for a, c in zip(*outs): np.testing.assert_array_equal(a, c)
        self.assertTrue(np.isfinite(outs[1][2]).all() and np.abs(outs[1][2]).max() > 0)

  def test_launch_count_and_switch(self):
    """NV_GDN_QKV_GATE_FOLD=1 drops 1 gemv launch per GDN block (T=1 and T=3) with zero extra copies; =0 restores old count."""
    for ggml_type, kname in ((Q8_0, "linear_q8_0_nv"), (Q4_K, "linear_q4_k_nv")):
      for T in (1, 3):
        with self.subTest(ggml_type=ggml_type, T=T):
          def census(on:int) -> list[str]:
            b = self._block(ggml_type, seed=5)
            x = Tensor.empty(1, T, self.DIM, dtype=dtypes.float16)
            b._init_state(x)
            with _nv_gates_open(), mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True), \
                 Context(NV_GDN_QKV_GATE_FOLD=on):
              return _decode_census(b._attention(x, 1))
          on, off = census(1), census(0)
          self.assertEqual(off.count(kname), 2, off)  # attn_qkv + attn_gate
          self.assertEqual(on.count(kname), 1, on)    # attn_qkv_gate
          self.assertEqual(on.count("gdn_conv_decode_nv"), 1, on)
          self.assertEqual(on.count("gdn_decode_nv"), 1, on)
          self.assertEqual(len(off) - len(on), 1, (off, on))

  def test_gdn_decode_gate_offset_renders_and_binds_globals(self):
    """_gdn_conv_decode_kernel (wider qkv) and _gdn_decode_kernel (gate_offset>0) render for sm_86 with every param bound."""
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels import nv as nv_kern
    f32, f16, u32 = dtypes.float32, dtypes.float16, dtypes.uint32
    H, KH, V, K, C_qkv, P = 32, 16, 128, 128, 32*128 + 2*16*128, 2
    C_all = C_qkv + H * V
    v_sp = nv_kern.kernel_var(UOp.variable("start_pos", 0, 1023))
    for T, q8 in ((1, False), (3, True)):
      with self.subTest(T=T, q8=q8):
        conv_ps = [_ph((T, C_qkv), f32, 0), _ph((1, 3, C_qkv), f16, 1), _ph((T, C_all, P), f32, 2),
                   _ph((C_qkv, 4), f32, 3), _ph((1,), dtypes.int32, 4)]
        conv_sink = nv_kern._gdn_conv_decode_kernel(*conv_ps, start_pos=v_sp, lanes=32, tokens=T)
        self.assertEqual(_bound_globals(conv_sink), (0, 1, 2, 3))
        self.assertIn("gdn_conv_decode_nv", conv_sink.arg.name)
        self.assertTrue(_render_cuda(conv_sink))

        dec_ps = [_ph((T, H*V), f16, 0), _ph((1, H, V, K), f32, 1), _ph((T, C_qkv), f32, 2), _ph((T, 2*H), f16, 3),
                  _ph((H,), f32, 4), _ph((H,), f32, 5), _ph((T, C_all, P), f32, 6), _ph((V,), f32, 7)]
        if q8: dec_ps += [_ph((T, H*V//32, 8), u32, 8), _ph((T, H*V//32), f32, 9)]
        dec_ps.append(_ph((1,), dtypes.int32, len(dec_ps)))
        dec_sink = nv_kern._gdn_decode_kernel(*dec_ps, start_pos=v_sp, k_heads=KH, qk_eps=1e-6, norm_eps=1e-6, lanes=32, tokens=T,
                                              q8=q8, sigmoid_gate=True, gate_offset=C_qkv)
        self.assertEqual(_bound_globals(dec_sink), tuple(range(10 if q8 else 8)))
        src = _render_cuda(dec_sink)
        self.assertIn("__shfl_xor_sync", src)

@unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
class TestHCUpMixCoop(unittest.TestCase):
  """Lever #2 (NV_HC_UP_MIX_COOP): cooperative per-warp q8 pack + warp-reduce output pack in hc_up_mix_nv == old pack bit-for-bit."""
  def test_bit_identical_to_old_and_three_kernels(self):
    from tinygrad.llm.kernels.nv_quant import q8_quantize
    from tinygrad.llm.kernels.amd import Q6_K
    from test.unit.test_qwen4_decode_glue import TestHCUpMix
    helper = TestHCUpMix()
    for T, inject, fp16, up_type in ((1, True, False, Q6_K), (2, True, True, Q8_0), (1, False, False, Q6_K)):
      with self.subTest(T=T, inject=inject, fp16=fp16, up_type=up_type), Context(DEV="PYTHON"):
        m = helper._mixer(inject, up_type)
        res = Tensor(np.random.default_rng(30 + T).standard_normal((1, T, helper.HC * helper.DIM)).astype(np.float32)).realize()
        outs = []
        for ctx in ({"NV_HC_UP_MIX": 0}, {"NV_HC_UP_MIX": 1, "NV_HC_UP_MIX_COOP": 0}, {"NV_HC_UP_MIX": 1, "NV_HC_UP_MIX_COOP": 1}):
          with helper._emulated(), Context(**ctx):
            mixed, inj = m(res, fp16)
            q, s = q8_quantize(mixed, T, helper.DIM)
            outs.append([t.numpy() for t in (mixed, q, s, *([] if inj is None else [inj]))])
        for label, ref in (("three_kernels", outs[0]), ("old_hc_up_mix", outs[1])):
          for a, b in zip(outs[2], ref): np.testing.assert_array_equal(a, b, err_msg=f"vs {label}")
        self.assertTrue(np.isfinite(outs[2][0].astype(np.float32)).all() and np.abs(outs[2][0]).max() > 0)

  def test_renders_compact_and_binds_globals(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from tinygrad.llm.kernels import nv_hc
    from tinygrad.llm.kernels.amd import Q6_K
    f32, u32, f16, u8, u16 = dtypes.float32, dtypes.uint32, dtypes.float16, dtypes.uint8, dtypes.uint16
    hc, dim, rank = 4, 2048, 256
    for T, fp16, n_inject, up_type in ((1, True, hc, Q6_K), (3, False, hc, Q8_0), (1, False, 0, Q8_0), (2, True, 0, Q6_K)):
      raw = _ph((hc*dim*210//2,), u16, 4) if up_type == Q6_K else _ph((hc*dim*rank//32*34,), u8, 4)
      ps = [_ph((T, dim), f32, 0), _ph((T, dim//32, 8), u32, 1), _ph((T, dim//32), f32, 2), _ph((T, rank+n_inject, 8), f32, 3), raw,
            _ph((T, hc*dim), f32, 5), _ph((T, hc), f32, 6), _ph((hc*dim,), f32, 7)]
      if fp16: ps.append(_ph((T, dim), f16, len(ps)))
      if n_inject: ps.append(_ph((T, n_inject), f32, len(ps)))
      with self.subTest(T=T, fp16=fp16, n_inject=n_inject, up_type=up_type):
        sink_on = nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=up_type, n_inject=n_inject, fp16=fp16, coop=True)
        sink_off = nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=up_type, n_inject=n_inject, fp16=fp16, coop=False)
        self.assertEqual(_bound_globals(sink_on), tuple(range(len(ps))))
        src_on, src_off = _render_cuda(sink_on), _render_cuda(sink_off)
        for frag in ("int lidx0 = threadIdx.x; /* 32 */", "__shfl_xor_sync", "__fadd_rn", "__syncthreads", "__dp4a"):
          self.assertIn(frag, src_on)
        # cooperative pack drops 7/8 of per-thread q8 pack + 31 serial maxes on both sa and sm: substantially smaller rendered CUDA
        self.assertLess(len(src_on.splitlines()), len(src_off.splitlines()))

if __name__ == "__main__":
  unittest.main()
