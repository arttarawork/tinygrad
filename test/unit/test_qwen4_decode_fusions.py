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

if __name__ == "__main__":
  unittest.main()
