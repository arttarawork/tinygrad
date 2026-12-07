"""Q4.22: HC FFN decode fusions on qwen4exp (CPU / PYTHON emulator / sm_86 render; comparison helpers also accept device='NV' for card runs):
(1) Lever #5 (NV_HC_FFN_COMBINE): FFN hc_combine (routed expert sum + shared expert + hc_combine) folded into the next mixer's hc_norm_q8_nv.
"""
import contextlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.uop.ops import UOp
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_dense, nv_hc
from tinygrad.llm.kernels.amd import Q4_K, Q6_K
from tinygrad.llm.model import TransformerConfig, HCTransformerBlock, ExpertGating, hc_combine
from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
from test.unit.test_llm_nv_norm import _emulated_warp_reduce
from test.unit.test_qwen4_decode_glue import _raw, _bound_globals, _ph, Q8_0, TestHCUpMix

def _emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
  return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))

@contextlib.contextmanager
def _emulated_hc():
  with mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce), \
       mock.patch.object(nv_hc, "_hc_norm_q8_kernel", nv_hc._hc_norm_q8_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_hc_ffn_combine_norm_q8_kernel", nv_hc._hc_ffn_combine_norm_q8_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_hc_up_mix_kernel", nv_hc._hc_up_mix_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_moe_route_kernel", nv_hc._moe_route_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_sum8", TestHCUpMix._emulated_sum8), \
       mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), mock.patch.object(nv_quant, "_nv_dp4a", _emu_dp4a), \
       mock.patch.object(nv_dense, "warp_reduce", _emulated_lane_reduce), \
       mock.patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_quant_decode_kernel", nv_quant._quant_decode_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_ffn_act_q8_kernel", nv_quant._ffn_act_q8_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__):
    nv_quant.clear_step_caches()
    yield
  nv_quant.clear_step_caches()

def compare_hc_ffn_combine_norm(device:str="PYTHON", T:int=3, hc:int=4, dim:int=128, k:int=4, Cd:int=1, Cs:int=1,
                                has_sg:bool=True, seed:int=0) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Reusable old-vs-new comparison for Lever #5 (works on device='PYTHON' emulated and on device='NV' directly from a 3-line card script)."""
  rng = np.random.default_rng(seed)
  res = rng.standard_normal((T, hc * dim)).astype(np.float32)
  x_down = rng.standard_normal((T * k, dim, Cd)).astype(np.float32)
  probs = rng.uniform(0.05, 0.5, (T, k)).astype(np.float32)
  inject = rng.standard_normal((T, hc)).astype(np.float32)
  weight = rng.uniform(0.5, 1.5, hc * dim).astype(np.float32)
  shexp = rng.standard_normal((T, dim, Cs)).astype(np.float32) if Cs else None
  sg = rng.uniform(0.1, 0.9, (T, 1)).astype(np.float32) if (Cs and has_sg) else None
  ctx = _emulated_hc() if device == "PYTHON" else contextlib.nullcontext()
  with Context(DEV=device), ctx:
    t_res, t_xd, t_pr, t_inj, t_w = (Tensor(a, device=device).realize() for a in (res, x_down, probs, inject, weight))
    t_sh = Tensor(shexp, device=device).realize() if shexp is not None else None
    t_sg = Tensor(sg, device=device).realize() if sg is not None else None
    # fused path
    got = [t.numpy() for t in nv_hc.hc_ffn_combine_norm_q8(t_res, t_xd, t_pr, t_inj, t_w, hc, 1e-6, shexp=t_sh, sg=t_sg)]
    # reference path: exact model.py:852, 868-869, 1752 combine + hc_norm_q8
    xd_sum = t_xd.sum(-1).reshape(1, T, k, dim)
    routed = (xd_sum * t_pr.reshape(1, T, k, 1)).sum(axis=2)
    if t_sh is not None:
      sh = t_sh.sum(-1).reshape(1, T, dim)
      if t_sg is not None: sh = sh * t_sg.reshape(1, T, 1)
      routed = routed + sh
    new_ref = hc_combine(t_res.reshape(1, T, hc * dim), routed, t_inj.reshape(1, T, hc)).reshape(T, hc * dim).realize()
    q_ref, s_ref, inv_ref = nv_hc.hc_norm_q8(new_ref, t_w, hc, 1e-6)
    want = [t.numpy() for t in (new_ref, q_ref, s_ref, inv_ref)]
  return got, want

class TestHCFfnCombineNorm(unittest.TestCase):
  """Lever #5 (NV_HC_FFN_COMBINE): FFN hc_combine + next mixer's hc_norm_q8_nv in one launch."""
  DIM, HC, RANK, E, K = 128, 4, 256, 32, 4

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_kernel_matches_ref_on_emulator(self):
    """Direct kernel comparison across T=1/3, Cd=1/2, with and without shexp/sg: bit-identical on PYTHON emulator."""
    cases = ((1, 1, 1, True), (3, 1, 1, True), (2, 2, 1, False), (1, 1, 0, False))
    for i, (T, Cd, Cs, has_sg) in enumerate(cases):
      with self.subTest(T=T, Cd=Cd, Cs=Cs, has_sg=has_sg):
        got, want = compare_hc_ffn_combine_norm("PYTHON", T=T, hc=self.HC, dim=self.DIM, k=self.K, Cd=Cd, Cs=Cs, has_sg=has_sg, seed=i)
        for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(got[0]).all() and np.abs(got[0]).max() > 0)

  def _hc_block(self, seed:int=0) -> HCTransformerBlock:
    cfg = TransformerConfig(num_blocks=2, dim=self.DIM, hidden_dim=self.DIM, n_heads=2, n_kv_heads=1, norm_eps=1e-6, vocab_size=32,
                            head_dim=64, rope_theta=1e4, rope_dim=64, v_head_dim=64, max_context=32, qk_norm=64, attn_output_gate=True,
                            num_experts=self.E, num_experts_per_tok=self.K, norm_topk_prob=True, expert_gating_func=ExpertGating.SOFTMAX,
                            shared_expert_dim=self.DIM, shared_expert_gate=True, hc=self.HC, hc_rank=self.RANK)
    b = HCTransformerBlock(cfg)
    rng = np.random.default_rng(seed)
    for m in (b.hc_attn, b.hc_ffn):
      m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, self.HC * self.DIM).astype(np.float32)).realize()
      m.down.set_quantized(ggml_data_to_tensor(_raw(rng, self.RANK + self.HC, self.HC * self.DIM, Q8_0),
                                               (self.RANK + self.HC) * self.HC * self.DIM, Q8_0).reshape(self.RANK + self.HC, self.HC * self.DIM))
      m.up.set_quantized(ggml_data_to_tensor(_raw(rng, self.HC * self.DIM, self.RANK, Q6_K),
                                             self.HC * self.DIM * self.RANK, Q6_K).reshape(self.HC * self.DIM, self.RANK))
    for lin in (b.ffn_gate_shexp, b.ffn_up_shexp, b.ffn_down_shexp):
      lin.set_quantized(ggml_data_to_tensor(_raw(rng, self.DIM, self.DIM, Q8_0), self.DIM * self.DIM, Q8_0).reshape(self.DIM, self.DIM))
    b.ffn_gate_inp_shexp["weight"] = Tensor(rng.standard_normal(self.DIM).astype(np.float32)).realize()
    b.ffn_gate_inp.weight = Tensor(rng.standard_normal((self.E, self.DIM)).astype(np.float16)).realize()
    b.ffn_gate_inp.dense_weight = b.ffn_gate_inp.weight
    for w in (b.ffn_gate_exps, b.ffn_up_exps, b.ffn_down_exps):
      w.weight = ggml_data_to_tensor(_raw(rng, self.E * self.DIM, self.DIM, Q4_K), self.E * self.DIM * self.DIM, Q4_K).reshape(
        self.E, self.DIM, self.DIM)
    with _nv_gates_open():
      b.prepare_nv_norms()
      for w in (b.ffn_gate_exps, b.ffn_up_exps, b.ffn_down_exps): w.prepare_nv()
    # realize non-quantized attention weights + caches so _decode_census only counts runtime block kernels
    for lin in (b.attn_q, b.attn_k, b.attn_v, b.attn_output):
      lin.weight = Tensor(rng.standard_normal(lin.weight.shape).astype(np.float32) * 0.1).realize()
    b._init_state(Tensor.empty(1, 1, self.HC * self.DIM, dtype=dtypes.float32))
    Tensor.realize(b.cache_kv, b.freqs_cis)
    return b

  def test_block_chain_launch_count_and_switch(self):
    """Two linked HC blocks: NV_HC_FFN_COMBINE=1 replaces blk0's FFN combine reduce + blk1's hc_attn hc_norm_q8_nv with 1 kernel (-1 launch)."""
    for T in (1, 3):
      with self.subTest(T=T):
        def census(on:int) -> list[str]:
          b0, b1 = self._hc_block(seed=1), self._hc_block(seed=2)
          b0.nv_next_hc_weight = b1.hc_attn.nv_weight
          x = Tensor.empty(1, T, self.HC * self.DIM, dtype=dtypes.float32)
          attn_out = Tensor.empty(1, T, self.DIM, dtype=dtypes.float32)
          with _nv_gates_open(), Context(NV_HC_FFN_COMBINE=on):
            b0._hc_chain_next = True
            b0._hc_next_pre = None
            h0 = b0._ffn_output(x, attn_out)
            pre = b0._hc_next_pre[1:] if b0._hc_next_pre is not None else None
            b0._hc_chain_next, b0._hc_next_pre = False, None
            b1._hc_attn_pre = pre
            y1 = b1._normed_for_attention(h0)
            return _decode_census(y1)
        on, off = census(1), census(0)
        self.assertEqual(on.count("hc_ffn_combine_norm_q8_nv"), 1, on)
        self.assertEqual(off.count("hc_ffn_combine_norm_q8_nv"), 0, off)
        self.assertEqual(off.count("hc_norm_q8_nv") - on.count("hc_norm_q8_nv"), 1, (off, on))
        self.assertEqual(len(off) - len(on), 1, (off, on))

  def test_precompiled_block_call_chain(self):
    """End-to-end @function(precompile=True) call: blk0(..., chain_next=True) -> blk1(..., pre_hc=pre) -> final mixer drops 2 launches (0 copies)."""
    for T in (1, 3):
      with self.subTest(T=T):
        def census(on:int) -> list[str]:
          b0, b1 = self._hc_block(seed=11), self._hc_block(seed=12)
          b0.nv_next_hc_weight = b1.hc_attn.nv_weight
          b1.nv_next_hc_weight = b0.hc_attn.nv_weight  # stand-in for output_norm / hc_head
          x = Tensor.empty(1, T, self.HC * self.DIM, dtype=dtypes.float32)
          with _nv_gates_open(), Context(NV_HC_FFN_COMBINE=on):
            out0 = b0(x, 0, chain_next=True)
            h0, pre0 = (out0[0], (out0[1], out0[2], out0[3])) if isinstance(out0, tuple) else (out0, None)
            out1 = b1(h0, 0, pre_hc=pre0, chain_next=True)
            if isinstance(out1, tuple):
              h1 = out1[0].contiguous().reshape(1, T, self.HC * self.DIM)
              pre1 = (out1[1], out1[2], out1[3])
            else: h1, pre1 = out1.contiguous(), None
            head_in = b0.hc_attn(h1, pre=pre1)[0]
            return _decode_census(head_in, h1)
        on, off = census(1), census(0)
        self.assertEqual(on.count("hc_ffn_combine_norm_q8_nv"), 2, on)
        self.assertEqual(off.count("hc_ffn_combine_norm_q8_nv"), 0, off)
        self.assertEqual(off.count("hc_norm_q8_nv") - on.count("hc_norm_q8_nv"), 2, (off, on))
        self.assertEqual(len(off) - len(on), 2, (off, on))

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_precompiled_chain_matches_ref_on_emulator(self):
    """End-to-end @function(precompile=True) b0 -> b1 chain on PYTHON emulator: Tensor.invalids redirect yields real, bit-identical output."""
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((1, 1, self.HC * self.DIM)).astype(np.float32)
    def run(on:int) -> np.ndarray:
      with Context(DEV="PYTHON", NV_HC_FFN_COMBINE=on), _nv_gates_open(), _emulated_hc():
        b0, b1 = self._hc_block(seed=21), self._hc_block(seed=22)
        b0.nv_next_hc_weight = b1.hc_attn.nv_weight
        x = Tensor(x_np, device="PYTHON").realize()
        out0 = b0(x, 0, chain_next=True)
        h0, pre0 = (out0[0], (out0[1], out0[2], out0[3])) if isinstance(out0, tuple) else (out0, None)
        return b1(h0, 0, pre_hc=pre0).numpy()
    got, want = run(1), run(0)
    np.testing.assert_array_equal(got, want)
    self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

  def test_renders_and_binds_globals(self):
    """hc_ffn_combine_norm_q8_nv renders cleanly for sm_86 with every parameter bound at real Qwen4 dims (hc=4, dim=2048, k=8)."""
    from test.unit.test_llm_nv_scan import _render_cuda
    f32, u32 = dtypes.float32, dtypes.uint32
    hc, dim, k = 4, 2048, 8
    for T, Cs, has_sg in ((1, 1, True), (3, 1, True), (1, 1, False), (1, 0, False)):
      ps = [_ph((T, hc * dim), f32, 0), _ph((T, hc * dim // 32, 8), u32, 1), _ph((T, hc * dim // 32), f32, 2), _ph((T, hc), f32, 3),
            _ph((T, hc * dim), f32, 4), _ph((T * k, dim, 1), f32, 5), _ph((T, k), f32, 6), _ph((T, hc), f32, 7), _ph((hc * dim,), f32, 8)]
      if Cs: ps.append(_ph((T, dim, Cs), f32, len(ps)))
      if Cs and has_sg: ps.append(_ph((T, 1), f32, len(ps)))
      with self.subTest(T=T, Cs=Cs, has_sg=has_sg):
        sink = nv_hc._hc_ffn_combine_norm_q8_kernel(*ps, tokens=T, hc=hc, dim=dim, k=k, Cd=1, Cs=Cs, has_sg=has_sg, eps=1e-6)
        self.assertEqual(_bound_globals(sink), tuple(range(len(ps))))
        src = _render_cuda(sink)
        for frag in ("int lidx0 = threadIdx.x; /* 32 */", "__shfl_xor_sync", "__syncthreads"): self.assertIn(frag, src)

if __name__ == "__main__":
  unittest.main()
