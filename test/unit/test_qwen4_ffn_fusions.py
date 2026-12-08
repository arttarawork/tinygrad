"""Q4.22: HC FFN decode fusions on qwen4exp (CPU / PYTHON emulator / sm_86 render; comparison helpers also accept device='NV' for card runs):
(1) Lever #5 (NV_HC_FFN_COMBINE): FFN hc_combine (routed expert sum + shared expert + hc_combine) folded into the next mixer's hc_norm_q8_nv.
(2) Lever #1 (NV_EXPERT_GATE_UP_FOLD): Option B 8-warp fused routed experts gate + up + silu*up + q8 -> (q, scale).
"""
import contextlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.device import Buffer
from tinygrad.uop.ops import UOp, AxisType, Ops
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_dense, nv_hc
from tinygrad.llm.kernels.amd import Q4_K, Q5_K, Q6_K, IQ4_XS
from tinygrad.llm.model import TransformerConfig, HCTransformerBlock, ExpertGating, ExpertWeights, hc_combine
from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
from test.unit.test_llm_nv_norm import _emulated_warp_reduce
from test.unit.test_qwen4_expert_subwarp import _emu_subwarp_sum
from test.unit.test_qwen4_decode_glue import _raw, _bound_globals, _ph, Q8_0
from test.unit import test_qwen4_decode_glue as _glue  # TestHCUpMix by module: imported by name, pytest collects its tests here again

def _emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
  return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))

def _emu_prmt(x:UOp, y:UOp, s:UOp) -> UOp:
  x, y, s = x.cast(dtypes.uint32), y.cast(dtypes.uint32), s.cast(dtypes.uint32)
  def pick(sel:UOp) -> UOp:
    b = sel & 7
    return ((b < 4).where(x >> (b * 8), y >> ((b - 4) * 8))) & 0xff
  return sum((pick(s >> (4 * i)) << (8 * i) for i in range(4)), UOp.const(0, dtypes.uint32))

def _emu_byte_perm(a:UOp, b:UOp, selectors:UOp) -> UOp:
  sel = selectors.cast(dtypes.uint32)
  nv_sel = sum(((sel >> (4 * i)) & (0xf << (4 * i)) for i in range(4)), UOp.const(0, dtypes.uint32))
  return _emu_prmt(b, a, nv_sel)

def _emu_warp_or_lane_reduce(val:UOp, maximum:bool=False, full_wave:bool=False, offsets:tuple[int, ...]|None=None) -> UOp:
  rngs = {u.arg[-1]: u for u in val.toposort() if u.op is Ops.RANGE}
  if AxisType.WARP in rngs and AxisType.LOCAL in rngs: return _emulated_warp_reduce(val, maximum=maximum, full_wave=full_wave, offsets=offsets)
  return _emulated_lane_reduce(val, maximum=maximum, full_wave=full_wave, offsets=offsets)

@contextlib.contextmanager
def _emulated_hc():
  with mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce), \
       mock.patch.object(nv_hc, "_hc_norm_q8_kernel", nv_hc._hc_norm_q8_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_hc_ffn_combine_norm_q8_kernel", nv_hc._hc_ffn_combine_norm_q8_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_hc_up_mix_kernel", nv_hc._hc_up_mix_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_moe_route_kernel", nv_hc._moe_route_kernel.__wrapped__), \
       mock.patch.object(nv_hc, "_sum8", _glue.TestHCUpMix._emulated_sum8), \
       mock.patch.object(nv_quant, "warp_reduce", _emu_warp_or_lane_reduce), mock.patch.object(nv_quant, "_nv_dp4a", _emu_dp4a), \
       mock.patch.object(nv_quant, "_subwarp_sum", _emu_subwarp_sum), \
       mock.patch.object(nv_quant, "_nv_prmt", _emu_prmt), mock.patch.object(nv_quant, "_nv_byte_perm", _emu_byte_perm), \
       mock.patch.object(nv_dense, "warp_reduce", _emulated_lane_reduce), \
       mock.patch.object(nv_dense, "_nv_f16_gemv_kernel", nv_dense._nv_f16_gemv_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_quant_decode_kernel", nv_quant._quant_decode_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_expert_gate_up_act_kernel", nv_quant._expert_gate_up_act_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_ffn_act_q8_kernel", nv_quant._ffn_act_q8_kernel.__wrapped__), \
       mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__):
    nv_quant.clear_step_caches()
    yield
  nv_quant.clear_step_caches()

def _raw_any(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int, device:str) -> Tensor:
  """Random packed blocks at a 32-byte sub-buffer offset (matching gguf.py's general.alignment=32): IQ4_XS emits uint2 (8-byte) and
  Q4_K/Q5_K emit uint4 (16-byte) vectorized global loads, so a 4-byte offset faults LDG.E.64/LDG.E.128 on sm_86."""
  block_bytes, elems = {Q8_0: (34, 32), Q4_K: (144, 256), Q5_K: (176, 256), Q6_K: (210, 256), IQ4_XS: (136, 256)}[ggml_type]
  b = rng.integers(0, 256, (rows * in_features // elems, block_bytes), dtype=np.uint8)
  d_off = 208 if ggml_type == Q6_K else 0
  b[:, d_off:d_off + 2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
  if ggml_type in (Q4_K, Q5_K): b[:, 2:4] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
  return Tensor(np.pad(b.reshape(-1), (32, 0)), device=device).contiguous().realize()[32:]

def compare_expert_gate_up_act(device:str="PYTHON", ggml_type:int=IQ4_XS, iq4_lut:int=1, T:int=2, E:int=8, k:int=4,
                               O:int=64, I:int=256, sel_override:list[int]|None=None, seed:int=0) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Reusable old-vs-new comparison for Lever #1 (works on device='PYTHON' emulated and on device='NV' directly from a 3-line card script)."""
  rng = np.random.default_rng(seed)
  x_np = rng.standard_normal((T, I)).astype(np.float32)
  sel_np = np.asarray(sel_override if sel_override is not None else rng.integers(0, E, size=T * k), dtype=np.int32)
  ctx = _emulated_hc() if device == "PYTHON" else contextlib.nullcontext()
  gate_ctx = _nv_gates_open() if device == "PYTHON" else Context(NV_CUSTOM_QUANT=1)
  with Context(DEV=device, NV_EXPERT_IQ4_LUT=iq4_lut), gate_ctx, ctx:
    ew_g, ew_u = ExpertWeights(E, I, O, bias=False), ExpertWeights(E, I, O, bias=False)
    ew_g.weight = ggml_data_to_tensor(_raw_any(rng, E * O, I, ggml_type, device), E * O * I, ggml_type).reshape(E, O, I)
    ew_u.weight = ggml_data_to_tensor(_raw_any(rng, E * O, I, ggml_type, device), E * O * I, ggml_type).reshape(E, O, I)
    ew_g.prepare_nv()
    ew_u.prepare_nv()
    assert ew_g.nv_probe is not None and ew_u.nv_probe is not None
    bg, bu = ew_g.nv_probe.weight.uop.buffer, ew_u.nv_probe.weight.uop.buffer
    assert isinstance(bg, Buffer) and isinstance(bu, Buffer) and bg.offset % 16 == 0 and bu.offset % 16 == 0
    x_t, sel_t = Tensor(x_np, device=device).realize(), Tensor(sel_np, device=device).realize()
    xq, xd = nv_quant.q8_quantize(x_t, T, I)
    Tensor.realize(xq, xd)
    q_got, s_got = nv_quant.nv_expert_gate_up_act(ew_g.nv_probe, ew_u.nv_probe, E, sel_t, xq, xd, k)
    p_g = nv_quant.nv_expert_linear(ew_g.nv_probe, E, sel_t, xq, xd, k)
    p_u = nv_quant.nv_expert_linear(ew_u.nv_probe, E, sel_t, xq, xd, k)
    q_ref, s_ref = nv_quant.ffn_act_q8(p_g, p_u, T * k, O)
    got, want = [q_got.numpy(), s_got.numpy()], [q_ref.numpy(), s_ref.numpy()]
  return got, want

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

class TestExpertGateUpFold(unittest.TestCase):
  """Lever #1 (Option B, NV_EXPERT_GATE_UP_FOLD): 8-warp fused routed experts gate + up + silu*up + q8 -> (q, scale)."""

  @unittest.skipIf(__import__("sys").version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_kernel_matches_ref_on_emulator(self):
    """Fused 8-warp kernel matches nv_expert_linear(gate) + nv_expert_linear(up) + ffn_act_q8 bit-for-bit across formats, C=1/2, T=1/3."""
    cases = (
      (IQ4_XS, 1, 1, 256, 32, 2, None),   # IQ4_XS iq4_lut=1, C=1 (group_count=8, masked tail)
      (IQ4_XS, 0, 1, 256, 32, 2, None),   # IQ4_XS iq4_lut=0 (_iq4_bytes)
      (IQ4_XS, 1, 1, 2048, 32, 2, None),  # real Qwen4 I=2048 (C=2, group_count=64)
      (IQ4_XS, 1, 3, 256, 32, 2, None),   # VERIFY width T=3 (act_div=k sharing xq/xd)
      (Q4_K,   0, 2, 256, 64, 2, [-1, 8, 3, 0]),  # out-of-range sel clamping + O=64 (2 groups)
      (Q5_K,   0, 1, 256, 32, 2, None),
      (Q6_K,   0, 1, 256, 32, 2, None),   # packed_u16 path
      (Q8_0,   0, 1, 256, 32, 2, None),   # byte-view path
    )
    for idx, (fmt, lut, T, I, O, k, sel_ov) in enumerate(cases):
      with self.subTest(fmt=fmt, lut=lut, T=T, I=I, O=O):
        got, want = compare_expert_gate_up_act("PYTHON", ggml_type=fmt, iq4_lut=lut, T=T, E=8, k=k, O=O, I=I,
                                               sel_override=sel_ov, seed=idx + 8)
        for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(got[1]).all() and got[1].max() > 1e-8)

  def test_block_launch_count_and_switch(self):
    """FFNBlock._feed_forward: NV_EXPERT_GATE_UP_FOLD=1 replaces 2 expert gemvs + 1 ffn_act_q8 with 1 kernel (-2 launches)."""
    helper = TestHCFfnCombineNorm()
    for T in (1, 3):
      with self.subTest(T=T):
        def census(on:int) -> list[str]:
          b = helper._hc_block(seed=31)
          x = Tensor.empty(1, T, helper.DIM, dtype=dtypes.float32)
          with _nv_gates_open(), Context(NV_EXPERT_GATE_UP_FOLD=on):
            return _decode_census(b._feed_forward(x))
        on, off = census(1), census(0)
        self.assertEqual(on.count("linear_q4_k_nv_exp_gu"), 1, on)
        self.assertEqual(off.count("linear_q4_k_nv_exp_gu"), 0, off)
        self.assertEqual(off.count("linear_q4_k_nv_exp") - on.count("linear_q4_k_nv_exp"), 2, (off, on))
        self.assertEqual(off.count("ffn_act_q8_nv") - on.count("ffn_act_q8_nv"), 1, (off, on))
        self.assertEqual(len(off) - len(on), 2, (off, on))

  def test_both_levers_combined_launch_count(self):
    """Both Q4.22 levers on a 2-block precompiled HC chain drop 6 launches total (-2 from #5 + -4 from #1, 0 spurious copies)."""
    helper = TestHCFfnCombineNorm()
    def census(on:int) -> list[str]:
      b0, b1 = helper._hc_block(seed=41), helper._hc_block(seed=42)
      b0.nv_next_hc_weight = b1.hc_attn.nv_weight
      b1.nv_next_hc_weight = b0.hc_attn.nv_weight
      x = Tensor.empty(1, 1, helper.HC * helper.DIM, dtype=dtypes.float32)
      with _nv_gates_open(), Context(NV_HC_FFN_COMBINE=on, NV_EXPERT_GATE_UP_FOLD=on):
        out0 = b0(x, 0, chain_next=True)
        h0, pre0 = (out0[0], (out0[1], out0[2], out0[3])) if isinstance(out0, tuple) else (out0, None)
        out1 = b1(h0, 0, pre_hc=pre0, chain_next=True)
        if isinstance(out1, tuple): h1, pre1 = out1[0].contiguous().reshape(1, 1, helper.HC * helper.DIM), (out1[1], out1[2], out1[3])
        else: h1, pre1 = out1.contiguous(), None
        return _decode_census(b0.hc_attn(h1, pre=pre1)[0], h1)
    on, off = census(1), census(0)
    self.assertEqual(on.count("hc_ffn_combine_norm_q8_nv"), 2, on)
    self.assertEqual(on.count("linear_q4_k_nv_exp_gu"), 2, on)
    self.assertEqual(len(off) - len(on), 6, (off, on))

  def test_renders_and_binds_globals(self):
    """_expert_gate_up_act_kernel renders cleanly for sm_86 with all 7 globals bound at real Qwen4 dims (E=256, O=512, I=2048)."""
    from test.unit.test_llm_nv_scan import _render_cuda
    E, O, I, k = 256, 512, 2048, 8
    fmts = ((IQ4_XS, dtypes.uint32, E * O * (I // 256) * 34, 1), (Q5_K, dtypes.uint32, E * O * (I // 256) * 44, 0),
            (Q6_K, dtypes.uint16, E * O * (I // 256) * 105, 0))
    for T in (1, 3):
      S = T * k
      for fmt, dt, n, lut in fmts:
        with self.subTest(T=T, fmt=fmt):
          ps = [_ph((S, O // 32, 8), dtypes.uint32, 0), _ph((S, O // 32), dtypes.float32, 1), _ph((n,), dt, 2), _ph((n,), dt, 3),
                _ph((T, I // 32, 8), dtypes.uint32, 4), _ph((T, I // 32), dtypes.float32, 5), _ph((S,), dtypes.int32, 6)]
          sink = nv_quant._expert_gate_up_act_kernel(*ps, out_features=O, in_features=I, ggml_type=fmt, act_div=k, experts=E, iq4_lut=lut)
          self.assertEqual(_bound_globals(sink), tuple(range(7)))
          src = _render_cuda(sink)
          for frag in ("int lidx0 = threadIdx.x; /* 32 */", "__dp4a", "__shfl_xor_sync", "__syncthreads"): self.assertIn(frag, src)
          self.assertEqual(src.count("__syncthreads"), 1)
          self.assertEqual(src.count("for ("), 0)
          # every shared-memory partial store must be gated by lane == 0 (regression check for multi-D LOCAL dropping .valid)
          lines = src.splitlines()
          smem_stores = [lines[i - 1].strip() for i, l in enumerate(lines)
                         if "buf0" in l and "=" in l and "__shared__" not in l and "val" not in l]
          self.assertTrue(smem_stores and all(p.startswith("if (") for p in smem_stores), smem_stores)

if __name__ == "__main__":
  unittest.main()
