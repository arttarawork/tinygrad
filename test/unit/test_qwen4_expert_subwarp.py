"""Q4.36: sub-warp decode MoE expert gemv (NV_EXPERT_DECODE_SUBWARP=1) for group_count < 32 (Qwen4 ffn_down_exps: in=512 -> 16-lane
sub-warps, 2x rows/warp, zero wasted lanes, __fadd_rn keeping outputs 100 % bit-identical). Emulator bit-identity, sm_86 CUDA render,
and reusable DEV=NV card check helper."""
import functools, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_quant
from tinygrad.llm.kernels.amd import Q4_K, Q5_K, Q8_0
from tinygrad.uop.ops import AxisType, Ops, ProgramInfo


def _emu_subwarp_sum(val:UOp, offsets:tuple[int, ...]) -> UOp:
  """Emulated _subwarp_sum: each butterfly step exchanges via LOCAL memory (matches __fadd_rn on step 0 and hardware xor shuffles)."""
  from tinygrad.dtype import AddrSpace
  from test.unit.test_llm_nv_norm import _emu_slot
  rngs = {u.arg[-1]: u for u in val.toposort() if u.op is Ops.RANGE}
  lane = rngs[AxisType.WARP]
  for off in offsets:
    buf = UOp.placeholder((32,), dtypes.float32, slot=next(_emu_slot), addrspace=AddrSpace.LOCAL)
    ex = buf.after(buf[lane].store(val).barrier())
    val = ex[lane].load() + ex[lane + off - (lane // off) % 2 * (2 * off)].load()
  return val


def compare_expert_decode_subwarp(dev:str="NV", S:int=24, O:int=2048, I:int=512, E:int=8, ggml_type:int=Q4_K,
                                  act_div:int=1, rows_per_warp:int=4, seed:int=43):
  """Card/emulator helper: run _expert_decode_kernel with subwarp=1 vs subwarp=0 on `dev`; returns (subwarp_out, orig_out)."""
  from test.unit.test_llm_nv_quant import TestKernelGraphAndRender
  rng = np.random.default_rng(seed)
  shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, E * O, I)
  raw = rng.integers(0, 256, int(np.prod(shape)) * dtype.itemsize, dtype=np.uint8)
  raw[1::2] &= 0x3b  # finite fp16 scales
  A, g = S // act_div, I // 32
  sel = rng.integers(0, E, S).astype(np.int32)
  xq = rng.integers(0, 2**32, (A, g, 8), dtype=np.uint32)
  xd = rng.standard_normal((A, g)).astype(np.float32)
  w_t = Tensor(raw, device=dev).bitcast(dtype).reshape(shape).contiguous().realize()
  xq_t, xd_t, sel_t = (Tensor(a, device=dev).contiguous().realize() for a in (xq, xd, sel))
  outs = []
  for sw in (1, 0):
    fxn = functools.partial(nv_quant._expert_decode_kernel, out_features=O, in_features=I, ggml_type=ggml_type,
                            rows_per_warp=rows_per_warp, act_div=act_div, experts=E, subwarp=sw)
    out = Tensor.custom_kernel(Tensor.empty(S, O, 1, dtype=dtypes.float32, device=dev), w_t, xq_t, xd_t, sel_t, fxn=fxn)[0]
    outs.append(out.numpy())
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestExpertDecodeSubwarpEmulator(unittest.TestCase):
  def test_bit_identical_across_formats_and_group_counts(self):
    from test.unit.test_llm_nv_quant import _emulated_warp_reduce_one_warp
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8 * i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p * q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    cases = [
      (Q4_K, 4, 16, 512, 1),   # Qwen4 trunk ffn_down_exps: L=16, sub=2, R=4
      (Q5_K, 4, 16, 512, 1),   # Qwen4 MTP ffn_down_exps:   L=16, sub=2, R=4
      (Q8_0, 4, 16, 256, 2),   # L=8, sub=4, R=4, act_div=2
      (Q8_0, 2, 16, 384, 1),   # non-pow2 group_count=12 -> L=16, sub=2 with mask
    ]
    with Context(DEV="PYTHON"), mock.patch.object(nv_quant, "warp_reduce", _emulated_warp_reduce_one_warp), \
         mock.patch.object(nv_quant, "_subwarp_sum", _emu_subwarp_sum), \
         mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a), \
         mock.patch.object(nv_quant, "_quant_decode_kernel", nv_quant._quant_decode_kernel.__wrapped__):
      for i, (fmt, S, O, I, act_div) in enumerate(cases):
        with self.subTest(fmt=fmt, S=S, O=O, I=I, act_div=act_div):
          got, want = compare_expert_decode_subwarp("PYTHON", S=S, O=O, I=I, E=3, ggml_type=fmt, act_div=act_div, rows_per_warp=4, seed=60 + i)
          np.testing.assert_array_equal(got, want)
          self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)


class TestExpertDecodeSubwarpRender(unittest.TestCase):
  def test_sm86_render_halves_grid_and_preserves_guards(self):
    from test.unit.test_llm_nv_quant import TestKernelGraphAndRender
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.renderer.cstyle import CUDARenderer
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
      ren = CUDARenderer(Target("NV", arch="sm_86"))
    S, O, I, E = 24, 2048, 512, 256
    for fmt in (Q4_K, Q5_K):
      with self.subTest(fmt=fmt):
        shape, dtype = TestKernelGraphAndRender._raw_shape(fmt, E * O, I)
        ph = [UOp.placeholder((S, O, 1), dtypes.float32, slot=0), UOp.placeholder(shape, dtype, slot=1),
              UOp.placeholder((S, I // 32, 8), dtypes.uint32, slot=2), UOp.placeholder((S, I // 32), dtypes.float32, slot=3),
              UOp.placeholder((S,), dtypes.int32, slot=4)]
        s_on = nv_quant._expert_decode_kernel(*ph, out_features=O, in_features=I, ggml_type=fmt, rows_per_warp=4, act_div=1, experts=E, subwarp=1)
        s_off = nv_quant._expert_decode_kernel(*ph, out_features=O, in_features=I, ggml_type=fmt, rows_per_warp=4, act_div=1, experts=E, subwarp=0)
        self.assertEqual(_bound_globals(s_on), (0, 1, 2, 3, 4))
        pi_on = ProgramInfo.from_sink(full_rewrite_to_sink(s_on, ren), ren.target)
        pi_off = ProgramInfo.from_sink(full_rewrite_to_sink(s_off, ren), ren.target)
        self.assertEqual(pi_on.global_size, (O // 8, S, 1))
        self.assertEqual(pi_off.global_size, (S * O // 4, 1, 1))
        src = _render_cuda(s_on)
        for frag in ("__fadd_rn", "__shfl_xor_sync(0xffffffff", "__dp4a", "if ("):
          self.assertIn(frag, src)
        self.assertEqual(src.count("*((float4*)((data0_"), 1)  # R=4 stores coalesced into 1 float4 store, gated by glane == 0


if __name__ == "__main__":
  unittest.main()
