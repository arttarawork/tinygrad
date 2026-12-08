"""Q4.39: _expert_gate_up_act_kernel 16-warp chunk-split (NV_EXPERT_GU_SPLIT=1) -- splits K-chunks across 8*chunks warps (16 warps for
Qwen4 in_features=2048, chunks=2), halving unrolled IQ4_XS/Q5_K dots and register pressure per warp while keeping outputs 100 % bit-identical.
Emulator bit-identity, sm_86 CUDA render, and reusable DEV=NV card check helper covering Qwen4's real shapes (T=1/3/4, O=512, I=2048)."""
import functools, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_quant
from tinygrad.llm.kernels.amd import IQ4_XS, Q4_K, Q5_K, Q8_0
from tinygrad.uop.ops import ProgramInfo


def compare_expert_gu_split(dev:str="NV", T:int=3, k:int=8, O:int=512, I:int=2048, E:int=8, ggml_type:int=IQ4_XS, seed:int=67):
  """Card/emulator helper: run _expert_gate_up_act_kernel with split_chunks=1 vs 0 on `dev`; returns ((q_new, s_new), (q_old, s_old))."""
  from test.unit.test_llm_nv_quant import TestKernelGraphAndRender
  rng = np.random.default_rng(seed)
  S = T * k
  shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, E * O, I)
  nbytes = int(np.prod(shape)) * dtype.itemsize
  ws = []
  for _ in range(2):
    raw = rng.integers(0, 256, nbytes, dtype=np.uint8)
    raw[1::2] &= 0x3b  # finite fp16 scales
    ws.append(Tensor(raw, device=dev).bitcast(dtype).reshape(shape).contiguous().realize())
  g = I // 32
  sel = Tensor(rng.integers(0, E, S).astype(np.int32), device=dev).contiguous().realize()
  xq = Tensor(rng.integers(0, 2**32, (T, g, 8), dtype=np.uint32), device=dev).contiguous().realize()
  xd = Tensor(rng.standard_normal((T, g)).astype(np.float32), device=dev).contiguous().realize()
  outs = []
  for sc in (1, 0):
    fxn = functools.partial(nv_quant._expert_gate_up_act_kernel, out_features=O, in_features=I, ggml_type=ggml_type,
                            act_div=k, experts=E, iq4_lut=nv_quant._iq4_lut_knob(ggml_type), split_chunks=sc)
    q_o, s_o = Tensor.custom_kernel(Tensor.empty(S, O // 32, 8, dtype=dtypes.uint32, device=dev),
                                    Tensor.empty(S, O // 32, dtype=dtypes.float32, device=dev),
                                    ws[0], ws[1], xq, xd, sel, fxn=fxn)[:2]
    outs.append((q_o.numpy(), s_o.numpy()))
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestExpertGUSplitEmulator(unittest.TestCase):
  def test_split_chunks_bit_identical(self):
    from test.unit.test_qwen4_ffn_fusions import _emu_byte_perm, _emu_dp4a, _emu_prmt, _emu_warp_or_lane_reduce
    with Context(DEV="PYTHON"), mock.patch.object(nv_quant, "warp_reduce", _emu_warp_or_lane_reduce), \
         mock.patch.object(nv_quant, "_nv_dp4a", _emu_dp4a), mock.patch.object(nv_quant, "_nv_prmt", _emu_prmt), \
         mock.patch.object(nv_quant, "_nv_byte_perm", _emu_byte_perm), \
         mock.patch.object(nv_quant, "_expert_gate_up_act_kernel", nv_quant._expert_gate_up_act_kernel.__wrapped__):
      for i, (fmt, T, O, I) in enumerate([(IQ4_XS, 1, 32, 2048), (Q5_K, 2, 32, 2048), (Q4_K, 2, 32, 1536), (Q8_0, 1, 32, 2048)]):
        with self.subTest(fmt=fmt, T=T, I=I):
          (qn, sn), (qo, so) = compare_expert_gu_split("PYTHON", T=T, k=2, O=O, I=I, E=4, ggml_type=fmt, seed=70 + i)
          np.testing.assert_array_equal(qn, qo)
          np.testing.assert_array_equal(sn, so)
          self.assertTrue(np.isfinite(sn).all() and np.abs(sn).max() > 0)


class TestExpertGUSplitRender(unittest.TestCase):
  def test_sm86_render_splits_chunks_and_halves_dots(self):
    from test.unit.test_llm_nv_quant import TestKernelGraphAndRender
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.renderer.cstyle import CUDARenderer
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
      ren = CUDARenderer(Target("NV", arch="sm_86"))
    S, O, I, E = 24, 512, 2048, 256
    for fmt in (IQ4_XS, Q5_K):
      with self.subTest(fmt=fmt):
        shape, dtype = TestKernelGraphAndRender._raw_shape(fmt, E * O, I)
        ph = [UOp.placeholder((S, O // 32, 8), dtypes.uint32, slot=0), UOp.placeholder((S, O // 32), dtypes.float32, slot=1),
              UOp.placeholder(shape, dtype, slot=2), UOp.placeholder(shape, dtype, slot=3),
              UOp.placeholder((S // 8, I // 32, 8), dtypes.uint32, slot=4), UOp.placeholder((S // 8, I // 32), dtypes.float32, slot=5),
              UOp.placeholder((S,), dtypes.int32, slot=6)]
        s_on = nv_quant._expert_gate_up_act_kernel(*ph, out_features=O, in_features=I, ggml_type=fmt, act_div=8, experts=E,
                                                  iq4_lut=nv_quant._iq4_lut_knob(fmt), split_chunks=1)
        s_off = nv_quant._expert_gate_up_act_kernel(*ph, out_features=O, in_features=I, ggml_type=fmt, act_div=8, experts=E,
                                                   iq4_lut=nv_quant._iq4_lut_knob(fmt), split_chunks=0)
        self.assertEqual(_bound_globals(s_on), tuple(range(7)))
        pi_on = ProgramInfo.from_sink(full_rewrite_to_sink(s_on, ren), ren.target)
        pi_off = ProgramInfo.from_sink(full_rewrite_to_sink(s_off, ren), ren.target)
        self.assertEqual(pi_on.global_size, (S * (O // 32), 1, 1))
        self.assertEqual(pi_on.local_size, (32, 16, 1))
        self.assertEqual(pi_off.local_size, (32, 8, 1))
        src_on, src_off = _render_cuda(s_on), _render_cuda(s_off)
        self.assertEqual(src_on.count("__dp4a"), src_off.count("__dp4a") // 2)  # half the unrolled dots per thread
        self.assertEqual(src_on.count("__syncthreads()"), 1)
        self.assertIn("if (", src_on)  # gated s_part + warp 0 q/scale stores


if __name__ == "__main__":
  unittest.main()
