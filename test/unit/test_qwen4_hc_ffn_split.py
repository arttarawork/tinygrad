"""Q4.38: hc_ffn_combine_norm_q8_nv per-stream grid split (NV_HC_FFN_SPLIT_STREAM=1) -- 4x SM parallelism (tokens*hc blocks x 16 warps),
eliminating fy_buf shared memory and the phase-0 barrier. Emulator bit-identity, sm_86 CUDA render, and DEV=NV card check helper covering
Qwen4's real shapes (T=1/3/4, dim=2048, hc=4, k=8, Cd=1/2, Cs=0/2, has_sg=True/False, flat_invalids=True/False)."""
import sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_hc
from tinygrad.uop.ops import ProgramInfo


def compare_hc_ffn_split(dev:str="NV", T:int=3, dim:int=2048, hc:int=4, k:int=8, Cd:int=1, Cs:int=2, has_sg:bool=True,
                         flat_invalids:bool=False, seed:int=53):
  """Card/emulator helper: compare hc_ffn_combine_norm_q8 with NV_HC_FFN_SPLIT_STREAM=1 vs 0 on `dev`."""
  rng = np.random.default_rng(seed)
  res = Tensor(rng.standard_normal((T, hc * dim)).astype(np.float32), device=dev).realize()
  x_down = Tensor(rng.standard_normal((T * k, dim, Cd)).astype(np.float32), device=dev).realize()
  probs = Tensor(rng.uniform(0.05, 0.3, (T, k)).astype(np.float32), device=dev).realize()
  inject = Tensor(rng.standard_normal((T, hc)).astype(np.float32), device=dev).realize()
  weight = Tensor(rng.uniform(0.5, 1.5, hc * dim).astype(np.float32), device=dev).realize()
  shexp = Tensor(rng.standard_normal((T, dim, Cs)).astype(np.float32), device=dev).realize() if Cs else None
  sg = Tensor(rng.uniform(0.2, 1.0, (T, 1)).astype(np.float32), device=dev).realize() if (Cs and has_sg) else None
  outs = []
  for split in (1, 0):
    with Context(NV_HC_FFN_SPLIT_STREAM=split):
      got = nv_hc.hc_ffn_combine_norm_q8(res, x_down, probs, inject, weight, hc, 1e-6, shexp=shexp, sg=sg, flat_invalids=flat_invalids)
      outs.append([t.numpy().reshape(-1) for t in got])
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCFFNSplitEmulator(unittest.TestCase):
  def test_ffn_combine_split_bit_identical(self):
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    cases = [
      (1, 256, 4, 8, 1, 2, True, False),
      (3, 256, 4, 8, 1, 2, True, False),
      (4, 256, 4, 8, 1, 2, True, True),
      (3, 256, 4, 8, 2, 0, False, False),
      (3, 256, 4, 8, 1, 2, False, False),
    ]
    with Context(DEV="PYTHON"), mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce), \
         mock.patch.object(nv_hc, "_hc_ffn_combine_norm_q8_kernel", nv_hc._hc_ffn_combine_norm_q8_kernel.__wrapped__):
      for i, (T, dim, hc, k, Cd, Cs, has_sg, fi) in enumerate(cases):
        with self.subTest(T=T, Cd=Cd, Cs=Cs, has_sg=has_sg, flat_invalids=fi):
          got, want = compare_hc_ffn_split("PYTHON", T=T, dim=dim, hc=hc, k=k, Cd=Cd, Cs=Cs, has_sg=has_sg, flat_invalids=fi, seed=60 + i)
          for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
          self.assertTrue(np.isfinite(got[0]).all() and np.abs(got[0]).max() > 0)


class TestHCFFNSplitRender(unittest.TestCase):
  def test_sm86_render_splits_grid_and_drops_fy_buf(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.renderer.cstyle import CUDARenderer
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
      ren = CUDARenderer(Target("NV", arch="sm_86"))
    dim, hc, k, Cd, Cs = 2048, 4, 8, 1, 2
    C = hc * dim
    for T in (1, 3, 4):
      with self.subTest(T=T):
        ph = [UOp.placeholder((T * C,), dtypes.float32, slot=0), UOp.placeholder((T * (C // 32) * 8,), dtypes.uint32, slot=1),
              UOp.placeholder((T * (C // 32),), dtypes.float32, slot=2), UOp.placeholder((T * hc,), dtypes.float32, slot=3),
              UOp.placeholder((T, C), dtypes.float32, slot=4), UOp.placeholder((T * k, dim, Cd), dtypes.float32, slot=5),
              UOp.placeholder((T, k), dtypes.float32, slot=6), UOp.placeholder((T, hc), dtypes.float32, slot=7),
              UOp.placeholder((C,), dtypes.float32, slot=8), UOp.placeholder((T, dim, Cs), dtypes.float32, slot=9),
              UOp.placeholder((T, 1), dtypes.float32, slot=10)]
        s_on = nv_hc._hc_ffn_combine_norm_q8_kernel(*ph, tokens=T, hc=hc, dim=dim, k=k, Cd=Cd, Cs=Cs, has_sg=True, eps=1e-6, split_stream=True)
        s_off = nv_hc._hc_ffn_combine_norm_q8_kernel(*ph, tokens=T, hc=hc, dim=dim, k=k, Cd=Cd, Cs=Cs, has_sg=True, eps=1e-6, split_stream=False)
        self.assertEqual(_bound_globals(s_on), tuple(range(11)))
        pi_on = ProgramInfo.from_sink(full_rewrite_to_sink(s_on, ren), ren.target)
        pi_off = ProgramInfo.from_sink(full_rewrite_to_sink(s_off, ren), ren.target)
        # one block per (token, stream); the lowerer may split blk's div/mod into two grid axes ((hc, T, 1) for T > 1): same blocks
        self.assertEqual(int(np.prod(pi_on.global_size)), T * hc)
        self.assertEqual(pi_on.local_size, (32, 16, 1))
        self.assertEqual(pi_off.global_size, (T, 1, 1))
        src = _render_cuda(s_on)
        self.assertEqual(src.count("__syncthreads()"), 1)  # phase-0 fy_buf barrier eliminated
        self.assertNotIn("[2048]", src)  # no fy_buf[dim] shared memory
        self.assertIn("[16]", src)  # wsum_buf[16] only
        self.assertIn("if (", src)  # gated inv store


if __name__ == "__main__":
  unittest.main()
