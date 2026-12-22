"""Q4.33: qsa_score_nv Option B (NV_QSA_SCORE_STAGE=1) -- bit-identical coalesced shared-memory k_pool staging vs direct strided loads
(NV_QSA_SCORE_STAGE=0) on decode/VERIFY and prefill tiles, sm_86 CUDA render verifying half4/float4 vector loads and bank padding,
plus a reusable DEV=NV card check."""
import functools, sys, unittest
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels.nv_qsa import SCORE_STAGE_D, SCORE_TILE, _qsa_score_kernel
from tinygrad.uop.ops import ProgramInfo


def compare_qsa_score_stage(dev:str="NV", T:int=3, H:int=4, Dk:int=128, NP:int=49152, sp:int=190000, pool:int=4,
                            compact:bool=True, tiles:int=0, seed:int=19):
  """Card/emulator helper: run _qsa_score_kernel with stage=True vs stage=False on `dev`; returns (staged[:, :n], orig[:, :n])."""
  rng = np.random.default_rng(seed)
  rows = (tiles * T) if tiles else T
  n = (sp + rows) // pool
  NPpad = -(-NP // 2048) * 2048
  q_np = rng.standard_normal((rows * H * Dk,)).astype(np.float32)
  if compact:
    k_np = rng.standard_normal((NP, Dk)).astype(np.float16)
  else:
    k_np = rng.standard_normal((NP * pool, Dk)).astype(np.float32)
  q_t, k_t = Tensor(q_np, device=dev).contiguous().realize(), Tensor(k_np, device=dev).contiguous().realize()
  outs = []
  for st in (True, False):
    fxn = functools.partial(_qsa_score_kernel, start_pos=sp, T=T, H=H, pool=pool, tiles=tiles,
                            end=(sp + rows) if tiles else None, compact=compact, stage=st)
    bits = Tensor.custom_kernel(Tensor.zeros(rows, NPpad, dtype=dtypes.int32, device=dev), q_t, k_t, fxn=fxn)[0]
    outs.append(bits.numpy()[:, :n])
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestQSAScoreStageEmulator(unittest.TestCase):
  def test_decode_and_verify_bit_identical(self):
    # Partial last block (135 pools), exact multiple (256 pools), small (5 pools), zero complete pools (0 pools), compact fp16 & non-compact fp32.
    cases = [
      (3, 4, 128, 256, 540, True),    # n = 135 (partial last block)
      (1, 4, 128, 256, 1024, True),   # n = 256 (exact multiple)
      (3, 4, 128, 64, 20, True),      # n = 5 (single partial block)
      (3, 4, 128, 64, 0, True),       # n = 0 (zero complete pools)
      (3, 4, 128, 256, 540, False),   # non-compact fp32, n = 135
      (2, 2, 64, 160, 520, True),     # Dk = 64 (2 stages), n = 130
    ]
    for T, H, Dk, NP, sp, compact in cases:
      with self.subTest(T=T, H=H, Dk=Dk, NP=NP, sp=sp, compact=compact), Context(DEV="PYTHON"):
        got, want = compare_qsa_score_stage("PYTHON", T=T, H=H, Dk=Dk, NP=NP, sp=sp, pool=4, compact=compact, seed=sp + T)
        np.testing.assert_array_equal(got, want)
        if (sp + T) // 4 > 0:
          self.assertTrue(np.isfinite(got.view(np.float32)).all())
          self.assertGreater(np.abs(got.view(np.float32)).max(), 0)

  def test_prefill_tiled_bit_identical(self):
    with Context(DEV="PYTHON"):
      got, want = compare_qsa_score_stage("PYTHON", T=SCORE_TILE, H=4, Dk=128, NP=256, sp=536, pool=4, compact=True, tiles=2, seed=41)
      np.testing.assert_array_equal(got, want)
      self.assertGreater(np.abs(got.view(np.float32)).max(), 0)


class TestQSAScoreStageRender(unittest.TestCase):
  def test_sm86_render_vector_loads_and_globals(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.llm.kernels.amd import kernel_var
    from tinygrad.renderer.cstyle import CUDARenderer
    ren = CUDARenderer(Target("NV", arch="sm_86"))
    sp = kernel_var(UOp.variable("start_pos", 0, 393215))
    rows = kernel_var(UOp.variable("toks", 1, 128))
    for compact, kdt, vec_frag, stride in ((True, dtypes.float16, "half4", SCORE_STAGE_D + 2),
                                           (False, dtypes.float32, "float4", SCORE_STAGE_D + 1)):
      for mode in ("decode", "prefill"):
        with self.subTest(compact=compact, mode=mode):
          NP = 98432  # 393k context
          NPpad = -(-NP // 2048) * 2048
          T = SCORE_TILE if mode == "prefill" else 3
          Tp = 128 if mode == "prefill" else T
          kp = UOp.placeholder((NP if compact else NP * 4, 128), kdt, slot=2)
          sink = _qsa_score_kernel(UOp.placeholder((Tp, NPpad), dtypes.int32, slot=0),
                                   UOp.placeholder((Tp * 4 * 128,), dtypes.float32, slot=1), kp,
                                   start_pos=sp, T=T, H=4, pool=4,
                                   tiles=((rows + SCORE_TILE - 1) // SCORE_TILE) if mode == "prefill" else 0,
                                   end=(sp + rows) if mode == "prefill" else None, compact=compact, stage=True)
          self.assertEqual(_bound_globals(sink), (0, 1, 2))
          full = full_rewrite_to_sink(sink, ren, optimize=False)
          pi = ProgramInfo.from_sink(full, ren.target)
          self.assertEqual(pi.globals, (0, 1, 2))
          src = _render_cuda(sink)
          self.assertIn(vec_frag, src)
          self.assertIn(str(stride), src)
          self.assertGreaterEqual(src.count("__syncthreads()"), 3)


if __name__ == "__main__":
  unittest.main()
