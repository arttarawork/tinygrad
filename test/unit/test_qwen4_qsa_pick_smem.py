"""Q4.35: qsa_pick_nv / qsa_bitmap_nv shared-memory survivor compaction (NV_QSA_PICK_SMEM=1) -- bit-identical vs NV_QSA_PICK_SMEM=0 across
exact switch-over (4096 and 4097 survivors), tie groups straddling 4096, adversarial all-equal global fallback, pass-0 compaction (<= 4096),
and prefill bitmap; sm_86 CUDA render at 262k/393k + reusable DEV=NV card check helpers."""
import functools, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_qsa
from tinygrad.llm.kernels.nv_qsa import PICK_SMEM_CAP, PICK_SMEM_LO
from tinygrad.uop.ops import ProgramInfo


def _make_bits(rng:np.random.Generator, T:int, NPpad:int, n_vis:int, mode:str) -> np.ndarray:
  """Construct fp32-bit-pattern score rows exercising specific Q4.35 survivor counts right after resolving bits 30..PICK_SMEM_LO."""
  v_bin = np.int32(0x40800000)  # float32(4.0), aligned to 1 << 19
  v_lo = np.int32(0x40000000)   # float32(2.0) < v_bin
  span = (1 << PICK_SMEM_LO) - 1
  arr = np.zeros((T, NPpad), dtype=np.int32)
  for t in range(T):
    if n_vis == 0: continue
    if mode in ("exact_4096", "exact_4097", "realistic_compact"):
      k_surv = {"exact_4096": PICK_SMEM_CAP, "exact_4097": PICK_SMEM_CAP + 1, "realistic_compact": min(1200, n_vis)}[mode]
      assert n_vis >= k_surv
      row = rng.integers(int(v_lo) - 50000, int(v_lo) + 50000, size=n_vis, dtype=np.int32)
      idx = rng.choice(n_vis, size=k_surv, replace=False)
      vals = rng.integers(0, span, size=k_surv, dtype=np.int32) + v_bin
      # inject a tie cluster right around the 512th largest value so tie-breaking order is also verified
      if k_surv >= 600:
        order = np.argsort(vals)
        tie_val = vals[order[-512]]
        vals[order[-540:-480]] = tie_val
      row[idx] = vals
    elif mode == "straddle_tie":
      # 300 strictly above + 4200 equal ties at v_bin+500 (tie group straddles 4096 and n_top=512) + rest below v_bin
      assert n_vis >= 4500
      row = np.full(n_vis, v_lo, dtype=np.int32)
      perm = rng.permutation(n_vis)
      row[perm[:300]] = v_bin + np.int32(1000)
      row[perm[300:4500]] = v_bin + np.int32(500)
    elif mode == "all_equal":
      row = np.full(n_vis, v_bin + np.int32(7), dtype=np.int32)
    elif mode == "pass0_ties":
      vals = rng.integers(int(v_lo), int(v_bin) + span, size=n_vis, dtype=np.int32)
      if n_vis >= 64: vals[rng.choice(n_vis, size=min(80, n_vis), replace=False)] = vals[n_vis // 2]
      row = vals
    elif mode == "zero_scores":
      row = np.zeros(n_vis, dtype=np.int32)
    else:
      raise ValueError(f"unknown mode {mode}")
    arr[t, :n_vis] = row
  return arr


def compare_qsa_pick_smem(dev:str="NV", T:int=3, NP:int=49152, sp:int=190000, pool:int=4, n_top:int=512,
                          mode:str="realistic_compact", seed:int=23):
  """Card/emulator helper: run _qsa_pick_kernel with smem=True vs smem=False; returns ((cells_new, valid_new), (cells_old, valid_old))."""
  step = nv_qsa.SEL_THREADS * nv_qsa.PER
  NPpad = -(-NP // step) * step
  n_vis_max = (sp + T) // pool
  rng = np.random.default_rng(seed)
  bits_t = Tensor(_make_bits(rng, T, NPpad, n_vis_max, mode), device=dev).contiguous().realize()
  S = n_top * pool + pool - 1
  outs = []
  for sm in (True, False):
    fxn = functools.partial(nv_qsa._qsa_pick_kernel, start_pos=sp, pool=pool, n_top=n_top, smem=sm)
    c, v = Tensor.custom_kernel(Tensor.empty(T, S, dtype=dtypes.int32, device=dev),
                                Tensor.empty(T, S, dtype=dtypes.bool, device=dev), bits_t, fxn=fxn)[:2]
    outs.append((c.numpy(), v.numpy()))
  return outs[0], outs[1]


def compare_qsa_bitmap_smem(dev:str="NV", T:int=2, NP:int=6144, sp:int=18400, pool:int=4, n_top:int=512,
                            mode:str="exact_4096", seed:int=29):
  """Card/emulator helper: run _qsa_bitmap_kernel with smem=True vs smem=False; returns (words_new, words_old)."""
  step = nv_qsa.SEL_THREADS * nv_qsa.PER
  NPpad = -(-NP // step) * step
  n_words = NPpad // 32
  n_vis_max = (sp + T) // pool
  rng = np.random.default_rng(seed)
  bits_t = Tensor(_make_bits(rng, T, NPpad, n_vis_max, mode), device=dev).contiguous().realize()
  outs = []
  for sm in (True, False):
    fxn = functools.partial(nv_qsa._qsa_bitmap_kernel, start_pos=sp, pool=pool, n_top=n_top, rows=T, end=sp + T, smem=sm)
    w = Tensor.custom_kernel(Tensor.empty(T, n_words, dtype=dtypes.uint32, device=dev), bits_t, fxn=fxn)[0]
    outs.append(w.numpy())
  return outs[0], outs[1]


class TestQSAPickSmemEmulator(unittest.TestCase):
  def _emu(self, warps:int=2):
    from test.unit.test_llm_nv_qsa import emulated
    return emulated(warps)

  def test_decode_switchover_ties_and_pass0(self):
    # Hits every edge case at full PICK_SMEM_CAP=4096: exact 4096 (compacts), 4097 (global), tie straddling 4096 (global), all-equal (global),
    # realistic <4096 (compacts), pass-0 exact 4096, pass-0 2k (500 pools), pass-0 below budget (100 pools), pass-0 zero pools (0).
    cases = [
      ("exact_4096",        4608, 18400, 1, 512),  # n_vis = 4600, c_surv == 4096 -> pass-6 smem compact
      ("exact_4097",        4608, 18400, 1, 512),  # n_vis = 4600, c_surv == 4097 -> global fallback
      ("straddle_tie",      4608, 18400, 1, 512),  # 300 strict + 4200 ties straddling 4096 -> global fallback
      ("all_equal",         4608, 18400, 1, 512),  # all 4600 equal -> global fallback
      ("realistic_compact", 4608, 18400, 2, 512),  # n_vis = 4600, 1200 survivors, T=2 -> pass-6 smem compact
      ("pass0_ties",        4096, 16383, 1, 512),  # n_vis == 4096 exact -> pass-0 smem
      ("pass0_ties",         512,  2000, 2, 512),  # n_vis == 500 (2k fill), T=2 -> pass-0 smem
      ("pass0_ties",         256,   400, 2, 512),  # n_vis == 100 < n_top (below budget) -> pass-0 smem
      ("zero_scores",        256,     0, 2, 512),  # n_vis == 0 (zero complete pools) -> pass-0 smem
      ("zero_scores",       4608, 18400, 1, 512),  # n_vis == 4600 all zeros -> global fallback
    ]
    with Context(DEV="PYTHON"), self._emu(2):
      for i, (mode, NP, sp, T, n_top) in enumerate(cases):
        with self.subTest(mode=mode, NP=NP, sp=sp, T=T):
          (cn, vn), (co, vo) = compare_qsa_pick_smem("PYTHON", T=T, NP=NP, sp=sp, pool=4, n_top=n_top, mode=mode, seed=100 + i)
          np.testing.assert_array_equal(vn, vo)
          np.testing.assert_array_equal(cn, co)

  def test_prefill_bitmap_switchover_and_pass0(self):
    cases = [
      ("exact_4096", 4608, 18400, 1),
      ("exact_4097", 4608, 18400, 1),
      ("all_equal",  4608, 18400, 1),
      ("pass0_ties",  512,  2000, 2),
    ]
    with Context(DEV="PYTHON"), self._emu(2), \
         mock.patch.object(nv_qsa, "_qsa_bitmap_kernel", functools.cache(nv_qsa._qsa_bitmap_kernel.__wrapped__)):
      for i, (mode, NP, sp, T) in enumerate(cases):
        with self.subTest(mode=mode, NP=NP, sp=sp, T=T):
          got, want = compare_qsa_bitmap_smem("PYTHON", T=T, NP=NP, sp=sp, pool=4, n_top=512, mode=mode, seed=200 + i)
          np.testing.assert_array_equal(got, want)


class TestQSAPickSmemRender(unittest.TestCase):
  def test_sm86_render_262k_and_393k(self):
    from tinygrad.codegen import full_rewrite_to_sink, pm_to_program
    from tinygrad.helpers import DEV
    from tinygrad.llm.kernels.amd import kernel_var
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.uop.ops import Ops, PatternMatcher, graph_rewrite
    with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
      ren = CUDARenderer(DEV.target("NV", arch="sm_86"))
    pm_no_compile = PatternMatcher([pat for pat in pm_to_program.patterns if pat[1].__name__ != "do_compile"])
    def render_and_globals(sink:UOp) -> tuple[str, tuple[int, ...]]:
      full = full_rewrite_to_sink(sink, ren)
      pi = ProgramInfo.from_sink(full, ren.target)
      prg = graph_rewrite(UOp(Ops.PROGRAM, src=(full,), arg=pi), pm_no_compile, ctx=ren)
      return next(u.arg for u in prg.src if u.op is Ops.SOURCE), pi.globals
    for max_ctx, NP in ((262144, 65664), (393216, 98432)):
      NPpad = -(-NP // 2048) * 2048
      sp = kernel_var(UOp.variable("start_pos", 0, max_ctx - 1))
      rows = kernel_var(UOp.variable("toks", 1, 128))
      with self.subTest(kind="decode", max_ctx=max_ctx):
        S = 512 * 4 + 3
        sink = nv_qsa._qsa_pick_kernel(UOp.placeholder((3, S), dtypes.int32, slot=0), UOp.placeholder((3, S), dtypes.bool, slot=1),
                                       UOp.placeholder((3, NPpad), dtypes.int32, slot=2), start_pos=sp, pool=4, n_top=512, smem=True)
        src, globs = render_and_globals(sink)
        self.assertEqual(globs, (0, 1, 2))
        self.assertIn("__shared__ __align__(16) int", src)
        self.assertIn(f"[{PICK_SMEM_CAP}]", src)
        self.assertIn("__shfl_sync", src)
      with self.subTest(kind="bitmap", max_ctx=max_ctx):
        sink = nv_qsa._qsa_bitmap_kernel(UOp.placeholder((128, NPpad // 32), dtypes.uint32, slot=0),
                                         UOp.placeholder((128, NPpad), dtypes.int32, slot=1),
                                         start_pos=sp, pool=4, n_top=512, rows=rows, end=sp + rows, smem=True)
        src, globs = render_and_globals(sink)
        self.assertEqual(globs, (0, 1))
        self.assertIn(f"[{PICK_SMEM_CAP}]", src)


if __name__ == "__main__":
  unittest.main()
