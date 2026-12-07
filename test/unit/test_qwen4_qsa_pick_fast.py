"""Q4.29: fast multi-bit / multi-pool qsa_pick_nv and qsa_bitmap_nv (NV_QSA_PICK_FAST).
Executes on PYTHON emulator (against both NV_QSA_PICK_FAST=0 and exact numpy oracle) including heavy ties at the exact
threshold tau, below-budget / zero-tau edge cases, bits_per_pass in (2,3,4), count_per in (4,8), prefill bitmap,
and sm_86 render + ProgramInfo.globals checks at 262k / 393k context. Helpers accept device='NV' for direct card runs.
"""
import contextlib, functools, sys, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, UOp, Context, dtypes
from tinygrad.llm.kernels import nv_qsa
from test.unit.test_llm_nv_attn import _lower_sm86
from test.unit.test_llm_nv_qsa import emulated, np_table
from test.unit.test_qwen4_decode_glue import _bound_globals

def _make_bits(rng:np.random.Generator, T:int, NP:int, n_vis:int, n_top:int, mode:str="random") -> np.ndarray:
  """Synthetic non-negative fp32 score bit patterns (int32) with controlled tie structure at the exact threshold tau."""
  scores = np.abs(rng.standard_normal((T, NP))).astype(np.float32) * 10.0
  if mode == "heavy_ties" and n_vis > n_top:
    # Put ~20% strictly above tau, ~40% tied at exact tau (including pools scattered across start/mid/end), rest below
    hi = max(1, n_top // 3)
    for t in range(T):
      tau_val = np.float32(3.1415927 + t * 0.25)
      vals = np.full(n_vis, tau_val, dtype=np.float32)
      perm = rng.permutation(n_vis)
      vals[perm[:hi]] = tau_val + np.abs(rng.standard_normal(hi)).astype(np.float32) + np.float32(0.01)
      lo_n = max(0, n_vis - hi - max(n_top, int(n_vis * 0.4)))
      if lo_n: vals[perm[n_vis - lo_n:]] = np.float32(0.5) * rng.random(lo_n).astype(np.float32)
      scores[t, :n_vis] = vals
  elif mode == "zero_ties":
    scores[:, :] = np.float32(0.0)
    if n_vis > 4: scores[:, 1::17] = np.float32(2.0)  # few non-zeros (< n_top), so tau == 0 with many zero ties
  elif mode == "close_ulp" and n_vis > n_top:
    # Values differing ONLY in the bottom 3 mantissa bits (exercises pass 7's 3-bit remainder + G selection!)
    base = np.float32(4.0).view(np.int32)
    for t in range(T):
      scores[t, :n_vis] = (base + rng.integers(0, 16, n_vis, dtype=np.int32)).view(np.float32)
  return scores.view(np.int32)

# ******** Reusable old-vs-new comparison helpers (device='PYTHON' emulated or device='NV' directly on card) ********

def compare_qsa_pick_fast(device:str="PYTHON", T:int=3, NP:int=2048, sp:int=7000, pool:int=4, n_top:int=64,
                          bits_per_pass:int=4, count_per:int=4, mode:str="heavy_ties", warps:int=nv_qsa.SEL_WARPS,
                          seed:int=0) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
  """Compare fast _qsa_pick_kernel(bits_per_pass, count_per) vs original (2, 1) on identical score bits."""
  rng = np.random.default_rng(seed)
  align = (warps * 32) * max(nv_qsa.PER, count_per)
  NPpad = -(-NP // align) * align
  n_vis = min(NP, (sp + T) // pool)
  bits_np = _make_bits(rng, T, NPpad, n_vis, n_top, mode=mode)
  S = n_top * pool + pool - 1
  ctx = emulated(warps) if device == "PYTHON" else contextlib.nullcontext()
  with Context(DEV=device), ctx:
    bits_t = Tensor(bits_np, device=device).realize()
    start = UOp.variable("start_pos", 0, NPpad * pool - 1).bind(sp)
    sp_u = nv_qsa._unbind(start)
    def run(bp:int, cp:int) -> tuple[np.ndarray, np.ndarray]:
      c, v = Tensor.custom_kernel(
        Tensor.empty(T, S, dtype=dtypes.int32, device=device), Tensor.empty(T, S, dtype=dtypes.bool, device=device),
        bits_t, Tensor(start),
        fxn=functools.partial(nv_qsa._qsa_pick_kernel, start_pos=sp_u, pool=pool, n_top=n_top,
                              bits_per_pass=bp, count_per=cp))[:2]
      return c.numpy(), v.numpy()
    got = run(bits_per_pass, count_per)
    want = run(2, 1)
  return got, want

def compare_qsa_bitmap_fast(device:str="PYTHON", T:int=4, NP:int=2048, sp:int=6000, pool:int=4, n_top:int=64,
                            bits_per_pass:int=4, count_per:int=4, mode:str="heavy_ties", warps:int=nv_qsa.SEL_WARPS,
                            seed:int=0) -> tuple[np.ndarray, np.ndarray]:
  """Compare fast _qsa_bitmap_kernel(bits_per_pass, count_per) vs original (2, 1) on identical score bits."""
  rng = np.random.default_rng(seed)
  align = (warps * 32) * max(nv_qsa.PER, count_per)
  NPpad = -(-NP // align) * align
  n_words = NPpad // 32
  n_vis = min(NP, (sp + T) // pool)
  bits_np = _make_bits(rng, T, NPpad, n_vis, n_top, mode=mode)
  @contextlib.contextmanager
  def _emu_bmp():
    with emulated(warps), patch.object(nv_qsa, "_qsa_bitmap_kernel", functools.cache(nv_qsa._qsa_bitmap_kernel.__wrapped__)):
      yield
  ctx = _emu_bmp() if device == "PYTHON" else contextlib.nullcontext()
  with Context(DEV=device), ctx:
    bits_t = Tensor(bits_np, device=device).realize()
    start = UOp.variable("start_pos", 0, NPpad * pool - 1).bind(sp)
    rows = UOp.variable("toks", 1, T).bind(T)
    sp_u, r_u = nv_qsa._unbind(start), nv_qsa._unbind(rows)
    def run(bp:int, cp:int) -> np.ndarray:
      w = Tensor.custom_kernel(
        Tensor.empty(T, n_words, dtype=dtypes.uint32, device=device), bits_t, Tensor(start), Tensor(rows),
        fxn=functools.partial(nv_qsa._qsa_bitmap_kernel, start_pos=sp_u, pool=pool, n_top=n_top, rows=r_u, end=sp_u + r_u,
                              bits_per_pass=bp, count_per=cp))[0]
      return w.numpy()
    return run(bits_per_pass, count_per), run(2, 1)

# ******** Unit tests ********

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestQSAPickFastOnEmulator(unittest.TestCase):
  def test_matches_old_and_oracle_across_modes_and_ties(self):
    """Exact bit-identity (same cell set AND ascending pool-index tie order) across heavy ties, close-ULP ties, zero ties, below-budget."""
    # warps=2 -> SEL_THREADS=64 -> count_per=4 is 256 pools/step, count_per=8 is 512 pools/step -> 700 visible pools cross multiple steps
    cases = (
      (4, 4, "heavy_ties", 2, 2801, 40),
      (4, 8, "heavy_ties", 2, 2803, 40),
      (3, 4, "heavy_ties", 2, 2801, 40),
      (2, 4, "heavy_ties", 2, 2801, 40),
      (4, 4, "close_ulp",  3, 2799, 40),   # exercises every value of 3-bit remainder d in 0..7 + exact G tie count
      (4, 4, "zero_ties",  3, 2800, 40),   # tau == 0 with many tied zeros
      (4, 4, "random",     3,   20, 40),   # below budget (n_vis < n_top)
      (4, 4, "random",     3,    0, 40),   # zero complete pools (tail only)
    )
    for idx, (bp, cp, mode, T, sp, n_top) in enumerate(cases):
      with self.subTest(bp=bp, cp=cp, mode=mode, T=T, sp=sp):
        (cf, vf), (co, vo) = compare_qsa_pick_fast("PYTHON", T=T, NP=720, sp=sp, pool=4, n_top=n_top,
                                                   bits_per_pass=bp, count_per=cp, mode=mode, warps=2, seed=idx)
        np.testing.assert_array_equal(vf, vo)
        np.testing.assert_array_equal(cf, co)
        # Also cross-check against numpy oracle on exact same input
        rng = np.random.default_rng(idx)
        align = 64 * max(nv_qsa.PER, cp)
        NPpad = -(-720 // align) * align
        bits_np = _make_bits(rng, T, NPpad, min(720, (sp + T) // 4), n_top, mode=mode)
        wc, wv = np_table(bits_np.view(np.float32), sp, 4, n_top)
        np.testing.assert_array_equal(vf, wv)
        np.testing.assert_array_equal(cf, wc)

  def test_bitmap_matches_old_with_heavy_ties(self):
    for mode in ("heavy_ties", "close_ulp", "zero_ties"):
      with self.subTest(mode=mode):
        got, want = compare_qsa_bitmap_fast("PYTHON", T=3, NP=720, sp=2801, pool=4, n_top=40,
                                            bits_per_pass=4, count_per=4, mode=mode, warps=2, seed=11)
        np.testing.assert_array_equal(got, want)

  def test_switch_knobs(self):
    with Context(NV_QSA_PICK_FAST=0): self.assertEqual(nv_qsa._pick_knobs(), (2, 1))
    with Context(NV_QSA_PICK_FAST=1, NV_QSA_PICK_BITS=4, NV_QSA_PICK_PER=4): self.assertEqual(nv_qsa._pick_knobs(), (4, 4))
    with Context(NV_QSA_PICK_FAST=1, NV_QSA_PICK_BITS=3, NV_QSA_PICK_PER=8):
      self.assertEqual(nv_qsa._pick_knobs(allow_per8=True), (3, 8))
      self.assertEqual(nv_qsa._pick_knobs(allow_per8=False), (3, 4))

class TestQSAPickFastRender(unittest.TestCase):
  """sm_86 render + ProgramInfo.globals checks at 262k and 393k windows."""
  def test_renders_sm86_fewer_sweeps_and_binds_globals(self):
    for max_ctx in (262144, 393216):
      P, NTOP, T = 4, 512, 3
      NP = -(-((max_ctx + 512) // P) // 4096) * 4096
      S = NTOP * P + P - 1
      sp = nv_qsa._unbind(UOp.variable("start_pos", 0, max_ctx - 1).bind(190000))
      phs = [UOp.placeholder_like(t.uop, slot=i) for i, t in enumerate(
        (Tensor.empty(T, S, dtype=dtypes.int32), Tensor.empty(T, S, dtype=dtypes.bool), Tensor.empty(T, NP, dtype=dtypes.int32)))]
      for bp, cp, expected_loops in ((4, 4, 9), (4, 8, 9), (3, 4, 12), (2, 1, 17)):
        with self.subTest(max_ctx=max_ctx, bp=bp, cp=cp):
          sink = nv_qsa._qsa_pick_kernel(*phs, start_pos=sp, pool=P, n_top=NTOP, bits_per_pass=bp, count_per=cp)
          self.assertEqual(_bound_globals(sink), (0, 1, 2))
          prg, src = _lower_sm86(sink)
          self.assertEqual(prg.arg.global_size, (T, 1, 1))
          self.assertEqual(prg.arg.local_size, (32, 16, 1))
          self.assertEqual(src.count("for ("), expected_loops)

if __name__ == "__main__": unittest.main()
