"""Q4.4b: qsa_score_nv + qsa_pick_nv (kernels/nv_qsa.py) -- the QSA decode/VERIFY selection as two NV kernels. The kernels EXECUTED on
the PYTHON emulator (warp shuffle swapped for a shared exchange, test_llm_nv_attn's _emulated_shfl) against a numpy transcription of
update_and_gather's table (fp32 scores in the kernel's order, exact top-n_top, ties to the lowest pool index); QSAIndexer.update_and_gather
with the kernels vs the generic graph and test_qsa's token-by-token oracle; the sm_86 render; the launch census. No GPU, no nvrtc."""
import contextlib, functools, sys, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Tensor, UOp, dtypes, Context
from tinygrad.uop.ops import Ops, python_alu
from tinygrad.runtime.ops_python import PythonRenderer
from tinygrad.llm.kernels import nv_qsa
from tinygrad.llm.qsa import QSAIndexer
from test.unit.test_llm_nv_attn import _emulated_shfl, _lower_sm86

def np_scores(q:np.ndarray, kp:np.ndarray, pool:int) -> np.ndarray:
  """(T, NP) fp32 scores in the kernel's order: dots d = 0..Dk-1 from 0 (no fma), relu summed h = 0..H-1 from 0, times 1/sqrt(Dk)"""
  keys = kp[pool - 1::pool].astype(np.float32)
  T, H, Dk = q.shape
  dots = np.zeros((T, H, keys.shape[0]), np.float32)
  for d in range(Dk): dots = (dots + (q[:, :, d:d+1] * keys[None, :, d]).astype(np.float32)).astype(np.float32)
  s = np.zeros((T, keys.shape[0]), np.float32)
  for h in range(H): s = (s + np.maximum(dots[:, h], np.float32(0))).astype(np.float32)
  return (s * np.float32(1 / np.sqrt(Dk))).astype(np.float32)

def np_table(scores:np.ndarray, sp:int, pool:int, n_top:int) -> tuple[np.ndarray, np.ndarray]:
  """update_and_gather's (cells, valid): the top-n_top visible pools (ties: lowest index) ascending, unused slots row 0, then the tail"""
  T = scores.shape[0]
  S = n_top * pool + pool - 1
  cells, valid = np.zeros((T, S), np.int32), np.zeros((T, S), bool)
  for t in range(T):
    r = sp + t
    nv = (r + 1) // pool
    bits = scores[t, :nv].view(np.int32)
    picked = sorted(sorted(range(nv), key=lambda j: (-int(bits[j]), j))[:n_top])
    for s, j in enumerate(picked): cells[t, s*pool:(s+1)*pool], valid[t, s*pool:(s+1)*pool] = np.arange(j*pool, (j+1)*pool), True
    for i in range(pool - 1):
      if nv * pool + i <= r: cells[t, n_top*pool + i], valid[t, n_top*pool + i] = nv * pool + i, True
  return cells, valid

@contextlib.contextmanager
def emulated(warps:int=nv_qsa.SEL_WARPS):
  """the PYTHON emulator: shuffles as a shared exchange (fresh cached builders, so a step's kernels compile once per test), the CUDA
  source's separate mul/add roundings (no MULACC: also what keeps CHECK_OOB on vmin/vmax, MULACC has no bound and sends every index to
  z3), the NV gate open; warps < 16 shrinks the pick block (2048-pool steps -> 4*32*warps)"""
  no_fma = {k: v for k, v in python_alu.items() if k is not Ops.MULACC}
  with patch.object(nv_qsa, "_shfl", _emulated_shfl(warps)), patch.object(nv_qsa, "SEL_WARPS", warps), \
       patch.object(nv_qsa, "SEL_THREADS", warps * 32), patch.object(PythonRenderer, "code_for_op", no_fma), \
       patch.object(nv_qsa, "_qsa_pick_kernel", functools.cache(nv_qsa._qsa_pick_kernel.__wrapped__)), \
       patch.object(nv_qsa, "_qsa_score_kernel", functools.cache(nv_qsa._qsa_score_kernel.__wrapped__)), \
       patch.object(nv_qsa, "nv_quant_supported", lambda device: True), Context(PARALLEL=0):  # the patches live in this process only
    yield

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestKernelsOnEmulator(unittest.TestCase):
  def _run(self, T:int, sp:int, n_top:int, NP:int=96, H:int=2, Dk:int=8, pool:int=4, seed:int=0, warps:int=nv_qsa.SEL_WARPS, keys:str="random",
           compact:bool=False):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((T, H, Dk)).astype(np.float32) * (0 if keys == "zero_q" else 1)
    kp = rng.standard_normal((NP * pool, Dk)).astype(np.float32)
    if keys == "dup":  # few distinct pool keys: ties at the threshold, decided by the pool index
      kp[pool - 1::pool] = rng.standard_normal((3, Dk)).astype(np.float32)[rng.integers(0, 3, NP)]
    with emulated(warps):
      start = UOp.variable("start_pos", 0, NP * pool - 8).bind(sp)
      kd = Tensor(kp[pool - 1::pool].astype(np.float16) if compact else kp, device="PYTHON")  # Q4.8c: one fp16 row per pool
      cells, valid = nv_qsa.qsa_select(Tensor(q, device="PYTHON"), kd, start, pool, n_top, compact=compact)
      names = [u.arg.name for u in cells.uop.toposort() if u.op is Ops.SINK and hasattr(u.arg, "name")]
      self.assertEqual(sorted(set(names)), ["qsa_pick_nv", "qsa_score_nv"])
      c, v = cells.numpy(), valid.numpy()
    if compact: kp[pool - 1::pool] = kp[pool - 1::pool].astype(np.float16)
    want_c, want_v = np_table(np_scores(q, kp, pool), sp, pool, n_top)
    np.testing.assert_array_equal(v, want_v)
    np.testing.assert_array_equal(c, want_c)
    return c, v

  def test_sparse_decode(self): self._run(1, 250, 8)                        # 62 visible pools, top 8
  def test_sparse_verify(self):
    for T in (3, 4):
      with self.subTest(T=T): self._run(T, 245 + T, 8, seed=T)            # every tail length across the rows
  def test_below_and_at_budget(self):
    self._run(4, 20, 8)       # 5..6 visible pools < 8: every visible pool
    self._run(1, 31, 8)       # exactly 8 visible pools
    self._run(3, 0, 8)        # no complete pool yet: only the tail
  def test_all_ties(self):
    c, v = self._run(3, 200, 8, keys="zero_q")                            # every score +0: the lowest 8 pools
    self.assertEqual(c[0, :32].tolist(), list(range(32)))
  def test_duplicate_keys(self): self._run(4, 300, 16, NP=128, keys="dup", seed=5)
  def test_compact_layout(self):  # Q4.8c: k_pool (NP, Dk) fp16, pool j in row j
    self._run(3, 248, 8, seed=8, compact=True)
    self._run(2, 2801, 40, NP=720, warps=2, seed=6, compact=True)
  def test_multi_step_sweeps(self):
    # 2 warps: 256-pool compaction steps / 64-pool count steps, so 700 visible pools cross several of each (carry, partial last step)
    self._run(2, 2801, 40, NP=720, warps=2, seed=6)
    self._run(1, 2803, 40, NP=720, warps=2, keys="dup", seed=7)

DIM, H, DK, ROPE, POOL, TOPK, THETA, EPS, MAXCTX, N = 32, 2, 8, 4, 4, 8, 1e4, 1e-6, 64, 40

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
class TestIndexerOnEmulator(unittest.TestCase):
  """QSAIndexer.update_and_gather on the PYTHON emulator, kernels (2 warps) vs NV_QSA_SELECT=0 on the same cache: identical tables, and
  test_qsa's llama.cpp oracle -- decode and VERIFY(3) steps, a rolled-back draft, all-tie scores"""
  def _indexer(self, seed:int, zero_q:bool=False):
    from test.unit.test_qsa import Oracle
    rng = np.random.default_rng(seed)
    wq = rng.standard_normal((H * DK, DIM)).astype(np.float32) / np.sqrt(DIM) * (0 if zero_q else 1)
    wk = rng.standard_normal((DK, DIM)).astype(np.float32) / np.sqrt(DIM)
    gq, gk = (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32), (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32)
    xs = rng.standard_normal((N, DIM)).astype(np.float32)
    idx = QSAIndexer(DIM, H, DK, ROPE, THETA, POOL, TOPK, EPS)
    idx.q_proj.weight, idx.k_proj.weight = Tensor(wq, device="PYTHON"), Tensor(wk, device="PYTHON")
    idx.q_norm.weight, idx.k_norm.weight = Tensor(gq, device="PYTHON"), Tensor(gk, device="PYTHON")
    idx.init_state(MAXCTX, "PYTHON", max_chunk=32)
    oracle = Oracle(wq, wk, gq, gk)
    return idx, xs, [oracle.step(x) for x in xs]

  def _step(self, idx:QSAIndexer, x:np.ndarray, sp:int) -> list[set[int]]:
    pos = Tensor.arange(MAXCTX + 32, dtype=dtypes.int32).to("PYTHON").contiguous().realize()
    start = UOp.variable("start_pos", 0, MAXCTX - 1).bind(sp)
    got = []
    for on in (1, 0):
      with Context(NV_QSA_SELECT=on):
        cells, valid = idx.update_and_gather(Tensor(x[None], device="PYTHON"), start, pos)
        self.assertEqual(any(u.op is Ops.SINK and getattr(u.arg, "name", "") == "qsa_pick_nv" for u in cells.uop.toposort()), bool(on))
        got.append((cells.numpy(), valid.numpy()))
    (c, v), (gc, gv) = got
    np.testing.assert_array_equal(v, gv)
    np.testing.assert_array_equal(c, gc)
    return [set(c[i][v[i]].tolist()) for i in range(len(x))]

  def test_decode_verify_rollback(self):
    idx, xs, want = self._indexer(1)
    rng = np.random.default_rng(7)
    with emulated(2):
      r = 0
      while r < N:
        T = 1 if r < 33 else min(3, N - r)
        if r >= 33: self._step(idx, rng.standard_normal((T, DIM)).astype(np.float32) * 3, r)  # a draft that gets rejected
        got = self._step(idx, xs[r:r+T], r)
        for i, g in enumerate(got): self.assertEqual(g, want[r + i], f"query {r + i}")
        r += T

  def test_all_ties(self):
    idx, xs, want = self._indexer(0, zero_q=True)
    with emulated(2):
      for r in range(N): self.assertEqual(self._step(idx, xs[r:r+1], r)[0], want[r], f"query {r}")

class TestRender(unittest.TestCase):
  """the model's geometry (H 4, Dk 128, pool 4, top_k 2048, 262k window) rendered for sm_86 without compiling"""
  NP, NTOP, P = (262144 + 512) // 4, 512, 4
  def _srcs(self, T:int) -> tuple[str, str]:
    sp = nv_qsa._unbind(UOp.variable("start_pos", 0, 262143).bind(5))
    bits = Tensor.empty(T, self.NP, dtype=dtypes.int32)
    score = nv_qsa._qsa_score_kernel(*[UOp.placeholder_like(s.uop, slot=i) for i, s in enumerate(
      (bits, Tensor.empty(T * 4 * 128), Tensor.empty(self.NP * self.P, 128)))], start_pos=sp, T=T, H=4, pool=self.P)
    S = self.NTOP * self.P + self.P - 1
    pick = nv_qsa._qsa_pick_kernel(*[UOp.placeholder_like(s.uop, slot=i) for i, s in enumerate(
      (Tensor.empty(T, S, dtype=dtypes.int32), Tensor.empty(T, S, dtype=dtypes.bool), bits))], start_pos=sp, pool=self.P, n_top=self.NTOP)
    return _lower_sm86(score)[1], _lower_sm86(pick)[1]

  def test_render_compact_score(self):
    """Q4.8c: the score kernel over the compact k_pool (NP, 128) fp16: pool j's key in row j, every parameter bound by position"""
    from test.unit.test_qwen4_decode_glue import _bound_globals
    sp = nv_qsa._unbind(UOp.variable("start_pos", 0, 262143).bind(5))
    phs = [UOp.placeholder_like(t.uop, slot=i) for i, t in enumerate((Tensor.empty(4, self.NP, dtype=dtypes.int32), Tensor.empty(4 * 4 * 128),
                                                                       Tensor.empty(self.NP, 128, dtype=dtypes.float16)))]
    sink = nv_qsa._qsa_score_kernel(*phs, start_pos=sp, T=4, H=4, pool=self.P, compact=True)
    self.assertEqual(_bound_globals(sink), (0, 1, 2))
    src = _lower_sm86(sink)[1]
    self.assertIn("__launch_bounds__(128)", src)
    self.assertIn("half", src)

  def test_render_for_sm86(self):
    for T in (1, 4, 8):
      with self.subTest(T=T):
        score, pick = self._srcs(T)
        self.assertIn("__launch_bounds__(128)", score)
        self.assertIn("__launch_bounds__(512)", pick)
        self.assertIn("int lidx0 = threadIdx.x; /* 32 */", pick)   # the lane unsplit: the shuffles pair hardware lanes
        self.assertIn("int lidx1 = threadIdx.y; /* 16 */", pick)
        # 15 two-bit passes x 3 counts + the last pass's 2, a 5-step butterfly each; the scan's 5 steps + the warp-total broadcast
        self.assertEqual(pick.count("__shfl_sync(0xffffffff"), (15 * 3 + 2) * 5 + 5 + 1)
        self.assertEqual(pick.count("__syncthreads()"), 16 + 2)  # one per count pass; the scan step's RAW + WAR
        lines = [l.strip() for l in pick.splitlines()]
        stores = [i for i, l in enumerate(lines) if l.startswith(("*(data0_", "*(data1_", "*((int4*)((data0_", "*((int2*)((data0_"))]
        self.assertGreaterEqual(len(stores), 4 * 4 * 2 + 4 + 3)
        for i in stores: self.assertTrue(lines[i - 1].startswith("if ("), f"ungated table store: {lines[i]}")
        # the scan's warp total: lane 31's value broadcast, so the ungated per-lane store into the warp slot is the same in every lane
        ws = [l for l in lines if l.startswith("*(buf") and "+lidx1) = " in l]
        self.assertEqual(len(ws), 1, ws)
        src = ws[0].split(" = ")[1].rstrip(";")
        self.assertTrue(any(l.startswith(f"float {src} = __shfl_sync(0xffffffff,") and l.endswith(", 31);") for l in lines), ws[0])

class TestCensus(unittest.TestCase):
  """the kernels one attention layer's update_and_gather schedules (graph built on CPU with the gate mocked open, never run)"""
  def test_launches(self):
    from test.unit.test_llm_nv_quant import _decode_census
    idx = QSAIndexer(64, 4, 128, 64, 1e7, 4, 2048, 1e-6)
    idx.init_state(32768, "CPU")
    for T in (1, 4):
      with self.subTest(T=T):
        x = Tensor.randn(1, T, 64).contiguous().realize()
        pos = Tensor.arange(32768 + 512, dtype=dtypes.int32).contiguous().realize()
        sp = UOp.variable("start_pos", 0, 32767 - 8).bind(9000)
        counts = []
        for on in (0, 1):
          with Context(NV_QSA_SELECT=on), patch.object(nv_qsa, "nv_quant_supported", lambda device: True):
            cells, valid = idx.update_and_gather(x, sp, pos)
            counts.append(_decode_census(cells, valid))
        off, on_ = counts
        print(f"\nT={T}: {len(off)} kernels -> {len(on_)}: {on_}")
        self.assertEqual([k for k in on_ if k.startswith("qsa_")], ["qsa_score_nv", "qsa_pick_nv"])
        self.assertLess(len(on_), len(off))

if __name__ == "__main__":
  unittest.main()
