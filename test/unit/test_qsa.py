import unittest
import numpy as np
from tinygrad import Tensor, dtypes, Context
from tinygrad.uop.ops import UOp
from tinygrad.llm.qsa import QSAIndexer

DIM, H, DK, ROPE, POOL, TOPK, THETA, EPS, MAXCTX, N = 32, 2, 8, 4, 4, 8, 1e4, 1e-6, 64, 40

class Oracle:
  """Token-by-token transcription of llama.cpp qwen4exp build_qsa_sel + memory-hybrid-idx set_input_kpool (by_order, select_tail)."""
  def __init__(self, wq, wk, gq, gk):
    self.wq, self.wk, self.gq, self.gk = wq, wk, gq, gk
    self.raw:list[np.ndarray] = []
    self.pooled:list[np.ndarray] = []
  @staticmethod
  def rope(v, p):  # ggml IMROPE, all sections at position p == NEOX on the first ROPE dims, pairs (i, i+ROPE/2)
    inv = (1.0 / (THETA ** (np.arange(0, ROPE, 2, dtype=np.float32) / ROPE))).astype(np.float32)
    a = np.float32(p) * inv
    out, h = v.copy(), ROPE // 2
    out[..., :h] = v[..., :h] * np.cos(a) - v[..., h:ROPE] * np.sin(a)
    out[..., h:ROPE] = v[..., h:ROPE] * np.cos(a) + v[..., :h] * np.sin(a)
    return out
  @staticmethod
  def rms(v, g): return v / np.sqrt((v * v).mean(-1, keepdims=True) + EPS) * g
  def step(self, x:np.ndarray) -> set[int]:
    r = len(self.raw)                                  # rank of this token in its sequence
    self.raw.append(x @ self.wk.T)                     # cpy_k of the raw key
    if (r + 1) % POOL == 0:                            # this token completes pool j: pool the members, norm, rope at the first member
      j = (r + 1) // POOL - 1
      self.pooled.append(self.rope(self.rms(np.mean(self.raw[POOL*j:POOL*j+POOL], axis=0), self.gk), POOL * j))
    q = self.rope(self.rms((x @ self.wq.T).reshape(H, DK), self.gq), r)
    nv = (r + 1) // POOL                               # fill_mask: visible pools
    scores = [sum(max(float(q[h] @ self.pooled[j]), 0.0) for h in range(H)) / np.sqrt(DK) for j in range(nv)]
    picked = sorted(range(nv), key=lambda j: (-scores[j], j))[:TOPK // POOL]   # top_k over visible pools (ties: lowest index)
    keep = {POOL * j + m for j in picked for m in range(POOL)}
    keep |= {r - k for k in range((r + 1) % POOL)}     # tail_idxs: the (r+1)%POOL most recent ranks, r included
    return keep
  def pooled_keys(self) -> np.ndarray: return np.stack(self.pooled)

def make(seed=0, zero_q=False, max_chunk=512):
  rng = np.random.default_rng(seed)
  wq = rng.standard_normal((H * DK, DIM)).astype(np.float32) / np.sqrt(DIM) * (0 if zero_q else 1)
  wk = rng.standard_normal((DK, DIM)).astype(np.float32) / np.sqrt(DIM)
  gq, gk = (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32), (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32)
  xs = rng.standard_normal((N, DIM)).astype(np.float32)
  idx = QSAIndexer(DIM, H, DK, ROPE, THETA, POOL, TOPK, EPS)
  idx.q_proj.weight, idx.k_proj.weight = Tensor(wq), Tensor(wk)
  idx.q_norm.weight, idx.k_norm.weight = Tensor(gq), Tensor(gk)
  idx.init_state(MAXCTX, "CPU", max_chunk=max_chunk)
  oracle = Oracle(wq, wk, gq, gk)
  want = [oracle.step(x) for x in xs]
  return idx, xs, oracle, want

def check_pooled(idx:QSAIndexer, oracle:Oracle):
  """the complete pools' keys vs the oracle: fp32 rows P*j+P-1 (QSA_STATE_COMPACT=0), fp16 rows j (Q4.8c compact)"""
  got = (idx.k_pool[:N // POOL] if idx.compact else idx.k_pool[POOL-1:N:POOL]).float().numpy()
  tol = 2e-3 if idx.compact else 1e-5
  np.testing.assert_allclose(got, oracle.pooled_keys(), rtol=tol, atol=tol)

POS = Tensor.arange(MAXCTX + 32, dtype=dtypes.int32).contiguous().realize()

def gather_sets(idx:QSAIndexer, x:np.ndarray, sp:int, symbolic:bool) -> list[set[int]]:
  """Q4.4a: the decode/VERIFY form -- the selected cache rows of a concrete chunk of len(x) tokens at start_pos sp"""
  start = UOp.variable("start_pos", 0, MAXCTX - 1).bind(sp) if symbolic else sp
  cells, valid = idx.update_and_gather(Tensor(x[None]), start, POS)
  c, v = cells.numpy(), valid.numpy()
  assert c.shape == (len(x), TOPK + POOL - 1), c.shape
  out = [set(c[i][v[i]].tolist()) for i in range(len(x))]
  assert all(len(o) == v[i].sum() for i, o in enumerate(out)), "a row selected twice"
  return out

def run(idx:QSAIndexer, xs:np.ndarray, chunk:int, symbolic:bool, gather:bool=False) -> list[set[int]]:
  got:list[set[int]] = []
  sp = 0
  while sp < len(xs):
    T = min(chunk, len(xs) - sp)
    if gather:
      got += gather_sets(idx, xs[sp:sp+T], sp, symbolic)
      sp += T
      continue
    x = Tensor(xs[None, sp:sp+T])
    if symbolic:
      x = Tensor(np.pad(xs[None, sp:sp+T], ((0, 0), (0, chunk - T), (0, 0))))[:, :UOp.variable("toks", 1, chunk).bind(T)] if chunk > 1 else x
      start = UOp.variable("start_pos", 0, MAXCTX - 1).bind(sp)
    mask = idx.update_and_mask(x, start if symbolic else sp, POS)[:, :, :T, :sp+T].numpy()
    assert mask.shape == (1, 1, T, sp + T), mask.shape
    got += [set(np.nonzero(mask[0, 0, i] == 0)[0].tolist()) for i in range(T)]
    sp += T
  return got

class TestQSA(unittest.TestCase):
  def test_oracle_reaches_both_regimes(self):
    _, _, _, want = make()
    # dense regime (r+1 <= TOPK+3): everything causal; sparse regime beyond, with every tail length
    for r in range(TOPK + POOL - 1): self.assertEqual(want[r], set(range(r + 1)))
    self.assertTrue(all(len(want[r]) == TOPK + (r + 1) % POOL for r in range(TOPK, N)))
    self.assertTrue(any(want[r] != set(range(r + 1)) for r in range(TOPK + POOL, N)))
    # the self-pool case (r+1)%4 == 0: own cells kept only when the pool wins
    self_rows = [r for r in range(TOPK + POOL, N) if (r + 1) % POOL == 0]
    self.assertTrue(any(r not in want[r] for r in self_rows) and any(r in want[r] for r in self_rows))

  def test_token_by_token(self):
    idx, xs, oracle, want = make()
    got = run(idx, xs, 1, symbolic=False)
    for r in range(N): self.assertEqual(got[r], want[r], f"query {r} (r%4={r % POOL})")
    check_pooled(idx, oracle)

  def test_all_ties(self):
    # q == 0: every score is 0, the selection is decided by the tie rule alone (lowest pool index first)
    idx, xs, _, want = make(zero_q=True)
    self.assertEqual(want[N-1], set(range(TOPK)) | {N-1 - k for k in range(N % POOL)})
    self.assertEqual(run(idx, xs, 7, symbolic=True), want)

  def test_chunked(self):
    for chunk in (1, 3, 4, 7, 32):
      for symbolic in (False, True):
        with self.subTest(chunk=chunk, symbolic=symbolic):
          idx, xs, oracle, want = make(seed=1)
          got = run(idx, xs, chunk, symbolic)
          for r in range(N): self.assertEqual(got[r], want[r], f"query {r}")
          check_pooled(idx, oracle)

  def test_gather(self):
    # Q4.4a: decode (T=1) and VERIFY-sized (T=2..4) steps through update_and_gather, both regimes, every tail length, symbolic start_pos
    for chunk in (1, 3, 4):
      with self.subTest(chunk=chunk):
        idx, xs, oracle, want = make(seed=1)
        got = run(idx, xs, chunk, symbolic=True, gather=True)
        for r in range(N): self.assertEqual(got[r], want[r], f"query {r}")
        check_pooled(idx, oracle)

  def test_gather_ties_and_mixed(self):
    # all-tie scores, and a prefill through the mask form followed by gathered decode steps on the same cache
    idx, xs, _, want = make(zero_q=True)
    self.assertEqual(run(idx, xs, 1, symbolic=False, gather=True), want)
    idx, xs, _, want = make(seed=2)
    got = run(idx, xs[:21], 7, symbolic=True) + [gather_sets(idx, xs[r:r+1], r, True)[0] for r in range(21, N)]
    self.assertEqual(got, want)

  def test_gather_rollback(self):
    # a rejected draft writes rows at r+1..r+3 (and completes pools with them); the next run rewrites them from r+1
    idx, xs, _, want = make(seed=3)
    rng = np.random.default_rng(7)
    got, r = [], 0
    while r < N:
      T = min(3, N - r)
      junk = rng.standard_normal((T, DIM)).astype(np.float32) * 3
      gather_sets(idx, junk, r, True)                       # the draft that gets rejected
      got.append(gather_sets(idx, xs[r:r+1], r, True)[0])   # one token accepted: rewrite row r only
      r += 1
    self.assertEqual(got, want)

  def test_compact_ring_wraps(self):
    """Q4.8c: max_chunk 8 -> a 16-row raw ring, wrapped twice over N=40 tokens: mask chunks of every residue, gathered steps, and
    rejected drafts of up to max_chunk tokens (a VERIFY, a wide lookup run) followed by 1..3 accepted tokens rewritten from r -- the same
    rows and the same pooled keys (bit for bit) as the compact layout that never wraps (max_chunk 512). Against the fp32 oracle the fp16
    keys flip one near-tie of this seed (query 31: pools 0 / 5 score 2.43202 / 2.43229)."""
    rng = np.random.default_rng(9)
    with Context(QSA_STATE_COMPACT=1):
      ref, xs, oracle, _ = make(seed=4)
      want = run(ref, xs, 1, symbolic=True, gather=True)
      for chunk, gather in ((3, False), (8, False), (1, True), (3, True), (0, True)):
        with self.subTest(chunk=chunk, gather=gather):
          idx, xs, oracle, _ = make(seed=4, max_chunk=8)
          self.assertEqual((idx.k_raw.shape[0], idx.k_pool.shape[0], idx.k_pool.dtype), (16, (MAXCTX + 8) // POOL, dtypes.float16))
          if chunk: got = run(idx, xs, chunk, symbolic=True, gather=gather)
          else:
            got, r = [], 0
            while r < N:
              gather_sets(idx, rng.standard_normal((int(rng.integers(1, 9)), DIM)).astype(np.float32) * 3, r, True)  # rejected
              T = min(int(rng.integers(1, 4)), N - r)
              got += gather_sets(idx, xs[r:r+T], r, True)
              r += T
          self.assertEqual(got, want)
          np.testing.assert_array_equal(idx.k_pool[:N // POOL].numpy(), ref.k_pool[:N // POOL].numpy())
          check_pooled(idx, oracle)

  def test_layouts_select_alike(self):
    """QSA_STATE_COMPACT=0 (the layout before) and 1 select the same rows here (fp16 pooled keys move scores in the last bits only)"""
    sets = []
    for compact in (0, 1):
      with Context(QSA_STATE_COMPACT=compact):
        idx, xs, oracle, want = make(seed=6)
        self.assertEqual(idx.compact, bool(compact))
        sets.append(run(idx, xs, 5, symbolic=True))
        check_pooled(idx, oracle)
    self.assertEqual(sets[0], sets[1])
    self.assertEqual(sets[1], want)

if __name__ == "__main__":
  unittest.main()
