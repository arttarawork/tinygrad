import unittest
import numpy as np
from tinygrad import Tensor, dtypes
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

def make(seed=0, zero_q=False):
  rng = np.random.default_rng(seed)
  wq = rng.standard_normal((H * DK, DIM)).astype(np.float32) / np.sqrt(DIM) * (0 if zero_q else 1)
  wk = rng.standard_normal((DK, DIM)).astype(np.float32) / np.sqrt(DIM)
  gq, gk = (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32), (1 + 0.3 * rng.standard_normal(DK)).astype(np.float32)
  xs = rng.standard_normal((N, DIM)).astype(np.float32)
  idx = QSAIndexer(DIM, H, DK, ROPE, THETA, POOL, TOPK, EPS)
  idx.q_proj.weight, idx.k_proj.weight = Tensor(wq), Tensor(wk)
  idx.q_norm.weight, idx.k_norm.weight = Tensor(gq), Tensor(gk)
  idx.init_state(MAXCTX, "CPU")
  oracle = Oracle(wq, wk, gq, gk)
  want = [oracle.step(x) for x in xs]
  return idx, xs, oracle, want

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
    np.testing.assert_allclose(idx.k_pool[POOL-1:N:POOL].numpy(), oracle.pooled_keys(), rtol=1e-5, atol=1e-5)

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
          np.testing.assert_allclose(idx.k_pool[POOL-1:N:POOL].numpy(), oracle.pooled_keys(), rtol=1e-5, atol=1e-5)

  def test_gather(self):
    # Q4.4a: decode (T=1) and VERIFY-sized (T=2..4) steps through update_and_gather, both regimes, every tail length, symbolic start_pos
    for chunk in (1, 3, 4):
      with self.subTest(chunk=chunk):
        idx, xs, oracle, want = make(seed=1)
        got = run(idx, xs, chunk, symbolic=True, gather=True)
        for r in range(N): self.assertEqual(got[r], want[r], f"query {r}")
        np.testing.assert_allclose(idx.k_pool[POOL-1:N:POOL].numpy(), oracle.pooled_keys(), rtol=1e-5, atol=1e-5)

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

if __name__ == "__main__":
  unittest.main()
