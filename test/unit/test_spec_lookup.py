import random, unittest
import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.llm.model import LookupIndex, lookup_draft, spec_accept_tensor, lookup_accept_tensor
from test.unit.test_spec_decode import _load_gdn_varied, VARIED_PROMPT

# T4.152: prompt lookup (SPEC_LOOKUP) in speculative_generate. Models: test_spec_decode.py's _load_gdn_varied (GDN + attention blocks,
# a greedy stream of distinct ids), so a wrong state or a misplaced draft shows up as a different token.
VOCAB = 512

def _ref(prompt:list[int], n:int) -> list[int]:
  return [v for _, v in zip(range(n), _load_gdn_varied().generate(list(prompt), temperature=0.0))]

def _lookup_run(prompt:list[int], n:int, source=None, temperature:float=0.0, k:int=3, model=None, **ctx):
  """n tokens of speculative_generate under SPEC_LOOKUP=1; source(tokens, n) -> (match end, drafts) replaces the lookup index.
  Returns (tokens, the distinct spec_iter tuples seen, model)."""
  model = model or _load_gdn_varied()
  if source is not None: model._lookup_source = lambda lk, toks, nn: source(toks, nn)
  out, iters = [], []
  with Context(SPEC_LOOKUP=1, **{"SPEC_LOOKUP_BACKOFF": 0, **ctx}):
    gen = model.speculative_generate(list(prompt), k=k, temperature=temperature)
    for _, v in zip(range(n), gen):
      out.append(v)
      if (si := getattr(model, "spec_iter", None)) is not None and (not iters or iters[-1] is not si): iters.append(si)
    gen.close()
  return out, iters, model

class TestLookupDraft(unittest.TestCase):
  @staticmethod
  def _brute(tokens, n, max_len):
    for j in range(len(tokens) - 1, n - 1, -1):
      if tokens[j - n:j] == tokens[-n:]: return tokens[j:j + max_len]
    return []

  def test_cases(self):
    self.assertEqual(lookup_draft([1, 2, 3, 9, 1, 2, 3, 8, 1, 2, 3], 3, 5), [8, 1, 2, 3])  # most recent match wins, tail is short
    self.assertEqual(lookup_draft([1, 2, 3, 4, 5, 6, 1, 2], 2, 3), [3, 4, 5])
    self.assertEqual(lookup_draft([1, 2, 3, 4], 2, 3), [])  # no earlier occurrence: the suffix itself never matches
    self.assertEqual(lookup_draft([7, 7, 7], 2, 4), [7])   # overlapping earlier occurrence
    self.assertEqual(lookup_draft([1], 4, 4), [])

  def test_incremental_equals_rescan(self):
    rng = random.Random(0)
    for n in (1, 2, 4):
      tokens, lk = [rng.randrange(6) for _ in range(5)], LookupIndex(n)
      for _ in range(300):
        self.assertEqual(lk.draft(tokens, 7)[1], self._brute(tokens, n, 7))
        self.assertEqual(lookup_draft(tokens, n, 7), self._brute(tokens, n, 7))
        tokens.append(rng.randrange(6))

class TestOneHotAccept(unittest.TestCase):
  def test_marginal_matches_p_for_right_and_wrong_draft(self):
    # the sampled lookup iteration's accept: spec_accept_tensor with q one-hot on the draft (logit 0 there, -inf elsewhere). The token
    # at the drafted position (the draft if accepted, else the resample) is marginally p, the accept rate is p(d), d is never resampled
    p = [0.40, 0.10, 0.20, 0.05, 0.25]
    B = 20000
    p_logits = Tensor(np.log(np.array([p, [0.2] * 5], dtype=np.float32))).unsqueeze(0).expand(B, 2, 5)
    for seed, d in ((1, 0), (2, 3)):
      q = Tensor([[[0.0 if i == d else float("-inf") for i in range(5)]]]).expand(B, 1, 5)
      Tensor.manual_seed(seed)
      drafts = Tensor.full((B, 1), d, dtype="int32")
      m, final = spec_accept_tensor(drafts, q, p_logits, 1.0, Tensor.rand(B, 1), Tensor.rand(B, 2, 5))
      acc = m.numpy() == 1
      emitted = np.where(acc, d, final.numpy()[:, 0])
      np.testing.assert_allclose(np.bincount(emitted, minlength=5) / B, p, atol=0.02)
      np.testing.assert_allclose(acc.mean(), p[d], atol=0.02)
      self.assertFalse((final.numpy()[~acc, 0] == d).any())

class TestLookupGreedy(unittest.TestCase):
  N = 40

  @classmethod
  def setUpClass(cls):
    cls.ref = _ref(VARIED_PROMPT, cls.N + 8)
    cls.all = list(VARIED_PROMPT) + cls.ref

  def _oracle(self, n_ok:int, every:bool=True):
    """drafts = the true continuation's first n_ok tokens, then wrong ones (one fewer than asked for: a short candidate list too);
    every lookup, or only the first one"""
    calls = []
    def source(toks, n):
      if not every and calls: return -1, []
      calls.append(len(toks))
      true = self.all[len(toks):len(toks) + n]
      return 0, true[:n_ok] + [(t + 1) % VOCAB for t in true[n_ok:]]
    return source

  def test_accepts_at_every_length(self):
    # m = 0..k, every iteration a lookup one: several replays of the jitted chain / VERIFY / accept / adopt graphs
    for n_ok in (0, 1, 2, 3):
      got, iters, _ = _lookup_run(VARIED_PROMPT, self.N, self._oracle(n_ok))
      self.assertEqual(got, self.ref[:self.N], f"{n_ok=}")
      self.assertGreaterEqual(len(iters), 8, f"{n_ok=}")
      self.assertTrue(all(si[3:] == ("lookup",) and si[2] == n_ok for si in iters), f"{n_ok=} {iters}")

  def test_zero_twice_from_one_source_stops_that_source(self):
    def source(toks, n): return len(toks) - 5, [(t + 1) % VOCAB for t in self.all[len(toks):len(toks) + n]]  # always distance 5
    got, iters, _ = _lookup_run(VARIED_PROMPT, self.N, source)
    self.assertEqual(got, self.ref[:self.N])
    self.assertEqual(sum(len(si) > 3 for si in iters), 2, iters)

  def test_zero_accept_backs_off(self):
    got, iters, _ = _lookup_run(VARIED_PROMPT, self.N, self._oracle(0), SPEC_LOOKUP_BACKOFF=10)
    self.assertEqual(got, self.ref[:self.N])
    kinds = [len(si) > 3 for si in iters]
    self.assertTrue(kinds[0] and not kinds[1] and any(kinds[2:]), iters)

  def test_mtp_cache_is_a_normal_iterations(self):
    # lookup iterations, then MTP ones: the MTP block's cache over the generated positions equals a pure MTP run's
    got, iters, model = _lookup_run(VARIED_PROMPT, self.N, self._oracle(3, every=False))
    self.assertEqual(got, self.ref[:self.N])
    self.assertEqual(iters[0][3:], ("lookup",))
    self.assertGreater(len(iters), 3)
    base = _load_gdn_varied()
    gen = base.speculative_generate(list(VARIED_PROMPT), k=3)
    self.assertEqual([v for _, v in zip(range(self.N), gen)], got)
    gen.close()
    lo, hi = len(VARIED_PROMPT), len(VARIED_PROMPT) + 12
    a, b = (x.mtp_head.block.cache_kv[:, :, :, lo:hi].float().numpy() for x in (model, base))
    self.assertGreater(np.abs(b).max(), 0.1)
    np.testing.assert_allclose(a, b, atol=2e-2, rtol=2e-2)

  def test_real_lookup_index(self):
    # the index itself (a 1-token trigger on a prompt that repeats itself: most iterations find a match)
    prompt = VARIED_PROMPT + [20, 21, 22, 23] + VARIED_PROMPT
    ref = _ref(prompt, self.N)
    got, iters, _ = _lookup_run(prompt, self.N, SPEC_LOOKUP_NGRAM=1)
    self.assertEqual(got, ref)
    self.assertGreater(sum(si[3:] == ("lookup",) for si in iters), 3, iters)

  def test_state_continues_like_a_fresh_generate(self):
    toks = list(VARIED_PROMPT)
    model = _load_gdn_varied()
    model._lookup_source = lambda lk, t, n: self._oracle(2)(t, n)
    with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_BACKOFF=0):
      first = [v for _, v in zip(range(14), model.speculative_generate(toks, k=3))]
    more = [v for _, v in zip(range(6), model.generate(toks, temperature=0.0))]
    self.assertEqual(first + more, self.ref[:20])

class TestLookupSampled(unittest.TestCase):
  def test_sampled_runs_and_leaves_the_state_of_its_tokens(self):
    all_ids = list(VARIED_PROMPT) + _ref(VARIED_PROMPT, 30)
    Tensor.manual_seed(3)
    model = _load_gdn_varied()
    toks = list(VARIED_PROMPT)
    model._lookup_source = lambda lk, t, n: (0, all_ids[len(t):len(t) + n])
    with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_BACKOFF=0):
      first = [v for _, v in zip(range(20), model.speculative_generate(toks, k=3, temperature=1.0))]
    self.assertEqual(model.spec_iter[3:], ("lookup",))
    self.assertTrue(all(0 <= v < VOCAB for v in first))
    more = [v for _, v in zip(range(5), model.generate(toks, temperature=0.0))]
    fresh = [v for _, v in zip(range(5), _load_gdn_varied().generate(list(VARIED_PROMPT) + first, temperature=0.0))]
    self.assertEqual(more, fresh)

class TestLookupOff(unittest.TestCase):
  def test_off_takes_no_lookup_iterations(self):
    model = _load_gdn_varied()
    model._lookup_source = lambda lk, t, n: (0, [1] * n)  # would always draft if consulted
    gen = model.speculative_generate(list(VARIED_PROMPT + VARIED_PROMPT), k=3)
    for _ in range(16):
      next(gen)
      self.assertEqual(len(getattr(model, "spec_iter", (0, 0, 0))), 3)
    gen.close()

class TestLookupWarmup(unittest.TestCase):
  def test_warmup_covers_a_lookup_request(self):
    model = _load_gdn_varied()
    with Context(SPEC_LOOKUP=1):
      model.warmup(spec_k=3)
      keys = set(model.spec_jit), set(model.jit)
      self.assertNotIn("_lookup_source", vars(model))
    ref = _ref(VARIED_PROMPT, 20)
    all_ids = list(VARIED_PROMPT) + ref
    for temperature in (0.0, 1.0):
      got, iters, _ = _lookup_run(VARIED_PROMPT, 20, lambda t, n: (0, all_ids[len(t):len(t) + n]), temperature=temperature, model=model)
      if temperature == 0.0: self.assertEqual(got, ref)
      self.assertEqual((set(model.spec_jit), set(model.jit)), keys)  # nothing new captured on the request

# tier 2 (wide). CPU caps a GDN model's prefill chunk at 1 (gdn_chunk_for), so these run under GDN_CHUNK=W: the wide verify, its REDO
# and the prompt prefill share that one symbolic-width family, as on the card.
W = 8

class TestLookupAcceptTensor(unittest.TestCase):
  def test_marginal_matches_p_for_right_and_wrong_draft(self):
    p = [0.40, 0.10, 0.20, 0.05, 0.25]
    B = 20000
    logits = Tensor(np.log(np.array([p, [0.2] * 5], dtype=np.float32))).unsqueeze(0).expand(B, 2, 5)
    for seed, d in ((1, 0), (2, 3)):
      Tensor.manual_seed(seed)
      m, final = lookup_accept_tensor(Tensor.full((B, 1), d, dtype="int32"), logits, 1.0, Tensor.rand(B, 1), Tensor.rand(B, 5))
      acc = m.numpy() == 1
      emitted = np.where(acc, d, final.numpy()[:, 0])
      np.testing.assert_allclose(np.bincount(emitted, minlength=5) / B, p, atol=0.02)
      np.testing.assert_allclose(acc.mean(), p[d], atol=0.02)
      self.assertFalse((final.numpy()[~acc, 0] == d).any())

  def test_full_accept_samples_the_bonus_row_and_a_certain_draft_never_nans(self):
    logits = Tensor(np.log(np.array([[1.0, 1e-30, 1e-30], [0.1, 0.1, 0.8]], dtype=np.float32))).unsqueeze(0)
    m, final = lookup_accept_tensor(Tensor([[0]], dtype="int32"), logits, 1.0, Tensor([[0.5]]), Tensor([[0.5, 0.5, 0.5]]))
    self.assertEqual((m.tolist(), final.tolist()), ([1], [[2]]))
    # p(d) == 1 after the min_p cut, rejected by a uniform of exactly 1: the masked row is all -inf -> its argmax, not garbage
    m, final = lookup_accept_tensor(Tensor([[0]], dtype="int32"), logits, 1.0, Tensor([[1.0 + 1e-6]]), Tensor([[0.5, 0.5, 0.5]]), min_p=0.5)
    self.assertEqual((m.tolist(), final.tolist()), ([0], [[0]]))

class TestWide(unittest.TestCase):
  N = 40

  @classmethod
  def setUpClass(cls):
    cls.ref = _ref(VARIED_PROMPT, cls.N + 2 * W)
    cls.all = list(VARIED_PROMPT) + cls.ref

  def _oracle(self, n_ok:int, every:bool=True, dist:int|None=None):
    calls = []
    def source(toks, n):
      if not every and calls: return -1, []
      calls.append(len(toks))
      true = self.all[len(toks):len(toks) + n]
      return (0 if dist is None else len(toks) - dist), true[:n_ok] + [(t + 1) % VOCAB for t in true[n_ok:]]
    return source

  def _run(self, source, **ctx): return _lookup_run(VARIED_PROMPT, self.N, source, **{"GDN_CHUNK": W, "SPEC_LOOKUP_CONFIRM": 0, **ctx})

  def test_full_accept_every_iteration(self):
    got, iters, _ = self._run(self._oracle(W - 1))
    self.assertEqual(got, self.ref[:self.N])
    wide = [si for si in iters if si[3:] == ("wide",)]
    self.assertGreaterEqual(len(wide), 4)  # several replays of the jitted wide path, not just its capture
    self.assertTrue(all(si[2] == W - 1 for si in wide), iters)

  def test_partial_accepts(self):
    # m = 0, a VERIFY(m+1) redo (m <= k = 3), a prefill-family redo (m > k)
    for n_ok in (0, 2, 5):
      got, iters, _ = self._run(self._oracle(n_ok))
      self.assertEqual(got, self.ref[:self.N], f"{n_ok=}")
      wide = [si for si in iters if si[3:] == ("wide",)]
      self.assertGreaterEqual(len(wide), 3, f"{n_ok=}")
      self.assertTrue(all(si[2] == n_ok for si in wide), f"{n_ok=} {iters}")

  def test_wide_only_after_a_confirmed_run(self):
    got, iters, _ = self._run(self._oracle(W - 1, dist=5), SPEC_LOOKUP_CONFIRM=6)
    self.assertEqual(got, self.ref[:self.N])
    kinds = [si[3] for si in iters]
    self.assertEqual(kinds[:3], ["lookup", "lookup", "wide"], iters)  # 3 + 3 accepted lookup drafts from distance 5 confirm it

  def test_wide_then_mtp_fills_the_mtp_cache(self):
    # one wide full accept, then MTP iterations: the MTP block's cache over the wide positions equals a pure MTP run's
    got, iters, model = self._run(self._oracle(W - 1, every=False))
    self.assertEqual(got, self.ref[:self.N])
    self.assertEqual(iters[0][3:], ("wide",))
    self.assertGreater(len(iters), 3)
    base = _load_gdn_varied()
    with Context(GDN_CHUNK=W):
      gen = base.speculative_generate(list(VARIED_PROMPT), k=3)
      self.assertEqual([v for _, v in zip(range(self.N), gen)], got)
      gen.close()
    lo, hi = len(VARIED_PROMPT), len(VARIED_PROMPT) + W
    a, b = (x.mtp_head.block.cache_kv[:, :, :, lo:hi].float().numpy() for x in (model, base))
    self.assertGreater(np.abs(b).max(), 0.1)
    np.testing.assert_allclose(a, b, atol=2e-2, rtol=2e-2)

  def test_sampled_wide_leaves_the_state_of_its_tokens(self):
    Tensor.manual_seed(4)
    model = _load_gdn_varied()
    toks = list(VARIED_PROMPT)
    model._lookup_source = lambda lk, t, n: (0, (self.all[len(t):len(t) + n] + [0] * n)[:n])
    with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_BACKOFF=0, SPEC_LOOKUP_CONFIRM=0, GDN_CHUNK=W):
      gen = model.speculative_generate(toks, k=3, temperature=1.0)
      first = [v for _, v in zip(range(20), gen)]
      self.assertEqual(model.spec_iter[3:], ("wide",))
      gen.close()
    self.assertTrue(all(0 <= v < VOCAB for v in first))
    more = [v for _, v in zip(range(5), model.generate(toks, temperature=0.0))]
    fresh = [v for _, v in zip(range(5), _load_gdn_varied().generate(list(VARIED_PROMPT) + first, temperature=0.0))]
    self.assertEqual(more, fresh)

  def test_warmup_covers_a_wide_request(self):
    model = _load_gdn_varied()
    with Context(SPEC_LOOKUP=1, GDN_CHUNK=W, PREFILL_CHUNK=W):
      model.warmup(spec_k=3)
      keys = set(model.spec_jit), set(model.jit)
      self.assertTrue({("lookup_ckpt",), ("lookup_accept", W, True), ("lookup_accept", W, False)} <= keys[0], keys[0])
      self.assertNotIn("_lookup_source", vars(model))
      for temperature in (0.0, 1.0):
        for n_ok in (W - 1, 2, 5):
          got, _, _ = _lookup_run(VARIED_PROMPT, 20, self._oracle(n_ok), temperature=temperature, model=model, SPEC_LOOKUP_CONFIRM=0)
          if temperature == 0.0: self.assertEqual(got, self.ref[:20])
          self.assertEqual((set(model.spec_jit), set(model.jit)), keys)  # nothing new captured on the request

if __name__ == "__main__":
  unittest.main()
