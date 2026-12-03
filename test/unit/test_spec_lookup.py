import random, unittest
import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.llm.model import LookupIndex, index_lookup_view, lookup_draft, spec_accept_tensor, lookup_accept_tensor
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

  def test_ban_cooldown_expires_recovers_and_rebans_on_miss(self):
    # AG.13b: SPEC_LOOKUP_BAN_COOLDOWN > 0 turns the turn-long ban into a token cooldown: recovers once the source matches again,
    # and re-bans immediately on a single miss if the source is still stale.
    calls = [0]
    def recovering(toks, n):
      calls[0] += 1
      true = self.all[len(toks):len(toks) + n]
      return len(toks) - 5, ([(t + 1) % VOCAB for t in true] if calls[0] <= 2 else true)
    got, iters, _ = _lookup_run(VARIED_PROMPT, self.N, recovering, SPEC_LOOKUP_BAN_COOLDOWN=8)
    self.assertEqual(got, self.ref[:self.N])
    kinds = [(si[3] if len(si) > 3 else "mtp", si[2]) for si in iters]
    self.assertEqual(kinds[:2], [("lookup", 0), ("lookup", 0)], kinds)
    self.assertEqual(kinds[2][0], "mtp", kinds)  # cooled down after the two zeros
    self.assertTrue(any(k == "lookup" and m == 3 for k, m in kinds[3:]), kinds)  # recovered after cooldown expired

    def always_wrong(toks, n): return len(toks) - 5, [(t + 1) % VOCAB for t in self.all[len(toks):len(toks) + n]]
    got2, iters2, _ = _lookup_run(VARIED_PROMPT, self.N, always_wrong, SPEC_LOOKUP_BAN_COOLDOWN=12)
    self.assertEqual(got2, self.ref[:self.N])
    n_lk = sum(len(si) > 3 for si in iters2)
    self.assertTrue(2 < n_lk <= 5, f"expected throttled re-probes on stale source, got {n_lk}: {iters2}")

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
      self.assertTrue({("accept_lookup", w, g) for w in (2, 3, 4) for g in (True, False)} <= keys[0], keys[0])
      self.assertNotIn("_lookup_source", vars(model))
    ref = _ref(VARIED_PROMPT, 20)
    all_ids = list(VARIED_PROMPT) + ref
    for temperature in (0.0, 1.0):
      for k in (1, 2, 3):
        got, _, _ = _lookup_run(VARIED_PROMPT, 20, lambda t, n: (0, all_ids[len(t):len(t) + n]), temperature=temperature, k=k, model=model)
        if temperature == 0.0: self.assertEqual(got, ref)
        self.assertEqual((set(model.spec_jit), set(model.jit)), keys)  # nothing new captured on the request

class TestLookupTier1Fast(unittest.TestCase):
  """AG.11a: tier-1 lookup runs zero eager Tensor.realize / live-graph walks (greedy and sampled), preserves the exact
  Leviathan marginal through the captured _accept_lookup_step graph, and keeps MTP cache state identical to pure MTP."""

  def test_warm_lookup_iteration_has_zero_eager_launches(self):
    import tinygrad.tensor as tensor_mod, tinygrad.engine.jit as jit_mod
    from tinygrad.uop.ops import Ops
    ref = _ref(VARIED_PROMPT, 48)
    all_ids = list(VARIED_PROMPT) + ref
    def oracle(n_ok:int):
      def src(lk, toks, n):
        true = all_ids[len(toks):len(toks) + n]
        return 0, true[:n_ok] + [(t + 1) % VOCAB for t in true[n_ok:]]
      return src
    for temperature in (0.0, 1.0):
      for n_ok in (1, 3):
        with self.subTest(temperature=temperature, n_ok=n_ok):
          model = _load_gdn_varied()
          model._lookup_source = oracle(n_ok)
          log: list[tuple[str, int]] = []
          walks = [0]
          orig_t, orig_j, orig_a = tensor_mod.run_linear, jit_mod.run_linear, tensor_mod._apply_map_to_tensors
          def spy(name, orig):
            def f(linear, *a, **kw):
              log.append((name, sum(1 for c in linear.src if c.op is Ops.CALL)))
              return orig(linear, *a, **kw)
            return f
          def spy_apply(m, name):
            walks[0] += 1
            return orig_a(m, name)
          with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_BACKOFF=0, SPEC_LOOKUP_W=1):
            gen = model.speculative_generate(list(VARIED_PROMPT), k=3, temperature=temperature)
            for _ in range(12): next(gen)  # prefill + initial capture iterations
            tensor_mod.run_linear, jit_mod.run_linear, tensor_mod._apply_map_to_tensors = spy("eager", orig_t), spy("replay", orig_j), spy_apply
            try:
              per_iter = []
              for _ in range(16):
                n0, w0 = len(log), walks[0]
                next(gen)
                if len(log) > n0 or walks[0] > w0: per_iter.append((log[n0:], walks[0] - w0))
            finally:
              tensor_mod.run_linear, jit_mod.run_linear, tensor_mod._apply_map_to_tensors = orig_t, orig_j, orig_a
            gen.close()
          self.assertGreaterEqual(len(per_iter), 3)
          self.assertNotIn(("chain", 3), model.spec_jit, "tier-1 lookup should skip the MTP draft chain")
          for launches, n_walks in per_iter:
            self.assertEqual([c for kind, c in launches if kind == "eager"], [], f"eager launch in warm lookup iter: {launches}")
            self.assertEqual(n_walks, 0, f"live-graph walk in warm lookup iter: {n_walks}")

  def test_captured_accept_lookup_step_marginal_matches_p(self):
    # Distribution test directly through the captured ("accept_lookup", 4, False) TinyJit graph (deterministic draft d:
    # accept with p(d), else resample from p with d zeroed and renormalized; fresh RNG draws across replays).
    import functools
    from tinygrad.uop.ops import UOp
    from tinygrad.llm.model import _lookup_row
    model = _load_gdn_varied()
    model.mtp_head.ready(model, 4)
    dev = model.output.weight.device
    Tensor.manual_seed(11)
    Tensor.realize(*Tensor._next_counter(dev, 0), Tensor._device_rng_counters[dev])
    V, D, N = 5, model.token_embd.weight.shape[1], 1000
    p = np.array([0.40, 0.10, 0.20, 0.05, 0.25], dtype=np.float32)
    p_row = np.full(VOCAB, -1e9, dtype=np.float32)
    p_row[:V] = np.log(p)
    verify_logits = Tensor(np.broadcast_to(p_row, (1, 4, VOCAB)).copy(), device=dev).realize()
    verify_h = Tensor.zeros(1, 4, D, device=model.blk[-1].device).contiguous().realize()
    h_last = Tensor.zeros(1, 1, D, device=model.blk[-1].device).contiguous().realize()
    temp_t = Tensor([1.0], device=dev).realize()
    v_mtp_pos = UOp.variable("mtp_pos", 0, model.max_context - 1)
    bufs: dict[tuple[int, str], Tensor] = {}
    for d in (0, 3):
      with self.subTest(d=d):
        chunk = _lookup_row(bufs, [0, d, 1, 2], dev)
        emitted, accepted_first, rejected_draws = [], 0, []
        for _ in range(N):
          rb, _, h_last = model._spec_replay(("accept_lookup", 4, False), functools.partial(model._accept_lookup_step, False),
                                             verify_logits, verify_h, chunk, h_last, temp_t, v_mtp_pos.bind(1))
          m, fin = rb.tolist()
          if m >= 1:
            accepted_first += 1
            emitted.append(d)
          else:
            emitted.append(fin)
            rejected_draws.append(fin)
        self.assertGreaterEqual(model.spec_jit[("accept_lookup", 4, False)].cnt, 2)
        np.testing.assert_allclose(accepted_first / N, p[d], atol=0.05)
        np.testing.assert_allclose(np.bincount(emitted, minlength=V)[:V] / N, p, atol=0.05)
        self.assertTrue(all(x != d for x in rejected_draws), "rejected draw must never equal deterministic draft d")

  def test_consecutive_lookup_iters_match_pure_mtp_cache(self):
    # Multiple consecutive tier-1 lookup iters (full and partial accept, greedy and low-temp sampled), exercising h_last
    # feedback across consecutive ("accept_lookup", 4, greedy) replays, then switching to pure MTP: tokens and MTP KV cache
    # must match a pure MTP run.
    ref = _ref(VARIED_PROMPT, 32)
    all_ids = list(VARIED_PROMPT) + ref
    base = _load_gdn_varied()
    gen = base.speculative_generate(list(VARIED_PROMPT), k=3, temperature=0.0)
    self.assertEqual([v for _, v in zip(range(32), gen)], ref)
    gen.close()
    lo, hi = len(VARIED_PROMPT), len(VARIED_PROMPT) + 20
    want_kv = base.mtp_head.block.cache_kv[:, :, :, lo:hi].float().numpy()
    self.assertGreater(np.abs(want_kv).max(), 0.1)
    for temperature in (0.0, 1e-4):
      for n_ok in (1, 3):
        with self.subTest(temperature=temperature, n_ok=n_ok):
          Tensor.manual_seed(5)
          def src(toks, n, n_ok=n_ok):
            if len(toks) >= len(VARIED_PROMPT) + 14: return -1, []
            true = all_ids[len(toks):len(toks) + n]
            return 0, true[:n_ok] + [(t + 1) % VOCAB for t in true[n_ok:]]
          got, iters, model = _lookup_run(VARIED_PROMPT, 32, src, temperature=temperature, k=3, SPEC_LOOKUP_W=1)
          self.assertEqual(got, ref)
          self.assertGreaterEqual(sum(si[3:] == ("lookup",) for si in iters), 3, iters)
          self.assertTrue(any(len(si) == 3 for si in iters), iters)
          got_kv = model.mtp_head.block.cache_kv[:, :, :, lo:hi].float().numpy()
          np.testing.assert_allclose(got_kv, want_kv, atol=2e-2, rtol=2e-2)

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

  def test_multi_draft_k3_marginal_and_min_p(self):
    # k=3 deterministic drafts [d0, d1, d2]: pos 0 emitted is marginally p0, and conditioned on accepting pos 0 (m>=1),
    # pos 1 emitted is marginally p1, with min_p truncation applied identically to generate().
    p0, p1, p2, pb = [0.50, 0.25, 0.15, 0.05, 0.05], [0.10, 0.45, 0.25, 0.15, 0.05], [0.20, 0.20, 0.40, 0.10, 0.10], [0.2] * 5
    def cut(d, mp): return (t := np.where(np.array(d) >= mp * max(d), d, 0.0)) / t.sum()
    B = 20000
    logits = Tensor(np.log(np.array([p0, p1, p2, pb], dtype=np.float32))).unsqueeze(0).expand(B, 4, 5)
    for min_p in (0.0, 0.25):
      with self.subTest(min_p=min_p):
        Tensor.manual_seed(23)
        drafts = Tensor([[0, 1, 2]], dtype="int32").expand(B, 3)
        m, final = lookup_accept_tensor(drafts, logits, 1.0, Tensor.rand(B, 3), Tensor.rand(B, 5), min_p=min_p)
        mn, fn = m.numpy(), final.numpy()[:, 0]
        p0c, p1c = cut(p0, min_p), cut(p1, min_p)
        emit0 = np.where(mn >= 1, 0, fn)
        np.testing.assert_allclose((mn >= 1).mean(), p0c[0], atol=0.02)
        np.testing.assert_allclose(np.bincount(emit0, minlength=5) / B, p0c, atol=0.02)
        self.assertFalse((fn[mn == 0] == 0).any())
        mask1 = mn >= 1
        emit1 = np.where(mn[mask1] >= 2, 1, fn[mask1])
        np.testing.assert_allclose((mn[mask1] >= 2).mean(), p1c[1], atol=0.025)
        np.testing.assert_allclose(np.bincount(emit1, minlength=5) / mask1.sum(), p1c, atol=0.025)
        self.assertFalse((fn[mn == 1] == 1).any())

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

  def test_adaptive_width_escalates_on_full_accept_and_resets_on_partial(self):
    # AG.13: W=4 -> full accept -> W=8 -> full accept -> W=8 -> partial (m=2) -> resets to W=4 -> full accept -> W=8
    step = [0]
    def source(toks, n):
      true = self.all[len(toks):len(toks) + n]
      s = step[0]
      step[0] += 1
      # On call 2 (third wide iter, which is at W=8), force a mismatch at draft index 2
      if s == 2: return len(toks) - 5, true[:2] + [(t + 1) % VOCAB for t in true[2:]]
      return len(toks) - 5, true
    got, iters, _ = self._run(source, SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8)
    self.assertEqual(got, self.ref[:self.N])
    wide = [(si[1], si[2]) for si in iters if si[3:] == ("wide",)]
    self.assertEqual(wide[:5], [(3, 3), (7, 7), (7, 2), (3, 3), (7, 7)], iters)

  def test_adaptive_width_wmax_after_two_requires_two_full_accepts(self):
    # AG.13b: SPEC_LOOKUP_WMAX_AFTER=2 requires two consecutive full accepts at W=4 before widening to W=8,
    # and resets the streak back to 0 on any partial accept.
    step = [0]
    def source(toks, n):
      true = self.all[len(toks):len(toks) + n]
      s = step[0]
      step[0] += 1
      if s == 3: return len(toks) - 5, true[:2] + [(t + 1) % VOCAB for t in true[2:]]
      return len(toks) - 5, true
    got, iters, _ = self._run(source, SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8, SPEC_LOOKUP_WMAX_AFTER=2)
    self.assertEqual(got, self.ref[:self.N])
    wide = [(si[1], si[2]) for si in iters if si[3:] == ("wide",)]
    self.assertEqual(wide[:6], [(3, 3), (3, 3), (7, 7), (7, 2), (3, 3), (3, 3)], iters)

  def test_adaptive_width_resets_on_source_change_and_short_tail_falls_back(self):
    # AG.13: (a) source distance change drops width back to base W; (b) short candidate tail (3 <= len < 7) falls back to W=4 wide.
    step = [0]
    def source_change(toks, n):
      true = self.all[len(toks):len(toks) + n]
      s = step[0]
      step[0] += 1
      dist = 5 if s == 0 else 9  # source changes right after first full accept at W=4
      return len(toks) - dist, true
    got, iters, _ = self._run(source_change, SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8)
    self.assertEqual(got, self.ref[:self.N])
    wide = [(si[1], si[2]) for si in iters if si[3:] == ("wide",)]
    self.assertEqual(wide[:3], [(3, 3), (3, 3), (7, 7)], iters)

    step2 = [0]
    def short_tail(toks, n):
      true = self.all[len(toks):len(toks) + n]
      s = step2[0]
      step2[0] += 1
      # On iter 1 (escalated to W=8), return only 4 candidates (< 7, >= 3): must fall back to W=4 wide, not tier-1
      return len(toks) - 5, (true[:4] if s == 1 else true)
    got2, iters2, _ = self._run(short_tail, SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8)
    self.assertEqual(got2, self.ref[:self.N])
    wide2 = [(si[1], si[2]) for si in iters2 if si[3:] == ("wide",)]
    self.assertEqual(wide2[:3], [(3, 3), (3, 3), (7, 7)], iters2)

  def test_adaptive_width_disabled_when_wmax_zero(self):
    got, iters, _ = self._run(self._oracle(W - 1, dist=5), SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=0)
    self.assertEqual(got, self.ref[:self.N])
    wide = [si for si in iters if si[3:] == ("wide",)]
    self.assertGreaterEqual(len(wide), 4)
    self.assertTrue(all(si[1] == 3 for si in wide), iters)

  def test_warmup_covers_adaptive_wide_widths(self):
    # AG.13: warmup() with SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8 captures both ("lookup_accept", 4/8, True/False);
    # an adaptive request traversing 4 -> 8 -> partial -> 4 captures nothing new (greedy and sampled).
    model = _load_gdn_varied()
    with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8, GDN_CHUNK=W, PREFILL_CHUNK=W):
      model.warmup(spec_k=3)
      keys = set(model.spec_jit), set(model.jit)
      want = {("lookup_ckpt",)} | {("lookup_accept", ww, g) for ww in (4, W) for g in (True, False)}
      self.assertTrue(want <= keys[0], keys[0])
      self.assertNotIn("_lookup_source", vars(model))
      for temperature in (0.0, 1.0):
        step = [0]
        def src(toks, n, step=step):
          true = (self.all[len(toks):len(toks) + n] + [0] * n)[:n]
          s = step[0]
          step[0] += 1
          if s == 2: return len(toks) - 5, true[:2] + [(t + 1) % VOCAB for t in true[2:]]
          return len(toks) - 5, true
        got, _, _ = _lookup_run(VARIED_PROMPT, 24, src, temperature=temperature, model=model,
                                SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8, SPEC_LOOKUP_CONFIRM=0, GDN_CHUNK=W)
        if temperature == 0.0: self.assertEqual(got, self.ref[:24])
        self.assertEqual((set(model.spec_jit), set(model.jit)), keys)

class TestLookupShadow(unittest.TestCase):
  """AG.14: normalized prompt shadow views in LookupIndex and lazy wiring in speculative_generate."""

  def test_priority_order_and_negative_src_continuity(self):
    # Prompt has [10, 11, 12, 99] (raw match for [10, 11, 12] -> 99);
    # old priority view has [10, 11, 12, 70, 71]; new priority view has [10, 11, 12, 80, 81, 82, 83, 10, 11, 12, 89];
    # fallback view has [30, 31, 32, 60, 61] (not in prompt) and [10, 11, 12, 50] (must lose to raw prompt).
    prompt = [10, 11, 12, 99, 20, 21, 22, 98]
    p_old = [10, 11, 12, 70, 71]
    p_new = [10, 11, 12, 80, 81, 10, 11, 12, 82, 83, 84, 10, 11, 12, 89]
    f_view = [30, 31, 32, 60, 61, 62, 10, 11, 12, 50]
    lk = LookupIndex(3, prompt_len=len(prompt), priority_views=[p_old, p_new], fallback_views=[f_view])

    # 1) Newest priority view beats both older priority view and raw prompt (note: last occurrence in p_new is -> [89])
    toks = prompt + [10, 11, 12]
    j, cand = lk.draft(toks, 4)
    src = len(toks) - j
    self.assertLess(src, -1)
    self.assertEqual(cand, [89])

    # 2) Active pref_src stays locked onto the exact continuation offset even across a repeated n-gram later in the same view!
    toks2 = prompt + [10, 11, 12, 80, 81]
    lk2 = LookupIndex(3, prompt_len=len(prompt), priority_views=[p_new])
    # First match [12, 80, 81] -> uniquely at index 5 in p_new, followed by [10, 11, 12, 82, 83, 84]
    j1, c1 = lk2.draft(toks2, 4)
    s1 = len(toks2) - j1
    self.assertLess(s1, -1)
    self.assertEqual(c1, [10, 11, 12, 82])
    # Advance by 3 tokens so suffix is [10, 11, 12] (which ALSO appears later in p_new before 89!): pref_src must keep us at 82, 83, 84!
    toks2.extend([10, 11, 12])
    lk2.pref_src = s1
    j2, c2 = lk2.draft(toks2, 3)
    self.assertEqual(len(toks2) - j2, s1)
    self.assertEqual(c2, [82, 83, 84])

    # 3) Generated output (`j_main >= prompt_len`) beats priority_views when no pref_src is active
    lk.pref_src = -1
    toks_out = prompt + [10, 11, 12, 44, 45, 10, 11, 12]
    jo, co = lk.draft(toks_out, 3)
    self.assertGreaterEqual(jo, len(prompt))
    self.assertEqual(co, [44, 45, 10])

    # 4) Raw prompt beats fallback_views; fallback_views consulted only on raw miss
    lk_fb = LookupIndex(3, prompt_len=len(prompt), fallback_views=[f_view])
    jr, cr = lk_fb.draft(prompt + [10, 11, 12], 3)
    self.assertEqual(jr, 3)
    self.assertEqual(cr, [99, 20, 21])
    jf, cf = lk_fb.draft(prompt + [30, 31, 32], 3)
    self.assertLess(len(prompt) + 3 - jf, -1)
    self.assertEqual(cf, [60, 61, 62])

  def test_speculative_generate_shadow_lazy_and_wide(self):
    ref = _ref(VARIED_PROMPT, 44)
    for is_priority in (True, False):
      with self.subTest(is_priority=is_priority):
        # Default SPEC_LOOKUP_SHADOW=0: callable is never invoked, output matches ref
        calls_off = [0]
        def build_off():
          calls_off[0] += 1
          return ([ref], []) if is_priority else ([], [ref])
        model_off = _load_gdn_varied()
        with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_SHADOW=0, SPEC_LOOKUP_NGRAM=2, SPEC_LOOKUP_CONFIRM=6,
                     SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8, SPEC_LOOKUP_BACKOFF=0, GDN_CHUNK=8):
          gen_off = model_off.speculative_generate(list(VARIED_PROMPT), k=3, temperature=0.0, lookup_views=build_off)
          got_off = [v for _, v in zip(range(40), gen_off)]
          gen_off.close()
        self.assertEqual(got_off, ref[:40])
        self.assertEqual(calls_off[0], 0)

        # SPEC_LOOKUP_SHADOW=1: callable invoked lazily AFTER token 0 (TTFT), drives tier-1 + tier-2 wide full accepts
        calls_on = [0]
        def build_on():
          calls_on[0] += 1
          return ([ref], []) if is_priority else ([], [ref])
        model_on = _load_gdn_varied()
        iters = []
        with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_SHADOW=1, SPEC_LOOKUP_NGRAM=2, SPEC_LOOKUP_CONFIRM=6,
                     SPEC_LOOKUP_W=4, SPEC_LOOKUP_WMAX=8, SPEC_LOOKUP_BACKOFF=0, GDN_CHUNK=8):
          gen_on = model_on.speculative_generate(list(VARIED_PROMPT), k=3, temperature=0.0, lookup_views=build_on)
          first = next(gen_on)
          self.assertEqual(calls_on[0], 0, "lookup_views must not run before token 0 (TTFT)")
          got_on = [first]
          for _ in range(39):
            got_on.append(next(gen_on))
            if (si := getattr(model_on, "spec_iter", None)) is not None and (not iters or iters[-1] is not si): iters.append(si)
          gen_on.close()
        self.assertEqual(calls_on[0], 1)
        self.assertEqual(got_on, ref[:40])
        wide = [(si[1], si[2]) for si in iters if si[3:] == ("wide",)]
        self.assertTrue(any(d == 7 and m == 7 for d, m in wide), f"expected escalated W=8 full accept from shadow view, got {iters}")

  def test_main_fast_path_pref_src_continuity_and_toggle(self):
    # AG.14b: pref_src exact-offset continuity works on the main-only fast path (empty pviews/fviews) too, staying locked
    # onto the active copy offset across repeated n-grams, and can be toggled off via SPEC_LOOKUP_PREF=0.
    prompt = [1, 2, 3, 10, 11, 12, 50, 51, 52, 10, 11, 12, 99, 98]
    lk = LookupIndex(3)
    toks = prompt + [1, 2, 3]
    ja, ca = lk.draft(toks, 4)
    sa = len(toks) - ja
    self.assertEqual((ja, ca), (3, [10, 11, 12, 50]))
    toks.extend([10, 11, 12])
    # With pref_src unset (-1): last-occurrence lookup jumps to j=12 -> [99, 98, 1]
    jb_off, cb_off = lk.draft(toks, 3)
    self.assertEqual((jb_off, cb_off), (12, [99, 98, 1]))
    # With pref_src = sa: stays locked at j=6 -> [50, 51, 52]
    lk.pref_src = sa
    jb_on, cb_on = lk.draft(toks, 3)
    self.assertEqual((len(toks) - jb_on, cb_on), (sa, [50, 51, 52]))

    # End-to-end speculative_generate: (a) main-only path (SPEC_LOOKUP_SHADOW=0) under SPEC_LOOKUP_PREF=0/1 stays greedy-identical;
    # (b) with a decoy repeat of a 2-gram at the end of a view, SPEC_LOOKUP_PREF=1 stays locked past the decoy while =0 jumps to it.
    short_prompt = list(VARIED_PROMPT) + [20, 21] + list(VARIED_PROMPT)
    ref_short = _ref(short_prompt, 24)
    for pref_flag in (0, 1):
      with self.subTest(main_pref=pref_flag):
        got, _, _ = _lookup_run(short_prompt, 24, SPEC_LOOKUP_NGRAM=2, SPEC_LOOKUP_PREF=pref_flag,
                                SPEC_LOOKUP_CONFIRM=6, SPEC_LOOKUP_W=4, GDN_CHUNK=8)
        self.assertEqual(got, ref_short)

    ref = _ref(VARIED_PROMPT, 36)
    # Put decoy copies of EVERY 2-gram in ref[6:18] at the end of the view so last-occurrence lookup breaks mid-run when PREF=0
    decoy_view = list(ref[:36]) + [x for i in range(6, 18, 2) for x in (ref[i], ref[i + 1], 499, 498)]
    wacc = {}
    for pref_flag in (0, 1):
      with self.subTest(decoy_pref=pref_flag):
        model = _load_gdn_varied()
        iters = []
        with Context(SPEC_LOOKUP=1, SPEC_LOOKUP_SHADOW=1, SPEC_LOOKUP_PREF=pref_flag, SPEC_LOOKUP_NGRAM=2,
                     SPEC_LOOKUP_CONFIRM=4, SPEC_LOOKUP_W=4, SPEC_LOOKUP_BACKOFF=0, GDN_CHUNK=8):
          gen = model.speculative_generate(list(VARIED_PROMPT), k=3, temperature=0.0, lookup_views=([decoy_view], []))
          got = []
          for _ in range(32):
            got.append(next(gen))
            if (si := getattr(model, "spec_iter", None)) is not None and (not iters or iters[-1] is not si): iters.append(si)
          gen.close()
        self.assertEqual(got, ref[:32])
        wacc[pref_flag] = sum(si[2] for si in iters if si[3:] == ("wide",))
    self.assertGreater(wacc[1], wacc[0], f"expected SPEC_LOOKUP_PREF=1 to keep wide run past decoys: {wacc}")

  def test_preindexed_view_reused_directly(self):
    # AG.14b: LookupIndex reuses pre-built IndexedView = (ids, ends) without rebuilding the n-gram dict.
    ids = [10, 11, 12, 77, 78, 79]
    iv = index_lookup_view(ids, 3)
    lk = LookupIndex(3, prompt_len=4, priority_views=[iv])
    self.assertIs(lk.pviews[0][0], ids)
    self.assertIs(lk.pviews[0][1], iv[1])
    j, cand = lk.draft([1, 2, 3, 4, 10, 11, 12], 3)
    self.assertLess(7 - j, -1)
    self.assertEqual(cand, [77, 78, 79])

if __name__ == "__main__":
  unittest.main()
