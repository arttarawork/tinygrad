import random, unittest
from unittest.mock import Mock
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.llm.model import AdaptiveK, parse_spec_k_cost
from tinygrad.llm.serve import _spec_gen
from test.unit.test_spec_decode import _load, _load_gdn, _run, _wrong_logits, VOCAB


class TestAdaptiveKController(unittest.TestCase):
  def test_parse_spec_k_cost(self):
    self.assertEqual(parse_spec_k_cost("27.6+6.0,30.5+10.0,33.0+16.5"), ((27.6, 6.0), (30.5, 10.0), (33.0, 16.5)))
    self.assertEqual(parse_spec_k_cost("25.0, 30.0+4.5"), ((25.0, 0.0), (30.0, 4.5)))
    with self.assertRaises(AssertionError): parse_spec_k_cost("")
    with self.assertRaises(AssertionError): parse_spec_k_cost("0+1.0")
    with self.assertRaises(AssertionError): parse_spec_k_cost("27.6+-1.0")

  def test_unbiased_k_invariant_estimator(self):
    # For geometric survival p, E[m] / E[min(m+1, k)] == p identically for every k in {1, 2, 3}.
    rng = random.Random(42)
    for p in (0.35, 0.65, 0.90):
      for k in (1, 2, 3):
        s, t = 0, 0
        for _ in range(4000):
          m = 0
          while m < k and rng.random() < p: m += 1
          s += m
          t += min(m + 1, k)
        self.assertAlmostEqual(s / t, p, delta=0.025, msg=f"biased for {p=} {k=}")

  def test_short_vs_long_context_switching(self):
    # Short context (2k): drops to k=1 under repeated rejections, recovers to k=3 under full accepts
    ctl = AdaptiveK(k_max=3, k_init=3)
    for _ in range(12): ctl.update(ctl.k, 0, 2048)
    self.assertEqual(ctl.k, 1)
    for _ in range(15): ctl.update(ctl.k, ctl.k, 2048)
    self.assertEqual(ctl.k, 3)

    # Long context (131k): stays k=2 at moderate p (~0.70), promotes to k=3 at high p (>0.90), drops to k=1 at low p
    ctl_long = AdaptiveK(k_max=3, k_init=2, p_prior=0.70, prior_weight=4.0)
    for _ in range(12):
      # Alternating m=1, m=2 at k=2 -> empirical p ~ 3/4 = 0.75 (below 0.85 promote threshold at 131k)
      ctl_long.update(ctl_long.k, 1, 131072)
      ctl_long.update(ctl_long.k, 2, 131072)
    self.assertEqual(ctl_long.k, 2)
    for _ in range(15): ctl_long.update(ctl_long.k, ctl_long.k, 131072)
    self.assertEqual(ctl_long.k, 3)
    for _ in range(15): ctl_long.update(ctl_long.k, 0, 131072)
    self.assertEqual(ctl_long.k, 1)

  def test_hysteresis_and_env_override(self):
    # Custom cost table where k=1 is overwhelmingly cheapest forces immediate switch to k=1
    with Context(SPEC_K_COST="10.0+0.0,40.0+0.0,80.0+0.0"):
      ctl = AdaptiveK(k_max=3, k_init=3)
      ctl.update(3, 3, 2048)
      self.assertEqual(ctl.k, 1)
    # Huge hysteresis suppresses switching even when another k is slightly faster
    ctl_h = AdaptiveK(k_max=3, k_init=2, hyst=5.0)
    for _ in range(20): ctl_h.update(ctl_h.k, ctl_h.k, 2048)
    self.assertEqual(ctl_h.k, 2)


class TestAdaptiveKSpecGenerate(unittest.TestCase):
  def test_off_is_byte_identical_greedy_and_sampled(self):
    prompt = [1, 2, 3]
    with Context(SPEC_ADAPTIVE_K=0):
      Tensor.manual_seed(7)
      m1 = _load_gdn(seed=1)
      out1 = [v for _, v in zip(range(12), m1.speculative_generate(list(prompt), k=3, temperature=1.0))]
      Tensor.manual_seed(7)
      m2 = _load_gdn(seed=1)
      out2 = [v for _, v in zip(range(12), m2.speculative_generate(list(prompt), k=3, temperature=1.0))]
    self.assertEqual(out1, out2)

  def test_forced_mismatch_adapts_down_and_matches_generate(self):
    prompt = [1, 2, 3]
    wrong = _wrong_logits(VOCAB - 1)
    for loader in (_load, _load_gdn):
      ref = _run(loader(seed=2), prompt, 18, spec=False)
      model = loader(seed=2)
      assert model.mtp_head is not None
      model.mtp_head.draft = lambda owner, h, tok_ids, start_pos: wrong
      ks: list[int] = []
      with Context(SPEC_ADAPTIVE_K=1, SPEC_ADAPTIVE_DECAY=0.5):
        gen = model.speculative_generate(list(prompt), k=3, temperature=0.0)
        got: list[int] = []
        last_iter = 0
        for _, v in zip(range(18), gen):
          got.append(v)
          si = getattr(model, "spec_iter", (0, 0, 0))
          if si[0] != last_iter:
            last_iter = si[0]
            ks.append(si[1])
        gen.close()
      self.assertEqual(got, ref)
      self.assertIn(3, ks, f"expected initial k=3 in {ks}")
      self.assertIn(1, ks, f"expected adaptive drop to k=1 in {ks}")

  def test_regime_switch_drops_and_recovers_while_token_identical(self):
    # Phase 1: wrong drafts drop k 3 -> 1; Phase 2: oracle drafts matching ref recover k 1 -> 3
    prompt = [1, 2, 3]
    ref = _run(_load_gdn(seed=3), prompt, 30, spec=False)
    full = prompt + ref
    wrong = _wrong_logits(VOCAB - 1)
    phase = {"calls": 0}
    def switching_draft(owner, h, tok_ids, start_pos):
      phase["calls"] += 1
      pos = start_pos if isinstance(start_pos, int) else start_pos.unbind()[1]
      if phase["calls"] <= 12 or pos + 1 >= len(full): return wrong
      return _wrong_logits(full[pos + 1])

    model = _load_gdn(seed=3)
    assert model.mtp_head is not None
    model.mtp_head.draft = switching_draft
    ks: list[int] = []
    with Context(SPEC_ADAPTIVE_K=1, SPEC_ADAPTIVE_DECAY=0.5):
      gen = model.speculative_generate(list(prompt), k=3, temperature=0.0)
      got: list[int] = []
      last_iter = 0
      for _, v in zip(range(24), gen):
        got.append(v)
        si = getattr(model, "spec_iter", (0, 0, 0))
        if si[0] != last_iter:
          last_iter = si[0]
          ks.append(si[1])
      gen.close()
    self.assertEqual(got, ref[:24])
    self.assertEqual(ks[0], 3)
    self.assertIn(1, ks, f"never dropped to k=1: {ks}")
    self.assertEqual(ks[-1], 3, f"never recovered to k=3: {ks}")

  def test_sampled_adaptive_gdn_runs_cleanly(self):
    prompt = [1, 2, 3]
    model = _load_gdn(seed=4)
    Tensor.manual_seed(11)
    with Context(SPEC_ADAPTIVE_K=1, SPEC_ADAPTIVE_DECAY=0.6):
      out = [v for _, v in zip(range(14), model.speculative_generate(list(prompt), k=3, temperature=1.0, k_init=2))]
    self.assertEqual(len(out), 14)
    self.assertTrue(all(0 <= t < VOCAB for t in out))

  def test_serve_spec_gen_wiring(self):
    from tinygrad.llm import serve as sv
    model = Mock()
    server = Mock()
    server.spec_k = 2
    old_short, old_ctx = sv.SPEC_TOKENS_SHORT, sv.SPEC_SHORT_CONTEXT
    try:
      sv.SPEC_TOKENS_SHORT, sv.SPEC_SHORT_CONTEXT = 3, 100
      with Context(SPEC_ADAPTIVE_K=0):
        _spec_gen(model, server, [0] * 120, 0.6)
        model.speculative_generate.assert_called_once_with([0] * 120, k=2, temperature=0.6)
      model.reset_mock()
      with Context(SPEC_ADAPTIVE_K=1):
        _spec_gen(model, server, [0] * 120, 0.6)
        model.speculative_generate.assert_called_once_with([0] * 120, k=3, temperature=0.6, k_init=2)
    finally:
      sv.SPEC_TOKENS_SHORT, sv.SPEC_SHORT_CONTEXT = old_short, old_ctx


if __name__ == "__main__":
  unittest.main()
