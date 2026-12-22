"""Q4.3b: top_k / top_p -- sample_filter_mask against a numpy oracle of llama.cpp's top_k -> top_p (ties at the cut kept whole), the
speculative accept tests' first emitted token distributed as the filtered target (and never outside its support), the filter wired
through generate / speculative_generate on the tiny qwen4exp model (top_k=1 sampled == greedy), and the server's request fields and
per-arch defaults."""
import pathlib, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import test.unit.test_qwen4_core as core  # sets KV_F32=1 before tinygrad.llm loads
from tinygrad import Tensor, Context
from tinygrad.llm.model import Transformer, TransformerConfig, sample_filter_mask, sample_logits, split_temp, spec_accept_tensor, \
  lookup_accept_tensor
import tinygrad.llm.serve as srv

def oracle_mask(l:np.ndarray, k:int, p:float) -> np.ndarray:
  """llama.cpp: top_k keeps the k largest, top_p (on softmax(raw logits) over the survivors, sorted) the shortest prefix whose
  cumulative probability reaches p, at least one token; values tied at a cut are kept together."""
  if k <= 0 and p >= 1: return np.ones_like(l, dtype=bool)
  vals, cnts = np.unique(l, return_counts=True)
  vals, cnts = vals[::-1], cnts[::-1]
  keep = np.ones(len(vals), dtype=bool)
  if k > 0: keep &= (np.cumsum(cnts) - cnts) < k
  z = np.exp(l - l.max()).sum() if k <= 0 else (cnts * np.exp(vals - vals[0]))[keep].sum()
  mass = np.where(keep, cnts * np.exp(vals - vals[0]) / z, 0)
  if p < 1: keep &= (np.cumsum(mass) - mass) < p
  keep[0] = True
  return l >= vals[keep].min()

def mask(l:np.ndarray, k:int, p:float, kmax:int=0) -> np.ndarray:
  return sample_filter_mask(Tensor(l.astype(np.float32)), Tensor([float(k), p]), kmax).numpy()

def filtered_probs(l:np.ndarray, k:int, p:float, temp:float) -> np.ndarray:
  e = np.where(oracle_mask(l, k, p), np.exp((l - l.max()) / temp), 0)
  return e / e.sum()

class TestFilterMask(unittest.TestCase):
  def test_random_vs_oracle(self):
    rng = np.random.default_rng(0)
    rows = (rng.standard_normal((6, 50)) * 2).astype(np.float32)
    for k, p in ((0, 0.9), (5, 1.0), (20, 0.95), (20, 0.8), (3, 0.5), (1, 1.0), (0, 0.3), (50, 0.99), (7, 0.0)):
      got = mask(rows, k, p)
      for r in range(rows.shape[0]): np.testing.assert_array_equal(got[r], oracle_mask(rows[r], k, p), err_msg=f"{k=} {p=} row {r}")

  def test_ties_at_kth(self):
    l = np.array([5, 4, 4, 4, 1, 0], dtype=np.float32)
    np.testing.assert_array_equal(mask(l, 2, 1.0), [True, True, True, True, False, False])
    np.testing.assert_array_equal(mask(l, 4, 1.0), oracle_mask(l, 4, 1.0))
    np.testing.assert_array_equal(mask(l, 5, 1.0), [True] * 5 + [False])

  def test_top_p_boundary(self):
    l = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float32))
    for p, n in ((0.0, 1), (0.5 - 1e-4, 1), (0.5 + 1e-4, 2), (0.8 - 1e-4, 2), (0.8 + 1e-4, 3), (0.9999, 3)):
      self.assertEqual(int(mask(l, 0, p).sum()), n, p)
    self.assertEqual(int(mask(l, 0, 0.6).sum()), 2)
    self.assertEqual(int(mask(l, 2, 0.6).sum()), 1)  # renormalized over the top_k survivors: 0.5/0.8 = 0.625 >= 0.6
    self.assertEqual(int(mask(l, 2, 0.625 + 1e-3).sum()), 2)
    self.assertEqual(int(mask(l, 2, 0.625 - 1e-3).sum()), 1)

  def test_k_larger_than_vocab_and_off(self):
    l = np.array([0.3, -1.0, 2.0, -np.inf, 0.3], dtype=np.float32)
    self.assertTrue(mask(l, 100, 1.0)[[0, 1, 2, 4]].all())
    self.assertTrue(mask(l, 0, 1.0).all())   # both off: everything, -inf included
    np.testing.assert_array_equal(mask(l, 100, 0.99), oracle_mask(l, 100, 0.99))
    t = Tensor([0.7])
    self.assertIs(split_temp(t)[0], t)       # an unpacked temperature input is passed through untouched
    self.assertIsNone(split_temp(t)[1])

  def test_kmax_ceiling(self):
    # ponytail ceiling: top_p with top_k off is cut at the kmax-th distinct value when the nucleus is wider
    l = np.arange(20, dtype=np.float32)[::-1] * 0.01
    self.assertEqual(int(mask(l, 0, 0.99, kmax=4).sum()), 4)
    self.assertEqual(int(mask(l, 3, 1.0, kmax=4).sum()), 3)  # top_k <= kmax stays exact

  def test_radix_exact_past_kmax(self):
    # Q4.4c: the radix thresholds have no kmax ceiling -- a wide nucleus, a large top_k, a vocab past one 256-row (padded), ties, signs
    l = np.arange(20, dtype=np.float32)[::-1] * 0.01
    np.testing.assert_array_equal(mask(l, 0, 0.99), oracle_mask(l, 0, 0.99))
    rng = np.random.default_rng(3)
    big = np.round(rng.standard_normal((2, 1000)) * 3, 1).astype(np.float32)  # rounded: many ties
    for k, p in ((0, 0.999), (300, 1.0), (300, 0.97), (0, 0.5), (1, 0.9)):
      got = mask(big, k, p)
      for r in range(2): np.testing.assert_array_equal(got[r], oracle_mask(big[r], k, p), err_msg=f"{k=} {p=} row {r}")

  def test_batched_rows(self):
    rng = np.random.default_rng(1)
    l = rng.standard_normal((2, 3, 30)).astype(np.float32)
    got = mask(l, 6, 0.7)
    for i in range(2):
      for j in range(3): np.testing.assert_array_equal(got[i, j], oracle_mask(l[i, j], 6, 0.7))

class TestSpeculativePreservesFilteredDistribution(unittest.TestCase):
  N, V, K, TEMP, TOPK, TOPP = 20000, 10, 2, 0.8, 4, 0.9
  def setUp(self):
    rng = np.random.default_rng(2)
    self.p = (rng.standard_normal((self.K + 1, self.V)) * 1.5).astype(np.float32)
    self.q = (rng.standard_normal((self.K, self.V)) * 1.5).astype(np.float32)
    self.target = filtered_probs(self.p[0], self.TOPK, self.TOPP, self.TEMP)
    self.support = set(np.nonzero(self.target)[0].tolist())
    self.filt = Tensor([float(self.TOPK), self.TOPP])
    self.rng = rng
  def check(self, first:np.ndarray, tv_max:float=0.02):
    self.assertTrue(set(first.tolist()) <= self.support, "emitted a token outside the filtered support")
    tv = 0.5 * np.abs(np.bincount(first, minlength=self.V) / len(first) - self.target).sum()
    self.assertLess(tv, tv_max)

  def test_plain_sampler(self):
    Tensor.manual_seed(3)
    first = sample_logits(Tensor(np.broadcast_to(self.p[0], (self.N, self.V)).copy()), Tensor([self.TEMP]), filt=self.filt).numpy()[:, 0]
    self.check(first)

  def test_spec_accept(self):
    # the draft q is unfiltered (what _draft_step draws); p is cut by the filter inside the accept test
    qd = np.exp(self.q / self.TEMP)
    qd /= qd.sum(-1, keepdims=True)
    drafts = np.stack([self.rng.choice(self.V, self.N, p=qd[i]) for i in range(self.K)], 1).astype(np.int32)
    Tensor.manual_seed(4)
    m, final = spec_accept_tensor(Tensor(drafts), Tensor(np.broadcast_to(self.q, (self.N, self.K, self.V)).copy()),
                                  Tensor(np.broadcast_to(self.p, (self.N, self.K + 1, self.V)).copy()), self.TEMP,
                                  Tensor.rand(self.N, self.K), Tensor.rand(self.N, self.K + 1, self.V), filt=self.filt)
    m_np, f_np = m.numpy(), final.numpy()
    self.check(np.where(m_np >= 1, drafts[:, 0], f_np[:, 0]))
    self.assertGreater((m_np >= 1).mean(), 0.05)  # the test exercises accepts, not only resamples

  def test_lookup_accept(self):
    # a deterministic draft (q one-hot): once a token in the support, once one outside it (always rejected)
    for d in (int(np.argmax(self.target)), next(i for i in range(self.V) if i not in self.support)):
      Tensor.manual_seed(5 + d)
      p_logits = Tensor(np.broadcast_to(self.p[:2], (self.N, 2, self.V)).copy())
      m, final = lookup_accept_tensor(Tensor.full((self.N, 1), d, dtype="int32"), p_logits, self.TEMP, Tensor.rand(self.N, 1),
                                      Tensor.rand(self.N, self.V), filt=self.filt)
      self.check(np.where(m.numpy() >= 1, d, final.numpy()[:, 0]))

def take(gen, n:int) -> list[int]: return [x for _, x in zip(range(n), gen)]

class TestQwen4Wiring(unittest.TestCase):
  PROMPT = [11, 4, 60, 7, 7, 1, 30, 22]
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.path = pathlib.Path(cls.tmp.name) / "qwen4-tiny.gguf"
    core.build_gguf(cls.path, np.random.default_rng(0))
    cls.ctx = Context(GDN_CHUNK=4)
    cls.ctx.__enter__()
  @classmethod
  def tearDownClass(cls):
    cls.ctx.__exit__(None, None, None)
    cls.tmp.cleanup()

  def test_top1_sampled_equals_greedy(self):
    with Context(MTP=1): model = Transformer.from_gguf(self.path, core.MAX_CTX)[0]
    self.assertTrue(model.sample_filter)
    ref = take(model.generate(list(self.PROMPT)), 12)
    self.assertEqual(take(model.generate(list(self.PROMPT), temperature=1.0, top_k=1), 12), ref)
    self.assertEqual(take(model.generate(list(self.PROMPT), temperature=1.0, top_p=1e-6), 12), ref)
    self.assertEqual(take(model.speculative_generate(list(self.PROMPT), k=2, temperature=1.0, top_k=1), 12), ref)
    self.assertEqual(take(model.speculative_generate(list(self.PROMPT), k=2, temperature=1.0, top_k=20, top_p=1e-6), 12), ref)
    out = take(model.speculative_generate(list(self.PROMPT), k=2, temperature=1.0, top_k=20, top_p=0.95), 12)  # runs, in vocab
    self.assertTrue(all(0 <= t < core.VOCAB for t in out))

class TestNoFilterProcess(unittest.TestCase):
  def test_plain_model_unchanged(self):
    model = Transformer(TransformerConfig(num_blocks=1, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=1, norm_eps=1e-5, vocab_size=40,
                                          head_dim=8, rope_theta=10000.0, rope_dim=8, v_head_dim=8, max_context=16))
    self.assertFalse(model.sample_filter)
    self.assertEqual(model._temp_input(0.7, 0, 1.0, "CPU").shape, (1,))
    with self.assertRaises(ValueError): model._temp_input(0.7, 20, 1.0, "CPU")

class TestServerFields(unittest.TestCase):
  def test_request_top(self):
    self.assertEqual(srv.request_top({}, True), (0, 1.0))  # env unset: off, today's sampler
    self.assertEqual(srv.request_top({}, True, qwen4=True), (20, 0.95))
    self.assertEqual(srv.request_top({}, False, qwen4=True), (20, 0.8))
    self.assertEqual(srv.request_top({"top_k": 5, "top_p": 0.5}, True, qwen4=True), (5, 0.5))
    self.assertEqual(srv.request_top({"top_k": 0, "top_p": None}, False, qwen4=True), (0, 0.8))
    with patch.object(srv, "DEFAULT_TOP_K", 40), patch.object(srv, "DEFAULT_TOP_P", 0.9):
      self.assertEqual(srv.request_top({}, False), (40, 0.9))
      self.assertEqual(srv.request_top({"top_p": 1}, False), (40, 1.0))

  def test_run_model_routes(self):
    from tinygrad.llm.serve import Handler
    seen = []
    def generate(ids, temperature=0.0, vision=None, presence_penalty=0.0, **kw):
      seen.append(("plain", kw))
      yield 0
    def speculative_generate(ids, k=3, temperature=0.0, **kw):
      seen.append(("spec", kw))
      yield 0
    class Tok:
      def is_end(self, i): return i == 0
      def stream_decoder(self): return lambda i=None: ""
    model = SimpleNamespace(get_start_pos=lambda ids: 0, generate=generate, speculative_generate=speculative_generate, mtp_head=object(),
                            max_context=4096, sample_filter=True)
    h = Handler.__new__(Handler)
    h.server = SimpleNamespace(model=model, tok=Tok(), mtp=False, spec_k=3, state_cache_mb=0, vision=None, last=None)
    list(h.run_model([1], "m", temperature=1.0, top_k=20, top_p=0.95))
    list(h.run_model([1], "m", temperature=0.0, top_k=20, top_p=0.95))   # greedy ignores both
    h.server.mtp = True
    list(h.run_model([1], "m", temperature=0.7, top_k=20, top_p=0.8))
    model.sample_filter = False
    list(h.run_model([1], "m", temperature=0.7, top_k=20, top_p=0.8))    # a process without the filter drops them
    self.assertEqual(seen, [("plain", {"top_k": 20, "top_p": 0.95}), ("plain", {}), ("spec", {"top_k": 20, "top_p": 0.8}), ("spec", {})])

if __name__ == "__main__":
  unittest.main()
