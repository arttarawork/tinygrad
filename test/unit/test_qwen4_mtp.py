"""Q4.2: qwen4exp's MTP head (Qwen4MTPHead) and speculative decoding on the tiny random-weight qwen4exp GGUF of test_qwen4_core.py:
greedy speculative_generate == generate for k = 1..3 (dense and sparse QSA regime, real and forced-accept drafts), a numpy oracle of one
draft step written from llama.cpp src/models/qwen4exp.cpp graph_mtp (:590-679), and the state after a partial accept == a plain run's."""
import pathlib, tempfile, unittest
import numpy as np
import gguf
import test.unit.test_qwen4_core as core  # sets KV_F32=1 before tinygrad.llm.model is imported
from tinygrad import Tensor, Context
from tinygrad.llm.model import Transformer, Qwen4MTPHead, HCTransformerBlock, GatedDeltaNetBlock, MTPHead

PROMPTS = ([3, 9, 2], [11, 4, 60, 7, 7, 1, 30, 22, 5, 9], np.random.default_rng(11).integers(0, core.VOCAB, 24).tolist())
N_GEN = 24  # the longest prompt ends at 48 tokens: well past the indexer budget (16 + 3 keys), i.e. the sparse regime

def take(gen, n:int) -> list[int]: return [x for _, x in zip(range(n), gen)]

class TestQwen4MTP(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.path = pathlib.Path(cls.tmp.name) / "qwen4-tiny.gguf"
    core.build_gguf(cls.path, np.random.default_rng(0))
    cls.ctx = Context(GDN_CHUNK=4)  # 4-token prompt chunks (CPU's default is 1)
    cls.ctx.__enter__()
    plain = cls.load(mtp=0)
    cls.ref = {tuple(p): take(plain.generate(list(p)), N_GEN) for p in PROMPTS}
  @classmethod
  def tearDownClass(cls):
    cls.ctx.__exit__(None, None, None)
    cls.tmp.cleanup()
  @classmethod
  def load(cls, mtp:int=1) -> Transformer:
    with Context(MTP=mtp): return Transformer.from_gguf(cls.path, core.MAX_CTX)[0]

  def test_load(self):
    model = self.load()
    mh = model.mtp_head
    assert isinstance(mh, Qwen4MTPHead)
    self.assertIsInstance(mh.block, HCTransformerBlock)
    self.assertTrue(hasattr(mh.block, "indexer"))
    r = gguf.GGUFReader(str(self.path))
    raw = {t.name: np.asarray(t.data, dtype=np.float32).reshape(-1) for t in r.tensors if t.name.startswith(f"blk.{core.TRUNK}.")}
    p = f"blk.{core.TRUNK}."
    for name, w in ((p + "nextn.eh_proj.weight", mh.eh_proj.weight), (p + "nextn.enorm.weight", mh.enorm.weight),
                    (p + "nextn.hnorm.weight", mh.hnorm.weight), (p + "nextn.hc_head_norm.weight", mh.hc_head.norm["weight"]),
                    (p + "nextn.hc_head_down.weight", mh.hc_head.down.weight), (p + "nextn.hc_head_up.weight", mh.hc_head.up.weight),
                    (p + "hc_attn_down_inject.weight", mh.block.hc_attn.down.weight), (p + "hc_ffn_up.weight", mh.block.hc_ffn.up.weight),
                    (p + "indexer.q_proj.weight", mh.block.indexer.q_proj.weight), (p + "ffn_down_exps.weight", mh.block.ffn_down_exps.weight)):
      assert w is not None
      np.testing.assert_allclose(w.float().numpy().reshape(-1), raw[name], rtol=1e-3, atol=1e-3, err_msg=name)

  def test_draft_step_oracle(self):
    """one draft step against numpy (graph_mtp): attention/FFN inside the block stubbed (they are the trunk's attention block's, tested
    there); everything MTP-specific -- enorm, per-stream hnorm, eh_proj on [e | h_s], the block's two mixers, hc_head, output -- is real"""
    model = self.load()
    mh = model.mtp_head
    assert isinstance(mh, Qwen4MTPHead)
    blk = mh.block
    blk._attention = lambda x, start_pos, rope=None: x.tanh()  # type: ignore[method-assign]
    blk._feed_forward = lambda x: x * 3.0  # type: ignore[method-assign]
    rng = np.random.default_rng(12)
    h = rng.normal(0, 1, (1, core.HC * core.DIM)).astype(np.float32)
    tok = 17
    logits, x = mh.draft_step(model, Tensor(h).reshape(1, 1, -1), Tensor([[tok]]), 0)
    npw = core.npw
    e = npw(model.token_embd.weight)[tok][None]
    e = e / np.sqrt((e ** 2).mean(-1, keepdims=True) + core.EPS) * npw(mh.enorm.weight)                 # build_norm(tok_embd, enorm)
    hn = core.np_grouped_rms(h.astype(np.float64), npw(mh.hnorm.weight))[0]                             # (hc, E)
    r = (np.concatenate([np.repeat(e, core.HC, 0), hn], -1) @ npw(mh.eh_proj.weight).T).reshape(1, -1)   # concat on dim 0 = [e | h_s]
    W = {s: [npw(getattr(blk, s).norm["weight"]), npw(getattr(blk, s).down.weight), npw(getattr(blk, s).up.weight)] for s in ("hc_attn", "hc_ffn")}
    m1, i1 = core.np_hc_mix(r, *W["hc_attn"], True)
    r = core.np_hc_combine(r, np.tanh(m1), i1)
    m2, i2 = core.np_hc_mix(r, *W["hc_ffn"], True)
    r = core.np_hc_combine(r, 3 * m2, i2)
    head, _ = core.np_hc_mix(r, npw(mh.hc_head.norm["weight"]), npw(mh.hc_head.down.weight), npw(mh.hc_head.up.weight), False)
    np.testing.assert_allclose(x.numpy().reshape(1, -1), r, rtol=2e-4, atol=2e-4)  # t_h_nextn: the next draft step's h
    np.testing.assert_allclose(logits.numpy().reshape(1, -1), head @ npw(model.output.weight).T, rtol=2e-4, atol=2e-4)

  def test_greedy_matches_generate(self):
    model = self.load()
    for k in (1, 2, 3):
      for p in PROMPTS:
        self.assertEqual(take(model.speculative_generate(list(p), k=k), N_GEN), self.ref[tuple(p)], f"{k=} {p=}")

  def _oracle(self, model:Transformer, full:list[int], bad:int) -> None:
    """drafts the true continuation `full` except at positions p % 3 == bad (then a wrong id): partial accepts of every length. The real
    draft still runs first (its MTP KV + indexer writes, which the accept's rewrite must fix)."""
    mh = model.mtp_head
    assert mh is not None
    def fake_draft(owner, h, tok_ids, start_pos):
      MTPHead.draft(mh, owner, h, tok_ids, start_pos).realize()
      pos = start_pos if isinstance(start_pos, int) else start_pos.unbind()[1]
      want = full[pos + 1] if pos + 1 < len(full) else 0
      if pos % 3 == bad: want = (want + 1) % core.VOCAB
      return Tensor.eye(core.VOCAB)[want].reshape(1, 1, -1) * 30.0
    mh.draft = fake_draft  # type: ignore[method-assign]

  def test_forced_partial_accepts_match_generate(self):
    for k in (1, 2, 3):
      model = self.load()
      p = PROMPTS[2]
      full = list(p) + self.ref[tuple(p)]
      self._oracle(model, full, bad=1)
      seen, last = set(), None
      out = []
      for v in model.speculative_generate(list(p), k=k):
        out.append(v)
        if getattr(model, "spec_iter", None) is not last:
          last = model.spec_iter
          seen.add(last[1:3])
        if len(out) == N_GEN: break
      self.assertEqual(out, self.ref[tuple(p)], f"{k=}")
      if k > 1: self.assertTrue(any(0 < m < ke for ke, m in seen), f"{k=}: no 0 < m < k_eff partial accept in {seen}")

  def test_state_after_partial_accept(self):
    """after each partial accept the live state == a plain prefill of the committed tokens: PLE conv history, GDN conv + recurrent state,
    KV / indexer rows below the committed length (trunk and MTP block); the rows past it (rejected drafts) are rewritten before use"""
    model, plain = self.load(), self.load()
    p = PROMPTS[1]
    full = list(p) + self.ref[tuple(p)]
    self._oracle(model, full, bad=2)
    checks, last = 0, None
    for i, _ in enumerate(model.speculative_generate(list(p), k=3)):
      if getattr(model, "spec_iter", None) is not last:  # the first yield of a new batch: state == after model._cached_tokens
        last = model.spec_iter
        if last[2] < last[1]:
          L = len(model._cached_tokens)
          plain._cached_tokens = []  # from 0: a resumed prefill_only leaves the MTP slot at its resume point unwritten (no h there)
          plain.prefill_only(list(model._cached_tokens))
          self._assert_same_state(model, plain, L)
          checks += 1
      if i >= 20: break
    self.assertGreaterEqual(checks, 3)

  def _assert_same_state(self, a:Transformer, b:Transformer, L:int):
    def close(x:Tensor, y:Tensor, what:str): np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=5e-3, atol=5e-3, err_msg=f"{what} at {L=}")
    assert a.ple is not None and b.ple is not None and a.mtp_head is not None and b.mtp_head is not None
    close(a.ple.conv_state, b.ple.conv_state, "ple conv history")
    for i, (x, y) in enumerate(zip(a.blk + [a.mtp_head.block], b.blk + [b.mtp_head.block])):
      if isinstance(x, GatedDeltaNetBlock):
        close(x.conv_state, y.conv_state, f"blk {i} gdn conv")
        close(x.recurrent_state, y.recurrent_state, f"blk {i} gdn state")
      else:
        assert isinstance(x, HCTransformerBlock) and isinstance(y, HCTransformerBlock)
        close(x.cache_kv[:, :, :, :L], y.cache_kv[:, :, :, :L], f"blk {i} kv")
        P, ix, iy = x.indexer.pool, x.indexer, y.indexer
        if ix.compact:  # Q4.8c: the ring rows of the incomplete pool's cells (L-P+1..L-1), the complete pools' rows
          rows = [c % ix.k_raw.shape[0] for c in range(max(L - P + 1, 0), L)]
          close(ix.k_raw[rows], iy.k_raw[rows], f"blk {i} indexer raw tail")
          close(ix.k_pool[:L // P].float(), iy.k_pool[:L // P].float(), f"blk {i} indexer pooled")
        else:
          close(ix.k_raw[:L + P - 1], iy.k_raw[:L + P - 1], f"blk {i} indexer raw")
          close(ix.k_pool[:L], iy.k_pool[:L], f"blk {i} indexer pooled")

  def test_sampled_runs(self):
    model = self.load()
    Tensor.manual_seed(3)
    out = take(model.speculative_generate(list(PROMPTS[1]), k=2, temperature=1.0), 12)
    self.assertEqual(len(out), 12)
    self.assertTrue(all(0 <= v < core.VOCAB for v in out))

  def test_warmup_then_greedy(self):
    model = self.load()
    model.warmup(spec_k=2)
    self.assertEqual(take(model.speculative_generate(list(PROMPTS[2]), k=2), N_GEN), self.ref[tuple(PROMPTS[2])])

if __name__ == "__main__":
  unittest.main()
