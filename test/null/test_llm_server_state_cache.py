import unittest
from unittest.mock import Mock, patch
from tinygrad import Tensor

# T4.67: cross-session state cache (LLMServer.snapshots/find_snapshot/store_snapshot, wired into
# Handler.run_model). Mirrors test_llm_server.py's mock-model/mock-tokenizer harness -- see there for the
# established pattern -- but the model mock is backed by a small stateful fake (_FakeCache) instead of a
# dumb constant, so get_start_pos/snapshot_state/restore_state behave like the real Transformer's exact-
# prefix rule (model.py's get_start_pos/snapshot_matches) without needing any real compute.

class _FakeCache:
  """Minimal stand-in for Transformer's get_start_pos/snapshot_state/restore_state. Real (tiny) Tensors in
  snapshot_state's return so snapshot_nbytes' real arithmetic (imported by serve.py) drives the LRU test."""
  def __init__(self, block_nbytes:int=1024):
    self.tokens: list[int] = []
    self._n = max(1, block_nbytes // 4)  # float32 elements -> ~block_nbytes when snapshot_nbytes sums it
  def get_start_pos(self, ids:list[int]) -> int:
    return len(self.tokens) if self.tokens and len(self.tokens) < len(ids) and ids[:len(self.tokens)] == self.tokens else 0
  def snapshot_state(self) -> dict:
    return {"tokens": list(self.tokens), "blocks": [{"cache_kv": Tensor.zeros(self._n).contiguous().realize()}]}
  def restore_state(self, snap:dict) -> None:
    self.tokens = list(snap["tokens"])

class TestLLMServerStateCache(unittest.TestCase):
  @staticmethod
  def _server(state_cache_mb:int, block_nbytes:int=1024*1024):
    fake = _FakeCache(block_nbytes)
    mock_tok = Mock()
    mock_tok.encode = Mock(return_value=[1, 2, 3])
    mock_tok.decode = Mock(return_value="Hello")
    mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    mock_tok.preset = "llama3"
    mock_tok.bos_id, mock_tok.eos_id, mock_tok.eot_id = 1, 999, None
    mock_tok.is_end = Mock(side_effect=lambda tid: tid in (999,))

    mock_model = Mock()
    mock_model.max_context = 1000
    mock_model.mtp_head = None
    mock_model.get_start_pos = Mock(side_effect=fake.get_start_pos)
    mock_model.snapshot_state = Mock(side_effect=fake.snapshot_state)
    mock_model.restore_state = Mock(side_effect=fake.restore_state)
    def fake_generate(ids, **kwargs):
      fake.tokens = list(ids)  # simulates _cached_tokens == ids once prefill completes (see model.py's generate())
      yield from (300, 301, 999)
    mock_model.generate = Mock(side_effect=fake_generate)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    server = LLMServer(('127.0.0.1', 0), mock_model, "test-model", mock_tok, FallbackTemplate(mock_tok), state_cache_mb=state_cache_mb)
    return server, mock_model, fake

  def test_longest_matching_snapshot_wins_and_prefills_only_the_tail(self):
    from tinygrad.llm.serve import Handler
    server, mock_model, fake = self._server(state_cache_mb=64)
    short_prefix, long_prefix = [1, 2], [1, 2, 3, 4]
    list(Handler.run_model(Mock(server=server), short_prefix, "test"))   # stores (1,2)
    list(Handler.run_model(Mock(server=server), long_prefix, "test"))    # live-splices onto (1,2), then stores (1,2,3,4)
    list(Handler.run_model(Mock(server=server), [50, 51], "test"))       # unrelated session clobbers the live cache

    ids = long_prefix + [5, 6]  # exactly extends BOTH stored candidates -- the longer one must win
    with patch("tinygrad.llm.serve.stderr_log") as log, patch("tinygrad.llm.serve.colored", side_effect=lambda text, _color: text):
      list(Handler.run_model(Mock(server=server), ids, "test"))
    in_line = next(c.args[0] for c in log.call_args_list if c.args[0].startswith("in:"))
    self.assertIn(f"in:{4:5d} +{2:5d}", in_line)  # restored to the 4-token boundary -> only [5, 6] (2 tokens) prefill
    self.assertEqual(mock_model.restore_state.call_args[0][0]["tokens"], long_prefix)

  def test_lru_evicts_oldest_snapshot_once_over_the_cap(self):
    from tinygrad.llm.serve import Handler
    # each stored snapshot is ~1 MB (block_nbytes default); a 2 MB cap fits exactly 2 of them
    server, mock_model, fake = self._server(state_cache_mb=2, block_nbytes=1024*1024)
    list(Handler.run_model(Mock(server=server), [1], "test"))
    list(Handler.run_model(Mock(server=server), [2], "test"))
    self.assertEqual(list(server.snapshots.keys()), [(1,), (2,)])  # both fit under the cap
    list(Handler.run_model(Mock(server=server), [3], "test"))
    self.assertEqual(list(server.snapshots.keys()), [(2,), (3,)])  # (1,) was least-recently-used -> evicted

  def test_cap_zero_never_touches_snapshot_state_or_restore(self):
    from tinygrad.llm.serve import Handler
    server, mock_model, fake = self._server(state_cache_mb=0)
    list(Handler.run_model(Mock(server=server), [1, 2, 3, 4], "test"))
    list(Handler.run_model(Mock(server=server), [50, 51], "test"))  # unrelated -- the live splice also misses
    mock_model.snapshot_state.assert_not_called()
    mock_model.restore_state.assert_not_called()
    self.assertEqual(len(server.snapshots), 0)
    self.assertEqual(mock_model.get_start_pos.call_count, 2)  # exactly once per request -- no post-restore recheck

class _FakeDeferCache:
  """Stateful fake with live GDN + append-only KV array that tracks exact call ordering across turns."""
  def __init__(self, block_nbytes:int=1024):
    self.tokens: list[int] = []
    self.gdn_val: int = 0
    self.kv_rows: list[int] = []
    self.events: list[tuple[str, list[int]]] = []
    self._n = max(1, block_nbytes // 4)
  def get_start_pos(self, ids:list[int]) -> int:
    return len(self.tokens) if self.tokens and len(self.tokens) < len(ids) and ids[:len(self.tokens)] == self.tokens else 0
  def snapshot_state(self) -> dict:
    self.events.append(("sync", list(self.tokens)))
    return {"tokens": list(self.tokens), "pos": len(self.tokens), "gdn_val": self.gdn_val,
            "kv_copy": list(self.kv_rows[:len(self.tokens)]),
            "blocks": [{"cache_kv": Tensor.zeros(self._n).contiguous().realize()}]}
  def snapshot_gdn(self) -> dict:
    self.events.append(("stage", list(self.tokens)))
    return {"tokens": list(self.tokens), "pos": len(self.tokens), "rope_delta": 0,
            "gdn": {0: {"conv_state": Tensor.zeros(1).contiguous().realize()}}, "gdn_val": self.gdn_val}
  def finish_snapshot(self, staged:dict) -> dict:
    pos = staged["pos"]
    self.events.append(("finish", list(staged["tokens"])))
    return {"tokens": staged["tokens"], "pos": pos, "gdn_val": staged["gdn_val"],
            "kv_copy": list(self.kv_rows[:pos]),
            "blocks": [{"cache_kv": Tensor.zeros(self._n).contiguous().realize()}]}
  def restore_state(self, snap:dict) -> None:
    self.events.append(("restore", list(snap["tokens"])))
    self.tokens = list(snap["tokens"])
    self.gdn_val = snap["gdn_val"]
    self.kv_rows = list(snap["kv_copy"])

class TestLLMServerDeferredStateCache(unittest.TestCase):
  @staticmethod
  def _make_server(state_cache_mb:int=64, threaded:bool=False, block_nbytes:int=1024*1024):
    fake = _FakeDeferCache(block_nbytes)
    mock_tok = Mock()
    mock_tok.encode = Mock(side_effect=lambda s: [1, 2, 3] if "convA" in s else ([10, 11, 12] if "convB" in s else [1, 2]))
    mock_tok.decode = Mock(return_value="ok")
    mock_tok.stream_decoder = Mock(side_effect=lambda: (lambda tid=None: f"t{tid}" if tid is not None else ""))
    mock_tok.preset, mock_tok.bos_id, mock_tok.eos_id, mock_tok.eot_id = "llama3", 1, 999, None
    mock_tok.is_end = Mock(side_effect=lambda tid: tid == 999)

    mock_model = Mock()
    mock_model.max_context = 1000
    mock_model.mtp_head = None
    mock_model.get_start_pos = Mock(side_effect=fake.get_start_pos)
    mock_model.snapshot_state = Mock(side_effect=fake.snapshot_state)
    mock_model.snapshot_gdn = Mock(side_effect=fake.snapshot_gdn)
    mock_model.finish_snapshot = Mock(side_effect=fake.finish_snapshot)
    mock_model.restore_state = Mock(side_effect=fake.restore_state)
    def fake_generate(ids, **kwargs):
      # Prefill writes boundary KV + boundary GDN; subsequent yields mutate live GDN and append to KV + tokens
      fake.tokens = list(ids)
      fake.kv_rows = list(ids)
      fake.gdn_val = ids[0] * 100
      yield 300
      fake.gdn_val += 999  # decode mutates live GDN
      fake.tokens.append(300)
      fake.kv_rows.append(300)
      yield 301
      fake.tokens.append(301)
      fake.kv_rows.append(301)
      yield 999
    mock_model.generate = Mock(side_effect=fake_generate)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    srv = LLMServer(("127.0.0.1", 0), mock_model, "test-model", mock_tok, FallbackTemplate(mock_tok),
                    state_cache_mb=state_cache_mb, threaded=threaded)
    return srv, mock_model, fake

  def test_defer_off_by_default_uses_sync_snapshot_state(self):
    from tinygrad.llm.serve import Handler
    srv, mock_model, _ = self._make_server()
    try:
      list(Handler.run_model(Mock(server=srv), [1, 2, 3], "test"))
      mock_model.snapshot_state.assert_called_once()
      mock_model.snapshot_gdn.assert_not_called()
      mock_model.finish_snapshot.assert_not_called()
    finally: srv.server_close()

  def test_defer_stages_at_first_token_and_captures_boundary_not_live(self):
    from tinygrad.helpers import Context
    from tinygrad.llm.serve import Handler
    srv, mock_model, fake = self._make_server()
    try:
      with Context(STATE_CACHE_DEFER=1):
        gen = Handler.run_model(Mock(server=srv), [1, 2, 3], "test")
        next(gen)  # role chunk
        next(gen)  # first real token -> stage_snapshot ran, finish_snapshot has NOT
        self.assertEqual(mock_model.snapshot_gdn.call_count, 1)
        self.assertEqual(mock_model.finish_snapshot.call_count, 0)
        self.assertEqual(len(srv.snapshots), 0)
        list(gen)  # finish stream -> commits deferred snapshot
      self.assertEqual(mock_model.finish_snapshot.call_count, 1)
      self.assertEqual(mock_model.snapshot_state.call_count, 0)
      snap = srv.snapshots[(1, 2, 3)]
      self.assertEqual(snap["tokens"], [1, 2, 3])   # boundary tokens, not [1, 2, 3, 300, 301]
      self.assertEqual(snap["kv_copy"], [1, 2, 3])  # boundary KV slice
      self.assertEqual(snap["gdn_val"], 100)        # boundary GDN, not post-decode 1099
      self.assertGreater(len(fake.tokens), 3)
    finally: srv.server_close()

  def test_defer_two_conversations_commit_before_restore(self):
    # Pin that Request 1's deferred KV[0:pos] copy finishes BEFORE Request 2's restore_state overwrites live KV,
    # in both SERVE_THREADS=0 (generator finally) and SERVE_THREADS=1 (worker after req.out.put(None)).
    import json, threading, time, urllib.request
    from tinygrad.helpers import Context
    for threaded in (False, True):
      with self.subTest(threaded=threaded):
        srv, _, fake = self._make_server(threaded=threaded)
        # Pre-seed Conversation B snapshot (10, 11) so Request 2 triggers restore_state() and clobbers live KV
        srv.snapshots[(10, 11)] = {"tokens": [10, 11], "pos": 2, "gdn_val": 1000, "kv_copy": [10, 11], "boundary": True,
                                   "blocks": [{"cache_kv": Tensor.zeros(1024).contiguous().realize()}]}
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        time.sleep(0.05)
        try:
          url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
          def post(tag:str):
            body = json.dumps({"model": "test-model", "messages": [{"role": "user", "content": tag}]}).encode()
            with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=5) as r:
              return r.status
          with Context(STATE_CACHE_DEFER=1):
            self.assertEqual(post("convA"), 200)
            self.assertEqual(post("convB"), 200)
          # Wait briefly if threaded worker is still committing convB's trailing snapshot
          deadline = time.monotonic() + 2.0
          while (10, 11, 12) not in srv.snapshots and time.monotonic() < deadline: time.sleep(0.01)
          # convA's finish MUST precede convB's restore, and convA's snapshot must hold convA's intact KV
          idx_finish_a = fake.events.index(("finish", [1, 2, 3]))
          idx_restore_b = fake.events.index(("restore", [10, 11]))
          self.assertLess(idx_finish_a, idx_restore_b, f"events={fake.events}")
          self.assertEqual(srv.snapshots[(1, 2, 3)]["kv_copy"], [1, 2, 3])
          self.assertEqual(srv.snapshots[(1, 2, 3)]["gdn_val"], 100)
        finally:
          srv.shutdown()
          srv.server_close()

  def test_defer_oom_drops_snapshot_not_request(self):
    from tinygrad.helpers import Context
    from tinygrad.llm.serve import Handler
    # (a) MemoryError in snapshot_gdn
    srv, mock_model, _ = self._make_server()
    try:
      mock_model.snapshot_gdn.side_effect = MemoryError("nv oom")
      with Context(STATE_CACHE_DEFER=1):
        chunks = list(Handler.run_model(Mock(server=srv), [1, 2, 3], "test"))
      self.assertGreater(len(chunks), 1)
      self.assertIsNone(srv._pending_snapshot)
      self.assertEqual(len(srv.snapshots), 0)
    finally: srv.server_close()
    # (b) MemoryError in finish_snapshot clears pending + staged GDN dict
    srv2, mock_model2, _ = self._make_server()
    try:
      staged_seen: list[dict] = []
      orig_stage = mock_model2.snapshot_gdn.side_effect
      def capture_stage():
        s = orig_stage()
        staged_seen.append(s)
        return s
      mock_model2.snapshot_gdn.side_effect = capture_stage
      mock_model2.finish_snapshot.side_effect = MemoryError("metal oom")
      with Context(STATE_CACHE_DEFER=1):
        chunks = list(Handler.run_model(Mock(server=srv2), [1, 2, 3], "test"))
      self.assertGreater(len(chunks), 1)
      self.assertIsNone(srv2._pending_snapshot)
      self.assertEqual(staged_seen[0]["gdn"], {})
    finally: srv2.server_close()

  def test_defer_skipped_commit_still_releases_staged_pool(self):
    # AG.12: if store_snapshot returns early (e.g., duplicate key or cap skip) without calling finish_snapshot,
    # commit_pending_snapshot's finally must still release the staged pool so the next request never trips busy.
    from tinygrad.helpers import Context
    srv, mock_model, fake = self._make_server()
    try:
      busy = [False]
      def stage_pooled():
        assert not busy[0], "pool busy"
        busy[0] = True
        return {"tokens": [1, 2, 3], "pos": 3, "rope_delta": 0, "gdn_val": 0, "_pooled": True,
                "gdn": {0: {"conv_state": Tensor.zeros(1).contiguous().realize()}}}
      def release_pooled(staged:dict):
        if isinstance(g := staged.get("gdn"), dict): g.clear()
        if staged.pop("_pooled", False): busy[0] = False
      mock_model.snapshot_gdn.side_effect = stage_pooled
      mock_model.release_staged_snapshot = Mock(side_effect=release_pooled)
      with Context(STATE_CACHE_DEFER=1):
        srv.stage_snapshot([1, 2, 3], boundary=True)
        self.assertTrue(busy[0])
        # Pre-populate the same key so store_snapshot skips finish_snapshot entirely
        srv.snapshots[(1, 2, 3)] = {"tokens": [1, 2, 3], "blocks": [{"cache_kv": Tensor.zeros(1).contiguous().realize()}]}
        srv.commit_pending_snapshot()
        mock_model.finish_snapshot.assert_not_called()
        self.assertFalse(busy[0])
        # Next request can stage cleanly without tripping the busy assert
        srv.stage_snapshot([4, 5, 6], boundary=True)
        self.assertTrue(busy[0])
        srv.commit_pending_snapshot()
        self.assertFalse(busy[0])
    finally: srv.server_close()

if __name__ == '__main__':
  unittest.main()
