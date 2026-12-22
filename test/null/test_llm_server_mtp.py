import unittest, threading, time
from unittest.mock import Mock

# T4.65: --mtp routing (Handler.run_model's use_spec = self.server.mtp and model.mtp_head is not None).
# Mirrors test_llm_server.py's mock-model/mock-tokenizer harness -- see there for the established pattern.

class TestLLMServerMTP(unittest.TestCase):
  """--mtp on, model.mtp_head set: a mocked speculative round-trip, both greedy (temperature absent/0) and
  sampled (temperature>0), through the real HTTP path (do_POST -> run_model -> speculative_generate)."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="Hello")
    cls.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id = 1
    cls.mock_tok.eos_id = 999
    cls.mock_tok.eot_id = None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid in (999,))

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.get_start_pos = Mock(return_value=0)
    cls.mock_model.mtp_head = Mock()  # non-None: "the loaded model has an mtp_head"
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    cls.mock_model.speculative_generate = Mock(side_effect=lambda ids, **kwargs: iter([400, 401, 999]))

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "test-model", cls.mock_tok, FallbackTemplate(cls.mock_tok),
                           mtp=True, spec_k=2)
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def setUp(self):
    self.mock_model.generate.reset_mock()
    self.mock_model.speculative_generate.reset_mock()

  def test_greedy_request_routes_through_speculative_generate(self):
    # temperature absent -> body.get("temperature", 0.0) -> 0.0 -> speculative_generate's own greedy path
    resp = self.client.chat.completions.create(model="test-model", messages=[{"role":"user", "content":"Hi"}], stream=False)
    self.mock_model.speculative_generate.assert_called_once()
    self.mock_model.generate.assert_not_called()
    _, kwargs = self.mock_model.speculative_generate.call_args
    self.assertEqual(kwargs["k"], 2)          # server's spec_k
    self.assertEqual(kwargs["temperature"], 0.0)
    self.assertEqual(resp.choices[0].finish_reason, "stop")
    self.assertIsNotNone(resp.choices[0].message.content)

  def test_sampled_request_routes_through_speculative_generate_with_temperature(self):
    resp = self.client.chat.completions.create(model="test-model", messages=[{"role":"user", "content":"Hi"}],
                                               stream=False, temperature=1.0)
    self.mock_model.speculative_generate.assert_called_once()
    self.mock_model.generate.assert_not_called()
    _, kwargs = self.mock_model.speculative_generate.call_args
    self.assertEqual(kwargs["k"], 2)
    self.assertEqual(kwargs["temperature"], 1.0)  # the request's own temperature, passed through unchanged
    self.assertEqual(resp.choices[0].finish_reason, "stop")

class TestLLMServerMTPFallback(unittest.TestCase):
  """When --mtp is absent, or present but the model has no mtp_head, routing must fall back to plain
  generate() -- byte-identical to serving without --mtp at all (T4.65 hard rule). Direct run_model calls
  (test_llm_server.py's test_interrupted_stream_logs_tokens style) instead of a full HTTP server: these are
  gating checks, not round-trips, so the lighter idiom is enough."""

  @staticmethod
  def _make_server(mtp:bool, mtp_head):
    mock_tok = Mock()
    mock_tok.encode = Mock(return_value=[200, 201, 202])
    mock_tok.decode = Mock(return_value="Hello")
    mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    mock_tok.preset = "llama3"
    mock_tok.bos_id, mock_tok.eos_id, mock_tok.eot_id = 1, 999, None
    mock_tok.is_end = Mock(side_effect=lambda tid: tid in (999,))

    mock_model = Mock()
    mock_model.max_context = 4
    mock_model.get_start_pos = Mock(return_value=0)
    mock_model.mtp_head = mtp_head
    mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    mock_model.speculative_generate = Mock(side_effect=lambda ids, **kwargs: iter([400, 401, 999]))

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    server = LLMServer(('127.0.0.1', 0), mock_model, "test-model", mock_tok, FallbackTemplate(mock_tok), mtp=mtp, spec_k=2)
    return server, mock_model

  def test_mtp_flag_off_uses_plain_generate(self):
    server, mock_model = self._make_server(mtp=False, mtp_head=Mock())
    from tinygrad.llm.serve import Handler
    list(Handler.run_model(Mock(server=server), [200, 201, 202], "test"))
    mock_model.generate.assert_called_once()
    mock_model.speculative_generate.assert_not_called()

  def test_mtp_flag_on_but_no_mtp_head_uses_plain_generate(self):
    server, mock_model = self._make_server(mtp=True, mtp_head=None)
    from tinygrad.llm.serve import Handler
    list(Handler.run_model(Mock(server=server), [200, 201, 202], "test"))
    mock_model.generate.assert_called_once()
    mock_model.speculative_generate.assert_not_called()

  def test_default_server_has_mtp_off(self):
    # LLMServer's own default (no mtp= kwarg at all) -- exactly what every pre-T4.65 caller still gets.
    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer, Handler
    mock_tok = Mock()
    mock_tok.is_end = Mock(return_value=True)
    mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    mock_model = Mock()
    mock_model.max_context = 4
    mock_model.get_start_pos = Mock(return_value=0)
    mock_model.mtp_head = Mock()
    mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    mock_model.speculative_generate = Mock(side_effect=lambda ids, **kwargs: iter([400, 401, 999]))
    server = LLMServer(('127.0.0.1', 0), mock_model, "test-model", mock_tok, FallbackTemplate(mock_tok))  # no mtp kwarg
    self.assertFalse(server.mtp)
    list(Handler.run_model(Mock(server=server), [200, 201, 202], "test"))
    mock_model.generate.assert_called_once()
    mock_model.speculative_generate.assert_not_called()

class TestLookupShadowViews(unittest.TestCase):
  """AG.14: serve.py normalized shadow-view extraction and lazy wiring into speculative_generate."""

  def test_extract_hermes_tool_json_matches_raw_code_byte_for_byte(self):
    import json
    from tinygrad.llm.serve import _extract_shadow_texts
    raw = "\n".join(f"def fn_{i}(x):\n  return x + {i}" for i in range(12))
    guttered = "\n".join(f"{i}|{line}" for i, line in enumerate(raw.splitlines(), 1))
    tool_json = json.dumps({"content": guttered, "total_lines": 24, "file_size": len(raw)}, ensure_ascii=False)
    msgs = [
      {"role": "user", "content": "Read foo.py"},
      {"role": "tool", "content": tool_json},
      {"role": "tool", "content": '{"ok": true}'},  # tiny status response must not evict file view
      {"role": "user", "content": "Patch fn_1 using JSON or XML"},
    ]
    p_texts, f_texts = _extract_shadow_texts(msgs)
    self.assertEqual(p_texts, [raw])
    self.assertEqual(f_texts, [])

  def test_extract_tool_caps_ordering_and_raw_guttered_tool(self):
    import json
    from tinygrad.llm.serve import _extract_shadow_texts
    # 36 tool messages -> capped at last 32, returned oldest-first (index 4..35)
    msgs = [{"role": "tool", "content": json.dumps({"content": f"file_{i}\n" + ("a" * 80) + "\nend"})} for i in range(36)]
    p_texts, f_texts = _extract_shadow_texts(msgs)
    self.assertEqual(len(p_texts), 32)
    self.assertTrue(p_texts[0].startswith("file_4\n") and p_texts[-1].startswith("file_35\n"))
    self.assertEqual(f_texts, [])

    # Single-view 128 KB tail cap + 512 KB total char budget cap
    huge = ("H" * 1000 + "\n") * 200  # ~200 KB single view -> capped to last 128 KB
    p_huge, _ = _extract_shadow_texts([{"role": "tool", "content": json.dumps({"content": huge + "TAIL_MARKER\n"})}])
    self.assertEqual(len(p_huge), 1)
    self.assertEqual(len(p_huge[0]), 131072)
    self.assertTrue(p_huge[0].endswith("TAIL_MARKER\n"))

    chunk_100k = "x\n" * 50000  # 100 KB each -> 6 messages = 600 KB -> capped <= 512 KB total
    msgs_big = [{"role": "tool", "content": json.dumps({"content": f"m{i}\n" + chunk_100k})} for i in range(6)]
    p_big, _ = _extract_shadow_texts(msgs_big)
    self.assertLessEqual(sum(len(t) for t in p_big), 524288)
    self.assertGreaterEqual(len(p_big), 5)

    # Non-JSON raw guttered tool output
    raw = "alpha = 1\nbeta = 2\n" + ("gamma = 3\n" * 10)
    guttered = "\n".join(f"{i}|{l}" for i, l in enumerate(raw.splitlines(), 1))
    p_raw, _ = _extract_shadow_texts([{"role": "tool", "content": guttered}])
    self.assertEqual(p_raw, ["\n".join(raw.splitlines())])

  def test_extract_fallback_json_escaped_user_message(self):
    import json
    from tinygrad.llm.serve import _extract_shadow_texts
    code = "\n".join(f"line_{i} = \"val_{i}\"" for i in range(25))
    # Plain coding prompt without 'json' -> empty (zero overhead)
    self.assertEqual(_extract_shadow_texts([{"role": "user", "content": f"Rewrite:\n{code}"}]), ([], []))
    # Prompt mentioning JSON -> fallback JSON-escaped view
    prompt = f"```python\n{code}\n```\nReturn a JSON object with edits."
    p_texts, f_texts = _extract_shadow_texts([{"role": "user", "content": prompt}])
    self.assertEqual(p_texts, [])
    self.assertEqual(f_texts, [json.dumps(prompt, ensure_ascii=False)[1:-1]])

  def test_make_lookup_views_off_lazy_and_cached(self):
    import json
    from tinygrad.helpers import Context
    from tinygrad.llm.serve import _make_lookup_views
    raw = "\n".join(f"row_{i} = {i}" for i in range(12))
    msgs = [{"role": "tool", "content": json.dumps({"content": raw})}]
    tok = Mock()
    tok.encode = Mock(side_effect=lambda s: [len(s), 1, 2, 3, 4, 5, 6, 7])
    with Context(SPEC_LOOKUP_SHADOW=0):
      self.assertIsNone(_make_lookup_views(msgs, tok))
    with Context(SPEC_LOOKUP_SHADOW=1):
      self.assertIsNone(_make_lookup_views([{"role": "user", "content": "Explain the sky."}], tok))
      builder = _make_lookup_views(msgs, tok)
      self.assertIsNotNone(builder)
      tok.encode.assert_not_called()  # lazy: zero tokenization before first token
      assert builder is not None
      v1 = builder()
      v2 = builder()
      self.assertEqual(len(v1[0]), 1)
      self.assertEqual(v1[0][0][0], [len(raw), 1, 2, 3, 4, 5, 6, 7])
      self.assertIn((len(raw), 1, 2, 3, 4, 5), v1[0][0][1])  # pre-indexed ends dict
      self.assertEqual(v1[1], [])
      self.assertIs(v1, v2)
      tok.encode.assert_called_once_with(raw)

  def test_shadow_view_cache_byte_and_entry_eviction(self):
    from tinygrad.llm.serve import _ShadowViewCache
    tok = Mock()
    tok.encode = Mock(side_effect=lambda s: [ord(s[0]) + i for i in range(20)])
    # Each 20-tok view with ngram=6 has 14 dict entries -> 20*16 + 14*144 = 2336 B; cap 5000 B holds 2 entries max
    cache = _ShadowViewCache(max_bytes=5000, max_entries=10)
    va = cache.get_or_build("A" * 80, tok, 6)
    cache.get_or_build("B" * 80, tok, 6)
    self.assertEqual(tok.encode.call_count, 2)
    self.assertIs(cache.get_or_build("A" * 80, tok, 6), va)  # LRU touch: A becomes newest, B becomes oldest
    self.assertEqual(tok.encode.call_count, 2)
    vc = cache.get_or_build("C" * 80, tok, 6)  # evicts B (not A)
    self.assertEqual(tok.encode.call_count, 3)
    self.assertLessEqual(cache.nbytes, 5000)
    self.assertIs(cache.get_or_build("A" * 80, tok, 6), va)
    self.assertIs(cache.get_or_build("C" * 80, tok, 6), vc)
    self.assertEqual(tok.encode.call_count, 3)
    # Different ngram is a distinct key
    va4 = cache.get_or_build("A" * 80, tok, 4)
    self.assertIsNot(va4, va)
    self.assertEqual(tok.encode.call_count, 4)
    # Oversized single view (> max_bytes) returns cleanly without thrashing existing entries
    big_tok = Mock()
    big_tok.encode = Mock(return_value=list(range(200)))
    before_keys = list(cache._entries.keys())
    big_view = cache.get_or_build("Z" * 80, big_tok, 6)
    self.assertEqual(len(big_view[0]), 200)
    self.assertEqual(list(cache._entries.keys()), before_keys)

  def test_run_model_passes_lazy_lookup_views_under_flag(self):
    import json
    from tinygrad.helpers import Context
    from tinygrad.llm.serve import Handler
    raw = "\n".join(f"def f{i}(): return {i}" for i in range(10))
    guttered = "\n".join(f"{i}|{l}" for i, l in enumerate(raw.splitlines(), 1))
    msgs = [{"role": "user", "content": "Read a.py"}, {"role": "tool", "content": json.dumps({"content": guttered})}]
    server, mock_model = TestLLMServerMTPFallback._make_server(mtp=True, mtp_head=Mock())
    server.tok.encode = Mock(return_value=[200, 201, 202, 203, 204, 205, 206, 207])
    with Context(SPEC_LOOKUP_SHADOW=0):
      list(Handler.run_model(Mock(server=server), [200, 201, 202], "test", messages=msgs))
      self.assertNotIn("lookup_views", mock_model.speculative_generate.call_args.kwargs)
    mock_model.speculative_generate.reset_mock()
    server.tok.encode.reset_mock()
    with Context(SPEC_LOOKUP_SHADOW=1):
      # Turn 1: lazy build encodes once and caches pre-indexed view on server._shadow_cache
      list(Handler.run_model(Mock(server=server), [200, 201, 202], "test", messages=msgs))
      lv1 = mock_model.speculative_generate.call_args.kwargs.get("lookup_views")
      self.assertTrue(callable(lv1))
      server.tok.encode.assert_not_called()
      pviews1, fviews1 = lv1()
      self.assertEqual(pviews1[0][0], [200, 201, 202, 203, 204, 205, 206, 207])
      self.assertEqual(fviews1, [])
      server.tok.encode.assert_called_once_with(raw)
      # Turn 2 with same tool result in history: zero additional tok.encode calls, exact same IndexedView reused!
      list(Handler.run_model(Mock(server=server), [200, 201, 202], "test", messages=msgs + [{"role": "user", "content": "Next"}]))
      lv2 = mock_model.speculative_generate.call_args.kwargs.get("lookup_views")
      pviews2, _ = lv2()
      self.assertIs(pviews2[0], pviews1[0])
      server.tok.encode.assert_called_once_with(raw)

if __name__ == '__main__':
  unittest.main()
