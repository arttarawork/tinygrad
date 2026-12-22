import unittest, threading, time, json
from unittest.mock import Mock, patch

class TestLLMServer(unittest.TestCase):
  """Integration tests using the real OpenAI client."""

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
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "test-model", cls.mock_tok, FallbackTemplate(cls.mock_tok))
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

  def test_chat_completion_stream(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_openai_response_structure(self):
    stream = self.client.chat.completions.create(
      model="test-model",
      messages=[{"role": "user", "content": "Test"}],
      stream=True
    )

    for chunk in stream:
      self.assertTrue(chunk.id.startswith("chatcmpl-"))
      self.assertEqual(chunk.object, "chat.completion.chunk")
      self.assertIsNotNone(chunk.choices)
      self.assertIsNotNone(chunk.created)
      self.assertIsInstance(chunk.created, int)
      self.assertEqual(chunk.model, "test-model")

  def test_stream_with_usage(self):
    def generate(ids, **kwargs):
      for token in (300, 301, 999):
        ids.append(token)
        yield token
    with patch.object(self.mock_model, "generate", side_effect=generate), patch.object(self.mock_model, "get_start_pos", return_value=2):
      chunks = list(self.client.chat.completions.create(
        model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, stream_options={"include_usage": True}))
    last_chunk = chunks[-1]

    self.assertEqual(last_chunk.usage.prompt_tokens, 3)
    self.assertEqual(last_chunk.usage.completion_tokens, 2)
    self.assertEqual(last_chunk.usage.total_tokens, 5)
    self.assertEqual(last_chunk.usage.prompt_tokens_details.cached_tokens, 2)
    self.assertIsInstance(last_chunk.usage.prompt_tokens_details.prefill_ms, float)
    self.assertGreaterEqual(last_chunk.usage.prompt_tokens_details.prefill_ms, 0.0)

  def test_multi_turn_conversation(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"}
      ],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_content_is_streamed(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    contents = []
    for chunk in stream:
      if chunk.choices and chunk.choices[0].delta.content:
        contents.append(chunk.choices[0].delta.content)

    self.assertGreater(len(contents), 0)

  def test_interrupted_stream_logs_tokens(self):
    with patch.object(self.mock_model, "generate", side_effect=lambda ids, **kwargs: iter([300, 301, 999])), \
         patch("tinygrad.llm.serve.stderr_log") as log, patch("tinygrad.llm.serve.colored", side_effect=lambda text, color: text) as color:
      stream = self.server.RequestHandlerClass.run_model(Mock(server=self.server), [200, 201, 202], "test")
      next(stream)
      next(stream)
      stream.close()
    interrupt = log.call_args.args[0]
    self.assertFalse(interrupt.startswith("\n"))
    self.assertTrue(interrupt.endswith("\n"))
    self.assertIn("gen:", interrupt)
    self.assertIn("out:    1", interrupt)
    self.assertTrue(any(args[0].startswith("total:") and args[1] == "red" for args, _ in color.call_args_list))

  def test_stream_disconnect_closes_source(self):
    from tinygrad.llm.serve import Handler
    source, handler = Mock(), Mock()
    source.__iter__ = Mock(return_value=iter([{}]))
    handler.wfile.write.side_effect = BrokenPipeError
    Handler.stream_json(handler, source)
    source.close.assert_called_once()

  def test_non_streaming(self):
    with patch.object(self.mock_model, "get_start_pos", return_value=2):
      resp = self.client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False
      )

    self.assertTrue(resp.id.startswith("chatcmpl-"))
    self.assertEqual(resp.object, "chat.completion")
    self.assertEqual(resp.model, "test-model")
    self.assertIsNotNone(resp.created)
    self.assertEqual(len(resp.choices), 1)
    self.assertEqual(resp.choices[0].message.role, "assistant")
    self.assertIsNotNone(resp.choices[0].message.content)
    self.assertEqual(resp.choices[0].finish_reason, "stop")
    self.assertIsNotNone(resp.usage)
    self.assertIsNotNone(resp.usage.prompt_tokens)
    self.assertIsNotNone(resp.usage.completion_tokens)
    self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 2)
    self.assertIsInstance(resp.usage.prompt_tokens_details.prefill_ms, float)
    self.assertGreaterEqual(resp.usage.prompt_tokens_details.prefill_ms, 0.0)

  def test_prefill_ms_logged_and_in_usage(self):
    clock = [10.0]
    def timed_gen(tokens):
      def _gen(ids, **kwargs):
        clock[0] += 0.123456
        for i, tok in enumerate(tokens):
          if i > 0: clock[0] += 0.5  # decode time after first token must not leak into prefill_ms
          yield tok
      return _gen
    for label, tokens, max_toks, expect_ms in (("normal", (300, 301, 999), None, 123.46),
                                               ("max_tokens_1", (300, 301, 999), 1, 123.46),
                                               ("immediate_eos", (999,), None, 123.46),
                                               ("empty", (), None, None)):
      with self.subTest(case=label):
        clock[0] = 10.0
        with patch.object(self.mock_model, "generate", side_effect=timed_gen(tokens)), \
             patch.object(self.mock_model, "get_start_pos", return_value=1), \
             patch("tinygrad.llm.serve.time.perf_counter", side_effect=lambda: clock[0]), \
             patch("tinygrad.llm.serve.stderr_log") as log, \
             patch("tinygrad.llm.serve.colored", side_effect=lambda text, color: text):
          chunks = list(self.server.RequestHandlerClass.run_model(
            Mock(server=self.server), [200, 201, 202], "test", include_usage=True, max_tokens=max_toks))
        details = chunks[-1]["usage"]["prompt_tokens_details"]
        self.assertEqual(details["cached_tokens"], 1)
        logs = "".join(c.args[0] for c in log.call_args_list)
        if expect_ms is None:
          self.assertNotIn("prefill_ms", details)
          self.assertNotIn("prefill:", logs)
        else:
          self.assertEqual(details["prefill_ms"], expect_ms)
          self.assertIn("prefill:  16 tok/s (123.5 ms)", logs)

  def test_context_length_error(self):
    from openai import BadRequestError
    self.mock_tok.encode.return_value = [200, 201, 202, 203]
    try:
      with self.assertRaises(BadRequestError) as err:
        self.client.chat.completions.create(model="test-model", messages=[{"role":"user", "content":"too long"}])
      self.assertEqual(err.exception.code, "context_length_exceeded")
    finally:
      self.mock_tok.encode.return_value = [200, 201, 202]

  def test_max_tokens_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    stream = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, max_tokens=2
    )
    chunks = list(stream)
    content_chunks = [c for c in chunks if c.choices and c.choices[0].delta.content]
    self.assertEqual(len(content_chunks), 2)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "length")

  def test_max_tokens_non_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    resp = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=False, max_tokens=2
    )
    self.assertEqual(resp.choices[0].finish_reason, "length")
    self.assertEqual(resp.usage.completion_tokens, 2)

  def test_models_endpoint(self):
    import requests as req
    resp = req.get(f"http://127.0.0.1:{self.port}/v1/models")
    self.assertEqual(resp.status_code, 200)
    data = resp.json()
    self.assertEqual(data["object"], "list")
    self.assertEqual(len(data["data"]), 1)
    self.assertEqual(data["data"][0]["id"], "test-model")
    self.assertEqual(data["data"][0]["object"], "model")

class TestLLMToolCalls(unittest.TestCase):
  """Tool calling through the OpenAI-compatible HTTP API."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="")
    cls.mock_tok.preset = "qwen2"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = None, 999, None
    cls.mock_tok.is_end = Mock(return_value=False)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.serve import LLMServer
    import jinja2
    # .items() matches tool-aware templates and ensures OpenAI JSON argument strings are normalized before rendering the next turn.
    template = jinja2.Template("""{% for m in messages %}{{ m.content or '' }}{% for tc in m.tool_calls or [] %}
      {% for key, value in tc.function.arguments.items() %}{{ key }}={{ value }}{% endfor %}{% endfor %}{% endfor %}""")
    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "tool-model", cls.mock_tok, template)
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

  def set_output(self, text:str):
    pieces = dict(enumerate(text, 1))
    self.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: pieces[tid] if tid is not None else "")
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter(pieces))

  @staticmethod
  def tools():
    return [{"type":"function", "function":{"name":"read", "description":"Read a file",
      "parameters":{"type":"object", "properties":{"path":{"type":"string"}}, "required":["path"]}}}]

  def test_unknown_path_returns_404_not_traceback(self):
    # Ollama-style probes (/api/show etc.) from local tooling must get a JSON 404, not a dropped connection + stderr traceback
    import urllib.request, urllib.error, json as _json
    req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/show", data=b"{}", headers={"Content-Type":"application/json"})
    with self.assertRaises(urllib.error.HTTPError) as cm:
      urllib.request.urlopen(req, timeout=5)
    self.assertEqual(cm.exception.code, 404)
    self.assertIn("unknown path", _json.loads(cm.exception.read())["error"]["message"])

  def test_streaming_tool_call(self):
    self.set_output('before<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}],
                                                     tools=self.tools(), stream=True))
    self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "before")
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0].function.name, "read")
    self.assertEqual(json.loads(calls[0].function.arguments), {"path":"README.md"})
    self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

  def test_multiple_xml_tool_calls(self):
    self.set_output("<tool_call><function=read><parameter=path>\"a\"</parameter></function></tool_call>"
                    "<tool_call><function=read><parameter=path>\"b\"</parameter></function></tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read a and b"}],
                                                   tools=self.tools())
    self.assertEqual([json.loads(tc.function.arguments)["path"] for tc in response.choices[0].message.tool_calls], ["a", "b"])
    self.assertEqual(response.choices[0].finish_reason, "tool_calls")

  def test_multiline_tool_argument_preserves_trailing_newline(self):
    self.set_output("<tool_call>\n<function=write>\n<parameter=content>\nfirst\nsecond\n\n</parameter>\n"
                    "<parameter=filePath>\nout.txt\n</parameter>\n</function>\n</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Write out.txt"}], tools=self.tools())
    args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    self.assertEqual(args, {"content":"first\nsecond\n", "filePath":"out.txt"})

  def test_invalid_tool_call_becomes_content(self):
    self.set_output("<tool_call>not a call</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "<tool_call>not a call</tool_call>")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_call_in_reasoning_is_not_executed(self):
    self.set_output('<think>draft <tool_call>{"name":"wrong","arguments":{}}</tool_call></think>answer')
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "answer")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_result_round_trip(self):
    self.set_output('<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    first = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}], tools=self.tools())
    call = first.choices[0].message.tool_calls[0]
    self.set_output("done")
    second = self.client.chat.completions.create(model="tool-model", messages=[
      {"role":"user", "content":"Read README.md"},
      {"role":"assistant", "content":None, "tool_calls":[call.model_dump()]},
      {"role":"tool", "tool_call_id":call.id, "content":"file contents"},
    ], tools=self.tools())
    self.assertEqual(second.choices[0].message.content, "done")
    self.assertEqual(second.choices[0].finish_reason, "stop")

  def test_xml_tool_schema_coercion_and_string_preservation(self):
    tools = [{"type":"function", "function":{"name":"query_metrics", "description":"Query metrics", "parameters":{"type":"object", "properties":{
      "service":{"type":"string"}, "label":{"type":"string"}, "include_percentiles":{"type":"boolean"}, "dry_run":{"type":"boolean"},
      "window_minutes":{"type":"integer"}, "threshold":{"type":"number"}, "cursor":{"type":["string", "null"]}, "tags":{"type":"array"},
    }}}}]
    self.set_output(
      "<tool_call><function=query_metrics>"
      "<parameter=service>checkout-api</parameter>"
      "<parameter=label>True</parameter>"
      "<parameter=include_percentiles>True</parameter>"
      "<parameter=dry_run>False</parameter>"
      "<parameter=window_minutes>\"45\"</parameter>"
      "<parameter=threshold>\"0.25\"</parameter>"
      "<parameter=cursor>None</parameter>"
      "<parameter=tags>[\"p99\", \"errors\"]</parameter>"
      "</function></tool_call>"
    )
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Query"}], tools=tools)
    args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    self.assertEqual(args, {"service":"checkout-api", "label":"True", "include_percentiles":True, "dry_run":False,
                            "window_minutes":45, "threshold":0.25, "cursor":None, "tags":["p99", "errors"]})
    self.assertIs(args["include_percentiles"], True)
    self.assertIs(args["dry_run"], False)
    self.assertIsInstance(args["label"], str)
    self.assertIsNone(args["cursor"])

  def test_parse_tool_call_fallback_without_schema_and_json_coercion(self):
    from tinygrad.llm.serve import parse_tool_call
    # No schema: Python literals True/False/None map to JSON bool/null; plain strings stay strings
    parsed = parse_tool_call("<function=op><parameter=a>True</parameter><parameter=b>False</parameter>"
                             "<parameter=c>None</parameter><parameter=d>hello</parameter></function>")
    self.assertEqual(parsed, ("op", {"a":True, "b":False, "c":None, "d":"hello"}))
    # JSON format with schema: stringified bool coerces when schema is boolean, stays str when schema is string
    tools = [{"type":"function", "function":{"name":"op", "parameters":{"type":"object", "properties":{
      "flag":{"type":"boolean"}, "text":{"type":"string"},
    }}}}]
    self.assertEqual(parse_tool_call('{"name":"op","arguments":{"flag":"False","text":"False"}}', tools),
                     ("op", {"flag":False, "text":"False"}))

class TestLLMServerThreaded(unittest.TestCase):
  """AG.4: SERVE_THREADS=1 threaded HTTP accept + single-flight FIFO worker on serve_forever()'s thread."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(side_effect=lambda s: [200, 201, 202] if s != "<|image_pad|>" else [])
    cls.mock_tok.decode = Mock(return_value="ok")
    cls.mock_tok.stream_decoder = Mock(side_effect=lambda: (lambda tid=None: f"t{tid}" if tid is not None else ""))
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = 1, 999, None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid == 999)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 64
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "threaded-model", cls.mock_tok, FallbackTemplate(cls.mock_tok), threaded=True)
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def _post(self, payload:dict, path:str="/v1/chat/completions") -> tuple[int, bytes]:
    import urllib.request, urllib.error
    req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
      with urllib.request.urlopen(req, timeout=5) as resp: return resp.status, resp.read()
    except urllib.error.HTTPError as e: return e.code, e.read()

  def _wait_qsize(self, n:int, timeout:float=5.0) -> None:
    deadline = time.monotonic() + timeout
    while self.server.waiting.qsize() < n:
      if time.monotonic() > deadline: self.fail(f"waiting queue did not reach {n} (got {self.server.waiting.qsize()})")
      time.sleep(0.01)

  def test_serve_threads_flag_defaults_off_and_respects_context(self):
    from tinygrad.helpers import Context
    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    s0 = LLMServer(('127.0.0.1', 0), self.mock_model, "m", self.mock_tok, FallbackTemplate(self.mock_tok))
    try: self.assertFalse(s0.threaded)
    finally: s0.server_close()
    with Context(SERVE_THREADS=1):
      s1 = LLMServer(('127.0.0.1', 0), self.mock_model, "m", self.mock_tok, FallbackTemplate(self.mock_tok))
      try: self.assertTrue(s1.threaded)
      finally: s1.server_close()

  def test_models_answers_while_chat_blocked_and_single_worker_thread(self):
    import urllib.request
    started, release, seen_threads = threading.Event(), threading.Event(), []
    def slow_gen(ids, **kwargs):
      seen_threads.append(threading.get_ident())
      started.set()
      release.wait(timeout=5)
      yield 300
      yield 999
    with patch.object(self.mock_model, "generate", side_effect=slow_gen):
      res: dict = {}
      t = threading.Thread(target=lambda: res.update(r=self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"hi"}]})))
      t.start()
      self.assertTrue(started.wait(timeout=5))
      # Probes must answer immediately while the single worker is blocked in slow_gen
      with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2) as r1:
        self.assertEqual(r1.status, 200)
        self.assertEqual(json.loads(r1.read())["data"][0]["id"], "threaded-model")
      with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/models", timeout=2) as r2:
        self.assertEqual(r2.status, 200)
        self.assertEqual(json.loads(r2.read())["models"][0]["id"], "threaded-model")
      code, _ = self._post({}, path="/api/v1/models/load")
      self.assertEqual(code, 200)
      release.set()
      t.join(timeout=5)
    self.assertEqual(res["r"][0], 200)
    self.assertEqual(seen_threads, [self.server_thread.ident])

  def test_disconnect_while_queued_skips_model(self):
    import socket
    started, release, ran = threading.Event(), threading.Event(), []
    def tag_encode(s:str):
      if "hold" in s: return [10, 11]
      if "drop-me" in s: return [20, 21]
      if "keep-me" in s: return [30, 31]
      return [200, 201]
    def gen(ids, **kwargs):
      ran.append(ids[0])
      if ids[0] == 10:
        started.set()
        release.wait(timeout=5)
      yield 300 + ids[0]
      yield 999
    with patch.object(self.mock_tok, "encode", side_effect=tag_encode), patch.object(self.mock_model, "generate", side_effect=gen):
      r1: dict = {}
      t1 = threading.Thread(target=lambda: r1.update(r=self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"hold"}]})))
      t1.start()
      self.assertTrue(started.wait(timeout=5))
      # Request 2 enters the queue over a raw socket, then disconnects before Request 1 finishes
      body2 = json.dumps({"model":"threaded-model", "messages":[{"role":"user", "content":"drop-me"}]}).encode()
      sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
      sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body2)}\r\n\r\n".encode() + body2)
      self._wait_qsize(1)
      sock.close()
      # Request 3 queues behind Request 2 and stays connected
      r3: dict = {}
      t3 = threading.Thread(target=lambda: r3.update(r=self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"keep-me"}]})))
      t3.start()
      self._wait_qsize(2)
      release.set()
      t1.join(timeout=5)
      t3.join(timeout=5)
    self.assertEqual(r1["r"][0], 200)
    self.assertEqual(r3["r"][0], 200)
    self.assertEqual(json.loads(r3["r"][1])["choices"][0]["message"]["content"], "t330")
    self.assertEqual(ran, [10, 30])

  def test_fifo_ordering(self):
    started, release, order = threading.Event(), threading.Event(), []
    def tag_encode(s:str):
      for idx in (1, 2, 3):
        if f"req-{idx}" in s: return [idx, 100]
      return [200, 201]
    def gen(ids, **kwargs):
      order.append(ids[0])
      if ids[0] == 1:
        started.set()
        release.wait(timeout=5)
      yield 400 + ids[0]
      yield 999
    with patch.object(self.mock_tok, "encode", side_effect=tag_encode), patch.object(self.mock_model, "generate", side_effect=gen):
      results: dict[int, tuple[int, bytes]] = {}
      def call(i:int): results[i] = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":f"req-{i}"}]})
      t1 = threading.Thread(target=call, args=(1,))
      t1.start()
      self.assertTrue(started.wait(timeout=5))
      t2 = threading.Thread(target=call, args=(2,))
      t2.start()
      self._wait_qsize(1)
      t3 = threading.Thread(target=call, args=(3,))
      t3.start()
      self._wait_qsize(2)
      release.set()
      for t in (t1, t2, t3): t.join(timeout=5)
    self.assertEqual(order, [1, 2, 3])
    for i in (1, 2, 3):
      self.assertEqual(results[i][0], 200)
      body = json.loads(results[i][1])
      self.assertEqual(body["choices"][0]["message"]["content"], f"t{400 + i}")
      self.assertIsInstance(body["usage"]["prompt_tokens_details"]["prefill_ms"], float)

  def test_worker_exception_reaches_client_and_recovers(self):
    # Pre-stream exception (get_start_pos fails before first chunk) -> HTTP 500 for both non-streaming and streaming
    with patch.object(self.mock_model, "get_start_pos", side_effect=RuntimeError("boom-pre")):
      for stream in (False, True):
        code, body = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"x"}], "stream":stream})
        self.assertEqual(code, 500)
        self.assertIn("boom-pre", json.loads(body)["error"]["message"])
    # Mid-stream exception (generate fails after role chunk): HTTP 500 for non-streaming, error frame for streaming
    def fail_gen(ids, **kwargs):
      if False: yield 0
      raise RuntimeError("boom-mid")
    with patch.object(self.mock_model, "generate", side_effect=fail_gen):
      code, body = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"x"}], "stream":False})
      self.assertEqual(code, 500)
      self.assertIn("boom-mid", json.loads(body)["error"]["message"])
      code_s, body_s = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"x"}], "stream":True})
      self.assertEqual(code_s, 200)
      self.assertIn(b"boom-mid", body_s)
    # Worker loop must stay alive for the next request
    code_ok, body_ok = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"ok"}]})
    self.assertEqual(code_ok, 200)
    self.assertEqual(json.loads(body_ok)["choices"][0]["message"]["content"], "t300")

  def test_context_length_exceeded_threaded(self):
    with patch.object(self.mock_tok, "encode", return_value=list(range(self.mock_model.max_context))):
      for stream in (False, True):
        code, body = self._post({"model":"threaded-model", "messages":[{"role":"user", "content":"long"}], "stream":stream})
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(body)["error"]["code"], "context_length_exceeded")

  def test_disconnect_mid_stream_interrupts_worker(self):
    import socket
    yielded_one, interrupted = threading.Event(), threading.Event()
    def slow_tokens(ids, **kwargs):
      try:
        yield 300
        yielded_one.set()
        for _ in range(50):
          time.sleep(0.05)
          yield 301
      finally:
        interrupted.set()
    with patch.object(self.mock_model, "generate", side_effect=slow_tokens):
      body = json.dumps({"model":"threaded-model", "messages":[{"role":"user", "content":"stream"}], "stream":True}).encode()
      sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
      sock.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
      self.assertTrue(yielded_one.wait(timeout=5))
      sock.recv(4096)
      sock.close()
      self.assertTrue(interrupted.wait(timeout=5))

  def test_vision_encoder_runs_on_worker_thread(self):
    import base64
    import numpy as np
    from tinygrad import Tensor
    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    vision_threads: list[int|None] = []
    class FakeVision:
      device = "CPU"
      def __call__(self, patches, grid):
        vision_threads.append(threading.get_ident())
        return Tensor.zeros(1, 2)
    tok = Mock()
    tok.encode = Mock(side_effect=lambda s: [42] if s == "<|image_pad|>" else [10, 42, 11])
    tok.decode = Mock(return_value="ok")
    tok.stream_decoder = Mock(side_effect=lambda: (lambda tid=None: "v" if tid is not None else ""))
    tok.preset, tok.bos_id, tok.eos_id, tok.eot_id = "qwen2", None, 999, None
    tok.is_end = Mock(side_effect=lambda tid: tid == 999)
    model = Mock()
    model.max_context = 64
    model.token_embd.weight.shape = (1000, 2)
    model.get_start_pos = Mock(return_value=0)
    model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 999]))
    srv = LLMServer(('127.0.0.1', 0), model, "v-model", tok, FallbackTemplate(tok), vision=FakeVision(), threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    time.sleep(0.1)
    try:
      import urllib.request
      url = "data:image/png;base64," + base64.b64encode(b"fake-png").decode()
      payload = {"model":"v-model", "messages":[{"role":"user", "content":[{"type":"image_url", "image_url":{"url":url}},
                                                                           {"type":"text", "text":"what?"}]}]}
      with patch("tinygrad.llm.serve.load_image", return_value=(np.zeros((4, 3), dtype=np.float32), (1, 2, 2))):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
          self.assertEqual(resp.status, 200)
      self.assertEqual(vision_threads, [th.ident])
    finally:
      srv.shutdown()
      srv.server_close()

  def test_sigterm_exits_cleanly_and_runs_atexit(self):
    # Matches cli.py's SIGTERM disposition (`signal(SIGTERM, sys.exit(0))`): must exit rc=0 with atexit run
    # (Device.finalize() / GSP unload on NV) and never hang when idle or busy/queued.
    import os, pathlib, signal, subprocess, sys
    repo_root = str(pathlib.Path(__file__).resolve().parents[2])
    child_code = f"""
import atexit, json, signal, sys, threading, time
sys.path.insert(0, {repo_root!r})
from unittest.mock import Mock
from tinygrad.llm.cli import FallbackTemplate
from tinygrad.llm.serve import LLMServer

threaded = sys.argv[1] == "1"
atexit.register(lambda: print("ATEXIT_OK", flush=True))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

tok = Mock()
tok.encode = Mock(side_effect=lambda s: [] if s == "<|image_pad|>" else [1, 2, 3])
tok.decode = Mock(return_value="ok")
tok.stream_decoder = Mock(side_effect=lambda: (lambda tid=None: "x" if tid is not None else ""))
tok.preset, tok.bos_id, tok.eos_id, tok.eot_id = "llama3", 1, 999, None
tok.is_end = Mock(side_effect=lambda tid: tid == 999)

model = Mock()
model.max_context = 64
model.get_start_pos = Mock(return_value=0)
def slow_gen(ids, **kwargs):
  print("GEN_START", flush=True)
  for _ in range(200):
    time.sleep(0.05)
    yield 300
  yield 999
model.generate = Mock(side_effect=slow_gen)

srv = LLMServer(("127.0.0.1", 0), model, "sig-model", tok, FallbackTemplate(tok), threaded=threaded)
print(f"PORT={{srv.server_address[1]}}", flush=True)
srv.serve_forever(poll_interval=0.05)
"""
    env = {**os.environ, "DEV": "CPU", "PYTHONPATH": repo_root}
    for threaded, busy in ((False, False), (False, True), (True, False), (True, True)):
      with self.subTest(threaded=threaded, busy=busy):
        proc = subprocess.Popen([sys.executable, "-c", child_code, "1" if threaded else "0"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        socks = []
        try:
          assert proc.stdout is not None
          port = None
          for line in proc.stdout:
            if line.startswith("PORT="):
              port = int(line.split("=", 1)[1].strip())
              break
          if port is None: self.fail(f"child exited early: rc={proc.wait(timeout=2)} stderr={proc.stderr.read() if proc.stderr else ''}")
          if busy:
            import socket
            body = json.dumps({"model": "sig-model", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
            req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n").encode() + body
            for _ in range(3 if threaded else 1):
              s = socket.create_connection(("127.0.0.1", port), timeout=5)
              s.sendall(req)
              socks.append(s)
            for line in proc.stdout:
              if line.strip() == "GEN_START": break
          t0 = time.monotonic()
          proc.send_signal(signal.SIGTERM)
          out, err = proc.communicate(timeout=5)
          elapsed = time.monotonic() - t0
          self.assertEqual(proc.returncode, 0, f"stderr={err}")
          self.assertIn("ATEXIT_OK", out)
          self.assertLess(elapsed, 4.0)
        finally:
          for s in socks: s.close()
          if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

if __name__ == '__main__':
  unittest.main()
