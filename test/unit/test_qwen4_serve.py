"""Q4.3a: serving qwen4exp (Qwen4-35B-A3B) -- effort mapping and default sampling, the GGUF chat template rendered byte for byte like
llama.cpp (when the real model file is on this machine), and an HTTP round trip on DEV=CPU with a tiny random-weight qwen4exp GGUF:
thinking on and off, a follow-up that extends the live cache, and one that resumes from the state cache; Q4.3c an image request."""
import json, pathlib, tempfile, threading, time, types, unittest, urllib.error, urllib.request
from unittest.mock import patch
import numpy as np
import test.unit.test_qwen4_core as core  # sets KV_F32=1 before tinygrad.llm loads
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.llm.model import Transformer
from tinygrad.llm.cli import SimpleTokenizer, chat_template
from tinygrad.llm.serve import LLMServer, template_kwargs, request_temperature, thinking_budget, QWEN4_EFFORT_LEVELS
import tinygrad.llm.serve as srv

QWEN4_GGUF = pathlib.Path.home() / "models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
GOLDEN = pathlib.Path.home() / "Documents/tinygrad-bench-data/logs/qwen4/golden/templates.json"

class TestQwen4Efforts(unittest.TestCase):
  def test_mapping(self):
    def kw(e): return template_kwargs({"reasoning_effort": e}, QWEN4_EFFORT_LEVELS)
    self.assertEqual(kw("none"), {"preserve_thinking": True, "enable_thinking": False})
    self.assertEqual({e: kw(e)["reasoning_effort"] for e in ("minimal", "low", "medium", "high", "xhigh", "garbage")},
                     {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "garbage": "high"})
    self.assertEqual(template_kwargs({}, QWEN4_EFFORT_LEVELS), {"preserve_thinking": True})  # the template's own default: high

  def test_budget_and_temperature(self):
    with patch.object(srv, "THINK_BUDGET", 1000):
      self.assertEqual([thinking_budget({"reasoning_effort": e}, QWEN4_EFFORT_LEVELS) for e in ("low", "medium", "high", "xhigh")],
                       [250, 1000, 4000, 0])
      self.assertEqual(thinking_budget({}, QWEN4_EFFORT_LEVELS), 1000)
    self.assertEqual((request_temperature({}, True, True), request_temperature({}, False, True)), (1.0, 0.7))
    self.assertEqual(request_temperature({"temperature": 0.2}, True, True), 0.2)

@unittest.skipUnless(QWEN4_GGUF.exists() and GOLDEN.exists(), "Qwen4 GGUF / llama.cpp golden renders not on this machine")
class TestQwen4RealTemplate(unittest.TestCase):
  def test_matches_llamacpp(self):
    from tinygrad.llm.gguf import gguf_load
    kv, _ = gguf_load(QWEN4_GGUF)  # the header only
    t = chat_template(kv["tokenizer.chat_template"], types.SimpleNamespace(bos_id=None, eos_id=0, decode=lambda ids: ""))
    golden = json.loads(GOLDEN.read_text())
    msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "hi"}]
    for effort, ref in (("none", "none"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh")):
      out = t.render(messages=msgs, tools=None, add_generation_prompt=True, **template_kwargs({"reasoning_effort": effort}, QWEN4_EFFORT_LEVELS))
      self.assertEqual(out, golden[ref]["prompt"], effort)

# the Qwen4 template's contract (efforts, the system line, <think> / <think></think>, the HF {% generation %} block), on byte tokens
TEMPLATE = (
  "{%- set effort = 'off' if enable_thinking is defined and enable_thinking is false else reasoning_effort | default('high') -%}"
  "{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('bad effort ' ~ effort) -}}{%- endif -%}"
  "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}"
  "{%- for m in messages -%}{%- if m.role == 'assistant' -%}{{- '<|im_start|>assistant\\n' -}}{%- generation -%}"
  "{{- '<think>' + (m.reasoning_content or '') | trim + '</think>' + (m.content or '') | trim + '<|im_end|>' -}}"
  "{%- endgeneration -%}{{- '\\n' -}}"
  "{%- else -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endif -%}{%- endfor -%}"
  "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}")
SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>", "<|image_pad|>"]

def byte_tokenizer() -> SimpleTokenizer:
  bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
  enc = {b: chr(b) for b in bs} | {b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in bs)}
  return SimpleTokenizer({enc[b]: b for b in range(256)}, {s: 256 + i for i, s in enumerate(SPECIALS)}, preset="qwen4", eos_id=257, eot_id=257)

class TestQwen4ServerSmoke(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    path = pathlib.Path(cls.tmp.name) / "qwen4-serve.gguf"
    with patch.object(core, "VOCAB", 256 + len(SPECIALS)), patch.object(core, "MAX_CTX", 512): core.build_gguf(path, np.random.default_rng(0))
    cls.path, cls.model = path, Transformer.from_gguf(path, 512)[0]
    cls.tok = byte_tokenizer()
    cls.server = LLMServer(("127.0.0.1", 0), cls.model, "qwen4-tiny", cls.tok, chat_template(TEMPLATE, cls.tok), state_cache_mb=256, threaded=False)
    threading.Thread(target=cls.server.serve_forever, daemon=True).start()
    time.sleep(0.1)
  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()
    cls.tmp.cleanup()

  def post(self, body:dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions",
                                 data=json.dumps({"model": "qwen4-tiny", "max_tokens": 3, "temperature": 0, **body}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp: return json.loads(resp.read())

  def test_round_trip(self):
    self.assertTrue(self.server.qwen4)
    conv_a = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Name a color."}]
    with Context(STATE_CACHE_DEFER=1):
      r1 = self.post({"messages": conv_a, "reasoning_effort": "high"})
      assert self.server.last is not None
      self.assertTrue(self.server.last[0].endswith("Name a color.<|im_end|>\n<|im_start|>assistant\n<think>"))
      self.assertIn("Reasoning effort is set to high.", self.server.last[0])
      self.assertEqual(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
      follow = conv_a + [{**r1["choices"][0]["message"]}, {"role": "user", "content": "Another."}]
      r2 = self.post({"messages": follow, "reasoning_effort": "high"})
      self.assertGreaterEqual(r2["usage"]["prompt_tokens_details"]["cached_tokens"], r1["usage"]["prompt_tokens"])  # live cache extended
      # thinking off: the closed think block, no reasoning in the reply; a different conversation replaces the live cache
      r3 = self.post({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello there!"}],
                      "reasoning_effort": "none"})
      self.assertTrue(self.server.last[0].endswith("<|im_start|>assistant\n<think></think>"))
      self.assertIn("Reasoning effort is set to off.", self.server.last[0])
      self.assertNotIn("reasoning_content", r3["choices"][0]["message"])
      # conversation A's next turn: resumes from r2's state-cache snapshot (KV, GDN, PLE conv history, QSA indexer rows -- 120+ tokens
      # is past this model's 16-key QSA budget, so the restored indexer rows select keys) and decodes what a cold prefill decodes
      r4 = self.post({"messages": follow + [{**r2["choices"][0]["message"]}, {"role": "user", "content": "And one more."}],
                      "reasoning_effort": "high"})
      self.assertEqual(r4["usage"]["prompt_tokens_details"]["cached_tokens"], r2["usage"]["prompt_tokens"])
      ids4, gen4 = self.server.last[1], self.server.last[3]
    cold = [x for _, x in zip(range(3), self.model.generate(list(ids4)))]
    self.assertEqual(cold[:len(gen4)], gen4)

  IMAGE_BODY = {"messages": [{"role": "user", "content": [{"type": "text", "text": "what?"},
                                                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
  def test_image_needs_mmproj(self):
    with self.assertRaises(urllib.error.HTTPError) as cm: self.post(self.IMAGE_BODY)
    self.assertEqual(cm.exception.code, 400)
    self.assertIn("--mmproj", json.loads(cm.exception.read())["error"]["message"])

  def test_round_trip_image(self):
    """Q4.3c: with an encoder (a stub: 4 rows for a 4x4-patch image) an image request runs: generate() gets the 4-cell span, decodes
    greedily on the plain path, and what it streams is what a direct generate(ids, vision) of the same prompt gives"""
    rows = Tensor(np.random.default_rng(9).normal(0, 1, (4, core.DIM)).astype(np.float32)).realize()
    class FakeVision:
      device = "CPU"
      def __call__(self, patches, grid): return rows
    calls: list[tuple[list[int], dict, list[int]]] = []
    orig = self.model.generate
    def spy(ids, **kw):
      calls.append((list(ids), kw, out := []))
      for x in orig(ids, **kw):
        out.append(x)
        yield x
    pad = self.tok.encode("<|image_pad|>")[0]
    # GDN_CHUNK 4: on CPU the default prompt chunk is 1 wide, which shares the decode step's jit key (vis_* vs rope_start args; pre-existing)
    with Context(GDN_CHUNK=4), patch.object(self.server, "vision", FakeVision()), patch.object(self.server, "image_pad_id", pad), \
         patch.object(self.model, "generate", spy), patch.object(srv, "load_image", return_value=(np.zeros((16, 8), np.float32), (1, 4, 4))):
      r = self.post({**self.IMAGE_BODY, "temperature": 0.8})
    self.assertEqual(len(calls), 1)
    ids, kw, got = calls[0]
    v = kw["vision"]
    self.assertEqual([(n, g) for _, n, g in v.spans], [(4, (1, 4, 4))])
    self.assertEqual(kw["temperature"], 0.0)
    self.assertEqual(r["usage"]["prompt_tokens"], len(ids))
    with Context(GDN_CHUNK=4): cold = [x for _, x in zip(range(len(got)), Transformer.from_gguf(self.path, 512)[0].generate(list(ids), vision=v))]
    self.assertTrue(got)
    self.assertEqual(got, cold)

if __name__ == "__main__":
  unittest.main()
