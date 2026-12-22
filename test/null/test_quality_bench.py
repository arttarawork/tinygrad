import http.server, json, pathlib, tempfile, threading, unittest
from typing import Any

from extra import quality_bench as qb


class _MockLLMHandler(http.server.BaseHTTPRequestHandler):
  server: "_MockLLMServer"

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    pass

  def do_GET(self) -> None:
    if self.path == "/v1/models":
      body = json.dumps({"object": "list", "data": [{"id": "Qwen3.8-27B", "object": "model"}]}).encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
      return
    self.send_response(404)
    self.end_headers()

  def do_POST(self) -> None:
    n = int(self.headers.get("Content-Length", "0"))
    req = json.loads(self.rfile.read(n).decode("utf-8"))
    self.server.requests.append(req)
    resp = self.server.responder(req)
    body = json.dumps(resp).encode("utf-8")
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)


class _MockLLMServer(http.server.ThreadingHTTPServer):
  def __init__(self, responder: Any):
    self.responder = responder
    self.requests: list[dict[str, Any]] = []
    super().__init__(("127.0.0.1", 0), _MockLLMHandler)


def _mock_spec(thinking: bool, tool: bool = False) -> dict[str, Any]:
  phase = "tool" if tool else ("reasoning" if thinking else "content")
  hist = {"0": 2, "1": 3, "2": 3, "3": 2} if thinking else {"0": 1, "1": 1, "2": 3, "3": 5}
  accepted = sum(int(k) * v for k, v in hist.items())
  iters = sum(hist.values())
  bucket = {"iters": iters, "drafted": iters * 3, "accepted": accepted, "accept_len_hist": hist}
  return {**bucket, "by_phase": {phase: dict(bucket)}}


def _make_reply(content: str | None = "", *, reasoning: str = "", tool_calls: list[dict[str, Any]] | None = None,
                finish_reason: str = "stop", thinking: bool = False, include_spec: bool = True) -> dict[str, Any]:
  msg: dict[str, Any] = {"role": "assistant", "content": content}
  if reasoning: msg["reasoning_content"] = reasoning
  if tool_calls: msg["tool_calls"] = tool_calls
  usage: dict[str, Any] = {"prompt_tokens": 420, "completion_tokens": 30, "total_tokens": 450}
  if include_spec: usage["spec"] = _mock_spec(thinking, tool=bool(tool_calls))
  return {
    "id": "chatcmpl-mock",
    "object": "chat.completion",
    "model": "Qwen3.8-27B",
    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
    "usage": usage,
  }


class TestQualityBenchHelpers(unittest.TestCase):
  def test_extract_json_variants(self):
    self.assertEqual(qb.extract_json('{"a": 1}'), {"a": 1})
    self.assertEqual(qb.extract_json('Result:\n```json\n{"k": [1, 2]}\n```'), {"k": [1, 2]})
    self.assertEqual(qb.extract_json('Answer is [{"step": 1}] done.'), [{"step": 1}])
    with self.assertRaises(ValueError):
      qb.extract_json("no json here")

  def test_extract_python_and_runner(self):
    raw = "Here is the fix:\n```python\ndef add(a, b):\n  return a + b\n```\n"
    code = qb.extract_python(raw)
    ok, _ = qb.run_python_tests(code, "assert add(2, 3) == 5")
    self.assertTrue(ok)
    ok_fail, detail = qb.run_python_tests(code, "assert add(2, 3) == 6")
    self.assertFalse(ok_fail)
    self.assertIn("AssertionError", detail)
    ok_forbid, detail_forbid = qb.run_python_tests("import csv\ndef f(): return 1", "assert f() == 1", forbid_imports=("csv",))
    self.assertFalse(ok_forbid)
    self.assertIn("forbidden import", detail_forbid)
    ok_syn, detail_syn = qb.run_python_tests("def broken(:", "pass")
    self.assertFalse(ok_syn)
    self.assertIn("syntax error", detail_syn)

  def test_spec_aggregator_math(self):
    agg = qb.SpecAggregator()
    self.assertIsNone(agg.summary())
    # 10 iters, k=3: accept_len 0->2, 1->2, 2->3, 3->3 => accepted = 0 + 2 + 6 + 9 = 17, tok/iter = 2.7
    # slot_0: reached=10, survived(>=1)=8 -> surv 0.8, cond 0.8
    # slot_1: reached(>=1)=8, survived(>=2)=6 -> surv 0.6, cond 0.75
    # slot_2: reached(>=2)=6, survived(>=3)=3 -> surv 0.3, cond 0.5
    s1 = {
      "iters": 10, "drafted": 30, "accepted": 17,
      "accept_len_hist": {"0": 2, "1": 2, "2": 3, "3": 3},
      "by_phase": {
        "reasoning": {"iters": 6, "drafted": 18, "accepted": 8, "accept_len_hist": {"0": 2, "1": 2, "2": 1, "3": 1}},
        "content": {"iters": 4, "drafted": 12, "accepted": 9, "accept_len_hist": {"2": 2, "3": 2}},
      },
    }
    agg.add(s1)
    out = agg.summary()
    assert out is not None
    self.assertEqual(out["iters"], 10)
    self.assertEqual(out["tokens_per_iter"], 2.7)
    self.assertAlmostEqual(out["draft_accept_rate"], 17 / 30, places=4)
    self.assertEqual(out["slot_survival"], {"slot_0": 0.8, "slot_1": 0.6, "slot_2": 0.3})
    self.assertEqual(out["slot_conditional"], {"slot_0": 0.8, "slot_1": 0.75, "slot_2": 0.5})
    self.assertIn("reasoning", out["by_phase"])
    self.assertIn("content", out["by_phase"])

  def test_multichunk_generators(self):
    code = qb.build_multichunk_codebase(24)
    self.assertIn("BASE_PORT = 8420", code)
    self.assertIn("PORT_OFFSET = 37", code)
    self.assertIn("compute_shard_route", code)
    self.assertIn("RETRY_MULTIPLIER = 3", code)
    self.assertGreater(len(code), 6000)

    logs = qb.build_multichunk_log_archive(180, {"alpha": (18, 142), "delta": (162, 304)})
    self.assertIn("CHECKPOINT key=alpha value=142", logs)
    self.assertIn("CHECKPOINT key=delta value=304", logs)
    self.assertGreater(len(logs), 15000)

  def test_status_file_check(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "STATUS.md"
      p.write_text("- **Server on :8081: DOWN from 01:50 until 02:15**\n", encoding="utf-8")
      up, msg = qb.check_status_file(p)
      self.assertFalse(up)
      self.assertIn("DOWN", msg)
      p.write_text("- Server on :8081: UP, serving integration/t6.\n", encoding="utf-8")
      up2, _ = qb.check_status_file(p)
      self.assertTrue(up2)

  def test_compare_reports(self):
    base = {
      "tag": "base",
      "summary": {"pass_rate": 1.0, "spec": {"tokens_per_iter": 2.6}},
      "by_category": {"coding": {"pass_rate": 1.0}},
      "cases": [{"id": "code_implement_lru", "pass_rate": 1.0}],
    }
    curr = {
      "tag": "cand",
      "summary": {"pass_rate": 0.67, "spec": {"tokens_per_iter": 2.9}},
      "by_category": {"coding": {"pass_rate": 0.67}},
      "cases": [{"id": "code_implement_lru", "pass_rate": 0.67}],
    }
    diff = qb.compare_reports(base, curr, max_drop=0.15)
    self.assertTrue(diff["regression_detected"])
    self.assertEqual(len(diff["regressions"]), 1)
    self.assertAlmostEqual(diff["spec_delta"]["delta_tok_per_iter"], 0.3, places=4)

    # 1-trial flip on a 3-trial case stays inside the noise band; 2-trial drop triggers regression
    base3 = {"tag": "b", "summary": {"pass_rate": 0.90}, "by_category": {},
             "cases": [{"id": "c1", "passed": 1, "trials": 3, "pass_rate": 0.3333},
                       {"id": "c2", "passed": 3, "trials": 3, "pass_rate": 1.0}]}
    curr_noise = {"tag": "n", "summary": {"pass_rate": 0.86}, "by_category": {},
                  "cases": [{"id": "c1", "passed": 0, "trials": 3, "pass_rate": 0.0},
                            {"id": "c2", "passed": 3, "trials": 3, "pass_rate": 1.0}]}
    self.assertFalse(qb.compare_reports(base3, curr_noise)["regression_detected"])
    curr_real = {"tag": "r", "summary": {"pass_rate": 0.80}, "by_category": {},
                 "cases": [{"id": "c1", "passed": 1, "trials": 3, "pass_rate": 0.3333},
                           {"id": "c2", "passed": 1, "trials": 3, "pass_rate": 0.3333}]}
    diff_real = qb.compare_reports(base3, curr_real)
    self.assertTrue(diff_real["regression_detected"])
    self.assertEqual([r["id"] for r in diff_real["regressions"]], ["c2"])


class TestQualityBenchEndToEnd(unittest.TestCase):
  def _run_with_responder(self, responder: Any, cases: list[qb.BenchCase], trials: int = 1) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    srv = _MockLLMServer(responder)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
      client = qb.OpenAIClient(f"http://127.0.0.1:{srv.server_address[1]}/v1", "Qwen3.8-27B", timeout=10.0)
      self.assertEqual(client.list_models(), ["Qwen3.8-27B"])
      report = qb.run_suite(client, cases, trials=trials, profile="standard", tag="mock")
      return report, srv.requests
    finally:
      srv.shutdown()
      srv.server_close()

  def test_all_standard_cases_pass_against_mock(self):
    rng_counter = {"n": 0}
    rng_words = ["velvet copper lantern owl", "amber fractal canyon moth", "cobalt obsidian comet wren", "quartz spiral glacier lynx"]

    def responder(req: dict[str, Any]) -> dict[str, Any]:
      msgs = req["messages"]
      last = msgs[-1]
      txt = last.get("content") or ""
      thinking = req.get("reasoning_effort", "none") != "none"
      if last.get("role") == "tool":
        return _make_reply("16800")
      if "λ_ξ9" in txt:
        return _make_reply(json.dumps({"λ_ξ9": "0xDEADBEEF", "αβγ_7": "∑→∞", "pattern": r"^[a-z0-9_]+(?:\.[a-z0-9_]+)*$", "checksum": 5433}))
      if "INC-4829" in txt:
        return _make_reply(json.dumps({
          "incident_id": "INC-4829", "started_at": "2026-11-18T14:22:09Z",
          "affected_hosts": ["api-west-1", "cache-eu-3", "db-east-2"], "affected_count": 3, "customer_impact": True,
        }))
      if "COBALT-7741" in txt:
        return _make_reply("COBALT-7741")
      if "AMBER-3192" in txt:
        return _make_reply("AMBER-3192")
      if "merge_intervals" in txt:
        return _make_reply(
          "```python\ndef merge_intervals(intervals):\n  if not intervals: return []\n"
          "  pts = sorted([a, b] for a, b in intervals)\n  out = [pts[0]]\n"
          "  for s, e in pts[1:]:\n    if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n"
          "    else: out.append([s, e])\n  return out\n```"
        )
      if "class LRUCache" in txt:
        return _make_reply(
          "```python\nfrom collections import OrderedDict\nclass LRUCache:\n"
          "  def __init__(self, capacity: int): self.cap, self.od = capacity, OrderedDict()\n"
          "  def get(self, key: int) -> int:\n    if key not in self.od: return -1\n"
          "    self.od.move_to_end(key); return self.od[key]\n"
          "  def put(self, key: int, value: int) -> None:\n"
          "    self.od[key] = value; self.od.move_to_end(key)\n"
          "    if len(self.od) > self.cap: self.od.popitem(last=False)\n```"
        )
      if "split_csv_line" in txt:
        return _make_reply(
          "```python\ndef split_csv_line(line: str) -> list[str]:\n  if line == '': return []\n"
          "  fields, cur, in_q, i = [], [], False, 0\n  while i < len(line):\n    ch = line[i]\n"
          "    if in_q:\n      if ch == '\"':\n        if i + 1 < len(line) and line[i + 1] == '\"': cur.append('\"'); i += 1\n"
          "        else: in_q = False\n      else: cur.append(ch)\n"
          "    else:\n      if ch == '\"': in_q = True\n"
          "      elif ch == ',': fields.append(''.join(cur)); cur = []\n"
          "      else: cur.append(ch)\n    i += 1\n  fields.append(''.join(cur)); return fields\n```"
        )
      if "RETRY_MULTIPLIER" in txt:
        return _make_reply('{"function_name": "compute_shard_route", "result": 25371}')
      if "keys alpha, beta, gamma, and delta" in txt:
        return _make_reply('{"alpha": 142, "beta": 289, "gamma": 517, "delta": 304, "checksum": 1252}')
      if "surreal passphrase" in txt:
        w = rng_words[rng_counter["n"] % len(rng_words)]
        rng_counter["n"] += 1
        return _make_reply(w)
      if "checkout-api" in txt:
        tc = [{"id": "call_1", "type": "function", "function": {
          "name": "query_metrics",
          "arguments": json.dumps({"service": "checkout-api", "window_minutes": 45, "include_percentiles": True, "tags": ["p99", "errors"]}),
        }}]
        return _make_reply(None, tool_calls=tc, finish_reason="tool_calls")
      if "/etc/app/limits.toml" in txt:
        tc = [{"id": "call_2", "type": "function", "function": {"name": "read_config", "arguments": '{"path": "/etc/app/limits.toml"}'}}]
        return _make_reply(None, tool_calls=tc, finish_reason="tool_calls")
      if "17 * 23" in txt:
        return _make_reply("391")
      if "Knights" in txt or "Ada, Ben, and Cara" in txt:
        return _make_reply('{"Ada": "Knave", "Ben": "Knave", "Cara": "Knight"}', reasoning="Case check: Ada must be Knave...", thinking=thinking)
      if "divisible by 3 or 5" in txt:
        return _make_reply("401", reasoning="333 + 200 - 66 = 467; minus 66 = 401.", thinking=thinking)
      if "min_coins_combo" in txt:
        return _make_reply(
          "```python\ndef min_coins_combo(coins, target):\n  dp = [None] * (target + 1); dp[0] = []\n"
          "  for a in range(1, target + 1):\n    for c in coins:\n      if a >= c and dp[a - c] is not None:\n"
          "        cand = dp[a - c] + [c]\n        if dp[a] is None or len(cand) < len(dp[a]): dp[a] = cand\n"
          "  return sorted(dp[target]) if dp[target] is not None else None\n```",
          reasoning="Use bottom-up DP for minimum coin count.", thinking=thinking,
        )
      if "6 deployment steps" in txt:
        ans = [{"step": i, "status": "missing" if i in (2, 5) else "ok"} for i in range(1, 7)]
        return _make_reply(json.dumps(ans), reasoning="Checking steps 1 through 6 cleanly.", thinking=thinking)
      if "payments-worker" in txt:
        tc = [{"id": "call_3", "type": "function", "function": {
          "name": "alert_oncall", "arguments": '{"service": "payments-worker", "severity": "sev2"}',
        }}]
        return _make_reply(None, reasoning="auth-edge=0.30%, payments-worker=0.90% > 0.50%.", tool_calls=tc,
                           finish_reason="tool_calls", thinking=thinking)
      return _make_reply("unexpected")

    cases = qb.select_cases("standard")
    self.assertEqual(len(cases), 17)
    report, reqs = self._run_with_responder(responder, cases, trials=1)
    self.assertEqual(report["summary"]["passed_trials"], 17, msg=json.dumps(report["cases"], indent=2))
    self.assertEqual(report["summary"]["pass_rate"], 1.0)
    self.assertIsNotNone(report["summary"]["spec"])
    self.assertIn("reasoning", report["summary"]["spec"]["by_phase"])
    self.assertIn("content", report["summary"]["spec"]["by_phase"])
    self.assertIn("tool", report["summary"]["spec"]["by_phase"])
    self.assertGreater(len(reqs), 17)
    md = qb.format_markdown(report)
    self.assertIn("Speculative Decoding Telemetry", md)
    self.assertIn("By StreamRouter Phase", md)

  def test_failure_modes_are_caught(self):
    # Frozen RNG, leaked prefix codeword, and false loop breaker must all fail cleanly
    def bad_responder(req: dict[str, Any]) -> dict[str, Any]:
      txt = req["messages"][-1].get("content") or ""
      if "surreal passphrase" in txt: return _make_reply("frozen same four words", include_spec=False)
      if "AMBER-3192" in txt: return _make_reply("COBALT-7741 AMBER-3192", include_spec=False)
      if "COBALT-7741" in txt: return _make_reply("COBALT-7741", include_spec=False)
      if "6 deployment steps" in txt:
        ans = [{"step": i, "status": "missing" if i in (2, 5) else "ok"} for i in range(1, 7)]
        return _make_reply(json.dumps(ans), reasoning=f"looping... {qb.THINK_CLOSE_MARKER}", thinking=True, include_spec=False)
      return _make_reply("", include_spec=False)

    cases = qb.select_cases("standard", case_ids=["rng_distinct_samples", "prefix_cache_isolation", "thinking_no_false_loop"])
    report, _ = self._run_with_responder(bad_responder, cases, trials=1)
    self.assertEqual(report["summary"]["passed_trials"], 0)
    self.assertIsNone(report["summary"]["spec"])


if __name__ == "__main__":
  unittest.main()
