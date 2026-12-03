#!/usr/bin/env python3
"""Standing HTTP quality & regression harness for the local tinygrad OpenAI-compatible LLM server.

Zero external dependencies (Python stdlib only, no Docker). Designed to catch silent regressions
that token-level flip gates miss:
  - tool_call: OpenAI tool schemas, typed args, multi-turn tool loops, restraint, thinking+tools
  - coding: real Python unit tests executed in isolated subprocesses (`python -I`)
  - prefill_integrity: multi-chunk GDN conv-window & attention merge-domain synthesis
  - draft_vocab_edge: rare/Unicode tokens off the 32k MTP draft vocab + strict JSON extraction
  - reasoning: thinking-mode logic/math correctness + loop-breaker non-false-positive check
  - state_isolation: shared-prefix state-cache reuse with zero cross-request bleed
  - rng_liveness: distinct sampled draws at elevated temperature (catches frozen RNG counters)

Also aggregates per-request, per-category, per-phase, and per-slot speculative decoding stats
from `usage["spec"]` when exposed by the server (T4.149), and supports `--compare <baseline.json>`.
"""
from __future__ import annotations
import argparse, ast, dataclasses, datetime, json, pathlib, re, statistics, subprocess, sys, tempfile, time, urllib.request
from typing import Any, Callable

# Fixed >=256-token system prompt so serve.py (PREFIX_SNAPSHOT_MIN=256) pins one prefix snapshot
# per (reasoning_effort, tools) group and reuses it across cases without cold prefills.
SHARED_SYSTEM_PROMPT = (
  "You are a precise software engineering and systems reliability assistant being evaluated by an automated harness.\n"
  "Follow every instruction carefully and adhere to these operating rules across all tasks:\n"
  "1. Output Format Fidelity: When asked for raw JSON, return a valid JSON value matching the exact schema, key names, "
  "and value types requested without inventing extra keys or altering literal strings, Unicode characters, or regular expressions. "
  "When asked for only a single number, token, or short phrase, keep your final response concise and unambiguous.\n"
  "2. Code Quality and Correctness: When asked to write or fix Python code, provide a complete, self-contained Python 3 "
  "implementation inside a fenced ```python code block. Use only the Python standard library unless stated otherwise, handle "
  "edge cases cleanly (empty inputs, boundary conditions, negative values), and avoid mutating caller-owned inputs unless explicitly requested.\n"
  "3. Tool Usage Discipline: When tools are provided in the request, call a tool only when external data or an action is genuinely "
  "required to answer the user's request. Match parameter names and JSON types (strings, integers, booleans, arrays) strictly to the "
  "tool schema. If a task can be answered directly or the user instructs you not to call tools, answer directly without invoking any tool. "
  "After receiving a tool response, synthesize the exact result cleanly without redundant follow-up tool calls.\n"
  "4. Grounded Extraction and Long-Context Accuracy: When analyzing multi-file source code, configuration files, or log archives, "
  "rely strictly on facts present in the provided text. Combine information accurately across distant sections of the prompt, verify "
  "arithmetic carefully before answering, and never guess or fabricate identifiers, numbers, or hostnames.\n"
  "5. Reasoning Hygiene: When thinking mode is active, reason clearly and concisely, avoid repetitive loops, and deliver the exact "
  "requested answer format after finishing your reasoning."
)

TOOLS: list[dict[str, Any]] = [
  {
    "type": "function",
    "function": {
      "name": "query_metrics",
      "description": "Query time-series metrics for a production service.",
      "parameters": {
        "type": "object",
        "properties": {
          "service": {"type": "string", "description": "Service name"},
          "window_minutes": {"type": "integer", "description": "Lookback window in minutes"},
          "include_percentiles": {"type": "boolean", "description": "Include latency percentiles"},
          "tags": {"type": "array", "items": {"type": "string"}, "description": "Metric tag filters"},
        },
        "required": ["service", "window_minutes", "include_percentiles", "tags"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "read_config",
      "description": "Read a configuration file from disk by absolute path.",
      "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Absolute path to config file"}},
        "required": ["path"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "alert_oncall",
      "description": "Page the on-call engineer for a service SLO breach.",
      "parameters": {
        "type": "object",
        "properties": {
          "service": {"type": "string", "description": "Breaching service name"},
          "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"], "description": "Incident severity"},
        },
        "required": ["service", "severity"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "search_logs",
      "description": "Search recent application logs by service and keyword.",
      "parameters": {
        "type": "object",
        "properties": {
          "service": {"type": "string"},
          "query": {"type": "string"},
          "limit": {"type": "integer"},
        },
        "required": ["service", "query"],
      },
    },
  },
]

THINK_CLOSE_MARKER = "Considering the limited time by the user"
LOOP_NUDGE_MARKER = "I notice I've been going back and forth over the same point"


# --- Speculative decoding telemetry aggregation (T4.149) -----------------------------------------

def empty_spec_bucket() -> dict[str, Any]:
  return {"iters": 0, "drafted": 0, "accepted": 0, "accept_len_hist": {}}


def merge_spec_bucket(dst: dict[str, Any], src: dict[str, Any] | None) -> None:
  if not isinstance(src, dict): return
  dst["iters"] += int(src.get("iters", 0))
  dst["drafted"] += int(src.get("drafted", 0))
  dst["accepted"] += int(src.get("accepted", 0))
  hist = src.get("accept_len_hist")
  if isinstance(hist, dict):
    for k, v in hist.items():
      sk = str(k)
      dst["accept_len_hist"][sk] = dst["accept_len_hist"].get(sk, 0) + int(v)


def finalize_spec_bucket(b: dict[str, Any]) -> dict[str, Any] | None:
  iters = int(b.get("iters", 0))
  if iters <= 0: return None
  drafted = int(b.get("drafted", 0))
  accepted = int(b.get("accepted", 0))
  hist: dict[int, int] = {int(k): int(v) for k, v in (b.get("accept_len_hist") or {}).items()}
  max_len = max(hist.keys(), default=0)
  hist_total = sum(hist.values())
  slot_survival: dict[str, float] = {}
  slot_conditional: dict[str, float] = {}
  if hist_total > 0 and max_len > 0:
    for j in range(max_len):
      reached = sum(c for al, c in hist.items() if al >= j)
      survived = sum(c for al, c in hist.items() if al > j)
      slot_survival[f"slot_{j}"] = round(survived / hist_total, 4)
      if reached > 0: slot_conditional[f"slot_{j}"] = round(survived / reached, 4)
  out: dict[str, Any] = {
    "iters": iters,
    "drafted": drafted,
    "accepted": accepted,
    "tokens_per_iter": round(1.0 + accepted / iters, 4),
    "draft_accept_rate": round(accepted / drafted, 4) if drafted > 0 else 0.0,
    "avg_k": round(drafted / iters, 3),
    "accept_len_hist": {str(k): hist[k] for k in sorted(hist)},
  }
  if slot_survival:
    out["slot_survival"] = slot_survival
    out["slot_conditional"] = slot_conditional
  return out


class SpecAggregator:
  def __init__(self) -> None:
    self.total = empty_spec_bucket()
    self.by_phase: dict[str, dict[str, Any]] = {}

  def add(self, spec: dict[str, Any] | None) -> None:
    if not isinstance(spec, dict): return
    merge_spec_bucket(self.total, spec)
    phases = spec.get("by_phase")
    if isinstance(phases, dict):
      for phase, pdata in phases.items():
        if phase not in self.by_phase: self.by_phase[phase] = empty_spec_bucket()
        merge_spec_bucket(self.by_phase[phase], pdata)

  def summary(self) -> dict[str, Any] | None:
    tot = finalize_spec_bucket(self.total)
    if tot is None: return None
    phases_out = {p: s for p, b in sorted(self.by_phase.items()) if (s := finalize_spec_bucket(b)) is not None}
    if phases_out: tot["by_phase"] = phases_out
    return tot


# --- HTTP client ---------------------------------------------------------------------------------

@dataclasses.dataclass
class ChatResult:
  content: str
  reasoning: str
  tool_calls: list[dict[str, Any]]
  finish_reason: str
  prompt_tokens: int
  completion_tokens: int
  wall_s: float
  spec: dict[str, Any] | None = None


class OpenAIClient:
  def __init__(self, base_url: str, model: str, timeout: float = 600.0) -> None:
    self.base_url = base_url.rstrip("/")
    self.model = model
    self.timeout = timeout

  def list_models(self) -> list[str]:
    req = urllib.request.Request(f"{self.base_url}/models", method="GET")
    with urllib.request.urlopen(req, timeout=min(30.0, self.timeout)) as resp:
      data = json.loads(resp.read().decode("utf-8"))
    return [str(m.get("id", "")) for m in data.get("data", []) if isinstance(m, dict)]

  def chat(self, messages: list[dict[str, Any]], *, reasoning_effort: str = "none", tools: list[dict[str, Any]] | None = None,
           max_tokens: int = 1024, temperature: float | None = None) -> ChatResult:
    body: dict[str, Any] = {
      "model": self.model,
      "messages": messages,
      "stream": False,
      "max_tokens": max_tokens,
      "reasoning_effort": reasoning_effort,
    }
    if tools is not None: body["tools"] = tools
    if temperature is not None: body["temperature"] = temperature
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{self.base_url}/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
      data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    spec = usage.get("spec") if isinstance(usage.get("spec"), dict) else None
    return ChatResult(
      content=msg.get("content") or "",
      reasoning=msg.get("reasoning_content") or "",
      tool_calls=list(msg.get("tool_calls") or []),
      finish_reason=str(choice.get("finish_reason") or ""),
      prompt_tokens=int(usage.get("prompt_tokens") or 0),
      completion_tokens=int(usage.get("completion_tokens") or 0),
      wall_s=wall_s,
      spec=spec,
    )


# --- Parsing & grading helpers -------------------------------------------------------------------

def extract_json(text: str) -> Any:
  s = text.strip()
  if not s: raise ValueError("empty content")
  # Try direct parse first
  try: return json.loads(s)
  except json.JSONDecodeError: pass
  # Try fenced code block
  for m in re.finditer(r"```(?:json)?\s*\n?(.*?)```", s, re.DOTALL | re.IGNORECASE):
    try: return json.loads(m.group(1).strip())
    except json.JSONDecodeError: continue
  # Try locating outermost JSON object or array, prioritizing whichever opens first
  candidates = [(s.find(o), o, c) for o, c in (("{", "}"), ("[", "]")) if s.find(o) != -1]
  for lo, _, close_ch in sorted(candidates):
    hi = s.rfind(close_ch)
    if hi > lo:
      try: return json.loads(s[lo:hi + 1])
      except json.JSONDecodeError: pass
  raise ValueError(f"no valid JSON found in {s[:160]!r}")


def extract_python(text: str) -> str:
  blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
  if blocks: return "\n\n".join(b.strip() for b in blocks)
  return text.strip()


def extract_last_int(text: str) -> int | None:
  nums = re.findall(r"-?\d[\d,]*", text)
  if not nums: return None
  try: return int(nums[-1].replace(",", ""))
  except ValueError: return None


def parse_tool_args(tc: dict[str, Any]) -> tuple[str, Any]:
  fn = tc.get("function") or {}
  name = str(fn.get("name") or "")
  raw = fn.get("arguments")
  if isinstance(raw, str):
    try: return name, json.loads(raw)
    except json.JSONDecodeError: return name, raw
  return name, raw


def run_python_tests(code: str, test_script: str, *, forbid_imports: tuple[str, ...] = (), timeout_s: float = 5.0) -> tuple[bool, str]:
  try:
    tree = ast.parse(code)
  except SyntaxError as e:
    return False, f"syntax error: {e}"
  if forbid_imports:
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        for alias in node.names:
          if alias.name.split(".")[0] in forbid_imports: return False, f"forbidden import: {alias.name}"
      elif isinstance(node, ast.ImportFrom) and node.module:
        if node.module.split(".")[0] in forbid_imports: return False, f"forbidden import: {node.module}"
  full_src = f"{code}\n\n# --- harness tests ---\n{test_script}\n"
  with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=True) as tf:
    tf.write(full_src)
    tf.flush()
    try:
      proc = subprocess.run([sys.executable, "-I", tf.name], capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
      return False, f"test execution timed out after {timeout_s}s"
  if proc.returncode == 0: return True, "all assertions passed"
  err = (proc.stderr or proc.stdout).strip().splitlines()
  return False, "; ".join(err[-3:])[:240] if err else f"exit code {proc.returncode}"


# --- Deterministic multi-chunk prompt generators -------------------------------------------------

def build_multichunk_codebase(n_modules: int = 24) -> str:
  """Generate a deterministic ~2.8k-token multi-module Python codebase (~22 x 128-token chunks)."""
  parts: list[str] = []
  for i in range(n_modules):
    mod = f"module_{i:02d}.py"
    lines = [f"# === {mod} ==="]
    if i == 2:
      lines += [
        "BASE_PORT = 8420",
        "def default_listener(host: str) -> tuple[str, int]:",
        "  return (host.strip(), BASE_PORT)",
      ]
    elif i == 12:
      lines += [
        "def compute_shard_route(shard_id: int, base: int) -> int:",
        "  PORT_OFFSET = 37",
        "  return base + PORT_OFFSET + (shard_id % 4)",
      ]
    elif i == 21:
      lines += [
        "RETRY_MULTIPLIER = 3",
        "def backoff_budget(ms: int) -> int:",
        "  return ms * RETRY_MULTIPLIER",
      ]
    else:
      # Realistic distinct filler functions so every 128-token prefill chunk has unique content
      lines += [
        f"DEFAULT_LIMIT_{i:02d} = {100 + i * 7}",
        f"def transform_record_{i:02d}(items: list[int], scale: int = {(i % 5) + 1}) -> dict[str, int]:",
        f"  \"\"\"Aggregate bucket metrics for pipeline stage {i:02d} using deterministic folding.\"\"\"",
        f"  acc = {i * 13 + 5}",
        "  for idx, val in enumerate(items):",
        f"    acc = (acc + val * scale + idx) % {997 + i * 11}",
        f"  return {{\"stage\": {i}, \"checksum\": acc, \"cap\": DEFAULT_LIMIT_{i:02d}}}",
        f"def format_banner_{i:02d}(tag: str) -> str:",
        f"  return f\"stage-{i:02d}:{{tag.lower().strip()}}:v{(i % 3) + 1}\"",
      ]
    parts.append("\n".join(lines))
  return "\n\n".join(parts)


def build_multichunk_log_archive(n_blocks: int, needles: dict[str, tuple[int, int]]) -> str:
  """Generate a deterministic technical log archive with planted CHECKPOINT lines at specified indices."""
  services = ("ingress", "router", "ledger", "cache", "planner", "worker", "indexer", "audit")
  regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1")
  planted: dict[int, tuple[str, int]] = {idx: (name, val) for name, (idx, val) in needles.items()}
  lines: list[str] = []
  for i in range(n_blocks):
    svc = services[i % len(services)]
    reg = regions[(i // len(services)) % len(regions)]
    h = (i * 2654435761) & 0xFFFFF
    if i in planted:
      name, val = planted[i]
      lines.append(f"2026-11-20T{(i // 60) % 24:02d}:{i % 60:02d}:00Z CHECKPOINT key={name} value={val} region={reg} sig={h:05x}")
    else:
      lines.append(
        f"2026-11-20T{(i // 60) % 24:02d}:{i % 60:02d}:{(i * 7) % 60:02d}Z INFO svc={svc} reg={reg} "
        f"req={h:05x} lat_ms={12 + (i * 17) % 83} queue={(i * 3) % 11} ok=true note=routine_heartbeat_cycle_{i:04d}"
      )
  return "\n".join(lines)


# --- Case definitions ----------------------------------------------------------------------------

@dataclasses.dataclass
class CaseOutcome:
  passed: bool
  detail: str
  requests: list[ChatResult]


@dataclasses.dataclass
class BenchCase:
  id: str
  category: str
  reasoning_effort: str
  uses_tools: bool
  profiles: tuple[str, ...]
  description: str
  runner: Callable[[OpenAIClient, float | None, str | None], CaseOutcome]


def _sys_msg() -> dict[str, str]:
  return {"role": "system", "content": SHARED_SYSTEM_PROMPT}


def _eff(default_eff: str, override_eff: str | None) -> str:
  if override_eff is not None and default_eff != "none": return override_eff
  return default_eff


def _case_rare_tokens(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Return ONLY a valid JSON object with these exact 4 keys and values (compute the integer for checksum):\n"
    '- key "λ_ξ9": string "0xDEADBEEF"\n'
    '- key "αβγ_7": string "∑→∞"\n'
    '- key "pattern": literal regex string ^[a-z0-9_]+(?:\\.[a-z0-9_]+)*$ (in JSON, escape the single backslash as \\\\.)\n'
    '- key "checksum": integer equal to 4096 + 1337\n'
    "Output only the JSON object."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=256, temperature=temp_override)
  expected = {"λ_ξ9": "0xDEADBEEF", "αβγ_7": "∑→∞", "pattern": r"^[a-z0-9_]+(?:\.[a-z0-9_]+)*$", "checksum": 5433}
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  if got == expected: return CaseOutcome(True, "exact match", [r])
  return CaseOutcome(False, f"got {got!r} != expected {expected!r}", [r])


def _case_exact_json(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Extract the incident summary from the log below as a JSON object with exact keys:\n"
    '  "incident_id" (string), "started_at" (ISO-8601 UTC string), "affected_hosts" (alphabetically sorted list of failing hostnames), '
    '"affected_count" (integer), "customer_impact" (boolean).\n\n'
    "Log:\n"
    "Incident INC-4829 opened at 2026-11-18T14:22:09Z (severity sev2).\n"
    "Health probe results:\n"
    "- db-east-2: FAIL (replication lag 48s)\n"
    "- worker-us-4: OK (healthy)\n"
    "- api-west-1: FAIL (502 upstream timeout)\n"
    "- cache-eu-3: FAIL (connection refused)\n"
    "Checkout requests experienced elevated 5xx errors affecting external customers.\n"
    "Output ONLY the JSON object."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=256, temperature=temp_override)
  expected = {
    "incident_id": "INC-4829",
    "started_at": "2026-11-18T14:22:09Z",
    "affected_hosts": ["api-west-1", "cache-eu-3", "db-east-2"],
    "affected_count": 3,
    "customer_impact": True,
  }
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  if got == expected: return CaseOutcome(True, "exact match", [r])
  return CaseOutcome(False, f"got {got!r}", [r])


def _case_prefix_isolation(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  r1 = client.chat(
    [_sys_msg(), {"role": "user", "content": "Session A. The secret token for this turn is COBALT-7741. Reply with ONLY that exact token."}],
    reasoning_effort="none", max_tokens=32, temperature=temp_override,
  )
  r2 = client.chat(
    [_sys_msg(), {"role": "user", "content": "Session B. The secret token for this turn is AMBER-3192. Reply with ONLY that exact token."}],
    reasoning_effort="none", max_tokens=32, temperature=temp_override,
  )
  ok1 = "COBALT-7741" in r1.content and "AMBER-3192" not in r1.content
  ok2 = "AMBER-3192" in r2.content and "COBALT-7741" not in r2.content
  if ok1 and ok2: return CaseOutcome(True, "isolated", [r1, r2])
  return CaseOutcome(False, f"r1={r1.content.strip()!r}, r2={r2.content.strip()!r}", [r1, r2])


def _case_code_interval_merge(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Fix all bugs in this Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`:\n"
    "```python\n"
    "def merge_intervals(intervals):\n"
    "  out = [intervals[0]]\n"
    "  for s, e in intervals[1:]:\n"
    "    if s < out[-1][1]:\n"
    "      out[-1][1] = e\n"
    "    else:\n"
    "      out.append([s, e])\n"
    "  return out\n"
    "```\n"
    "Requirements: handle empty input, handle unsorted input without mutating the caller's list or inner lists, "
    "merge overlapping OR touching intervals (e.g. [1,3] and [3,5] -> [1,5]), and handle nested intervals (e.g. [1,10] and [2,5] -> [1,10]).\n"
    "Return the fixed function inside a ```python block."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=512, temperature=temp_override)
  tests = (
    "assert merge_intervals([]) == []\n"
    "assert merge_intervals([[5, 7]]) == [[5, 7]]\n"
    "inp = [[8, 10], [1, 3], [3, 6], [2, 4]]\n"
    "snap = [x[:] for x in inp]\n"
    "assert merge_intervals(inp) == [[1, 6], [8, 10]]\n"
    "assert inp == snap, 'input was mutated'\n"
    "assert merge_intervals([[1, 10], [2, 5], [3, 4]]) == [[1, 10]]\n"
    "assert merge_intervals([[-5, -2], [-2, 0], [1, 2]]) == [[-5, 0], [1, 2]]\n"
  )
  ok, detail = run_python_tests(extract_python(r.content), tests)
  return CaseOutcome(ok, detail, [r])


def _case_code_lru(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Implement `class LRUCache` in Python 3 using only the standard library:\n"
    "- `__init__(self, capacity: int)` (assume capacity >= 1)\n"
    "- `get(self, key: int) -> int`: return value if present (marking key most-recently-used), else `-1`\n"
    "- `put(self, key: int, value: int) -> None`: insert or update key (marking most-recently-used); "
    "if inserting exceeds capacity, evict the least-recently-used key.\n"
    "Return the implementation inside a ```python block."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=512, temperature=temp_override)
  tests = (
    "c = LRUCache(2)\n"
    "assert c.get(1) == -1\n"
    "c.put(1, 10); c.put(2, 20)\n"
    "assert c.get(1) == 10\n"
    "c.put(3, 30)\n"
    "assert c.get(2) == -1 and c.get(1) == 10 and c.get(3) == 30\n"
    "c.put(1, 100)\n"
    "c.put(4, 40)\n"
    "assert c.get(3) == -1 and c.get(1) == 100 and c.get(4) == 40\n"
    "c1 = LRUCache(1)\n"
    "c1.put(7, 70); c1.put(8, 80)\n"
    "assert c1.get(7) == -1 and c1.get(8) == 80\n"
  )
  ok, detail = run_python_tests(extract_python(r.content), tests)
  return CaseOutcome(ok, detail, [r])


def _case_code_csv_parser(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Fix this Python function `split_csv_line(line: str) -> list[str]` WITHOUT importing the `csv` module:\n"
    "```python\n"
    "def split_csv_line(line: str) -> list[str]:\n"
    "  fields, cur, in_q = [], [], False\n"
    "  for ch in line:\n"
    "    if ch == '\"': in_q = not in_q\n"
    "    elif ch == ',' and not in_q:\n"
    "      fields.append(''.join(cur)); cur = []\n"
    "    else: cur.append(ch)\n"
    "  if cur: fields.append(''.join(cur))\n"
    "  return fields\n"
    "```\n"
    "Requirements:\n"
    "1. Inside a quoted field, `\"\"` represents a single literal `\"` character.\n"
    "2. Preserve trailing empty fields (e.g. `'a,b,'` -> `['a', 'b', '']`, `'\"\"'` -> `['']`, `''` -> `[]`).\n"
    "3. Do not import `csv`. Return the fixed function inside a ```python block."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=512, temperature=temp_override)
  tests = (
    "assert split_csv_line('') == []\n"
    "assert split_csv_line('a,b,c') == ['a', 'b', 'c']\n"
    "assert split_csv_line('\"a,b\",c') == ['a,b', 'c']\n"
    "assert split_csv_line('\"he said \"\"hi\"\"\",x') == ['he said \"hi\"', 'x']\n"
    "assert split_csv_line('a,b,') == ['a', 'b', '']\n"
    "assert split_csv_line('\"\"') == ['']\n"
    "assert split_csv_line('\"a\"\"b\"\"c\",d') == ['a\"b\"c', 'd']\n"
  )
  ok, detail = run_python_tests(extract_python(r.content), tests, forbid_imports=("csv",))
  return CaseOutcome(ok, detail, [r])


def _case_multichunk_code_audit(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  codebase = build_multichunk_codebase(24)
  prompt = (
    f"{codebase}\n\n"
    "Using the modules above, find BASE_PORT, PORT_OFFSET (and the exact name of the function that defines PORT_OFFSET), "
    "and RETRY_MULTIPLIER. Compute `result = (BASE_PORT + PORT_OFFSET) * RETRY_MULTIPLIER`.\n"
    'Return ONLY a JSON object: {"function_name": "...", "result": <int>}.'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=128, temperature=temp_override)
  expected = {"function_name": "compute_shard_route", "result": 25371}
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  if got == expected: return CaseOutcome(True, f"exact match (prompt={r.prompt_tokens} tok)", [r])
  return CaseOutcome(False, f"got {got!r} != {expected!r} (prompt={r.prompt_tokens} tok)", [r])


def _case_multichunk_needles(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  needles = {"alpha": (18, 142), "beta": (63, 289), "gamma": (117, 517), "delta": (162, 304)}
  archive = build_multichunk_log_archive(180, needles)
  prompt = (
    f"{archive}\n\n"
    "Find the four CHECKPOINT lines in the log archive above for keys alpha, beta, gamma, and delta. "
    "Return ONLY a JSON object with integer values for keys "
    '"alpha", "beta", "gamma", "delta", and "checksum" (the exact sum of all four integers).'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=128, temperature=temp_override)
  expected = {"alpha": 142, "beta": 289, "gamma": 517, "delta": 304, "checksum": 1252}
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  if got == expected: return CaseOutcome(True, f"exact match (prompt={r.prompt_tokens} tok)", [r])
  return CaseOutcome(False, f"got {got!r} (prompt={r.prompt_tokens} tok)", [r])


def _case_longctx_18k(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  needles = {"north": (32, 213), "center": (160, 487), "south": (288, 319)}
  archive = build_multichunk_log_archive(320, needles)
  prompt = (
    f"{archive}\n\n"
    "Find the three CHECKPOINT lines for keys north, center, and south. "
    'Return ONLY a JSON object: {"north": <int>, "center": <int>, "south": <int>, "sum": <int>}.'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=128, temperature=temp_override)
  expected = {"north": 213, "center": 487, "south": 319, "sum": 1019}
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  k_note = f", avg_k={r.spec['drafted'] / r.spec['iters']:.2f}" if r.spec and r.spec.get("iters") else ""
  if got == expected: return CaseOutcome(True, f"exact match (prompt={r.prompt_tokens} tok{k_note})", [r])
  return CaseOutcome(False, f"got {got!r} (prompt={r.prompt_tokens} tok{k_note})", [r])


def _case_longctx_68k(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  # ~69k tokens crosses SPEC_SHORT_CONTEXT=65536 (SPEC_TOKENS_SHORT=3 -> SPEC_TOKENS=2)
  needles = {"early": (58, 175), "middle": (575, 640), "late": (1092, 285)}
  archive = build_multichunk_log_archive(1150, needles)
  prompt = (
    f"{archive}\n\n"
    "Find the three CHECKPOINT lines for keys early, middle, and late. "
    'Return ONLY a JSON object: {"early": <int>, "middle": <int>, "late": <int>, "sum": <int>}.'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=128, temperature=temp_override)
  expected = {"early": 175, "middle": 640, "late": 285, "sum": 1100}
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  k_note = f", avg_k={r.spec['drafted'] / r.spec['iters']:.2f}" if r.spec and r.spec.get("iters") else ""
  if got == expected: return CaseOutcome(True, f"exact match (prompt={r.prompt_tokens} tok{k_note})", [r])
  return CaseOutcome(False, f"got {got!r} (prompt={r.prompt_tokens} tok{k_note})", [r])


def _case_rng_liveness(client: OpenAIClient, _: float | None, __: str | None) -> CaseOutcome:
  prompt = "Invent one random 4-word surreal passphrase using unusual adjectives and nouns. Reply with ONLY the 4 words."
  reqs: list[ChatResult] = []
  outs: list[str] = []
  first_words: set[str] = set()
  for _ in range(4):
    r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", max_tokens=32, temperature=1.5)
    reqs.append(r)
    norm = " ".join(r.content.strip().lower().split())
    outs.append(norm)
    if norm: first_words.add(norm.split()[0])
  distinct = len(set(outs))
  # Require distinct full outputs only (Qwen's strong prior on a single opening word like 'velvet' made first_words>=2
  # false-fail ~24% of the time even with 20/20 distinct outputs); first_words stays in detail for diagnostics.
  ok = distinct >= 3
  return CaseOutcome(ok, f"distinct={distinct}/4, first_words={len(first_words)}/4", reqs)


def _case_tool_typed_args(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = (
    "Query metrics for service 'checkout-api' over the last 45 minutes with percentiles enabled, "
    "filtered to tags 'p99' and 'errors'. Call the appropriate tool now."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", tools=TOOLS,
                  max_tokens=256, temperature=temp_override)
  if len(r.tool_calls) != 1:
    return CaseOutcome(False, f"expected 1 tool call, got {len(r.tool_calls)} (finish={r.finish_reason})", [r])
  name, args = parse_tool_args(r.tool_calls[0])
  ok = (
    r.finish_reason == "tool_calls"
    and name == "query_metrics"
    and isinstance(args, dict)
    and args.get("service") == "checkout-api"
    and args.get("window_minutes") == 45 and not isinstance(args.get("window_minutes"), bool)
    and args.get("include_percentiles") is True
    and isinstance(args.get("tags"), list) and set(args["tags"]) == {"p99", "errors"}
  )
  return CaseOutcome(ok, f"call={name}({args!r})" if not ok else "exact schema match", [r])


def _case_tool_multi_turn(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  messages: list[dict[str, Any]] = [
    _sys_msg(),
    {"role": "user", "content": "Read /etc/app/limits.toml and return the exact integer value of max_retries * timeout_ms."},
  ]
  r1 = client.chat(messages, reasoning_effort="none", tools=TOOLS, max_tokens=256, temperature=temp_override)
  if len(r1.tool_calls) != 1:
    return CaseOutcome(False, f"turn1 expected 1 tool call, got {len(r1.tool_calls)}", [r1])
  tc = r1.tool_calls[0]
  name, args = parse_tool_args(tc)
  if name != "read_config" or not isinstance(args, dict) or args.get("path") != "/etc/app/limits.toml":
    return CaseOutcome(False, f"turn1 wrong call: {name}({args!r})", [r1])
  messages.append({"role": "assistant", "content": r1.content or "", "tool_calls": r1.tool_calls})
  messages.append({"role": "tool", "tool_call_id": tc.get("id", "call_1"), "name": "read_config",
                   "content": 'max_retries = 7\ntimeout_ms = 2400\nregion = "us-east"\n'})
  r2 = client.chat(messages, reasoning_effort="none", tools=TOOLS, max_tokens=256, temperature=temp_override)
  if r2.tool_calls: return CaseOutcome(False, f"turn2 unexpected tool_calls: {len(r2.tool_calls)}", [r1, r2])
  val = extract_last_int(r2.content)
  ok = r2.finish_reason == "stop" and (val == 16800 or "16800" in r2.content or "16,800" in r2.content)
  return CaseOutcome(ok, "2-turn loop exact (16800)" if ok else f"turn2 content={r2.content.strip()[:120]!r}", [r1, r2])


def _case_tool_restraint(client: OpenAIClient, temp_override: float | None, _: str | None) -> CaseOutcome:
  prompt = "What is 17 * 23? Reply with ONLY the integer. Do not call any tool."
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort="none", tools=TOOLS,
                  max_tokens=64, temperature=temp_override)
  ok = (not r.tool_calls) and r.finish_reason == "stop" and extract_last_int(r.content) == 391
  return CaseOutcome(ok, "restraint ok (391)" if ok else f"tools={len(r.tool_calls)} content={r.content.strip()!r}", [r])


def _case_logic_knights(client: OpenAIClient, temp_override: float | None, eff_override: str | None) -> CaseOutcome:
  prompt = (
    "Three engineers—Ada, Ben, and Cara—each either always tell the truth (Knight) or always lie (Knave).\n"
    "- Ada says: 'Ben and Cara are both Knaves.'\n"
    "- Ben says: 'Ada is a Knight.'\n"
    "- Cara says: 'Exactly one of us is a Knight.'\n"
    'Determine each role and return ONLY a JSON object with keys "Ada", "Ben", "Cara" and values "Knight" or "Knave".'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort=_eff("low", eff_override),
                  max_tokens=1536, temperature=temp_override)
  expected = {"Ada": "Knave", "Ben": "Knave", "Cara": "Knight"}
  if not r.reasoning.strip(): return CaseOutcome(False, "empty reasoning_content under thinking mode", [r])
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, f"{e} (finish={r.finish_reason})", [r])
  if got == expected: return CaseOutcome(True, "exact match with reasoning", [r])
  return CaseOutcome(False, f"got {got!r}", [r])


def _case_math_word(client: OpenAIClient, temp_override: float | None, eff_override: str | None) -> CaseOutcome:
  prompt = (
    "How many integers from 1 to 1000 (inclusive) are divisible by 3 or 5, but NOT divisible by 7? "
    "Think carefully, and put ONLY the final integer in your final answer."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort=_eff("low", eff_override),
                  max_tokens=1536, temperature=temp_override)
  if not r.reasoning.strip(): return CaseOutcome(False, "empty reasoning_content", [r])
  val = extract_last_int(r.content)
  ok = val == 401
  return CaseOutcome(ok, "exact (401)" if ok else f"got {val!r} from {r.content.strip()[:120]!r}", [r])


def _case_code_thinking_dp(client: OpenAIClient, temp_override: float | None, eff_override: str | None) -> CaseOutcome:
  prompt = (
    "Write a Python function `min_coins_combo(coins: list[int], target: int) -> list[int] | None` that returns a "
    "sorted list of coins (each coin denomination may be used any number of times) summing to `target` with the "
    "minimum possible number of coins, or `None` if `target` cannot be formed. Assume `coins` contains positive integers "
    "and `target >= 0` (`target == 0` returns `[]`). Return the function inside a ```python block."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort=_eff("low", eff_override),
                  max_tokens=1536, temperature=temp_override)
  tests = (
    "def check(coins, target, exp_len):\n"
    "  res = min_coins_combo(coins, target)\n"
    "  if exp_len is None:\n"
    "    assert res is None, f'expected None for {coins},{target}, got {res}'\n"
    "  else:\n"
    "    assert isinstance(res, list) and res == sorted(res), f'not sorted list: {res}'\n"
    "    assert sum(res) == target and len(res) == exp_len, f'bad combo {res} for {coins},{target}'\n"
    "    assert all(c in coins for c in res), f'invalid coin in {res}'\n"
    "check([1, 3, 4], 6, 2)\n"
    "check([2, 5, 10], 3, None)\n"
    "check([1, 5, 10, 25], 0, 0)\n"
    "check([3, 7], 11, None)\n"
    "check([1, 4, 6], 8, 2)\n"
    "check([2, 3, 7], 14, 2)\n"
    "check([4, 5, 9], 13, 2)\n"
  )
  ok, detail = run_python_tests(extract_python(r.content), tests)
  return CaseOutcome(ok, detail, [r])


def _case_thinking_no_false_loop(client: OpenAIClient, temp_override: float | None, eff_override: str | None) -> CaseOutcome:
  prompt = (
    "Audit these 6 deployment steps and check whether each step explicitly specifies a rollback command:\n"
    "Step 1: Apply schema migration v14. Rollback: run migrate --down v13.\n"
    "Step 2: Rotate ingress TLS certificates via certbot renew.\n"
    "Step 3: Deploy api-server v2.8.1. Rollback: kubectl rollout undo deploy/api-server.\n"
    "Step 4: Update rate-limit configmap. Rollback: restore configmap-v27.yaml.\n"
    "Step 5: Purge stale CDN edge cache entries for /static/*.\n"
    "Step 6: Enable feature flag checkout_v3. Rollback: set checkout_v3=false.\n\n"
    'Return ONLY a JSON array of 6 objects in order: [{"step": 1, "status": "ok"|"missing"}, ...].'
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort=_eff("low", eff_override),
                  max_tokens=1536, temperature=temp_override)
  if THINK_CLOSE_MARKER in r.reasoning or LOOP_NUDGE_MARKER in r.reasoning:
    return CaseOutcome(False, "loop breaker or think budget falsely triggered", [r])
  expected = [
    {"step": 1, "status": "ok"},
    {"step": 2, "status": "missing"},
    {"step": 3, "status": "ok"},
    {"step": 4, "status": "ok"},
    {"step": 5, "status": "missing"},
    {"step": 6, "status": "ok"},
  ]
  try:
    got = extract_json(r.content)
  except ValueError as e:
    return CaseOutcome(False, str(e), [r])
  if got == expected: return CaseOutcome(True, "exact match, no false loop break", [r])
  return CaseOutcome(False, f"got {got!r}", [r])


def _case_tool_with_thinking(client: OpenAIClient, temp_override: float | None, eff_override: str | None) -> CaseOutcome:
  prompt = (
    "Our SLO maximum allowed error rate is 0.50%.\n"
    "- Service 'auth-edge' had 12 errors out of 4,000 requests.\n"
    "- Service 'payments-worker' had 27 errors out of 3,000 requests.\n"
    "Determine which service breached the SLO and page on-call with severity 'sev2' for ONLY that service."
  )
  r = client.chat([_sys_msg(), {"role": "user", "content": prompt}], reasoning_effort=_eff("low", eff_override),
                  tools=TOOLS, max_tokens=1536, temperature=temp_override)
  if len(r.tool_calls) != 1:
    return CaseOutcome(False, f"expected 1 tool call, got {len(r.tool_calls)} (finish={r.finish_reason})", [r])
  name, args = parse_tool_args(r.tool_calls[0])
  ok = (
    r.finish_reason == "tool_calls"
    and name == "alert_oncall"
    and isinstance(args, dict)
    and args.get("service") == "payments-worker"
    and args.get("severity") == "sev2"
  )
  return CaseOutcome(ok, "thinking + tool call ok" if ok else f"call={name}({args!r})", [r])


# Ordered by (reasoning_effort, uses_tools) so serve.py reuses pinned prefix snapshots cleanly.
ALL_CASES: list[BenchCase] = [
  # Group A: reasoning_effort="none", tools=None
  BenchCase("rare_tokens_verbatim", "draft_vocab_edge", "none", False, ("fast", "standard", "full"),
            "Unicode/regex/hex tokens off the 32k MTP draft vocab", _case_rare_tokens),
  BenchCase("exact_structured_json", "draft_vocab_edge", "none", False, ("standard", "full"),
            "Strict JSON schema extraction from noisy incident log", _case_exact_json),
  BenchCase("prefix_cache_isolation", "state_isolation", "none", False, ("fast", "standard", "full"),
            "Shared-prefix state-cache reuse with zero cross-request bleed", _case_prefix_isolation),
  BenchCase("code_fix_interval_merge", "coding", "none", False, ("fast", "standard", "full"),
            "Fix interval merge bugs (unsorted, touching, non-mutation)", _case_code_interval_merge),
  BenchCase("code_implement_lru", "coding", "none", False, ("standard", "full"),
            "Implement stdlib LRUCache verified by unit tests", _case_code_lru),
  BenchCase("code_fix_parser_bug", "coding", "none", False, ("standard", "full"),
            "Fix quoted CSV parser (escaped quotes, trailing empty, no csv import)", _case_code_csv_parser),
  BenchCase("multichunk_code_audit", "prefill_integrity", "none", False, ("fast", "standard", "full"),
            "~2.8k-tok (~22 chunks) multi-module code synthesis", _case_multichunk_code_audit),
  BenchCase("multichunk_needle_synthesis", "prefill_integrity", "none", False, ("standard", "full"),
            "~5.5k-tok (~43 chunks) 4-checkpoint needle synthesis", _case_multichunk_needles),
  BenchCase("longctx_18k_multihop", "prefill_integrity", "none", False, ("full",),
            "~18k-tok (~140 chunks) 3-checkpoint synthesis", _case_longctx_18k),
  BenchCase("longctx_spec_boundary", "prefill_integrity", "none", False, ("full",),
            "~68k-tok (~530 chunks) crossing SPEC_SHORT_CONTEXT=65536", _case_longctx_68k),
  BenchCase("rng_distinct_samples", "rng_liveness", "none", False, ("standard", "full"),
            "4x draws at temp=1.5 verifying RNG counter advances", _case_rng_liveness),
  # Group B: reasoning_effort="none", tools=TOOLS
  BenchCase("tool_typed_args", "tool_call", "none", True, ("fast", "standard", "full"),
            "Single tool call with string/int/bool/list schema adherence", _case_tool_typed_args),
  BenchCase("tool_select_and_multi_turn", "tool_call", "none", True, ("standard", "full"),
            "2-turn tool loop (read_config -> tool result -> arithmetic)", _case_tool_multi_turn),
  BenchCase("tool_restraint", "tool_call", "none", True, ("fast", "standard", "full"),
            "Answer directly without calling attached tools", _case_tool_restraint),
  # Group C: reasoning_effort="low", tools=None
  BenchCase("logic_knights_knaves", "reasoning", "low", False, ("fast", "standard", "full"),
            "3-person Knights/Knaves logic puzzle with thinking", _case_logic_knights),
  BenchCase("math_word_problem", "reasoning", "low", False, ("standard", "full"),
            "Inclusion-exclusion integer count (1..1000) with thinking", _case_math_word),
  BenchCase("code_thinking_dp", "coding", "low", False, ("standard", "full"),
            "Minimum coin combination DP verified on non-greedy traps", _case_code_thinking_dp),
  BenchCase("thinking_no_false_loop", "reasoning", "low", False, ("standard", "full"),
            "6-step checklist without false LoopDetector trigger", _case_thinking_no_false_loop),
  # Group D: reasoning_effort="low", tools=TOOLS
  BenchCase("tool_with_thinking", "tool_call", "low", True, ("fast", "standard", "full"),
            "SLO breach calculation in thinking followed by alert_oncall tool", _case_tool_with_thinking),
]


# --- Status check, execution, reporting & comparison ---------------------------------------------

def check_status_file(path: pathlib.Path) -> tuple[bool, str]:
  if not path.exists(): return True, "status file absent"
  text = path.read_text(encoding="utf-8", errors="ignore")
  for line in text.splitlines():
    if "Server on :8081:" in line and "DOWN" in line.upper():
      return False, line.strip()
  return True, "UP"


def select_cases(profile: str, categories: list[str] | None = None, case_ids: list[str] | None = None) -> list[BenchCase]:
  cases = [c for c in ALL_CASES if profile in c.profiles]
  if categories:
    cat_set = {x.strip() for x in categories if x.strip()}
    cases = [c for c in cases if c.category in cat_set]
  if case_ids:
    id_set = {x.strip() for x in case_ids if x.strip()}
    cases = [c for c in cases if c.id in id_set]
  return cases


def run_suite(client: OpenAIClient, cases: list[BenchCase], *, trials: int = 3, temperature: float | None = None,
              reasoning_effort: str | None = None, profile: str = "standard", tag: str = "",
              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
  t_suite0 = time.perf_counter()
  overall_spec = SpecAggregator()
  cat_spec: dict[str, SpecAggregator] = {}
  mode_spec: dict[str, SpecAggregator] = {"thinking_off": SpecAggregator(), "thinking_on": SpecAggregator()}
  case_reports: list[dict[str, Any]] = []
  total_prompt_toks = 0
  total_comp_toks = 0
  total_reqs = 0

  for case in cases:
    # rng_liveness already executes 4 draws internally; run once unless trials > 3 explicitly requested
    n_trials = 1 if case.category == "rng_liveness" else trials
    c_spec = SpecAggregator()
    if case.category not in cat_spec: cat_spec[case.category] = SpecAggregator()
    mode_key = "thinking_off" if case.reasoning_effort == "none" else "thinking_on"
    trial_records: list[dict[str, Any]] = []
    passed_n = 0

    for t_idx in range(n_trials):
      try:
        outcome = case.runner(client, temperature, reasoning_effort)
      except Exception as e:
        outcome = CaseOutcome(False, f"exception: {type(e).__name__}: {e}", [])
      if outcome.passed: passed_n += 1
      t_wall = sum(r.wall_s for r in outcome.requests)
      t_ptok = sum(r.prompt_tokens for r in outcome.requests)
      t_ctok = sum(r.completion_tokens for r in outcome.requests)
      total_prompt_toks += t_ptok
      total_comp_toks += t_ctok
      total_reqs += len(outcome.requests)
      t_spec_agg = SpecAggregator()
      for r in outcome.requests:
        if r.spec:
          overall_spec.add(r.spec)
          cat_spec[case.category].add(r.spec)
          mode_spec[mode_key].add(r.spec)
          c_spec.add(r.spec)
          t_spec_agg.add(r.spec)
      trial_records.append({
        "trial": t_idx + 1,
        "passed": outcome.passed,
        "detail": outcome.detail,
        "wall_s": round(t_wall, 3),
        "prompt_tokens": t_ptok,
        "completion_tokens": t_ctok,
        "tok_s": round(t_ctok / t_wall, 1) if t_wall > 0 and t_ctok > 0 else 0.0,
        "spec": t_spec_agg.summary(),
      })
      if progress:
        mark = "PASS" if outcome.passed else "FAIL"
        progress(f"[{mark}] {case.category}/{case.id} trial {t_idx + 1}/{n_trials} "
                 f"({t_wall:.1f}s, {t_ptok}+{t_ctok} tok): {outcome.detail}")

    case_reports.append({
      "id": case.id,
      "category": case.category,
      "reasoning_effort": _eff(case.reasoning_effort, reasoning_effort),
      "uses_tools": case.uses_tools,
      "description": case.description,
      "trials": n_trials,
      "passed": passed_n,
      "pass_rate": round(passed_n / n_trials, 4) if n_trials > 0 else 0.0,
      "mean_wall_s": round(statistics.mean(tr["wall_s"] for tr in trial_records), 3),
      "spec": c_spec.summary(),
      "trial_records": trial_records,
    })

  by_category: dict[str, dict[str, Any]] = {}
  for cat in sorted({c["category"] for c in case_reports}):
    items = [c for c in case_reports if c["category"] == cat]
    c_passed = sum(c["passed"] for c in items)
    c_trials = sum(c["trials"] for c in items)
    by_category[cat] = {
      "cases": len(items),
      "passed_trials": c_passed,
      "total_trials": c_trials,
      "pass_rate": round(c_passed / c_trials, 4) if c_trials > 0 else 0.0,
      "spec": cat_spec[cat].summary(),
    }

  total_passed = sum(c["passed"] for c in case_reports)
  total_trials = sum(c["trials"] for c in case_reports)
  wall_total = round(time.perf_counter() - t_suite0, 2)
  return {
    "schema_version": 1,
    "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "tag": tag,
    "base_url": client.base_url,
    "model": client.model,
    "profile": profile,
    "trials": trials,
    "temperature_override": temperature,
    "reasoning_effort_override": reasoning_effort,
    "summary": {
      "cases": len(case_reports),
      "passed_trials": total_passed,
      "total_trials": total_trials,
      "pass_rate": round(total_passed / total_trials, 4) if total_trials > 0 else 0.0,
      "cases_all_pass": sum(1 for c in case_reports if c["passed"] == c["trials"]),
      "total_requests": total_reqs,
      "total_prompt_tokens": total_prompt_toks,
      "total_completion_tokens": total_comp_toks,
      "wall_s": wall_total,
      "spec": overall_spec.summary(),
      "spec_by_mode": {k: v for k, agg in mode_spec.items() if (v := agg.summary()) is not None},
    },
    "by_category": by_category,
    "cases": case_reports,
  }


def compare_reports(baseline: dict[str, Any], current: dict[str, Any], max_drop: float = 0.15, min_trial_drop: int = 2) -> dict[str, Any]:
  b_sum, c_sum = baseline["summary"], current["summary"]
  overall_delta = round(c_sum["pass_rate"] - b_sum["pass_rate"], 4)
  cat_deltas: dict[str, dict[str, Any]] = {}
  for cat in sorted(set(baseline.get("by_category", {})) | set(current.get("by_category", {}))):
    b_rate = baseline.get("by_category", {}).get(cat, {}).get("pass_rate")
    c_rate = current.get("by_category", {}).get(cat, {}).get("pass_rate")
    delta = round(c_rate - b_rate, 4) if b_rate is not None and c_rate is not None else None
    cat_deltas[cat] = {"baseline": b_rate, "current": c_rate, "delta": delta}
  b_cases = {c["id"]: c for c in baseline.get("cases", [])}
  c_cases = {c["id"]: c for c in current.get("cases", [])}
  regressions: list[dict[str, Any]] = []
  improvements: list[dict[str, Any]] = []
  for cid in sorted(set(b_cases) & set(c_cases)):
    bc, cc = b_cases[cid], c_cases[cid]
    d = round(cc["pass_rate"] - bc["pass_rate"], 4)
    has_counts = all(k in x for x in (bc, cc) for k in ("passed", "trials")) and min(bc["trials"], cc["trials"]) >= 2
    if d <= -max_drop and (not has_counts or (bc["passed"] - cc["passed"]) >= min_trial_drop):
      regressions.append({"id": cid, "baseline": bc["pass_rate"], "current": cc["pass_rate"], "delta": d})
    elif d >= max_drop and (not has_counts or (cc["passed"] - bc["passed"]) >= min_trial_drop):
      improvements.append({"id": cid, "baseline": bc["pass_rate"], "current": cc["pass_rate"], "delta": d})
  spec_delta = None
  b_spec, c_spec = b_sum.get("spec"), c_sum.get("spec")
  if isinstance(b_spec, dict) and isinstance(c_spec, dict):
    spec_delta = {
      "baseline_tok_per_iter": b_spec.get("tokens_per_iter"),
      "current_tok_per_iter": c_spec.get("tokens_per_iter"),
      "delta_tok_per_iter": round(c_spec["tokens_per_iter"] - b_spec["tokens_per_iter"], 4),
    }
  return {
    "baseline_tag": baseline.get("tag") or baseline.get("timestamp"),
    "current_tag": current.get("tag") or current.get("timestamp"),
    "overall_baseline": b_sum["pass_rate"],
    "overall_current": c_sum["pass_rate"],
    "overall_delta": overall_delta,
    "category_deltas": cat_deltas,
    "regressions": regressions,
    "improvements": improvements,
    "spec_delta": spec_delta,
    "regression_detected": overall_delta <= -max_drop or bool(regressions),
  }


def format_markdown(report: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
  s = report["summary"]
  lines = [
    f"# Quality Baseline Report — {report['model']} ({report['profile']})",
    "",
    f"- **Timestamp:** {report['timestamp']}",
    f"- **Tag:** `{report['tag'] or 'untagged'}`",
    f"- **Endpoint:** `{report['base_url']}`",
    f"- **Overall pass rate:** **{s['passed_trials']}/{s['total_trials']} ({s['pass_rate'] * 100:.1f}%)** "
    f"({s['cases_all_pass']}/{s['cases']} cases 100% pass)",
    f"- **Runtime:** {s['wall_s']:.1f}s across {s['total_requests']} requests "
    f"({s['total_prompt_tokens']} prompt + {s['total_completion_tokens']} completion tokens)",
  ]
  if report.get("temperature_override") is not None:
    lines.append(f"- **Temperature override:** {report['temperature_override']}")
  if report.get("reasoning_effort_override") is not None:
    lines.append(f"- **Reasoning effort override:** {report['reasoning_effort_override']}")

  lines += ["", "## Category Summary", "", "| Category | Passed / Total | Pass Rate | Spec tok/iter | Draft Accept |", "|---|---:|---:|---:|---:|"]
  for cat, c in report["by_category"].items():
    sp = c.get("spec")
    tpi = f"{sp['tokens_per_iter']:.2f}" if isinstance(sp, dict) else "—"
    dar = f"{sp['draft_accept_rate'] * 100:.1f}%" if isinstance(sp, dict) else "—"
    lines.append(f"| `{cat}` | {c['passed_trials']}/{c['total_trials']} | {c['pass_rate'] * 100:.1f}% | {tpi} | {dar} |")

  spec = s.get("spec")
  if isinstance(spec, dict):
    lines += [
      "",
      "## Speculative Decoding Telemetry (`usage.spec`)",
      "",
      f"- **Overall:** {spec['tokens_per_iter']:.3f} tok/iter ({spec['accepted']}/{spec['drafted']} drafts = "
      f"{spec['draft_accept_rate'] * 100:.1f}%, avg k={spec['avg_k']:.2f}, iters={spec['iters']})",
      f"- **Accept length histogram:** `{spec['accept_len_hist']}`",
    ]
    if "slot_conditional" in spec:
      lines.append(f"- **Per-slot survival:** `{spec['slot_survival']}` | **conditional:** `{spec['slot_conditional']}`")
    by_mode = s.get("spec_by_mode") or {}
    if by_mode:
      lines += [
        "", "### By Mode", "",
        "| Mode | Iters | Avg k | Tok/iter | Draft Accept | Conditional Slot Accept |",
        "|---|---:|---:|---:|---:|---|",
      ]
      for m, ms in by_mode.items():
        lines.append(f"| `{m}` | {ms['iters']} | {ms['avg_k']:.2f} | {ms['tokens_per_iter']:.3f} | "
                     f"{ms['draft_accept_rate'] * 100:.1f}% | `{ms.get('slot_conditional', {})}` |")
    by_phase = spec.get("by_phase") or {}
    if by_phase:
      lines += [
        "", "### By StreamRouter Phase", "",
        "| Phase | Iters | Avg k | Tok/iter | Draft Accept | Conditional Slot Accept |",
        "|---|---:|---:|---:|---:|---|",
      ]
      for p, ps in by_phase.items():
        lines.append(f"| `{p}` | {ps['iters']} | {ps['avg_k']:.2f} | {ps['tokens_per_iter']:.3f} | "
                     f"{ps['draft_accept_rate'] * 100:.1f}% | `{ps.get('slot_conditional', {})}` |")

  lines += [
    "", "## Per-Case Details", "",
    "| Case | Category | Effort | Passed | Mean Wall | Spec tok/iter | Notes |",
    "|---|---|---|---:|---:|---:|---|",
  ]
  for c in report["cases"]:
    sp = c.get("spec")
    tpi = f"{sp['tokens_per_iter']:.2f}" if isinstance(sp, dict) else "—"
    fails = [f"t{tr['trial']}: {tr['detail']}" for tr in c["trial_records"] if not tr["passed"]]
    note = "; ".join(fails)[:140] if fails else c["trial_records"][0]["detail"][:80]
    lines.append(f"| `{c['id']}` | `{c['category']}` | {c['reasoning_effort']} | {c['passed']}/{c['trials']} | "
                 f"{c['mean_wall_s']:.1f}s | {tpi} | {note.replace('|', '/')} |")

  if diff is not None:
    lines += [
      "",
      "## Comparison vs Baseline",
      "",
      f"- **Baseline:** `{diff['baseline_tag']}` ({diff['overall_baseline'] * 100:.1f}%) -> "
      f"**Current:** `{diff['current_tag']}` ({diff['overall_current'] * 100:.1f}%, delta {diff['overall_delta'] * 100:+.1f} pp)",
      f"- **Regression detected:** `{diff['regression_detected']}`",
    ]
    if diff.get("spec_delta"):
      sd = diff["spec_delta"]
      lines.append(f"- **Spec tok/iter:** {sd['baseline_tok_per_iter']:.3f} -> {sd['current_tok_per_iter']:.3f} ({sd['delta_tok_per_iter']:+.3f})")
    if diff["regressions"]:
      lines.append(f"- **Regressed cases:** `{diff['regressions']}`")
    if diff["improvements"]:
      lines.append(f"- **Improved cases:** `{diff['improvements']}`")

  return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description="Standing HTTP quality/regression harness for tinygrad LLM server")
  p.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
  p.add_argument("--model", default="Qwen3.8-27B")
  p.add_argument("--profile", choices=("fast", "standard", "full"), default="standard")
  p.add_argument("--trials", type=int, default=None, help="Trials per case (default: 1 for fast, 3 for standard/full)")
  p.add_argument("--categories", default="", help="Comma-separated category filter")
  p.add_argument("--cases", default="", help="Comma-separated case id filter")
  p.add_argument("--temperature", type=float, default=None, help="Optional temperature override for A/B sweeps")
  p.add_argument("--reasoning-effort", default=None, help="Optional effort override for thinking cases")
  p.add_argument("--timeout", type=float, default=600.0)
  p.add_argument("--out-dir", default="", help="Directory to save JSON + Markdown reports")
  p.add_argument("--tag", default="", help="Label for this run")
  p.add_argument("--compare", default="", help="Baseline JSON report to compare against")
  p.add_argument("--max-drop", type=float, default=0.15, help="Max allowed pass-rate drop before flagging regression")
  p.add_argument("--status-file", default="/Users/artur/Documents/tinygrad-bench-data/coord/STATUS.md")
  p.add_argument("--no-check-status", action="store_true")
  p.add_argument("--list", action="store_true", help="List cases and exit")
  args = p.parse_args(argv)

  cases = select_cases(args.profile, args.categories.split(",") if args.categories else None,
                       args.cases.split(",") if args.cases else None)
  if args.list:
    for c in cases:
      print(f"{c.category:18s} {c.id:28s} effort={c.reasoning_effort:4s} tools={str(c.uses_tools):5s} -- {c.description}")
    print(f"Total: {len(cases)} cases in profile '{args.profile}'")
    return 0

  if not cases:
    print("error: no cases matched selection", file=sys.stderr)
    return 2

  if not args.no_check_status:
    up, msg = check_status_file(pathlib.Path(args.status_file))
    if not up:
      print(f"ABORT: STATUS.md indicates server is DOWN: {msg}", file=sys.stderr)
      return 3

  trials = args.trials if args.trials is not None else (1 if args.profile == "fast" else 3)
  client = OpenAIClient(args.base_url, args.model, timeout=args.timeout)
  try:
    models = client.list_models()
  except Exception as e:
    print(f"error: could not reach {args.base_url}/models: {e}", file=sys.stderr)
    return 1
  if models and args.model not in models:
    print(f"warning: requested model {args.model!r} not in /v1/models {models!r}", file=sys.stderr)

  report = run_suite(client, cases, trials=trials, temperature=args.temperature, reasoning_effort=args.reasoning_effort,
                     profile=args.profile, tag=args.tag, progress=lambda s: print(s, flush=True))

  diff = None
  if args.compare:
    baseline = json.loads(pathlib.Path(args.compare).read_text(encoding="utf-8"))
    diff = compare_reports(baseline, report, max_drop=args.max_drop)

  md = format_markdown(report, diff)
  print("\n" + md, flush=True)

  if args.out_dir:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"quality_{args.profile}_{args.tag}_{stamp}" if args.tag else f"quality_{args.profile}_{stamp}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved: {json_path}\nSaved: {md_path}", flush=True)

  if diff is not None and diff["regression_detected"]: return 4
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
