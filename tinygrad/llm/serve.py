from __future__ import annotations
import collections, hashlib, json, math, os, pathlib, queue, re, socket, socketserver, subprocess, threading, time, traceback, typing, uuid
from typing import TYPE_CHECKING
from tinygrad import Device, Tensor
from tinygrad.device import LRUAllocator
from tinygrad.helpers import ContextVar, DEBUG, colored, getenv, stderr_log
from tinygrad.llm.image import DEFAULT_MAX_PIXELS, MIN_PIXELS, hash_ids, image_hash, n_visual_tokens, preprocess, video_pairs
from tinygrad.llm.model import IndexedView, SPEC_ADAPTIVE_K, SPEC_LOOKUP_NGRAM, SPEC_LOOKUP_SHADOW, STATE_CACHE_DEVICE, VisionInput, \
  index_lookup_view, snapshot_matches, snapshot_nbytes, snapshot_nbytes_for
from tinygrad.viz.serve import TCPServerWithReuse, HTTPRequestHandler, filter_keys
if TYPE_CHECKING:
  import numpy as np
  from tinygrad.llm.cli import SimpleTokenizer
  from tinygrad.llm.model import Transformer
  from tinygrad.llm.vision import VisionEncoder

# T4.65: k for --mtp speculative decoding (LLMServer.spec_k's default) -- see cli.py's --mtp flag. T4.132: speculative_generate and
# warmup cap it at 3 (model.py spec_k_clamped: VERIFY's k+1 tokens must stay on the 4-token NV decode kernels).
SPEC_TOKENS = getenv("SPEC_TOKENS", 3)
# T4.143 (10-31): a second k for prompts shorter than SPEC_SHORT_CONTEXT tokens (SPEC_TOKENS_SHORT 0 = one k everywhere). The card, greedy,
# with the T4.142 32k draft head: k=3 vs k=2 is 82.9 vs 78.7 tok/s at 2k and 72.6 vs 66.8 at 20k, but 55.8 vs 59.8 at 131k (VERIFY(4)'s
# attention grows with the fill and fewer drafts get accepted there). Read per call, so tests can patch them; warmup captures max(k).
SPEC_TOKENS_SHORT, SPEC_SHORT_CONTEXT = getenv("SPEC_TOKENS_SHORT", 0), getenv("SPEC_SHORT_CONTEXT", 65536)
def spec_note(stats:dict, phase:str, drafted:int, accepted:int, kind:str|None=None) -> None:
  # T4.149: one speculative iteration into usage.spec -- totals, the accept-length histogram (slot j survived in every iteration with
  # accepted > j) and the same per output phase (the StreamRouter mode of the batch's first token: reasoning / content / tool)
  # T4.152: a prompt-lookup iteration (kind "lookup", or "wide") counts into <kind>_iters / _drafted / _accepted instead, no histogram
  if kind is not None:
    for d in (stats, stats.setdefault("by_phase", {}).setdefault(phase, {})):
      for key, v in (("iters", 1), ("drafted", drafted), ("accepted", accepted)): d[f"{kind}_{key}"] = d.get(f"{kind}_{key}", 0) + v
    stats["by_phase"] = stats.pop("by_phase")
    return
  for d in (stats, stats.setdefault("by_phase", {}).setdefault(phase, {})):
    d["iters"], d["drafted"], d["accepted"] = d.get("iters", 0) + 1, d.get("drafted", 0) + drafted, d.get("accepted", 0) + accepted
    h = d.setdefault("accept_len_hist", {})
    h[str(accepted)] = h.get(str(accepted), 0) + 1
  stats["by_phase"] = stats.pop("by_phase")  # keep it last

_SHADOW_MAX_TOOL_MSGS = 32
_SHADOW_MAX_VIEW_CHARS = 131072
_SHADOW_MAX_CHARS = 524288
_SHADOW_FALLBACK_CHARS = 32768
_SHADOW_CACHE_MAX_BYTES = 32 * 1024 * 1024
_SHADOW_CACHE_MAX_ENTRIES = 64
_GUTTER_RE = re.compile(r"(?m)^\d+\|")

class _ShadowViewCache:
  """AG.14b: byte- and count-bounded LRU of pre-tokenized, pre-indexed shadow views (IndexedView = (ids, ends)).
  Lives on LLMServer; Handler.run_model runs strictly on one thread (serialized single-flight worker or main thread),
  so no locking is needed. Keyed by (ngram, len(text), sha256(text)) so repeated turns in a multi-turn session reuse
  cached views in O(1) without re-encoding or rebuilding n-gram dicts."""
  def __init__(self, max_bytes:int=_SHADOW_CACHE_MAX_BYTES, max_entries:int=_SHADOW_CACHE_MAX_ENTRIES):
    self.max_bytes, self.max_entries, self.nbytes = max_bytes, max_entries, 0
    self._entries: collections.OrderedDict[tuple[int, int, bytes], tuple[IndexedView, int]] = collections.OrderedDict()

  @staticmethod
  def _est_bytes(view:IndexedView) -> int:
    # CPython 64-bit estimate: ~16 B/token in ids list + ~144 B per (ngram tuple + dict slot) entry in ends
    return len(view[0]) * 16 + len(view[1]) * 144

  def get_or_build(self, text:str, tok:SimpleTokenizer, ngram:int) -> IndexedView:
    key = (ngram, len(text), hashlib.sha256(text.encode("utf-8", errors="replace")).digest())
    if (hit := self._entries.get(key)) is not None:
      self._entries.move_to_end(key)
      return hit[0]
    view = index_lookup_view(tok.encode(text), ngram)
    nb = self._est_bytes(view)
    if nb <= self.max_bytes and self.max_entries > 0:
      while self._entries and (self.nbytes + nb > self.max_bytes or len(self._entries) >= self.max_entries):
        _, (_, old_nb) = self._entries.popitem(last=False)
        self.nbytes -= old_nb
      self._entries[key] = (view, nb)
      self.nbytes += nb
    return view

def _has_gutter(s:str) -> bool:
  it = _GUTTER_RE.finditer(s)
  return next(it, None) is not None and next(it, None) is not None

def _extract_json_strings(obj:typing.Any, out:list[str]) -> None:
  if isinstance(obj, str):
    if len(obj) >= 64 and "\n" in obj: out.append(obj)
  elif isinstance(obj, dict):
    for v in obj.values(): _extract_json_strings(v, out)
  elif isinstance(obj, list):
    for v in obj: _extract_json_strings(v, out)

def _extract_shadow_texts(messages:list[dict]) -> tuple[list[str], list[str]]:
  """AG.14/AG.14b: extract (priority_texts, fallback_texts) for SPEC_LOOKUP_SHADOW.
  Priority views: normalized (JSON-unescaped, N|-gutter-stripped) multi-line strings from the last <=32 non-trivial tool
  messages (<=128 KB tail per view, <=512 KB total), returned oldest-first so LookupIndex searches newest-first.
  Fallback views: when no priority view was extracted and 'json' appears in the last 4 messages, a JSON-escaped view of
  the most recent multi-line user message (<=32 KB), consulted by LookupIndex only on raw prompt misses."""
  p_rev: list[str] = []
  budget, seen_tools = _SHADOW_MAX_CHARS, 0
  for m in reversed(messages):
    if m.get("role") != "tool": continue
    content = m.get("content")
    if not isinstance(content, str) or len(content) < 64: continue
    seen_tools += 1
    if seen_tools > _SHADOW_MAX_TOOL_MSGS or budget < 64: break
    s = content.strip()
    msg_texts: list[str] = []
    if s and s[0] in '{["':
      try: parsed = json.loads(s)
      except json.JSONDecodeError: parsed = None
      if parsed is not None:
        strs: list[str] = []
        _extract_json_strings(parsed, strs)
        for text in strs:
          if _has_gutter(text): text = _GUTTER_RE.sub("", text)
          msg_texts.append(text)
    if not msg_texts and "\n" in content and _has_gutter(content):
      msg_texts.append(_GUTTER_RE.sub("", content))
    for text in reversed(msg_texts):
      if budget < 64: break
      if len(text) > _SHADOW_MAX_VIEW_CHARS: text = text[-_SHADOW_MAX_VIEW_CHARS:]
      if len(text) > budget: text = text[-budget:]
      if len(text) >= 64 and "\n" in text:
        p_rev.append(text)
        budget -= len(text)
  p_texts = list(reversed(p_rev))
  f_texts: list[str] = []
  if not p_texts and any(isinstance(c := m.get("content"), str) and "json" in c.lower() for m in messages[-4:]):
    for m in reversed(messages):
      if m.get("role") == "user" and isinstance(c := m.get("content"), str) and len(c) >= 256 and "\n" in c:
        f_texts.append(json.dumps(c[-_SHADOW_FALLBACK_CHARS:], ensure_ascii=False)[1:-1])
        break
  return p_texts, f_texts

def _make_lookup_views(messages:list[dict]|None, tok:SimpleTokenizer, cache:_ShadowViewCache|None=None) \
    -> typing.Callable[[], tuple[list[IndexedView], list[IndexedView]]]|None:
  if not SPEC_LOOKUP_SHADOW.value or not messages: return None
  p_texts, f_texts = _extract_shadow_texts(messages)
  if not p_texts and not f_texts: return None
  cached: tuple[list[IndexedView], list[IndexedView]]|None = None
  def _build() -> tuple[list[IndexedView], list[IndexedView]]:
    nonlocal cached
    if cached is None:
      n = SPEC_LOOKUP_NGRAM.value
      enc = (lambda t: cache.get_or_build(t, tok, n)) if cache is not None else (lambda t: index_lookup_view(tok.encode(t), n))
      cached = ([enc(t) for t in p_texts], [enc(t) for t in f_texts])
    return cached
  return _build

def spec_k_for(server, prompt_len:int) -> int: return SPEC_TOKENS_SHORT if SPEC_TOKENS_SHORT and prompt_len < SPEC_SHORT_CONTEXT else server.spec_k
def _spec_gen(model:Transformer, server:LLMServer, ids:list[int], temperature:float,
              lookup_views:typing.Callable[[], tuple[list[IndexedView], list[IndexedView]]]|None=None, top_k:int=0, top_p:float=1.0):
  k_init = spec_k_for(server, len(ids))
  kw: dict[str, typing.Any] = {"lookup_views": lookup_views} if lookup_views is not None else {}
  if top_k > 0 or top_p < 1: kw.update(top_k=top_k, top_p=top_p)  # Q4.3b
  if SPEC_ADAPTIVE_K.value:
    return model.speculative_generate(ids, k=max(server.spec_k, SPEC_TOKENS_SHORT), temperature=temperature, k_init=k_init, **kw)
  return model.speculative_generate(ids, k=k_init, temperature=temperature, **kw)
# T4.132: --mtp speculates only while the request's prompt is shorter than this many tokens (0 = always). It was 65536 while VERIFY's
# attention ran the 16-row prefill kernel (1.04x plain at 131k); T4.134 put VERIFY on the split-KV decode kernel: k=2 on the card
# (10-30) 1.63x plain at 2k, 1.60x at 20k, 1.46x at 131k -- no cap.
SPEC_MAX_CONTEXT = getenv("SPEC_MAX_CONTEXT", 0)
# T4.67: MB cap for the cross-session prefill state cache (LLMServer.snapshots) when enabled -- see
# LLMServer.store_snapshot and cli.py's --state-cache flag. Mirrors SPEC_TOKENS/--mtp above: this constant is
# only the MAGNITUDE: LLMServer.__init__'s own default is 0 (off), so a caller who doesn't ask for this
# (e.g. every existing test/null/test_llm_server*.py, constructing LLMServer with no state_cache_mb= kwarg)
# gets byte-identical pre-T4.67 behavior -- snapshot_state/restore_state are never called (see Handler.run_model).
STATE_CACHE_MB = getenv("STATE_CACHE_MB", 2048)
# 2026-09-15 (Artur): tool-loop snapshots only serve a retry of the identical prompt; Hermes's skill authoring keeps what a loop learned.
# 0 = a request whose last message is a tool result stores no snapshot; user turns and the prefix snapshot are unaffected.
STATE_CACHE_TOOL_SNAPSHOTS = getenv("STATE_CACHE_TOOL_SNAPSHOTS", 1)
# T4.117 (2026-10-01, time-shared coworkers): a newer snapshot of the SAME conversation -- its ids extend an older snapshot's key --
# makes the older one dead weight (every later lookup prefers the longer match), so drop it and let the new one inherit its pin.
# Keeps the cache at ~one snapshot per live conversation, so two agents alternating on one server both resume near their ends.
# T4.111 prefix snapshots are shared by every session of a client and are never superseded. Cost: a retry from an EARLIER
# point of a conversation falls back to its prefix snapshot. 0 = the T4.96 two-tier behavior unchanged.
STATE_CACHE_SUPERSEDE = getenv("STATE_CACHE_SUPERSEDE", 0)
# AG.7: defer the cross-device KV/GDN state-cache copy until after the response finishes -- at the prompt boundary only
# clone the mutable GDN conv/recurrent states on-device (~150 MB on NV, fast), then move GDN + KV[0:pos] to STATE_CACHE_DEVICE
# after [DONE] (before the next request can run). Default 0 = synchronous store_snapshot unchanged.
STATE_CACHE_DEFER = ContextVar("STATE_CACHE_DEFER", 0)
# T4.111: minimum length (tokens) of a request's FIXED PREFIX -- everything before its first user message --
# worth its own pinned state-cache snapshot (see Handler.run_model). A short prefix isn't worth a whole extra
# snapshot slot under LLMServer.store_snapshot's own MB cap; a real system prompt + tool schemas is 9k-13k.
PREFIX_SNAPSHOT_MIN = getenv("PREFIX_SNAPSHOT_MIN", 256)

_PY_LITERALS: dict[str, bool|None] = {"True": True, "False": False, "None": None}

def _tool_param_types(tools:list[dict]|None, fn_name:str, key:str) -> set[str]|None:
  if not tools: return None
  for t in tools:
    fn = t.get("function") if isinstance(t.get("function"), dict) else t
    if not isinstance(fn, dict) or fn.get("name") != fn_name: continue
    params = fn.get("parameters")
    props = params.get("properties") if isinstance(params, dict) else None
    prop = props.get(key) if isinstance(props, dict) else None
    if not isinstance(prop, dict): return None
    types: set[str] = set()
    for sub in [prop, *(prop.get("anyOf") or []), *(prop.get("oneOf") or [])]:
      if not isinstance(sub, dict): continue
      tp = sub.get("type")
      if isinstance(tp, str): types.add(tp)
      elif isinstance(tp, list): types.update(x for x in tp if isinstance(x, str))
    return types or None
  return None

def _coerce_by_schema(value:str, types:set[str]|None) -> typing.Any:
  s = value.strip()
  if types is None: return _PY_LITERALS[s] if s in _PY_LITERALS else value
  if "boolean" in types and s.lower() in ("true", "false"): return s.lower() == "true"
  if "null" in types and s.lower() in ("none", "null"): return None
  if "integer" in types:
    try: return int(s)
    except ValueError: pass
  if "number" in types:
    try:
      v = float(s)
      if math.isfinite(v): return v
    except ValueError: pass
  if "string" not in types and s in _PY_LITERALS: return _PY_LITERALS[s]
  return value

def _parse_xml_param(value:str, types:set[str]|None) -> typing.Any:
  if types == {"string"}:
    if value.startswith('"'):
      try:
        parsed = json.loads(value)
        if isinstance(parsed, str): return parsed
      except json.JSONDecodeError: pass
    return value
  try:
    parsed = json.loads(value)
    if isinstance(parsed, str) and types is not None and "string" not in types: return _coerce_by_schema(parsed, types)
    return parsed
  except json.JSONDecodeError:
    return _coerce_by_schema(value, types)

def parse_tool_call(s:str, tools:list[dict]|None=None) -> tuple[str, typing.Any]|None:
  s = s.strip()
  if s.startswith("{"):  # hermes JSON format: {"name": ..., "arguments": {...}}
    try:
      call = json.loads(s)
      name, args = call["name"], call.get("arguments", call.get("parameters", {}))
      if isinstance(name, str) and isinstance(args, dict) and tools:
        args = {k: _coerce_by_schema(v, tp) if isinstance(v, str) and (tp := _tool_param_types(tools, name, k)) is not None
                and "string" not in tp else v for k, v in args.items()}
      return name, args
    except (json.JSONDecodeError, KeyError): return None
  # XML format: <function=name>\n<parameter=key>\nvalue\n</parameter>...</function>
  if (fm := re.match(r"<function=([^>]+)>\s*(.*?)\s*(?:</function>)?$", s, re.DOTALL)):
    name = fm.group(1)
    args = {}
    for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", fm.group(2), re.DOTALL):
      key, value = pm.group(1), re.sub(r"^\r?\n|\r?\n\Z", "", pm.group(2))
      args[key] = _parse_xml_param(value, _tool_param_types(tools, name, key))
    return name, args
  return None

def normalize_messages(messages:list[dict]) -> None:
  # chat templates expect tool_call arguments as dicts (OpenAI clients send JSON strings)
  for m in messages:
    for tc in m.get("tool_calls") or []:
      if "function" in tc and isinstance(args := tc["function"].get("arguments"), str):
        try: tc["function"]["arguments"] = json.loads(args)
        except json.JSONDecodeError: pass

# T5.4 (VISION_DESIGN.md section 2.1/2.4): OpenAI image_url content parts. See cli.py's --mmproj flag for how a VisionEncoder gets
# attached to LLMServer, and Handler.do_POST below for how these helpers fit into the request path.
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"  # literal text -- the chat template sees plain text; the resulting
                                                                     # image_pad ids get expanded post-tokenize by expand_image_pads
IMAGE_URL_TIMEOUT_S = 10
IMAGE_URL_MAX_BYTES = 20 * 1024 * 1024
# Q4.3d: a video_url part becomes the chat template's own video placeholder; do_POST replaces it with one timestamped
# "<{t:.1f} seconds>" + VIDEO_PAIR per decoded frame pair (HF Qwen3VLProcessor's layout), each video_pad then expands like an image_pad
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
VIDEO_URL_MAX_BYTES = 256 * 1024 * 1024

class VideoBytes(bytes):
  """Q4.3d: extract_images' marker for a video_url part's bytes (images stay plain bytes)."""

class ImageError(Exception):
  """A client-facing image request error: Handler.do_POST catches this and answers 400 with .code as the OpenAI-style error code
  (e.g. "vision_unavailable"; "invalid_image" is the default)."""
  def __init__(self, message:str, code:str = "invalid_image"):
    super().__init__(message)
    self.code = code

def image_error_response(message:str, code:str) -> dict:
  return {"error": {"message": message, "type": "invalid_request_error", "code": code}}

def _fetch_image_url(url:str, max_bytes:int = IMAGE_URL_MAX_BYTES) -> bytes:
  """data:<mime>;base64,<payload> -> base64-decode; http(s) -> fetch with a timeout and a size cap; anything else is a client error."""
  if url.startswith("data:"):
    header, sep, payload = url.partition(",")
    if not sep or "base64" not in header: raise ImageError(f"unsupported data url (need base64): {url[:50]!r}")
    import base64
    if len(payload) > (max_bytes + 2) // 3 * 4: raise ImageError(f"data url exceeds {max_bytes} bytes")
    try: return base64.b64decode(payload)
    except Exception as e: raise ImageError(f"bad base64 image data: {e}") from e
  if url.startswith(("http://", "https://")):
    import urllib.request
    try:
      with urllib.request.urlopen(url, timeout=IMAGE_URL_TIMEOUT_S) as resp: data = resp.read(max_bytes + 1)
    except Exception as e: raise ImageError(f"could not fetch image url {url[:80]!r}: {e}") from e
    if len(data) > max_bytes: raise ImageError(f"image at {url[:80]!r} exceeds {max_bytes} bytes")
    return data
  raise ImageError(f"unsupported image url scheme: {url[:50]!r}")

def _part_url(c:dict, key:str) -> str:
  v = c.get(key)
  url = v.get("url") if isinstance(v, dict) else v
  if not isinstance(url, str): raise ImageError(f"{key} content part needs a url string")
  return url

def extract_images(messages:list[dict]) -> list[bytes]:
  """Flattens every message's list-form `content` (OpenAI content parts) to a plain string IN PLACE: a `text` part contributes its
  text, an `image_url` part (a {"url": ...} dict or a bare url string) contributes IMAGE_PLACEHOLDER at that position and its bytes
  are fetched and appended to the returned list, in prompt order (VISION_DESIGN.md section 2.1). A non-list `content` (the common,
  text-only case) is untouched -- text-only requests keep behaving byte-identically. Raises ImageError (-> 400) on an unsupported
  content-part type or image url scheme."""
  images: list[bytes] = []
  for m in messages:
    content = m.get("content")
    if not isinstance(content, list): continue
    parts: list[str] = []
    for c in content:
      if not isinstance(c, dict): raise ImageError(f"content part must be an object, got {type(c).__name__}")
      if c.get("type") == "text":
        if not isinstance(c.get("text", ""), str): raise ImageError("text content part needs a string `text`")
        parts.append(c.get("text", ""))
      elif c.get("type") == "image_url":
        url = _part_url(c, "image_url")
        images.append(_fetch_image_url(url))
        parts.append(IMAGE_PLACEHOLDER)
      elif c.get("type") == "video_url":  # Q4.3d: data: URL, http(s), or a local file (file:// or an absolute path) on the server
        url = _part_url(c, "video_url")
        path = url.removeprefix("file://")
        if path.startswith("/"):
          # off by default: the server listens beyond loopback and a path lets any client make it read local files
          if not int(os.environ.get("VIDEO_LOCAL_FILES", "0")): raise ImageError("local video paths are off", code="invalid_video")
          try: images.append(VideoBytes(pathlib.Path(path).read_bytes()))
          except OSError as e: raise ImageError(f"could not read video file {path[:80]!r}: {e}", code="invalid_video") from e
        else: images.append(VideoBytes(_fetch_image_url(url, VIDEO_URL_MAX_BYTES)))
        parts.append(VIDEO_PLACEHOLDER)
      else: raise ImageError(f"unsupported content part type: {c.get('type')!r}")
    m["content"] = "".join(parts)
  return images

def load_image(data:bytes, max_pixels:int, min_pixels:int=MIN_PIXELS) -> tuple[np.ndarray, tuple[int, int, int]]:
  """image.py's preprocess(), with a bad image (corrupt bytes -> PIL OSError, extreme aspect ratio -> ValueError) turned into an
  ImageError (-> 400 invalid_image) instead of propagating into an unhandled 500."""
  from PIL import Image
  try: return preprocess(data, max_pixels=max_pixels, min_pixels=min(min_pixels, max_pixels))
  except (ValueError, OSError, EOFError, SyntaxError, Image.DecompressionBombError) as e: raise ImageError(f"invalid image: {e}") from e

def load_video(data:bytes, fps:float, max_frames:int, max_pixels:int,
               min_pixels:int=MIN_PIXELS) -> tuple[list[np.ndarray], tuple[int, int, int], list[float]]:
  """Q4.3d: image.py's video_pairs() with its failures as ImageError: no ffmpeg -> 400 video_unavailable, a clip that does not decode
  -> 400 invalid_video."""
  try: return video_pairs(data, fps, max_frames, max_pixels, min_pixels)
  except FileNotFoundError as e: raise ImageError(str(e), code="video_unavailable") from e
  except (ValueError, OSError, subprocess.SubprocessError) as e: raise ImageError(f"invalid video: {e}", code="invalid_video") from e

def expand_video_placeholders(messages:list[dict], texts:list[str]) -> None:
  """Q4.3d: replaces the VIDEO_PLACEHOLDERs extract_images left in the flattened message contents, in order, with `texts` (IN PLACE)."""
  if sum(m["content"].count(VIDEO_PLACEHOLDER) for m in messages if isinstance(m.get("content"), str)) != len(texts):
    raise ImageError("the video placeholder text is reserved for video_url parts")  # a literal one in the user's own text
  it = iter(texts)
  for m in messages:
    if isinstance(m.get("content"), str) and VIDEO_PLACEHOLDER in m["content"]:
      parts = m["content"].split(VIDEO_PLACEHOLDER)
      m["content"] = parts[0] + "".join(next(it) + p for p in parts[1:])

def expand_image_pads(ids:list[int], pad_id:int,
                      images:typing.Sequence[tuple[bytes, int, tuple[int, int, int]]|tuple[bytes, int, tuple[int, int, int], int]],
                      vocab_size:int) -> tuple[list[int], list[tuple[int, int, tuple[int, int, int]]]]:
  """Expands each `pad_id` occurrence in `ids` into a run of n ids, one occurrence per (digest, n, grid) in `images`, in order
  (VISION_DESIGN.md section 2.1): the first min(8, n) ids are hash_ids(digest, vocab_size) -- so two prompts differing only in image
  content differ in token ids too, which is what get_start_pos and the T4.67 state cache key their reuse decision on -- the rest of
  the run stays pad_id (the model never embeds these ids as text; T5.3's VisionInput.spans is how it knows to replace them). Returns
  the expanded ids and each image's (offset, n, grid) span into them, in id order. Raises ImageError if the pad-occurrence count in
  `ids` doesn't match len(images). Q4.3d: an item's optional 4th field is its own pad id (a video pair: <|video_pad|>), matched in order."""
  out: list[int] = []
  spans: list[tuple[int, int, tuple[int, int, int]]] = []
  pads = {pad_id} | {img[3] for img in images if len(img) > 3}
  it = iter(images)
  for tid in ids:
    if tid not in pads:
      out.append(tid)
      continue
    img = next(it, None)
    if img is None: raise ImageError("more image placeholders in the prompt than images")
    if (img[3] if len(img) > 3 else pad_id) != tid: raise ImageError("image and video placeholders out of order")
    digest, n, grid = img[0], img[1], img[2]
    k = min(8, n)
    spans.append((len(out), n, grid))
    out += hash_ids(digest, vocab_size)[:k] + [tid] * (n - k)
  if next(it, None) is not None: raise ImageError("fewer image placeholders in the prompt than images")
  return out, spans

def lmstudio_models_payload(model_name:str, max_context:int, vision:bool = False) -> dict:
  # T4.80: LM Studio's native GET /api/v1/models shape -- Hermes's /reasoning command only offers effort
  # levels for a model whose provider answers this probe with a non-empty capabilities.reasoning.allowed_options.
  # T5.4: capabilities.vision=True (only set when True -- omitted, not False, otherwise) lets Hermes's vision auxiliary
  # task route to this server; see cli.py's --mmproj.
  capabilities: dict[str, typing.Any] = {"reasoning": {"allowed_options": ["none", "minimal", "low", "medium", "high", "xhigh"]}}
  if vision: capabilities["vision"] = True
  return {"models": [{"key":model_name, "id":model_name, "object":"model", "type":"llm", "max_context_length":max_context,
                      "capabilities": capabilities,
                      "loaded_instances": [{"id":model_name, "config": {"context_length":max_context}}]}]}

# T4.91: EFFORT_LEVELS maps a client's reasoning_effort (LM Studio vocabulary; max/ultra are informal xhigh aliases) to the
# value the Qwen3.8 template itself accepts (low/medium/xhigh only -- it raises otherwise) and to a THINK_BUDGET multiplier;
# high and xhigh both render as the template's "xhigh" but keep different budgets (4x vs unlimited). Shared by template_kwargs
# and thinking_budget below so the two cannot drift.
EFFORT_LEVELS: dict[str, tuple[str, float]] = {
  "minimal": ("low", 0.125), "low": ("low", 0.25), "medium": ("medium", 1.0),
  "high": ("xhigh", 4.0), "xhigh": ("xhigh", 0.0), "max": ("xhigh", 0.0), "ultra": ("xhigh", 0.0),
}

# Q4.3a: Qwen4 (qwen4exp)'s template accepts reasoning_effort xhigh / high / low / off (default high; it raises on anything else, medium
# included) and injects only "Reasoning effort is set to <level>." as its first system message, so the client's medium renders as the
# template's own default (high) and keeps medium's THINK_BUDGET; none/off -> enable_thinking false -> "off" + a closed <think></think>.
QWEN4_EFFORT_LEVELS: dict[str, tuple[str, float]] = {**EFFORT_LEVELS, "medium": ("high", 1.0), "high": ("high", 4.0)}

def template_kwargs(body:dict, levels:dict[str, tuple[str, float]]=EFFORT_LEVELS) -> dict:
  # chat_template_kwargs (e.g. {"enable_thinking": false}) go to the template, as llama-server does; a top-level reasoning_effort
  # (LM Studio's /reasoning knob) overrides enable_thinking when present and, only while thinking stays on, is mapped through
  # EFFORT_LEVELS to the template's own reasoning_effort value (an explicit chat_template_kwargs.reasoning_effort still wins;
  # passing the variable to a template that ignores it is harmless -- jinja just never reads it). NOTE: the level's instruction
  # text sits at the very front of the rendered prompt, so changing it mid-conversation breaks splice_ids's prefix match and the
  # next turn re-prefills from scratch -- expected. See T4.80/T4.91.
  kwargs = {"preserve_thinking": True, **(body.get("chat_template_kwargs") or {})}
  if isinstance(effort := body.get("reasoning_effort"), str):
    e = effort.strip().lower()
    kwargs["enable_thinking"] = e not in ("none", "off")
    if kwargs["enable_thinking"]: kwargs.setdefault("reasoning_effort", levels.get(e, levels["medium"])[0])
  return kwargs

# T4.85: Hermes (and most agent clients) send no `temperature`; an absent value used to mean 0 = greedy decoding, and Qwen's
# thinking mode under greedy decoding degenerates into endless repetition (2026-09-07: 12k chars of reasoning, three sentences
# repeated 11x). DEFAULT_TEMPERATURE (env, default 0 = byte-identical to before) is what an omitted temperature means; the
# standing recipe sets 0.6 (Qwen's thinking-mode recommendation). An explicit temperature in the request always wins.
DEFAULT_TEMPERATURE = getenv("DEFAULT_TEMPERATURE", 0.0)
# T4.92: Qwen's model card recommends DIFFERENT samplers per mode (thinking: temperature 1.0/top-p 0.95; non-thinking:
# temperature 0.7/top-p 0.8) -- one DEFAULT_TEMPERATURE for both modes was always a compromise. DEFAULT_TEMPERATURE_THINK
# (env, default: falls back to DEFAULT_TEMPERATURE -- so a server that never sets it keeps today's single-default
# behavior, byte-identical) is what an omitted temperature means for a THINKING request only; a non-thinking request keeps
# meaning DEFAULT_TEMPERATURE, same as before T4.92. An explicit request temperature always wins, in either mode.
DEFAULT_TEMPERATURE_THINK = getenv("DEFAULT_TEMPERATURE_THINK", DEFAULT_TEMPERATURE)
# Q4.3a: Qwen4's generation_config / model card: thinking 1.0 (top_p 0.95), off 0.7 (top_p 0.8), top_k 20 in both -- for that arch these
# replace the env defaults above.
QWEN4_TEMPERATURE = {True: 1.0, False: 0.7}
def request_temperature(body:dict, thinking:bool, qwen4:bool=False) -> float:
  default = QWEN4_TEMPERATURE[thinking] if qwen4 else DEFAULT_TEMPERATURE_THINK if thinking else DEFAULT_TEMPERATURE
  try: return float(default if body.get("temperature") is None else body["temperature"])  # JSON null = unset (OpenAI SDKs send it)
  except (ValueError, TypeError, OverflowError) as e: raise ValueError(f"temperature must be a number: {e}") from e

# Q4.3b: top_k / top_p (OpenAI / llama.cpp request names; llama.cpp's semantics, model.sample_filter_mask). DEFAULT_TOP_K / DEFAULT_TOP_P
# (env; unset = 0 / 1.0 = off, today's sampler) are what an omitted field means; on qwen4exp the model card's values replace them. They
# need model.sample_filter (on for qwen4exp, SAMPLE_FILTER=1 or either env default set elsewhere); without it run_model drops them.
DEFAULT_TOP_K, DEFAULT_TOP_P = getenv("DEFAULT_TOP_K", 0), getenv("DEFAULT_TOP_P", 1.0)
QWEN4_TOP = {True: (20, 0.95), False: (20, 0.8)}
def request_top(body:dict, thinking:bool, qwen4:bool=False) -> tuple[int, float]:
  dk, dp = QWEN4_TOP[thinking] if qwen4 else (DEFAULT_TOP_K, DEFAULT_TOP_P)
  try: return int(body["top_k"] if body.get("top_k") is not None else dk), float(body["top_p"] if body.get("top_p") is not None else dp)
  except (ValueError, TypeError, OverflowError) as e: raise ValueError(f"top_k / top_p must be numbers: {e}") from e

# T4.92: Qwen's model card also recommends presence_penalty=1.5 in non-thinking mode ("to reduce endless repetitions"; thinking
# mode wants 0 -- penalizing reused reasoning vocabulary mid-thought would fight the model's own working-through-it style).
# PRESENCE_PENALTY (env, default 0 = byte-identical to before this existed -- see model.py's Transformer.generate) is what a
# non-thinking request gets when it sends no presence_penalty of its own; a thinking request never gets the env default. A
# request's own `presence_penalty` always wins in EITHER mode (0 explicitly disables it, same as omitting it in non-thinking).
PRESENCE_PENALTY = getenv("PRESENCE_PENALTY", 0.0)
def request_presence_penalty(body:dict, thinking:bool) -> float:
  if body.get("presence_penalty") is None: return 0.0 if thinking else PRESENCE_PENALTY
  try: return float(body["presence_penalty"])
  except (ValueError, TypeError, OverflowError) as e: raise ValueError(f"presence_penalty must be a number: {e}") from e

# T4.88: thinking budget. Qwen's thinking mode overthinks (2026-09-07: 45k reasoning tokens, 4 h, for one turn); Qwen's own
# recipe is to cap the think block and force it closed with a short "answer now" sentence, then let the model continue from
# its cached prefix. THINK_BUDGET (env, default 0 = unlimited) is the cap at reasoning_effort=medium; EFFORT_LEVELS (T4.91)
# scales it per level. T4.132: under --mtp too (run_model defers the injection to the end of a speculative batch).
THINK_BUDGET = getenv("THINK_BUDGET", 0)
THINK_CLOSE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"
def thinking_budget(body:dict, levels:dict[str, tuple[str, float]]=EFFORT_LEVELS) -> int:
  if not THINK_BUDGET: return 0
  factor = levels.get(str(body.get("reasoning_effort", "medium")).strip().lower(), levels["medium"])[1]
  return int(THINK_BUDGET * factor)

# T4.89: reasoning loop breaker. The 2026-09-07 captures show Qwen's "anxious" thinking is literal sentence cycles (one 44k-char
# think block said "actually, the simplest is: keep two files, zip them." 11 times, oscillating with the other option), not long
# productive thinking. When a sentence of >=6 words recurs LOOP_REPEATS times inside the think block the server injects a decisive
# sentence in the model's own voice and continues; after LOOP_NUDGES nudges it closes the think block (THINK_CLOSE). LOOP_REPEATS=0 disables.
LOOP_REPEATS, LOOP_NUDGES = getenv("LOOP_REPEATS", 3), getenv("LOOP_NUDGES", 3)
LOOP_NUDGE = ("\n\nI notice I've been going back and forth over the same point. It's settled: I'll go with the approach I already have, "
              "stop re-checking it, and move on to the next step.\n\n")
class LoopDetector:
  """Counts normalized reasoning sentences (>=6 words) as they stream; feed() returns the sentence that just hit `repeats`, then resets."""
  def __init__(self, repeats:int): self.repeats, self.buf, self.counts = repeats, "", collections.Counter[str]()
  def feed(self, delta:str) -> str|None:
    self.buf += delta
    while (m := re.search(r"[.!?]\s|\n", self.buf)) is not None:
      sent, self.buf = " ".join(self.buf[:m.end()].lower().split()), self.buf[m.end():]
      # T4.97: skip code-ish sentences (assignment/statement/markup chars) -- legitimate repetition (iterating on a
      # code line, an arithmetic checklist), not an anxious loop; prose sentences never carry these characters.
      if len(sent.split()) < 6 or any(c in sent for c in "=;{}`") or "</" in sent: continue
      self.counts[sent] += 1
      if self.counts[sent] >= self.repeats:
        self.buf, self.counts = "", collections.Counter()
        return sent
    return None

class StreamLog:
  """T4.83: STREAM_LOG=<path> appends every request's streamed text as it is generated (reasoning and content, flushed per
  token) so `tail -f` or the LAN viewer page (~/.hermes/stream-viewer) shows the thinking LIVE -- Hermes itself only shows
  reasoning once the turn completes. One rotation at 8 MB keeps the file small."""
  def __init__(self, path:str, header:str):
    if os.path.exists(path) and os.path.getsize(path) > 8_000_000: os.replace(path, path + ".1")
    self.f, self.field = open(path, "a", encoding="utf-8"), ""
    self.f.write(f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {header} =====\n")
    self.f.flush()
  def write(self, field:str, text:str) -> None:
    if field != self.field:
      self.f.write(f"\n--- {field} ---\n")
      self.field = field
    self.f.write(text)
    self.f.flush()
  def close(self) -> None: self.f.close()

class StreamRouter:
  # routes streamed output text to (field, text) deltas, keeping tool_call regions in .buf for the final parse
  def __init__(self, reasoning:bool=False):
    self.buf, self.reasoning_text = "", ""  # reasoning_text: the think block so far (T4.97 end-of-stream promotion)
    self.mode = "reasoning" if reasoning else "undecided"  # output inside a think block is sent as reasoning_content
  def split(self, tag:str, final:bool) -> tuple[str, bool]:
    # split buf on the first full tag, holding back a partial tag at the end unless final
    if tag in self.buf:
      before, self.buf = self.buf.split(tag, 1)
      return before, True
    hold = max((i for i in range(1, min(len(self.buf), len(tag))+1) if tag.startswith(self.buf[-i:])), default=0) if not final else 0
    emit, self.buf = self.buf[:len(self.buf)-hold], self.buf[len(self.buf)-hold:]
    return emit, False
  def route(self, piece:str, final:bool=False) -> typing.Iterator[tuple[str, str]]:
    self.buf += piece
    if self.mode == "undecided":  # decide whether the output starts with a think block
      if not final and len(self.buf) < len("<think>") and "<think>".startswith(self.buf): return
      self.mode, self.buf = ("reasoning", self.buf[len("<think>"):]) if self.buf.startswith("<think>") else ("content", self.buf)
    if self.mode == "reasoning":
      emit, done = self.split("</think>", final)
      if emit:
        self.reasoning_text += emit
        yield "reasoning_content", emit
      if not done:
        # T4.97: a model that ENDS its output inside the think block with a complete tool call in it (2026-09-08: Qwen3.8 wrote the
        # call after a nudge and never wrote </think>, the client saw an empty reply) meant that call: promote it at end of stream so
        # run_model's final parse finds it. A tool call inside a think block that does close stays reasoning -- the model was thinking
        # about a call, not making it (test/null/test_llm_server.py::test_tool_call_in_reasoning_is_not_executed).
        if final and (i := self.reasoning_text.find("<tool_call>")) != -1 and "</tool_call>" in self.reasoning_text[i:]:
          self.mode, self.buf = "tool", self.reasoning_text[i:]
        return
      self.mode = "content"
    if self.mode == "tool": return
    emit, found = self.split("<tool_call>", final)
    if emit: yield "content", emit
    if found: self.mode, self.buf = "tool", "<tool_call>" + self.buf

def splice_ids(last:tuple[str, list[int], int, list[int]], rendered:str, messages:list[dict],
               render:typing.Callable[[list[dict], bool], str], tok:SimpleTokenizer) -> list[int]|None:
  """Tokenize a follow-up request by splicing the model's own generated ids in place of the client's re-rendered assistant turn.
  Clients re-render that turn (tool_calls as JSON, think blocks trimmed, whitespace) so re-tokenizing its text rarely reproduces the ids
  the KV/recurrent state was built on -- and a recurrent model reuses its state only for an exact token-prefix extension (get_start_pos).
  The template's end-of-turn marker is a special token, so encoding from it onward is boundary-exact. None = fall back to a plain encode."""
  prev_rendered, prev_ids, n, gen = last
  if len(messages) <= n or messages[n].get("role") != "assistant" or not rendered.startswith(prev_rendered): return None
  upto = render(messages[:n+1], False)  # history through our assistant turn, as the client's copy of it re-renders
  if not (upto.startswith(prev_rendered) and rendered.startswith(upto)): return None
  content = messages[n].get("content")
  def norm(t:str) -> str: return " ".join(t.split())
  if isinstance(content, str) and norm(content) and norm(content) not in norm(tok.decode(gen)): return None  # the client edited our reply
  # the end-of-turn marker must decode to real text (a special token): an empty marker would 'match' at the end of any turn
  turn, ends = upto[len(prev_rendered):], [e for e in (tok.decode([t]) for t in (tok.eos_id, tok.eot_id) if t is not None) if e]
  if not ends or (idx := max(turn.rfind(e) for e in ends)) < 0: return None
  return prev_ids + gen + tok.encode(turn[idx:] + rendered[len(upto):])

# T4.90: heartbeat period (s) for streamed replies; 0 disables. The 2026-09-08 session loss started with Hermes's stream
# watchdog dropping a request during a 2 h prefill silence and the server not noticing the hang-up until its first token.
KEEPALIVE_SEC = getenv("KEEPALIVE_SEC", 30)

# AG.4: threaded HTTP accept + single-flight FIFO worker on serve_forever()'s thread (upstream ac8b99a61).
# Default 0 keeps the single-threaded server byte-identical until explicitly enabled (SERVE_THREADS=1).
SERVE_THREADS = ContextVar("SERVE_THREADS", 0)

def disconnected(conn:socket.socket) -> bool:
  """Non-blocking peer-hangup check via MSG_PEEK. Note: a client that sends shutdown(SHUT_WR) after writing its request
  body also looks like EOF here (HTTP/1.0 half-close); standard HTTP/1.1 clients (Hermes, curl, urllib, httpx/openai) do not."""
  try: return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
  except BlockingIOError: return False
  except OSError: return True

class _QueuedRequest:
  def __init__(self, handler:Handler, body:dict[str, typing.Any],
               loaded:list[tuple[bytes, np.ndarray, tuple[int, int, int], int]], kwargs:dict, request_st:float):
    self.handler, self.body, self.loaded, self.kwargs, self.request_st = handler, body, loaded, kwargs, request_st
    self.queued_at = time.perf_counter()
    self.conn: socket.socket = handler.connection
    self.out: queue.Queue[tuple[str, typing.Any]|None] = queue.Queue()
    self.cancelled = threading.Event()
  def is_disconnected(self) -> bool: return disconnected(self.conn)
  def gone(self) -> bool: return self.cancelled.is_set() or self.is_disconnected()

def _next_item(req:_QueuedRequest) -> tuple[str, typing.Any]|None:
  while True:
    try: return req.out.get(timeout=0.5)
    except queue.Empty:
      if req.is_disconnected():
        req.cancelled.set()
        return None

def _iter_queued(req:_QueuedRequest, first:tuple[str, typing.Any]) -> typing.Generator[dict, None, None]:
  item: tuple[str, typing.Any]|None = first
  try:
    while item is not None:
      kind, payload = item
      if kind == "chunk": yield payload
      elif kind == "http_error":
        yield payload[1]
        break
      item = _next_item(req)
  finally:
    req.cancelled.set()

def _accumulate_chunk(c:dict, out:list[str], reasoning:list[str], tool_calls:list[dict], finish_reason:str) -> str:
  if not c["choices"]: return finish_reason
  choice = c["choices"][0]
  if (delta := choice.get("delta", {})):
    if delta.get("content"): out.append(delta["content"])
    if delta.get("reasoning_content"): reasoning.append(delta["reasoning_content"])
    tool_calls += [{k:v for k, v in tc.items() if k != "index"} for tc in delta.get("tool_calls", [])]
  return choice.get("finish_reason") or finish_reason

def _finish_completion(out:list[str], reasoning:list[str], tool_calls:list[dict], finish_reason:str, last_chunk:dict) -> bytes:
  message: dict[str, typing.Any] = {"role":"assistant", "content":"".join(out) or None}
  if reasoning: message["reasoning_content"] = "".join(reasoning)
  if tool_calls: message["tool_calls"] = tool_calls
  return json.dumps({**last_chunk, "object":"chat.completion",
    "choices":[{"index":0, "message":message, "finish_reason":finish_reason}]}).encode()

class Handler(HTTPRequestHandler):
  def stream_json(self, source):
    """viz's stream_json plus a heartbeat: while the generator is silent (prefill, a buffered tool call) a helper thread
    writes an empty-delta chunk every KEEPALIVE_SEC, so clients' stale-stream watchdogs stay quiet and a hung-up client
    is noticed within ~KEEPALIVE_SEC instead of at the first real token (generation then stops). The generator itself
    stays on this thread -- METAL objects must (T4.84); the helper only touches the socket."""
    if not KEEPALIVE_SEC: return super().stream_json(source)
    lock, st = threading.Lock(), typing.cast(dict[str, typing.Any], {"last": time.monotonic(), "done": False, "gone": False, "tmpl": None})
    def write(d:dict):
      self.wfile.write(f"data: {json.dumps(filter_keys(d))}\n\n".encode("utf-8"))
      self.wfile.flush()
      st["last"] = time.monotonic()
    def beat():
      while not st["done"]:
        time.sleep(min(1.0, KEEPALIVE_SEC))
        if st["done"] or st["tmpl"] is None or time.monotonic() - st["last"] < KEEPALIVE_SEC: continue
        with lock:
          if st["done"]: break
          try: write({**st["tmpl"], "choices": [{"index":0, "delta":{}, "finish_reason":None}]})
          except OSError:
            st["gone"] = True
            break
    t = threading.Thread(target=beat, daemon=True)
    try:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.end_headers()
      t.start()
      for r in source:
        if st["gone"]: break
        with lock: write(r)
        if st["tmpl"] is None: st["tmpl"] = {k:v for k, v in r.items() if k != "choices"}
      if not st["gone"]:
        with lock:
          self.wfile.write("data: [DONE]\n\n".encode("utf-8"))
          self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError): pass
    finally:
      st["done"] = True
      source.close()
      if t.is_alive(): t.join(timeout=2)

  server: LLMServer
  def log_request(self, code='-', size='-'): pass
  def do_GET(self):
    if self.path == "/v1/models": self.send_data(json.dumps({"object":"list","data":[{"id":self.server.model_name,"object":"model"}]}).encode())
    elif self.path == "/api/v1/models":
      payload = lmstudio_models_payload(self.server.model_name, self.server.model.max_context, self.server.vision is not None)
      self.send_data(json.dumps(payload).encode())
    else: self.send_data((pathlib.Path(__file__).parent / "chat.html").read_bytes(), content_type="text/html")
  def run_model(self, ids:list[int], model_name:str, include_usage=False, max_tokens:int|None=None, temperature:float=0.0,
                reasoning:bool=False, record:tuple[str, list[int], int]|None=None, vision:VisionInput|None=None, think_budget:int=0,
                presence_penalty:float=0.0, messages:list[dict]|None=None,
                render:typing.Callable[[list[dict], bool], str]|None=None, tools:list[dict]|None=None, top_k:int=0, top_p:float=1.0):
    # AG.7: never read/restore live caches while a prior turn's deferred KV[0:pos] copy is still pending
    if getattr(self.server, "_pending_snapshot", None) is not None: self.server.commit_pending_snapshot()
    model, tok = self.server.model, self.server.tok
    prompt_tokens = len(ids)
    cache_start_pos = model.get_start_pos(ids)
    # T4.96: true iff the live cache did NOT extend (cold, or about to resume from a snapshot below) -- only a
    # boundary request's snapshot is pinned when stored after prefill (below); a tool-loop step's is second tier.
    boundary = cache_start_pos == 0
    # T4.67: (a) the splice/live-cache path above found nothing to reuse -- before falling back to a fully cold
    # prefill (c), try the cross-session state cache (b): the longest snapshot whose ids exactly prefix this
    # request's. Skipped entirely when the cache is off (state_cache_mb<=0), so snapshot_state/restore_state are
    # then never called -- byte-identical to pre-T4.67 behavior.
    if boundary and self.server.state_cache_mb > 0 and (snap := self.server.find_snapshot(ids)) is not None:
      model.restore_state(snap)
      cache_start_pos = model.get_start_pos(ids)
      del snap  # T4.96: this generator frame outlives the yield below -- an undeleted ref here kept the snapshot's
                # device buffers allocated through store_snapshot's own allocation later in this request (OOM)
    # AG.5 (upstream ca035f3d3): tokens already cached before this request started (live cache or state-cache restore;
    # excludes T4.111's cold prefix prefill below, which this request itself pays for)
    cached_tokens = cache_start_pos
    # T4.111: still fully cold after the lookup above -- this exact prompt was never snapshotted before. Every
    # session sharing this request's FIXED PREFIX (everything before its first user message -- a system prompt +
    # tool schemas, byte-stable per client) pays the same cold prefill unless SOMEONE'S request snapshots the
    # prefix on its own; do that here, once, on the first request that has one worth it. Skipped for a vision
    # request (one_shot -- store_snapshot never caches those). T4.132: the MTP path too -- prefill_only runs
    # speculative_generate's own prefill when an MTP head is loaded (the draft block's cache is part of the snapshot).
    prefix_len = 0
    if (boundary and cache_start_pos == 0 and self.server.state_cache_mb > 0 and vision is None
        and messages is not None and render is not None):
      first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
      # 09-16: `first_user == 0` (no system prompt) is an EMPTY prefix -- the chat template raises "No messages provided" on
      # an empty list, which killed every system-less request since T4.111 went live (Hermes/dsh always send one; a bare
      # curl did not).
      if first_user:
        prefix_ids = tok.encode(render(messages[:first_user], False))
        k = len(prefix_ids)
        if k >= PREFIX_SNAPSHOT_MIN and ids[:k] == prefix_ids and tuple(prefix_ids) not in self.server.snapshots:
          model.prefill_only(prefix_ids)
          self.server.store_snapshot(prefix_ids, boundary=True, prefix=True)
          cache_start_pos = model.get_start_pos(ids)
          prefix_len = k
    # T5.4: " img:{images}/{visual tokens}" after the in: field, only when this request actually carries images.
    img_field = f" img:{len(vision.spans)}/{sum(n for _, n, _ in vision.spans)}" if vision is not None and vision.spans else ""
    prefix_field = f" prefix:{prefix_len}" if prefix_len else ""
    # Q4.3b: greedy and image requests ignore the filter; a process without model.sample_filter cannot apply it
    if temperature <= 0 or vision is not None or not getattr(model, "sample_filter", False): top_k, top_p = 0, 1.0
    top_field = f" top:{top_k}/{top_p:g}" if top_k > 0 or top_p < 1 else ""
    stderr_log(f"in:{colored(f'{cache_start_pos:5d}', 'green')} +{len(ids)-cache_start_pos:5d}{img_field}{prefix_field}{top_field}  "
               f"{colored('--', 'BLACK')}  ")
    tmpl = {"id":f"chatcmpl-{uuid.uuid4().hex[:24]}", "object":"chat.completion.chunk", "created":int(time.time()), "model":model_name}
    def chunk(d:dict): return {"choices": [{"index":0, "delta":d, "finish_reason":None}], **tmpl}
    out: list[int] = []
    finish_reason = "stop"
    st = pt = time.perf_counter()
    prefill_ms: float|None = None
    dec = tok.stream_decoder()
    router = StreamRouter(reasoning)
    slog = StreamLog(p, f"{model_name} in:{cache_start_pos}+{len(ids)-cache_start_pos}{img_field}") if (p := os.environ.get("STREAM_LOG")) else None
    def log_stats(interrupted:bool=False):
      et = time.perf_counter()
      total = f"total:{et-st:6.2f}s"
      stderr_log(f"gen:{len(out)/(et-pt) if len(out) > 1 else 0:4.0f} tok/s  {colored('--', 'BLACK')}  "
                 f"out:{len(out):5d}  {colored('--', 'BLACK')}  {colored(total, 'red') if interrupted else total}\n")
    completed = False
    # T4.65: --mtp routes chat completions through MTP speculative decoding when the loaded model actually
    # has an mtp_head (Transformer.from_gguf under MTP=1) -- absent either condition, this is model.generate,
    # byte-identical to before --mtp existed. speculative_generate(temperature=temperature) already picks
    # its own greedy (temperature<=0) vs sampled (>0) path internally, so no extra branching is needed here.
    # T5.4: speculative_generate has no vision plumbing -- an image request always takes the plain generate() path.
    # T4.92: presence_penalty is plumbed to the plain generate() path only -- speculative_generate's accept/resample math
    # (Leviathan et al., see model.py's spec_accept) has its own correctness proof that a logit bias would need to thread
    # through carefully. T4.132: so a request with a nonzero presence_penalty takes plain generate() even on a --mtp server
    # (it used to be silently dropped there).
    use_spec = self.server.mtp and model.mtp_head is not None and vision is None and not presence_penalty \
      and (not SPEC_MAX_CONTEXT or len(ids) < SPEC_MAX_CONTEXT)
    # T4.95: list(ids), not ids -- generate()/speculative_generate() append every token they yield straight into
    # the list they're given (model.py's `tokens.append(int(v)); ...; yield tokens[-1]`). `ids` here is the SAME
    # object as do_POST's `record`/self.server.last and inject()'s `ids + out` below, so an uncopied `ids` would
    # let this turn's own output leak into next turn's splice_ids prev_ids (doubling it) and into inject()'s
    # resumed prompt (doubling everything generated before the nudge/budget hit). A copy keeps `ids` the pure
    # prompt for the rest of this function; cli.py's generate() callers still rely on the mutation and are untouched.
    shadow_cache = sc if isinstance(sc := getattr(self.server, "_shadow_cache", None), _ShadowViewCache) else None
    lookup_views = _make_lookup_views(messages, tok, shadow_cache) if use_spec else None
    top: dict = {"top_k": top_k, "top_p": top_p} if top_k > 0 or top_p < 1 else {}
    gen = _spec_gen(model, self.server, list(ids), temperature, lookup_views=lookup_views, **top) if use_spec \
      else model.generate(list(ids), temperature=0.0 if vision is not None else temperature, vision=vision, presence_penalty=presence_penalty,
                          **top)
      # T5.5: image requests are greedy -- only the greedy vision jit family is warmed (each extra prefill family costs
      # ~0.78 GB on the 3090, see model.VISION_CHUNK)
    try:
      yield chunk({"role":"assistant", "content":""})
      it = iter(gen)
      def inject(text:str):
        # T4.88/T4.89: feed `text` as if the model wrote it, then continue the same request from ids+out (the live cached
        # prefix -- only `text`'s few tokens prefill). T4.132: with speculative_generate again under --mtp, which resumes from the
        # live cache the same way (get_start_pos) and prefills the MTP head's cache for the new tokens.
        nonlocal gen, it
        gen.close()
        for t in tok.encode(text):
          out.append(t)
          for field, delta in router.route(dec(t)):
            if slog is not None: slog.write(field, delta)
            yield chunk({field:delta})
        # T4.92: presence_penalty carries over -- generate() resets its own mask per call, so without this an active
        # penalty would silently vanish for the rest of the response after a loop-breaker/think-budget injection.
        gen = _spec_gen(model, self.server, ids + out, temperature, lookup_views=lookup_views, **top) if use_spec else \
          model.generate(ids + out, temperature=0.0 if vision is not None else temperature, vision=vision, presence_penalty=presence_penalty,
                         **top)
        it = iter(gen)
      loops, nudges = (LoopDetector(LOOP_REPEATS) if LOOP_REPEATS else None), 0
      pending: str|None = None  # T4.132: a triggered injection (loop nudge / think close) waiting for a consistent state
      spec_stats: dict = {}
      spec_seen = si[0] if use_spec and isinstance(si := getattr(model, "spec_iter", None), tuple) else 0
      while (next_id := next(it, None)) is not None:
        if use_spec and isinstance(si := getattr(model, "spec_iter", None), tuple) and si[0] != spec_seen:  # T4.149: new batch starts here
          spec_seen = si[0]
          spec_note(spec_stats, router.mode, si[1], si[2], si[3] if len(si) > 3 else None)
        if len(out) == 0:
          prefill_ms = ((pt := time.perf_counter()) - st) * 1e3
          stderr_log(f"prefill:{(prompt_tokens-cache_start_pos)/(pt-st):4.0f} tok/s ({prefill_ms:.1f} ms)  {colored('--', 'BLACK')}  ")
          # T4.67: prefill for `ids` just completed (model._cached_tokens now covers exactly `ids` -- same
          # boundary generate()/speculative_generate() themselves just set) -- park it for a later session.
          # T4.96: `boundary` (this request didn't extend the live cache) pins it; a tool-loop step's snapshot is second tier.
          # a tool-loop step = the request ends with a tool result; user turns (cold or extending the live cache) always store.
          tool_step = messages is not None and len(messages) > 0 and messages[-1].get("role") == "tool"
          if self.server.state_cache_mb > 0 and (STATE_CACHE_TOOL_SNAPSHOTS or not tool_step):
            t_snap = time.perf_counter()
            if STATE_CACHE_DEFER.value and hasattr(self.server, "stage_snapshot"):
              self.server.stage_snapshot(ids, vision is not None, boundary=boundary)
            else:
              self.server.store_snapshot(ids, vision is not None, boundary=boundary)
            # 09-13: the store sits between the first token and its delivery -- log it when it is not negligible
            if (t_snap := time.perf_counter() - t_snap) > 0.5: stderr_log(f"snap:{t_snap:5.1f}s  {colored('--', 'BLACK')}  ")
          # T4.125c: the gen-rate window starts here, AFTER the snapshot store above, not at the `pt` set in the
          # prefill log line (which must stay where it is -- that's where prefill ends today) -- the logged `gen:`
          # tok/s used to include the ~0.7s snapshot store as if it were decode time.
          pt = time.perf_counter()
        if tok.is_end(next_id): break
        out.append(next_id)
        hit = None
        for field, delta in router.route(dec(next_id)):
          if slog is not None: slog.write(field, delta)
          yield chunk({field:delta})
          if loops is not None and field == "reasoning_content": hit = loops.feed(delta) or hit
        if max_tokens is not None and len(out) >= max_tokens:
          finish_reason = "length"
          break
        if pending is None and router.mode == "reasoning":
          if hit is not None:
            nudges += 1
            msg = f"reasoning loop x{LOOP_REPEATS} ({hit[:48]!r}) -- nudge {nudges}/{LOOP_NUDGES}"
            stderr_log(f"{colored(msg, 'yellow')}  {colored('--', 'BLACK')}  ")
            pending = LOOP_NUDGE if nudges <= LOOP_NUDGES else THINK_CLOSE
          elif think_budget and len(out) >= think_budget:
            # T4.88: budget hit -- close the think block with Qwen's own "answer now" sentence. Once per request.
            stderr_log(f"{colored(f'think budget {think_budget} hit -- closing the think block', 'yellow')}  {colored('--', 'BLACK')}  ")
            pending, think_budget = THINK_CLOSE, 0
        # T4.132: inject only where the model state is exactly ids+out minus the last (not yet fed) token, so the restart extends
        # the live cache. Plain generate() is there at every token (it sets _cached_tokens = tokens[:-1] per yield): immediate,
        # as before. speculative_generate commits a whole accepted batch before yielding it (_cached_tokens = everything but the
        # batch's LAST token), so mid-batch the cache is ahead of ids+out and a restart would re-prefill from 0: the injection
        # waits for the batch's last token -- at most k more real tokens. A think block that closes meanwhile drops it.
        if pending is not None and (not use_spec or model._cached_tokens == ids + out[:-1]):
          if router.mode == "reasoning": yield from inject(pending)
          pending = None
      for field, delta in router.route(dec(), final=True):
        if slog is not None: slog.write(field, delta)
        yield chunk({field:delta})
      tool_calls: list[dict] = []
      for m in re.finditer(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", router.buf, re.DOTALL):
        if (parsed := parse_tool_call(m.group(1), tools)) is None:
          stderr_log(f"failed to parse tool call: {m.group(1)[:200]}")
          yield chunk({"content":m.group(0)})  # don't silently drop output the client can't use
        else:
          name, args = parsed
          tool_calls.append({"index":len(tool_calls), "id":f"call_{uuid.uuid4().hex[:24]}", "type":"function",
                             "function":{"name":name, "arguments":args if isinstance(args, str) else json.dumps(args)}})
      if tool_calls:
        yield chunk({"tool_calls":tool_calls})
        if finish_reason == "stop": finish_reason = "tool_calls"
      completed = True
      if record is not None:
        self.server.last = (*record, out)  # what the model state now holds, for splice_ids on the next turn
        if (turns := getattr(self.server, "turns", None)) is not None:  # T4.118: one record per conversation, newest kept
          for t in [t for t in turns if record[0].startswith(t[0])]: turns.remove(t)
          turns.append(self.server.last)
      yield {"choices": [{"index":0, "delta":{},"finish_reason":finish_reason}], **tmpl}
      if include_usage:
        details: dict[str, typing.Any] = {"cached_tokens": cached_tokens}
        if prefill_ms is not None: details["prefill_ms"] = round(prefill_ms, 2)
        yield {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(out),
                                        "total_tokens": prompt_tokens + len(out),
                                        "prompt_tokens_details": details,
                                        **({"spec": spec_stats} if spec_stats else {})}, **tmpl}
      log_stats()
    except GeneratorExit:
      if not completed: log_stats(interrupted=True)
      raise
    finally:
      if slog is not None: slog.close()
      if not getattr(self.server, "threaded", False) and getattr(self.server, "_pending_snapshot", None) is not None:
        self.server.commit_pending_snapshot()

  def _send_error(self, status_code:int, payload:dict) -> None:
    try: self.send_data(json.dumps(payload).encode(), status_code=status_code)
    except (BrokenPipeError, ConnectionResetError): pass

  def _prepare_chat(self, body:dict[str, typing.Any], loaded:list[tuple[bytes, np.ndarray, tuple[int, int, int], int]],
                    kwargs:dict, request_st:float, wait_s:float=0.0) -> tuple[int, dict]|typing.Generator[dict, None, None]:
    wait_field = f"wait:{wait_s:5.1f}s  {colored('--', 'BLACK')}  " if wait_s >= 0.1 else ""
    stderr_log(f"{self.path}  {colored('--', 'BLACK')}  {wait_field}")
    def render(messages:list[dict], add_generation_prompt:bool) -> str:
      return self.server.template.render(messages=messages, tools=body.get("tools"), add_generation_prompt=add_generation_prompt, **kwargs)
    rendered = render(body["messages"], True)
    ids: list[int]
    vision_input: VisionInput|None = None
    record: tuple[str, list[int], int]|None = None
    if loaded:
      # image prompts skip splice_ids (the splice cache stays text-only -- expanded ids already carry the image identity for the
      # T4.67 state cache) and pass no record= either; run_model forces the plain generate() path when vision is set.
      enc, pad_id = self.server.vision, self.server.image_pad_id
      assert enc is not None and pad_id is not None  # guaranteed by the vision_unavailable check above
      vocab_size = int(self.server.model.token_embd.weight.shape[0])
      try:
        ids, spans = expand_image_pads(self.server.tok.encode(rendered), pad_id,
                                       [(digest, n_visual_tokens(grid), grid, pad) for digest, _, grid, pad in loaded], vocab_size)
      except ImageError as e:
        return 400, image_error_response(str(e), e.code)
      # Q4.3d: a video is one (1, gh, gw) tower call per frame pair -- the Qwen3-VL ViT attends within one temporal patch only
      # (cu_seqlens per t) and repeats its position embedding and 2-D RoPE over t, so this equals one (t, gh, gw) call
      embed_list = [enc(Tensor(patches, device=enc.device), grid) for _, patches, grid, _ in loaded]
      vision_input = VisionInput(spans, Tensor.cat(*embed_list, dim=0).realize(),
                                 {off: pad for (off, _, _), (_, _, _, pad) in zip(spans, loaded) if pad != pad_id})
    else:
      turns = getattr(self.server, "turns", None) or ([self.server.last] if self.server.last else [])
      ids = splice_from_turns(turns, rendered, body["messages"], render, self.server.tok) or self.server.tok.encode(rendered)
      record = (rendered, ids, len(body["messages"]))
    think = (f"think:{kwargs.get('reasoning_effort', 'xhigh') if kwargs['enable_thinking'] else 'off'}  {colored('--', 'BLACK')}  "
             if "enable_thinking" in kwargs else "")
    stderr_log(f"prep:{(time.perf_counter()-request_st-wait_s)*1e3:5.0f} ms  {colored('--', 'BLACK')}  {think}")
    if len(ids) >= self.server.model.max_context:
      stderr_log(f"{colored('context length exceeded', 'red')}  in:{len(ids):5d}  max:{self.server.model.max_context:5d}\n")
      return 400, {"error":{"message":f"prompt has {len(ids)} tokens, but the model context is "
        f"{self.server.model.max_context}", "type":"invalid_request_error", "param":"messages", "code":"context_length_exceeded"}}
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    thinking = rendered.rstrip().endswith("<think>")
    qwen4 = getattr(self.server, "qwen4", False)
    try: (top_k, top_p), temperature, presence = request_top(body, thinking, qwen4), request_temperature(body, thinking, qwen4), \
                                                   request_presence_penalty(body, thinking)
    except ValueError as e: return 400, image_error_response(str(e), "invalid_request")
    return self.run_model(ids, body["model"], not body.get("stream") or body.get("stream_options",{}).get("include_usage", False),
                          max_tokens=max_tokens, temperature=temperature,
                          reasoning=thinking, record=record, vision=vision_input,
                          think_budget=thinking_budget(body, QWEN4_EFFORT_LEVELS if qwen4 else EFFORT_LEVELS),
                          presence_penalty=presence, messages=body["messages"], render=render,
                          tools=body.get("tools"), top_k=top_k, top_p=top_p)

  def do_POST(self):
    request_st = time.perf_counter()
    raw_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
    body: dict[str, typing.Any] = json.loads(raw_body.decode("utf-8"))
    if DEBUG >= 1: print(json.dumps(body, indent=2))
    if self.path == "/v1/chat/completions":
      # render and tokenize (accept-thread safe prep: no model, device, or mutable server state)
      normalize_messages(body["messages"])
      # T5.4 (VISION_DESIGN.md section 2.1/2.4): image_url content parts. extract_images flattens body["messages"] content lists to
      # plain text IN PLACE -- a no-op for the common text-only body, which is untouched from here on -- collecting raw image bytes.
      loaded: list[tuple[bytes, np.ndarray, tuple[int, int, int], int]] = []
      try:
        images = extract_images(body["messages"])
        if images and (self.server.vision is None or self.server.image_pad_id is None):
          raise ImageError("start the server with --mmproj", code="vision_unavailable")
        video_texts: list[str] = []
        for data in images:
          if isinstance(data, VideoBytes):
            if self.server.video_pad_id is None: raise ImageError("no <|video_pad|> token in this tokenizer", code="video_unavailable")
            vp = self.server.video_params
            pairs, grid, stamps = load_video(data, *vp)
            key = image_hash(data) + repr(vp).encode()  # the state-cache identity: the bytes and the sampling parameters
            loaded += [(image_hash(key + str(i).encode()), p, grid, self.server.video_pad_id) for i, p in enumerate(pairs)]
            video_texts.append("".join(f"<{t:.1f} seconds>{VIDEO_PLACEHOLDER}" for t in stamps))
            continue
          patches, grid = load_image(data, self.server.vision_max_pixels, self.server.vision_min_pixels)
          loaded.append((image_hash(data), patches, grid, self.server.image_pad_id))  # type: ignore[arg-type]
        if video_texts: expand_video_placeholders(body["messages"], video_texts)
      except ImageError as e:
        return self._send_error(400, image_error_response(str(e), e.code))
      kwargs = template_kwargs(body, QWEN4_EFFORT_LEVELS if getattr(self.server, "qwen4", False) else EFFORT_LEVELS)
      if self.server.threaded:
        req = _QueuedRequest(self, body, loaded, kwargs, request_st)
        self.server.waiting.put(req)
        first = _next_item(req)
        if first is None: return
        if first[0] == "http_error": return self._send_error(*first[1])
        if body.get("stream"): self.stream_json(_iter_queued(req, first))
        else:
          out: list[str] = []
          reasoning: list[str] = []
          tool_calls: list[dict] = []
          finish_reason, last_chunk = "stop", typing.cast(dict|None, None)
          item: tuple[str, typing.Any]|None = first
          try:
            while item is not None:
              kind, payload = item
              if kind == "http_error": return self._send_error(*payload)
              last_chunk = payload
              finish_reason = _accumulate_chunk(payload, out, reasoning, tool_calls, finish_reason)
              item = _next_item(req)
            if last_chunk is None or req.cancelled.is_set(): return
            try: self.send_data(_finish_completion(out, reasoning, tool_calls, finish_reason, last_chunk))
            except (BrokenPipeError, ConnectionResetError): pass
          finally:
            req.cancelled.set()
        return

      res = self._prepare_chat(body, loaded, kwargs, request_st)
      if isinstance(res, tuple): return self._send_error(*res)
      chunks = res
      if body.get("stream"): self.stream_json(chunks)
      else:
        out, reasoning, tool_calls, finish_reason, last_chunk = [], [], [], "stop", None
        for c in chunks:
          last_chunk = c
          finish_reason = _accumulate_chunk(c, out, reasoning, tool_calls, finish_reason)
        if last_chunk is not None:
          try: self.send_data(_finish_completion(out, reasoning, tool_calls, finish_reason, last_chunk))
          except (BrokenPipeError, ConnectionResetError): pass
    elif self.path == "/api/v1/models/load":  # T4.80: LM Studio's load probe -- a no-op, the model is always loaded
      if not self.server.threaded: stderr_log(f"{self.path}  {colored('--', 'BLACK')}  ")
      self.send_data(json.dumps({"status":"loaded", "model":self.server.model_name, "context_length":self.server.model.max_context}).encode())
    else:
      # a clean 404, not an exception: local tooling probes other servers' APIs on this port (Ollama's /api/show and
      # friends), and raising here tears down the connection and spams a traceback per probe
      if not self.server.threaded: stderr_log(f"{self.path}  {colored('--', 'BLACK')}  ")
      self._send_error(404, {"error": {"message": f"unknown path {self.path}", "type": "invalid_request_error"}})

# T4.106: dropping an evicted snapshot dict only drops tinygrad's OWN references -- the size-keyed LRUAllocator
# (tinygrad/device.py) still holds every freed buffer in self.cache, and unified-memory METAL (STATE_CACHE_DEVICE=METAL
# in production) never hits the RuntimeError/MemoryError that would make LRUAllocator.alloc() call free_cache() on its
# own. Left alone, a long session's differently-sized evicted snapshots pile up in that cache forever (28 GB / 24 GB
# swapped, observed 2026-09-11). Flush ONLY STATE_CACHE_DEVICE's LRU cache right after an eviction -- snapshot buffers
# are the only thing ever cloned onto that device (model.py's snapshot_state), so this can't touch anything else.
# Deliberately NOT every opened device: the NV card's own LRU cache holds hot buffers the live model reuses every
# decode step (that's the whole point of LRU=1), and flushing it there would force reallocation and cost real
# tok/s -- exactly the throughput hit the blunter global LRU=0 mitigation already causes. When STATE_CACHE_DEVICE
# is unset, snapshot buffers stay on each block's own live device (T4.99) and this is a no-op -- out of scope here.

SPLICE_TURNS = getenv("SPLICE_TURNS", 8)

def splice_from_turns(turns, rendered:str, messages:list[dict], render:typing.Callable[[list[dict], bool], str],
                      tok:SimpleTokenizer) -> list[int]|None:
  """T4.118: splice against EVERY remembered conversation's last turn, longest first -- agents time-sharing the server interleave,
  so this conversation's record is often not the most recent one. Without it the returning agent's history re-encodes plainly,
  no longer extends its own (spliced) state-cache snapshot, and resumes far back (2026-10-02: a 20k-token re-read, 4 min)."""
  for last in sorted(turns, key=lambda r: len(r[0]), reverse=True):
    if rendered.startswith(last[0]) and (ids := splice_ids(last, rendered, messages, render, tok)) is not None: return ids
  return None

def _free_state_cache_lru() -> None:
  if STATE_CACHE_DEVICE and isinstance(alloc := Device[STATE_CACHE_DEVICE].allocator, LRUAllocator): alloc.free_cache()

class LLMServer(socketserver.ThreadingMixIn, TCPServerWithReuse):
  request_queue_size = 128  # T4.119: socketserver's 5 overflowed while one long request ran -> macOS dropped new connects after 7.8 s
  daemon_threads = True
  block_on_close = False
  def __init__(self, server_address:tuple, model:Transformer, model_name:str, tok:SimpleTokenizer, template:typing.Any,
               mtp:bool=False, spec_k:int=SPEC_TOKENS, state_cache_mb:int=0, vision:VisionEncoder|None=None,
               threaded:bool|None=None):
    self.model, self.model_name, self.tok, self.template = model, model_name, tok, template
    self.mtp, self.spec_k = mtp, spec_k  # T4.65: --mtp/SPEC_TOKENS -- see Handler.run_model's use_spec
    self.qwen4 = isinstance(hc := getattr(model, "hc", 0), int) and hc > 0  # Q4.3a: qwen4exp (hyper-connection streams): efforts, sampling
    self.last: tuple[str, list[int], int, list[int]]|None = None  # (rendered prompt, ids, message count, generated ids) of the last completed request
    self.turns: collections.deque = collections.deque(maxlen=SPLICE_TURNS)  # T4.118: last turn of each recent conversation
    # T4.67: cross-session state cache -- self.last above only ever remembers ONE (the most recent) sequence;
    # this keyed, MB-capped, LRU dict lets a later request reuse ANY previously-snapshotted sequence whose
    # tokens it exactly extends, not just the immediately preceding one. Default 0 = off (byte-identical to
    # pre-T4.67 -- see Handler.run_model); pass state_cache_mb=STATE_CACHE_MB (or cli.py's --state-cache) to enable.
    self.state_cache_mb = state_cache_mb
    self.snapshots: collections.OrderedDict[tuple[int, ...], dict] = collections.OrderedDict()  # insertion/touch order == LRU order
    # T5.4: --mmproj wiring (VISION_DESIGN.md section 2.4) -- vision is None unless cli.py's --mmproj loaded a VisionEncoder.
    # image_pad_id is resolved ONCE here, not per-request: None (no --mmproj, or "<|image_pad|>" isn't a single token in this
    # tokenizer) makes every image_url request 400 vision_unavailable in do_POST, same as vision being None does.
    self.vision = vision
    self.vision_max_pixels = int(os.environ.get("VISION_MAX_PIXELS") or DEFAULT_MAX_PIXELS)
    # small pictures are upscaled to at least this many pixels (1024 px per image token); llama.cpp's --image-min-tokens analogue
    self.vision_min_pixels = int(os.environ.get("VISION_MIN_PIXELS") or MIN_PIXELS)
    try: pad_ids = tok.encode("<|image_pad|>") if tok is not None else []
    except Exception: pad_ids = []
    # a tok stub whose .encode isn't configured for real ids (test/null/*'s bare Mock()) degrades to vision off, not a crash --
    # same outcome as a real tokenizer where "<|image_pad|>" isn't exactly one id.
    self.image_pad_id = pad_ids[0] if isinstance(pad_ids, list) and len(pad_ids) == 1 else None
    try: pad_ids = tok.encode("<|video_pad|>") if tok is not None else []
    except Exception: pad_ids = []
    self.video_pad_id = pad_ids[0] if isinstance(pad_ids, list) and len(pad_ids) == 1 else None
    # Q4.3d: (fps, max frames (even, >= 2), per-frame pixel budget, min pixels) -- a default clip is <= 16 pairs x 196 tokens
    self.video_params = (float(os.environ.get("VIDEO_FPS") or 2.0), max(2, int(os.environ.get("VIDEO_MAX_FRAMES") or 32)) // 2 * 2,
                         int(os.environ.get("VIDEO_MAX_PIXELS") or 200_704), MIN_PIXELS)
    self.threaded = bool(SERVE_THREADS.value) if threaded is None else threaded
    self.waiting: queue.Queue[_QueuedRequest|None] = queue.Queue()
    self._worker_thread: threading.Thread|None = None
    self._worker_done = threading.Event()
    self._worker_done.set()
    self._pending_snapshot: tuple[list[int], bool, dict]|None = None
    self._shadow_cache = _ShadowViewCache()
    super().__init__(server_address, Handler)

  def process_request(self, request, client_address):
    if self.threaded: return super().process_request(request, client_address)
    return TCPServerWithReuse.process_request(self, request, client_address)

  def _run_queued(self, req:_QueuedRequest) -> None:
    if req.gone():
      stderr_log(f"{req.handler.path}  {colored('--', 'BLACK')}  {colored('cancelled while queued', 'yellow')}\n")
      req.out.put(None)
      return
    chunks: typing.Generator[dict, None, None]|None = None
    try:
      wait_s = time.perf_counter() - req.queued_at
      res = req.handler._prepare_chat(req.body, req.loaded, req.kwargs, req.request_st, wait_s=wait_s)
      if isinstance(res, tuple):
        req.out.put(("http_error", res))
        return
      chunks = res
      for c in chunks:
        if req.gone(): break
        req.out.put(("chunk", c))
    except Exception as e:
      traceback.print_exc()
      req.out.put(("http_error", (500, {"error": {"message": str(e), "type": "server_error"}})))
    finally:
      if chunks is not None: chunks.close()
      req.out.put(None)
      self.commit_pending_snapshot()

  def serve_forever(self, poll_interval:float=0.5) -> None:
    if not self.threaded: return super().serve_forever(poll_interval)
    self._worker_thread = threading.current_thread()
    self._worker_done.clear()
    accept_thread = threading.Thread(target=super().serve_forever, args=(poll_interval,), daemon=True)
    accept_thread.start()
    try:
      while (req := self.waiting.get()) is not None: self._run_queued(req)
    finally:
      super().shutdown()
      accept_thread.join(timeout=5)
      self._worker_done.set()

  def shutdown(self) -> None:
    super().shutdown()
    if self.threaded:
      self.waiting.put(None)
      if self._worker_thread is not None and threading.current_thread() is not self._worker_thread:
        self._worker_done.wait(timeout=5)

  def find_snapshot(self, ids:list[int]) -> dict|None:
    """The longest stored snapshot whose tokens are an exact prefix of `ids` (snapshot_matches), touched for
    LRU on a hit. None if no stored snapshot applies."""
    best_key = max((k for k in self.snapshots if snapshot_matches(self.snapshots[k], ids)), key=len, default=None)
    if best_key is None: return None
    self.snapshots.move_to_end(best_key)
    return self.snapshots[best_key]

  def stage_snapshot(self, ids:list[int], one_shot:bool=False, boundary:bool=True) -> None:
    """AG.7 (STATE_CACHE_DEFER=1): run the cap/pin eligibility checks up front, then stage only the mutable GDN
    boundary states on-device (model.snapshot_gdn). Falls back to synchronous store_snapshot when STATE_CACHE_DEFER=0
    or the model doesn't implement snapshot_gdn (Mock tests)."""
    if one_shot: return
    if not STATE_CACHE_DEFER.value or not hasattr(self.model, "snapshot_gdn"):
      self.store_snapshot(ids, one_shot, boundary=boundary)
      return
    key = tuple(ids)
    if key in self.snapshots:
      self.snapshots.move_to_end(key)
      return
    cap = self.state_cache_mb * 1024 * 1024
    if self.snapshots:
      if (est := snapshot_nbytes_for(next(iter(self.snapshots.values())), len(ids))) > cap:
        stderr_log(f"{colored(f'state cache: skip {len(ids)}-token snapshot (~{est>>20} MB > cap)', 'yellow')}  {colored('--', 'BLACK')}  ")
        return
      eff_boundary = boundary or (bool(STATE_CACHE_SUPERSEDE) and any(
        self.snapshots[k].get("boundary", True) for k, v in self.snapshots.items()
        if not v.get("prefix") and len(k) < len(key) and key[:len(k)] == k))
      pinned = sum(snapshot_nbytes(v) for k, v in self.snapshots.items()
                   if not (eff_boundary or not v.get("boundary", True))
                   and not (STATE_CACHE_SUPERSEDE and not v.get("prefix") and len(k) < len(key) and key[:len(k)] == k))
      if pinned + est > cap:
        stderr_log(f"{colored(f'state cache: skip {len(ids)}-token snapshot (boundary pinned)', 'yellow')}  {colored('--', 'BLACK')}  ")
        return
    assert self._pending_snapshot is None, "stage_snapshot: previous deferred snapshot was not committed"
    try: staged = self.model.snapshot_gdn()
    except MemoryError as e:
      stderr_log(f"{colored(f'state cache: deferred stage dropped ({str(e)[:50]})', 'yellow')}  {colored('--', 'BLACK')}  ")
      return
    self._pending_snapshot = (list(ids), boundary, staged)

  def commit_pending_snapshot(self) -> None:
    """AG.7/AG.12: complete and store any pending deferred snapshot before the next request can touch live caches."""
    pending, self._pending_snapshot = self._pending_snapshot, None
    if pending is None: return
    ids, boundary, staged = pending
    t_snap = time.perf_counter()
    try: self.store_snapshot(ids, boundary=boundary, _staged=staged)
    finally:
      if hasattr(self.model, "release_staged_snapshot"): self.model.release_staged_snapshot(staged)
      if isinstance(gdn := staged.get("gdn"), dict): gdn.clear()
    if (t_snap := time.perf_counter() - t_snap) > 0.5: stderr_log(f"snap_defer:{t_snap:5.1f}s\n")

  def store_snapshot(self, ids:list[int], one_shot:bool=False, boundary:bool=True, prefix:bool=False, _staged:dict|None=None) -> None:
    """Snapshot self.model's current state -- assumed to have just finished prefilling exactly `ids` (see
    Handler.run_model) -- under key tuple(ids), LRU-evicting the oldest entries to stay under state_cache_mb
    (always keeping at least the just-stored entry, even if it alone exceeds the cap).
    T4.96 two tiers: a `boundary` snapshot (the request did NOT extend the live cache -- a new session or a new user turn; the
    one that bridges the next user message) is pinned: a tool-loop step's snapshot (boundary=False, only ever useful to a retry
    of that exact prompt) is stored when it fits beside the pinned ones and is evicted first, but never displaces a boundary one;
    a boundary snapshot evicts anything older."""
    # T5.7c (2026-09-06): image requests are one-shot auxiliary calls (screenshot analysis) that are never continued, yet each
    # snapshot carries the ~150 MB fixed DeltaNet state; five of them ate the 3090's headroom, the 46k-token session snapshot
    # then OOM'd and the whole cache was dropped -> a 41-minute re-prefill. Don't cache them.
    if one_shot: return
    key = tuple(ids)
    if key in self.snapshots:
      self.snapshots.move_to_end(key)
      return
    cap = self.state_cache_mb * 1024 * 1024
    # T5.7: a snapshot is allocated on the model's devices and the 3090 has only a few hundred MB of headroom once the vision
    # jit families are up. 2026-09-05: a 39k-token Telegram session's ~0.8 GB snapshot OOM'd on NV *before the first token was
    # streamed*, Hermes saw an empty response and re-ran the 4-minute prefill four times. So: (1) predict the size from an
    # existing snapshot's bytes-per-token and skip sequences that could never fit the cap; (2) evict BEFORE allocating so the
    # old and new snapshots never coexist; (3) an allocation failure drops the cache and the request continues uncached.
    if self.snapshots:
      # T4.96: don't bind the oldest snapshot to a name -- an unreleased reference survived the evict loop and
      # the allocation below, so the freed cap was never actually free (every store OOM'd past one full snapshot).
      if (est := snapshot_nbytes_for(next(iter(self.snapshots.values())), len(ids))) > cap:
        stderr_log(f"{colored(f'state cache: skip {len(ids)}-token snapshot (~{est>>20} MB > cap)', 'yellow')}  {colored('--', 'BLACK')}  ")
        return
      if STATE_CACHE_SUPERSEDE and (old := [k for k, v in self.snapshots.items() if not v.get("prefix") and len(k) < len(key) and key[:len(k)] == k]):
        boundary = boundary or any(self.snapshots[k].get("boundary", True) for k in old)   # inherit the pin it replaces
        for k in old: self.snapshots.pop(k)
        _free_state_cache_lru()  # T4.106
      total = sum(snapshot_nbytes(v) for v in self.snapshots.values())
      # LRU-first, but only what this store may displace: a tool-loop snapshot never evicts a pinned boundary one (T4.96)
      evicted = False
      for k in [k for k, v in self.snapshots.items() if boundary or not v.get("boundary", True)]:
        if total + est <= cap: break
        total -= snapshot_nbytes(self.snapshots.pop(k))
        evicted = True
      if evicted: _free_state_cache_lru()  # T4.106: return the just-dropped snapshot's device buffers to the OS
      if total + est > cap:
        stderr_log(f"{colored(f'state cache: skip {len(ids)}-token snapshot (boundary pinned)', 'yellow')}  {colored('--', 'BLACK')}  ")
        return
    try: snap = self.model.finish_snapshot(_staged) if _staged is not None else self.model.snapshot_state()
    except MemoryError as e:
      self.snapshots.clear()
      _free_state_cache_lru()  # T4.106: same as above -- every dropped snapshot's buffers must actually be freed
      stderr_log(f"{colored(f'state cache: snapshot dropped ({str(e)[:50]}), cache cleared', 'yellow')}  {colored('--', 'BLACK')}  ")
      return
    snap["boundary"], snap["prefix"] = boundary, prefix
    self.snapshots[key] = snap
    total = sum(snapshot_nbytes(v) for v in self.snapshots.values())
    evicted = False
    while total > cap and len(self.snapshots) > 1:  # the estimate undershot: same tier rule as above
      victims = [k for k, v in self.snapshots.items() if k != key and (boundary or not v.get("boundary", True))]
      if not victims:
        if not boundary:  # only pinned boundary snapshots remain: the tool-loop one itself goes
          self.snapshots.pop(key)
          evicted = True
        break
      total -= snapshot_nbytes(self.snapshots.pop(victims[0]))
      evicted = True
    if evicted: _free_state_cache_lru()  # T4.106
