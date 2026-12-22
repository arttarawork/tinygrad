import os
import unittest.mock
# T5.4 (VISION_DESIGN.md section 2.1/2.4): server/CLI vision wiring -- pure-function unit tests plus a couple of
# HTTP-level 400/capability checks in the T4.80 TestLMStudioShim style (test/unit/test_llm_server.py). No real
# model/encoder: stubs only.
import base64, importlib.util, io, pathlib, shutil, subprocess, tempfile, unittest
from types import SimpleNamespace
from unittest import mock
from tinygrad.llm.image import hash_ids, image_hash
from tinygrad.llm.serve import (ImageError, IMAGE_PLACEHOLDER, LLMServer, VIDEO_PLACEHOLDER, VideoBytes, expand_image_pads,
                                expand_video_placeholders, extract_images, lmstudio_models_payload, load_image, load_video)

VOCAB = 151936  # Qwen3.6's real vocab size -- big enough that hash_ids' modulo behaves like it does in production

class TestExpandImagePads(unittest.TestCase):
  def test_single_image_all_hash_no_pad(self):
    digest = image_hash(b"img-a")
    out, spans = expand_image_pads([1, 2, 999, 3], 999, [(digest, 6, (1, 4, 4))], VOCAB)
    run = hash_ids(digest, VOCAB)[:6]  # min(8, 6) == 6: every id in the run is hash-derived, no pad left
    self.assertEqual(out, [1, 2, *run, 3])
    self.assertEqual(spans, [(2, 6, (1, 4, 4))])

  def test_single_image_eight_hash_then_pad(self):
    digest = image_hash(b"img-b")
    out, spans = expand_image_pads([999], 999, [(digest, 12, (1, 8, 8))], VOCAB)
    self.assertEqual(out, hash_ids(digest, VOCAB)[:8] + [999] * 4)  # min(8, 12) == 8: 8 hash ids then 4 pad ids
    self.assertEqual(spans, [(0, 12, (1, 8, 8))])

  def test_two_images_in_order_offsets_account_for_first_expansion(self):
    d1, d2 = image_hash(b"one"), image_hash(b"two")
    out, spans = expand_image_pads([1, 999, 2, 999, 3], 999, [(d1, 6, (1, 4, 4)), (d2, 12, (1, 8, 8))], VOCAB)
    run1, run2 = hash_ids(d1, VOCAB)[:6], hash_ids(d2, VOCAB)[:8] + [999] * 4
    self.assertEqual(out, [1, *run1, 2, *run2, 3])
    self.assertEqual(spans, [(1, 6, (1, 4, 4)), (1 + len(run1) + 1, 12, (1, 8, 8))])

  def test_zero_images_ids_unchanged(self):
    ids = [1, 2, 3]
    out, spans = expand_image_pads(ids, 999, [], VOCAB)
    self.assertEqual(out, ids)
    self.assertEqual(spans, [])

  def test_more_pad_occurrences_than_images_raises(self):
    with self.assertRaises(ImageError):
      expand_image_pads([999, 999], 999, [(image_hash(b"x"), 4, (1, 4, 4))], VOCAB)

  def test_fewer_pad_occurrences_than_images_raises(self):
    with self.assertRaises(ImageError):
      expand_image_pads([1, 2], 999, [(image_hash(b"x"), 4, (1, 4, 4))], VOCAB)

  def test_hash_ids_placement_uses_original_bytes(self):
    data = b"hello image bytes"
    out, _ = expand_image_pads([999], 999, [(image_hash(data), 6, (1, 4, 4))], VOCAB)
    self.assertEqual(out[:6], hash_ids(image_hash(data), VOCAB)[:6])

class TestExtractImages(unittest.TestCase):
  def test_text_and_data_url_and_text_flattened_in_order(self):
    payload = base64.b64encode(b"fake-png-bytes").decode()
    messages = [{"role": "user", "content": [
      {"type": "text", "text": "before "},
      {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
      {"type": "text", "text": " after"},
    ]}]
    images = extract_images(messages)
    self.assertEqual(messages[0]["content"], f"before {IMAGE_PLACEHOLDER} after")
    self.assertEqual(images, [b"fake-png-bytes"])

  def test_bare_string_content_untouched(self):
    messages = [{"role": "user", "content": "just text"}]
    self.assertEqual(extract_images(messages), [])
    self.assertEqual(messages[0]["content"], "just text")

  def test_bare_string_image_url_value(self):
    payload = base64.b64encode(b"abc").decode()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": f"data:image/png;base64,{payload}"}]}]
    self.assertEqual(extract_images(messages), [b"abc"])

  def test_unsupported_url_scheme_raises(self):
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "ftp://host/pic.png"}}]}]
    with self.assertRaises(ImageError):
      extract_images(messages)

@unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow (the CI unit lane has none)")
class TestLoadImage(unittest.TestCase):
  def test_garbage_bytes_is_image_error_not_a_raw_pil_exception(self):
    with self.assertRaises(ImageError):
      load_image(b"not an image, just garbage bytes" * 20, 1_000_000)

class TestVideoPrompt(unittest.TestCase):
  """Q4.3d: the video_url part, the per-pair placeholder text, and mixed image/video pad expansion."""
  def test_video_url_part_flattens_to_the_template_placeholder(self):
    payload = base64.b64encode(b"vid").decode()
    messages = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{payload}"}},
                                             {"type": "text", "text": "which way?"}]}]
    items = extract_images(messages)
    self.assertEqual(messages[0]["content"], f"{VIDEO_PLACEHOLDER}which way?")
    self.assertEqual(items, [b"vid"])
    self.assertIsInstance(items[0], VideoBytes)

  def test_video_url_local_path(self):
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
      f.write(b"local-bytes")
      f.flush()
      with self.assertRaises(ImageError):  # disabled by default
        extract_images([{"role": "user", "content": [{"type": "video_url", "video_url": f.name}]}])
      with unittest.mock.patch.dict(os.environ, {"VIDEO_LOCAL_FILES": "1"}):
        for url in (f.name, "file://" + f.name):
          self.assertEqual(extract_images([{"role": "user", "content": [{"type": "video_url", "video_url": url}]}]), [b"local-bytes"])
    with self.assertRaises(ImageError):
      extract_images([{"role": "user", "content": [{"type": "video_url", "video_url": "/nonexistent/clip.mp4"}]}])

  def test_placeholders_replaced_in_order(self):
    messages = [{"role": "user", "content": f"a {VIDEO_PLACEHOLDER} b"}, {"role": "assistant", "content": "ok"},
                {"role": "user", "content": f"{VIDEO_PLACEHOLDER}{IMAGE_PLACEHOLDER}"}]
    expand_video_placeholders(messages, ["<0.2 seconds>X", "<0.2 seconds>Y<1.2 seconds>Z"])
    self.assertEqual([m["content"] for m in messages], ["a <0.2 seconds>X b", "ok", f"<0.2 seconds>Y<1.2 seconds>Z{IMAGE_PLACEHOLDER}"])

  def test_mixed_image_and_video_pads(self):
    di, d0, d1 = image_hash(b"img"), image_hash(b"pair0"), image_hash(b"pair1")
    items = [(d0, 10, (1, 4, 10), 998), (di, 6, (1, 4, 6), 999), (d1, 10, (1, 4, 10), 998)]
    out, spans = expand_image_pads([1, 998, 2, 999, 998], 999, items, VOCAB)
    self.assertEqual(out, [1, *hash_ids(d0, VOCAB)[:8], 998, 998, 2, *hash_ids(di, VOCAB)[:6], *hash_ids(d1, VOCAB)[:8], 998, 998])
    self.assertEqual([o for o, _, _ in spans], [1, 12, 18])
    with self.assertRaises(ImageError):  # the video item where the prompt has the image pad
      expand_image_pads([999, 998], 999, [items[0], items[1]], VOCAB)

FFMPEG = shutil.which("ffmpeg")
@unittest.skipUnless(FFMPEG and shutil.which("ffprobe") and importlib.util.find_spec("PIL"), "needs the ffmpeg binaries and Pillow")
class TestLoadVideo(unittest.TestCase):
  """Q4.3d: ffmpeg decode + sampling on tiny generated clips; the still-frame pair equals the image path's tower input."""
  def clip(self, d:pathlib.Path, *args:str) -> bytes:
    subprocess.run([str(FFMPEG), "-v", "error", "-y", *args, str(d / "c.mkv")], check=True, timeout=60)
    return (d / "c.mkv").read_bytes()

  def test_sampling_pairs_and_timestamps(self):
    with tempfile.TemporaryDirectory() as td:
      data = self.clip(pathlib.Path(td), "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=3")
    pairs, grid, stamps = load_video(data, 2.0, 32, 4096, 4096)  # 2 fps over 3 s: 6 frames, 3 pairs
    self.assertEqual(grid, (1, 4, 4))
    self.assertEqual([p.shape for p in pairs], [(16, 1536)] * 3)
    self.assertEqual(stamps, [0.25, 1.25, 2.25])
    pairs, _, stamps = load_video(data, 2.0, 4, 4096, 4096)  # capped at 4 frames: the rate drops to 4/3 fps, still spanning the clip
    self.assertEqual(len(pairs), 2)
    self.assertAlmostEqual(stamps[0], 0.375)
    self.assertAlmostEqual(stamps[1], 1.875)

  def test_odd_frame_count_repeats_the_last_frame(self):
    with tempfile.TemporaryDirectory() as td:
      data = self.clip(pathlib.Path(td), "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=2.5")
    pairs, _, stamps = load_video(data, 2.0, 32, 4096, 4096)  # 5 frames -> 3 pairs, the last one frame 4 twice
    self.assertEqual(stamps, [0.25, 1.25, 2.0])
    last = pairs[2].reshape(16, 3, 2, 256)
    self.assertTrue((last[:, :, 0] == last[:, :, 1]).all())

  def test_still_frame_pair_equals_the_image_path(self):
    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(buf, format="PNG")
    with tempfile.TemporaryDirectory() as td:
      (pathlib.Path(td) / "s.png").write_bytes(buf.getvalue())
      data = self.clip(pathlib.Path(td), "-loop", "1", "-framerate", "2", "-i", str(pathlib.Path(td) / "s.png"), "-frames:v", "2",
                       "-c:v", "png", "-pix_fmt", "rgb24")  # lossless, already on the 32-pixel grid: no resize on either path
    pairs, grid, _ = load_video(data, 2.0, 32, 64 * 96, 4096)
    flat, igrid = load_image(buf.getvalue(), 64 * 96, 4096)
    self.assertEqual((len(pairs), grid), (1, igrid))
    np.testing.assert_array_equal(pairs[0], flat)

  def test_garbage_is_invalid_video(self):
    with self.assertRaises(ImageError) as cm: load_video(b"not a video at all" * 50, 2.0, 32, 4096)
    self.assertEqual(cm.exception.code, "invalid_video")

  def test_no_ffmpeg_is_video_unavailable(self):
    with mock.patch("tinygrad.llm.image.shutil.which", return_value=None):
      with self.assertRaises(ImageError) as cm: load_video(b"x", 2.0, 32, 4096)
    self.assertEqual(cm.exception.code, "video_unavailable")

def _dec_mock(probe_json:str):
  """subprocess.run stand-in: the ffprobe call answers `probe_json`; any other call (ffmpeg) is recorded in .decodes."""
  decodes: list = []
  def run(cmd, *a, **k):
    if "ffprobe" in str(cmd[0]): return SimpleNamespace(stdout=probe_json.encode(), stderr=b"", returncode=0)
    decodes.append(cmd)
    return SimpleNamespace(stdout=b"", stderr=b"mock", returncode=1)
  run.decodes = decodes  # type: ignore[attr-defined]
  return run

class TestQ414Hardening(unittest.TestCase):
  """Q4.14: request-path hardening from the port review (no ffmpeg or PIL decoding: mocks only)."""
  def _video(self, url="data:video/mp4;base64,eA=="): return {"type": "video_url", "video_url": {"url": url}}

  # item 1: only the placeholders the server inserted are expanded
  def test_literal_video_placeholder_with_video_part_is_400(self):
    messages = [{"role": "user", "content": [{"type": "text", "text": f"what is {VIDEO_PLACEHOLDER}?"}, self._video()]}]
    extract_images(messages)
    with self.assertRaises(ImageError): expand_video_placeholders(messages, ["<0.5 seconds>X"])

  def test_literal_in_earlier_turn_does_not_take_the_expansion(self):
    messages = [{"role": "user", "content": f"say {VIDEO_PLACEHOLDER}"}, {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [self._video()]}]
    extract_images(messages)
    with self.assertRaises(ImageError): expand_video_placeholders(messages, ["<0.5 seconds>X"])
    self.assertEqual(messages[0]["content"], f"say {VIDEO_PLACEHOLDER}")

  # item 2: decoder exceptions and probed numbers
  @unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow")
  def test_decoder_exceptions_are_image_errors(self):
    from PIL import Image
    for exc in (Image.DecompressionBombError("bomb"), SyntaxError("png"), EOFError("eof")):
      with mock.patch("tinygrad.llm.serve.preprocess", side_effect=exc):
        with self.assertRaises(ImageError, msg=repr(exc)): load_image(b"x", 1_000_000)

  @unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "needs the ffmpeg binaries")
  def test_bad_probe_numbers_are_invalid_video(self):
    bad = ['{"streams":[{"width":0,"height":64}],"format":{"duration":"1.0"}}', '{"streams":[{"width":-4,"height":64}]}',
           '{"streams":[{"width":null,"height":64}]}', '[]', 'null',
           '{"streams":[{"width":64,"height":64}],"format":{"duration":"nan"}}',
           '{"streams":[{"width":64,"height":64}],"format":{"duration":"inf"}}',
           '{"streams":[{"width":64,"height":64}],"format":{"duration":"-3"}}',
           '{"streams":[{"width":64,"height":64}],"format":{"duration":"1e30"}}']
    for js in bad:
      run = _dec_mock(js)
      with mock.patch("tinygrad.llm.image.subprocess.run", run):
        with self.assertRaises(ImageError, msg=js) as cm: load_video(b"x" * 100, 2.0, 32, 4096)
      self.assertEqual(cm.exception.code, "invalid_video", js)
      self.assertEqual(run.decodes, [], js)  # ffmpeg never asked to decode

  def test_null_duration_is_unknown_and_avi_is_refused(self):
    # G2 follow-up: "duration": null is an unknown duration (the clip goes on to the decoder; float(None) was an unhandled TypeError);
    # avi is off the container allowlist
    probe = '{"streams":[{"width":64,"height":64}],"format":{"format_name":"%s","duration":%s}}'
    for fmt, dur, decoded in (("matroska,webm", "null", 1), ("avi", '"1.0"', 0)):
      run = _dec_mock(probe % (fmt, dur))
      with mock.patch("tinygrad.llm.image.subprocess.run", run):
        with self.assertRaises(ImageError, msg=fmt): load_video(b"x" * 100, 2.0, 32, 4096)  # the mock's decoder fails: still a 400
      self.assertEqual(len(run.decodes), decoded, fmt)

  # item 3: malformed content parts
  def test_malformed_content_parts_are_image_errors(self):
    bad = [["just a string"], [{"type": "text", "text": 5}], [{"type": "image_url"}], [{"type": "image_url", "image_url": {}}],
           [{"type": "image_url", "image_url": {"url": 5}}], [{"type": "image_url", "image_url": None}], [{"type": "video_url"}],
           [{"type": "video_url", "video_url": {}}], [{"type": "video_url", "video_url": {"url": None}}], [None], [7]]
    for content in bad:
      with self.assertRaises(ImageError, msg=repr(content)): extract_images([{"role": "user", "content": content}])

  # item 4: top_k / top_p
  def test_non_numeric_top_is_value_error(self):
    from tinygrad.llm.serve import request_top
    for k, v in (("top_k", "abc"), ("top_p", "abc"), ("top_k", [1]), ("top_p", {"a": 1})):
      with self.assertRaises(ValueError, msg=f"{k}={v!r}"): request_top({k: v}, True, True)

  def test_temperature_and_presence_penalty_null_or_bad(self):
    # G2 follow-up: JSON null means unset (the default), anything non-numeric is a ValueError (the handler's 400), never a TypeError
    from tinygrad.llm.serve import request_temperature, request_presence_penalty
    self.assertEqual(request_temperature({"temperature": None}, True, True), request_temperature({}, True, True))
    self.assertEqual(request_presence_penalty({"presence_penalty": None}, False), request_presence_penalty({}, False))
    self.assertEqual((request_temperature({"temperature": "0.25"}, True), request_presence_penalty({"presence_penalty": 1}, True)), (0.25, 1.0))
    for v in ("hot", [1], {"a": 1}):
      with self.assertRaises(ValueError, msg=repr(v)): request_temperature({"temperature": v}, True)
      with self.assertRaises(ValueError, msg=repr(v)): request_presence_penalty({"presence_penalty": v}, True)

  # item 5: container allowlist + protocol whitelist
  @unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "needs the ffmpeg binaries")
  def test_playlist_body_is_not_decoded(self):
    body = b"#EXTM3U\n#EXTINF:1,\nfile:///etc/hosts\n"
    probe = '{"streams":[{"width":64,"height":64}],"format":{"duration":"1.0","format_name":"hls"}}'
    run = _dec_mock(probe)
    with mock.patch("tinygrad.llm.image.subprocess.run", run):
      with self.assertRaises(ImageError) as cm: load_video(body, 2.0, 32, 4096)
    self.assertEqual(cm.exception.code, "invalid_video")
    self.assertEqual(run.decodes, [])

  @unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "needs the ffmpeg binaries")
  def test_ffprobe_and_ffmpeg_get_the_protocol_whitelist(self):
    calls: list = []
    def run(cmd, *a, **k):
      calls.append(cmd)
      if "ffprobe" in str(cmd[0]):
        js = '{"streams":[{"width":64,"height":64}],"format":{"duration":"1.0","format_name":"matroska,webm"}}'
        return SimpleNamespace(stdout=js.encode(), stderr=b"", returncode=0)
      return SimpleNamespace(stdout=b"", stderr=b"mock", returncode=1)
    with mock.patch("tinygrad.llm.image.subprocess.run", run):
      with self.assertRaises(ImageError): load_video(b"x" * 100, 2.0, 32, 4096)
    self.assertEqual(len(calls), 2)
    for c in calls: self.assertEqual(c[c.index("-protocol_whitelist") + 1], "file")

  # item 6: data: URL honours max_bytes
  def test_data_url_over_max_bytes_is_rejected_before_decoding(self):
    from tinygrad.llm.serve import _fetch_image_url
    url = "data:image/png;base64," + base64.b64encode(b"x" * 3000).decode()
    with mock.patch("base64.b64decode") as dec:
      with self.assertRaises(ImageError): _fetch_image_url(url, 1000)
      dec.assert_not_called()
    self.assertEqual(_fetch_image_url(url, 3000), b"x" * 3000)

class TestLmstudioVisionCapability(unittest.TestCase):
  def test_no_vision_key_by_default(self):
    self.assertNotIn("vision", lmstudio_models_payload("tiny", 32)["models"][0]["capabilities"])

  def test_vision_true_adds_capability(self):
    self.assertIs(lmstudio_models_payload("tiny", 32, vision=True)["models"][0]["capabilities"]["vision"], True)

class _HTTPCase(unittest.TestCase):
  # shared live-server harness, T4.80 TestLMStudioShim style (test/unit/test_llm_server.py)
  def _run(self, server, method, path, body=None):
    import json, threading, time, urllib.error, urllib.request
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.1)
    try:
      data = json.dumps(body).encode() if body is not None else None
      req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                   headers={"Content-Type": "application/json"} if data else {})
      try:
        with urllib.request.urlopen(req, timeout=5) as resp: return resp.status, json.loads(resp.read())
      except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
    finally:
      server.shutdown()
      server.server_close()

class TestVisionUnavailable(_HTTPCase):
  def test_image_request_without_mmproj_is_400_vision_unavailable(self):
    tok = SimpleNamespace(encode=lambda s: [123] if s == "<|image_pad|>" else [1])
    server = LLMServer(("127.0.0.1", 0), model=SimpleNamespace(max_context=32), model_name="tiny", tok=tok, template=None, vision=None)
    body = {"model": "tiny", "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]}]}
    status, resp = self._run(server, "POST", "/v1/chat/completions", body)
    self.assertEqual(status, 400)
    self.assertEqual(resp["error"]["code"], "vision_unavailable")

  def test_undecodable_video_is_400_invalid_video(self):
    tok = SimpleNamespace(encode=lambda s: {"<|image_pad|>": [123], "<|video_pad|>": [124]}.get(s, [1]))
    server = LLMServer(("127.0.0.1", 0), model=SimpleNamespace(max_context=32), model_name="tiny", tok=tok, template=None,
                       vision=SimpleNamespace())
    body = {"model": "tiny", "messages": [{"role": "user", "content": [
      {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"garbage" * 30).decode()}}]}]}
    status, resp = self._run(server, "POST", "/v1/chat/completions", body)
    self.assertEqual(status, 400)
    self.assertIn(resp["error"]["code"], ("invalid_video", "video_unavailable"))  # the latter on a machine without ffmpeg

class TestModelsEndpointVisionCapability(_HTTPCase):
  def test_get_models_reports_vision_true_when_encoder_loaded(self):
    server = LLMServer(("127.0.0.1", 0), model=SimpleNamespace(max_context=32), model_name="tiny", tok=None, template=None,
                       vision=SimpleNamespace())  # do_GET only checks `is not None`, never calls the encoder
    status, payload = self._run(server, "GET", "/api/v1/models")
    self.assertEqual(status, 200)
    self.assertIs(payload["models"][0]["capabilities"]["vision"], True)

if __name__ == '__main__':
  unittest.main()
