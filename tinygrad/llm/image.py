# T5.1 (VISION_DESIGN.md section 2.1): turns raw image bytes into the exact patch vectors and grid shape the
# Qwen3.5/3.6 vision encoder (T5.2) expects -- HF `Qwen2VLImageProcessor` semantics, reimplemented here (no
# transformers/torch dependency on the serving path). Kept numpy/PIL-free at import time like the rest of
# tinygrad/llm (T4.65): both are imported lazily inside the functions that need them.
from __future__ import annotations
import hashlib, io, json, math, shutil, subprocess, tempfile
from typing import TYPE_CHECKING
if TYPE_CHECKING: import numpy as np

PATCH = 16              # ViT patch side, pixels
MERGE = 2               # spatial_merge_size: 2x2 patches merge into one visual token
TEMPORAL = 2            # temporal_patch_size: a still image is duplicated to a 2-frame clip
FACTOR = PATCH * MERGE  # 32: smart_resize rounds both sides to a multiple of this
MIN_PIXELS = 65536
DEFAULT_MAX_PIXELS = 1_003_520
MEAN = 0.5
STD = 0.5

def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 1_003_520) -> tuple[int, int]:
  """Qwen2-VL's resize policy (HF `Qwen2VLImageProcessor.smart_resize`), verbatim: round both sides to the
  nearest multiple of `factor`, then grow or shrink (rounding to stay on the `factor` grid) until the pixel
  count lands in [min_pixels, max_pixels]. Uses Python's `round` (banker's rounding) exactly like the
  reference -- do not swap in a different rounding rule, it would shift dimensions on exact .5 boundaries."""
  if max(height, width) / min(height, width) > 200:
    raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
  h_bar = max(factor, round(height / factor) * factor)
  w_bar = max(factor, round(width / factor) * factor)
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return h_bar, w_bar

def preprocess(data: bytes, max_pixels: int = DEFAULT_MAX_PIXELS, min_pixels: int = MIN_PIXELS) -> tuple[np.ndarray, tuple[int, int, int]]:
  """Bytes -> (flat patch vectors, grid). `flat` is (n_patches, 3*TEMPORAL*PATCH*PATCH) == (n_patches, 1536)
  float32, ready to feed the vision encoder's patch-embed matmul; `grid` is (grid_t, grid_h, grid_w) in patch
  units (grid_t is always 1 -- a still image, no video).

  Patch order is MERGE-WINDOW-MAJOR, not raster: consecutive rows of `flat` are the 4 patches of one 2x2
  merge window, i.e. row index decomposes (row-major) as (bh, bw, mh, mw) with patch position
  (ph, pw) = (bh*MERGE + mh, bw*MERGE + mw) -- bh/bw range over the merge-window grid (grid_h/MERGE,
  grid_w/MERGE), mh/mw range over {0, 1}. T5.2's position embedding and 2-D RoPE are built to match this
  order; do not reorder to raster without updating that side too.

  Each 1536-length row is itself flattened in (channel, temporal, y, x) order (channel slowest, x fastest):
  row[((c*TEMPORAL + t)*PATCH + y)*PATCH + x] == norm[c, t, ph*PATCH + y, pw*PATCH + x], where `norm` is the
  normalized CHW image duplicated along a new leading temporal axis of size TEMPORAL."""
  import numpy as np
  from PIL import Image
  img = Image.open(io.BytesIO(data)).convert("RGB")
  width, height = img.size
  h_bar, w_bar = smart_resize(height, width, factor=FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)
  img = img.resize((w_bar, h_bar), resample=Image.Resampling.BICUBIC)
  arr = np.asarray(img, dtype=np.float32) / 255.0   # (h_bar, w_bar, 3) in [0, 1]
  arr = (arr - MEAN) / STD                          # normalize to roughly [-1, 1]
  arr = arr.transpose(2, 0, 1)                      # CHW: (3, h_bar, w_bar)
  return _patches(np.stack([arr, arr], axis=0))     # temporal duplicate: (TEMPORAL, 3, h_bar, w_bar)

def _patches(arr:np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
  """(TEMPORAL, 3, h, w) normalized frames -> preprocess's (flat, grid) layout (see there)."""
  import numpy as np
  grid_t, grid_h, grid_w = 1, arr.shape[2] // PATCH, arr.shape[3] // PATCH
  patches = arr.reshape(grid_t, TEMPORAL, 3, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH)
  patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
  flat = patches.reshape(grid_t * grid_h * grid_w, 3 * TEMPORAL * PATCH * PATCH).astype(np.float32)
  return flat, (grid_t, grid_h, grid_w)

def n_visual_tokens(grid: tuple[int, int, int]) -> int:
  """Number of merged visual tokens (post 2x2 merge) a (grid_t, grid_h, grid_w) patch grid produces."""
  grid_t, grid_h, grid_w = grid
  return grid_t * (grid_h // MERGE) * (grid_w // MERGE)

def image_hash(data: bytes) -> bytes:
  """sha256 of the raw image bytes -- identifies an image for the id-expansion trick in VISION_DESIGN.md
  section 2.1 and for state-cache prefix matching."""
  return hashlib.sha256(data).digest()

def hash_ids(digest: bytes, vocab_size: int, n: int = 8) -> list[int]:
  """First `n` 4-byte big-endian chunks of `digest`, each folded into a valid vocab id. Used to make the
  leading ids of an expanded image_pad run depend on the image, so two prompts differing only in image
  content differ in token ids too (see VISION_DESIGN.md section 2.1)."""
  return [int.from_bytes(digest[4 * j:4 * j + 4], "big") % vocab_size for j in range(n)]

# ffprobe format_name members accepted for video input (mov/mp4 family, matroska/webm, mpegts, gif); hls / concat / image2 / avi are not
VIDEO_FORMATS = {"mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "mpegts", "gif"}
MAX_VIDEO_SECONDS = 86400.0 * 7

def video_pairs(data:bytes, fps:float = 2.0, max_frames:int = 32, max_pixels:int = 200_704,
                min_pixels:int = MIN_PIXELS) -> tuple[list[np.ndarray], tuple[int, int, int], list[float]]:
  """Q4.3d: video bytes -> (one preprocess-layout `flat` per frame pair, the shared (1, gh, gw) grid, each pair's timestamp in seconds).
  Decoded by the ffmpeg binary (frames as raw RGB over a pipe), sampled at `fps` (lowered so the clip yields at most `max_frames`
  frames), each frame scaled by ffmpeg (bicubic) to smart_resize(max_pixels) of the source size. An odd frame count repeats the last
  frame (HF Qwen3-VL pads the same way); a pair's timestamp is the mean of its two frames' (HF `_calculate_timestamps`).
  Raises FileNotFoundError without ffmpeg/ffprobe, ValueError when the clip does not decode."""
  import numpy as np
  ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
  if ffmpeg is None or ffprobe is None: raise FileNotFoundError("video input needs the ffmpeg and ffprobe binaries on PATH")
  with tempfile.NamedTemporaryFile(suffix=".video") as f:  # not a pipe: mp4 with the index at the end needs a seekable input
    f.write(data)
    f.flush()
    probe = subprocess.run([ffprobe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:format=duration,format_name", "-of", "json", f.name], capture_output=True, timeout=60)
    try:
      info = json.loads(probe.stdout)
      width, height = int(info["streams"][0]["width"]), int(info["streams"][0]["height"])
      formats = set(str(info.get("format", {}).get("format_name", "")).split(","))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as e:
      raise ValueError(f"not a video: {probe.stderr.decode(errors='replace')[:200]}") from e
    if width <= 0 or height <= 0: raise ValueError(f"not a video: bad frame size {width}x{height}")
    if not formats & VIDEO_FORMATS: raise ValueError(f"unsupported video container {sorted(formats)}")  # a playlist opens other files
    h_bar, w_bar = smart_resize(height, width, factor=FACTOR, min_pixels=min(min_pixels, max_pixels), max_pixels=max_pixels)
    try: duration = float(info.get("format", {}).get("duration", 0.0))
    except (ValueError, TypeError): duration = 0.0  # absent, "N/A" or null
    if duration != duration or not -1.0 < duration < MAX_VIDEO_SECONDS: raise ValueError(f"not a video: bad duration {duration}")
    # ponytail: an unknown duration keeps `fps` and -frames:v truncates a long clip to its first max_frames frames
    rate = min(fps, max_frames / duration) if duration > 0 else fps
    dec = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-i", f.name, "-an",
                          "-vf", f"fps={rate!r},scale={w_bar}:{h_bar}:flags=bicubic",
                          "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, timeout=600)
  n = len(dec.stdout) // (h_bar * w_bar * 3)
  if dec.returncode != 0 or n == 0: raise ValueError(f"video does not decode: {dec.stderr.decode(errors='replace')[:200]}")
  frames = np.frombuffer(dec.stdout, np.uint8)[:n * h_bar * w_bar * 3].reshape(n, h_bar, w_bar, 3)
  times = [i / rate for i in range(n)]
  if n % TEMPORAL: frames, times = np.concatenate([frames, frames[-1:]]), times + times[-1:]
  arr = ((frames.astype(np.float32) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)  # (frames, 3, h_bar, w_bar), preprocess's arithmetic
  pairs = [_patches(arr[i:i + TEMPORAL]) for i in range(0, len(arr), TEMPORAL)]
  return [p for p, _ in pairs], pairs[0][1], [(times[i] + times[i + TEMPORAL - 1]) / 2 for i in range(0, len(times), TEMPORAL)]
