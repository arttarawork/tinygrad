"""T4.98h: the NV dense-linear decode gemv (tinygrad/llm/kernels/nv_dense.py) for small non-ggml-quantized
Linear layers (e.g. GatedDeltaNet's ssm_alpha/ssm_beta head projections, (5120->48) in Qwen3.8-27B).

Everything here runs WITHOUT a GPU (no DEV=NV, no Device["NV"] opened): kernel UOp graphs are built directly
and, when the nvrtc lane is reachable, rendered+compiled for sm_86 through a CUDARenderer built from a bare
Target spec (mirrors test_llm_nv_quant.py's pattern) -- never via an actual NV device. The dispatch gate (which
needs a real NV device to open for real) is exercised by monkeypatching nv_quant.nv_quant_supported and
nv_dense.nv_f16_gemv, exactly as test_llm_nv_quant.py's own docstring describes for that class of test."""
import functools, re, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, UOp, Context, dtypes, nn
from tinygrad.uop.ops import Ops
from tinygrad.llm.kernels.amd import Linear
from tinygrad.llm.kernels import nv_dense, nv_quant  # module objects: mock.patch.object targets below, and
                                                      # importing nv_quant registers its NV_CUSTOM_QUANT ContextVar
                                                      # (Context(NV_CUSTOM_QUANT=1) KeyErrors otherwise -- amd.py's
                                                      # Linear.__call__ only imports nv_quant lazily, on first call)
from tinygrad.llm.kernels.nv_dense import nv_dense_eligible, nv_f16_gemv, _nv_f16_gemv_kernel, WARP_SIZE, VAL_CHUNK, prepare_dense_weights
from tinygrad.engine.realize import capturing

# ******** pure-numpy transcription of the kernel's lane/accumulation math ********

def _numpy_gemv(w:np.ndarray, x:np.ndarray, in_features:int) -> np.ndarray:
  """Transcribes _nv_f16_gemv_kernel: w (out_features,in_features), x (tokens,in_features) -> (tokens,out_features),
  fp32 accumulate. Walks in_features the same way the kernel's w.reshape((out,per,128))[..., lane*4+j] indexing
  does -- element i*128 + lane*4 + j for i in range(per), lane in range(32), j in range(4) -- so a transposition
  bug in that indexing would show up here as a wrong (or non-bijective) covering of in_features, not just get
  papered over by re-deriving x @ w.T directly."""
  out_features, tokens, per = w.shape[0], x.shape[0], in_features // (WARP_SIZE*VAL_CHUNK)
  wf = w.astype(np.float32).reshape(out_features, per, WARP_SIZE*VAL_CHUNK)
  xf = x.astype(np.float32).reshape(tokens, per, WARP_SIZE*VAL_CHUNK)
  lane_sums = np.zeros((tokens, out_features, WARP_SIZE), dtype=np.float32)
  for lane in range(WARP_SIZE):
    for j in range(VAL_CHUNK):
      lane_sums[:, :, lane] += np.einsum("oi,ti->to", wf[:, :, lane*VAL_CHUNK+j], xf[:, :, lane*VAL_CHUNK+j])
  return lane_sums.sum(-1)  # warp_reduce: sum the 32 per-lane partials

class TestLaneAccumulationMath(unittest.TestCase):
  def test_matches_reference_matmul(self):
    rng = np.random.default_rng(0)
    # T4.122b: 7/31/32 are prefill-shaped (chunk width up to 32) -- the same kernel now covers them, not just decode's 1/4
    for in_features, out_features, tokens in ((5120, 48, 1), (5120, 48, 4), (5120, 48, 7), (5120, 48, 31), (5120, 48, 32),
                                               (128, 8, 3), (256, 16, 1)):
      with self.subTest(in_features=in_features, out_features=out_features, tokens=tokens):
        w = rng.standard_normal((out_features, in_features)).astype(np.float32)
        x = rng.standard_normal((tokens, in_features)).astype(np.float32)
        np.testing.assert_allclose(_numpy_gemv(w, x, in_features), x @ w.T, rtol=1e-3, atol=1e-3)

  def test_padding_rows_does_not_perturb_real_rows(self):
    """nv_f16_gemv's symbolic-token path (T4.122b) pads the activation with zero rows up to the chunk bound and
    shrinks the OUTPUT back down afterward, mirroring nv_gemm.py's nv_wmma_linear. That's only safe because this
    kernel's (token, output row) pairs are independent -- a zero-padded token row's warp never feeds another
    token's reduction (unlike e.g. the fused recurrent scan kernels, where a padded step's state must be a no-op
    by construction). Verify the padded rows the kernel never meant to produce don't change the real ones."""
    rng = np.random.default_rng(1)
    in_features, out_features, real_tokens, chunk = 5120, 48, 7, 32
    w = rng.standard_normal((out_features, in_features)).astype(np.float32)
    x = rng.standard_normal((real_tokens, in_features)).astype(np.float32)
    x_padded = np.zeros((chunk, in_features), dtype=np.float32)
    x_padded[:real_tokens] = x
    np.testing.assert_allclose(_numpy_gemv(w, x_padded, in_features)[:real_tokens], _numpy_gemv(w, x, in_features),
                                rtol=1e-3, atol=1e-3)

# ******** kernel graph construction + sm_86 render/compile ********

class TestKernelGraphAndRender(unittest.TestCase):
  """(in_features, out_features) shapes: the real Qwen3.8-27B ssm_alpha/ssm_beta shape plus a couple of others,
  all satisfying the in_features % 128 == 0 / out_features <= 2048 dispatch gate."""
  SHAPES = ((5120, 48), (2560, 128), (128, 8))

  @staticmethod
  def _build(in_features:int, out_features:int, tokens:int=1, out_dtype=dtypes.float16):
    out = UOp.placeholder((tokens, out_features), out_dtype, slot=0)
    w = UOp.placeholder((out_features*in_features,), dtypes.float16, slot=1)
    x = UOp.placeholder((tokens, in_features), dtypes.float16, slot=2)
    return _nv_f16_gemv_kernel(out, w, x, in_features=in_features, out_features=out_features, tokens=tokens)

  def test_graph_builds_for_qwen_shape_and_others(self):
    # 1/4 = decode; 7/31/32 = prefill-shaped (up to the 32-token chunk width), T4.122b
    for in_features, out_features in self.SHAPES:
      for tokens in (1, 4, 7, 31, 32):
        with self.subTest(in_features=in_features, out_features=out_features, tokens=tokens):
          sink = self._build(in_features, out_features, tokens)
          self.assertEqual(sink.op, Ops.SINK)

  def test_graph_builds_for_fp32_output_dtype(self):
    # least_upper_dtype(fp16, fp32) in nv_f16_gemv can pick fp32 as the store dtype (an fp32-weight layer)
    sink = self._build(5120, 48, out_dtype=dtypes.float32)
    self.assertEqual(sink.op, Ops.SINK)

  def test_renders_and_compiles_for_sm86(self):
    from tinygrad.codegen import to_program
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    from tinygrad.device import CompileError
    try: renderer = CUDARenderer(DEV.target("NV", arch="sm_86"))
    except Exception as e: self.skipTest(f"nvrtc lane unavailable: {e!r}")
    for in_features, out_features in self.SHAPES:
      with self.subTest(in_features=in_features, out_features=out_features):
        sink = self._build(in_features, out_features)
        try: prg = to_program(sink, renderer)
        except CompileError: raise
        except Exception as e: self.skipTest(f"nvrtc lane unavailable: {e!r}")
        src = next(u.arg for u in prg.src if u.op is Ops.SOURCE)
        self.assertIn("__shfl_xor_sync(0xffffffff", src)
        self.assertNotIn("amdgcn", src)

  def test_launch_config_decode_unchanged_prefill_launches_enough_blocks(self):
    """T4.122b done-when #4: decode (tokens<=4) must render with the exact launch config it always had -- one
    32-thread warp per (token, output row), nothing about the kernel itself changed, only nv_f16_gemv's dispatch
    around it. Also pins done-when #1 (>=48 blocks) for the real Qwen shape at every token count up to the
    32-wide chunk: blocks = tokens*out_features, so even tokens=1 alone already clears 48."""
    from tinygrad.codegen import to_program
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    try: renderer = CUDARenderer(DEV.target("NV", arch="sm_86"))
    except Exception as e: self.skipTest(f"nvrtc lane unavailable: {e!r}")
    in_features, out_features = 5120, 48
    for tokens in (1, 4, 7, 31, 32):
      with self.subTest(tokens=tokens):
        sink = self._build(in_features, out_features, tokens)
        prg = to_program(sink, renderer)
        self.assertEqual(prg.arg.global_size, (out_features, tokens, 1))
        self.assertEqual(prg.arg.local_size, (WARP_SIZE, 1, 1))  # one warp per block, unchanged since T4.98h
        blocks = prg.arg.global_size[0] * prg.arg.global_size[1] * prg.arg.global_size[2]
        self.assertGreaterEqual(blocks, 48)

# ******** T4.138 (step 4): the register-tiled prefill gemv ********

class TestTiledPrefillGemv(unittest.TestCase):
  """tokens > 4: one warp per (NV_F16_GEMV_TOKENS tokens x NV_F16_GEMV_ROWS rows) tile; each (token, row)'s lane sum is the 1 x 1
  kernel's FMA sequence, so the outputs are bit-identical to it; decode keeps its kernel byte for byte."""
  def test_decode_render_unchanged_and_tile_selection(self):
    import hashlib
    from test.unit.test_llm_nv_scan import _render_cuda
    # Q4.24 #2: tokens=1 is untouched; tokens 2..4 default to token-tiled (NV_F16_GEMV_VERIFY_TILE=1), and =0 restores the exact 1x1 render
    self.assertEqual(nv_dense._gemv_tile(1, 48), {})
    self.assertEqual(hashlib.md5(_render_cuda(TestKernelGraphAndRender._build(5120, 48, 1)).encode()).hexdigest(),
                     "c54f88f5be5d2faebb0db55f9960fec0")
    for tokens in (2, 3, 4):
      self.assertEqual(nv_dense._gemv_tile(tokens, 48), {"tile_tokens": tokens, "tile_rows": 1})
    with Context(NV_F16_GEMV_VERIFY_TILE=0):
      self.assertEqual(nv_dense._gemv_tile(4, 48), {})
      self.assertEqual(hashlib.md5(_render_cuda(TestKernelGraphAndRender._build(5120, 48, 4)).encode()).hexdigest(),
                       "8b2e12c90f2d6a4ec751aaf5ed4f1811")
    self.assertEqual(nv_dense._gemv_tile(128, 96), {"tile_tokens": 8, "tile_rows": 8})
    self.assertEqual(nv_dense._gemv_tile(12, 48), {"tile_tokens": 1, "tile_rows": 8})  # 8 doesn't divide 12 tokens
    with Context(NV_F16_GEMV_TOKENS=1, NV_F16_GEMV_ROWS=1): self.assertEqual(nv_dense._gemv_tile(128, 96), {"tile_tokens": 1, "tile_rows": 1})

  def test_tiled_render(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    out = UOp.placeholder((128, 96), dtypes.float16, slot=0)
    w, x = UOp.placeholder((96*5120,), dtypes.float16, slot=1), UOp.placeholder((128, 5120), dtypes.float16, slot=2)
    src = _render_cuda(_nv_f16_gemv_kernel(out, w, x, in_features=5120, out_features=96, tokens=128, tile_tokens=8, tile_rows=8))
    self.assertEqual(re.findall(r"blockIdx\.[xyz]; /\* (\d+) \*/", src), ["12", "16"])  # (row tile, token tile) blocks of one warp
    self.assertEqual(re.findall(r"threadIdx\.[xyz]; /\* (\d+) \*/", src), ["32"])
    self.assertEqual(src.count("__shfl_xor_sync(0xffffffff"), 5 * 64)  # one warp reduction per (token, row) of the 8 x 8 tile

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_tiled_matches_one_by_one_bit_for_bit(self):
    from test.unit.test_llm_nv_gdn_prep import _emulated_warp_reduce
    rng = np.random.default_rng(4)
    tokens, in_features, out_features = 16, 256, 24
    w = rng.standard_normal((out_features, in_features)).astype(np.float16)
    x = rng.standard_normal((tokens, in_features)).astype(np.float16)
    got = {}
    for tile in ((1, 1), (8, 8), (4, 2), (16, 3)):
      fxn = functools.partial(_nv_f16_gemv_kernel.__wrapped__, in_features=in_features, out_features=out_features, tokens=tokens,
                              tile_tokens=tile[0], tile_rows=tile[1])
      with mock.patch.object(nv_dense, "warp_reduce", _emulated_warp_reduce):
        got[tile] = Tensor.custom_kernel(Tensor.empty(tokens, out_features, dtype=dtypes.float16, device="PYTHON"),
                                         Tensor(w.reshape(-1), device="PYTHON"), Tensor(x, device="PYTHON"), fxn=fxn)[0].numpy()
    np.testing.assert_allclose(got[(1, 1)].astype(np.float32), _numpy_gemv(w, x, in_features), rtol=2e-3, atol=2e-2)
    for tile in ((8, 8), (4, 2), (16, 3)): np.testing.assert_array_equal(got[tile], got[(1, 1)], err_msg=str(tile))

# ******** nv_dense_eligible: the shape/dtype gate ********

class TestEligibility(unittest.TestCase):
  @staticmethod
  def _linear(in_features:int, out_features:int, dtype=dtypes.float16) -> Linear:
    linear = Linear(in_features, out_features, bias=False)
    nn.state.load_state_dict(linear, {"weight": Tensor.randn(out_features, in_features, dtype=dtype)}, verbose=False, realize=False)
    return linear

  def test_real_qwen_shape_is_eligible(self):
    self.assertTrue(nv_dense_eligible(self._linear(5120, 48)))

  def test_bfloat16_and_float32_weights_are_eligible_too(self):
    self.assertTrue(nv_dense_eligible(self._linear(5120, 48, dtypes.bfloat16)))
    self.assertTrue(nv_dense_eligible(self._linear(5120, 48, dtypes.float32)))

  def test_out_features_over_2048_is_not_eligible(self):
    self.assertFalse(nv_dense_eligible(self._linear(5120, 4096)))

  def test_in_features_not_a_multiple_of_128_is_not_eligible(self):
    self.assertFalse(nv_dense_eligible(self._linear(5121, 48)))

# ******** nv_f16_gemv: token-count gating + the realize-once weight cache ********

class TestPrepareDenseWeights(unittest.TestCase):
  """The fp16 copy must be made at load time: inside a @function context (ALLOW_DEVICE_USAGE=0) or a JIT capture
  nv_f16_gemv must fall through (return None) instead of realizing -- that assert took down every
  NV_CUSTOM_QUANT=1 model load on 2026-09-11."""
  class _Model:
    def __init__(self):
      self.head = Linear(256, 8, bias=False)          # eligible shape, plain fp32 weight
      self.wide = Linear(256, 4096, bias=False)       # out_features > 2048: not eligible
      self.blk = [Linear(256, 8, bias=False)]         # nested in a list, like model.blk

  def test_no_eager_realize_inside_function_or_capture(self):
    layer = Linear(256, 8, bias=False)
    x = Tensor.randn(1, 1, 256)
    with Context(ALLOW_DEVICE_USAGE=0): self.assertIsNone(nv_f16_gemv(layer, x))
    capturing.append(object())
    try: self.assertIsNone(nv_f16_gemv(layer, x))
    finally: capturing.clear()
    self.assertIsNone(layer.dense_weight)

  def test_prepare_makes_fp16_copies_for_eligible_layers_only(self):
    model = self._Model()
    with unittest.mock.patch("tinygrad.llm.kernels.nv_quant.nv_quant_supported", return_value=True):
      self.assertEqual(prepare_dense_weights(model), 2)
      self.assertEqual(prepare_dense_weights(model), 0)  # idempotent
    for layer in (model.head, model.blk[0]):
      self.assertEqual(layer.dense_weight.dtype, dtypes.float16)
      self.assertEqual(layer.dense_weight.shape, (8, 256))
      np.testing.assert_allclose(layer.dense_weight.float().numpy(), layer.weight.numpy(), rtol=2e-3, atol=1e-3)
    self.assertIsNone(model.wide.dense_weight)

  def test_prepare_skips_unsupported_devices(self):
    self.assertEqual(prepare_dense_weights(self._Model()), 0)  # CPU: nv_quant_supported is False

class TestNvF16Gemv(unittest.TestCase):
  IN_FEATURES, OUT_FEATURES = 5120, 48

  def _linear(self) -> Linear:
    linear = Linear(self.IN_FEATURES, self.OUT_FEATURES, bias=False)
    nn.state.load_state_dict(linear, {"weight": Tensor.randn(self.OUT_FEATURES, self.IN_FEATURES, dtype=dtypes.float16)},
                              verbose=False, realize=False)
    return linear

  def test_covers_prefill_token_counts(self):
    # T4.122b: tokens>4 (concrete, prefill-shaped) is no longer a bail-out -- the same kernel just launches
    # tokens*OUT_FEATURES blocks instead of returning None for the generic matmul to handle
    linear = self._linear()
    for tokens in (5, 7, 31, 32):
      with self.subTest(tokens=tokens):
        out = nv_f16_gemv(linear, Tensor.randn(tokens, self.IN_FEATURES, dtype=dtypes.float16))
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (tokens, self.OUT_FEATURES))

  def test_covers_symbolic_token_count(self):
    # T4.122b: a symbolic chunk-width token count (prefill's bound `toks` Variable) is padded to the bound
    # internally (x.max_shape) and the output shrunk back to x's own (still-symbolic) token dim -- also not a
    # bail-out. Checked at the bound itself (32) and below it, mirroring the real 1..32-token chunk Variable.
    linear = self._linear()
    for bound, tokens in ((4, 2), (32, 1), (32, 7), (32, 31), (32, 32)):
      with self.subTest(bound=bound, tokens=tokens):
        data = np.random.default_rng(0).standard_normal((bound, self.IN_FEATURES)).astype(np.float16)
        sym = Tensor(data).contiguous()[:UOp.variable("toks", 1, bound).bind(tokens)]
        out = nv_f16_gemv(linear, sym)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (sym.shape[0], self.OUT_FEATURES))  # same symbolic token dim x came in with

  def test_returns_none_when_not_shape_eligible(self):
    linear = Linear(5121, 8, bias=False)  # in_features not a multiple of 128
    nn.state.load_state_dict(linear, {"weight": Tensor.randn(8, 5121, dtype=dtypes.float16)}, verbose=False, realize=False)
    self.assertIsNone(nv_f16_gemv(linear, Tensor.randn(1, 5121, dtype=dtypes.float16)))

  def test_returns_the_right_shape_for_decode(self):
    linear = self._linear()
    out = nv_f16_gemv(linear, Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))
    self.assertIsNotNone(out)
    self.assertEqual(out.shape, (1, self.OUT_FEATURES))

  def test_dense_weight_realized_once_and_reused(self):
    linear = self._linear()
    nv_f16_gemv(linear, Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))
    first = linear.dense_weight
    self.assertIsNotNone(first)
    nv_f16_gemv(linear, Tensor.randn(2, self.IN_FEATURES, dtype=dtypes.float16))
    self.assertIs(linear.dense_weight, first)

# ******** Linear.__call__ dispatch: gate open/closed, and the disable-forever trap ********

class TestDispatch(unittest.TestCase):
  IN_FEATURES, OUT_FEATURES = 5120, 48

  def _dense_linear(self) -> Linear:
    linear = Linear(self.IN_FEATURES, self.OUT_FEATURES, bias=False)
    nn.state.load_state_dict(linear, {"weight": Tensor.randn(self.OUT_FEATURES, self.IN_FEATURES, dtype=dtypes.float16)},
                              verbose=False, realize=False)
    return linear

  def test_no_custom_kernel_without_env(self):
    linear = self._dense_linear()
    with mock.patch.object(nv_dense, "nv_f16_gemv") as mock_gemv:
      out = linear(Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))
    mock_gemv.assert_not_called()
    self.assertTrue(np.isfinite(out.numpy()).all())
    self.assertIsNone(linear.ggml_type)

  def test_no_custom_kernel_on_cpu_even_with_env(self):
    linear = self._dense_linear()
    with Context(NV_CUSTOM_QUANT=1), mock.patch.object(nv_dense, "nv_f16_gemv") as mock_gemv:
      out = linear(Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))
    mock_gemv.assert_not_called()  # CPU isn't NV: nv_quant_supported stays False regardless of the env
    self.assertTrue(np.isfinite(out.numpy()).all())

  def test_dispatches_to_nv_f16_gemv_when_nv_and_env_are_both_on(self):
    linear = self._dense_linear()
    sentinel = Tensor.zeros(1, self.OUT_FEATURES)
    with Context(NV_CUSTOM_QUANT=1), \
         mock.patch.object(nv_quant, "nv_quant_supported", return_value=True), \
         mock.patch.object(nv_dense, "nv_f16_gemv", return_value=sentinel) as mock_gemv:
      out = linear(Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))
    mock_gemv.assert_called_once()
    self.assertIs(out, sentinel)

  def test_use_custom_quant_survives_a_bigger_than_decode_call(self):
    # a >4-token prefill-shaped call for a gemv-eligible dense layer must NOT permanently disable
    # use_custom_quant -- otherwise every later 1-token decode call for the same layer instance would
    # silently fall back to the generic matmul for the rest of the process's life (T4.98h). T4.122b: nv_f16_gemv
    # no longer returns None for tokens=8 (it's dispatch-eligible now), so it's mocked here too -- real NV
    # kernels (warp_reduce's __shfl_xor_sync) can't actually execute through the CPU device these tests run on;
    # nv_quant_supported is mocked to True purely to exercise the amd.py dispatch gate without a real NV device.
    linear = self._dense_linear()
    with Context(NV_CUSTOM_QUANT=1), mock.patch.object(nv_quant, "nv_quant_supported", return_value=True):
      sentinel_big = Tensor.zeros(8, self.OUT_FEATURES)
      with mock.patch.object(nv_dense, "nv_f16_gemv", return_value=sentinel_big) as mock_gemv:
        big = linear(Tensor.randn(8, self.IN_FEATURES, dtype=dtypes.float16))  # tokens=8>4: now dispatch-covered, not a bail-out
      mock_gemv.assert_called_once()
      self.assertIs(big, sentinel_big)
      self.assertTrue(linear.use_custom_quant)  # must not have been permanently disabled by the big call
      sentinel = Tensor.zeros(1, self.OUT_FEATURES)
      with mock.patch.object(nv_dense, "nv_f16_gemv", return_value=sentinel) as mock_gemv:
        out = linear(Tensor.randn(1, self.IN_FEATURES, dtype=dtypes.float16))  # a later 1-token decode call
      mock_gemv.assert_called_once()
      self.assertIs(out, sentinel)

if __name__ == "__main__": unittest.main()
