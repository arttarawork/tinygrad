"""Q4.24 (Lever D): NV decode wins on Qwen4-35B-A3B (CPU / PYTHON emulator / sm_86 render; comparison helpers accept device='NV'):
(1) NV_Q8_0_U16: read Q8_0 decode weights through set_quantized's uint16 view (17 u16s/block vs 34 byte loads).
(2) NV_PLE_KEY_GEMV + NV_F16_GEMV_VERIFY_TILE: PLEModule.key on nv_f16_gemv_raw + token-tiled VERIFY gemv (1x weight read).
(3) NV_Q8_QKV_FOLD: 3-pointer fused decode q/k/v gemv sharing (xq, xd) and writing all 3 split-K partials buffers (-2 launches/block).
"""
import contextlib, re, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.device import Buffer
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_dense, nv_hc
from tinygrad.llm.kernels.amd import Linear, Q8_0, Q5_K
from tinygrad.llm.model import TransformerConfig, PLEConfig, PLEModule, HCTransformerBlock, ExpertGating
from test.unit.test_llm_nv_quant import _decode_census, _nv_gates_open
from test.unit.test_qwen4_decode_glue import _bound_globals, _ph
from test.unit.test_qwen4_ffn_fusions import _emulated_hc, _raw_any

@contextlib.contextmanager
def _emulated_q424():
  with _emulated_hc(), \
       mock.patch.object(nv_quant, "_quant_decode_qkv_kernel", nv_quant._quant_decode_qkv_kernel.__wrapped__):
    yield

def _make_quant_linear(rng:np.random.Generator, I:int, O:int, ggml_type:int, device:str) -> Linear:
  lin = Linear(I, O, bias=False)
  lin.set_quantized(ggml_data_to_tensor(_raw_any(rng, O, I, ggml_type, device), O * I, ggml_type).reshape(O, I))
  b = lin.weight.uop.buffer
  assert isinstance(b, Buffer) and b.offset % 16 == 0
  return lin

# ******** Reusable old-vs-new comparison helpers (device='PYTHON' emulated or device='NV' directly on card) ********

def compare_q8_0_u16(device:str="PYTHON", T:int=3, O:int=260, I:int=256, seed:int=0) -> tuple[np.ndarray, np.ndarray]:
  """Lever #1: NV_Q8_0_U16=1 (packed_u16) vs 0 (uint8 byte view) on nv_q8_linear (bit-identical)."""
  rng = np.random.default_rng(seed)
  x_np = rng.standard_normal((1, T, I)).astype(np.float32)
  ctx = _emulated_q424() if device == "PYTHON" else contextlib.nullcontext()
  gate = _nv_gates_open() if device == "PYTHON" else Context(NV_CUSTOM_QUANT=1)
  with Context(DEV=device), gate, ctx:
    lin = _make_quant_linear(rng, I, O, Q8_0, device)
    x = Tensor(x_np, device=device).realize()
    with Context(NV_Q8_0_U16=1): got = nv_quant.nv_q8_linear(lin, x)
    nv_quant.clear_step_caches()
    with Context(NV_Q8_0_U16=0): want = nv_quant.nv_q8_linear(lin, x)
    assert got is not None and want is not None
    return got.numpy(), want.numpy()

def compare_verify_tile_gemv(device:str="PYTHON", T:int=3, I:int=256, O:int=512, out_dtype=dtypes.float32,
                             seed:int=0) -> tuple[np.ndarray, np.ndarray]:
  """Lever #2a: NV_F16_GEMV_VERIFY_TILE=1 (tile_tokens=T, tile_rows=1) vs 0 (1x1) on nv_f16_gemv_raw (bit-identical)."""
  rng = np.random.default_rng(seed)
  w_np = rng.standard_normal((O, I)).astype(np.float16)
  x_np = rng.standard_normal((1, T, I)).astype(np.float32)
  ctx = _emulated_q424() if device == "PYTHON" else contextlib.nullcontext()
  with Context(DEV=device), ctx:
    w = Tensor(w_np, device=device).realize()
    x = Tensor(x_np, device=device).realize()
    with Context(NV_F16_GEMV_VERIFY_TILE=1): got = nv_dense.nv_f16_gemv_raw(w, x, O, out_dtype=out_dtype).numpy()
    with Context(NV_F16_GEMV_VERIFY_TILE=0): want = nv_dense.nv_f16_gemv_raw(w, x, O, out_dtype=out_dtype).numpy()
    return got, want

def compare_ple_key_gemv(device:str="PYTHON", T:int=3, dim:int=640, hc:int=4, din:int=128, seed:int=0) -> tuple[np.ndarray, np.ndarray]:
  """Lever #2b: PLEModule._nv_key_decode under NV_PLE_KEY_GEMV=1 vs 0 (fp16 gemv vs generic matmul; hc*dim > 2048)."""
  rng = np.random.default_rng(seed)
  cfg = TransformerConfig(num_blocks=1, dim=dim, hidden_dim=dim, n_heads=2, n_kv_heads=1, norm_eps=1e-6, vocab_size=32,
                          head_dim=64, rope_theta=1e4, rope_dim=64, v_head_dim=64, max_context=32, hc=hc, hc_rank=64)
  ple_cfg = PLEConfig(layer=0, ngram=2, heads_per_ngram=2, conv_kernel=2, head_dim=din // 2, eos_id=0,
                      multipliers=(1, 3), offsets=(0, 0), vocab_sizes=(32, 32))
  w_np = rng.standard_normal((hc * dim, din)).astype(np.float16)
  emb_np = rng.standard_normal((1, T, din)).astype(np.float32)
  ctx = _emulated_q424() if device == "PYTHON" else contextlib.nullcontext()
  gate = _nv_gates_open() if device == "PYTHON" else Context(NV_CUSTOM_QUANT=1)
  with Context(DEV=device), gate, ctx:
    ple = PLEModule(cfg, ple_cfg)
    ple.key.weight = Tensor(w_np, device=device).realize()
    ple.prepare_nv()
    emb = Tensor(emb_np, device=device).realize()
    with Context(NV_PLE_KEY_GEMV=1): got = ple._nv_key_decode(emb).numpy()
    with Context(NV_PLE_KEY_GEMV=0): want = ple._nv_key_decode(emb).numpy()
    return got, want

def compare_q8_qkv_fold(device:str="PYTHON", ggml_type:int=Q8_0, u16:int=1, T:int=3, Oq:int=128, Ok:int=64, Ov:int=64,
                        I:int=256, seed:int=0) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """Lever #3: NV_Q8_QKV_FOLD=1 (3-pointer fused qkv gemv) vs 0 (3 separate nv_q8_linear calls), bit-identical."""
  rng = np.random.default_rng(seed)
  x_np = rng.standard_normal((1, T, I)).astype(np.float32)
  ctx = _emulated_q424() if device == "PYTHON" else contextlib.nullcontext()
  gate = _nv_gates_open() if device == "PYTHON" else Context(NV_CUSTOM_QUANT=1)
  with Context(DEV=device, NV_Q8_0_U16=u16), gate, ctx:
    lq = _make_quant_linear(rng, I, Oq, ggml_type, device)
    lk = _make_quant_linear(rng, I, Ok, ggml_type, device)
    lv = _make_quant_linear(rng, I, Ov, ggml_type, device)
    x = Tensor(x_np, device=device).realize()
    with Context(NV_Q8_QKV_FOLD=1):
      qkv = nv_quant.nv_q8_qkv_linear(lq, lk, lv, x)
      assert qkv is not None
      got_p = [nv_quant.split_k_partials(t) for t in qkv]
      assert all(p is not None for p in got_p)
      got = [t.numpy() for t in qkv] + [p.numpy() for p in got_p if p is not None]
    nv_quant.clear_step_caches()
    with Context(NV_Q8_QKV_FOLD=0):
      refs = [nv_quant.nv_q8_linear(l, x) for l in (lq, lk, lv)]
      assert all(r is not None for r in refs)
      ref_t = [r for r in refs if r is not None]
      ref_p = [nv_quant.split_k_partials(t) for t in ref_t]
      assert all(p is not None for p in ref_p)
      want = [t.numpy() for t in ref_t] + [p.numpy() for p in ref_p if p is not None]
    return got, want

# ******** Unit tests ********

class TestQ80U16(unittest.TestCase):
  """Lever #1 (NV_Q8_0_U16): Q8_0 decode gemv on set_quantized's uint16 view."""
  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_bit_identical_on_emulator(self):
    cases = ((1, 64, 256), (3, 260, 256), (1, 8, 1088))
    for i, (T, O, I) in enumerate(cases):
      with self.subTest(T=T, O=O, I=I):
        got, want = compare_q8_0_u16("PYTHON", T=T, O=O, I=I, seed=i)
        np.testing.assert_array_equal(got, want)
        self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_hc_up_mix_q8_0_u16_bit_identical_on_emulator(self):
    rng = np.random.default_rng(11)
    T, hc, dim, rank = 2, 4, 32, 256
    with Context(DEV="PYTHON"), _nv_gates_open(), _emulated_q424():
      up = _make_quant_linear(rng, rank, hc * dim, Q8_0, "PYTHON")
      dp = Tensor(rng.standard_normal((T, rank + hc, 1)).astype(np.float32), device="PYTHON").realize()
      res = Tensor(rng.standard_normal((T, hc * dim)).astype(np.float32), device="PYTHON").realize()
      inv = Tensor(rng.uniform(0.5, 1.5, (T, hc)).astype(np.float32), device="PYTHON").realize()
      w = Tensor(rng.uniform(0.5, 1.5, hc * dim).astype(np.float32), device="PYTHON").realize()
      with Context(NV_Q8_0_U16=1): got = [t.numpy() for t in nv_hc.hc_up_mix(dp, up, res, inv, w, hc) if t is not None]
      with Context(NV_Q8_0_U16=0): want = [t.numpy() for t in nv_hc.hc_up_mix(dp, up, res, inv, w, hc) if t is not None]
      for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
      self.assertTrue(np.isfinite(got[0]).all() and np.abs(got[0]).max() > 0)

  def test_switch_selects_u16_vs_u8_view(self):
    rng = np.random.default_rng(3)
    lin = _make_quant_linear(rng, 256, 64, Q8_0, "CPU")
    with Context(NV_Q8_0_U16=1): self.assertIs(nv_quant._decode_weight(lin), lin.packed_u16)
    with Context(NV_Q8_0_U16=0): self.assertIs(nv_quant._decode_weight(lin), lin.weight)

  def test_renders_sm86_u16_loads_and_binds_globals(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    O, I = 8192, 2048
    G, C = I // 32, (I + 1023) // 1024
    nbytes = O * G * 34
    for T in (1, 3):
      with self.subTest(T=T):
        out = _ph((T, O, C), dtypes.float32, 0)
        xq, xd = _ph((T, G, 8), dtypes.uint32, 2), _ph((T, G), dtypes.float32, 3)
        s_u16 = nv_quant._quant_decode_kernel(out, _ph((nbytes // 2,), dtypes.uint16, 1), xq, xd, out_features=O, in_features=I,
                                              ggml_type=Q8_0, rows_per_warp=4)
        s_u8 = nv_quant._quant_decode_kernel(out, _ph((nbytes,), dtypes.uint8, 1), xq, xd, out_features=O, in_features=I,
                                             ggml_type=Q8_0, rows_per_warp=4)
        self.assertEqual(_bound_globals(s_u16), (0, 1, 2, 3))
        src16, src8 = _render_cuda(s_u16), _render_cuda(s_u8)
        self.assertIn("unsigned short* data1_", src16)
        self.assertIn("unsigned char* data1_", src8)
        for line in src16.splitlines():
          if "data1_" in line: self.assertNotRegex(line, r"\b(?:u?int|u?short)[24]\b")
        # 4 rows * 17 u16 loads = 68 vs 4 rows * 34 u8 loads = 136
        self.assertEqual(len(re.findall(r"\*\(data1_\d+", src16)), 68)
        self.assertEqual(len(re.findall(r"\*\(data1_\d+", src8)), 136)

class TestPLEKeyAndVerifyGemv(unittest.TestCase):
  """Lever #2 (NV_PLE_KEY_GEMV + NV_F16_GEMV_VERIFY_TILE): PLE key decode gemv + 1x weight read at VERIFY."""
  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_verify_tile_bit_identical_on_emulator(self):
    for T in (2, 3, 4):
      for dt in (dtypes.float16, dtypes.float32):
        with self.subTest(T=T, dtype=dt):
          got, want = compare_verify_tile_gemv("PYTHON", T=T, I=256, O=64, out_dtype=dt, seed=T)
          np.testing.assert_array_equal(got, want)
          self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_ple_key_decode_matches_on_emulator(self):
    for T in (1, 3):
      with self.subTest(T=T):
        got, want = compare_ple_key_gemv("PYTHON", T=T, dim=640, hc=4, din=128, seed=T)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-2)
        self.assertTrue(np.isfinite(got).all() and np.abs(got).max() > 0)

  def test_ple_launch_census_replaces_generic_matmul(self):
    rng = np.random.default_rng(9)
    dim, hc, din = 640, 4, 128  # key.out_features = 2560 > 2048 (past nv_dense_eligible), value = 640 <= 2048
    cfg = TransformerConfig(num_blocks=1, dim=dim, hidden_dim=dim, n_heads=2, n_kv_heads=1, norm_eps=1e-6, vocab_size=32,
                            head_dim=64, rope_theta=1e4, rope_dim=64, v_head_dim=64, max_context=32, hc=hc, hc_rank=64)
    ple_cfg = PLEConfig(layer=0, ngram=2, heads_per_ngram=2, conv_kernel=2, head_dim=din // 2, eos_id=0,
                      multipliers=(1, 3), offsets=(0, 0), vocab_sizes=(32, 32))
    for T in (1, 3):
      with self.subTest(T=T):
        def census(on:int) -> list[str]:
          ple = PLEModule(cfg, ple_cfg)
          ple.key.weight = Tensor(rng.standard_normal((hc * dim, din)).astype(np.float16)).realize()
          ple.value.weight = Tensor(rng.standard_normal((dim, din)).astype(np.float16)).realize()
          ple.value.dense_weight = ple.value.weight
          for d in (ple.norm_key, ple.norm_query, ple.norm_conv): d["weight"] = d["weight"].contiguous().realize()
          ple.conv1d["weight"] = ple.conv1d["weight"].contiguous().realize()
          ple.conv_state = Tensor.zeros(1, ple.hist, hc * dim, dtype=dtypes.float32).contiguous().realize()
          ple.prepare_nv()
          res = Tensor.empty(1, T, hc * dim, dtype=dtypes.float32)
          emb = Tensor.empty(1, T, din, dtype=dtypes.float32)
          with _nv_gates_open(), Context(NV_PLE_KEY_GEMV=on):
            return _decode_census(ple(res, emb, 1))
        on, off = census(1), census(0)
        self.assertEqual(on.count("linear_f16_gemv_nv"), 2, on)
        self.assertEqual(off.count("linear_f16_gemv_nv"), 1, off)
        self.assertLessEqual(len(on), len(off), (on, off))

  def test_renders_sm86_ple_key_and_binds_globals(self):
    from tinygrad.codegen import to_program
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    from test.unit.test_llm_nv_scan import _render_cuda
    O, I = 8192, 2048
    renderer = CUDARenderer(DEV.target("NV", arch="sm_86"))
    w = _ph((O * I,), dtypes.float16, 1)
    s1 = nv_dense._nv_f16_gemv_kernel(_ph((1, O), dtypes.float32, 0), w, _ph((1, I), dtypes.float16, 2),
                                      in_features=I, out_features=O, tokens=1, **nv_dense._gemv_tile(1, O))
    s3 = nv_dense._nv_f16_gemv_kernel(_ph((3, O), dtypes.float32, 0), w, _ph((3, I), dtypes.float16, 2),
                                      in_features=I, out_features=O, tokens=3, **nv_dense._gemv_tile(3, O))
    self.assertEqual(_bound_globals(s1), (0, 1, 2))
    self.assertEqual(_bound_globals(s3), (0, 1, 2))
    p3 = to_program(s3, renderer)
    self.assertEqual(p3.arg.global_size, (O, 1, 1))
    self.assertEqual(p3.arg.local_size, (32, 1, 1))
    s2 = nv_dense._nv_f16_gemv_kernel(_ph((2, O), dtypes.float32, 0), w, _ph((2, I), dtypes.float16, 2),
                                      in_features=I, out_features=O, tokens=2, **nv_dense._gemv_tile(2, O))
    src1, src2, src3 = _render_cuda(s1), _render_cuda(s2), _render_cuda(s3)
    self.assertEqual(src3.count("data1_"), src2.count("data1_"))  # T=3 loads weights the same 1x per K-step as T=2 (vectorized half4)
    self.assertTrue(1 <= src3.count("data1_") - 1 <= 4, src3)
    self.assertEqual(src3.count("__shfl_xor_sync(0xffffffff"), 3 * src1.count("__shfl_xor_sync(0xffffffff"))

class TestQ8QkvFold(unittest.TestCase):
  """Lever #3 (NV_Q8_QKV_FOLD): 3-pointer fused q/k/v decode gemv."""
  @unittest.skipIf(sys.version_info < (3, 12), "PYTHON emulator float16 needs 3.12+")
  def test_bit_identical_on_emulator(self):
    cases = ((Q8_0, 1, 1), (Q8_0, 1, 3), (Q8_0, 0, 1), (Q5_K, 1, 1), (Q5_K, 1, 3))
    for i, (fmt, u16, T) in enumerate(cases):
      with self.subTest(fmt=fmt, u16=u16, T=T):
        got, want = compare_q8_qkv_fold("PYTHON", ggml_type=fmt, u16=u16, T=T, Oq=128, Ok=64, Ov=64, I=256, seed=i)
        for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(got[0]).all() and np.abs(got[0]).max() > 0)

  def test_attention_launch_census_and_switch(self):
    rng = np.random.default_rng(17)
    dim, hc, rank = 256, 4, 256
    cfg = TransformerConfig(num_blocks=1, dim=dim, hidden_dim=dim, n_heads=4, n_kv_heads=1, norm_eps=1e-6, vocab_size=32,
                            head_dim=64, rope_theta=1e4, rope_dim=64, v_head_dim=64, max_context=32, qk_norm=64, attn_output_gate=True,
                            num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, expert_gating_func=ExpertGating.SOFTMAX,
                            shared_expert_dim=dim, shared_expert_gate=True, hc=hc, hc_rank=rank)
    for T in (1, 3):
      with self.subTest(T=T):
        def census(on:int) -> list[str]:
          b = HCTransformerBlock(cfg)
          for lin in (b.attn_q, b.attn_k, b.attn_v, b.attn_output):
            lin.set_quantized(ggml_data_to_tensor(_raw_any(rng, lin.out_features, lin.in_features, Q8_0, "CPU"),
                                                  lin.out_features * lin.in_features, Q8_0).reshape(lin.out_features, lin.in_features))
          b.attn_q_norm.weight = Tensor(rng.uniform(0.5, 1.5, 64).astype(np.float32)).realize()
          b.attn_k_norm.weight = Tensor(rng.uniform(0.5, 1.5, 64).astype(np.float32)).realize()
          with _nv_gates_open(): b.prepare_nv_norms()
          b._init_state(Tensor.empty(1, 1, hc * dim, dtype=dtypes.float32))
          Tensor.realize(b.cache_kv, b.freqs_cis)
          x = Tensor.empty(1, T, dim, dtype=dtypes.float32)
          with _nv_gates_open(), Context(NV_Q8_QKV_FOLD=on):
            return _decode_census(b._attention(x, 0))
        on, off = census(1), census(0)
        self.assertEqual(on.count("linear_q8_0_nv_qkv"), 1, on)
        self.assertEqual(off.count("linear_q8_0_nv_qkv"), 0, off)
        self.assertEqual(off.count("linear_q8_0_nv") - on.count("linear_q8_0_nv"), 3, (off, on))
        self.assertEqual(len(off) - len(on), 2, (off, on))

  def test_renders_sm86_and_binds_globals(self):
    from tinygrad.codegen import to_program
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import DEV
    from test.unit.test_llm_nv_scan import _render_cuda
    renderer = CUDARenderer(DEV.target("NV", arch="sm_86"))
    Oq, Ok, Ov, I = 8192, 512, 512, 2048
    G, C = I // 32, (I + 1023) // 1024
    for fmt, dt, per_row in ((Q8_0, dtypes.uint16, G * 17), (Q5_K, dtypes.uint32, (I // 256) * 44)):
      srcs: dict[int, str] = {}
      for T in (1, 3):
        with self.subTest(fmt=fmt, T=T):
          sink = nv_quant._quant_decode_qkv_kernel(
            _ph((T * Oq * C,), dtypes.float32, 0), _ph((T * Ok * C,), dtypes.float32, 1), _ph((T * Ov * C,), dtypes.float32, 2),
            _ph((Oq * per_row,), dt, 3), _ph((Ok * per_row,), dt, 4), _ph((Ov * per_row,), dt, 5),
            _ph((T, G, 8), dtypes.uint32, 6), _ph((T, G), dtypes.float32, 7),
            tokens=T, oq=Oq, ok=Ok, ov=Ov, in_features=I, ggml_type=fmt, rows_per_warp=4)
          self.assertEqual(_bound_globals(sink), (0, 1, 2, 3, 4, 5, 6, 7))
          prg = to_program(sink, renderer)
          self.assertEqual(prg.arg.global_size[0] * prg.arg.global_size[1] * prg.arg.global_size[2], ((Oq + Ok + Ov) // 4) * C)
          self.assertEqual(prg.arg.local_size[0] * prg.arg.local_size[1] * prg.arg.local_size[2], 32)
          src = srcs[T] = _render_cuda(sink)
          # Regression check: each of the 3 output stores must be gated by its own projection predicate (not just lidx0==0)
          store_ifs = {l.strip() for i, l in enumerate(src.splitlines()) if l.strip().startswith("if (")}
          self.assertGreaterEqual(len(store_ifs), 3, store_ifs)
          if fmt == Q8_0:
            self.assertIn("unsigned short* data3_", src)
            for line in src.splitlines():
              if any(b in line for b in ("data3_", "data4_", "data5_")): self.assertNotRegex(line, r"\b(?:u?int|u?short)[24]\b")
      # T=3 reads weights the exact same number of times as T=1 (1x weight load across all 3 tokens)
      for buf in ("data3_", "data4_", "data5_"):
        self.assertEqual(srcs[3].count(buf), srcs[1].count(buf), (fmt, buf))

if __name__ == "__main__": unittest.main()
