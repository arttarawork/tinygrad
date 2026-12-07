"""Q4.24 (Lever D): NV decode wins on Qwen4-35B-A3B (CPU / PYTHON emulator / sm_86 render; comparison helpers accept device='NV'):
(1) NV_Q8_0_U16: read Q8_0 decode weights through set_quantized's uint16 view (17 u16s/block vs 34 byte loads).
"""
import contextlib, re, sys, unittest
import numpy as np
from tinygrad import Tensor, Context, dtypes
from tinygrad.device import Buffer
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_quant, nv_hc
from tinygrad.llm.kernels.amd import Linear, Q8_0
from test.unit.test_llm_nv_quant import _nv_gates_open
from test.unit.test_qwen4_decode_glue import _bound_globals, _ph
from test.unit.test_qwen4_ffn_fusions import _emulated_hc, _raw_any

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
  ctx = _emulated_hc() if device == "PYTHON" else contextlib.nullcontext()
  gate = _nv_gates_open() if device == "PYTHON" else Context(NV_CUSTOM_QUANT=1)
  with Context(DEV=device), gate, ctx:
    lin = _make_quant_linear(rng, I, O, Q8_0, device)
    x = Tensor(x_np, device=device).realize()
    with Context(NV_Q8_0_U16=1): got = nv_quant.nv_q8_linear(lin, x)
    nv_quant.clear_step_caches()
    with Context(NV_Q8_0_U16=0): want = nv_quant.nv_q8_linear(lin, x)
    assert got is not None and want is not None
    return got.numpy(), want.numpy()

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
    with Context(DEV="PYTHON"), _nv_gates_open(), _emulated_hc():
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

if __name__ == "__main__": unittest.main()
