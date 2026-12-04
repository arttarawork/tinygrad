"""Q4.5b: the non-expert part of a qwen4exp PREFILL chunk on the NV paths -- (1) the HC mixer's down projection as two row slices of the
merged weight on the WMMA gemm. CPU / NULL / PYTHON emulator only: the NV gates are mocked open, nothing touches a device. Each lever is
checked against its switch-off graph."""
import contextlib, unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, Context, UOp, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels import nv_gemm
from tinygrad.llm.model import HCMixer
from test.unit.test_qwen4_decode_glue import _raw, Q8_0

def _renderer():
  from tinygrad.renderer.cstyle import CUDARenderer
  from tinygrad.helpers import DEV
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None): return CUDARenderer(DEV.target("NV", arch="sm_86"))

def _globals(sink:UOp) -> tuple[int, ...]:
  """the parameters the rendered kernel keeps -- must be all of them, in order (the jit graph binds by position: Q4.4c's NaN lesson)"""
  from tinygrad.codegen import full_rewrite_to_sink, ProgramInfo
  r = _renderer()
  return ProgramInfo.from_sink(full_rewrite_to_sink(sink, r), r.target).globals

@contextlib.contextmanager
def _prefill_gates_open():
  from test.unit.test_llm_nv_quant import _nv_gates_open
  with _nv_gates_open(), mock.patch("tinygrad.llm.kernels.nv_gemm._nv_wmma_ok", return_value=True): yield

def _census(t:Tensor) -> list[str]:
  from test.unit.test_llm_nv_quant import _decode_census
  return _decode_census(t)

class TestHCMixerPrefill(unittest.TestCase):
  DIM, HC, RANK = 128, 4, 32
  def _mixer(self, inject:bool=True) -> HCMixer:
    m = HCMixer(self.DIM, self.HC, self.RANK, 1e-6, inject=inject)
    rng = np.random.default_rng(0)
    for lin, rows, cols in ((m.down, self.RANK + (self.HC if inject else 0), self.HC * self.DIM), (m.up, self.HC * self.DIM, self.RANK)):
      # the loader's form: a lazy dequant view (Linear.__call__ probes the packed format from it on first use)
      lin.weight = ggml_data_to_tensor(_raw(rng, rows, cols, Q8_0), rows * cols, Q8_0).reshape(rows, cols)
    m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, self.HC * self.DIM).astype(np.float32)).realize()
    with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
    return m

  def test_row_slices(self):
    m = self._mixer()
    assert m.nv_down_rows is not None and m.nv_down_rows[1] is not None
    lo, inj = m.nv_down_rows
    self.assertEqual((lo.ggml_type, inj.ggml_type, lo.out_features, inj.out_features), (Q8_0, Q8_0, self.RANK, 8))
    w = m.down.weight.numpy()
    np.testing.assert_array_equal(lo.dequant_weight.numpy(), w[:self.RANK])
    np.testing.assert_array_equal(inj.dequant_weight.numpy(), w[-8:])
    self.assertIsNone(self._mixer(inject=False).nv_down_rows[1])

  def test_matches_generic(self):
    """off the card nv_wmma_linear declines and the slices take the generic matmul: the same numbers as the merged weight's"""
    for inject in (True, False):
      m = self._mixer(inject)
      res = Tensor(np.random.default_rng(1).standard_normal((1, 16, self.HC * self.DIM)).astype(np.float32)).realize()
      with self.subTest(inject=inject):
        with Context(NV_HC_PREFILL=0): want, want_inj = (None if t is None else t.numpy() for t in m(res))
        got, got_inj = (None if t is None else t.numpy() for t in m(res))
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        if inject: np.testing.assert_allclose(got_inj, want_inj, rtol=1e-5, atol=1e-6)
        else: self.assertIsNone(got_inj)

  def test_symbolic_chunk(self):
    m = self._mixer()
    v = UOp.variable("toks", 1, 32).bind(20)
    res = Tensor(np.random.default_rng(2).standard_normal((1, 32, self.HC * self.DIM)).astype(np.float32)).realize()
    def run(): return tuple(t.pad_to(t.max_shape)[:, :20].numpy() for t in m(res[:, :v]))
    with Context(NV_HC_PREFILL=0): want, want_inj = run()
    got, got_inj = run()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_inj, want_inj, rtol=1e-5, atol=1e-6)

  def test_routing(self):
    m = self._mixer()
    def names(T:int, **ctx) -> list[str]:
      with _prefill_gates_open(), Context(**ctx):
        mixed, inj = m(Tensor.empty(1, T, self.HC * self.DIM))
        return _census(mixed.contiguous() + inj.sum())
    on, off = names(32), names(32, NV_HC_PREFILL=0)
    self.assertEqual(on.count("linear_q8_0_wmma_nv"), 3, on)  # down rows, inject rows, up
    self.assertEqual(off.count("linear_q8_0_wmma_nv"), 1, off)  # up only: the merged down is the generic matmul
    self.assertFalse([k for k in names(4) if "wmma" in k])  # a decode-sized run keeps the decode path

  def test_tile_overrides_on_emulator(self):
    """nv_wmma_linear's fp16 kernel at the mixer's tiles (16 tokens x 2 / 1 n-tiles per warp) and the default, executed on the PYTHON
    emulator (its m16n8k16 fragment model is keyed on 'CUDA'; the renderer ignores the string): fp32 sums of the fp16-rounded operands"""
    for tokens, out_f, tt, ot in ((32, 16, 16, 2), (32, 8, 16, 1), (64, 64, 0, 0)):
      rng = np.random.default_rng(tokens + out_f)
      with self.subTest(out=out_f, tile=(tt, ot)), Context(DEV="PYTHON"):
        dec = ggml_data_to_tensor(_raw(rng, out_f, 64, Q8_0), out_f * 64, Q8_0).reshape(out_f, 64)
        from tinygrad.llm.kernels.amd import Linear
        lin = Linear(64, out_f, bias=False)
        lin.set_quantized(dec)
        x = Tensor(rng.standard_normal((1, tokens, 64)).astype(np.float32))
        with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda d: True), mock.patch.object(nv_gemm, "WMMA_ARG", ((8, 16, 16), 'CUDA', 32)), \
             mock.patch.object(nv_gemm, "_wmma_kernel", nv_gemm._wmma_kernel.__wrapped__):
          out = nv_gemm.nv_wmma_linear(lin, x, tt, ot)
          self.assertIsNotNone(out)
          got = out.numpy()[0]
        h = np.float16
        np.testing.assert_allclose(got, x.numpy()[0].astype(h).astype(np.float32) @ dec.numpy().astype(h).astype(np.float32).T, rtol=1e-5, atol=1e-4)

  def test_down_kernels_render_and_bind_every_parameter(self):
    """the two down gemms at the card geometry (8192 inputs, 256 / 8 outputs, 128 tokens, tile 16 x 2 / 16 x 1 n-tiles)"""
    from test.unit.test_llm_nv_scan import _render_cuda
    for out, tiles in ((256, 2), (8, 1)):
      srcs = [Tensor.empty(128, out, dtype=dtypes.float32).uop, Tensor.empty(out * 8192 // 32 * 34, dtype=dtypes.uint8).uop,
              Tensor.empty(128, 8192, dtype=dtypes.float16).uop]
      params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs))
      sink = nv_gemm._wmma_kernel(*params, out_features=out, in_features=8192, ggml_type=Q8_0, token_tile=16, output_tiles=tiles)
      with self.subTest(out=out):
        src = _render_cuda(sink)
        self.assertIn("int lidx0 = threadIdx.x; /* 4 */", src)
        self.assertIn("int lidx1 = threadIdx.y; /* 8 */", src)
        self.assertEqual(sum(1 for u in sink.toposort() if u.op.name == "WMMA"), 2 * tiles)  # 2 K halves x n-tiles x 1 m-tile
        self.assertEqual(_globals(sink), (0, 1, 2))

if __name__ == "__main__":
  unittest.main()
