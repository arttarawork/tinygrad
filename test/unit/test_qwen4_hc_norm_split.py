"""Q4.37: hc_norm_q8_nv per-stream grid (NV_HC_NORM_SPLIT_STREAM=1) and hc_up_mix_nv redundant-store gating (NV_HC_UP_MIX_GATE=1) --
bit-identical outputs on PYTHON emulator, sm_86 CUDA render verifying grid/local dims and preserved store guards, plus DEV=NV card helpers."""
import sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_hc
from tinygrad.llm.kernels.amd import Q8_0
from tinygrad.uop.ops import ProgramInfo


def compare_hc_norm_split(dev:str="NV", T:int=3, dim:int=2048, hc:int=4, combine:bool=True, C:int=2, seed:int=31):
  """Card/emulator helper: compare hc_norm_q8 / hc_combine_norm_q8 with NV_HC_NORM_SPLIT_STREAM=1 vs 0 on `dev`."""
  rng = np.random.default_rng(seed)
  res = Tensor(rng.standard_normal((T, hc * dim)).astype(np.float32), device=dev).realize()
  w = Tensor(rng.uniform(0.5, 1.5, hc * dim).astype(np.float32), device=dev).realize()
  y = Tensor(rng.standard_normal((T, dim, C)).astype(np.float32), device=dev).realize() if combine else None
  inj = Tensor(rng.standard_normal((T, hc)).astype(np.float32), device=dev).realize() if combine else None
  outs = []
  for split in (1, 0):
    with Context(NV_HC_NORM_SPLIT_STREAM=split):
      if combine:
        assert y is not None and inj is not None
        got = nv_hc.hc_combine_norm_q8(res, y, inj, w, hc, 1e-6)
      else:
        got = nv_hc.hc_norm_q8(res, w, hc, 1e-6)
      outs.append([t.numpy() for t in got])
  return outs[0], outs[1]


def compare_hc_up_mix_gate(dev:str="NV", T:int=3, dim:int=2048, hc:int=4, rank:int=256, inject:bool=True, fp16:bool=True, seed:int=37):
  """Card/emulator helper: compare HCMixer through hc_up_mix_nv with NV_HC_UP_MIX_GATE=1 vs 0 on `dev`."""
  from test.unit.test_qwen4_hc_up_mix_tile import _build_mixer
  from tinygrad.llm.kernels.nv_quant import q8_quantize, clear_step_caches
  m = _build_mixer(dim, hc, rank, inject, Q8_0, dev=dev, seed=seed)
  with Context(NV_CUSTOM_QUANT=1): m.prepare_nv()
  res = Tensor(np.random.default_rng(seed + T).standard_normal((1, T, hc * dim)).astype(np.float32), device=dev).realize()
  outs = []
  for gate in (1, 0):
    clear_step_caches()
    with Context(NV_CUSTOM_QUANT=1, NV_HC_MIX=1, NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=1, NV_HC_UP_MIX_GATE=gate):
      mixed, inj = m(res, fp16)
      q, s = q8_quantize(mixed, T, dim)
      outs.append([t.numpy() for t in (mixed, q, s, *([] if inj is None else [inj]))])
  clear_step_caches()
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCNormSplitAndUpMixGateEmulator(unittest.TestCase):
  def test_hc_norm_split_bit_identical(self):
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    with Context(DEV="PYTHON"), mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce), \
         mock.patch.object(nv_hc, "_hc_norm_q8_kernel", nv_hc._hc_norm_q8_kernel.__wrapped__):
      for T, combine in ((1, False), (3, False), (1, True), (3, True)):
        with self.subTest(T=T, combine=combine):
          got, want = compare_hc_norm_split("PYTHON", T=T, dim=256, hc=4, combine=combine, C=2, seed=T + int(combine))
          for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
          self.assertTrue(np.isfinite(got[-1]).all() and np.abs(got[-1]).max() > 0)

  def test_hc_up_mix_gate_bit_identical(self):
    from test.unit.test_qwen4_decode_glue import TestHCUpMix
    from test.unit.test_qwen4_hc_up_mix_tile import _build_mixer
    from tinygrad.llm.kernels.nv_quant import q8_quantize, clear_step_caches
    with Context(DEV="PYTHON"):
      for T, fp16 in ((1, True), (3, True), (3, False)):
        with self.subTest(T=T, fp16=fp16):
          m = _build_mixer(128, 4, 256, True, Q8_0, seed=70 + T)
          with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
          res = Tensor(np.random.default_rng(70 + T).standard_normal((1, T, 512)).astype(np.float32)).realize()
          outs = []
          for gate in (1, 0):
            clear_step_caches()
            with TestHCUpMix()._emulated(), Context(NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=1, NV_HC_UP_MIX_GATE=gate):
              mixed, inj = m(res, fp16)
              q, s = q8_quantize(mixed, T, 128)
              outs.append([t.numpy() for t in (mixed, q, s, inj)])
          for a, b in zip(outs[0], outs[1]): np.testing.assert_array_equal(a, b)


class TestHCNormSplitAndUpMixGateRender(unittest.TestCase):
  def test_hc_norm_split_sm86_render(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.renderer.cstyle import CUDARenderer
    ren = CUDARenderer(Target("NV", arch="sm_86"))
    f32, u32 = dtypes.float32, dtypes.uint32
    T, hc, dim = 3, 4, 2048
    for combine in (False, True):
      with self.subTest(combine=combine):
        ps = [UOp.placeholder((T, hc * dim // 32, 8), u32, slot=0), UOp.placeholder((T, hc * dim // 32), f32, slot=1),
              UOp.placeholder((T, hc), f32, slot=2), UOp.placeholder((T, hc * dim), f32, slot=3), UOp.placeholder((hc * dim,), f32, slot=4)]
        if combine:
          ps += [UOp.placeholder((T, hc * dim), f32, slot=5), UOp.placeholder((T, dim, 2), f32, slot=6), UOp.placeholder((T, hc), f32, slot=7)]
        sink = nv_hc._hc_norm_q8_kernel(*ps, tokens=T, hc=hc, dim=dim, eps=1e-6, split_stream=True)
        self.assertEqual(_bound_globals(sink), tuple(range(len(ps))))
        pi = ProgramInfo.from_sink(full_rewrite_to_sink(sink, ren, optimize=False), ren.target)
        self.assertEqual(pi.global_size, (T * hc, 1, 1))
        self.assertEqual(pi.local_size, (32, dim // 128, 1))
        src = _render_cuda(sink)
        self.assertIn("*(data2_", src)
        self.assertIn("if (", src)

  def test_hc_up_mix_gate_sm86_render(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    f32, u32, f16, u16 = dtypes.float32, dtypes.uint32, dtypes.float16, dtypes.uint16
    hc, dim, rank = 4, 2048, 256
    for T in (1, 3):
      with self.subTest(T=T):
        ps = [UOp.placeholder((T, dim), f32, slot=0), UOp.placeholder((T, dim // 32, 8), u32, slot=1),
              UOp.placeholder((T, dim // 32), f32, slot=2), UOp.placeholder((T, rank + hc, 8), f32, slot=3),
              UOp.placeholder((hc * dim * (rank // 32) * 17,), u16, slot=4), UOp.placeholder((T, hc * dim), f32, slot=5),
              UOp.placeholder((T, hc), f32, slot=6), UOp.placeholder((hc * dim,), f32, slot=7),
              UOp.placeholder((T, dim), f16, slot=8), UOp.placeholder((T, hc), f32, slot=9)]
        sink_g = nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=Q8_0, n_inject=hc, fp16=True, tile=True, gate_stores=True)
        sink_u = nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=Q8_0, n_inject=hc, fp16=True, tile=True, gate_stores=False)
        self.assertEqual(_bound_globals(sink_g), tuple(range(len(ps))))
        src_g, src_u = _render_cuda(sink_g), _render_cuda(sink_u)
        self.assertGreater(src_g.count("if ("), src_u.count("if ("))


if __name__ == "__main__":
  unittest.main()
