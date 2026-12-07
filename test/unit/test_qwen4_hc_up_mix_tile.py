"""Q4.30: hc_up_mix_nv token tiling (NV_HC_UP_MIX_TILE=1) -- bit-identical outputs vs NV_HC_UP_MIX_TILE=0 and NV_HC_UP_MIX=0,
sm_86 CUDA render verifying 1x weight loads across tokens > 1 and preserved store guards, plus a reusable DEV=NV card check."""
import re, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels.amd import Q4_K, Q6_K, Q8_0
from tinygrad.llm.model import HCMixer
from tinygrad.uop.ops import Ops, UOp


def _raw_weights(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int, dev:str|None=None) -> Tensor:
  block_bytes, elems = {Q8_0: (34, 32), Q4_K: (144, 256), Q6_K: (210, 256)}[ggml_type]
  b = rng.integers(0, 256, (rows * in_features // elems, block_bytes), dtype=np.uint8)
  b[:, (208 if ggml_type == Q6_K else 0):(210 if ggml_type == Q6_K else 2)] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
  if ggml_type == Q4_K: b[:, 2:4] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
  t = Tensor(np.pad(b.reshape(-1), (4, 0)), device=dev).contiguous().realize()
  return t[4:]


def _build_mixer(dim:int, hc:int, rank:int, inject:bool, up_type:int, dev:str|None=None, seed:int=7) -> HCMixer:
  rng = np.random.default_rng(seed)
  m = HCMixer(dim, hc, rank, 1e-6, inject=inject)
  for lin, rows, cols, t in ((m.down, rank + (hc if inject else 0), hc * dim, Q8_0), (m.up, hc * dim, rank, up_type)):
    lin.set_quantized(ggml_data_to_tensor(_raw_weights(rng, rows, cols, t, dev), rows * cols, t).reshape(rows, cols))
  m.norm["weight"] = Tensor(rng.uniform(0.5, 1.5, hc * dim).astype(np.float32), device=dev).realize()
  return m


def compare_hc_up_mix_tile(dev:str="NV", T:int=3, dim:int=2048, hc:int=4, rank:int=256, inject:bool=True,
                           fp16:bool=True, up_type:int=Q8_0, seed:int=13):
  """Card/emulator helper: run HCMixer through hc_up_mix_nv with NV_HC_UP_MIX_TILE=1 vs 0 on `dev`; returns (tiled, untiled)."""
  from tinygrad.llm.kernels.nv_quant import q8_quantize, clear_step_caches
  m = _build_mixer(dim, hc, rank, inject, up_type, dev=dev, seed=seed)
  with Context(NV_CUSTOM_QUANT=1): m.prepare_nv()
  res = Tensor(np.random.default_rng(seed + T).standard_normal((1, T, hc * dim)).astype(np.float32), device=dev).realize()
  outs = []
  for tile in (1, 0):
    clear_step_caches()
    with Context(NV_CUSTOM_QUANT=1, NV_HC_MIX=1, NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=tile):
      mixed, inj = m(res, fp16)
      q, s = q8_quantize(mixed, T, dim)
      outs.append([t.numpy() for t in (mixed, q, s, *([] if inj is None else [inj]))])
  clear_step_caches()
  return outs[0], outs[1]


@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestHCUpMixTileEmulator(unittest.TestCase):
  DIM, HC, RANK = 128, 4, 256

  def test_bit_identical_to_untiled_and_three_kernels(self):
    from test.unit.test_qwen4_decode_glue import TestHCUpMix
    from tinygrad.llm.kernels.nv_quant import q8_quantize, clear_step_caches
    cases = [
      (3, True, True, Q8_0, 1, True),    # Qwen4 VERIFY geometry: tiled vs untiled vs 3-kernel path
      (2, False, False, Q6_K, 1, False), # no-inject, Q6_K
      (4, True, False, Q4_K, 1, False),  # k=3 VERIFY width, Q4_K
      (2, True, False, Q8_0, 0, False),  # non-coop fallback
    ]
    for T, inject, fp16, up_type, coop, check_three in cases:
      with self.subTest(T=T, inject=inject, fp16=fp16, up_type=up_type, coop=coop), Context(DEV="PYTHON"):
        m = _build_mixer(self.DIM, self.HC, self.RANK, inject, up_type, seed=100 + T)
        with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
        res = Tensor(np.random.default_rng(T + up_type).standard_normal((1, T, self.HC * self.DIM)).astype(np.float32)).realize()
        modes = [("tiled", dict(NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=1, NV_HC_UP_MIX_COOP=coop)),
                 ("untiled", dict(NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=0, NV_HC_UP_MIX_COOP=coop))]
        if check_three: modes.append(("three", dict(NV_HC_UP_MIX=0)))
        outs = {}
        for tag, ctx in modes:
          clear_step_caches()
          with TestHCUpMix()._emulated(), Context(**ctx):
            mixed, inj = m(res, fp16)
            has_up = any(u.op is Ops.SINK and getattr(u.arg, "name", "") == "hc_up_mix_nv" for u in mixed.uop.toposort())
            self.assertEqual(tag != "three", has_up)
            q, s = q8_quantize(mixed, T, self.DIM)
            outs[tag] = [t.numpy() for t in (mixed, q, s, *([] if inj is None else [inj]))]
        for ref in [tag for tag, _ in modes[1:]]:
          for a, b in zip(outs["tiled"], outs[ref]): np.testing.assert_array_equal(a, b, err_msg=f"vs {ref}")
        self.assertTrue(np.isfinite(outs["tiled"][0].astype(np.float32)).all() and np.abs(outs["tiled"][0]).max() > 0)


class TestHCUpMixTileRender(unittest.TestCase):
  def _sink(self, T:int, fp16:bool, n_inject:int, up_type:int, tile:bool=True, dim:int=2048, hc:int=4):
    from tinygrad.llm.kernels import nv_hc
    f32, u32, f16, u16 = dtypes.float32, dtypes.uint32, dtypes.float16, dtypes.uint16
    rank = 256
    raw = UOp.placeholder((hc * dim * (210 // 2 if up_type == Q6_K else rank // 32 * 17),), u16, slot=4)
    ps = [UOp.placeholder((T, dim), f32, slot=0), UOp.placeholder((T, dim // 32, 8), u32, slot=1),
          UOp.placeholder((T, dim // 32), f32, slot=2), UOp.placeholder((T, rank + n_inject, 8), f32, slot=3), raw,
          UOp.placeholder((T, hc * dim), f32, slot=5), UOp.placeholder((T, hc), f32, slot=6), UOp.placeholder((hc * dim,), f32, slot=7)]
    if fp16: ps.append(UOp.placeholder((T, dim), f16, slot=len(ps)))
    if n_inject: ps.append(UOp.placeholder((T, n_inject), f32, slot=len(ps)))
    return nv_hc._hc_up_mix_kernel(*ps, tokens=T, hc=hc, dim=dim, C=8, ggml_type=up_type, n_inject=n_inject, fp16=fp16, tile=tile), len(ps)

  def test_sm86_render_weight_reuse_and_guards(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.uop.ops import ProgramInfo
    from tinygrad.renderer.cstyle import CUDARenderer
    from tinygrad.helpers import Target
    ren = CUDARenderer(Target("NV", arch="sm_86"))
    w_loads = {}
    for T in (1, 2, 3, 4):
      for fp16, n_inject, up_type in ((True, 4, Q8_0), (False, 4, Q8_0), (False, 0, Q6_K)):
        sink, nps = self._sink(T, fp16, n_inject, up_type, tile=True)
        with self.subTest(T=T, fp16=fp16, n_inject=n_inject, up_type=up_type):
          self.assertEqual(_bound_globals(sink), tuple(range(nps)))
          full = full_rewrite_to_sink(sink, ren, optimize=False)
          pi = ProgramInfo.from_sink(full, ren.target)
          self.assertEqual(pi.global_size, (2048 // 32, 1, 1))  # groups, NOT tokens * groups
          src = _render_cuda(sink)
          for frag in ("int lidx0 = threadIdx.x; /* 32 */", "__shfl_xor_sync", "__fadd_rn", "__syncthreads", "__dp4a"):
            self.assertIn(frag, src)
          # guard check: inject stores (last buffer when n_inject>0) must stay guarded by gidx0 == 0
          if n_inject:
            inj_buf = f"data{nps - 1}_"
            inj_lines = [ln for ln in src.splitlines() if f"*({inj_buf}" in ln]
            self.assertEqual(len(inj_lines), T, inj_lines)
            self.assertIn("gidx0", src)
          # scale stores (data2_) must stay guarded by warp == 0 & lane == 0
          scale_lines = [ln for ln in src.splitlines() if "*(data2_" in ln]
          self.assertEqual(len(scale_lines), T, scale_lines)
          # weight loads (data4_) must stay 1x across T = 1, 2, 3, 4 (CSE shares the DRAM load across all tokens)
          cnt = len(re.findall(r"data4_", src))
          key = (fp16, n_inject, up_type)
          if T == 1: w_loads[key] = cnt
          else: self.assertEqual(cnt, w_loads[key], f"weight loads grew with T={T}: {cnt} vs {w_loads[key]}")


if __name__ == "__main__":
  unittest.main()
