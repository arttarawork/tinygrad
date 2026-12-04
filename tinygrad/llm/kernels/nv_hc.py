"""Q4.4c: the qwen4exp hyper-connection mixer (model.py HCMixer, build_hc_mix) at a decode/VERIFY step as three NV kernels around its two
q8 gemvs: hc_norm_q8 (per-stream RMSNorm -> the down gemv's q8 activations + the per-stream 1/rms), hc_lo_q8 (the down partials summed,
/hc: the inject logits, and silu(lo) -> the up gemv's q8 activations), hc_mix_q8 (mean over streams of xn * sigmoid(up), fp32 + its q8
for the block's own q8 consumers). The generic graph was ~10 kernels per mixer. Lanes: the hardware lane is the AxisType.WARP range
(threadIdx.x, never split), each lane one packed q8 word (4 consecutive values), a 32-group = 8 adjacent lanes (nv_quant._q8_lane_words)."""
from __future__ import annotations
import functools
from typing import cast
from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ContextVar
from tinygrad.uop.ops import AxisType, KernelInfo
from tinygrad.llm.kernels.amd import Q8_GROUP_SIZE
from tinygrad.llm.kernels.nv import warp_reduce
from tinygrad.llm.kernels.nv_quant import Q8_WORD_LANES, _q8_pack

NV_HC_MIX = ContextVar("NV_HC_MIX", 1)  # 0 = the generic HCMixer graph

def hc_mix_geometry_ok(dim:int, hc:int, rank:int) -> bool:
  """whole warps per stream (128 | dim), whole q8 groups in the rank (32 | rank), the inject logits inside one group's 8 lanes"""
  return dim % 128 == 0 and rank % 32 == 0 and 0 < hc <= 8

def _words(total:int, warps:int) -> tuple[tuple[UOp, ...], UOp, UOp]:
  """blocks of `warps` warps over `total` q8 groups, 4 per warp: (ranges to end, the lane's group, its word in the group)"""
  block, warp, lane = UOp.range(-(-total // (4*warps)), 0), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tg = (block*warps + warp)*4 + lane // 8
  if total % (4*warps): tg = tg.minimum(total - 1)  # surplus lanes redo the last group (same values, same addresses)
  return (lane, warp, block), tg, lane % 8

def _q8_stores(q:UOp, scale:UOp, tok:UOp, grp:UOp, wl:UOp, vals:tuple[UOp, ...]) -> list[UOp]:
  amax = functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in vals))
  gscale = (warp_reduce(amax, maximum=True, offsets=Q8_WORD_LANES) / 127).maximum(1e-8)
  return [q[tok, grp, wl].store(_q8_pack(vals, gscale)), scale[tok, grp].store(gscale)]  # scale: the same bits in the group's 8 lanes

@functools.cache
def _hc_norm_q8_kernel(q:UOp, scale:UOp, inv:UOp, res:UOp, weight:UOp, *, tokens:int, hc:int, dim:int, eps:float) -> UOp:
  """one block per token; virtual warp v (of hc*dim/128) owns words v*32 .. v*32+31, i.e. stream v // (dim/128). Phase 1: each lane's 4
  squares -> its virtual warp's butterfly sum in shared memory. Phase 2 (after the barrier the LOCAL store implies): a stream's sum of
  sums -> 1/sqrt(mean + eps) (hc_rms's rsqrt as sqrt then reciprocal) -> xn = res * inv * w quantized in place; inv per stream out for
  hc_mix_q8, which recomputes xn rather than reading an fp32 copy of it."""
  wps = dim // 128
  V = hc * wps
  warps = next(w for w in range(min(32, V), 0, -1) if V % w == 0)
  tok, warp, lane = UOp.range(tokens, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  wsum_buf = UOp.placeholder((V,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  vws = [j * warps + warp for j in range(V // warps)]
  vals = [tuple(res[tok, (vw*32 + lane)*4 + i].load().float() for i in range(4)) for vw in vws]
  phase1 = UOp.group(*(wsum_buf[vw.valid(lane.eq(0))].store(warp_reduce(sum((x*x for x in v), UOp.const(0, dtypes.float32)), full_wave=True))
                       for vw, v in zip(vws, vals)))
  wsum = wsum_buf.after(phase1)
  def inv_of(s:UOp) -> UOp:
    total = sum((wsum[s*wps + j].load() for j in range(wps)), UOp.const(0, dtypes.float32))
    return ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
  stores = [inv[tok, lane.valid(warp.eq(0) & (lane < hc))].store(inv_of(lane.minimum(hc - 1)))]
  for vw, v in zip(vws, vals):
    word = vw*32 + lane
    r = inv_of(vw // wps)
    stores += _q8_stores(q, scale, tok, word // 8, lane % 8, tuple(x * r * weight[word*4 + i].load() for i, x in enumerate(v)))
  return UOp.group(*stores).end(lane, warp, tok).sink(arg=KernelInfo(name="hc_norm_q8_nv", opts_to_apply=()))

@functools.cache
def _hc_lo_q8_kernel(q:UOp, scale:UOp, partials:UOp, inject:UOp|None=None, *, tokens:int, rank:int, n_inject:int, hc:int, C:int) -> UOp:
  """lo = sum_c partials / hc (the generic reduce's order, then the divide): silu(lo[:rank]) quantized, lo[rank:] the inject logits
  (stored by the 8 lanes of each token's first group; n_inject 0 = the final mixer, none). inject is the LAST parameter and only passed
  when stored: the renderer drops a parameter no load/store reads, and the jit's graph runner binds a call's buffers by position (the
  eager runner by ProgramInfo.globals) -- an unused inject in slot 2 shifted partials onto it on the card (NaN logits, 12-04)."""
  groups = rank // Q8_GROUP_SIZE
  rngs, tg, wl = _words(tokens * groups, 1)
  tok, grp = tg // groups, tg % groups
  def lo(row:UOp) -> UOp: return sum((partials[tok, row, c].load() for c in range(C)), UOp.const(0, dtypes.float32)) / hc
  stores = _q8_stores(q, scale, tok, grp, wl, tuple(lo(grp*32 + wl*4 + i).silu() for i in range(4)))
  if n_inject:
    assert inject is not None
    stores.append(inject[tok, wl.valid(grp.eq(0) & (wl < n_inject))].store(lo(rank + wl.minimum(n_inject - 1))))
  return UOp.group(*stores).end(*rngs).sink(arg=KernelInfo(name="hc_lo_q8_nv", opts_to_apply=()))

@functools.cache
def _hc_mix_q8_kernel(mixed:UOp, q:UOp, scale:UOp, res:UOp, inv:UOp, weight:UOp, gate:UOp, mixed16:UOp|None=None, *, tokens:int, hc:int, dim:int,
                      C:int) -> UOp:
  """mixed[e] = sum_s (res * inv_s * w) * sigmoid(sum_c gate partials) over the hc streams, / hc (hc_rms then .mean(2)'s order); fp32 out,
  its q8, and optionally an fp16 copy (mixed16: the GDN block's x.half())"""
  groups = dim // Q8_GROUP_SIZE
  rngs, tg, wl = _words(tokens * groups, 4)
  tok, grp = tg // groups, tg % groups
  def value(e:UOp) -> UOp:
    def stream(s:int) -> UOp:
      i = s*dim + e
      g = sum((gate[tok, i, c].load() for c in range(C)), UOp.const(0, dtypes.float32))
      return res[tok, i].load().float() * inv[tok, s].load() * weight[i].load() * g.sigmoid()
    return sum((stream(s) for s in range(hc)), UOp.const(0, dtypes.float32)) / hc
  es = tuple(grp*32 + wl*4 + i for i in range(4))
  vals = tuple(value(e) for e in es)
  stores = [mixed[tok, e].store(v) for e, v in zip(es, vals)] + _q8_stores(q, scale, tok, grp, wl, vals)
  if mixed16 is not None: stores += [mixed16[tok, e].store(v.cast(dtypes.float16)) for e, v in zip(es, vals)]
  return UOp.group(*stores).end(*rngs).sink(arg=KernelInfo(name="hc_mix_q8_nv", opts_to_apply=()))

def _run(fxn, outs:list[Tensor], *ins:Tensor) -> list[Tensor]: return list(Tensor.custom_kernel(*outs, *ins, fxn=fxn)[:len(outs)])

def hc_norm_q8(res:Tensor, weight:Tensor, hc:int, eps:float) -> tuple[Tensor, Tensor, Tensor]:
  """res (tokens, hc*dim) fp32, weight (hc*dim,) fp32 -> (q, scale) of hc_rms(res) (q8_quantize's (tokens, groups, 8) layout), inv (tokens, hc)"""
  tokens, C = cast(tuple[int, int], res.shape)
  d = res.device
  outs = [Tensor.empty(tokens, C // 32, 8, dtype=dtypes.uint32, device=d), Tensor.empty(tokens, C // 32, dtype=dtypes.float32, device=d),
          Tensor.empty(tokens, hc, dtype=dtypes.float32, device=d)]
  q, scale, inv = _run(functools.partial(_hc_norm_q8_kernel, tokens=tokens, hc=hc, dim=C // hc, eps=eps), outs, res, weight)
  return q, scale, inv

def hc_lo_q8(partials:Tensor, rank:int, hc:int) -> tuple[Tensor, Tensor, Tensor|None]:
  """the down gemv's partials (tokens, rank + n_inject, C) -> (q, scale) of silu(lo[:rank]), inject (tokens, n_inject) or None"""
  tokens, rows, C = cast(tuple[int, int, int], partials.shape)
  n_inject, d = rows - rank, partials.device
  q, scale = Tensor.empty(tokens, rank // 32, 8, dtype=dtypes.uint32, device=d), Tensor.empty(tokens, rank // 32, dtype=dtypes.float32, device=d)
  inject = [Tensor.empty(tokens, n_inject, dtype=dtypes.float32, device=d)] if n_inject else []
  got = Tensor.custom_kernel(q, scale, partials, *inject, fxn=functools.partial(_hc_lo_q8_kernel, tokens=tokens, rank=rank, n_inject=n_inject,
                                                                                hc=hc, C=C))
  return got[0], got[1], (got[3] if n_inject else None)

def hc_mix_q8(res:Tensor, inv:Tensor, weight:Tensor, gate_partials:Tensor, hc:int, want_fp16:bool=False) -> tuple[Tensor, Tensor, Tensor]:
  """-> mixed (tokens, dim) fp32 (want_fp16: its fp16 copy instead) and its (q, scale) -- quantized from the fp32 values either way"""
  tokens, C = cast(tuple[int, int], res.shape)
  dim, d = C // hc, res.device
  outs = [Tensor.empty(tokens, dim, dtype=dtypes.float32, device=d), Tensor.empty(tokens, dim // 32, 8, dtype=dtypes.uint32, device=d),
          Tensor.empty(tokens, dim // 32, dtype=dtypes.float32, device=d)]
  extra = [Tensor.empty(tokens, dim, dtype=dtypes.float16, device=d)] if want_fp16 else []
  fxn = functools.partial(_hc_mix_q8_kernel, tokens=tokens, hc=hc, dim=dim, C=cast(int, gate_partials.shape[-1]))
  got = Tensor.custom_kernel(*outs, res, inv, weight, gate_partials, *extra, fxn=fxn)
  return (got[7] if want_fp16 else got[0]), got[1], got[2]
