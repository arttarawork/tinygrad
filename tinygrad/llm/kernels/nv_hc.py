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
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from tinygrad.llm.kernels.amd import Q8_GROUP_SIZE, Linear, IQ_GRID_SIZES
from tinygrad.llm.kernels.nv import warp_reduce
from tinygrad.llm.kernels.nv_quant import Q8_WORD_LANES, NV_QUANT_TYPES, _q8_pack, _fifo_put, _make_group_dot, _decode_weight

NV_HC_MIX = ContextVar("NV_HC_MIX", 1)  # 0 = the generic HCMixer graph
NV_HC_FP16 = ContextVar("NV_HC_FP16", 1)  # Q4.6a: hc_ffn's kernel also writes the router's fp16 input; 0 = a generic cast kernel
NV_HC_COMBINE = ContextVar("NV_HC_COMBINE", 1)  # Q4.6a: the attention-side combine folded into hc_ffn's norm kernel; 0 = two generic kernels
# Q4.22 #5: the FFN-side combine (routed expert sum + shared expert + hc_combine) folded into the next block's (or output_norm's) hc_norm_q8_nv;
# 0 = today's generic combine reduce + separate hc_norm_q8_nv at the start of the next block.
NV_HC_FFN_COMBINE = ContextVar("NV_HC_FFN_COMBINE", 1)
# Q4.37a: parallelize hc_norm_q8_nv across (token, stream) blocks (tokens*hc blocks x 16 warps instead of tokens blocks x 32 warps; the hc
# streams are independent). 0 = old tokens-block kernel. Bit-identical without the combine; with it (hc_combine_norm_q8) the card's compiler
# rounds a stream's sum of squares differently in rare cases: scale / inv differ by 1 ulp (round 44, logs/qwen4/round44/q437_grid.py).
NV_HC_NORM_SPLIT_STREAM = ContextVar("NV_HC_NORM_SPLIT_STREAM", 1)
# Q4.38: parallelize hc_ffn_combine_norm_q8_nv across (token, stream) blocks (tokens*hc blocks x 16 warps instead of tokens blocks x 32 warps).
# Each thread computes its own 4 ffn_y elements directly in registers (no fy_buf[2048] smem or phase-0 barrier); 0 = old tokens-block kernel.
# Same 1-ulp FMA caveat as NV_HC_NORM_SPLIT_STREAM when nvcc contracts res + ffn_y * inj_s differently.
NV_HC_FFN_SPLIT_STREAM = ContextVar("NV_HC_FFN_SPLIT_STREAM", 1)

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
def _hc_norm_q8_kernel(q:UOp, scale:UOp, inv:UOp, res:UOp, weight:UOp, new_res:UOp|None=None, y:UOp|None=None, inject:UOp|None=None, *,
                       tokens:int, hc:int, dim:int, eps:float, split_stream:bool=False) -> UOp:
  """one block per token (or per (token, stream) when split_stream=True and hc > 1: Q4.37a, 4x SM parallelism, bit-identical); virtual warp v
  owns words v*32 .. v*32+31. Phase 1: each lane's 4 squares -> its virtual warp's butterfly sum in shared memory. Phase 2: a stream's sum of
  sums -> 1/sqrt(mean + eps) (hc_rms's rsqrt as sqrt then reciprocal) -> xn = res * inv * w quantized in place; inv per stream out for
  hc_mix_q8, which recomputes xn rather than reading an fp32 copy of it.
  Q4.6a (new_res, y, inject all given): the hyper-connection combine in front, in model.py hc_combine's order: the residual is
  res + (sum_c y[e, c]) * (2 * sigmoid(inject_s)) with y the producing gemv's split-K partials (tokens, dim, C); it is stored to new_res
  and normed. The partial sum and the combine were two generic kernels in front of this one."""
  wps = dim // 128
  if split_stream and hc > 1:
    warps = next(w for w in range(min(32, wps), 0, -1) if wps % w == 0)
    blk, warp, lane = UOp.range(tokens * hc, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
    tok, s = blk // hc, blk % hc
    wsum_buf = UOp.placeholder((wps,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
    vws = [j * warps + warp for j in range(wps // warps)]
    def load_s(vw:UOp, i:int) -> UOp:
      e_s = (vw * 32 + lane) * 4 + i
      x = res[tok, s * dim + e_s].load().float()
      if y is None or inject is None: return x
      ysum = sum((y[tok, e_s, c].load() for c in range(cast(int, y.shape[-1]))), UOp.const(0, dtypes.float32))
      return x + ysum * (inject[tok, s].load().sigmoid() * 2)
    vals = [tuple(load_s(vw, i) for i in range(4)) for vw in vws]
    res_stores = [] if new_res is None else [new_res[tok, s * dim + (vw * 32 + lane) * 4 + i].store(x)
                                             for vw, v in zip(vws, vals) for i, x in enumerate(v)]
    phase1 = UOp.group(*(wsum_buf[vw.valid(lane.eq(0))].store(warp_reduce(sum((x * x for x in v), UOp.const(0, dtypes.float32)), full_wave=True))
                         for vw, v in zip(vws, vals)))
    wsum = wsum_buf.after(phase1)
    total = sum((wsum[j].load() for j in range(wps)), UOp.const(0, dtypes.float32))
    r = ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
    stores = [inv[tok, s.valid(warp.eq(0) & lane.eq(0))].store(r), *res_stores]
    for vw, v in zip(vws, vals):
      word = (s * wps + vw) * 32 + lane
      stores += _q8_stores(q, scale, tok, word // 8, lane % 8, tuple(x * r * weight[word * 4 + i].load() for i, x in enumerate(v)))
    return UOp.group(*stores).end(lane, warp, blk).sink(arg=KernelInfo(name="hc_norm_q8_nv", opts_to_apply=()))
  V = hc * wps
  warps = next(w for w in range(min(32, V), 0, -1) if V % w == 0)
  tok, warp, lane = UOp.range(tokens, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  wsum_buf = UOp.placeholder((V,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  vws = [j * warps + warp for j in range(V // warps)]
  def load(vw:UOp, i:int) -> UOp:
    idx = (vw*32 + lane)*4 + i
    x = res[tok, idx].load().float()
    if y is None or inject is None: return x
    ysum = sum((y[tok, idx - (vw // wps) * dim, c].load() for c in range(cast(int, y.shape[-1]))), UOp.const(0, dtypes.float32))
    return x + ysum * (inject[tok, vw // wps].load().sigmoid() * 2)
  vals = [tuple(load(vw, i) for i in range(4)) for vw in vws]
  res_stores = [] if new_res is None else [new_res[tok, (vw*32 + lane)*4 + i].store(x) for vw, v in zip(vws, vals) for i, x in enumerate(v)]
  phase1 = UOp.group(*(wsum_buf[vw.valid(lane.eq(0))].store(warp_reduce(sum((x*x for x in v), UOp.const(0, dtypes.float32)), full_wave=True))
                       for vw, v in zip(vws, vals)))
  wsum = wsum_buf.after(phase1)
  def inv_of(s:UOp) -> UOp:
    total = sum((wsum[s*wps + j].load() for j in range(wps)), UOp.const(0, dtypes.float32))
    return ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
  stores = [inv[tok, lane.valid(warp.eq(0) & (lane < hc))].store(inv_of(lane.minimum(hc - 1))), *res_stores]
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

# ******** Q4.8a: hc_lo_q8 -> up q8 gemv -> hc_mix_q8 as one kernel ********

NV_HC_UP_MIX = ContextVar("NV_HC_UP_MIX", 1)  # 0 = the three launches above (hc_lo_q8, the up gemv, hc_mix_q8)
# Q4.16: cooperative per-warp q8 pack of act[0..255] + warp-reduce output pack in hc_up_mix_nv (removes 32x redundant per-thread pack and
# 248x redundant global q/scale stores per block). 0 = old per-thread pack.
NV_HC_UP_MIX_COOP = ContextVar("NV_HC_UP_MIX_COOP", 1)
# Q4.30: tile tokens > 1 inside hc_up_mix_nv (blk = groups, loop tokens inside each stream) so up weights stream from DRAM once per call
# instead of once per token (T4.132 / Q4.24 #2c). 0 = old tokens*groups grid.
NV_HC_UP_MIX_TILE = ContextVar("NV_HC_UP_MIX_TILE", 1)
# Q4.37b: gate hc_up_mix_nv's redundant per-subwarp stores (mixed, mixed16, sm on g == 0; sq on lane < 8; ss on lane == 0) instead of
# all 8 lanes / 32 lanes writing identical values (100 % bit-identical). 0 = old ungated stores.
NV_HC_UP_MIX_GATE = ContextVar("NV_HC_UP_MIX_GATE", 1)
UP_MIX_RANK, UP_MIX_WARPS = 256, 8  # 8 q8 groups of act = 8 lanes per up row; 8 warps x 4 elements = one 32-element q8 group of mixed

def hc_up_mix_ok(rank:int, dim:int, ggml_type:int|None) -> bool:
  return bool(NV_HC_UP_MIX.value) and rank == UP_MIX_RANK and dim % 32 == 0 and ggml_type in NV_QUANT_TYPES and ggml_type not in IQ_GRID_SIZES

def _sum8(val:UOp) -> UOp:
  """the up gemv's full-warp butterfly (_decode_linear) over a row whose 8 groups sit in lanes 0-7 and zeros in 8-31, on an 8-lane group:
  the zero lanes' two adds were exact, so the tree is the same -- except that nvcc could contract this tree's first add with the dot's last
  multiply (one rounding: Q4.6b's subwarp note); __fadd_rn is never contracted, as the gemv's `dot + 0` (an fma with 0) rounded the product"""
  for off in (4, 2, 1):
    other = UOp(Ops.CUSTOM, src=(val,), arg=(f"__shfl_xor_sync(0xffffffff, {{0}}, {off})", dtypes.float))
    val = UOp(Ops.CUSTOM, src=(val, other), arg=("__fadd_rn({0}, {1})", dtypes.float)) if off == 4 else val + other
  return val

@functools.cache
def _hc_up_mix_kernel(mixed:UOp, q:UOp, scale:UOp, partials:UOp, raw:UOp, res:UOp, inv:UOp, weight:UOp, *rest:UOp, tokens:int, hc:int,
                      dim:int, C:int, ggml_type:int, n_inject:int, fp16:bool, coop:bool=True, tile:bool=True,
                      gate_stores:bool=False) -> UOp:
  """one block per 32-element group of mixed (or per (token, group) when tile=False / tokens==1), 8 warps. rest = [mixed16 if fp16] +
  [inject if n_inject] (inject LAST: see _hc_lo_q8_kernel). (1) thread t: act[t] = silu(sum_c partials[t, c] / hc) into shared memory
  (hc_lo_q8's values), and the inject logits; (2) Q4.16 (coop=True): each warp cooperatively quantizes its own 32-element group of act into
  shared (sq, ss) once, then lane reads group g = lane % 8; (3) sub-warp j = lane // 8 of warp w owns element e = 32*G + 4*w + j: each lane
  dots group g of the hc up rows s*dim + e (Q4.30 tile=True, tokens > 1: outer loop over stream s, inner over tok so group_dot's weight loads
  and unpack hash-cons to ONE DRAM read across all tokens), the 8-lane sum (_sum8) is the gate, and mixed[e] = sum_s res * inv_s * w *
  sigmoid(gate) / hc; (4) the 32 mixed values through shared memory -> their q8."""
  rank, groups = UP_MIX_RANK, dim // Q8_GROUP_SIZE
  mixed16 = rest[0] if fp16 else None
  inject = rest[-1] if n_inject else None
  if tile and tokens > 1:
    G, warp, lane = UOp.range(groups, 0, AxisType.GLOBAL), UOp.range(UP_MIX_WARPS, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
    tid, g = warp * 32 + lane, lane % 8
    def lo_t(t:int, row:UOp) -> UOp: return sum((partials[t, row, c].load() for c in range(C)), UOp.const(0, dtypes.float32)) / hc
    stores = []
    if n_inject:
      assert inject is not None
      for t in range(tokens):
        stores.append(inject[t, tid.valid(G.eq(0) & (tid < n_inject))].store(lo_t(t, rank + tid.minimum(n_inject - 1))))
    sa = UOp.placeholder((tokens, rank), dtypes.float32, slot=40, addrspace=AddrSpace.LOCAL)
    act_vs = [lo_t(t, tid).silu() for t in range(tokens)]
    sa = sa.after(UOp.group(*(sa[t, tid].store(act_vs[t]) for t in range(tokens))).barrier())
    if coop:
      sq = UOp.placeholder((tokens, UP_MIX_WARPS, 8), dtypes.uint32, slot=42, addrspace=AddrSpace.LOCAL)
      ss = UOp.placeholder((tokens, UP_MIX_WARPS), dtypes.float32, slot=43, addrspace=AddrSpace.LOCAL)
      pack_stores = []
      for t in range(tokens):
        wscale = (warp_reduce(act_vs[t].abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
        sq_g = lane.valid(lane < 8) if gate_stores else g
        ss_w = warp.valid(lane.eq(0)) if gate_stores else warp
        pack_stores += [sq[t, warp, sq_g].store(_q8_pack(tuple(sa[t, warp * 32 + g * 4 + i].load() for i in range(4)), wscale)),
                        ss[t, ss_w].store(wscale)]
      pack_done = UOp.group(*pack_stores).barrier()
      sq, ss = sq.after(pack_done), ss.after(pack_done)
      xs_t = [ss[t, g].load() for t in range(tokens)]
      xwords_t = [[sq[t, g, w].load() for w in range(8)] for t in range(tokens)]
    else:
      xs_t, xwords_t = [], []
      for t in range(tokens):
        av = [sa[t, g * 32 + k].load() for k in range(32)]
        xs = (functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in av)) / 127).maximum(1e-8)
        xs_t.append(xs)
        xwords_t.append([_q8_pack(tuple(av[4*w:4*w + 4]), xs) for w in range(8)])
    group_dot = _make_group_dot(raw, None, ggml_type, rank)
    el = warp * 4 + lane // 8
    e = G * 32 + el
    accs = [UOp.const(0, dtypes.float32) for _ in range(tokens)]
    for s in range(hc):
      i = s * dim + e
      wi = weight[i].load()
      for t in range(tokens):
        gate = sum((_sum8(group_dot(t, i, g, xwords_t[t], xs_t[t])),), UOp.const(0, dtypes.float32))
        accs[t] = accs[t] + res[t, i].load().float() * inv[t, s].load() * wi * gate.sigmoid()
    vals = [a / hc for a in accs]
    e_st, el_st = (e.valid(g.eq(0)), el.valid(g.eq(0))) if gate_stores else (e, el)
    for t in range(tokens):
      stores.append(mixed[t, e_st].store(vals[t]))
      if mixed16 is not None: stores.append(mixed16[t, e_st].store(vals[t].cast(dtypes.float16)))
    sm = UOp.placeholder((tokens, 32), dtypes.float32, slot=41, addrspace=AddrSpace.LOCAL)
    sm = sm.after(UOp.group(*(sm[t, el_st].store(vals[t]) for t in range(tokens))).barrier())
    if coop:
      wl = lane.minimum(7)
      for t in range(tokens):
        gscale = (warp_reduce(sm[t, lane].load().abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
        stores += [q[t, G, lane.valid(warp.eq(0) & (lane < 8))].store(_q8_pack(tuple(sm[t, wl * 4 + i].load() for i in range(4)), gscale)),
                   scale[t, G.valid(warp.eq(0) & lane.eq(0))].store(gscale)]
    else:
      wl = lane % 8
      for t in range(tokens):
        mv = [sm[t, k].load() for k in range(32)]
        gscale = (functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in mv)) / 127).maximum(1e-8)
        stores += [q[t, G, wl].store(_q8_pack(tuple(sm[t, wl * 4 + i].load() for i in range(4)), gscale)), scale[t, G].store(gscale)]
    return UOp.group(*stores).end(lane, warp, G).sink(arg=KernelInfo(name="hc_up_mix_nv", opts_to_apply=()))
  blk, warp, lane = UOp.range(tokens * groups, 0, AxisType.GLOBAL), UOp.range(UP_MIX_WARPS, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tok, G, tid = blk // groups, blk % groups, warp * 32 + lane
  def lo(row:UOp) -> UOp: return sum((partials[tok, row, c].load() for c in range(C)), UOp.const(0, dtypes.float32)) / hc
  sa = UOp.placeholder((rank,), dtypes.float32, slot=40, addrspace=AddrSpace.LOCAL)
  stores = []
  if n_inject:
    assert inject is not None
    stores.append(inject[tok, tid.valid(G.eq(0) & (tid < n_inject))].store(lo(rank + tid.minimum(n_inject - 1))))
  act_v = lo(tid).silu()
  sa = sa.after(sa[tid].store(act_v).barrier())
  g = lane % 8
  if coop:
    wscale = (warp_reduce(act_v.abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
    sq = UOp.placeholder((UP_MIX_WARPS, 8), dtypes.uint32, slot=42, addrspace=AddrSpace.LOCAL)
    ss = UOp.placeholder((UP_MIX_WARPS,), dtypes.float32, slot=43, addrspace=AddrSpace.LOCAL)
    sq_g = lane.valid(lane < 8) if gate_stores else g
    ss_w = warp.valid(lane.eq(0)) if gate_stores else warp
    pack_done = UOp.group(sq[warp, sq_g].store(_q8_pack(tuple(sa[warp * 32 + g * 4 + i].load() for i in range(4)), wscale)),
                          ss[ss_w].store(wscale)).barrier()
    sq, ss = sq.after(pack_done), ss.after(pack_done)
    xs = ss[g].load()
    xwords = [sq[g, w].load() for w in range(8)]
  else:
    av = [sa[g * 32 + k].load() for k in range(32)]
    xs = (functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in av)) / 127).maximum(1e-8)
    xwords = [_q8_pack(tuple(av[4*w:4*w + 4]), xs) for w in range(8)]
  group_dot = _make_group_dot(raw, None, ggml_type, rank)
  el = warp * 4 + lane // 8
  e = G * 32 + el
  def stream(s:int) -> UOp:
    i = s * dim + e
    gate = sum((_sum8(group_dot(tok, i, g, xwords, xs)),), UOp.const(0, dtypes.float32))  # hc_mix_q8's split-K sum over C = 1
    return res[tok, i].load().float() * inv[tok, s].load() * weight[i].load() * gate.sigmoid()
  value = sum((stream(s) for s in range(hc)), UOp.const(0, dtypes.float32)) / hc
  e_st, el_st = (e.valid(g.eq(0)), el.valid(g.eq(0))) if gate_stores else (e, el)
  stores.append(mixed[tok, e_st].store(value))
  if mixed16 is not None: stores.append(mixed16[tok, e_st].store(value.cast(dtypes.float16)))
  sm = UOp.placeholder((32,), dtypes.float32, slot=41, addrspace=AddrSpace.LOCAL)
  sm = sm.after(sm[el_st].store(value).barrier())
  if coop:
    gscale = (warp_reduce(sm[lane].load().abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
    wl = lane.minimum(7)
    stores += [q[tok, G, lane.valid(warp.eq(0) & (lane < 8))].store(_q8_pack(tuple(sm[wl * 4 + i].load() for i in range(4)), gscale)),
               scale[tok, G.valid(warp.eq(0) & lane.eq(0))].store(gscale)]
  else:
    mv = [sm[k].load() for k in range(32)]
    gscale = (functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in mv)) / 127).maximum(1e-8)
    wl = lane % 8
    stores += [q[tok, G, wl].store(_q8_pack(tuple(sm[wl * 4 + i].load() for i in range(4)), gscale)), scale[tok, G].store(gscale)]
  return UOp.group(*stores).end(lane, warp, blk).sink(arg=KernelInfo(name="hc_up_mix_nv", opts_to_apply=()))

def hc_up_mix(down_partials:Tensor, up:Linear, res:Tensor, inv:Tensor, weight:Tensor, hc:int, want_fp16:bool=False,
              keep_fp16:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor|None, Tensor|None]:
  """hc_lo_q8 + the up gemv + hc_mix_q8 in one launch: down_partials (tokens, rank + n_inject, C) fp32, up a quantized (hc*dim, rank) Linear,
  res (tokens, hc*dim) fp32, inv (tokens, hc) -> (mixed or its fp16 copy (want_fp16), q, scale, the fp16 copy if keep_fp16 and not want_fp16,
  inject (tokens, n_inject) or None): hc_mix_q8's returns plus hc_lo_q8's inject"""
  tokens, rows, C = cast(tuple[int, int, int], down_partials.shape)
  n_inject, d = rows - UP_MIX_RANK, res.device
  dim = cast(int, res.shape[1]) // hc
  w = _decode_weight(up)  # nv_q8_linear's views
  outs = [Tensor.empty(tokens, dim, dtype=dtypes.float32, device=d), Tensor.empty(tokens, dim // 32, 8, dtype=dtypes.uint32, device=d),
          Tensor.empty(tokens, dim // 32, dtype=dtypes.float32, device=d)]
  fp16 = want_fp16 or keep_fp16
  extra = ([Tensor.empty(tokens, dim, dtype=dtypes.float16, device=d)] if fp16 else []) + \
          ([Tensor.empty(tokens, n_inject, dtype=dtypes.float32, device=d)] if n_inject else [])
  fxn = functools.partial(_hc_up_mix_kernel, tokens=tokens, hc=hc, dim=dim, C=C, ggml_type=cast(int, up.ggml_type), n_inject=n_inject,
                          fp16=fp16, coop=bool(NV_HC_UP_MIX_COOP.value), tile=bool(NV_HC_UP_MIX_TILE.value),
                          gate_stores=bool(NV_HC_UP_MIX_GATE.value))
  got = Tensor.custom_kernel(*outs, down_partials, Tensor(w.uop.buf_uop), res, inv, weight, *extra, fxn=fxn)
  m16 = got[8] if fp16 else None
  return (got[8] if want_fp16 else got[0]), got[1], got[2], (m16 if keep_fp16 and not want_fp16 else None), (got[-1] if n_inject else None)

def _run(fxn, outs:list[Tensor], *ins:Tensor) -> list[Tensor]: return list(Tensor.custom_kernel(*outs, *ins, fxn=fxn)[:len(outs)])

def hc_norm_q8(res:Tensor, weight:Tensor, hc:int, eps:float) -> tuple[Tensor, Tensor, Tensor]:
  """res (tokens, hc*dim) fp32, weight (hc*dim,) fp32 -> (q, scale) of hc_rms(res) (q8_quantize's (tokens, groups, 8) layout), inv (tokens, hc)"""
  tokens, C = cast(tuple[int, int], res.shape)
  d = res.device
  outs = [Tensor.empty(tokens, C // 32, 8, dtype=dtypes.uint32, device=d), Tensor.empty(tokens, C // 32, dtype=dtypes.float32, device=d),
          Tensor.empty(tokens, hc, dtype=dtypes.float32, device=d)]
  q, scale, inv = _run(functools.partial(_hc_norm_q8_kernel, tokens=tokens, hc=hc, dim=C // hc, eps=eps,
                                         split_stream=bool(NV_HC_NORM_SPLIT_STREAM.value)), outs, res, weight)
  return q, scale, inv

def hc_combine_norm_q8(res:Tensor, y_partials:Tensor, inject:Tensor, weight:Tensor, hc:int, eps:float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Q4.6a: hc_combine(res, sum_c y_partials, inject) then hc_norm_q8 of it, one kernel. res (tokens, hc*dim) fp32, y_partials
  (tokens, dim, C), inject (tokens, hc) -> (new residual (tokens, hc*dim) fp32, q, scale, inv)"""
  tokens, C = cast(tuple[int, int], res.shape)
  d = res.device
  outs = [Tensor.empty(tokens, C // 32, 8, dtype=dtypes.uint32, device=d), Tensor.empty(tokens, C // 32, dtype=dtypes.float32, device=d),
          Tensor.empty(tokens, hc, dtype=dtypes.float32, device=d)]
  got = Tensor.custom_kernel(*outs, res, weight, Tensor.empty(tokens, C, dtype=dtypes.float32, device=d), y_partials, inject,
                             fxn=functools.partial(_hc_norm_q8_kernel, tokens=tokens, hc=hc, dim=C // hc, eps=eps,
                                                   split_stream=bool(NV_HC_NORM_SPLIT_STREAM.value)))
  return got[5], got[0], got[1], got[2]

@functools.cache
def _hc_ffn_combine_norm_q8_kernel(new_res:UOp, q:UOp, scale:UOp, inv:UOp, res:UOp, x_down:UOp, probs:UOp, inject:UOp, weight:UOp,
                                   *rest:UOp, tokens:int, hc:int, dim:int, k:int, Cd:int, Cs:int, has_sg:bool, eps:float,
                                   split_stream:bool=False) -> UOp:
  """Q4.22 #5: FFN hc_combine (sum_ki (sum_c x_down[ki, c]) * probs[ki] + (sum_c shexp[c]) * sg, added to each hc stream scaled by
  2*sigmoid(inject_s)) fused with the next mixer's hc_norm_q8_nv. Phase 0 cooperatively computes ffn_y[0..dim-1] once across the block into
  shared memory so the hc streams reuse it instead of repeating k+1 global reads per stream; phases 1-2 match _hc_norm_q8_kernel bit-for-bit.
  Q4.38 split_stream: one block per (token, stream) (tokens*hc blocks x wps warps), computing each lane's 4 ffn_y elements directly in
  registers (no fy_buf shared memory, 1 fewer barrier, 4x SM parallelism; bit-identical up to 1 ulp compiler FMA rounding on NV)."""
  C = hc * dim
  new_res, q, scale = new_res.reshape(tokens, C), q.reshape(tokens, C // 32, 8), scale.reshape(tokens, C // 32)
  shexp = rest[0] if Cs else None
  sg = rest[1] if (Cs and has_sg) else None
  wps = dim // 128
  if split_stream:
    warps = next(w for w in range(min(32, wps), 0, -1) if wps % w == 0)
    blk, warp, lane = UOp.range(tokens * hc, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
    tok, s = blk // hc, blk % hc
    wsum_buf = UOp.placeholder((wps,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
    def ffn_elem_s(e:UOp) -> UOp:
      routed = sum((sum((x_down[tok * k + ki, e, c].load() for c in range(Cd)), UOp.const(0, dtypes.float32)) * probs[tok, ki].load()
                    for ki in range(k)), UOp.const(0, dtypes.float32))
      if shexp is None: return routed
      sh = sum((shexp[tok, e, c].load() for c in range(Cs)), UOp.const(0, dtypes.float32))
      if sg is not None: sh = sh * sg[tok, 0].load()
      return routed + sh
    inj_s = inject[tok, s].load().sigmoid() * 2
    vws = [j * warps + warp for j in range(wps // warps)]
    vals = [tuple(res[tok, s * dim + (vw * 32 + lane) * 4 + i].load().float() + ffn_elem_s((vw * 32 + lane) * 4 + i) * inj_s
                  for i in range(4)) for vw in vws]
    res_stores = [new_res[tok, s * dim + (vw * 32 + lane) * 4 + i].store(x) for vw, v in zip(vws, vals) for i, x in enumerate(v)]
    phase1 = UOp.group(*(wsum_buf[vw.valid(lane.eq(0))].store(warp_reduce(sum((x*x for x in v), UOp.const(0, dtypes.float32)), full_wave=True))
                         for vw, v in zip(vws, vals))).barrier()
    wsum = wsum_buf.after(phase1)
    total = sum((wsum[j].load() for j in range(wps)), UOp.const(0, dtypes.float32))
    rinv = ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
    inv_flat = inv.reshape(tokens * hc)
    stores = [inv_flat[blk.valid(warp.eq(0) & lane.eq(0))].store(rinv), *res_stores]
    for vw, v in zip(vws, vals):
      word = (s * wps + vw) * 32 + lane
      stores += _q8_stores(q, scale, tok, word // 8, lane % 8, tuple(x * rinv * weight[word * 4 + i].load() for i, x in enumerate(v)))
    return UOp.group(*stores).end(lane, warp, blk).sink(arg=KernelInfo(name="hc_ffn_combine_norm_q8_nv", opts_to_apply=()))
  inv = inv.reshape(tokens, hc)
  V = hc * wps
  warps = next(w for w in range(min(32, V), 0, -1) if V % w == 0)
  tok, warp, lane = UOp.range(tokens, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  fy_buf = UOp.placeholder((dim,), dtypes.float32, slot=49, addrspace=AddrSpace.LOCAL)
  wsum_buf = UOp.placeholder((V,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  steps = -(-dim // (warps * 32))
  def ffn_elem(e:UOp) -> UOp:
    routed = sum((sum((x_down[tok * k + ki, e, c].load() for c in range(Cd)), UOp.const(0, dtypes.float32)) * probs[tok, ki].load()
                  for ki in range(k)), UOp.const(0, dtypes.float32))
    if shexp is None: return routed
    sh = sum((shexp[tok, e, c].load() for c in range(Cs)), UOp.const(0, dtypes.float32))
    if sg is not None: sh = sh * sg[tok, 0].load()
    return routed + sh
  fy_stores = []
  for r in range(steps):
    e = (r * warps + warp) * 32 + lane
    if steps * warps * 32 > dim: e = e.minimum(dim - 1)
    fy_stores.append(fy_buf[e].store(ffn_elem(e)))
  fy = fy_buf.after(UOp.group(*fy_stores).barrier())
  vws = [j * warps + warp for j in range(V // warps)]
  def load(vw:UOp, i:int) -> UOp:
    idx = (vw * 32 + lane) * 4 + i
    s = vw // wps
    return res[tok, idx].load().float() + fy[idx - s * dim].load() * (inject[tok, s].load().sigmoid() * 2)
  vals = [tuple(load(vw, i) for i in range(4)) for vw in vws]
  res_stores = [new_res[tok, (vw * 32 + lane) * 4 + i].store(x) for vw, v in zip(vws, vals) for i, x in enumerate(v)]
  phase1 = UOp.group(*(wsum_buf[vw.valid(lane.eq(0))].store(warp_reduce(sum((x*x for x in v), UOp.const(0, dtypes.float32)), full_wave=True))
                       for vw, v in zip(vws, vals)))
  wsum = wsum_buf.after(phase1)
  def inv_of(s:UOp) -> UOp:
    total = sum((wsum[s * wps + j].load() for j in range(wps)), UOp.const(0, dtypes.float32))
    return ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
  stores = [inv[tok, lane.valid(warp.eq(0) & (lane < hc))].store(inv_of(lane.minimum(hc - 1))), *res_stores]
  for vw, v in zip(vws, vals):
    word = vw * 32 + lane
    rinv = inv_of(vw // wps)
    stores += _q8_stores(q, scale, tok, word // 8, lane % 8, tuple(x * rinv * weight[word * 4 + i].load() for i, x in enumerate(v)))
  return UOp.group(*stores).end(lane, warp, tok).sink(arg=KernelInfo(name="hc_ffn_combine_norm_q8_nv", opts_to_apply=()))

def hc_ffn_combine_norm_q8(res:Tensor, x_down:Tensor, probs:Tensor, inject:Tensor, weight:Tensor, hc:int, eps:float,
                           shexp:Tensor|None=None, sg:Tensor|None=None, flat_invalids:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Q4.22 #5: FFN hc_combine + next mixer's hc_norm_q8 in one kernel. res (tokens, hc*dim) fp32, x_down (tokens*k, dim, Cd) fp32,
  probs (tokens, k) fp32, inject (tokens, hc) fp32, weight (hc*dim,) fp32, optional shexp (tokens, dim, Cs) and sg (tokens, 1) ->
  (new_res, q, scale, inv). flat_invalids=True (inside @function(precompile=True)): allocate the four outputs as 1D Tensor.invalids so
  tensor.py's _precompiled_output_redirect rebinds them directly to the @function's output buffers with zero copy kernels."""
  tokens, C = cast(tuple[int, int], res.shape)
  dim, k, Cd = C // hc, cast(int, probs.shape[1]), cast(int, x_down.shape[-1])
  d = res.device
  if flat_invalids:
    outs = [Tensor.invalids(tokens * C, dtype=dtypes.float32, device=d), Tensor.invalids(tokens * (C // 32) * 8, dtype=dtypes.uint32, device=d),
            Tensor.invalids(tokens * (C // 32), dtype=dtypes.float32, device=d), Tensor.invalids(tokens * hc, dtype=dtypes.float32, device=d)]
  else:
    outs = [Tensor.empty(tokens, C, dtype=dtypes.float32, device=d), Tensor.empty(tokens, C // 32, 8, dtype=dtypes.uint32, device=d),
            Tensor.empty(tokens, C // 32, dtype=dtypes.float32, device=d), Tensor.empty(tokens, hc, dtype=dtypes.float32, device=d)]
  probs_b = probs if probs.dtype == dtypes.float32 and probs.uop.has_buffer_identity(after_ok=True) else probs.float().contiguous()
  extra: list[Tensor] = []
  Cs, has_sg = 0, False
  if shexp is not None:
    Cs = cast(int, shexp.shape[-1])
    extra.append(shexp)
    if sg is not None:
      has_sg = True
      extra.append(sg if sg.dtype == dtypes.float32 and sg.uop.has_buffer_identity(after_ok=True) else sg.float().contiguous())
  fxn = functools.partial(_hc_ffn_combine_norm_q8_kernel, tokens=tokens, hc=hc, dim=dim, k=k, Cd=Cd, Cs=Cs, has_sg=has_sg, eps=eps,
                          split_stream=bool(NV_HC_FFN_SPLIT_STREAM.value))
  got = Tensor.custom_kernel(*outs, res, x_down, probs_b, inject, weight, *extra, fxn=fxn)
  return got[0], got[1], got[2], got[3]

def hc_lo_q8(partials:Tensor, rank:int, hc:int) -> tuple[Tensor, Tensor, Tensor|None]:
  """the down gemv's partials (tokens, rank + n_inject, C) -> (q, scale) of silu(lo[:rank]), inject (tokens, n_inject) or None"""
  tokens, rows, C = cast(tuple[int, int, int], partials.shape)
  n_inject, d = rows - rank, partials.device
  q, scale = Tensor.empty(tokens, rank // 32, 8, dtype=dtypes.uint32, device=d), Tensor.empty(tokens, rank // 32, dtype=dtypes.float32, device=d)
  inject = [Tensor.empty(tokens, n_inject, dtype=dtypes.float32, device=d)] if n_inject else []
  got = Tensor.custom_kernel(q, scale, partials, *inject, fxn=functools.partial(_hc_lo_q8_kernel, tokens=tokens, rank=rank, n_inject=n_inject,
                                                                                hc=hc, C=C))
  return got[0], got[1], (got[3] if n_inject else None)

def hc_mix_q8(res:Tensor, inv:Tensor, weight:Tensor, gate_partials:Tensor, hc:int, want_fp16:bool=False,
              keep_fp16:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor|None]:
  """-> mixed (tokens, dim) fp32 (want_fp16: its fp16 copy instead) and its (q, scale) -- quantized from the fp32 values either way --
  and (keep_fp16, Q4.6a) the fp16 copy next to the fp32 mixed (the MoE router's f16 gemv input), else None"""
  tokens, C = cast(tuple[int, int], res.shape)
  dim, d = C // hc, res.device
  outs = [Tensor.empty(tokens, dim, dtype=dtypes.float32, device=d), Tensor.empty(tokens, dim // 32, 8, dtype=dtypes.uint32, device=d),
          Tensor.empty(tokens, dim // 32, dtype=dtypes.float32, device=d)]
  fxn = functools.partial(_hc_mix_q8_kernel, tokens=tokens, hc=hc, dim=dim, C=cast(int, gate_partials.shape[-1]))
  extra = [Tensor.empty(tokens, dim, dtype=dtypes.float16, device=d)] if want_fp16 or keep_fp16 else []
  got = Tensor.custom_kernel(*outs, res, inv, weight, gate_partials, *extra, fxn=fxn)
  return (got[7] if want_fp16 else got[0]), got[1], got[2], (got[7] if keep_fp16 and not want_fp16 else None)

# Q4.6a: an fp32 mixer output -> the fp16 copy its kernel also wrote (bounded FIFO, nv_quant's idiom: read back within the same block)
_fp16_copies: dict[UOp, UOp] = {}

def register_fp16_copy(x:Tensor, x16:Tensor) -> None: _fifo_put(_fp16_copies, x.uop, x16.uop)
def fp16_copy(x:Tensor) -> Tensor|None: return None if (u := _fp16_copies.get(x.uop)) is None else Tensor(u)

# ******** Q4.6a: the MoE routing of a decode/VERIFY step as one kernel ********

NV_MOE_ROUTE = ContextVar("NV_MOE_ROUTE", 1)  # 0 = the generic top-k + softmax + shared-expert gate (5-6 small kernels per block)

@functools.cache
def _moe_route_kernel(sel:UOp, probs:UOp, sg:UOp, logits:UOp, x:UOp, wsh:UOp, *, tokens:int, experts:int, k:int, dim:int) -> UOp:
  """one block of `experts` threads per token, thread j = expert j. Its rank among the router logits is model.py pairwise_topk's
  (#i with l_j > l_i, or l_j == l_i and j < i; one REDUCE loop over the row). Each thread stores its logit and id at slot `rank` of
  shared memory (a permutation: no gate), so after the barrier slots experts-k .. experts-1 are the top k in pairwise_topk's ascending
  order; thread s < k writes sel[s] and probs[s] = exp(l - max) / sum over the k (softmax's ops in its order). The shared-expert gate
  sg = sigmoid(sum_d x[d] * wsh[d]) rides along (per-thread strided partial, warp butterfly, one shared slot per warp)."""
  warps = experts // 32
  tok, warp, lane = UOp.range(tokens, 0, AxisType.GLOBAL), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tid = warp * 32 + lane
  lj = logits[tok, tid].load()
  acc = UOp.placeholder((1,), dtypes.int32, slot=1, addrspace=AddrSpace.REG)
  acc = acc.after(acc.after(tok).store(acc.const_like(0)))
  i = UOp.range(experts, 2, AxisType.REDUCE)
  li = logits[tok, i].load()
  beat = (lj > li) | (lj.eq(li) & (tid < i))
  acc = acc.after(acc[0].store(acc.after(i)[0].load() + beat.where(1, 0)).end(i))
  rank = acc[0].load().maximum(0).minimum(experts - 1)
  part = sum((x[tok, tid + experts * r].load().float() * wsh[tid + experts * r].load() for r in range(dim // experts)),
             UOp.const(0, dtypes.float32))
  sv = UOp.placeholder((experts,), dtypes.float32, slot=10, addrspace=AddrSpace.LOCAL)
  si = UOp.placeholder((experts,), dtypes.int32, slot=11, addrspace=AddrSpace.LOCAL)
  ws = UOp.placeholder((warps,), dtypes.float32, slot=12, addrspace=AddrSpace.LOCAL)
  # ws[warp]: every lane stores the same butterfly total (a lane gate on an index without the lane would be dropped, see nv_qsa)
  bar = UOp.group(sv[rank].store(lj), si[rank].store(tid.cast(dtypes.int32)), ws[warp].store(warp_reduce(part, full_wave=True))).barrier()
  sv, si, ws = sv.after(bar), si.after(bar), ws.after(bar)
  m = sv[experts - 1].load()
  total = sum(((sv[experts - k + s].load() - m).exp() for s in range(k)), UOp.const(0, dtypes.float32))
  s_own = tid.minimum(k - 1)
  dot = sum((ws[w].load() for w in range(warps)), UOp.const(0, dtypes.float32))
  stores = [sel[tok, tid.valid(tid < k)].store(si[experts - k + s_own].load()),
            probs[tok, tid.valid(tid < k)].store((sv[experts - k + s_own].load() - m).exp() / total),
            sg[tok, tid.valid(tid.eq(0))].store(dot.sigmoid())]
  return UOp.group(*stores).end(lane, warp, tok).sink(arg=KernelInfo(name="moe_route_nv", opts_to_apply=()))

def moe_route_ok(experts:int, k:int, dim:int) -> bool: return experts % 32 == 0 and experts <= 1024 and 0 < k <= 32 and dim % experts == 0

def moe_route(logits:Tensor, x:Tensor, wsh:Tensor, k:int) -> tuple[Tensor, Tensor, Tensor]:
  """logits (tokens, E) fp32 router output, x (tokens, D) fp32 the FFN input, wsh (D,) fp32 the shared-expert gate weight ->
  sel (tokens, k) int32 (pairwise_topk's order), probs (tokens, k) fp32 (softmax over the k), sg (tokens, 1) fp32 = sigmoid(x . wsh)"""
  tokens, E = cast(tuple[int, int], logits.shape)
  d = logits.device
  outs = [Tensor.empty(tokens, k, dtype=dtypes.int32, device=d), Tensor.empty(tokens, k, dtype=dtypes.float32, device=d),
          Tensor.empty(tokens, 1, dtype=dtypes.float32, device=d)]
  got = Tensor.custom_kernel(*outs, logits, x, wsh, fxn=functools.partial(_moe_route_kernel, tokens=tokens, experts=E, k=k,
                                                                          dim=cast(int, x.shape[-1])))
  return got[0], got[1], got[2]
