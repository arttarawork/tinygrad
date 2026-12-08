"""T4.98c: NV port of amd.py's quantized-linear decode kernel (Q4_K/Q5_K/Q6_K/IQ4_XS) plus formats amd.py doesn't
have (Q8_0, Q4_0; T4.98i adds Q4_1, IQ4_NL) -- CUDA-C (sm_70+) intrinsics mirroring amd.py's RDNA3 ones (__dp4a for sudot4,
__byte_perm for v_perm_b32, __shfl_xor_sync for ds_swizzle via kernels/nv.py's warp_reduce). Same q8-activation
design as amd.py: q8_quantize turns the activation into int8 words + a per-32-group float scale, group_dot does
one 32-lane warp per (token, output, chunk-of-32-groups) with a dp4a dot per group, warp_reduce sums the lanes.
Decode-only (tokens<=4): the WMMA gemm path (amd.py's _q5_linear_f16_wmma_kernel/_iq4_linear_f16_wmma_kernel
equivalent) is T4.98f. Dispatch: amd.py's Linear.__call__ calls nv_q8_linear when NV_CUSTOM_QUANT=1 (default 0)
on an NV device with a supported ggml_type; nv_q8_linear returns None for anything it doesn't cover (big batches,
symbolic token counts, unsupported formats) and the caller falls back to the generic dequant+matmul path."""
from __future__ import annotations
import functools, math
from typing import Callable, cast
from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ContextVar
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from tinygrad.renderer import Estimates
from tinygrad.llm.kernels.amd import (
  Linear, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, Q4_0, Q4_1, IQ4_NL, Q3_K, IQ3_XXS, IQ3_S, GGML_BLOCK_SIZE, Q8_GROUP_SIZE, Q4_WORDS, Q5_WORDS,
  Q6_BYTES, IQ4_WORDS, _half, _q5_scales, _iq4_scales, IQ_GRID_SIZES, kernel_var)
from tinygrad.llm.kernels.nv import warp_reduce, _nv_device_ok, iq_grid

NV_CUSTOM_QUANT = ContextVar("NV_CUSTOM_QUANT", 0)  # 0 = never take this path, even on NV (default: byte-identical everywhere)
NV_QUANT_TYPES = (Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, Q4_0, Q4_1, IQ4_NL, Q3_K, IQ3_XXS, IQ3_S)  # T4.98k adds the three 3-bit formats
# T4.125d: output rows per warp in the decode gemv (1, 2, or default 4) -- _decode_linear falls back to 1 when it
# doesn't divide out_features. Read only in nv_q8_linear (uncached) and passed into _quant_decode_kernel's cache
# key as rows_per_warp -- never read inside a @functools.cache'd kernel builder (nv_gemm.py's NV_WMMA_TOKEN_TILE
# comment explains why: a cache hit would then silently serve a stale R for a later call with a different knob).
NV_GEMV_ROWS = ContextVar("NV_GEMV_ROWS", 4)  # 10-28 card sweep: R=1 28.6, R=2 28.0, R=4 27.9 ms/step (Q6_K head 1.62 -> 1.20 ms)
# T4.128 (step 6): warps per block of the q8 quantizer for prefill-sized calls (tokens > 4; decode keeps its one-warp blocks). One
# 32-thread block per (token, group) hit Ampere's 16-resident-blocks-per-SM cap: 16 of 48 warp slots, 150-190 GB/s on the card
# (10-28 q8_bench). Read in q8_quantize (uncached) and passed into the cache keys, like NV_GEMV_ROWS
NV_Q8_WARPS = ContextVar("NV_Q8_WARPS", 8)
Q8_WORD_LANES = (4, 2, 1)  # T4.138: xor offsets over a 32-group's 8 lanes (one 4-element word each)
# T4.137: add_rmsnorm_q8's phase 2 over dim/threads blocks per token (1, default) or the one block per token of T4.125b (0, A/B) --
# bit-identical outputs either way
NV_NORM_SPLIT = ContextVar("NV_NORM_SPLIT", 1)
# T4.146: the split decode-width norm on _add_rmsnorm_q8_words_kernel's layout (1, default) or T4.137's (0, A/B) -- bit-identical outputs
NV_NORM_WORDS = ContextVar("NV_NORM_WORDS", 1)
# T4.146: warps per block of the decode-width (tokens <= 4) ffn_act_q8 on _q8_lane_words' layout, or 0 = T4.127a's one-warp-per-group kernel
# (A/B) -- bit-identical outputs. Read in ffn_act_q8 (uncached) and passed into the cache key, like NV_Q8_WARPS
NV_ACT_DECODE_WARPS = ContextVar("NV_ACT_DECODE_WARPS", 2)
# Q4.5a: warps per block of the expert-grouped prefill gemm (_grouped_linear), each R = NV_GEMV_ROWS rows of the same expert. Read in
# nv_expert_grouped_linear (uncached) and passed into the cache key, like NV_GEMV_ROWS
NV_EXPERT_WARPS = ContextVar("NV_EXPERT_WARPS", 4)
# Q4.6b: an expert matrix of fewer than 32 input groups (qwen4exp's ffn_down: 512 inputs = 16 groups) gives each row a sub-warp of that many
# lanes (the next power of two) and the warp several rows, instead of leaving the rest of the warp idle on masked groups. Same sums up to
# fp32 rounding: the full-warp butterfly's first step added the masked lanes' zeros, here the first add is a real one and contracts with the
# dot's last multiply (an FMA), 1-2 ulp (emulator-measured). 0 = one row per warp, the Q4.5a kernel
NV_EXPERT_SUBWARP = ContextVar("NV_EXPERT_SUBWARP", 1)
# Q4.6b: expert_order as one NV kernel (one block: the slots' experts staged in shared memory, each thread counts its slots' places and its
# experts' run starts) instead of three generic S x S reduces (~375 us per 128-token chunk and block on the card); 0 = the generic graph
NV_EXPERT_ORDER = ContextVar("NV_EXPERT_ORDER", 1)
# Q4.8b: the routed-expert kernels (prefill _grp, decode _exp) decode IQ4_XS / IQ4_NL nibbles with _iq4_lut8 (llama.cpp's table prmt) instead
# of _iq4_bytes: the same int8 words, so bit-identical outputs; 0 = _iq4_bytes. Read in nv_expert_linear / nv_expert_grouped_linear (uncached)
NV_EXPERT_IQ4_LUT = ContextVar("NV_EXPERT_IQ4_LUT", 1)
# Q4.22 #1 (Option B): fuse decode routed experts ffn_gate_exps + ffn_up_exps + ffn_act_q8 into ONE 8-warp kernel outputting (q, scale)
# directly for ffn_down_exps (0 = today's 3-kernel path).
NV_EXPERT_GATE_UP_FOLD = ContextVar("NV_EXPERT_GATE_UP_FOLD", 1)
# Q4.24 #1: read Q8_0 decode weights through set_quantized's uint16 view (17 u16s per 34-byte block instead of 34 byte loads;
# bit-identical int8 words, half the load instructions and 3x fewer bit-packing ops). 0 = today's uint8 byte view.
NV_Q8_0_U16 = ContextVar("NV_Q8_0_U16", 1)
# Q4.24 #3: fuse attention q/k/v decode gemvs (same quant format, shared xq/xd) into one 3-pointer launch writing the 3 split-K
# partials buffers directly (-2 launches per attention block = -20/step on Qwen4 QSA + -2/draft on MTP). 0 = 3 separate gemvs.
NV_Q8_QKV_FOLD = ContextVar("NV_Q8_QKV_FOLD", 1)
# Q4.36: sub-warp decode expert gemv when group_count < 32 (Qwen4 ffn_down_exps: in_features=512 = 16 groups -> 16-lane sub-warps, 2x rows
# per warp, zero masked/wasted lanes; __fadd_rn on first butterfly step keeps outputs 100 % bit-identical). 0 = old 32-lane kernel.
NV_EXPERT_DECODE_SUBWARP = ContextVar("NV_EXPERT_DECODE_SUBWARP", 1)
# Q4.39: split _expert_gate_up_act_kernel across 8*chunks warps (16 warps = 512 threads for Qwen4 in_features=2048, chunks=2) instead of
# looping 8 warps serially over chunks, halving unrolled IQ4_XS dots and register pressure per warp (100 % bit-identical). 0 = old 8-warp kernel.
NV_EXPERT_GU_SPLIT = ContextVar("NV_EXPERT_GU_SPLIT", 1)
_QKV_FOLD_TYPES = (Q8_0, Q5_K, Q4_K, Q4_0, IQ4_NL, Q6_K, IQ4_XS)
def _iq4_lut_knob(ggml_type:int) -> int: return int(bool(NV_EXPERT_IQ4_LUT.value)) if ggml_type in (IQ4_XS, IQ4_NL) else 0
def _decode_weight(layer:Linear) -> Tensor:
  if layer.ggml_type in (Q4_0, IQ4_NL, Q6_K) or (layer.ggml_type == Q8_0 and NV_Q8_0_U16.value and layer.packed_u16 is not None):
    return cast(Tensor, layer.packed_u16)
  return layer.weight

def nv_quant_supported(device:str|tuple[str, ...]|None) -> bool:
  if isinstance(device, tuple): device = device[0]
  if device is None or device.split(":")[0] != "NV" or not NV_CUSTOM_QUANT.value: return False
  return _nv_device_ok(device)  # CUDA C renderer + sm_70+: dp4a needs sm_61+, full-mask __shfl_*_sync needs Volta+

# ******** CUDA intrinsics mirroring amd.py's AMDGCN ones ********

def _nv_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
  # __dp4a(int,int,int) is signed x signed x accumulate -- matches amd's sudot4(true,a,true,b,c) exactly (T4.98c)
  return UOp(Ops.CUSTOMI, src=(a.int(), b.int(), c), arg=("__dp4a({}, {}, {})", dtypes.int32))

def _nv_byte_perm(a:UOp, b:UOp, selectors:UOp) -> UOp:
  # AMD v_perm_b32(S0,S1,sel): sel is 4 BYTE-lanes (0-15 each), idx 0-3 <- S1 (2nd arg), 4-7 <- S0 (1st arg) --
  # hardware-verified against test/amd/hw/test_vop3.py::TestPermMore.test_v_perm_b32_select_high_bytes (S0=
  # 0x03020100, S1=0x07060504, sel picks indices 4,5,6,7 -> result reconstructs S0 byte-for-byte). CUDA's
  # __byte_perm(x,y,s) (prmt.b32) is the opposite: idx 0-3 <- x (1st arg), 4-7 <- y (2nd arg) -- so a/b swap
  # below. It also only reads 4 NIBBLES packed into sel's low 16 bits, not 4 bytes spread across all 32 like
  # AMD's -- repack the byte-lanes amd.py's callers build (_iq4_bytes: each lane already a 0-15 value, high
  # nibble zero) into that layout. T4.98c
  a32, b32, sel = a.cast(dtypes.uint32), b.cast(dtypes.uint32), selectors.cast(dtypes.uint32)
  nv_sel = sum(((sel >> (4*i)) & (0xf << (4*i)) for i in range(4)), UOp.const(0, dtypes.uint32))
  return UOp(Ops.CUSTOMI, src=(b32, a32, nv_sel), arg=("__byte_perm({}, {}, {})", dtypes.uint32))

def _nv_load(ptr:UOp, lanes:int|None=None) -> UOp:
  if lanes is None:
    # amd's __builtin_nontemporal_load is a cache-bypass hint with no direct CUDA equivalent wired here; __ldg is
    # a possible perf lever to try once this runs on real hardware (T4.98c) -- a plain load is correct either way
    return ptr.load() if ptr.op is Ops.INDEX else ptr
  assert ptr.op is Ops.INDEX
  buf, coords = ptr.src[0], ptr.src[1:]
  idx = sum((coord*math.prod(buf.shape[i+1:]) for i,coord in enumerate(coords)), UOp.const(0))
  return UOp(Ops.SHRINK, src=(buf.flatten(), idx, UOp.const(lanes))).load(dtype=ptr.dtype)

def _nv_prmt(x:UOp, y:UOp, selectors:UOp) -> UOp:
  # Q4.8b: CUDA's own __byte_perm(x, y, s) convention -- output byte n = byte s_n of the 8-byte (x low, y high), s_n = nibble n of s's low
  # 16 bits. Every caller keeps s_n <= 7 (bit 3 is prmt's sign-replicate mode), so the intrinsic and an emulator agree on every input.
  # Ops.CUSTOM, not CUSTOMI: each result is a named variable placed where its sources are ready -- before the grouped gemm's per-expert
  # loop for weight words -- instead of an expression inlined (and repeated) at every use inside it
  return UOp(Ops.CUSTOM, src=(x.cast(dtypes.uint32), y.cast(dtypes.uint32), selectors.cast(dtypes.uint32)),
             arg=("__byte_perm({}, {}, {})", dtypes.uint32))

_KV = tuple(v & 0xff for v in (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113))  # ggml kvalues_iq4nl, as bytes
_KV_WORDS = tuple(sum(_KV[4*w + i] << (8*i) for i in range(4)) for w in range(4))

def _iq4_lut8(q4:UOp) -> tuple[UOp, UOp]:
  """Q4.8b (NV_EXPERT_IQ4_LUT): the kvalues_iq4nl values of a packed IQ4 word's 8 nibbles as two dp4a words -- (low nibbles of bytes 0-3,
  high nibbles of bytes 0-3) = what _iq4_bytes(q4, 0) and _iq4_bytes(q4, 4) return, bit for bit. llama.cpp's get_int_from_table_16: the
  nibbles index the table directly (two 8-byte halves by the low 3 bits, the 4th bit picks the half), 8 prmt + 5 logic ops per 8 weights
  instead of _iq4_bytes's per-byte -> per-nibble selector repacks (~27 ops per 4 weights; the grouped IQ4_XS prefill gemm was bound on
  them). The selectors are masked to 3 bits, so prmt's sign mode never fires."""
  q4 = q4.cast(dtypes.uint32)
  lo3, half = q4 & 0x77777777, ((q4 >> 1) & 0x44444444) | 0x32103210  # nibble n: q & 7, and n%4 + 4*(bit 3 of q) = the half to take
  kv = [UOp.const(w, dtypes.uint32) for w in _KV_WORDS]
  tmp = [_nv_prmt(_nv_prmt(kv[0], kv[1], lo3 >> sh), _nv_prmt(kv[2], kv[3], lo3 >> sh), half >> sh) for sh in (0, 16)]
  return _nv_prmt(tmp[0], tmp[1], UOp.const(0x6420, dtypes.uint32)), _nv_prmt(tmp[0], tmp[1], UOp.const(0x7531, dtypes.uint32))

def _iq4_bytes(packed:UOp, shift:int) -> UOp:
  # verbatim amd.py's _iq4_bytes with _nv_byte_perm in place of _amd_byte_perm (T4.98c)
  selectors = (packed >> shift) & 0x0f0f0f0f
  low = _nv_byte_perm(UOp.const(0xf6eaddcf, dtypes.uint32), UOp.const(0xbfad9881, dtypes.uint32), selectors)
  high = _nv_byte_perm(UOp.const(0x71594535, dtypes.uint32), UOp.const(0x26190d01, dtypes.uint32), selectors & 0x07070707)
  return _nv_byte_perm(high, low, 0x03020100 | ((selectors & 0x08080808) >> 1))

# ******** q8-activation quant linear (verbatim amd.py structure; warp_reduce is the only device-specific piece) ********

def _subwarp_sum(val:UOp, offsets:tuple[int, ...]) -> UOp:
  """Q4.36: sub-warp xor butterfly matching full-warp warp_reduce over zero-masked trailing lanes bit-for-bit: __fadd_rn on the first step
  prevents nvcc from contracting it into an FMA with the dot's last multiply (nv_hc._sum8's idiom)."""
  for i, off in enumerate(offsets):
    other = UOp(Ops.CUSTOM, src=(val,), arg=(f"__shfl_xor_sync(0xffffffff, {{0}}, {off})", dtypes.float))
    val = UOp(Ops.CUSTOM, src=(val, other), arg=("__fadd_rn({0}, {1})", dtypes.float)) if i == 0 else val + other
  return val

def _decode_linear(out:UOp, xq:UOp, xd:UOp, out_features:int, group_count:int, group_dot, name:str, rows_per_warp:int=1,
                   sel:UOp|None=None, act_div:int=1, experts:int=0, subwarp:int=0) -> UOp:
  # T4.125d: R output rows per warp amortise the per-group activation load (xwords/xd) over R weight dots instead of
  # one -- a lane's 18-byte Q4_0 weight block is smaller than the 32 B of activation words + scale it loads to dot
  # it, so at R=1 the gemv moves more activation bytes than weight bytes per dot (llama.cpp's mmvq does the same
  # amortisation over several rows). R rows are a plain Python loop producing R values/warp_reduces/stores, grouped
  # before .end() -- NOT a new LOCAL range: the lane range stays exactly the 32-wide one this function always built,
  # because warp_reduce's butterfly shuffle combines whichever 32 threads the hardware warp maps these lanes to
  # regardless of R (nv-custom-kernel-lane-split memory note: shuffle reductions here are lane-identity-agnostic).
  # Q4.4c: sel (S,) int32 = the MoE expert gemv. out (S, out_features, C): row o of slot s dots weight row sel[s]*out_features + o (the
  # (E, out, in) expert tensor's rows) with activation row s // act_div (act_div = top-k: every slot of a token reads its x; 1: its own
  # act row; sel is clamped to [0, experts): an out-of-range id reads a real expert, never past the weight). The R rows of a warp stay
  # inside one slot (R | out_features), so the hoisted activation load still serves all R.
  slots = cast(int, out.shape[0]) if sel is not None else 1
  if sel is not None and subwarp and 1 <= group_count < 32:
    L = 1 << (group_count - 1).bit_length()
    sub = 32 // L
    R = rows_per_warp if out_features % (rows_per_warp * sub) == 0 else (1 if out_features % sub == 0 else 0)
    if sub > 1 and R > 0:
      per_slot = out_features // (R * sub)
      output = UOp.range(slots * per_slot, 0, AxisType.GLOBAL)
      lane = UOp.range(32, -1, AxisType.WARP)  # never split: % and // on lane stay aligned to hardware sub-warps
      glane, sub_id = lane % L, lane // L
      safe_group = glane if group_count % L == 0 else glane.minimum(group_count - 1)
      slot, out_in_slot = output // per_slot, output % per_slot
      tok = slot // act_div
      exp_base = sel[slot].cast(dtypes.weakint).maximum(0).minimum(experts - 1) * out_features
      row_base = (out_in_slot * sub + sub_id) * R
      xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
      offsets = tuple(1 << i for i in reversed(range(L.bit_length() - 1)))
      out_flat = out.reshape(slots * out_features)
      stores = []
      for r in range(R):
        row_o = row_base + r
        dot = group_dot(tok, exp_base + row_o, safe_group, xwords, xs)
        if group_count % L: dot = (glane < group_count).where(dot, UOp.const(0, dtypes.float32))
        total = _subwarp_sum(dot, offsets) if offsets else dot
        stores.append(out_flat[(slot * out_features + row_o).valid(glane.eq(0))].store(total.cast(out.dtype)))
      return UOp.group(*stores).end(output, lane).sink(arg=KernelInfo(name=name, opts_to_apply=()))
  R = rows_per_warp if out_features % rows_per_warp == 0 else 1  # fall back when R doesn't divide out_features
  row_groups = slots * out_features // R
  chunks = (group_count+31)//32
  # T4.132: tokens > 1 (speculative decoding's VERIFY, <= 4 tokens) are a Python loop inside the warp, not a range: each warp dots its
  # weight rows with every token's activation, so the weights stream from DRAM once per call instead of once per token (a width-4
  # VERIFY cost ~4 decode steps on the card: +18 ms per extra token). group_dot's weight loads/unpack don't depend on the token, so the
  # T copies hash-cons to one load. tokens == 1 builds exactly the graph it always did.
  tokens = cast(int, out.shape[0]) if sel is None else 1
  token_output_chunk, lane = UOp.range((tokens if tokens == 1 else 1)*row_groups*chunks, 0), UOp.range(32, 1, axis_type=AxisType.LOCAL)
  token, output, chunk = token_output_chunk // (row_groups*chunks), (token_output_chunk//chunks) % row_groups, token_output_chunk % chunks
  group = lane+chunk*32
  safe_group = group if group_count % 32 == 0 else group.minimum(group_count-1)
  # the activation (xwords/xs) depends only on (token, group), never on the output row -- load it once per lane and
  # reuse it for all R rows below, instead of reloading it inside group_dot once per row (R=1: identical load, same
  # clamped safe_group the original inline ternary passed into group_dot, just hoisted one level up).
  def value(tok:UOp|int, row:UOp, xwords:UOp, xs:UOp) -> UOp:
    dot = group_dot(tok, row, safe_group, xwords, xs)
    return dot if group_count % 32 == 0 else (group < group_count).where(dot, UOp.const(0, dtypes.float32))
  rows = tuple(output if R == 1 else output*R + r for r in range(R))  # R==1: no extra output*1+0 node -- bit-for-bit the old row index
  stores = []
  if sel is not None:
    slot = rows[0] // out_features
    tok, wbase = slot // act_div, sel[slot].cast(dtypes.weakint).maximum(0).minimum(experts-1) * out_features - slot * out_features
    xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
    totals = tuple(warp_reduce(value(tok, wbase + row, xwords, xs), full_wave=True) for row in rows)
    stores += [out[slot, row - slot*out_features, chunk.valid(lane.eq(0))].store(total.cast(out.dtype)) for row, total in zip(rows, totals)]
  for tok in (() if sel is not None else (token,) if tokens == 1 else range(tokens)):
    xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
    totals = tuple(warp_reduce(value(tok, row, xwords, xs), full_wave=True) for row in rows)
    stores += [out[tok, row, chunk.valid(lane.eq(0))].store(total.cast(out.dtype)) for row, total in zip(rows, totals)]
  return UOp.group(*stores).end(token_output_chunk, lane).sink(arg=KernelInfo(name=name, opts_to_apply=()))

def _grouped_linear(out:UOp, raw:UOp, xq:UOp, xd:UOp, out_features:int, group_count:int, group_dot, name:str, rows_per_warp:int, order:UOp,
                    start:UOp, act_div:int, experts:int, warps:int, subwarp:int=0) -> UOp:
  """Q4.5a: the MoE expert gemm of a prefill chunk, grouped by expert. order (S,) int32 = the (token, k) pair slots sorted by expert, start
  (experts+1,) int32 = where each expert's run begins in order (expert_order). A block = `warps` warps x R rows of ONE expert (and one
  32-group chunk of the input); its weight words are loaded once, outside the data-dependent loop over that expert's pairs, so a chunk
  reads each expert's weights once instead of once per (token, expert) pair. Pair s dots activation row s // act_div into out[s, row, chunk]
  (_decode_linear's (S, out, C) split-K layout); slots of no expert (the padding) are never written. Lanes are the WARP range (threadIdx.x)
  and every lane of a block runs the same trip count, so the shuffles stay converged.
  Q4.6b subwarp (group_count < 32): rows of L = the next power of two >= group_count lanes, 32/L rows per warp (lane // L picks the row);
  0 = one row per warp."""
  S = cast(int, out.shape[0])
  L = 1 << (group_count - 1).bit_length() if subwarp and group_count < 32 else 32  # lanes per row
  sub = 32 // L  # rows per warp (sub-rows), each R rows deep
  R = rows_per_warp if out_features % (rows_per_warp*warps*sub) == 0 else 1
  if out_features % (R*warps*sub): warps = 1
  if out_features % (R*warps*sub): L, sub = 32, 1
  row_blocks, chunks = out_features // (R*warps*sub), (group_count+31)//32
  # three grid ranges, not one flattened: the loop below reads its trip count through `expert`, and range splitting/merging (codegen
  # simplify) cannot rewrite a range that another range's end depends on
  expert, row_block, chunk = UOp.range(experts, 0, AxisType.GLOBAL), UOp.range(row_blocks, 1), UOp.range(chunks, 2)
  warp, lane = UOp.range(warps, 3, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  glane = lane if sub == 1 else lane % L  # the WARP range is never split by the lowerer: % and // on it are safe
  group = glane + chunk*32
  safe_group = group if group_count % 32 == 0 else group.minimum(group_count-1)
  begin, end = start[expert].maximum(0).minimum(S), start[expert+1].minimum(S)
  i = UOp.range(end - begin, 4)  # this expert's pairs: a trip count read from memory, the same in every lane
  slot = order[(begin + i).minimum(S-1)].maximum(0).minimum(S-1)
  tok = slot // act_div
  xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
  stores = []
  offsets = tuple(1 << i for i in reversed(range(L.bit_length() - 1)))  # L/2, ..., 1: a sub-warp's xor butterfly (L=32: the full wave)
  for r in range(R):
    row = (row_block*warps + warp)*R + r
    if sub > 1: row = row*sub + lane // L
    dot = group_dot(tok, expert*out_features + row, safe_group, xwords, xs)
    if group_count % L: dot = (group < group_count).where(dot, UOp.const(0, dtypes.float32))
    total = warp_reduce(dot, full_wave=True) if sub == 1 else warp_reduce(dot, offsets=offsets)
    stores.append(out[slot, row, chunk.valid(glane.eq(0))].store(total.cast(out.dtype)))
  sink = UOp.group(*stores).end(i).end(expert, row_block, chunk, warp, lane)
  # the weight words are loaded before the loop: gate them on the expert having pairs, so an expert no token chose costs no DRAM traffic
  # (a 32-token chunk leaves ~1/3 of 256 experts unused)
  sink = sink.substitute({u: u.replace(src=(u.src[0], u.src[1].valid(end > begin), *u.src[2:])) for u in sink.toposort()
                          if u.op is Ops.INDEX and u.src[0] is raw})
  # the loop's trip count is a load, so there is no symbolic estimate: count every expert's weights once and every slot's activation row
  in_features = group_count * Q8_GROUP_SIZE
  est = Estimates(ops=2*S*out_features*in_features, mem=raw.max_numel()*raw.dtype.itemsize + out.max_numel()*4 + S*in_features*5//4)
  return sink.sink(arg=KernelInfo(name=name, opts_to_apply=(), estimates=est))

def _q8_lane_words(q:UOp, scale:UOp, sums:UOp|None, tokens:int, groups:int, warps:int, value:Callable[[UOp, UOp, UOp], UOp]) -> UOp:
  """q8 words/scales (and sums) of a (tokens, groups*32) activation whose element e of (token, group) is value(tok, grp, e) (fp32).
  T4.128 (step 6): blocks of `warps` warps; lane is the AxisType.WARP range (threadIdx.x, never split) and warp a LOCAL range, so the
  shuffles combine one hardware warp (_add_rmsnorm_q8_kernel's layout).
  T4.138 (step 3): each lane owns one packed word -- 4 consecutive elements, one 8/16-byte load -- so a warp quantizes 4 groups,
  a group being 8 adjacent lanes reduced by 3 xor shuffles. The one-group-per-warp layout loaded every element twice (once for the
  max, again by the 8 packing lanes) through 2/4-byte loads, 5-10 dependent shuffles per 64-128 bytes: latency-bound, 17 us per
  128-token quantize on the card (10-31 profile, ~3x its DRAM floor). Same formulas, so bit-identical words, scales and sums. A
  group count the block doesn't divide: the surplus lanes redo the last group (same values, same addresses).
  T4.141: shared by q8_quantize's prefill kernel (value = a load of x) and ffn_act_q8's (value = SiLU(gate)*up)."""
  total = tokens*groups
  block, warp, wlane = UOp.range(-(-total // (4*warps)), 0), UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tg = (block*warps + warp)*4 + wlane // 8
  if total % (4*warps): tg = tg.minimum(total - 1)
  tok, grp, wl = tg // groups, tg % groups, wlane % 8
  vals = tuple(value(tok, grp, wl*4+i) for i in range(4))
  amax = functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in vals))
  gscale = (warp_reduce(amax, maximum=True, offsets=Q8_WORD_LANES) / 127).maximum(1e-8)
  # the scale/sum stores: the same bits in all 8 lanes of a group (an xor butterfly ends equal in every lane), so no lane gate
  wstores = [q[tok, grp, wl].store(_q8_pack(vals, gscale)), scale[tok, grp].store(gscale)]
  if sums is not None:  # integers <= 32*127: exact in any order
    qs = functools.reduce(lambda a, v: a + v, ((v/gscale).round().clip(-127, 127) for v in vals))
    wstores.append(sums[tok, grp].store(gscale * warp_reduce(qs, offsets=Q8_WORD_LANES)))
  return UOp.group(*wstores).end(block, warp, wlane)

@functools.cache
def _q8_quantize_kernel(q:UOp, scale:UOp, x:UOp, sums:UOp|None=None, *, tokens:int, in_features:int, warps:int=1) -> UOp:
  # T4.128: `sums` (optional 4th param, an output after the input so the 3-param kernel and its render stay as they were) gets
  # xd * sum(q8) per (token, group) -- llama.cpp q8_1's `s`, the activation side of Q4_1's +m and Q5_K's -dmin*m terms
  groups = in_features//Q8_GROUP_SIZE
  if warps > 1:  # T4.128 (step 6) / T4.138 (step 3): prefill-sized calls, see _q8_lane_words
    xw = x.reshape(tokens, groups, 32)
    return _q8_lane_words(q, scale, sums, tokens, groups, warps, lambda tok, grp, e: xw[tok, grp, e].float()).sink(
      arg=KernelInfo(name="q8_quantize_nv", opts_to_apply=()))
  # one 32-lane block per (token, group): the decode kernel, unchanged
  token_group, lane = UOp.range(tokens*groups, 0), UOp.range(32, 1, axis_type=AxisType.LOCAL)
  token, group = token_group//groups, token_group%groups
  x = x.reshape(tokens, groups, 32)
  group_scale = (warp_reduce(x[token, group, lane].float().abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
  word_lane = lane.minimum(7)
  xs = tuple(x[token, group, word_lane*4+i].float() for i in range(4))
  word = sum(((v/group_scale).round().clip(-127, 127).cast(dtypes.int8).cast(dtypes.uint8).cast(dtypes.uint32) << (i*8)
              for i,v in enumerate(xs)), UOp.const(0, dtypes.uint32))
  stores: tuple[UOp, ...] = (q[token, group, lane.valid(lane < 8)].store(word), scale[token, group.valid(lane.eq(0))].store(group_scale))
  if sums is not None:
    # T4.128: each lane's own element quantized exactly as the packing does, summed by one more warp reduce (integers <= 32*127:
    # exact in fp32 in any order), times the scale once
    qsum = warp_reduce((x[token, group, lane].float()/group_scale).round().clip(-127, 127), full_wave=True)
    stores += (sums[token, group.valid(lane.eq(0))].store(group_scale * qsum),)
  return UOp.group(*stores).end(token_group, lane).sink(arg=KernelInfo(name="q8_quantize_nv", opts_to_apply=()))

# T4.123a: several Linears in one forward step quantize the SAME activation (FFN gate+up, GDN attn_gate/attn_qkv,
# attention q/k/v all read one norm output) -- q8_quantize used to run the quantize kernel once per Linear even
# though the result is identical. Share it, keyed on x.uop (the live graph node for this call's activation).
# A plain `functools.cache` (unbounded) was rejected: a cache VALUE here is a (q, scale) pair whose CALL node has
# x.uop as a literal src (the kernel genuinely reads x's buffer), so the cache would hold a live strong path back
# to its own key (cache -> value -> kernel -> x.uop) -- a cycle rooted in a module-global, which neither simple
# refcounting nor a weakref (e.g. WeakKeyDictionary) can break, since the dict is itself always reachable. The
# fix is a HARD BOUND: `lru_cache(maxsize=...)` evicts the oldest entries once the cache overflows. The Linears that share
# an input are called back to back (q/k/v, gate/up, attn_gate..attn_qkv), so a handful of entries gets every share; a
# big bound would pin up to that many old activation graphs (and the buffers an eager/capture run realized for them) on a
# card that runs within ~1 GB of full at 262k context.
@functools.lru_cache(maxsize=16)
def _q8_quantize_cached(x_uop:UOp, tokens:int, in_features:int, sums:bool, warps:int) -> tuple[UOp, ...]:
  x = Tensor(x_uop)
  groups = in_features//Q8_GROUP_SIZE
  q = Tensor.empty(tokens, groups, 8, dtype=dtypes.uint32, device=x.device)
  scale = Tensor.empty(tokens, groups, dtype=dtypes.float32, device=x.device)
  extra = [Tensor.empty(tokens, groups, dtype=dtypes.float32, device=x.device)] if sums else []
  fxn = functools.partial(_q8_quantize_kernel, tokens=tokens, in_features=in_features, warps=warps)
  outs = Tensor.custom_kernel(q, scale, x, *extra, fxn=fxn)
  return tuple(t.uop for t in outs[:2] + outs[3:])

def q8_quantize(x:Tensor, tokens:int, in_features:int, sums:bool=False) -> tuple[Tensor, ...]:
  """(q, scale), or with sums=True (q, scale, sums) -- T4.128: the IMMA Q4_1/Q5_K prefill kernels need the per-group sums. The
  variant is its own cache entry rather than always computed: the plain kernel (every decode quantize, the Q4_0 prefill one) keeps
  its render, and no activation of the 27B feeds both kinds of consumer (Q4_1 ffn_down and Q5_K ssm_out read their own inputs), so
  the split never costs a second launch. A fused entry without sums (the decode ones) is skipped for a sums request; T4.138: one with
  (nv_gdn_prep's post-scan kernel, for the Q5_K ssm_out) serves both kinds."""
  if (hit := _fused_q8.get((x.uop, tokens, in_features))) is not None and (not sums or len(hit) == 3):
    return tuple(Tensor(u) for u in hit[:2+sums])
  warps = max(NV_Q8_WARPS.value, 1) if tokens > 4 else 1  # T4.128 (step 6): multi-warp blocks for prefill; decode as it was
  return tuple(Tensor(u) for u in _q8_quantize_cached(x.uop, tokens, in_features, sums, warps))

# T4.123e: model.py's _ffn_output/GatedDeltaNetBlock's own norm-site helper call self.ffn_norm(h)/self.attn_norm(x)
# completely normally (building nn.RMSNorm's ordinary lazy graph -- the exact Tensor object every consumer Linear
# keeps using unchanged) but the fused add_rmsnorm_q8 kernel already computed that norm's (q, scale) itself, in
# the SAME kernel as the residual-add. register_fused_q8 lets the q8_quantize call every consumer's nv_q8_linear
# makes on that exact Tensor (shared across consumers since T4.123a -- FFN gate+up, GDN attn_gate/attn_qkv,
# attention q/k/v all read one norm output) return those already-computed tensors instead of re-deriving them
# with a second q8_quantize_nv kernel -- so the RMSNorm graph built above is dead code (nothing ever reads its
# VALUE) and is never scheduled. Same cycle-safety rationale as _q8_quantize_cached above (a cache value holds a
# strong path back to its own key): bounded by simple FIFO eviction, not unbounded -- entries are read back
# within the same block's _run body, microseconds after being registered, so eviction order barely matters here
# (unlike _q8_quantize_cached's true LRU, tuned for sharing across back-to-back calls).
_FUSED_Q8_MAXSIZE = 16
_fused_q8: dict[tuple[UOp, int, int], tuple[UOp, ...]] = {}

def _fifo_put(d:dict, key, value) -> None:
  if key not in d and len(d) >= _FUSED_Q8_MAXSIZE: d.pop(next(iter(d)))
  d[key] = value

def register_fused_q8(x:Tensor, tokens:int, in_features:int, q:Tensor, scale:Tensor, sums:Tensor|None=None) -> None:
  _fifo_put(_fused_q8, (x.uop, tokens, in_features), (q.uop, scale.uop) + ((sums.uop,) if sums is not None else ()))

# T4.125b: nv_q8_linear's result is its kernel's split-K partials (tokens, out_features, C) summed by a generic reduce -- one
# r_40_32_4_6 per ssm_out/attn_output per step. add_rmsnorm_q8 sums partials in-kernel, so _ffn_output (model.py) fetches the
# producing gemv's un-summed partials here and the summed graph is never read (dead code, as with register_fused_q8 above). Same
# bounded FIFO: the lookup comes right after the producing call.
_split_k: dict[UOp, UOp] = {}

def _register_split_k(result:Tensor, partials:Tensor) -> None: _fifo_put(_split_k, result.uop, partials.uop)

def split_k_partials(result:Tensor) -> Tensor|None: return None if (p := _split_k.get(result.uop)) is None else Tensor(p)

# T4.144: a decode/VERIFY attention result -> the (partial, stats, valid) its _merge_partials read (nv_attn.py), so model.py's _attention
# can hand them to attn_finish_nv (merge + output gate + attn_output's q8 in one kernel) and the merge graph is never read. Same FIFO.
_attn_merge: dict[UOp, tuple[UOp, UOp, int|UOp]] = {}

def register_attn_merge(result:Tensor, partial:Tensor, stats:Tensor, valid:int|UOp) -> None:
  _fifo_put(_attn_merge, result.uop, (partial.uop, stats.uop, valid))

def attn_merge_inputs(result:Tensor) -> tuple[Tensor, Tensor, int|UOp]|None:
  return None if (m := _attn_merge.get(result.uop)) is None else (Tensor(m[0]), Tensor(m[1]), m[2])

# T4.141: a fused prefill norm's chunk-width output -> the padded buffer it is a row slice of (GatedDeltaNetBlock._normed_for_attention):
# _nv_prefill's projections run at the padded width and mask the rows past the chunk, so they read that buffer -- a pad of the slice
# would be a copy kernel. Same bounded FIFO.
_padded: dict[UOp, UOp] = {}

def register_padded(view:Tensor, padded:Tensor) -> None: _fifo_put(_padded, view.uop, padded.uop)

def padded_source(view:Tensor) -> Tensor|None: return None if (p := _padded.get(view.uop)) is None else Tensor(p)

# AG.9: a concrete padded buffer (e.g. GatedDeltaNetBlock._nv_prefill's x_pad and z) -> its chunk's bound symbolic `toks`
# Variable, so nv_wmma_linear can still early-out padded token tiles without re-wrapping the input in a symbolic slice/pad.
_padded_toks: dict[UOp, UOp] = {}

def register_padded_toks(padded:Tensor, toks:UOp) -> None: _fifo_put(_padded_toks, padded.uop, toks)

def padded_toks(padded:Tensor) -> UOp|None: return _padded_toks.get(padded.uop)

def clear_step_caches() -> None:
  """T4.126: drop the per-step sharing caches above (Transformer._forward_step calls this after every forward) -- their entries
  hold a step's activation buffers alive past the step, which a 128-token prefill capture at 262k cannot afford."""
  _q8_quantize_cached.cache_clear()
  for d in (_fused_q8, _split_k, _padded, _padded_toks, _attn_merge): d.clear()

# ******** T4.123d: fused residual-add + RMSNorm + q8-quantize decode kernel (design doc section 3, P4 kernel
# half) -- wired into model.py's FFNBlock._ffn_output / GatedDeltaNetBlock._normed_for_attention by T4.123e
# (register_fused_q8 above is that wiring's other half). At each of the 129 norm sites per decode token the
# residual stream used to go through 3-4 separate ~6us kernels (a generic residual-sum, r_16_320's one-warp
# RMSNorm sum-of-squares, E_40_32_4's apply, q8_quantize_nv): this does all of it in one kernel, one block per
# token -- at the sites T4.123e's two gates cover (dense ffn_norm both block types, GDN's attn_norm). ********

def _q8_pack(values:tuple[UOp, ...], group_scale:UOp) -> UOp:
  # verbatim _q8_quantize_kernel's word-packing formula (the exact rounding/layout this task must match): 4
  # signed-int8 lanes packed into one uint32 word, each lane independently round-half-to-even + clip(-127,127).
  return sum(((v/group_scale).round().clip(-127, 127).cast(dtypes.int8).cast(dtypes.uint8).cast(dtypes.uint32) << (i*8)
              for i,v in enumerate(values)), UOp.const(0, dtypes.uint32))

@functools.cache
def _add_rmsnorm_q8_kernel(*params:UOp, tokens:int, dim:int, eps:float, C:int, want_fp16:bool, threads:int, split:int=1,
                           toks:UOp|None=None, kfirst:bool=False, q8_fp16:bool=False) -> UOp:
  """params, in order: new_residual, q, scale, residual, weight, [partials if C>0], [fp16_out if want_fp16], [the bound toks: never read] --
  the variadic *params (keyed by position, not by a keyword-with-default that would shift when an optional src
  is omitted) is what lets Tensor.custom_kernel's one-placeholder-per-src convention carry two independent
  optional tensors (nv_quant.py's other kernels only ever have one optional src, e.g. _quant_decode_kernel's
  IQ3 grid, which a trailing `=None` kwarg handles fine -- two would collide positionally).

  One block (AxisType.GLOBAL) per token, `threads` (a multiple of 32 dividing dim, <= 1024) threads per block.
  Phase 1: every thread computes `per_thread` (=dim/threads) strided elements of residual+sum(partials),
  writes them to the new_residual output AND stages them in a block-shared buffer (AddrSpace.LOCAL) -- the
  LOCAL store is what makes the codegen pipeline's add_raw_barrier pass (tinygrad/codegen/__init__.py) insert
  a __syncthreads() wherever this buffer is read back below, the same mechanism r_16_320's auto-scheduled
  buf2/__syncthreads() uses and attn_kernel.py's local_buf/`.after(produce_done)` idiom hand-builds explicitly.
  Each thread also reduces its own elements' sum-of-squares via warp_reduce (one shuffle-tree per warp) and
  stashes its warp's total in a second LOCAL buffer, one slot per warp.
  Phase 2: every thread re-reads all `threads/32` per-warp sums (now safely visible post-barrier) and computes
  rms = sqrt(mean+eps) then 1/rms -- that exact two-op order, not a fused rsqrt, to match nn.RMSNorm._norm's
  `.rsqrt()` decomposition (tensor.py: `self.sqrt().reciprocal()`) bit-for-bit. Each of the `threads/32` warps
  then owns `per_thread` (== dim/32/warps exactly, given the dim%threads==0 assert -- see below) contiguous
  32-wide q8 groups and quantizes its normed slice with _q8_pack -- the identical warp-per-group / lane<8-packs-4 layout
  _q8_quantize_kernel uses, just reading the LOCAL-staged (not global) activation and multiplying in
  inv_rms*weight first. An optional fp16 copy of the normed value (the GDN block's `x.half()` f16-gemv input,
  design table row for E_40_32_4) is written from the same per-lane value, no recompute.

  T4.137: split > 1 (a divisor of per_thread) runs `split` blocks per token: each repeats phase 1 and 1b in full (the same per-thread
  elements, the same warp/cross-warp order: the same inv_rms bit for bit) and does 1/split of phase 2 -- per_thread/split of each warp's
  groups -- and of the new_residual stores. One block per token put all of a decode token's phase 2 (~4/5 of the instructions) on one of
  the 82 SMs (13.4 us per launch on the card, 10-31 profile); the redundant phase 1 costs L2 reads, not DRAM.

  T4.141: a prefill chunk at its padded width. toks (the chunk's token count, a kernel Variable) <= tokens: the residual is the chunk's
  symbolic-width view, read through its max-size buffer, and every row >= toks is zeroed before the norm -- the outputs' padded rows are
  then exactly what the generic graph's zero pad gives (q = 0, scale = 1e-8, fp16 0). kfirst: partials in the IMMA gemm's (C, tokens, dim)
  split-K layout. q8_fp16 (with want_fp16): q/scale quantize the fp16 copy's values, staged through a shared fp16 buffer -- the late
  codegen folds x.cast(half).cast(float) back to x (codegen/late/coalesce.py), a load in between survives it."""
  assert threads % 32 == 0 and dim % threads == 0, f"threads={threads} must be a multiple of 32 dividing dim={dim}"
  warps = threads // 32
  # groups_per_warp (= groups/warps, groups=dim/32) is ALWAYS == per_thread (= dim/threads) given the assert
  # above: dim=m*threads=m*32*warps => dim/32=m*warps => (dim/32)/warps=m=dim/threads. One variable, two uses.
  per_thread = dim // threads
  assert per_thread % split == 0, f"split={split} must divide the {per_thread} groups each warp owns"
  gpb = per_thread // split  # groups per warp per block
  new_residual, q, scale, residual, weight = params[:5]
  # T4.141: a chunk's residual -- (toks, dim), or (1, toks, dim): a reshape of a symbolic view does not schedule as a custom kernel input --
  # read through the (tokens, dim) buffer under its toks rows
  if toks is not None and residual.op is Ops.SHRINK: residual = residual.src[0].reshape(tokens, dim)
  i = 5
  partials = params[i] if C > 0 else None
  if C > 0: i += 1
  fp16_out = params[i] if want_fp16 else None
  assert not q8_fp16 or want_fp16, "q8_fp16 quantizes the fp16 copy"

  # warp (0..warps-1) is AxisType.LOCAL, lane (the 32 hardware lanes) is the dedicated AxisType.WARP (axis_id
  # -1, same reserved id amd.py's _amd_flash_attention/codegen/opt/postrange.py's tensor-core path use) --
  # NOT one size-`threads` AxisType.LOCAL range split via //32/%32: add_gpudims is free to decompose a single
  # wide LOCAL range into (threadIdx.x, threadIdx.y) in whatever shape it likes (e.g. 256 -> (8,32)), which
  # does NOT line up with CUDA's actual hardware warp boundary (threadIdx.x fastest, warps = contiguous
  # linearized-thread-id chunks of 32) unless the 32-wide axis is specifically pinned to the warp slot via
  # AxisType.WARP -- confirmed by rendering this kernel both ways (the first draft's split render showed
  # local_size=(8,32) with our "lane" value NOT equal to the hardware lane, which would make warp_reduce's
  # __shfl_xor_sync combine the wrong 32 threads).
  if split == 1: tok = block = UOp.range(tokens, 0, AxisType.GLOBAL)
  else:
    block = UOp.range(tokens * split, 0, AxisType.GLOBAL)
    tok, part = block // split, block % split
  warp, lane = UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tid = warp * 32 + lane
  val_buf = UOp.placeholder((dim,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  wsum_buf = UOp.placeholder((warps,), dtypes.float32, slot=51, addrspace=AddrSpace.LOCAL)

  # phase 1: residual add (+ optional partial sums), staged into val_buf for phase 2's re-read. Unrolled over
  # per_thread (a compile-time int, 5 at the standing dim=5120/threads=1024) the same way _q8_quantize_kernel
  # unrolls its 4-wide word pack -- no RANGE/REG machinery needed since each thread's per_thread elements are
  # independent (no loop-carried state).
  vals, writes = [], []
  for r in range(per_thread):
    d = tid + r*threads
    val = residual[tok, d].load().float()
    # T4.125b: partials first, residual last -- renders as p0+...+p(C-1)+residual, exactly the generic reduce's sum and then the
    # residual add it replaces (the C renderer strips a same-op child's parens, so residual+(p0+...) compiled as (residual+p0)+...)
    if C: val = sum(((cast(UOp, partials)[c, tok, d] if kfirst else cast(UOp, partials)[tok, d, c]).load().float() for c in range(C)),
                    UOp.const(0, dtypes.float32)) + val
    if toks is not None: val = (tok < toks).where(val, 0.0)  # T4.141: rows past the chunk read stale memory -- select it away
    vals.append(val)
    writes += [new_residual[tok, d].store(val), val_buf[d].store(val)] if split == 1 else [val_buf[d].store(val)]
  for rr in range(gpb if split > 1 else 0):  # T4.137: block `part` stores element rows part*gpb .. of every thread
    r = part * gpb + rr
    writes.append(new_residual[tok, tid + r*threads].store(functools.reduce(lambda a, i: r.eq(i).where(vals[i], a), range(rr+gpb, per_thread, gpb),
                                                                             vals[rr])))
  warp_sq = warp_reduce(sum((v*v for v in vals), UOp.const(0, dtypes.float32)), full_wave=True)
  writes.append(wsum_buf[warp.valid(lane.eq(0))].store(warp_sq))
  phase1 = UOp.group(*writes)

  # phase 1b: cross-warp combine -- every thread re-reads all `warps` shared partials post-barrier (same
  # redundant-per-thread combine r_16_320's own 16-wide loop does for its one warp)
  vb, wsum = val_buf.after(phase1), wsum_buf.after(phase1)
  total = sum((wsum[w].load() for w in range(warps)), UOp.const(0, dtypes.float32))
  inv_rms = ((total * (1.0 / dim)) + eps).sqrt().reciprocal()

  # phase 2: normed = val_buf * inv_rms * weight, then _q8_quantize_kernel's exact per-32-group pack
  def group_of(gg:int) -> UOp: return warp * per_thread + (gg if split == 1 else part * gpb + gg)  # gg-th of this block's groups
  def normed(i:UOp) -> UOp: return vb[i].load() * inv_rms * weight[i].load().float()
  value = normed
  if q8_fp16:  # T4.141: every normed value this block quantizes, rounded to fp16 and staged (see the docstring)
    h_buf = UOp.placeholder((dim,), dtypes.float16, slot=52, addrspace=AddrSpace.LOCAL)
    own_idx = [group_of(gg)*Q8_GROUP_SIZE + lane for gg in range(gpb)]
    hb = h_buf.after(UOp.group(*(h_buf[i].store(normed(i).cast(dtypes.float16)) for i in own_idx)))
    def staged(i:UOp) -> UOp: return hb[i].load().float()
    value = staged
  stores = []
  for gg in range(gpb):  # groups_per_warp == per_thread, see above; T4.137: this block's share of them
    group = group_of(gg)
    base = group * Q8_GROUP_SIZE
    own = value(base + lane)
    group_scale = (warp_reduce(own.abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
    word_lane = lane.minimum(7)
    xs = tuple(value(base + word_lane*4 + j) for j in range(4))
    stores += [q[tok, group, lane.valid(lane < 8)].store(_q8_pack(xs, group_scale)), scale[tok, group.valid(lane.eq(0))].store(group_scale)]
    if want_fp16: stores.append(cast(UOp, fp16_out)[tok, base + lane].store(own.cast(dtypes.float16)))
  return UOp.group(*stores).end(lane, warp, block).sink(arg=KernelInfo(name="add_rmsnorm_q8_nv", opts_to_apply=()))

def _words_geometry(dim:int, threads:int, split:int) -> int:
  """T4.146: the real warps of _add_rmsnorm_q8_words_kernel's block (0 = the geometry doesn't fit it): 4 q8 groups per warp, a block's
  dim/32/split groups, and a whole number of the `threads`-wide tree's warps per real warp"""
  groups = dim // Q8_GROUP_SIZE
  if split < 2 or dim % threads or dim // threads != split or groups % (4*split): return 0
  real = groups // split // 4
  return real if (threads // 32) % real == 0 else 0

@functools.cache
def _add_rmsnorm_q8_words_kernel(*params:UOp, tokens:int, dim:int, eps:float, C:int, want_fp16:bool, threads:int, split:int) -> UOp:
  """T4.146: _add_rmsnorm_q8_kernel's split decode-width kernel (split = dim/threads blocks per token: NV_NORM_SPLIT at tokens <= 4) with
  the same outputs bit for bit, on a block 4x narrower. Params as _add_rmsnorm_q8_kernel's, minus the prefill extras.
  T4.137's phase 2 gave each of the block's threads/32 warps ONE q8 group (32 lanes: the max over one element per lane by a 5-shuffle
  butterfly, then lanes < 8 pack a word while the other 24 compute a clamped copy): every warp issued the whole quantize for 8 useful
  lanes, ~4/5 of the kernel's instructions on one SM (9.3 us per launch on the card, 10-31 profile, vs the ~5.4 us of an empty one).
  Here a warp quantizes 4 groups (T4.138's _q8_lane_words layout: each lane one packed word, 4 consecutive normed values, a group = 8
  adjacent lanes, its max by 3 xor shuffles), so the block has dim/32/split/4 warps (8 at dim 5120) instead of threads/32 (32).
  Phase 1 keeps T4.137's reduction tree exactly -- element d in lane d % 32 of tree warp (d % threads) // 32, each tree thread's
  per_thread squares summed in order, the tree warp's 5-shuffle butterfly, the tree warps' sums added in order -- by giving each real warp
  threads/32/real tree warps (4 at dim 5120): the same lane, the same xor partners, so inv_rms is the same bits. The group max is a max
  (exact in any order: the same bits up to the sign of an all-zero group, whose scale is the 1e-8 clamp either way); the normed values,
  the scale and the pack are the same expressions."""
  warps, per_thread = threads // 32, dim // threads
  real = _words_geometry(dim, threads, split)
  assert real, f"{dim=} {threads=} {split=}: no words geometry"
  per_real, gpb = warps // real, dim // Q8_GROUP_SIZE // split  # tree warps per real warp, groups per block
  new_residual, q, scale, residual, weight = params[:5]
  partials = params[5] if C > 0 else None
  fp16_out = params[5 + (C > 0)] if want_fp16 else None
  block = UOp.range(tokens * split, 0, AxisType.GLOBAL)
  tok, part = block // split, block % split
  warp, lane = UOp.range(real, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)  # lane = the hardware lane (threadIdx.x, never split)
  val_buf = UOp.placeholder((dim,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  wsum_buf = UOp.placeholder((warps,), dtypes.float32, slot=51, addrspace=AddrSpace.LOCAL)
  # phase 1: tree warp tw = warp*per_real + j, as _add_rmsnorm_q8_kernel's phase 1 builds each of its threads
  writes = []
  for j in range(per_real):
    tw = warp * per_real + j
    tid = tw * 32 + lane
    vals = []
    for r in range(per_thread):
      d = tid + r*threads
      val = residual[tok, d].load().float()
      if C: val = sum((cast(UOp, partials)[tok, d, c].load().float() for c in range(C)), UOp.const(0, dtypes.float32)) + val
      vals.append(val)
      writes.append(val_buf[d].store(val))
    # block `part` stores element row `part` of the tree thread (split == per_thread: one row each)
    writes.append(new_residual[tok, tid + part*threads].store(functools.reduce(lambda a, i: part.eq(i).where(vals[i], a), range(1, per_thread),
                                                                                vals[0])))
    writes.append(wsum_buf[tw.valid(lane.eq(0))].store(warp_reduce(sum((v*v for v in vals), UOp.const(0, dtypes.float32)), full_wave=True)))
  phase1 = UOp.group(*writes)
  vb, wsum = val_buf.after(phase1), wsum_buf.after(phase1)
  total = sum((wsum[w].load() for w in range(warps)), UOp.const(0, dtypes.float32))
  inv_rms = ((total * (1.0 / dim)) + eps).sqrt().reciprocal()
  # phase 2: lane -> word lane % 8 of group part*gpb + warp*4 + lane//8
  group, wl = part * gpb + warp * 4 + lane // 8, lane % 8
  idx = tuple(group * Q8_GROUP_SIZE + wl * 4 + i for i in range(4))
  normed = tuple(vb[i].load() * inv_rms * weight[i].load().float() for i in idx)
  amax = functools.reduce(lambda a, v: a.maximum(v), (v.abs() for v in normed))
  gscale = (warp_reduce(amax, maximum=True, offsets=Q8_WORD_LANES) / 127).maximum(1e-8)
  # the scale store: the same bits in the group's 8 lanes (an xor butterfly ends equal in every lane), so no lane gate
  stores = [q[tok, group, wl].store(_q8_pack(normed, gscale)), scale[tok, group].store(gscale)]
  if want_fp16: stores += [cast(UOp, fp16_out)[tok, i].store(v.cast(dtypes.float16)) for i, v in zip(idx, normed)]
  return UOp.group(*stores).end(lane, warp, block).sink(arg=KernelInfo(name="add_rmsnorm_q8_nv", opts_to_apply=()))

def add_rmsnorm_q8(residual:Tensor, weight:Tensor, eps:float, partials:Tensor|None=None, want_fp16:bool=False,
                    threads:int|None=None, q8_fp16:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor|None]:
  """Thin wrapper (T4.123d) around _add_rmsnorm_q8_kernel: residual (tokens,dim) fp32, optional partials
  (tokens,dim,C) fp32 (the previous projection's un-summed split-K partials -- summed in-kernel), weight (dim,)
  the RMSNorm weight. Returns (new_residual, q, scale, fp16_copy_or_None); q/scale are nv_q8_linear-ready
  (same (tokens,groups,8) uint32 / (tokens,groups) float32 shape _q8_quantize_cached produces). Wired into
  FFNBlock._ffn_output / GatedDeltaNetBlock._normed_for_attention's decode path by T4.123e.
  T4.141: residual may be a prefill chunk's (1, toks, dim) view (a symbolic (toks, dim) reshape of it does not schedule as a kernel
  input) with toks a bound Variable -- every output is then at the padded width `tokens` (its bound; rows >= toks zero) -- and partials
  may be in the IMMA gemm's (C, tokens, dim) layout (split_k_partials of an nv_wmma_linear result). q8_fp16: q/scale quantize the fp16
  copy (want_fp16), the value an fp16 consumer reads."""
  *lead, toks, dim = residual.shape
  tokens = residual.max_shape[-2]
  assert all(d == 1 for d in lead) and isinstance(dim, int) and (isinstance(toks, int) or toks.is_bound_var), f"{residual.shape=}"
  if lead and isinstance(toks, int): residual = residual.reshape(toks, dim)
  # T4.125b: default = the widest block (<= 1024 threads): 1024 at dim=5120, i.e. 5 elements per thread and 5 q8 groups per warp
  # instead of 256 threads' 20 each -- the 256-thread kernel was latency-bound (12.7 us per launch on the card, 10-28 profile)
  if threads is None: threads = next((t for t in range(1024, 31, -32) if dim % t == 0), 32)
  assert threads % 32 == 0 and dim % threads == 0, f"threads={threads} must be a multiple of 32 dividing dim={dim}"
  groups = dim // Q8_GROUP_SIZE
  kfirst = partials is not None and partials.shape[1:] == (tokens, dim)  # T4.141: (C, tokens, dim), else the gemv's (tokens, dim, C)
  assert partials is None or kfirst != (partials.shape[:2] == (tokens, dim)), f"ambiguous partials layout {partials.shape}"
  C = 0 if partials is None else cast(int, partials.shape[0 if kfirst else -1])
  dev = residual.device
  new_residual = Tensor.empty(tokens, dim, dtype=dtypes.float32, device=dev)
  q = Tensor.empty(tokens, groups, 8, dtype=dtypes.uint32, device=dev)
  scale = Tensor.empty(tokens, groups, dtype=dtypes.float32, device=dev)
  fp16_out = Tensor.empty(tokens, dim, dtype=dtypes.float16, device=dev) if want_fp16 else None
  # order must match _add_rmsnorm_q8_kernel's *params unpacking exactly: fixed outputs+inputs, then partials
  # (if any), then fp16_out (if any) LAST -- fp16_out is conceptually an output but must sit positionally
  # after the optional partials input, since the kernel keys optionals by position, not name (see its docstring)
  srcs = [new_residual, q, scale, residual, weight]
  if partials is not None: srcs.append(partials)
  if fp16_out is not None: srcs.append(fp16_out)
  # T4.141: the bound toks rides last, never read (gdn_decode's convention: the schedule binds the kernel's toks Variable from it)
  if isinstance(toks, UOp): srcs.append(Tensor(toks))
  # T4.137: NV_NORM_SPLIT read here (uncached) and passed into the cache key; 1 = per_thread blocks per token (one q8 group per warp each)
  # T4.141 (10-31 card): the split pays only at decode width -- at 128 tokens one block per token already fills the SMs and the split's 5 blocks
  # re-read the row + partials (chunk 116.4 ms split vs 114.6 unsplit; decode 9.3 vs 13.4 us). Bit-identical either way (T4.137's tests).
  split = dim // threads if NV_NORM_SPLIT.value and tokens <= 4 else 1
  # T4.146: NV_NORM_WORDS read here (uncached) too -- the split decode kernel on a 4x narrower block, same outputs
  if NV_NORM_WORDS.value and isinstance(toks, int) and not kfirst and not q8_fp16 and _words_geometry(dim, threads, split):
    fxn = functools.partial(_add_rmsnorm_q8_words_kernel, tokens=tokens, dim=dim, eps=eps, C=C, want_fp16=want_fp16, threads=threads, split=split)
  else:
    fxn = functools.partial(_add_rmsnorm_q8_kernel, tokens=tokens, dim=dim, eps=eps, C=C, want_fp16=want_fp16, threads=threads, split=split,
                            toks=kernel_var(toks.src[0]) if isinstance(toks, UOp) else None, kfirst=kfirst, q8_fp16=q8_fp16)
  results = srcs[0].custom_kernel(*srcs[1:], fxn=fxn)
  return results[0], results[1], results[2], (results[5 + (C > 0)] if want_fp16 else None)

# ******** T4.127a: FFN activation (SiLU(gate)*up) + q8-quantize decode kernel -- fuses FFNBlock._feed_forward's
# T4.123c combine step with the q8_quantize_nv that follows it (ffn_down's input) into one kernel, reading the
# gate/up gemvs' own un-summed split-K partials (split_k_partials below) instead of a materialized activation
# buffer. Same warp-per-32-group layout/packing as _q8_quantize_kernel (via _q8_pack), wired into model.py's
# _feed_forward by register_fused_q8 -- the exact pattern nv_fused_norm/_ffn_output already use. ********

@functools.cache
def _ffn_act_q8_kernel(q:UOp, scale:UOp, gate:UOp, up:UOp, sums:UOp|None=None, *, tokens:int, hidden_dim:int, C:int, warps:int=0,
                       kfirst:bool=False, merged:bool=False) -> UOp:
  """act = silu(sum_c gate[c]) * sum_c up[c], per element, then _q8_quantize_kernel's exact pack -- gate/up are
  nv_q8_linear's un-summed split-K partials (tokens, hidden_dim, C), summed in index order (matching the generic
  reduce this replaces); SiLU as Tensor.silu lowers it (x * sigmoid(x), tinygrad/mixin/elementwise.py).
  T4.141: warps >= 1 = a prefill chunk on q8_quantize's prefill layout (_q8_lane_words: one 32-lane block per (token, group) would be
  69632 one-warp blocks at 128 tokens, T4.128 step 6's latency trap), gate/up in the IMMA gemm's (C, tokens, hidden_dim) layout when
  kfirst, and the group sums (q8_quantize's sums=True) for a Q4_1/Q5_K ffn_down. The same formulas: q/scale/sums bit-identical to
  q8_quantize of the materialized activation.
  Q4.8b merged (prefill, kfirst): gate and up are one (C, tokens, 2*hidden_dim) gemm output -- gate the first hidden_dim columns, up the
  rest (FFNBlock's merged shared-expert gemm); the caller passes that buffer as both.
  T4.146: the decode step too (NV_ACT_DECODE_WARPS): the one-warp-per-group kernel below issued its whole quantize per group for 8
  useful lanes and loaded each element twice (once for the max, again -- 10 more partial loads per value -- by the 4 packing lanes),
  7.0 us per launch on the card (10-31 profile); the lane-word layout loads each lane's 4 values once (20 consecutive floats of gate and
  of up) and reduces the max over 8 lanes in 3 shuffles: 136 warps per token instead of 544 one-warp blocks."""
  groups = hidden_dim // Q8_GROUP_SIZE
  if warps:
    g4, u4 = ((p.reshape(C, tokens, groups * (2 if merged else 1), 32) if kfirst else p.reshape(tokens, groups * (2 if merged else 1), 32, C))
              for p in (gate, up))
    def total(p:UOp, tok:UOp, grp:UOp, e:UOp) -> UOp:
      return sum(((p[c, tok, grp, e] if kfirst else p[tok, grp, e, c]).float() for c in range(C)), UOp.const(0, dtypes.float32))
    def act(tok:UOp, grp:UOp, e:UOp) -> UOp: return total(g4, tok, grp, e).silu() * total(u4, tok, grp + groups if merged else grp, e)
    return _q8_lane_words(q, scale, sums, tokens, groups, warps, act).sink(arg=KernelInfo(name="ffn_act_q8_nv", opts_to_apply=()))
  assert sums is None and not kfirst, "the decode layout has no sums/IMMA-layout variant"
  token_group, lane = UOp.range(tokens*groups, 0), UOp.range(32, 1, axis_type=AxisType.LOCAL)
  token, group = token_group // groups, token_group % groups
  gate, up = gate.reshape(tokens, groups * (2 if merged else 1), 32, C), up.reshape(tokens, groups * (2 if merged else 1), 32, C)
  def act1(e:UOp) -> UOp:  # the decode layout's (the prefill layout's act(tok, grp, e) above returns before this)
    gate_sum = sum((gate[token, group, e, c].float() for c in range(C)), UOp.const(0, dtypes.float32))
    up_sum = sum((up[token, group + groups if merged else group, e, c].float() for c in range(C)), UOp.const(0, dtypes.float32))
    return gate_sum.silu() * up_sum
  group_scale = (warp_reduce(act1(lane).abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
  word_lane = lane.minimum(7)
  xs = tuple(act1(word_lane*4+i) for i in range(4))
  stores = (q[token, group, lane.valid(lane < 8)].store(_q8_pack(xs, group_scale)),
            scale[token, group.valid(lane.eq(0))].store(group_scale))
  return UOp.group(*stores).end(token_group, lane).sink(arg=KernelInfo(name="ffn_act_q8_nv", opts_to_apply=()))

def ffn_act_q8(gate_partials:Tensor, up_partials:Tensor, tokens:int, hidden_dim:int, sums:bool=False, merged:bool=False) -> tuple[Tensor, ...]:
  """Thin wrapper (T4.127a) around _ffn_act_q8_kernel -- see FFNBlock._feed_forward's NV decode branch (model.py).
  Returns (q, scale) in the same (tokens, groups, 8) uint32 / (tokens, groups) float32 shape q8_quantize/
  add_rmsnorm_q8 produce, ready for register_fused_q8. T4.141: tokens > 4 = a prefill chunk at its padded width (_feed_forward's
  prefill branch): gate/up partials may be in the IMMA gemm's (C, tokens, hidden_dim) layout, and sums=True returns (q, scale, sums).
  Q4.8b merged: one (C, tokens, 2*hidden_dim) IMMA output holding gate then up, passed as both arguments."""
  if merged:
    kfirst = gate_partials.shape[1:] == (tokens, 2*hidden_dim)
    assert (kfirst != (gate_partials.shape[:2] == (tokens, 2*hidden_dim))) and gate_partials is up_partials, f"{gate_partials.shape=}"
  else:
    kfirst = gate_partials.shape[1:] == (tokens, hidden_dim)  # T4.141: the two partials layouts, told apart as in add_rmsnorm_q8
    assert kfirst != (gate_partials.shape[:2] == (tokens, hidden_dim)) and gate_partials.shape == up_partials.shape, f"{gate_partials.shape=}"
  C = cast(int, gate_partials.shape[0 if kfirst else -1])
  groups = hidden_dim // Q8_GROUP_SIZE
  dev = gate_partials.device
  q = Tensor.empty(tokens, groups, 8, dtype=dtypes.uint32, device=dev)
  scale = Tensor.empty(tokens, groups, dtype=dtypes.float32, device=dev)
  extra = [Tensor.empty(tokens, groups, dtype=dtypes.float32, device=dev)] if sums else []
  # T4.141: NV_Q8_WARPS read here (uncached), as q8_quantize does; warps 0 = the decode kernel. T4.146: NV_ACT_DECODE_WARPS at decode width
  warps = max(NV_Q8_WARPS.value, 1) if tokens > 4 else max(NV_ACT_DECODE_WARPS.value, 0)
  fxn = functools.partial(_ffn_act_q8_kernel, tokens=tokens, hidden_dim=hidden_dim, C=C, warps=warps, kfirst=kfirst,
                          **({"merged": True} if merged else {}))
  outs = Tensor.custom_kernel(q, scale, gate_partials, up_partials, *extra, fxn=fxn)
  return tuple(outs[:2] + outs[4:])

class _MuxRaw:
  """Q4.24 #3: 3-buffer block-uniform raw weight adapter for _quant_decode_qkv_kernel. Each load is guarded by a block-uniform
  predicate (.valid(is_q/is_k/is_v)) so CUDA executes only the active projection's load, and clamped to [0, N-1] for CHECK_OOB."""
  def __init__(self, rq:UOp, rk:UOp, rv:UOp, is_q:UOp, is_k:UOp, is_v:UOp):
    self.rq, self.rk, self.rv = rq, rk, rv
    self.is_q, self.is_k, self.is_v = is_q, is_k, is_v
    self.dtype = rq.dtype
  def __getitem__(self, idx:UOp) -> UOp:
    vq = self.rq[idx.minimum(cast(int, self.rq.shape[0]) - 1).valid(self.is_q)].load()
    vk = self.rk[idx.minimum(cast(int, self.rk.shape[0]) - 1).valid(self.is_k)].load()
    vv = self.rv[idx.minimum(cast(int, self.rv.shape[0]) - 1).valid(self.is_v)].load()
    return self.is_q.where(vq, self.is_k.where(vk, vv))

def _make_group_dot(raw:UOp|_MuxRaw, grid:UOp|None, ggml_type:int, in_features:int, iq4_lut:int=0) -> Callable[..., UOp]:
  """Q4.8a: _quant_decode_kernel's per-format group_dot(token, output row, group, xwords, xs) -> fp32, moved out unchanged so the qwen4exp
  fused mixer kernel (nv_hc._hc_up_mix_kernel) dots the same rows with the same ops.
  Q4.8b iq4_lut: IQ4_XS / IQ4_NL words through _iq4_lut8 (the same int8 words, so the same bits; 0 = _iq4_bytes)"""
  group_count = in_features // Q8_GROUP_SIZE
  def iq4_words(packed:list[UOp]) -> list[UOp]:  # the 8 dp4a words of a 32-group from its 4 packed words: low nibbles, then high
    if not iq4_lut: return [_iq4_bytes(packed[w % 4], 4*(w//4)) for w in range(8)]
    pairs = [_iq4_lut8(p) for p in packed]
    return [lo for lo, _ in pairs] + [hi for _, hi in pairs]
  def group_dot(token:UOp, output:UOp, group:UOp, xwords:UOp, xs:UOp) -> UOp:
    # T4.125d: xwords (the activation words) and xs (its scale) are hoisted into _decode_linear and passed in --
    # loaded once per lane, shared across the R rows one warp now produces, instead of reloaded here per row.
    def _word32_u16(idx16:UOp) -> UOp:
      # T4.125a: raw is set_quantized's uint16 view here (Q4_0/IQ4_NL/Q6_K only) -- two u16 loads reconstruct the
      # same little-endian 32-bit word the byte view's four single-byte loads built (GPU loads are little-endian
      # on both AMD and NV, verified T4.98c), halving the load-instruction count. Every caller's idx16 is derived
      # from a byte offset proven even (block widths 18/210 are both even), so the division is always exact.
      return raw[idx16].cast(dtypes.uint32) | (raw[idx16+1].cast(dtypes.uint32) << 16)
    if ggml_type in (Q4_0, IQ4_NL):
      # 32-weight blocks, 18 bytes, 2-byte aligned -- u16 view (T4.125a)
      base16 = (output * group_count + group) * 9  # 18 bytes / 2
      d = _half(raw[base16])
      qs_base16 = base16 + 1
      words = [_word32_u16(qs_base16 + g*2) for g in range(4)]  # the same raw 4-byte qs words the byte view built
      if ggml_type == IQ4_NL:
        # gguf.py ggml_type==20: value = d * kvalues_iq4nl[q] -- Q4_0's exact byte layout and nibble order
        # (elements 0-15 = low nibbles of qs[0:16], 16-31 = high nibbles of the SAME qs[0:16]) but each nibble
        # indexes the 16-entry kvalues_iq4nl LUT instead of q-8, and there's no sub-block scale to apply.
        # _iq4_bytes (IQ4_XS's LUT trick below) turns a raw packed byte-word straight into a dp4a-ready word of
        # signed LUT values, so no separate nibble-unpack step is needed here (T4.98i)
        dot = UOp.const(0, dtypes.int32)
        for word_idx, word in enumerate(iq4_words(words)):
          dot = _nv_dp4a(word, xwords[word_idx], dot)
        return dot.float() * xs * d
      # Q4_0 (gguf.py ggml_type==2, value = d*(q-8)): q_to_uint8(.,4)'s order is elements 0-15 = low nibbles of
      # qs[0:16], elements 16-31 = high nibbles of the SAME qs[0:16] -- the -8 offset folds into a dp4a-of-ones
      # qsum trick (T4.98i). Per-byte-lane extraction from the reassembled word: (word >> (i*8+shift)) & 0x0f ==
      # the byte view's (byte_i >> shift) & 0x0f, since shift <= 4 never reaches into the next byte's bits.
      dot, qsum = UOp.const(0, dtypes.int32), UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        shift = 4 if word_idx >= 4 else 0
        word = sum((((words[word_idx % 4] >> (i*8 + shift)) & 0x0f).cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
        dot, qsum = _nv_dp4a(word, xwords[word_idx], dot), _nv_dp4a(UOp.const(0x01010101, dtypes.uint32), xwords[word_idx], qsum)
      return (dot.float() - 8*qsum.float()) * d * xs
    if ggml_type == Q8_0 and raw.dtype == dtypes.uint16:
      # Q4.24 #1: 32-weight blocks, 34 bytes = 17 uint16s (d f16 + 16 uint16s of signed int8 qs); _word32_u16
      # reconstructs the exact same little-endian 32-bit word as 4 byte loads, halving global load instructions.
      base16 = (output * group_count + group) * 17
      d = _half(raw[base16])
      dot = UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        dot = _nv_dp4a(_word32_u16(base16 + 1 + word_idx*2), xwords[word_idx], dot)
      return dot.float() * d * xs
    if ggml_type in (Q8_0, Q4_1):
      # 32-weight blocks, byte view (34/20-byte blocks; Q4_1's 20 bytes ARE 4-byte aligned but kept on the byte
      # view for kernel-structure parity with Q4_0 -- T4.98i). Only Q4_0/IQ4_NL/Q6_K moved to the u16 view (T4.125a)
      block_bytes = {Q8_0: 34, Q4_1: 20}[ggml_type]
      base = (output * group_count + group) * block_bytes
      d = _half(raw[base].cast(dtypes.uint16) | (raw[base+1].cast(dtypes.uint16) << 8))
      qs_base = base + (4 if ggml_type == Q4_1 else 2)  # Q4_1 has an extra f16 m before qs (Q4_0/Q8_0/IQ4_NL don't)
      if ggml_type == Q8_0:
        # gguf.py ggml_type==8: value = d * qs[i], qs already signed int8 in element order -- no unpack needed
        dot = UOp.const(0, dtypes.int32)
        for word_idx in range(8):
          if isinstance(raw, _MuxRaw):
            word = sum((raw[qs_base + word_idx*4 + i].cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
          else:
            qbytes = _nv_load(raw[qs_base + word_idx*4], 4)
            word = sum((qbytes[i].cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
          dot = _nv_dp4a(word, xwords[word_idx], dot)
        return dot.float() * d * xs
      # Q4_1 (gguf.py ggml_type==3, value = d*q+m): same nibble unpack as Q4_0, q_to_uint8(.,4)'s order is
      # elements 0-15 = low nibbles of qs[0:16], elements 16-31 = high nibbles of the SAME qs[0:16]. m is a
      # constant added to every weight in the block, so over the dot product it becomes m * sum(activation) --
      # same dp4a-of-ones qsum trick Q4_0 uses for its -8 bias, just added with coefficient m (T4.98i)
      m = _half(raw[base+2].cast(dtypes.uint16) | (raw[base+3].cast(dtypes.uint16) << 8))
      loads = [_nv_load(raw[qs_base + g*4], 4) for g in range(4)]
      dot, qsum = UOp.const(0, dtypes.int32), UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        shifted = (loads[word_idx % 4] >> 4) if word_idx >= 4 else loads[word_idx % 4]
        word = sum(((shifted[i] & 0x0f).cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
        dot, qsum = _nv_dp4a(word, xwords[word_idx], dot), _nv_dp4a(UOp.const(0x01010101, dtypes.uint32), xwords[word_idx], qsum)
      return (dot.float()*d + qsum.float()*m) * xs
    # 256-weight superblocks: verbatim amd.py's group_dot (_nv_dp4a/_nv_load/_iq4_bytes in place of the _amd_ ones)
    block, subgroup = group // 8, group % 8
    if ggml_type in (Q4_K, Q5_K):
      base = (output * in_features//GGML_BLOCK_SIZE + block) * (Q4_WORDS if ggml_type == Q4_K else Q5_WORDS)
      qs_base, dot, qsum = base + (4 if ggml_type == Q4_K else 12) + (subgroup//2)*8, UOp.const(0, dtypes.int32), UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        word = (raw[qs_base+word_idx] >> ((subgroup&1)*4).cast(dtypes.uint32)) & 0x0f0f0f0f
        if ggml_type == Q5_K: word |= ((raw[base+4+word_idx] >> subgroup.cast(dtypes.uint32)) & 0x01010101) << 4
        dot, qsum = _nv_dp4a(word, xwords[word_idx], dot), _nv_dp4a(UOp.const(0x01010101, dtypes.uint32), xwords[word_idx], qsum)
      d, dmin, scale, minimum = _q5_scales(cast(UOp, raw), base, subgroup)
      return (dot.float()*d*scale - qsum.float()*dmin*minimum) * xs
    if ggml_type == IQ4_XS:
      base = (output * in_features//GGML_BLOCK_SIZE + block) * IQ4_WORDS
      dot = UOp.const(0, dtypes.int32)
      for word_idx, word in enumerate(iq4_words([_nv_load(raw[base + 2 + subgroup*4 + w]) for w in range(4)])):
        dot = _nv_dp4a(word, xwords[word_idx], dot)
      d, scale = _iq4_scales(cast(UOp, raw), base, subgroup)
      return dot.float() * xs * d * scale
    if ggml_type == Q3_K:
      # gguf.py ggml_type==11: 110-byte block (hmask[32], qs[64], scales[12], d f16). Each element e (i=e%32 in this
      # group) is q2 + 4*qh - 4 (q2 = 2-bit field p=subgroup%4 of qs byte at row=subgroup//4; qh = bit `subgroup` of
      # hmask[i]) -- packs straight into int8 like every other format. The 6-bit sub-block scale sc(k) (k=0..15,
      # int8, -32 offset) covers 16 elements, two per 32-group (k=2*subgroup, 2*subgroup+1), so this needs the same
      # two-dot/two-scale split as Q6_K below. sc's own two bit-fields (low nibble, byte 96+k or 96+(k-8); high 2
      # bits, byte 104+k%4) are read with k clamped to each branch's valid range (k.minimum(7)/.maximum(8)) so the
      # unused branch's address never walks past the 110-byte block (T4.98k)
      base = (output * in_features//GGML_BLOCK_SIZE + block) * 110
      row, p = subgroup // 4, (subgroup % 4).cast(dtypes.uint8)
      dots = [UOp.const(0, dtypes.int32)] * 2
      for word_idx in range(8):
        q2_bytes = _nv_load(raw[base + 32 + row*32 + word_idx*4], 4)
        qh_bytes = _nv_load(raw[base + word_idx*4], 4)
        q2 = (q2_bytes >> (2*p)) & 3
        qh = (qh_bytes >> subgroup.cast(dtypes.uint8)) & 1
        quant = (q2 | (qh << 2)).bitcast(dtypes.int8) - 4
        word = sum((quant[i].cast(dtypes.uint8).cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
        dots[word_idx//4] = _nv_dp4a(word, xwords[word_idx], dots[word_idx//4])
      def _q3_scale(half:int) -> UOp:
        k = 2*subgroup + half
        k_lo, k_hi = k.minimum(7), k.maximum(8)
        low4 = (k < 8).where(raw[base + 96 + k_lo].cast(dtypes.uint8) & 0xf, (raw[base + 88 + k_hi].cast(dtypes.uint8) >> 4) & 0xf)
        high2 = (raw[base + 104 + k % 4].cast(dtypes.uint8) >> (2*(k//4)).cast(dtypes.uint8)) & 3
        return ((low4 | (high2 << 4)).bitcast(dtypes.int8) - 32).float()
      d = _half(raw[base+108].cast(dtypes.uint16) | (raw[base+109].cast(dtypes.uint16) << 8))
      return (dots[0].float()*_q3_scale(0) + dots[1].float()*_q3_scale(1)) * xs * d
    if ggml_type == IQ3_XXS:
      assert grid is not None, "IQ3 codebook input missing (nv.py iq_grid)"  # also narrows the Optional for mypy
      # gguf.py ggml_type==18: 98-byte block (d f16, qs[64] one code/4 weights, 8 uint32 scale+sign words at 66).
      # One db (no two-scale split -- unlike Q3_K/Q6_K, the whole 32-group shares one scale) and a codebook gather:
      # code c=subgroup*8+word_idx indexes qs, `grid[qs[c]]` (grid = nv.py iq_grid's 256-entry uint32 table, byte
      # `lane` of the word is the magnitude); the parity-derived sign bit per lane negates the magnitude via the
      # (mag^mask)-mask trick (mask = 0 or all-ones) before packing into the dp4a word (T4.98k)
      base = (output * in_features//GGML_BLOCK_SIZE + block) * 98
      d = _half(raw[base].cast(dtypes.uint16) | (raw[base+1].cast(dtypes.uint16) << 8))
      sbytes = _nv_load(raw[base + 66 + subgroup*4], 4)
      sword = sum((sbytes[i].cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
      db = d * ((sword >> 28).float() + 0.5) * 0.5
      dot = UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        code = raw[base + 2 + subgroup*8 + word_idx].cast(dtypes.uint32)
        gword = grid[code.cast(dtypes.int32)]
        s7 = (sword >> (7*(word_idx//2))) & 0x7f
        px = s7 ^ (s7 >> 4)
        px = px ^ (px >> 2)
        px = px ^ (px >> 1)
        s8 = s7 | ((px & 1) << 7)
        v0 = (word_idx & 1) * 4
        lanes = []
        for l in range(4):
          mag = (gword >> (8*l)) & 0xff
          mask = UOp.const(0, dtypes.uint32) - ((s8 >> (v0+l)) & 1)
          lanes.append(((mag ^ mask) - mask).cast(dtypes.uint8))
        word = sum((lanes[l].cast(dtypes.uint32) << (l*8) for l in range(4)), UOp.const(0, dtypes.uint32))
        dot = _nv_dp4a(word, xwords[word_idx], dot)
      return dot.float() * db * xs
    if ggml_type == IQ3_S:
      assert grid is not None, "IQ3 codebook input missing (nv.py iq_grid)"  # also narrows the Optional for mypy
      # gguf.py ggml_type==21: 110-byte block (d f16, qs[64], qh[8] one high-bit byte per group, signs[32],
      # scales[4] nibble-packed). idx = qs[c] | (bit `word_idx` of qh[subgroup] << 8) into the 512-entry grid (same
      # magnitude/sign packing as IQ3_XXS); scale(subgroup) is 1+2*nib, nib the low/high nibble (subgroup%2) of
      # scales byte subgroup//2 -- byte-major order (q_to_uint8 on a (-1,4,1)-reshaped input keeps the byte index
      # outer and only bit-splits within each byte), verified against gguf.py's ggml_data_to_tensor directly since
      # it does NOT match a naive low-nibbles-then-high-nibbles reading (T4.98k)
      base = (output * in_features//GGML_BLOCK_SIZE + block) * 110
      d = _half(raw[base].cast(dtypes.uint16) | (raw[base+1].cast(dtypes.uint16) << 8))
      nib = (raw[base + 106 + subgroup//2].cast(dtypes.uint8) >> ((subgroup%2)*4).cast(dtypes.uint8)) & 0xf
      scale = (1 + 2*nib).float()
      qh_byte = raw[base + 66 + subgroup].cast(dtypes.uint32)
      dot = UOp.const(0, dtypes.int32)
      for word_idx in range(8):
        code = raw[base + 2 + subgroup*8 + word_idx].cast(dtypes.uint32)
        qh_bit = (qh_byte >> word_idx) & 1
        # + not | : disjoint bit ranges (code is 0..255, qh_bit<<8 only ever sets bit 8) so they're numerically
        # identical, but the z3 OOB checker (CHECK_OOB=1) has no rule for OR between two non-constant ArithRefs
        # inside an index expression -- T4.98k, caught by test_renders_and_compiles_for_sm86
        gword = grid[(code + (qh_bit << 8)).cast(dtypes.int32)]
        sign_byte = raw[base + 74 + subgroup*4 + word_idx//2].cast(dtypes.uint32)
        v0 = (word_idx & 1) * 4
        lanes = []
        for l in range(4):
          mag = (gword >> (8*l)) & 0xff
          mask = UOp.const(0, dtypes.uint32) - ((sign_byte >> (v0+l)) & 1)
          lanes.append(((mag ^ mask) - mask).cast(dtypes.uint8))
        word = sum((lanes[l].cast(dtypes.uint32) << (l*8) for l in range(4)), UOp.const(0, dtypes.uint32))
        dot = _nv_dp4a(word, xwords[word_idx], dot)
      return dot.float() * d * scale * xs
    # T4.125a: raw is the u16 view here too (210-byte blocks are even); base16 is base//2, exactly (210 is even).
    base16 = (output*in_features//GGML_BLOCK_SIZE+block)*(Q6_BYTES//2)
    dots = [UOp.const(0, dtypes.int32)] * 2
    for word_idx in range(8):
      pos, within = subgroup*32 + word_idx*4, (subgroup*32 + word_idx*4)%128
      # the two 4-byte windows below (ggml's ql/qh fields) always start at even byte offsets (within%64 and
      # within%32 are multiples of 4; every block stride added to them is even too) -- _word32_u16 reconstructs
      # the same word the byte view's four single-byte loads built, from two u16 loads. The pre-shift trick
      # below matches the byte view's per-byte-lane shift: shift<=4 (low) / <=2 (high) never crosses a byte.
      low = _word32_u16(base16 + (pos//128)*32 + (within%64)//2) >> ((within//64)*4).cast(dtypes.uint32)
      high = _word32_u16(base16 + 64 + (pos//128)*16 + (within%32)//2) >> ((within//32)*2).cast(dtypes.uint32)
      quants = [(((low >> (i*8)) & 15) | (((high >> (i*8)) & 3) << 4)).cast(dtypes.uint8).bitcast(dtypes.int8) - 32 for i in range(4)]
      word = sum((quants[i].cast(dtypes.uint8).cast(dtypes.uint32) << (i*8) for i in range(4)), UOp.const(0, dtypes.uint32))
      dots[word_idx//4] = _nv_dp4a(word, xwords[word_idx], dots[word_idx//4])
    scale_word = raw[base16 + 96 + subgroup]
    scales = [((scale_word >> (8*i)) & 0xff).cast(dtypes.uint8).bitcast(dtypes.int8).float() for i in range(2)]
    return (dots[0].float()*scales[0] + dots[1].float()*scales[1]) * xs * _half(raw[base16 + 104])
  return group_dot


@functools.cache
def _quant_decode_kernel(out:UOp, raw:UOp, xq:UOp, xd:UOp, grid:UOp|None=None, *, out_features:int, in_features:int, ggml_type:int,
                          rows_per_warp:int=1, sel:UOp|None=None, act_div:int=1, experts:int=0, order:UOp|None=None, start:UOp|None=None,
                          warps:int=1, subwarp:int=0, iq4_lut:int=0) -> UOp:
  # grid: the IQ3 codebook (nv.py iq_grid) as a 5th kernel input for IQ3_XXS/IQ3_S (T4.98k), None for every other format
  group_count = in_features // Q8_GROUP_SIZE
  group_dot = _make_group_dot(raw, grid, ggml_type, in_features, iq4_lut)
  names = {Q4_K: "linear_q4_k_nv", Q5_K: "linear_q5_k_nv", IQ4_XS: "linear_iq4_xs_nv", Q6_K: "linear_q6_nv",
           Q8_0: "linear_q8_0_nv", Q4_0: "linear_q4_0_nv", Q4_1: "linear_q4_1_nv", IQ4_NL: "linear_iq4_nl_nv",
           Q3_K: "linear_q3_k_nv", IQ3_XXS: "linear_iq3_xxs_nv", IQ3_S: "linear_iq3_s_nv"}
  if order is not None:
    assert start is not None
    return _grouped_linear(out, raw, xq, xd, out_features, group_count, group_dot, names[ggml_type] + "_grp", rows_per_warp, order, start,
                           act_div, experts, warps, subwarp)
  if sel is None: return _decode_linear(out, xq, xd, out_features, group_count, group_dot, names[ggml_type], rows_per_warp=rows_per_warp)
  return _decode_linear(out, xq, xd, out_features, group_count, group_dot, names[ggml_type] + "_exp", rows_per_warp=rows_per_warp, sel=sel,
                        act_div=act_div, experts=experts, subwarp=subwarp)

def _expert_decode_kernel(out:UOp, raw:UOp, xq:UOp, xd:UOp, sel:UOp, *, out_features:int, in_features:int, ggml_type:int, rows_per_warp:int,
                          act_div:int, experts:int, iq4_lut:int=0, subwarp:int=0) -> UOp:
  return _quant_decode_kernel(out, raw, xq, xd, out_features=out_features, in_features=in_features, ggml_type=ggml_type,
                              rows_per_warp=rows_per_warp, sel=sel, act_div=act_div, experts=experts, iq4_lut=iq4_lut, subwarp=subwarp)

_QUANT_NAMES = {Q4_K: "linear_q4_k_nv", Q5_K: "linear_q5_k_nv", IQ4_XS: "linear_iq4_xs_nv", Q6_K: "linear_q6_nv",
                Q8_0: "linear_q8_0_nv", Q4_0: "linear_q4_0_nv", Q4_1: "linear_q4_1_nv", IQ4_NL: "linear_iq4_nl_nv",
                Q3_K: "linear_q3_k_nv", IQ3_XXS: "linear_iq3_xxs_nv", IQ3_S: "linear_iq3_s_nv"}

@functools.cache
def _expert_gate_up_act_kernel(q:UOp, scale:UOp, raw_gate:UOp, raw_up:UOp, xq:UOp, xd:UOp, sel:UOp, *, out_features:int, in_features:int,
                               ggml_type:int, act_div:int, experts:int, iq4_lut:int=0, split_chunks:int=0) -> UOp:
  """Q4.22 #1 (Option B): fused decode routed experts ffn_gate_exps + ffn_up_exps + ffn_act_q8 -> (q, scale) for ffn_down_exps.
  Grid: S * (out_features // 32) blocks of 8 warps (or 8*chunks warps when split_chunks=1, Q4.39: each warp computes one chunk of 4 gate
  + 4 up rows in parallel, halving unrolled dots and register pressure per warp while writing the identical s_part entries). Stages
  per-chunk partials into a flat 1D shared buffer s_part[2 * 32 * C] (flat 1D so lane == 0 store gating is preserved through codegen),
  barrier, then warp 0 sums chunks in exact index order, applies silu(g)*u, and packs (q, scale) via _q8_pack."""
  assert out_features % Q8_GROUP_SIZE == 0, f"{out_features=}"
  S = cast(int, q.shape[0])
  out_groups, group_count = out_features // Q8_GROUP_SIZE, in_features // Q8_GROUP_SIZE
  chunks = (group_count + 31) // 32
  split = bool(split_chunks and chunks > 1 and 8 * chunks <= 32)
  warps = 8 * chunks if split else 8
  block = UOp.range(S * out_groups, 0, AxisType.GLOBAL)
  warp, lane = UOp.range(warps, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  slot, grp = block // out_groups, block % out_groups
  tok = slot // act_div
  exp = sel[slot].cast(dtypes.weakint).maximum(0).minimum(experts - 1)
  row_base = exp * out_features + grp * Q8_GROUP_SIZE
  name = _QUANT_NAMES[ggml_type] + "_exp_gu"

  def _dot_val(dot_fn, row:UOp, group:UOp, safe_group:UOp, xwords:UOp, xs:UOp) -> UOp:
    d = dot_fn(tok, row, safe_group, xwords, xs)
    return d if group_count % 32 == 0 else (group < group_count).where(d, UOp.const(0, dtypes.float32))

  # 1D local buffer (not reshaped): a multi-D RESHAPE on AddrSpace.LOCAL drops .valid(lane.eq(0)) when flattening indices
  s_part = UOp.placeholder((2 * 32 * chunks,), dtypes.float32, slot=50, addrspace=AddrSpace.LOCAL)
  g_dot = _make_group_dot(raw_gate, None, ggml_type, in_features, iq4_lut)
  u_dot = _make_group_dot(raw_up, None, ggml_type, in_features, iq4_lut)
  p_stores = []
  if split:
    c, w = warp // 8, warp % 8
    group = lane + c * 32
    safe_group = group if group_count % 32 == 0 else group.minimum(group_count - 1)
    xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
    for i in range(4):
      e = w * 4 + i
      row = row_base + e
      p_stores.append(s_part[(e * chunks + c).valid(lane.eq(0))].store(
        warp_reduce(_dot_val(g_dot, row, group, safe_group, xwords, xs), full_wave=True)))
      p_stores.append(s_part[(32 * chunks + e * chunks + c).valid(lane.eq(0))].store(
        warp_reduce(_dot_val(u_dot, row, group, safe_group, xwords, xs), full_wave=True)))
  else:
    for c in range(chunks):
      group = lane + c * 32
      safe_group = group if group_count % 32 == 0 else group.minimum(group_count - 1)
      xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
      for i in range(4):
        e = warp * 4 + i
        row = row_base + e
        p_stores.append(s_part[(e * chunks + c).valid(lane.eq(0))].store(
          warp_reduce(_dot_val(g_dot, row, group, safe_group, xwords, xs), full_wave=True)))
        p_stores.append(s_part[(32 * chunks + e * chunks + c).valid(lane.eq(0))].store(
          warp_reduce(_dot_val(u_dot, row, group, safe_group, xwords, xs), full_wave=True)))

  sync = UOp.group(*p_stores).barrier()
  sp = s_part.after(sync)
  def act_of(idx:UOp) -> UOp:
    gs = sum((sp[idx * chunks + c].load() for c in range(chunks)), UOp.const(0, dtypes.float32))
    us = sum((sp[32 * chunks + idx * chunks + c].load() for c in range(chunks)), UOp.const(0, dtypes.float32))
    return gs.silu() * us
  gscale = (warp_reduce(act_of(lane).abs(), maximum=True, full_wave=True) / 127).maximum(1e-8)
  wl = lane.minimum(7)
  xs_pack = tuple(act_of(wl * 4 + i) for i in range(4))
  stores = UOp.group(q[slot, grp, lane.valid(warp.eq(0) & (lane < 8))].store(_q8_pack(xs_pack, gscale)),
                     scale[slot, grp.valid(warp.eq(0) & lane.eq(0))].store(gscale))
  return stores.end(block, warp, lane).sink(arg=KernelInfo(name=name, opts_to_apply=()))

def nv_expert_gate_up_act(gate_probe:Linear, up_probe:Linear, experts:int, sel:Tensor, xq:Tensor, xd:Tensor,
                          act_div:int) -> tuple[Tensor, Tensor]:
  """Q4.22 #1 (Option B): fused decode routed experts gate + up + silu*up + q8 -> (q, scale) for ffn_down_exps."""
  assert gate_probe.ggml_type == up_probe.ggml_type and gate_probe.ggml_type in NV_QUANT_TYPES and gate_probe.ggml_type not in IQ_GRID_SIZES
  assert gate_probe.out_features == up_probe.out_features and gate_probe.in_features == up_probe.in_features
  O, I, fmt = gate_probe.out_features, gate_probe.in_features, gate_probe.ggml_type
  assert O % Q8_GROUP_SIZE == 0, f"out_features={O} must be a multiple of {Q8_GROUP_SIZE}"
  w_gate, w_up = _decode_weight(gate_probe), _decode_weight(up_probe)
  S = cast(int, sel.shape[0])
  q = Tensor.empty(S, O // Q8_GROUP_SIZE, 8, dtype=dtypes.uint32, device=xq.device).uop
  scale = Tensor.empty(S, O // Q8_GROUP_SIZE, dtype=dtypes.float32, device=xq.device).uop
  sel = sel if sel.dtype == dtypes.int32 and sel.uop.has_buffer_identity(after_ok=True) else sel.cast(dtypes.int32).contiguous()
  srcs = (q, scale, w_gate.uop.buf_uop, w_up.uop.buf_uop, xq.uop, xd.uop, sel.uop)
  params = tuple(UOp.placeholder_like(src, slot=i) for i, src in enumerate(srcs))
  kernel = _expert_gate_up_act_kernel(*params, out_features=O, in_features=I, ggml_type=fmt, act_div=act_div, experts=experts,
                                      iq4_lut=_iq4_lut_knob(fmt), split_chunks=int(bool(NV_EXPERT_GU_SPLIT.value))).call(*srcs)
  return Tensor(q.after(kernel)), Tensor(scale.after(kernel))

def nv_expert_linear(probe:Linear, experts:int, sel:Tensor, xq:Tensor, xd:Tensor, act_div:int) -> Tensor:
  """Q4.4c: the MoE expert gemv -- slot s = sel[s] of a (E, out, in) ggml expert tensor (probe: a Linear whose set_quantized ran on it, so
  out_features/in_features are per expert) times q8 activation row s // act_div. Returns the split-K partials (S, out, C) fp32 (C = in/1024
  chunks, as nv_q8_linear's); sum(-1) is the (S, out) result, or hand them to ffn_act_q8 / a consumer that sums in-kernel."""
  assert probe.ggml_type in NV_QUANT_TYPES and probe.ggml_type not in IQ_GRID_SIZES, probe.ggml_type
  weight = _decode_weight(probe)
  S, O, I = cast(int, sel.shape[0]), probe.out_features, probe.in_features
  out = Tensor.empty(S, O, (I+1023)//1024, dtype=dtypes.float32, device=xq.device).uop
  # Q4.6a: an int32 kernel output (moe_route_nv's sel) is read as it is -- .contiguous() copies a reshaped AFTER (one E_2_4 per block)
  sel = sel if sel.dtype == dtypes.int32 and sel.uop.has_buffer_identity(after_ok=True) else sel.cast(dtypes.int32).contiguous()
  srcs = (out, weight.uop.buf_uop, xq.uop, xd.uop, sel.uop)
  params = tuple(UOp.placeholder_like(src, slot=i) for i, src in enumerate(srcs))
  kernel = _expert_decode_kernel(*params, out_features=O, in_features=I, ggml_type=probe.ggml_type, rows_per_warp=NV_GEMV_ROWS.value,
                                 act_div=act_div, experts=experts, iq4_lut=_iq4_lut_knob(probe.ggml_type),
                                 subwarp=int(bool(NV_EXPERT_DECODE_SUBWARP.value))).call(*srcs)
  return Tensor(out.after(kernel))

def _grouped_expert_kernel(out:UOp, raw:UOp, xq:UOp, xd:UOp, order:UOp, start:UOp, *, out_features:int, in_features:int, ggml_type:int,
                           rows_per_warp:int, act_div:int, experts:int, warps:int, subwarp:int=0, iq4_lut:int=0) -> UOp:
  return _quant_decode_kernel(out, raw, xq, xd, out_features=out_features, in_features=in_features, ggml_type=ggml_type,
                              rows_per_warp=rows_per_warp, act_div=act_div, experts=experts, order=order, start=start, warps=warps,
                              subwarp=subwarp, iq4_lut=iq4_lut)

def expert_order(sel:Tensor, experts:int) -> tuple[Tensor, Tensor]:
  """Q4.5a: the counting sort _grouped_linear reads. sel (S,) int32 = each (token, k) pair's expert, `experts` for a padding slot (sorts
  last, in no expert's run). Returns order (S,) int32 = the pair slots sorted by (expert, slot) and start (experts+1,) int32 = where expert
  e's run begins in order (start[experts] = the real pairs). Three small generic reduces (S x S compares, S <= 1024 at a 128 chunk)."""
  S = cast(int, sel.shape[0])
  idx = Tensor.arange(S, dtype=dtypes.int32)  # device-free constants, like pairwise_topk's
  key = sel * S + idx  # unique, ordered by (expert, slot)
  pos = (key.reshape(1, S) < key.reshape(S, 1)).sum(1, dtype=dtypes.int32).contiguous()  # slot s's place in the sorted order
  order = (pos.reshape(1, S) == idx.reshape(S, 1)).where(idx.reshape(1, S), 0).sum(1, dtype=dtypes.int32)
  start = (sel.reshape(1, S) < Tensor.arange(experts+1, dtype=dtypes.int32).reshape(experts+1, 1)).sum(1, dtype=dtypes.int32)
  return order.contiguous(), start.contiguous()

def _reg_i32(n:int, slot:int, dep:UOp) -> UOp:
  ret = UOp.placeholder((n,), dtypes.int32, slot=slot, addrspace=AddrSpace.REG)
  return ret.after(ret.after(dep).store(ret.const_like(0)))

@functools.cache
def _expert_order_kernel(order:UOp, start:UOp, sel:UOp, *, experts:int, threads:int) -> UOp:
  """Q4.6b: expert_order in one block of `threads` threads (S % threads == 0). The S experts are staged in shared memory (every thread
  stores its slots: no gated shared store), then thread `tid` owns slots tid + r*threads and expert ids tid + r*threads (clamped to
  `experts`: surplus threads recompute and rewrite start[experts] with the same value) and counts, in one sweep over the staged row,
  each slot's place (#(e_j < e_i) + #(e_j == e_i, j < i): order is stable) and each id's run start (#(e_j < e)). Every slot's place is
  distinct and < S, so order[place] = slot writes each entry once."""
  S = cast(int, order.shape[0])
  per, nids = S // threads, -(-(experts + 1) // threads)
  tid = UOp.range(threads, 0, AxisType.LOCAL)
  keys = UOp.placeholder((S,), dtypes.int32, slot=0, addrspace=AddrSpace.LOCAL)
  keys = keys.after(UOp.group(*(keys[tid + r*threads].store(sel[tid + r*threads].load()) for r in range(per))).barrier())
  mine = [keys[tid + r*threads].load() for r in range(per)]
  ids = [(tid + r*threads).minimum(experts) for r in range(nids)]
  acc = _reg_i32(per + nids, 1, tid)
  j = UOp.range(S, 100, AxisType.REDUCE)
  kj = keys[j].load()
  terms = [((kj < m) | (kj.eq(m) & (j < tid + r*threads))).cast(dtypes.int32) for r, m in enumerate(mine)]
  terms += [(kj < e).cast(dtypes.int32) for e in ids]
  acc = acc.after(UOp.group(*(acc[i].store(acc.after(j)[i].load() + t) for i, t in enumerate(terms))).end(j))
  stores = [order[acc[r].load().maximum(0).minimum(S - 1)].store((tid + r*threads).cast(dtypes.int32)) for r in range(per)]
  stores += [start[e].store(acc[per + r].load()) for r, e in enumerate(ids)]
  return UOp.group(*stores).end(tid).sink(arg=KernelInfo(name="expert_order_nv", opts_to_apply=()))

def expert_order_nv(sel:Tensor, experts:int) -> tuple[Tensor, Tensor]:
  """Q4.6b: expert_order's (order, start) from one NV kernel (_expert_order_kernel); sel (S,) int32, `experts` for a padding slot"""
  S = cast(int, sel.shape[0])
  threads = math.gcd(S, 256)
  order, start = Tensor.custom_kernel(Tensor.empty(S, dtype=dtypes.int32, device=sel.device),
                                      Tensor.empty(experts + 1, dtype=dtypes.int32, device=sel.device), sel.cast(dtypes.int32).contiguous(),
                                      fxn=functools.partial(_expert_order_kernel, experts=experts, threads=threads))[:2]
  return order, start

def nv_expert_grouped_linear(probe:Linear, experts:int, order:Tensor, start:Tensor, xq:Tensor, xd:Tensor, act_div:int) -> Tensor:
  """Q4.5a: nv_expert_linear for a prefill chunk -- the same (S, out, C) split-K partials for every pair slot in `order` (expert_order), from
  an expert-grouped kernel that reads each routed expert's weights once per chunk. Slots in no expert's run are left unwritten."""
  assert probe.ggml_type in NV_QUANT_TYPES and probe.ggml_type not in IQ_GRID_SIZES, probe.ggml_type
  weight = _decode_weight(probe)
  S, O, I = cast(int, order.shape[0]), probe.out_features, probe.in_features
  out = Tensor.empty(S, O, (I+1023)//1024, dtype=dtypes.float32, device=xq.device).uop
  srcs = (out, weight.uop.buf_uop, xq.uop, xd.uop, order.uop, start.uop)
  params = tuple(UOp.placeholder_like(src, slot=i) for i, src in enumerate(srcs))
  kernel = _grouped_expert_kernel(*params, out_features=O, in_features=I, ggml_type=probe.ggml_type, rows_per_warp=NV_GEMV_ROWS.value,
                                  act_div=act_div, experts=experts, warps=max(NV_EXPERT_WARPS.value, 1),
                                  subwarp=int(bool(NV_EXPERT_SUBWARP.value)), iq4_lut=_iq4_lut_knob(probe.ggml_type)).call(*srcs)
  return Tensor(out.after(kernel))

def nv_q8_linear(layer:Linear, x:Tensor) -> Tensor|None:
  """amd.py's q8_linear decode branch, ported to NV, restricted to small batches (tokens<=4): the WMMA gemm path
  amd.py takes for bigger/aligned batches isn't ported here (T4.98f). Returns None when it doesn't cover this
  call (big batch, symbolic token count, unsupported format) so Linear.__call__ (amd.py) can fall back."""
  if layer.ggml_type not in NV_QUANT_TYPES: return None
  numel = x.numel()
  if not isinstance(numel, int): return None  # symbolic token count: no padded-chunk path ported yet (T4.98f)
  tokens = numel // layer.in_features
  if tokens > 4: return None  # decode-only for now
  # T4.125a / Q4.24 #1: Q4_0/IQ4_NL/Q6_K (and Q8_0 under NV_Q8_0_U16=1) read their packed weight through set_quantized's uint16 view
  weight = _decode_weight(layer)
  raw, out_features, in_features = weight.uop.buf_uop, layer.out_features, layer.in_features
  def run(fxn:Callable[..., UOp], out:UOp, *srcs:UOp) -> Tensor:
    all_srcs = (out,)+srcs
    params = tuple(UOp.placeholder_like(src, slot=i) for i,src in enumerate(all_srcs))
    kernel = fxn(*params, out_features=out_features, in_features=in_features).call(*all_srcs)
    result = Tensor(out.after(kernel))
    partials = result  # T4.125b
    if len(result.shape) == 3: result = result.sum(-1)
    result = result.reshape(*x.shape[:-1], out_features)
    if layer.bias is None: _register_split_k(result, partials)  # T4.125b: see split_k_partials
    return result if layer.bias is None else result + layer.bias
  xq, xd = q8_quantize(x, tokens, in_features)
  # T4.125d: read NV_GEMV_ROWS here (uncached) and pass it into the cache key -- never inside _quant_decode_kernel
  decode = functools.partial(_quant_decode_kernel, ggml_type=layer.ggml_type, rows_per_warp=NV_GEMV_ROWS.value)
  out = Tensor.empty(tokens, out_features, (in_features+1023)//1024, dtype=dtypes.float32, device=x.device).uop
  grids = (iq_grid(layer.ggml_type, cast(str, x.device)).uop,) if layer.ggml_type in IQ_GRID_SIZES else ()  # T4.98k: IQ3 codebook input
  return run(decode, out, raw, xq.uop, xd.uop, *grids)

@functools.cache
def _quant_decode_qkv_kernel(out_q:UOp, out_k:UOp, out_v:UOp, raw_q:UOp, raw_k:UOp, raw_v:UOp, xq:UOp, xd:UOp, *,
                             tokens:int, oq:int, ok:int, ov:int, in_features:int, ggml_type:int, rows_per_warp:int=1) -> UOp:
  """Q4.24 #3: 3-pointer fused q/k/v decode gemv sharing (xq, xd). Grid covers (oq+ok+ov)/R row-groups x split-K chunks;
  each block selects its active projection via block-uniform predicates (is_q/is_k/is_v), so only one weight buffer is loaded
  per block, one dp4a/warp_reduce pipeline runs, and the three 1D split-K partials buffers are written directly (1D placeholders
  so multi-D index flattening never drops is_q/is_k/is_v from the gated stores)."""
  group_count = in_features // Q8_GROUP_SIZE
  R = rows_per_warp if (oq % rows_per_warp == 0 and ok % rows_per_warp == 0 and ov % rows_per_warp == 0) else 1
  RGq, RGk, RGv = oq // R, ok // R, ov // R
  RG, chunks = RGq + RGk + RGv, (group_count + 31) // 32
  blk, lane = UOp.range((tokens if tokens == 1 else 1) * RG * chunks, 0), UOp.range(32, 1, axis_type=AxisType.LOCAL)
  token, rg, chunk = blk // (RG * chunks), (blk // chunks) % RG, blk % chunks
  group = lane + chunk * 32
  safe_group = group if group_count % 32 == 0 else group.minimum(group_count - 1)
  is_q, is_k, is_v = rg < RGq, (rg >= RGq) & (rg < RGq + RGk), rg >= RGq + RGk
  rg_q = rg.minimum(RGq - 1)
  rg_k = (rg - RGq).maximum(0).minimum(RGk - 1)
  rg_v = (rg - RGq - RGk).maximum(0).minimum(RGv - 1)
  local_rg = is_q.where(rg_q, is_k.where(rg_k, rg_v))
  rows_q = tuple(rg_q if R == 1 else rg_q * R + r for r in range(R))
  rows_k = tuple(rg_k if R == 1 else rg_k * R + r for r in range(R))
  rows_v = tuple(rg_v if R == 1 else rg_v * R + r for r in range(R))
  local_rows = tuple(local_rg if R == 1 else local_rg * R + r for r in range(R))
  group_dot = _make_group_dot(_MuxRaw(raw_q, raw_k, raw_v, is_q, is_k, is_v), None, ggml_type, in_features)
  def value(tok:UOp|int, row:UOp, xwords:UOp, xs:UOp) -> UOp:
    dot = group_dot(tok, row, safe_group, xwords, xs)
    return dot if group_count % 32 == 0 else (group < group_count).where(dot, UOp.const(0, dtypes.float32))
  stores = []
  for tok in ((token,) if tokens == 1 else range(tokens)):
    xwords, xs = _nv_load(xq[tok, safe_group, 0], 8), xd[tok, safe_group]
    totals = tuple(warp_reduce(value(tok, row, xwords, xs), full_wave=True) for row in local_rows)
    for rq_i, rk_i, rv_i, total in zip(rows_q, rows_k, rows_v, totals):
      stores += [out_q[((tok * oq + rq_i) * chunks + chunk).valid(is_q & lane.eq(0))].store(total.cast(out_q.dtype)),
                 out_k[((tok * ok + rk_i) * chunks + chunk).valid(is_k & lane.eq(0))].store(total.cast(out_k.dtype)),
                 out_v[((tok * ov + rv_i) * chunks + chunk).valid(is_v & lane.eq(0))].store(total.cast(out_v.dtype))]
  return UOp.group(*stores).end(blk, lane).sink(arg=KernelInfo(name=_QUANT_NAMES[ggml_type] + "_qkv", opts_to_apply=()))

def nv_q8_qkv_linear(q_lin:Linear, k_lin:Linear, v_lin:Linear, x:Tensor) -> tuple[Tensor, Tensor, Tensor]|None:
  """Q4.24 #3: fused decode/VERIFY q/k/v gemv (tokens <= 4) for three same-format quantized Linears sharing input x.
  Registers split_k_partials on all three outputs so attn_prep consumes them unchanged (0 extra reduces)."""
  if not NV_Q8_QKV_FOLD.value or not nv_quant_supported(q_lin.weight.device): return None
  fmt = q_lin.ggml_type
  if fmt not in _QKV_FOLD_TYPES or k_lin.ggml_type != fmt or v_lin.ggml_type != fmt: return None
  if not (q_lin.use_custom_quant and k_lin.use_custom_quant and v_lin.use_custom_quant): return None
  if not (q_lin.weight.device == k_lin.weight.device == v_lin.weight.device == x.device): return None
  I = q_lin.in_features
  if k_lin.in_features != I or v_lin.in_features != I: return None
  numel = x.numel()
  if not isinstance(numel, int): return None
  tokens = numel // I
  if tokens > 4: return None
  wq, wk, wv = _decode_weight(q_lin), _decode_weight(k_lin), _decode_weight(v_lin)
  if not (wq.dtype == wk.dtype == wv.dtype): return None
  oq, ok, ov = q_lin.out_features, k_lin.out_features, v_lin.out_features
  C = (I + 1023) // 1024
  xq, xd = q8_quantize(x, tokens, I)
  out_q = Tensor.empty(tokens * oq * C, dtype=dtypes.float32, device=x.device).uop
  out_k = Tensor.empty(tokens * ok * C, dtype=dtypes.float32, device=x.device).uop
  out_v = Tensor.empty(tokens * ov * C, dtype=dtypes.float32, device=x.device).uop
  srcs = (out_q, out_k, out_v, wq.uop.buf_uop, wk.uop.buf_uop, wv.uop.buf_uop, xq.uop, xd.uop)
  params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs))
  kernel = _quant_decode_qkv_kernel(*params, tokens=tokens, oq=oq, ok=ok, ov=ov, in_features=I, ggml_type=fmt,
                                    rows_per_warp=NV_GEMV_ROWS.value).call(*srcs)
  res: list[Tensor] = []
  for lin, out_u, o_dim in ((q_lin, out_q, oq), (k_lin, out_k, ok), (v_lin, out_v, ov)):
    partials = Tensor(out_u.after(kernel)).reshape(tokens, o_dim, C)
    r = partials.sum(-1).reshape(*x.shape[:-1], o_dim)
    if lin.bias is None: _register_split_k(r, partials)
    else: r = r + lin.bias
    res.append(r)
  return res[0], res[1], res[2]
