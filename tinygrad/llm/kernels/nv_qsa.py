"""Q4.4b: the QSA selection of a decode / VERIFY step (qsa.py's update_and_gather: concrete T <= QSA_GATHER_T) as two NV kernels per
attention layer instead of the generic graph's score matmul + two radix selects + cumsum gather table.

Why: on the card (logs/qwen4/round3/prof.txt, window 32768) the generic select scored and searched the FIXED pool axis NP =
(max_context + max_chunk) / pool: 54 launches, 38.5 ms of a 102 ms decode step, growing with the window (~300 ms at 262144). These
kernels read only the pools visible at this step (the bound start_pos is a kernel parameter), so the cost follows the fill.

  qsa_score_nv  grid = ceil(complete pools / 128) blocks of 128 threads, one pool per thread: the chunk's indexer queries (T, H, Dk)
                in shared memory (broadcast reads), the pool's key row read once, T*H dots in registers (d = 0..Dk-1 from 0), then
                score[t] = (0 + relu(dot_0) + .. + relu(dot_{H-1})) * (1/sqrt(Dk)) -- qsa.py's ops in its order -- stored as its
                fp32 bit pattern (non-negative floats order like int32). Wide on purpose: at 262k the keys are 65.7k x 512 B = 34 MB
                per layer, which only the whole card reads at bandwidth.
  qsa_pick_nv   one block of 512 threads per query row t. The exact n_top-th largest bit pattern tau over the pools visible to t
                (j < (start_pos+t+1)//pool; the others count as -1) by a bisection on the bits: 15 passes resolve 2 bits each (count
                the scores >= v + i<<lo for i = 1..3: per-thread counters, xor-butterfly per warp, one shared slot per warp, every
                thread sums the slots), a last pass bit 0 and G = #(> tau) from the same sweep. No atomics (none in the codegen, and
                the PYTHON emulator could not check them), so no shared histogram: 16 L2-resident sweeps of the row (65.7k x 4 B).
                Then ONE ordered sweep compacts: the first `need` = n_top - G ties in pool order are picked (qsa.py's rule: ties at
                tau go to the lowest pool indices), so a pool's slot is G_before + min(E_before, need) -- one block scan per step
                of 2048 pools (4 consecutive per thread, warp scan by shuffles, one shared slot per warp) of the packed count
                e + 4096 g. Picked pools write their pool cells in ascending order, the unused slots row 0 / invalid, then the
                pool-1 tail cells: update_and_gather's (T, n_top*pool + pool-1) table, the same rows in the same order.
Below the budget (fewer than n_top visible pools) tau is 0 and every visible pool is picked, as in qsa.py.

Lanes: the pick kernel's lane is the AxisType.WARP range (threadIdx.x, never split: the shuffles pair HARDWARE lanes), warps the LOCAL
range 1. Counts travel as fp32 (exact below 2**24). Gate: qsa.py's update_and_gather (NV_QSA_SELECT, default 1, on NV with the custom
quant kernels on; 0 = the generic graph, which stays the oracle)."""
from __future__ import annotations
import functools, math
from typing import cast
from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ContextVar
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from tinygrad.llm.kernels.amd import _unbind
from tinygrad.llm.kernels.nv_attn import _shfl, WARP_SIZE
from tinygrad.llm.kernels.nv_quant import nv_quant_supported

NV_QSA_SELECT = ContextVar("NV_QSA_SELECT", 1)  # 0 = the generic select graph (A/B); read in qsa.py at trace time
# Q4.33: stage k_pool through bank-padded shared memory in qsa_score_nv (Option B: coalesced half4/float4 loads + exact sequential d=0..Dk-1
# dot order, 100 % bit-identical to the direct strided-load path). 0 = original strided loads.
NV_QSA_SCORE_STAGE = ContextVar("NV_QSA_SCORE_STAGE", 1)
# Q4.35: compact qsa_pick_nv / qsa_bitmap_nv survivors (score >= v) into shared memory once <= PICK_SMEM_CAP (pass 0 for fills <= 16k, or
# after pass 6 / lo=19 for long context; global fallback if > 4096 ties). 100 % bit-identical. 0 = original 17-global-sweep kernel.
NV_QSA_PICK_SMEM = ContextVar("NV_QSA_PICK_SMEM", 1)
SCORE_THREADS = 128                             # qsa_score_nv: pools per block
SCORE_STAGE_D = 32                              # qsa_score_nv: Dk tile staged into shared memory per pass (8 lanes x 4 elems = 1 row)
SEL_WARPS = 16                                  # qsa_pick_nv: 512 threads per query row
SEL_THREADS = SEL_WARPS * WARP_SIZE
PER = 4                                         # qsa_pick_nv's compaction: consecutive pools per thread per step
PACK = 4096                                     # e + PACK*g per thread / warp / step: both < SEL_THREADS*PER = 2048 < PACK
PICK_SMEM_CAP = 4096                            # Q4.35: max survivors held in shared memory (16 KB bits + 16 KB indices = 32 KB)
PICK_SMEM_LO = 19                               # Q4.35: compact after resolving bits 30..19 (8 exp + 4 mantissa bits = 16 bins/octave)

def nv_qsa_select_ok(device:str|tuple[str, ...]|None) -> bool: return bool(NV_QSA_SELECT.value) and nv_quant_supported(device)

def _reg(n:int, slot:int, dtype, dep:UOp) -> UOp:
  ret = UOp.placeholder((n,), dtype, slot=slot, addrspace=AddrSpace.REG)
  return ret.after(ret.after(dep).store(ret.const_like(0)))

@functools.cache
def _qsa_score_kernel(bits:UOp, q:UOp, k_pool:UOp, *bound:UOp, start_pos:int|UOp, T:int, H:int, pool:int, tiles:int|UOp=0,
                      end:int|UOp|None=None, compact:bool=False, stage:bool=False) -> UOp:
  """bits (T, NPpad) int32 out: the fp32 bit pattern of pool j's score for query t, j < (start_pos+T)//pool (the rest untouched);
  q (T*H*Dk,) fp32 = the indexer queries after norm + rope; k_pool (NP*pool, Dk): pool j's key in row j*pool+pool-1.
  Q4.6b (prefill): `tiles` > 0 = a second grid axis of token tiles of T queries each (bits row tile*T + t, q offset tile*T*H*Dk) and
  `end` the chunk's end (start_pos + its live tokens) in place of start_pos + T. Q4.8c compact: k_pool (NP, Dk), pool j's key in row j.
  Q4.33 stage: cooperatively stage k_pool in coalesced SCORE_STAGE_D-wide tiles into bank-padded shared memory, then accumulate d=0..Dk-1
  in the exact same sequential order (100 % bit-identical)."""
  Dk = cast(int, k_pool.shape[1])
  n = (start_pos + T if end is None else end) // pool  # complete pools at the chunk's end
  blocks = (n + SCORE_THREADS - 1) // SCORE_THREADS
  blk = UOp.range(blocks if isinstance(blocks, int) else blocks.maximum(1), 0, AxisType.GLOBAL)  # never a 0-block launch
  tid = UOp.range(SCORE_THREADS, 1, AxisType.LOCAL)
  tiled = not isinstance(tiles, int) or tiles > 0
  tile = UOp.range(tiles, 2, AxisType.GLOBAL) if tiled else UOp.const(0, dtypes.weakint)
  nq = T * H * Dk
  qs = UOp.placeholder((nq,), dtypes.float32, slot=0, addrspace=AddrSpace.LOCAL)
  fills = []
  for r in range(-(-nq // SCORE_THREADS)):
    i = tid + r * SCORE_THREADS
    qi = i + tile * nq if tiled else i
    fills.append(qs[i].store(q[qi].load()) if nq % SCORE_THREADS == 0 else qs[i.valid(i < nq)].store(q[qi.valid(i < nq)].load()))
  qs = qs.after(UOp.group(*fills).barrier())
  j = blk * SCORE_THREADS + tid
  acc = _reg(T * H, 1, dtypes.float32, blk)
  if stage and Dk % SCORE_STAGE_D == 0 and SCORE_THREADS % 16 == 0:
    # 8 consecutive lanes load 4 consecutive elems (half4 / float4) = one 32-elem row tile; 128 threads = 16 rows/step x 8 steps = 128 rows.
    # Bank-padded stride: fp16 -> 34 (68 B = 17 words, gcd(17, 32)=1), fp32 -> 33 (132 B = 33 words, gcd(33, 32)=1): 0 bank conflicts.
    ks_stride = SCORE_STAGE_D + (2 if k_pool.dtype.itemsize == 2 else 1)
    ks = UOp.placeholder((SCORE_THREADS * ks_stride,), k_pool.dtype, slot=2, addrspace=AddrSpace.LOCAL)
    c = UOp.range(Dk // SCORE_STAGE_D, 100, AxisType.REDUCE)
    d0 = c * SCORE_STAGE_D
    row_in_step, col_base = tid // 8, (tid % 8) * 4
    k_fills = []
    for r in range(SCORE_THREADS // 16):
      p_loc = r * 16 + row_in_step
      j_load = blk * SCORE_THREADS + p_loc
      row_load = (j_load if compact else j_load * pool + (pool - 1)).valid(j_load < n)
      for v in range(4):
        k_fills.append(ks.after(c)[p_loc * ks_stride + col_base + v].store(k_pool[row_load, d0 + col_base + v].load()))
    ks_ready = ks.after(UOp.group(*k_fills).barrier())
    d_loc = UOp.range(SCORE_STAGE_D, 101, AxisType.REDUCE)
    k = ks_ready[tid * ks_stride + d_loc].load().float()
    upd = UOp.group(*(acc[th].store(acc.after(c, d_loc)[th].load() + qs[th * Dk + d0 + d_loc].load() * k) for th in range(T * H))).end(d_loc)
    acc = acc.after(upd.barrier().end(c))
  else:
    row = (j if compact else j * pool + (pool - 1)).valid(j < n)  # the last block's threads past n load nothing and store nothing
    d = UOp.range(Dk, 100, AxisType.REDUCE)
    k = k_pool[row, d].load().float()
    acc = acc.after(UOp.group(*(acc[th].store(acc.after(d)[th].load() + qs[th * Dk + d].load() * k) for th in range(T * H))).end(d))
  stores = []
  for t in range(T):
    s = UOp.const(0.0, dtypes.float32)
    for h in range(H):
      x = acc[t * H + h].load()
      s = s + (x > 0).where(x, 0.0)
    stores.append(bits[t + tile * T if tiled else t, j.valid(j < n)].store((s * (1.0 / math.sqrt(Dk))).bitcast(dtypes.int32)))
  sink = UOp.group(*stores).end(tid, blk, tile) if tiled else UOp.group(*stores).end(tid, blk)
  return sink.sink(arg=KernelInfo(name="qsa_score_nv", opts_to_apply=()))

@functools.cache
def _qsa_pick_kernel(cells:UOp, valid:UOp, bits:UOp, *bound:UOp, start_pos:int|UOp, pool:int, n_top:int, smem:bool=False) -> UOp:
  """cells (T, n_top*pool + pool-1) int32 / valid (same) bool out: update_and_gather's table from qsa_score_nv's bits (T, NPpad)"""
  return _qsa_pick(cells, valid, bits, start_pos, pool, n_top, smem=smem)

@functools.cache
def _qsa_bitmap_kernel(words:UOp, bits:UOp, *bound:UOp, start_pos:int|UOp, pool:int, n_top:int, rows:int|UOp, end:int|UOp,
                       smem:bool=False) -> UOp:
  """Q4.6b: words (Tm, n_words) uint32 out: update_and_bitmap's table (bit j%32 of word j//32 = pool j picked or j >= n_vis) for the
  first `rows` query rows (the chunk's live tokens), from qsa_score_nv's bits; `end` = start_pos + rows"""
  return _qsa_pick(words, None, bits, start_pos, pool, n_top, rows, end, smem=smem)

def _qsa_pick(cells:UOp, valid:UOp|None, bits:UOp, start_pos:int|UOp, pool:int, n_top:int, rows:int|UOp|None=None,
              end:int|UOp|None=None, smem:bool=False) -> UOp:
  """the pick kernel's body. valid None (Q4.6b): `cells` is the prefill bitmap (Tm, n_words) uint32: the ordered sweep's 4 pools per
  thread become a nibble, 8 lanes one word (two 16-bit quads summed by xor shuffles in fp32: exact, then the other quad's half from lane
  ^ 4; all 8 lanes store the same word: no lane gate), and the words past the sweep are all ones (incomplete pools).
  Q4.35 smem: compact surviving pools (score >= v) into shared memory once <= PICK_SMEM_CAP (at pass 0 when n_vis <= PICK_SMEM_CAP, else
  after resolving bits 30..PICK_SMEM_LO) so the remaining passes and decode output run out of shared memory; global fallback if > cap."""
  T = cast(int, cells.shape[0]) if rows is None else rows
  t = UOp.range(T, 0, AxisType.GLOBAL)
  warp, lane = UOp.range(SEL_WARPS, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = warp * WARP_SIZE + lane
  qpos = start_pos + t
  n_vis, n_max = (qpos + 1) // pool, (start_pos + T if end is None else end) // pool
  slots = iter(range(2, 1000))
  def steps(width:int) -> int|UOp:  # >= 1: a loop that never runs would skip the loop-invariant values the linearizer put in its body
    n = (n_max + width - 1) // width
    if valid is None:  # the bitmap's sweep stops at its last word (n_words a multiple of a step's words: no word index past it)
      n = n.minimum(cast(int, cells.shape[1]) * 32 // width) if isinstance(n, UOp) else min(n, cast(int, cells.shape[1]) * 32 // width)
    return max(n, 1) if isinstance(n, int) else n.maximum(1)
  def score(j:UOp, extra_ok:UOp|None=None) -> UOp:  # invisible pools: -1, below every candidate (>= 1) and every tau (>= 0)
    ok = (j < n_vis) if extra_ok is None else ((j < n_vis) & extra_ok)
    return ok.where(bits[t, j.valid(ok)].load(), -1)
  def block_sum(vals:list[UOp]) -> list[UOp]:  # the sum over the block, the same in every thread
    for off in (16, 8, 4, 2, 1): vals = [v + _shfl(v, lane ^ off) for v in vals]
    sm = UOp.placeholder((SEL_WARPS * len(vals),), dtypes.float32, slot=next(slots), addrspace=AddrSpace.LOCAL)
    # no lane gate (the index lowering drops a clause its index does not use): after the butterfly every lane holds the same bits
    sm = sm.after(UOp.group(*(sm[warp * len(vals) + i].store(v) for i, v in enumerate(vals))).barrier())
    return [sum((sm[w * len(vals) + i].load() for w in range(SEL_WARPS)), UOp.const(0.0, dtypes.float32)) for i in range(len(vals))]
  def count_ge(cands:list[UOp]) -> list[UOp]:  # #(score >= c) over the row, per candidate c; coalesced: pool it*512 + tid
    acc = _reg(len(cands), next(slots), dtypes.float32, t)
    it = UOp.range(steps(SEL_THREADS), next(slots) + 100, AxisType.REDUCE)
    b = score(it * SEL_THREADS + tid)
    acc = acc.after(UOp.group(*(acc[i].store(acc.after(it)[i].load() + (b >= c).where(1.0, 0.0)) for i, c in enumerate(cands))).end(it))
    return block_sum([acc[i].load() for i in range(len(cands))])
  use_dyn = False
  if smem:
    # Q4.35: shared-memory survivor buffer (16 KB bits; + 16 KB indices for decode Phase 2).
    # sm_cap is min(PICK_SMEM_CAP, NP) — always a power of 2 (2048 or 4096) since NP is a multiple of SEL_THREADS*PER=2048 — so bitwise
    # `& (sm_cap - 1)` bounds every smem index and loop count by vmin/vmax alone without minimum()->XOR losing range bounds under CHECK_OOB.
    NP = cast(int, bits.shape[1])
    sm_cap = 1 << (min(PICK_SMEM_CAP, NP).bit_length() - 1)
    assert sm_cap >= SEL_THREADS * PER and (sm_cap & (sm_cap - 1)) == 0
    sm_mask = sm_cap - 1
    sv_bits = UOp.placeholder((sm_cap,), dtypes.int32, slot=next(slots), addrspace=AddrSpace.LOCAL)
    sv_idx = UOp.placeholder((sm_cap,), dtypes.int32, slot=next(slots), addrspace=AddrSpace.LOCAL) if valid is not None else None
    at_pass0 = n_vis <= sm_cap
    # Pass 0: when all visible pools already fit in shared memory (fills <= 16k), load once into sv_bits / sv_idx.
    # Every UOp.range bound is >= 1: a 0-trip loop lets tinygrad's linearizer sink loop-invariant register inits into its skipped body.
    p0_n = (n_vis > 0).where(((n_vis - 1) & sm_mask) // SEL_THREADS + 1, 1)
    p0_steps = at_pass0.where(p0_n, 1)
    it_p0 = UOp.range(p0_steps, next(slots) + 100, AxisType.REDUCE)
    p0_j = it_p0 * SEL_THREADS + tid
    p0_ok = p0_j < n_vis
    p0_slot = (p0_j & sm_mask).valid(p0_ok)
    p0_stores = [sv_bits[p0_slot].store(bits[t, p0_j.valid(p0_ok)].load())]
    if sv_idx is not None: p0_stores.append(sv_idx[p0_slot].store(p0_j.cast(dtypes.int32)))
    p0_done = UOp.group(*p0_stores).end(it_p0).barrier()
    sv_bits = sv_bits.after(p0_done)
    if sv_idx is not None: sv_idx = sv_idx.after(p0_done)
    def _u32(x:int|UOp) -> UOp: return x.cast(dtypes.uint32) if isinstance(x, UOp) else UOp.const(x, dtypes.uint32)
    def _reg_vals(vals:list[UOp], dtype, dep:UOp) -> tuple[UOp, UOp]:
      buf = UOp.placeholder((len(vals),), dtype, slot=next(slots), addrspace=AddrSpace.REG)
      done = UOp.group(*(buf.after(dep)[i].store(val) for i, val in enumerate(vals)))
      return buf.after(done), done
    def count_ge_smem(offs:tuple[int, ...], v_cur:UOp, in_smem:UOp, n_smem:UOp, sbuf:UOp) -> list[UOp]:
      cands = [v_cur + o for o in offs]
      acc = _reg(len(cands), next(slots), dtypes.float32, t)
      sm_lim = (n_smem > 0).where(((n_smem - 1) & sm_mask) // SEL_THREADS + 1, 1)
      it_s = UOp.range(in_smem.where(sm_lim, 1), next(slots) + 100, AxisType.REDUCE)
      idx_s = it_s * SEL_THREADS + tid
      b_s = (in_smem & (idx_s < n_smem)).where(sbuf[idx_s & sm_mask].load(), -1)
      acc = acc.after(UOp.group(*(acc[i].store(acc.after(it_s)[i].load() + (b_s >= c).where(1.0, 0.0)) for i, c in enumerate(cands))).end(it_s))
      it_g = UOp.range(in_smem.where(1, steps(SEL_THREADS)), next(slots) + 100, AxisType.REDUCE)
      b_g = in_smem.where(-1, score(it_g * SEL_THREADS + tid))
      acc = acc.after(UOp.group(*(acc[i].store(acc.after(it_g)[i].load() + (b_g >= c).where(1.0, 0.0)) for i, c in enumerate(cands))).end(it_g))
      return block_sum([acc[i].load() for i in range(len(cands))])
    def count_ge_dyn(offs:tuple[int, ...], rv:UOp, v_done:UOp, st:UOp, sbuf:UOp) -> tuple[list[UOp], UOp]:
      # void RANGE loops have run_count=1 in linearizer.py, so every scalar crossing a loop boundary lives in REG and each void RANGE takes
      # its init store group as src=(dep,) -- guaranteeing strict C++ brace scoping while keeping Ops.LOAD out of RANGE.src[0] for Estimates.
      acc, acc_done = _reg_vals([UOp.const(0.0, dtypes.float32) for _ in offs], dtypes.float32, v_done)
      ks, ks_done = _reg_vals([UOp.const(0, dtypes.uint32)], dtypes.uint32, acc_done)
      rng_s = UOp(Ops.RANGE, dtypes.void, src=(ks_done,), arg=(next(slots) + 100, AxisType.LOOP))
      kv_s = ks.after(rng_s)[0].load()
      vs = rv.after(rng_s)[0].load()
      in_s = st.after(rng_s)[0].load().ne(0)
      ns = st.after(rng_s)[1].load().cast(dtypes.weakint)
      lim_s = st.after(rng_s)[2].load().cast(dtypes.uint32)
      idx_s = (kv_s & (sm_cap // SEL_THREADS - 1)).cast(dtypes.weakint) * SEL_THREADS + tid
      b_s = (in_s & (idx_s < ns)).where(sbuf[idx_s & sm_mask].load(), -1)
      next_ks = kv_s + 1
      s_done = UOp.group(*(acc[i].store(acc.after(rng_s)[i].load() + (b_s >= vs + o).where(1.0, 0.0)) for i, o in enumerate(offs)),
                         ks[0].store(next_ks)).end(rng_s, in_s & (next_ks < lim_s))
      acc = acc.after(s_done)
      kg, kg_done = _reg_vals([UOp.const(0, dtypes.uint32)], dtypes.uint32, s_done)
      rng_g = UOp(Ops.RANGE, dtypes.void, src=(kg_done,), arg=(next(slots) + 100, AxisType.LOOP))
      kv_g = kg.after(rng_g)[0].load()
      vg = rv.after(rng_g)[0].load()
      in_g = st.after(rng_g)[0].load().ne(0)
      lim_g = st.after(rng_g)[4].load().cast(dtypes.uint32)
      idx_g = (kv_g % (NP // SEL_THREADS)).cast(dtypes.weakint) * SEL_THREADS + tid
      b_g = in_g.where(-1, score(idx_g))
      next_kg = kv_g + 1
      g_done = UOp.group(*(acc[i].store(acc.after(rng_g)[i].load() + (b_g >= vg + o).where(1.0, 0.0)) for i, o in enumerate(offs)),
                         kg[0].store(next_kg)).end(rng_g, (~in_g) & (next_kg < lim_g))
      acc = acc.after(g_done)
      return block_sum([acc[i].load() for i in range(len(offs))]), g_done
    v = UOp.const(0, dtypes.int32)
    c_surv = n_vis.cast(dtypes.int32)
    for lo in range(29, PICK_SMEM_LO - 1, -2):
      tot = count_ge_smem((1 << lo, 2 << lo, 3 << lo), v, at_pass0, n_vis, sv_bits)
      b1, b2, b3 = tot[0] >= n_top, tot[1] >= n_top, tot[2] >= n_top
      d = b1.cast(dtypes.int32) + b2.cast(dtypes.int32) + b3.cast(dtypes.int32)
      v = v + d * (1 << lo)
      c_surv = b3.where(tot[2].cast(dtypes.int32), b2.where(tot[1].cast(dtypes.int32), b1.where(tot[0].cast(dtypes.int32), c_surv)))
    # Compaction sweep after pass 6 (bits 30..19): skip entirely when at_pass0 is statically true (n_vis.vmax <= sm_cap), avoiding dead
    # INVALID stores in memory_coalescing; otherwise pack survivors in ascending order when (~at_pass0) & (c_surv <= sm_cap).
    use_dyn = not at_pass0.vmin
    if not use_dyn:
      in_smem, n_smem = UOp.const(True, dtypes.bool), n_vis
      for lo in range(PICK_SMEM_LO - 2, 0, -2):
        tot = count_ge_smem((1 << lo, 2 << lo, 3 << lo), v, in_smem, n_smem, sv_bits)
        v = v + sum(((x >= n_top).cast(dtypes.int32) for x in tot), UOp.const(0, dtypes.int32)) * (1 << lo)
      c1, c2 = count_ge_smem((1, 2), v, in_smem, n_smem, sv_bits)
    else:
      do_compact = (~at_pass0) & (c_surv <= sm_cap)
      rc, rc_done = _reg_vals([do_compact.cast(dtypes.int32), v, _u32(steps(SEL_THREADS * PER)).cast(dtypes.int32)], dtypes.int32, p0_done)
      carry_c, cc_done = _reg_vals([UOp.const(0, dtypes.int32)], dtypes.int32, rc_done)
      kc, kc_done = _reg_vals([UOp.const(0, dtypes.uint32)], dtypes.uint32, cc_done)
      rng_c = UOp(Ops.RANGE, dtypes.void, src=(kc_done,), arg=(next(slots) + 100, AxisType.LOOP))
      kv_c = kc.after(rng_c)[0].load()
      do_c = rc.after(rng_c)[0].load().ne(0)
      v_c0 = rc.after(rng_c)[1].load()
      lim_c = rc.after(rng_c)[2].load().cast(dtypes.uint32)
      j0_c = (kv_c % (NP // (SEL_THREADS * PER))).cast(dtypes.weakint) * (SEL_THREADS * PER) + tid * PER
      bs_c = [score(j0_c + u) for u in range(PER)]
      # Sentinel threshold when ~do_c: all finite fp32 scores are < 0x7f800000, so keep is False without exposing do_c to uop_given_valid.
      v_c = do_c.where(v_c0, UOp.const(0x7fffffff, dtypes.int32))
      ks_c = [(b >= v_c).cast(dtypes.int32) for b in bs_c]
      own_c = sum(ks_c[1:], ks_c[0]).cast(dtypes.float32)
      incl_c = own_c
      for off in (1, 2, 4, 8, 16): incl_c = incl_c + (lane >= off).where(_shfl(incl_c, lane - off), 0.0)
      ws_c = UOp.placeholder((SEL_WARPS,), dtypes.float32, slot=next(slots), addrspace=AddrSpace.LOCAL)
      ws_c = ws_c.after(ws_c[warp].store(_shfl(incl_c, UOp.const(WARP_SIZE - 1, dtypes.int32))).barrier())
      wsum_c = [ws_c[w].load() for w in range(SEL_WARPS)]
      before_c = sum(((warp > w).where(x, 0.0) for w, x in enumerate(wsum_c)), UOp.const(0.0, dtypes.float32)) + incl_c - own_c
      total_c = sum(wsum_c, UOp.const(0.0, dtypes.float32)).cast(dtypes.int32)
      pos_c = carry_c.after(rng_c)[0].load() + before_c.cast(dtypes.int32)
      c_stores = []
      for u in range(PER):
        keep = ks_c[u].eq(1)
        sl = (pos_c & sm_mask).valid(keep)
        c_stores.append(sv_bits[sl].store(bs_c[u]))
        if sv_idx is not None: c_stores.append(sv_idx[sl].store((j0_c + u).cast(dtypes.int32)))
        pos_c = pos_c + ks_c[u]
      next_kc = kv_c + 1
      c_done = UOp.group(*c_stores, carry_c[0].store(carry_c.after(rng_c)[0].load() + total_c),
                         kc[0].store(next_kc)).end(rng_c, do_c & (next_kc < lim_c)).barrier()
      sv_bits = sv_bits.after(c_done)
      if sv_idx is not None: sv_idx = sv_idx.after(c_done)
      in_smem = at_pass0 | do_compact
      n_smem = at_pass0.where(n_vis, c_surv.cast(dtypes.weakint))
      sm_lim_d = (n_smem > 0).where(((n_smem - 1) & sm_mask) // SEL_THREADS + 1, 1)
      p2_sm_d = (n_smem > 0).where(((n_smem - 1) & sm_mask) // (SEL_THREADS * PER) + 1, 1)
      st, st_done = _reg_vals([in_smem.cast(dtypes.int32), n_smem.cast(dtypes.int32), sm_lim_d.cast(dtypes.int32), p2_sm_d.cast(dtypes.int32),
                               _u32(steps(SEL_THREADS)).cast(dtypes.int32), _u32(steps(SEL_THREADS * PER)).cast(dtypes.int32)],
                              dtypes.int32, c_done)
      rv, v_done = _reg_vals([rc.after(c_done)[1].load()], dtypes.int32, st_done)
      for lo in range(PICK_SMEM_LO - 2, 0, -2):
        tot, g_done = count_ge_dyn((1 << lo, 2 << lo, 3 << lo), rv, v_done, st, sv_bits)
        v_next = rv.after(g_done)[0].load() + sum(((x >= n_top).cast(dtypes.int32) for x in tot), UOp.const(0, dtypes.int32)) * (1 << lo)
        v_done = rv[0].store(v_next)
        rv = rv.after(v_done)
      (c1, c2), last_g = count_ge_dyn((1, 2), rv, v_done, st, sv_bits)
      v = rv.after(last_g)[0].load()
  else:
    # 1. tau = the largest v with #(score >= v) >= n_top (0 if none), bits 30..1 two at a time, then bit 0
    v = UOp.const(0, dtypes.int32)
    for lo in range(29, 0, -2):
      tot = count_ge([v + (i << lo) for i in (1, 2, 3)])
      v = v + sum(((x >= n_top).cast(dtypes.int32) for x in tot), UOp.const(0, dtypes.int32)) * (1 << lo)
    c1, c2 = count_ge([v + 1, v + 2])  # v + 2 cannot overflow: bit 0 of v is clear and finite scores stay below 0x7f800000
  up = c1 >= n_top
  tau, G = v + up.cast(dtypes.int32), up.where(c2, c1).cast(dtypes.int32)
  need = n_top - G  # ties to take, >= 1
  # 2. the ordered sweep: thread tid owns pools j0..j0+PER-1 of each 2048-pool step (or sv_bits/sv_idx entries for decode when in_smem)
  use_smem_p2 = smem and valid is not None
  use_dyn_p2 = use_smem_p2 and use_dyn
  if use_dyn_p2:
    assert sv_idx is not None
    rp2, rp2_done = _reg_vals([tau, need], dtypes.int32, last_g)
    carry, carry_done = _reg_vals([UOp.const(0, dtypes.int32), UOp.const(0, dtypes.int32)], dtypes.int32, rp2_done)
    kp, kp_done = _reg_vals([UOp.const(0, dtypes.uint32)], dtypes.uint32, carry_done)
    rng_p2 = UOp(Ops.RANGE, dtypes.void, src=(kp_done,), arg=(next(slots) + 100, AxisType.LOOP))
    kv_p2 = kp.after(rng_p2)[0].load()
    tau_loop, need_loop = rp2.after(rng_p2)[0].load(), rp2.after(rng_p2)[1].load()
    in_p = st.after(rng_p2)[0].load().ne(0)
    n_p = st.after(rng_p2)[1].load().cast(dtypes.weakint)
    p2_lim_p = in_p.where(st.after(rng_p2)[3].load(), st.after(rng_p2)[5].load()).cast(dtypes.uint32)
    it_val = (kv_p2 % (NP // (SEL_THREADS * PER))).cast(dtypes.weakint)
    j0 = it_val * (SEL_THREADS * PER) + tid * PER
    bs, js = [], []
    for u in range(PER):
      pu = j0 + u
      sm_ok = pu < n_p
      sl = pu & sm_mask
      bs.append(in_p.where(sm_ok.where(sv_bits[sl].load(), -1), score(pu)))
      js.append(in_p.where(sv_idx[sl].load(), pu.cast(dtypes.int32)))
  elif use_smem_p2:
    assert sv_idx is not None
    carry = _reg(2, next(slots), dtypes.int32, t)
    p2_sm = (n_smem > 0).where(((n_smem - 1) & sm_mask) // (SEL_THREADS * PER) + 1, 1)
    rng_p2 = UOp.range(p2_sm, next(slots) + 100, AxisType.REDUCE)
    tau_loop, need_loop = tau, need
    it_val = rng_p2
    j0 = it_val * (SEL_THREADS * PER) + tid * PER
    bs, js = [], []
    for u in range(PER):
      pu = j0 + u
      sl = pu & sm_mask
      bs.append((pu < n_smem).where(sv_bits[sl].load(), -1))
      js.append(sv_idx[sl].load())
  else:
    carry = _reg(2, next(slots), dtypes.int32, t)  # (G, E) before this step
    rng_p2 = UOp.range(steps(SEL_THREADS * PER), next(slots) + 100, AxisType.REDUCE)
    tau_loop, need_loop = tau, need
    it_val = rng_p2
    j0 = it_val * (SEL_THREADS * PER) + tid * PER
    bs = [score(j0 + u) for u in range(PER)]
    js = [(j0 + u).cast(dtypes.int32) for u in range(PER)]
  gs, es = [(b > tau_loop).cast(dtypes.int32) for b in bs], [b.eq(tau_loop).cast(dtypes.int32) for b in bs]
  own = (sum(es[1:], es[0]) + sum(gs[1:], gs[0]) * PACK).cast(dtypes.float32)
  incl = own
  for off in (1, 2, 4, 8, 16): incl = incl + (lane >= off).where(_shfl(incl, lane - off), 0.0)
  ws = UOp.placeholder((SEL_WARPS,), dtypes.float32, slot=next(slots), addrspace=AddrSpace.LOCAL)
  # the warp total from lane 31 to every lane, then one store per lane of the same value: a `lane == 31` gate on ws[warp] would be dropped
  # by the index lowering and every lane would race its own prefix in (the emulator's lockstep let lane 31 win, the card would not)
  ws = ws.after(ws[warp].store(_shfl(incl, UOp.const(WARP_SIZE - 1, dtypes.int32))).barrier())
  wsum = [ws[w].load() for w in range(SEL_WARPS)]
  before = sum(((warp > w).where(x, 0.0) for w, x in enumerate(wsum)), UOp.const(0.0, dtypes.float32)) + incl - own
  total = sum(wsum, UOp.const(0.0, dtypes.float32)).cast(dtypes.int32)
  ex = before.cast(dtypes.int32)
  g_run, e_run = carry.after(rng_p2)[0].load() + ex // PACK, carry.after(rng_p2)[1].load() + ex % PACK
  stores = []
  nib = UOp.const(0.0, dtypes.float32)
  for u in range(PER):
    picked = gs[u].eq(1) | (es[u].eq(1) & (e_run < need_loop))
    if valid is None: nib = nib + (picked | (j0 + u >= n_vis)).where(float(1 << u), 0.0)
    else:
      slot = (g_run + e_run.minimum(need_loop)).maximum(0).minimum(n_top - 1)  # always < n_top when picked; the clamp bounds the index
      for i in range(pool):
        col = (slot * pool + i).valid(picked)
        stores += [cells[t, col].store((js[u] * pool + i).cast(dtypes.int32)), valid[t, col].store(UOp.const(True, dtypes.bool))]
    g_run, e_run = g_run + gs[u], e_run + es[u]
  n_words = cast(int, cells.shape[1])
  if valid is None:  # lane l of an 8-lane word group owns bits 4*(l%8)..+3: quads of lanes sum to 16-bit halves (exact in fp32)
    q4 = lane % 4
    half = nib * q4.eq(0).where(1.0, q4.eq(1).where(16.0, q4.eq(2).where(256.0, 4096.0)))
    for off in (1, 2): half = half + _shfl(half, lane ^ off)
    other = _shfl(half, lane ^ 4)
    lo, hi = ((lane % 8) < 4).where(half, other), ((lane % 8) < 4).where(other, half)
    word = lo.cast(dtypes.uint32) | (hi.cast(dtypes.uint32) << 16)
    w = it_val * (SEL_THREADS * PER // 32) + tid // 8
    stores.append(cells[t, w.minimum(n_words - 1)].store(word))  # w < n_words (steps); no gate: codegen's mark_gated asserts on it
  if use_dyn_p2:
    next_kp = kv_p2 + 1
    swept = UOp.group(*stores, carry[0].store(carry.after(rng_p2)[0].load() + total // PACK),
                      carry[1].store(carry.after(rng_p2)[1].load() + total % PACK),
                      kp[0].store(next_kp)).end(rng_p2, next_kp < p2_lim_p)
  else:
    swept = UOp.group(*stores, carry[0].store(carry.after(rng_p2)[0].load() + total // PACK),
                      carry[1].store(carry.after(rng_p2)[1].load() + total % PACK)).end(rng_p2)
  carry = carry.after(swept)
  if valid is None:  # 3'. the words past the sweep: every pool incomplete (or past the cache), all ones
    covered = steps(SEL_THREADS * PER) * (SEL_THREADS * PER // 32)
    ones = []
    for r in range(-(-n_words // SEL_THREADS)):
      w = tid + r * SEL_THREADS
      ones.append(cells.after(swept)[t, w.minimum(n_words - 1).valid((w >= covered) & (w < n_words))].store(UOp.const(0xffffffff, dtypes.uint32)))
    body = UOp.group(swept, *ones).end(lane, warp, t)
    return (body.simplify() if smem else body).sink(arg=KernelInfo(name="qsa_bitmap_nv", opts_to_apply=()))
  # 3. the unused pool slots: row 0, invalid; then the incomplete tail (the same values from every thread)
  need_tail = rp2.after(swept)[1].load() if use_dyn_p2 else need
  npicked = carry[0].load() + carry[1].load().minimum(need_tail)
  rest = []
  for r in range(-(-n_top // SEL_THREADS)):
    s = tid + r * SEL_THREADS
    for i in range(pool):
      col = (s.minimum(n_top - 1) * pool + i).valid((s < n_top) & (s >= npicked))
      rest += [cells[t, col].store(0), valid[t, col].store(UOp.const(False, dtypes.bool))]
  for i in range(pool - 1):
    cell = n_vis * pool + i
    ok = cell <= qpos
    rest += [cells[t, n_top * pool + i].store(ok.where(cell, 0).cast(dtypes.int32)), valid[t, n_top * pool + i].store(ok)]
  body = UOp.group(*rest).end(lane, warp, t)
  return (body.simplify() if smem else body).sink(arg=KernelInfo(name="qsa_pick_nv", opts_to_apply=()))

def qsa_select(q:Tensor, k_pool:Tensor, start_pos:int|UOp, pool:int, n_top:int, compact:bool=False) -> tuple[Tensor, Tensor]:
  """q (T, H, Dk) fp32 indexer queries (normed, roped), k_pool (NP*pool, Dk) the pooled-key cache after this step's store (compact,
  Q4.8c: (NP, Dk)). Returns update_and_gather's (cells (T, n_top*pool + pool-1) int32, valid bool)."""
  T, H, Dk = cast(tuple[int, int, int], q.shape)
  # the score row padded to whole compaction steps: every pool index either kernel forms is below the width by vmin/vmax alone, so
  # CHECK_OOB never needs z3 for the symbolic loop counts (the loads/stores past the visible pools are gated off)
  NP = cast(int, k_pool.shape[0]) // (1 if compact else pool)
  NPpad = -(-NP // (SEL_THREADS * PER)) * SEL_THREADS * PER
  dev = q.device
  binds = [Tensor(u) for u in dict.fromkeys(u for u in start_pos.toposort() if u.is_bound_var)] if isinstance(start_pos, UOp) else []
  sp = _unbind(start_pos)
  bits = Tensor.custom_kernel(Tensor.empty(T, NPpad, dtype=dtypes.int32, device=dev), q.float().reshape(T * H * Dk), k_pool, *binds,
                              fxn=functools.partial(_qsa_score_kernel, start_pos=sp, T=T, H=H, pool=pool, compact=compact,
                                                    stage=bool(NV_QSA_SCORE_STAGE.value)))[0]
  S = n_top * pool + pool - 1
  cells, valid = Tensor.custom_kernel(Tensor.empty(T, S, dtype=dtypes.int32, device=dev), Tensor.empty(T, S, dtype=dtypes.bool, device=dev),
                                      bits, *binds, fxn=functools.partial(_qsa_pick_kernel, start_pos=sp, pool=pool, n_top=n_top,
                                                                          smem=bool(NV_QSA_PICK_SMEM.value)))[:2]
  return cells, valid

NV_QSA_PREFILL_SELECT = ContextVar("NV_QSA_PREFILL_SELECT", 1)  # Q4.6b: 0 = update_and_bitmap's generic select graph (read in qsa.py)
SCORE_TILE = 8                                                   # Q4.6b: prefill queries per qsa_score_nv block (16 KB of shared q)

def qsa_bitmap_ok(n_keys:int, pool:int) -> bool: return (n_keys // (32 * pool)) % (SEL_THREADS * PER // 32) == 0

def qsa_bitmap(q:Tensor, k_pool:Tensor, start_pos:int|UOp, pool:int, n_top:int, n_keys:int, compact:bool=False) -> Tensor:
  """Q4.6b: update_and_bitmap's (T, n_keys/(32*pool)) uint32 from two NV kernels for a prefill chunk (T concrete or a bound Variable):
  qsa_score_nv over token tiles of SCORE_TILE queries and the visible pools only, then qsa_bitmap_nv (qsa_pick_nv's exact select per row,
  bitmap out). q (T, H, Dk) fp32 normed + roped, k_pool (NP*pool, Dk) after this chunk's store (compact, Q4.8c: (NP, Dk))."""
  assert qsa_bitmap_ok(n_keys, pool)
  T, Tm = q.shape[0], q.max_shape[0]
  H, Dk = cast(tuple[int, int], q.shape[1:])
  NP = cast(int, k_pool.shape[0]) // (1 if compact else pool)
  NPpad = -(-NP // (SEL_THREADS * PER)) * SEL_THREADS * PER
  Tp = -(-Tm // SCORE_TILE) * SCORE_TILE
  dev = q.device
  sym = [u for u in (start_pos, T) if isinstance(u, UOp)]
  binds = [Tensor(u) for u in dict.fromkeys(v for x in sym for v in x.toposort() if v.is_bound_var)]
  sp, rows = _unbind(start_pos), _unbind(T)
  end = sp + rows
  tiles = (rows + SCORE_TILE - 1) // SCORE_TILE
  qp = (q.pad_to(q.max_shape) if isinstance(T, UOp) else q).float().pad(((0, Tp - Tm), None, None)).reshape(Tp * H * Dk)
  bits = Tensor.custom_kernel(Tensor.empty(Tp, NPpad, dtype=dtypes.int32, device=dev), qp, k_pool, *binds,
                              fxn=functools.partial(_qsa_score_kernel, start_pos=sp, T=SCORE_TILE, H=H, pool=pool, tiles=tiles, end=end,
                                                    compact=compact, stage=bool(NV_QSA_SCORE_STAGE.value)))[0]
  words = Tensor.custom_kernel(Tensor.empty(Tm, n_keys // (32 * pool), dtype=dtypes.uint32, device=dev), bits, *binds,
                               fxn=functools.partial(_qsa_bitmap_kernel, start_pos=sp, pool=pool, n_top=n_top, rows=rows, end=end,
                                                     smem=bool(NV_QSA_PICK_SMEM.value)))[0]
  return words[:T] if isinstance(T, UOp) else words
# ******** Q4.6a: attention over the gathered rows of a decode / VERIFY step ********
# The generic gather form (model.py HCTransformerBlock._sparse_attention) ran 8 kernels per attention layer (k/v scale gathers, k/v
# gather + dequant, scores, max, sum, weighted V with the gate) and a q8_quantize for attn_output: ~0.4 ms per layer on the card
# (round 5 profile). qsa_attn_nv reads the selected cache rows in place (cells/valid from qsa_pick_nv) as split-KV partials in
# attn_finish_nv's layout, so the merge, the output gate and attn_output's q8 are attn_finish_nv's one launch (model.py registers the
# merge as the dense decode path does): 2 launches per layer.
NV_QSA_ATTN = ContextVar("NV_QSA_ATTN", 1)   # 0 = the generic gathered attention (A/B); read in model.py
NV_QSA_ATTN_KEYS = ContextVar("NV_QSA_ATTN_KEYS", 64)  # gathered rows per warp (one partial slot each); card knob, a multiple of 4
ATTN_WARPS, ATTN_GROUP = 4, 4  # warps per block (each its own slot), rows per loop step (one softmax rescale per step)

@functools.cache
def _qsa_attn_kernel(out:UOp, stats:UOp, q:UOp, cache_kv:UOp, scale:UOp, cells:UOp, valid:UOp, *, keys:int) -> UOp:
  """out (B, H*T, slots, D) / stats (B, H*T, slots, 2) fp32 = per (kv head, token, slot) one warp's flash partial (acc, max, sum) over
  gathered rows slot*keys .. slot*keys+keys-1 of cells[t] (the rows valid[t] marks; rows past S or unmarked weigh 0) for the G query heads
  of that kv head, rows head*T + t (nv_attn._decode_mma_kernel's layout, what attn_finish_nv merges). nv_attn._decode_partial_kernel's
  arithmetic (q / sqrt(D), exp2 with log2 e, one rescale per ATTN_GROUP rows) with a finite "no row yet" max (a slot of only invalid
  rows keeps max SENTINEL, sum 0, acc 0 -- weight exactly 0 in the merge). q (B, H, T, D) fp32; the cache as stored (nv_attn.kv_value).
  Lane = the AxisType.WARP range (threadIdx.x, unsplit: the shuffles pair hardware lanes), warps the LOCAL range."""
  from tinygrad.llm.kernels.nv_attn import kv_value, LOG2E, SENTINEL, _reg as _freg
  from tinygrad.llm.kernels.nv import warp_reduce
  _, B, H_KV, N, _ = cast(tuple[int, int, int, int, int], cache_kv.shape)
  _, H, T, D = cast(tuple[int, int, int, int], q.shape)
  S, slots = cast(int, cells.shape[1]), cast(int, out.shape[2])
  G, PER = H // H_KV, D // WARP_SIZE
  assert keys % ATTN_GROUP == 0 and slots % ATTN_WARPS == 0 and slots * keys >= S and PER * WARP_SIZE == D
  bht, blk = UOp.range(B * H_KV * T, 0, AxisType.GLOBAL), UOp.range(slots // ATTN_WARPS, 1, AxisType.GLOBAL)
  warp, lane = UOp.range(ATTN_WARPS, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  b, kv_head, t = bht // (H_KV * T), (bht // T) % H_KV, bht % T
  slot = blk * ATTN_WARPS + warp
  dims = tuple(lane * PER + j for j in range(PER))
  q_heads = tuple(kv_head * G + g for g in range(G))
  qs = tuple(tuple(q[b, qh, t, d].load().float() * (1 / math.sqrt(D)) for d in dims) for qh in q_heads)
  acc, row_max, row_sum = _freg((G, PER), 0, 0, blk, warp), _freg((G,), 1, SENTINEL, blk, warp), _freg((G,), 2, 0, blk, warp)
  step = UOp.range(keys // ATTN_GROUP, 100, AxisType.REDUCE)
  ss = tuple(slot * keys + step * ATTN_GROUP + i for i in range(ATTN_GROUP))
  # no gated loads: a slot past S reads slot S-1, an unmarked row (qsa_pick_nv: row 0) is read and weighs exactly 0 (the cache is finite)
  oks = tuple((s < S) & valid[t, s.minimum(S - 1)].load() for s in ss)
  rows = tuple(cells[t, s.minimum(S - 1)].load().maximum(0).minimum(N - 1) for s in ss)  # clamped: a provable bound
  kvals, vvals = (tuple(tuple(kv_value(cache_kv, scale, kv, b, kv_head, r, d) for d in dims) for r in rows) for kv in range(2))
  updates:list[UOp] = []
  for g in range(G):
    scores = tuple(warp_reduce(sum((qv * k for qv, k in zip(qs[g], kk)), UOp.const(0, dtypes.float)), full_wave=True) for kk in kvals)
    prev_acc, prev_max, prev_sum = acc.after(step)[g], row_max.after(step)[g], row_sum.after(step)[g]
    new_max = functools.reduce(lambda a, vs: a.maximum(vs[0].where(vs[1], UOp.const(-math.inf, dtypes.float))), zip(oks, scores), prev_max)
    alpha = ((prev_max - new_max) * LOG2E).exp2()
    betas = tuple(ok.where(((sc - new_max) * LOG2E).exp2(), UOp.const(0, dtypes.float)) for ok, sc in zip(oks, scores))
    updates += [acc[g].store(prev_acc * alpha + sum((UOp.stack(*v) * be for v, be in zip(vvals, betas)), acc[g].const_like(0))),
                row_sum[g].store(prev_sum * alpha + sum(betas, UOp.const(0, dtypes.float))), row_max[g].store(new_max)]
  update = UOp.group(*updates).end(step)
  acc, row_max, row_sum = acc.after(update), row_max.after(update), row_sum.after(update)
  # stats: every lane stores the same bits (the butterfly ends equal in all lanes), so no lane gate (it would be dropped, see qsa_pick_nv)
  stores = [out[b, qh * T + t, slot, d].store(acc[g, j]) for g, qh in enumerate(q_heads) for j, d in enumerate(dims)] + \
    [stats[b, qh * T + t, slot, i].store(x[g]) for g, qh in enumerate(q_heads) for i, x in enumerate((row_max, row_sum))]
  return UOp.group(*stores).end(lane, warp, blk, bht).sink(arg=KernelInfo(name="qsa_attn_nv", opts_to_apply=()))

def qsa_attn_partials(q:Tensor, cache_kv:Tensor, cache_kv_scale:Tensor, cells:Tensor, valid:Tensor) -> tuple[Tensor, Tensor, int]:
  """q (B, H, T, D) fp32, the cache after this step's store, cells/valid (T, S) from qsa_select -> (partial, stats, valid_len): the
  partials and the valid length nv_attn._merge_partials / attn_finish_nv read (every slot live)"""
  from tinygrad.llm.kernels.nv_attn import BLOCK_N
  B, H, _, D = cast(tuple[int, int, int, int], q.shape)
  T, S = cast(tuple[int, int], cells.shape)
  keys = max(NV_QSA_ATTN_KEYS.value // ATTN_GROUP, 1) * ATTN_GROUP
  slots = -(-S // (keys * ATTN_WARPS)) * ATTN_WARPS
  partial = Tensor.empty(B, H * T, slots, D, dtype=dtypes.float32, device=q.device)
  stats = Tensor.empty(B, H * T, slots, 2, dtype=dtypes.float32, device=q.device)
  partial, stats = Tensor.custom_kernel(partial, stats, q, cache_kv, cache_kv_scale, cells, valid,
                                        fxn=functools.partial(_qsa_attn_kernel, keys=keys))[:2]
  return partial, stats, slots * BLOCK_N

# ******** Q4.6a: the indexer's decode-step glue as one kernel ********
# qsa.py's _write_and_query ran 5 generic launches per attention layer after the two projections (q norm sums, the pool window mean, q
# norm + rope, k norm sums, k norm + rope + the k_pool store). qsa_prep_nv is all of it: one block per token, one warp per indexer head.
# NV_QSA_PROJ: the two BF16 projections (generic fp32 reduces, ~57 us each on the card) become ONE fp16 gemv over the concatenated
# [q_proj; k_proj] fp16 weight, reading the fp16 copy of x the attention mixer kernel already wrote (nv_hc fp16_copy) -- prefill's
# precision (nv_wmma_f16 on the same fp16 weights) -- and qsa_prep_nv stores the raw keys itself.
NV_QSA_PREP = ContextVar("NV_QSA_PREP", 1)  # 0 = the generic graph (A/B); read in qsa.py's _write_and_query
NV_QSA_PROJ = ContextVar("NV_QSA_PROJ", 1)  # 0 = the BF16 projections as generic reduces (A/B); read in qsa.py and model.py

def qsa_prep_ok(head_dim:int, rope_half:int) -> bool:
  """lane l owns dims l, l+32, ...: a rope pair (i, i+rope_half) sits in one lane when rope_half is whole lane strides"""
  return head_dim % WARP_SIZE == 0 and 0 < rope_half and rope_half % WARP_SIZE == 0 and 2 * rope_half <= head_dim

@functools.cache
def _qsa_prep_kernel(q_out:UOp, k_pool:UOp, k_raw:UOp, proj:UOp, q_norm:UOp, k_norm:UOp, inv_freq:UOp, *bound:UOp, start_pos:int|UOp,
                     rope_delta:int|UOp, pool:int, eps_q:float, eps_k:float, store_k:bool, compact:bool=False) -> UOp:
  """q_out (T, H, Dk) fp32 = rope(rmsnorm(q) * q_norm) at position start_pos+t+rope_delta; k_pool row start_pos+t <-
  rope(rmsnorm(mean(k_raw rows start_pos+t .. +pool-1)) * k_norm) at position start_pos+t-(pool-1)+rope_delta: qsa.py's _write_and_query
  after the k_raw store, op for op (nn.RMSNorm's x * (mean(x^2) + eps).rsqrt() * weight, _rope's float(pos) * inv_freq, x1*cos - x2*sin /
  x2*cos + x1*sin; the window mean summed in row order from 0) except the RMS sum of squares (lane partials + butterfly).
  proj (T, H*Dk) = q_proj's output; store_k: proj (T, H*Dk + Dk) = [q | k] and this kernel stores the run's raw keys (k_raw row
  start_pos+pool-1+t), its window reading this run's rows from proj (another block writes them) and the older rows from k_raw.
  Block = token, warp = head; every warp also computes the token's pooled key and raw key, whose stores do not depend on the warp (issued
  from warp 0 by the lowering, attn_prep_nv's idiom). Lane = the AxisType.WARP range (unsplit: the butterfly pairs hardware lanes).
  Q4.8c compact: k_raw is a ring (cell c at row c % rows, rows a power of two), k_pool row j = pool j, stored only by a token ending it."""
  from tinygrad.llm.kernels.nv_attn_prep import _butterfly
  T, H, Dk = cast(tuple[int, int, int], q_out.shape)
  rows, raw_rows, R, PER = cast(int, k_pool.shape[0]), cast(int, k_raw.shape[0]), cast(int, inv_freq.shape[0]), Dk // WARP_SIZE
  t = UOp.range(T, 0, AxisType.GLOBAL)
  warp, lane = UOp.range(H, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  dims = [lane + WARP_SIZE * j for j in range(PER)]
  def rms_norm(xs:list[UOp], weight:UOp, eps:float) -> list[UOp]:
    ss = _butterfly(sum((x * x for x in xs), UOp.const(0, dtypes.float32)), lane, (16, 8, 4, 2, 1))
    inv = ((ss * (1 / Dk)) + eps).sqrt().reciprocal()
    return [x * inv * weight[d].load() for x, d in zip(xs, dims)]
  def rope(xs:list[UOp], p:UOp) -> list[UOp]:
    pf, out = p.cast(dtypes.int32).cast(dtypes.float32), list(xs)
    for j in range(R // WARP_SIZE):  # x1 = dims j < R/32 strides, x2 = their partners R/32 strides on, the rest pass through
      ang = pf * inv_freq[lane + WARP_SIZE * j].load()
      cos, sin, jj = ang.cos(), ang.sin(), j + R // WARP_SIZE
      out[j], out[jj] = xs[j] * cos - xs[jj] * sin, xs[jj] * cos + xs[j] * sin
    return out
  q = rope(rms_norm([proj[t, warp * Dk + d].load().float() for d in dims], q_norm, eps_q), start_pos + t + rope_delta)
  base = start_pos + t
  def raw(k:int, d:UOp) -> UOp:  # window row start_pos+t+k = run token t+k-(pool-1)'s raw key when that is >= 0
    old = k_raw[(base + k + (raw_rows - (pool - 1))) % raw_rows if compact else (base + k).minimum(raw_rows - 1), d].load().float()
    if not store_k: return old
    tp = t + (k - (pool - 1))
    return (tp >= 0).where(proj[tp.maximum(0).minimum(T - 1), H * Dk + d].load().float(), old)
  win = [sum((raw(k, d) for k in range(pool)), UOp.const(0, dtypes.float32)) * (1 / pool) for d in dims]
  k = rope(rms_norm(win, k_norm, eps_k), base - (pool - 1) + rope_delta)
  stores = [q_out[t, warp, d].store(x) for x, d in zip(q, dims)] + \
    [k_pool[(base // pool).minimum(rows - 1).valid(((base + 1) % pool).eq(0)) if compact else base.minimum(rows - 1), d].store(x.cast(k_pool.dtype))
     for x, d in zip(k, dims)]
  if store_k:
    row = base % raw_rows if compact else (base + pool - 1).minimum(raw_rows - 1)
    stores += [k_raw[row, d].store(proj[t, H * Dk + d].load().cast(k_raw.dtype)) for d in dims]
  return UOp.group(*stores).end(lane, warp, t).sink(arg=KernelInfo(name="qsa_prep_nv", opts_to_apply=()))

def qsa_prep(proj:Tensor, k_raw:Tensor, k_pool:Tensor, q_norm:Tensor, k_norm:Tensor, inv_freq:Tensor, start_pos:int|UOp, rope_delta:int|UOp,
             n_heads:int, pool:int, eps:tuple[float, float], store_k:bool=False, compact:bool=False) -> tuple[Tensor, Tensor]:
  """proj (T, H*Dk) = q_proj's output and k_raw after this step's raw-key store, or (store_k) proj (T, H*Dk + Dk) = [q | k] and k_raw
  before it; q_norm/k_norm/inv_freq fp32 load-time copies (QSAIndexer.prepare_nv) -> (q (T, H, Dk) fp32, k_pool after the in-place
  store); with store_k the k_raw store rides in the same launch (k_raw is an output: the next step's reads see it)"""
  T, Dk = cast(int, proj.shape[0]), cast(int, k_pool.shape[1])
  q_out = Tensor.empty(T, n_heads, Dk, dtype=dtypes.float32, device=proj.device)
  binds = [Tensor(u) for u in dict.fromkeys(u for x in (start_pos, rope_delta) if isinstance(x, UOp) for u in x.toposort() if u.is_bound_var)]
  fxn = functools.partial(_qsa_prep_kernel, start_pos=_unbind(start_pos), rope_delta=_unbind(rope_delta), pool=pool, eps_q=eps[0], eps_k=eps[1],
                          store_k=store_k, compact=compact)
  q, kp = Tensor.custom_kernel(q_out, k_pool, k_raw, proj, q_norm, k_norm, inv_freq, *binds, fxn=fxn)[:2]
  return q, kp

def qsa_proj(x16:Tensor, weight:Tensor) -> Tensor:
  """(T, H*Dk + Dk) fp32 = x16 (B=1, T, dim) fp16 @ weight.T, weight the (H*Dk + Dk, dim) fp16 [q_proj; k_proj] (QSAIndexer.prepare_nv):
  nv_dense's f16 gemv kernel, nv_f16_gemv's numerics with an fp32 output"""
  from tinygrad.llm.kernels.nv_dense import _nv_f16_gemv_kernel, _gemv_tile
  tokens, (out_f, in_f) = cast(int, x16.shape[0]) * cast(int, x16.shape[1]), cast(tuple[int, int], weight.shape)
  out = Tensor.empty(tokens, out_f, dtype=dtypes.float32, device=x16.device)
  fxn = functools.partial(_nv_f16_gemv_kernel, in_features=in_f, out_features=out_f, tokens=tokens, **_gemv_tile(tokens, out_f))
  return Tensor.custom_kernel(out, weight.reshape(-1), x16.reshape(tokens, in_f), fxn=fxn)[0]
