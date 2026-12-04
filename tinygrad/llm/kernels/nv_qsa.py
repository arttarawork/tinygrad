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
from tinygrad.uop.ops import AxisType, KernelInfo
from tinygrad.llm.kernels.amd import _unbind
from tinygrad.llm.kernels.nv_attn import _shfl, WARP_SIZE
from tinygrad.llm.kernels.nv_quant import nv_quant_supported

NV_QSA_SELECT = ContextVar("NV_QSA_SELECT", 1)  # 0 = the generic select graph (A/B); read in qsa.py at trace time
SCORE_THREADS = 128                             # qsa_score_nv: pools per block
SEL_WARPS = 16                                  # qsa_pick_nv: 512 threads per query row
SEL_THREADS = SEL_WARPS * WARP_SIZE
PER = 4                                         # qsa_pick_nv's compaction: consecutive pools per thread per step
PACK = 4096                                     # e + PACK*g per thread / warp / step: both < SEL_THREADS*PER = 2048 < PACK

def nv_qsa_select_ok(device:str|tuple[str, ...]|None) -> bool: return bool(NV_QSA_SELECT.value) and nv_quant_supported(device)

def _reg(n:int, slot:int, dtype, dep:UOp) -> UOp:
  ret = UOp.placeholder((n,), dtype, slot=slot, addrspace=AddrSpace.REG)
  return ret.after(ret.after(dep).store(ret.const_like(0)))

@functools.cache
def _qsa_score_kernel(bits:UOp, q:UOp, k_pool:UOp, *bound:UOp, start_pos:int|UOp, T:int, H:int, pool:int) -> UOp:
  """bits (T, NPpad) int32 out: the fp32 bit pattern of pool j's score for query t, j < (start_pos+T)//pool (the rest untouched);
  q (T*H*Dk,) fp32 = the indexer queries after norm + rope; k_pool (NP*pool, Dk): pool j's key in row j*pool+pool-1"""
  Dk = cast(int, k_pool.shape[1])
  n = (start_pos + T) // pool  # complete pools at the chunk's end
  blocks = (n + SCORE_THREADS - 1) // SCORE_THREADS
  blk = UOp.range(blocks if isinstance(blocks, int) else blocks.maximum(1), 0, AxisType.GLOBAL)  # never a 0-block launch
  tid = UOp.range(SCORE_THREADS, 1, AxisType.LOCAL)
  nq = T * H * Dk
  qs = UOp.placeholder((nq,), dtypes.float32, slot=0, addrspace=AddrSpace.LOCAL)
  fills = []
  for r in range(-(-nq // SCORE_THREADS)):
    i = tid + r * SCORE_THREADS
    fills.append(qs[i].store(q[i].load()) if nq % SCORE_THREADS == 0 else qs[i.valid(i < nq)].store(q[i.valid(i < nq)].load()))
  qs = qs.after(UOp.group(*fills).barrier())
  j = blk * SCORE_THREADS + tid
  row = (j * pool + (pool - 1)).valid(j < n)  # the last block's threads past n load nothing and store nothing
  acc = _reg(T * H, 1, dtypes.float32, blk)
  d = UOp.range(Dk, 100, AxisType.REDUCE)
  k = k_pool[row, d].load().float()
  acc = acc.after(UOp.group(*(acc[th].store(acc.after(d)[th].load() + qs[th * Dk + d].load() * k) for th in range(T * H))).end(d))
  stores = []
  for t in range(T):
    s = UOp.const(0.0, dtypes.float32)
    for h in range(H):
      x = acc[t * H + h].load()
      s = s + (x > 0).where(x, 0.0)
    stores.append(bits[t, j.valid(j < n)].store((s * (1.0 / math.sqrt(Dk))).bitcast(dtypes.int32)))
  return UOp.group(*stores).end(tid, blk).sink(arg=KernelInfo(name="qsa_score_nv", opts_to_apply=()))

@functools.cache
def _qsa_pick_kernel(cells:UOp, valid:UOp, bits:UOp, *bound:UOp, start_pos:int|UOp, pool:int, n_top:int) -> UOp:
  """cells (T, n_top*pool + pool-1) int32 / valid (same) bool out: update_and_gather's table from qsa_score_nv's bits (T, NPpad)"""
  T = cast(int, cells.shape[0])
  t = UOp.range(T, 0, AxisType.GLOBAL)
  warp, lane = UOp.range(SEL_WARPS, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = warp * WARP_SIZE + lane
  qpos = start_pos + t
  n_vis, n_max = (qpos + 1) // pool, (start_pos + T) // pool
  slots = iter(range(2, 1000))
  def steps(width:int) -> int|UOp:  # >= 1: a loop that never runs would skip the loop-invariant values the linearizer put in its body
    n = (n_max + width - 1) // width
    return max(n, 1) if isinstance(n, int) else n.maximum(1)
  def score(j:UOp) -> UOp:  # invisible pools: -1, below every candidate (>= 1) and every tau (>= 0)
    ok = j < n_vis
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
  # 1. tau = the largest v with #(score >= v) >= n_top (0 if none), bits 30..1 two at a time, then bit 0
  v = UOp.const(0, dtypes.int32)
  for lo in range(29, 0, -2):
    tot = count_ge([v + (i << lo) for i in (1, 2, 3)])
    v = v + sum(((x >= n_top).cast(dtypes.int32) for x in tot), UOp.const(0, dtypes.int32)) * (1 << lo)
  c1, c2 = count_ge([v + 1, v + 2])  # v + 2 cannot overflow: bit 0 of v is clear and finite scores stay below 0x7f800000
  up = c1 >= n_top
  tau, G = v + up.cast(dtypes.int32), up.where(c2, c1).cast(dtypes.int32)
  need = n_top - G  # ties to take, >= 1
  # 2. the ordered sweep: thread tid owns pools j0..j0+PER-1 of each 2048-pool step
  carry = _reg(2, next(slots), dtypes.int32, t)  # (G, E) before this step
  it = UOp.range(steps(SEL_THREADS * PER), next(slots) + 100, AxisType.REDUCE)
  j0 = it * (SEL_THREADS * PER) + tid * PER
  bs = [score(j0 + u) for u in range(PER)]
  gs, es = [(b > tau).cast(dtypes.int32) for b in bs], [b.eq(tau).cast(dtypes.int32) for b in bs]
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
  g_run, e_run = carry.after(it)[0].load() + ex // PACK, carry.after(it)[1].load() + ex % PACK
  stores = []
  for u in range(PER):
    picked = gs[u].eq(1) | (es[u].eq(1) & (e_run < need))
    slot = (g_run + e_run.minimum(need)).maximum(0).minimum(n_top - 1)  # always < n_top when picked; the clamp bounds the index
    for i in range(pool):
      col = (slot * pool + i).valid(picked)
      stores += [cells[t, col].store(((j0 + u) * pool + i).cast(dtypes.int32)), valid[t, col].store(UOp.const(True, dtypes.bool))]
    g_run, e_run = g_run + gs[u], e_run + es[u]
  carry = carry.after(UOp.group(*stores, carry[0].store(carry.after(it)[0].load() + total // PACK),
                                carry[1].store(carry.after(it)[1].load() + total % PACK)).end(it))
  # 3. the unused pool slots: row 0, invalid; then the incomplete tail (the same values from every thread)
  npicked = carry[0].load() + carry[1].load().minimum(need)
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
  return UOp.group(*rest).end(lane, warp, t).sink(arg=KernelInfo(name="qsa_pick_nv", opts_to_apply=()))

def qsa_select(q:Tensor, k_pool:Tensor, start_pos:int|UOp, pool:int, n_top:int) -> tuple[Tensor, Tensor]:
  """q (T, H, Dk) fp32 indexer queries (normed, roped), k_pool (NP*pool, Dk) the pooled-key cache after this step's store. Returns
  update_and_gather's (cells (T, n_top*pool + pool-1) int32, valid bool)."""
  T, H, Dk = cast(tuple[int, int, int], q.shape)
  # the score row padded to whole compaction steps: every pool index either kernel forms is below the width by vmin/vmax alone, so
  # CHECK_OOB never needs z3 for the symbolic loop counts (the loads/stores past the visible pools are gated off)
  NP = cast(int, k_pool.shape[0]) // pool
  NPpad = -(-NP // (SEL_THREADS * PER)) * SEL_THREADS * PER
  dev = q.device
  binds = [Tensor(u) for u in dict.fromkeys(u for u in start_pos.toposort() if u.is_bound_var)] if isinstance(start_pos, UOp) else []
  sp = _unbind(start_pos)
  bits = Tensor.custom_kernel(Tensor.empty(T, NPpad, dtype=dtypes.int32, device=dev), q.float().reshape(T * H * Dk), k_pool, *binds,
                              fxn=functools.partial(_qsa_score_kernel, start_pos=sp, T=T, H=H, pool=pool))[0]
  S = n_top * pool + pool - 1
  cells, valid = Tensor.custom_kernel(Tensor.empty(T, S, dtype=dtypes.int32, device=dev), Tensor.empty(T, S, dtype=dtypes.bool, device=dev),
                                      bits, *binds, fxn=functools.partial(_qsa_pick_kernel, start_pos=sp, pool=pool, n_top=n_top))[:2]
  return cells, valid
