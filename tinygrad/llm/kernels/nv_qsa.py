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
def _qsa_score_kernel(bits:UOp, q:UOp, k_pool:UOp, *bound:UOp, start_pos:int|UOp, T:int, H:int, pool:int, tiles:int|UOp=0,
                      end:int|UOp|None=None) -> UOp:
  """bits (T, NPpad) int32 out: the fp32 bit pattern of pool j's score for query t, j < (start_pos+T)//pool (the rest untouched);
  q (T*H*Dk,) fp32 = the indexer queries after norm + rope; k_pool (NP*pool, Dk): pool j's key in row j*pool+pool-1.
  Q4.6b (prefill): `tiles` > 0 = a second grid axis of token tiles of T queries each (bits row tile*T + t, q offset tile*T*H*Dk) and
  `end` the chunk's end (start_pos + its live tokens) in place of start_pos + T"""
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
    stores.append(bits[t + tile * T if tiled else t, j.valid(j < n)].store((s * (1.0 / math.sqrt(Dk))).bitcast(dtypes.int32)))
  sink = UOp.group(*stores).end(tid, blk, tile) if tiled else UOp.group(*stores).end(tid, blk)
  return sink.sink(arg=KernelInfo(name="qsa_score_nv", opts_to_apply=()))

@functools.cache
def _qsa_pick_kernel(cells:UOp, valid:UOp, bits:UOp, *bound:UOp, start_pos:int|UOp, pool:int, n_top:int) -> UOp:
  """cells (T, n_top*pool + pool-1) int32 / valid (same) bool out: update_and_gather's table from qsa_score_nv's bits (T, NPpad)"""
  return _qsa_pick(cells, valid, bits, start_pos, pool, n_top)

@functools.cache
def _qsa_bitmap_kernel(words:UOp, bits:UOp, *bound:UOp, start_pos:int|UOp, pool:int, n_top:int, rows:int|UOp, end:int|UOp) -> UOp:
  """Q4.6b: words (Tm, n_words) uint32 out: update_and_bitmap's table (bit j%32 of word j//32 = pool j picked or j >= n_vis) for the
  first `rows` query rows (the chunk's live tokens), from qsa_score_nv's bits; `end` = start_pos + rows"""
  return _qsa_pick(words, None, bits, start_pos, pool, n_top, rows, end)

def _qsa_pick(cells:UOp, valid:UOp|None, bits:UOp, start_pos:int|UOp, pool:int, n_top:int, rows:int|UOp|None=None,
              end:int|UOp|None=None) -> UOp:
  """the pick kernel's body. valid None (Q4.6b): `cells` is the prefill bitmap (Tm, n_words) uint32: the ordered sweep's 4 pools per
  thread become a nibble, 8 lanes one word (two 16-bit quads summed by xor shuffles in fp32: exact, then the other quad's half from lane
  ^ 4; all 8 lanes store the same word: no lane gate), and the words past the sweep are all ones (incomplete pools)"""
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
  nib = UOp.const(0.0, dtypes.float32)
  for u in range(PER):
    picked = gs[u].eq(1) | (es[u].eq(1) & (e_run < need))
    if valid is None: nib = nib + (picked | (j0 + u >= n_vis)).where(float(1 << u), 0.0)
    else:
      slot = (g_run + e_run.minimum(need)).maximum(0).minimum(n_top - 1)  # always < n_top when picked; the clamp bounds the index
      for i in range(pool):
        col = (slot * pool + i).valid(picked)
        stores += [cells[t, col].store(((j0 + u) * pool + i).cast(dtypes.int32)), valid[t, col].store(UOp.const(True, dtypes.bool))]
    g_run, e_run = g_run + gs[u], e_run + es[u]
  n_words = cast(int, cells.shape[1])
  if valid is None:  # lane l of an 8-lane word group owns bits 4*(l%8)..+3: quads of lanes sum to 16-bit halves (exact in fp32)
    q4 = lane % 4
    half = nib * q4.eq(0).where(1.0, q4.eq(1).where(16.0, q4.eq(2).where(256.0, 4096.0)))
    for off in (1, 2): half = half + _shfl(half, lane ^ off)
    other = _shfl(half, lane ^ 4)
    lo, hi = ((lane % 8) < 4).where(half, other), ((lane % 8) < 4).where(other, half)
    word = lo.cast(dtypes.uint32) | (hi.cast(dtypes.uint32) << 16)
    w = it * (SEL_THREADS * PER // 32) + tid // 8
    stores.append(cells[t, w.minimum(n_words - 1)].store(word))  # w < n_words (steps); no gate: codegen's mark_gated asserts on it
  swept = UOp.group(*stores, carry[0].store(carry.after(it)[0].load() + total // PACK),
                    carry[1].store(carry.after(it)[1].load() + total % PACK)).end(it)
  carry = carry.after(swept)
  if valid is None:  # 3'. the words past the sweep: every pool incomplete (or past the cache), all ones
    covered = steps(SEL_THREADS * PER) * (SEL_THREADS * PER // 32)
    ones = []
    for r in range(-(-n_words // SEL_THREADS)):
      w = tid + r * SEL_THREADS
      ones.append(cells.after(swept)[t, w.minimum(n_words - 1).valid((w >= covered) & (w < n_words))].store(UOp.const(0xffffffff, dtypes.uint32)))
    return UOp.group(swept, *ones).end(lane, warp, t).sink(arg=KernelInfo(name="qsa_bitmap_nv", opts_to_apply=()))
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

NV_QSA_PREFILL_SELECT = ContextVar("NV_QSA_PREFILL_SELECT", 1)  # Q4.6b: 0 = update_and_bitmap's generic select graph (read in qsa.py)
SCORE_TILE = 8                                                   # Q4.6b: prefill queries per qsa_score_nv block (16 KB of shared q)

def qsa_bitmap_ok(n_keys:int, pool:int) -> bool: return (n_keys // (32 * pool)) % (SEL_THREADS * PER // 32) == 0

def qsa_bitmap(q:Tensor, k_pool:Tensor, start_pos:int|UOp, pool:int, n_top:int, n_keys:int) -> Tensor:
  """Q4.6b: update_and_bitmap's (T, n_keys/(32*pool)) uint32 from two NV kernels for a prefill chunk (T concrete or a bound Variable):
  qsa_score_nv over token tiles of SCORE_TILE queries and the visible pools only, then qsa_bitmap_nv (qsa_pick_nv's exact select per row,
  bitmap out). q (T, H, Dk) fp32 normed + roped, k_pool (NP*pool, Dk) after this chunk's store."""
  assert qsa_bitmap_ok(n_keys, pool)
  T, Tm = q.shape[0], cast(int, q.max_shape[0])
  H, Dk = cast(tuple[int, int], q.shape[1:])
  NP = cast(int, k_pool.shape[0]) // pool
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
                              fxn=functools.partial(_qsa_score_kernel, start_pos=sp, T=SCORE_TILE, H=H, pool=pool, tiles=tiles, end=end))[0]
  words = Tensor.custom_kernel(Tensor.empty(Tm, n_keys // (32 * pool), dtype=dtypes.uint32, device=dev), bits, *binds,
                               fxn=functools.partial(_qsa_bitmap_kernel, start_pos=sp, pool=pool, n_top=n_top, rows=rows, end=end))[0]
  return words[:T] if isinstance(T, UOp) else words
