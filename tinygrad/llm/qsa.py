"""Qwen Sparse Attention (QSA) selection for qwen4exp attention blocks (Q4.1b).

Source of truth: llama.cpp src/models/qwen4exp.cpp build_qsa_sel (:821-956) + src/llama-memory-hybrid-idx.cpp set_input_kpool (:750-1003).
Per query token at cache rank r (text: rank == cache index == rope position - rope_delta):
  k_raw[t]   = x[t] @ k_proj                                       cached per token, no norm, no rope
  pooled[j]  = rope(rmsnorm(mean(k_raw[4j:4j+4]), k_norm), 4j)     computed once, when the pool's last member is written
  q[t]       = rope(rmsnorm((x[t] @ q_proj).reshape(H, Dk), q_norm), r)
  score[t,j] = sum_h relu(q[t,h] . pooled[j]) / sqrt(Dk)           over the visible pools j < (r+1)//4
  keep       = cells of the top min(n_visible, top_k//4) pools  +  the (r+1)%4 most recent cells (r included)
When (r+1)%4 == 0 the token's own pool is complete and only kept if it wins the top-k (always, while n_visible <= top_k//4).
Below the budget (r+1 <= top_k + 3) the mask equals the dense causal mask.

Selection is exact: a radix select on the scores' fp32 bit patterns (non-negative floats order like int32) finds the k-th pool score;
ties at the threshold go to the lowest pool index (llama.cpp's std::partial_sort leaves ties unspecified). Q4.4a: decode/VERIFY steps
gather the selected rows (update_and_gather) instead of masking dense attention (update_and_mask, kept for prefill chunks).
"""
import math
from typing import Callable, cast
from tinygrad import Tensor, nn, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import UOp
from tinygrad.helpers import ContextVar
from tinygrad.llm.kernels.nv_qsa import nv_qsa_select_ok, qsa_select, qsa_bitmap, qsa_bitmap_ok, NV_QSA_PREFILL_SELECT
from tinygrad.llm.kernels.nv_qsa import NV_QSA_PREP, NV_QSA_PROJ, qsa_prep_ok, qsa_prep, qsa_proj
from tinygrad.llm.kernels.nv_hc import fp16_copy
from tinygrad.llm.kernels.nv_gemm import nv_wmma_f16, f16_weight

# Q4.8c: the indexer cache in ~1/16 of the bytes (read at init_state). 1: k_pool one fp16 row per pool (row j = pool j's key), k_raw a ring of
# the last 2**ceil(log2(max_chunk + pool - 1)) raw keys (cell c at row c % R, fp32), so a 262k window costs 64 B/token/layer, not 1 KB.
# 0 = the layout before (k_raw + k_pool fp32, one row per cell), bit-identical. The fp16 pooled keys move selection scores in the last bits.
QSA_STATE_COMPACT = ContextVar("QSA_STATE_COMPACT", 1)

def _rope(x:Tensor, pos:Tensor, inv_freq:Tensor, mrope:bool=False) -> Tensor:
  """NEOX rope on the first 2*len(inv_freq) dims of x's last axis (pairs i, i+rope_dim/2), the rest passes through.
  pos broadcasts against x's leading axes (one entry per row). Same float(pos) * inv_freq product as precompute_freqs_cis.
  mrope (Q4.3c): pos has a trailing (t, h, w) axis and pair i rotates by axis i % 3 (IMROPE, sections [11, 11, 10]: model.mrope_freqs_cis)."""
  r = inv_freq.shape[0]
  ang = pos.float().unsqueeze(-1) * inv_freq
  if mrope: ang = ((Tensor.arange(r) % 3).reshape(1, r) == Tensor.arange(3).reshape(3, 1)).where(ang, 0.0).sum(-2)  # type: ignore[operator]
  cos, sin = ang.cos(), ang.sin()
  x1, x2 = x[..., :r], x[..., r:2*r]
  return (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, x[..., 2*r:], dim=-1)

class QSAIndexer:
  """Holds the indexer weights (GGUF blk.N.indexer.{q_proj,k_proj,q_norm,k_norm}; the norms are stored as 1+w already) and the per-layer
  indexer cache. update_and_mask() writes this chunk's keys and returns the (1,1,T,start_pos+T) additive mask that REPLACES the causal mask."""
  def __init__(self, dim:int, n_heads:int=4, head_dim:int=128, rope_dim:int=64, rope_theta:float=1e7, pool:int=4, top_k:int=2048,
               eps:float=1e-6):
    assert top_k % pool == 0 and pool > 1
    self.n_heads, self.head_dim, self.pool, self.n_top = n_heads, head_dim, pool, top_k // pool
    self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
    self.k_proj = nn.Linear(dim, head_dim, bias=False)
    self.q_norm, self.k_norm = nn.RMSNorm(head_dim, eps), nn.RMSNorm(head_dim, eps)
    self.rope_dim, self.rope_theta = rope_dim, rope_theta

  compact: bool = False  # Q4.8c: the layout init_state allocated (QSA_STATE_COMPACT at that time)
  nv_qk: tuple[Tensor, Tensor]|None = None  # Q4.5b: fp16 copies of q_proj/k_proj's weights for the prefill WMMA gemm (prepare_nv)
  nv_qk_cat: Tensor|None = None
  nv_prep: tuple[Tensor, Tensor, Tensor]|None = None  # Q4.6a: fp32 q_norm/k_norm weights + rope inv_freq for qsa_prep_nv (prepare_nv)
  def prepare_nv(self) -> None:
    self.nv_qk = (f16_weight(self.q_proj.weight), f16_weight(self.k_proj.weight))
    dev = self.q_proj.weight.device
    pos = Tensor.arange(self.rope_dim // 2, dtype=dtypes.int32).clone(dev).realize()  # a realized int32 row, as the block's positions
    inv_freq = 1.0 / (self.rope_theta ** ((pos * 2).float() / self.rope_dim))  # _write_and_query's expression
    self.nv_prep = (cast(Tensor, self.q_norm.weight).float().contiguous().realize(), cast(Tensor, self.k_norm.weight).float().contiguous().realize(),
                    inv_freq.contiguous().realize())
    self.nv_qk_cat = self.nv_qk[0].cat(self.nv_qk[1], dim=0).contiguous().realize()  # Q4.6a: [q_proj; k_proj] fp16 for qsa_proj
  def _proj(self, lin:nn.Linear, i:int, x:Tensor) -> Tensor:
    return y if self.nv_qk is not None and (y := nv_wmma_f16(self.nv_qk[i], x)) is not None else lin(x)

  def init_state(self, max_context:int, device:str|tuple[str, ...]|None=None, dtype:DType=dtypes.float32, max_chunk:int=512) -> None:
    """The indexer cache, llama.cpp's layout (memory-hybrid-idx: one [raw | pooled] row per cell, the pooled half read only in a pool's
    last cell). k_raw: the raw key of cell c at row c+pool-1 (pool-1 leading zero rows, so a cell's pool window is a plain slice).
    k_pool: row c = the pooled key of the window ending at c (meaningful when (c+1)%pool == 0). Both are what a snapshot copies.
    Q4.8c compact (QSA_STATE_COMPACT=1): k_pool row j = pool j's key (fp16), k_raw a ring of R rows, cell c at row c % R. The ring holds
    every cell a step reads (the incomplete pool's <= pool-1 cells before it + its own chunk <= max_chunk) and survives a rewind of
    start_pos by < max_chunk without a restore (a partial accept, a wide lookup redo): the only rewinds generate/speculative_generate do
    (recurrent models restart from 0 or a restored snapshot otherwise)."""
    if hasattr(self, "k_raw"): return
    assert max_context % self.pool == 0 and max_chunk % self.pool == 0
    # max_chunk rows of headroom: a symbolic chunk's reads [.., start_pos+T) must be provably in bounds (CHECK_OOB), and
    # start_pos+T's bound is (max_context-1) + max_chunk; generate() never writes there
    self.max_context, self.max_chunk, self.compact = max_context, max_chunk, bool(QSA_STATE_COMPACT.value)
    if self.compact:
      ring = 1 << (max_chunk + self.pool - 2).bit_length()  # a power of two >= max_chunk + pool - 1: the % is a mask
      self.k_raw = Tensor.zeros(ring, self.head_dim, dtype=dtype, device=device).contiguous().realize()
      self.k_pool = Tensor.zeros((max_context + max_chunk) // self.pool, self.head_dim, dtype=dtypes.float16, device=device).contiguous().realize()
      return
    self.k_raw = Tensor.zeros(max_context + max_chunk + self.pool - 1, self.head_dim, dtype=dtype, device=device).contiguous().realize()
    self.k_pool = Tensor.zeros(max_context + max_chunk, self.head_dim, dtype=dtype, device=device).contiguous().realize()

  @property
  def state_tensors(self) -> tuple[Tensor, Tensor]: return (self.k_raw, self.k_pool)

  def snapshot(self, pos:int, device:str|None=None, ring:Tensor|None=None) -> dict[str, Tensor]:
    """Q4.3a: clones of the rows cells 0..pos-1 own -- k_raw rows [0, pos+pool-1) (the pool-1 leading zero rows included), k_pool rows
    [0, pos). Keys idx_* sit next to cache_kv in a Transformer snapshot block (one row per token: snapshot_nbytes_for).
    Q4.8c compact: the complete pools' rows [0, pos//pool) and the whole raw ring (idx_k_ring, fixed size: it holds the incomplete
    pool's cells). ring: a copy of k_raw staged at the boundary (Transformer.snapshot_gdn) -- the live ring moves on during the reply."""
    if self.compact:
      return {"idx_k_ring": (self.k_raw if ring is None else ring).clone(device), "idx_k_pool": self.k_pool[:pos // self.pool].clone(device)}
    return {"idx_k_raw": self.k_raw[:pos + self.pool - 1].clone(device), "idx_k_pool": self.k_pool[:pos].clone(device)}

  def restore(self, bs:dict[str, Tensor]) -> list[Tensor]:
    """Q4.3a: the inverse of snapshot -- assigns into the live cache (unrealized; the caller realizes them with its other assigns)"""
    kr, kp = bs["idx_k_ring" if self.compact else "idx_k_raw"], bs["idx_k_pool"]
    return [self.k_raw[:kr.shape[0]].assign(kr.to(self.k_raw.device)), self.k_pool[:kp.shape[0]].assign(kp.to(self.k_pool.device))]

  def _store_raw(self, x:Tensor, start_pos:int|UOp) -> Tensor:
    """This chunk's raw keys into k_raw; returns k_raw after the store. Compact: the ring rewritten whole (R rows, a few hundred KB) --
    rows (start_pos + t) % R from the keys rotated by start_pos (a shrink of the keys doubled: no floordiv or mod in a buffer size)."""
    T, P = x.shape[1], self.pool
    k = self._proj(self.k_proj, 1, x)[0].cast(self.k_raw.dtype)                                    # (T, Dk)
    if not self.compact: return Tensor(self.k_raw.uop.after(self.k_raw[start_pos+P-1:start_pos+T+P-1].uop.store(k.uop)))
    R, Tm = cast(int, self.k_raw.shape[0]), x.max_shape[1]
    kp = (k.pad_to(k.max_shape) if isinstance(T, UOp) else k).pad(((0, R - Tm), None))           # (R, Dk), key t in row t
    off = R - start_pos % R                                                                       # in [1, R]
    d = (Tensor.arange(R, dtype=dtypes.int32) + off) % R  # type: ignore[operator]  # ring row r holds cell start_pos + d
    new = (d < T).unsqueeze(-1).where(kp.cat(kp)[off:off + R], self.k_raw)  # type: ignore[operator]
    return Tensor(self.k_raw.uop.after(self.k_raw.uop.store(new.uop)))

  def _write_and_query(self, x:Tensor, start_pos:int|UOp, pos:Tensor, rope_delta:int|UOp|Tensor, nv:bool=False) -> tuple[Tensor, Tensor, Tensor]:
    """Writes this chunk's indexer rows; returns (k_pool after the store, q (T, H, Dk) normed + roped queries, qpos (T,) cache ranks).
    nv (Q4.6a, a concrete decode/VERIFY run on the NV select path): everything after the raw-key store as one qsa_prep_nv launch.
    rope_delta: rope position - cache rank (int/Variable), or (Q4.3c, an image-prompt chunk) a (W, 3) int32 tensor of M-RoPE (t, h, w)
    positions, row i = cell start_pos - (pool-1) + i, W >= max chunk + pool - 1: queries rotate by their own row, a pooled key by its
    first member's row (llama.cpp memory-hybrid-idx.cpp:871-891); ranks (visibility, pools) do not move. Always the generic graph."""
    B, T, _ = x.shape
    assert B == 1, "QSA indexer cache is single-sequence"
    assert x.max_shape[1] <= self.max_chunk, f"chunk bound {x.max_shape[1]} > max_chunk {self.max_chunk}"
    P, Dk, end = self.pool, self.head_dim, start_pos + T
    inv_freq = 1.0 / (self.rope_theta ** ((pos[:self.rope_dim // 2] * 2).float() / self.rope_dim))  # == rope_inv_freq (no yarn)
    qpos = pos[:T] + start_pos  # type: ignore[operator]  # (T,) cache rank of each query
    pos3 = rope_delta if isinstance(rope_delta, Tensor) else None
    if pos3 is not None: assert pos3.shape[0] >= x.max_shape[1] + P - 1, f"M-RoPE rows {pos3.shape} < chunk + {P - 1}"
    prep = pos3 is None and nv and NV_QSA_PREP.value and self.nv_prep is not None and qsa_prep_ok(Dk, self.rope_dim // 2)
    if prep and NV_QSA_PROJ.value and self.nv_qk_cat is not None and (x16 := fp16_copy(x)) is not None:
      q, k_pool = qsa_prep(qsa_proj(x16, self.nv_qk_cat), self.k_raw, self.k_pool, *cast(tuple[Tensor, Tensor, Tensor], self.nv_prep), start_pos,
                           cast(int|UOp, rope_delta), self.n_heads, P, (self.q_norm.eps, self.k_norm.eps), store_k=True, compact=self.compact)
      return k_pool, q, qpos
    # 1. raw keys into the cache (cell c at row c+P-1; compact: row c % R)
    k_raw = self._store_raw(x, start_pos)
    if prep:
      q, k_pool = qsa_prep(self._proj(self.q_proj, 0, x)[0], k_raw, self.k_pool, *cast(tuple[Tensor, Tensor, Tensor], self.nv_prep), start_pos,
                           cast(int|UOp, rope_delta), self.n_heads, P, (self.q_norm.eps, self.k_norm.eps), compact=self.compact)
      return k_pool, q, qpos
    if self.compact:
      # 2'. the pools ending in this chunk: j in [start_pos//P, end//P), a fixed n = ceil(max T / P) rows from j0 = start_pos//P (a
      # floordiv in the slice's start, never in a size); rows past end//P keep their value. Pool j = ring rows of cells P*j .. P*j+P-1.
      R, n, j0 = cast(int, k_raw.shape[0]), -(-x.max_shape[1] // P), start_pos // P
      c0 = (j0 * P) % R
      window = k_raw.cat(k_raw)[c0:c0 + P * n].float().reshape(n, P, Dk).mean(1)                    # (n, Dk)
      jpos = pos[:n] + j0  # type: ignore[operator]
      if pos3 is None: pooled = _rope(self.k_norm(window), jpos * P + rope_delta, inv_freq)  # type: ignore[operator]
      else:  # pool j's first member P*j sits in row P*j - start_pos + P-1 in [0, P*n) of pos3
        first = pos3.gather(0, (jpos * P - start_pos + (P - 1)).unsqueeze(-1).expand(n, 3))  # type: ignore[operator]
        pooled = _rope(self.k_norm(window), first, inv_freq, mrope=True)
      pooled = pooled.cast(self.k_pool.dtype)
      rows = self.k_pool[j0:j0 + n]
      k_pool = Tensor(self.k_pool.uop.after(rows.uop.store((jpos < end // P).unsqueeze(-1).where(pooled, rows).uop)))  # type: ignore[operator]
    else:
      # 2. for every cell c of the chunk the pooled key of cells c-P+1..c, rotated to c-P+1; read only where c ends a pool
      window = Tensor.stack(*[k_raw[start_pos+k:end+k] for k in range(P)]).float().mean(0)            # (T, Dk)
      if pos3 is None: pooled = _rope(self.k_norm(window), qpos - (P - 1) + rope_delta, inv_freq)  # type: ignore[operator]
      else: pooled = _rope(self.k_norm(window), pos3[:T], inv_freq, mrope=True)  # cell t's window starts at cell t-(P-1) = row t
      k_pool = Tensor(self.k_pool.uop.after(self.k_pool[start_pos:end].uop.store(pooled.cast(self.k_pool.dtype).uop)))
    q = self.q_norm(self._proj(self.q_proj, 0, x)[0].float().reshape(T, self.n_heads, Dk))
    if pos3 is None: q = _rope(q, (qpos + rope_delta).unsqueeze(-1), inv_freq)  # type: ignore[operator]               # (T, H, Dk)
    else: q = _rope(q, pos3[P-1:P-1+T].unsqueeze(1), inv_freq, mrope=True)
    return k_pool, q, qpos

  def _select(self, x:Tensor, start_pos:int|UOp, pos:Tensor, rope_delta:int|UOp|Tensor, digit_bits:int) -> tuple[Tensor, Tensor, Tensor]:
    """Writes this chunk's indexer rows; returns (picked (T, NP) bool over the fixed pool axis NP = (max_context+max_chunk)//pool, n_vis (T, 1)
    complete pools at or before each query, qpos (T,) each query's cache rank). Every symbolic size is T or start_pos+T: a floordiv in a
    buffer size (a pool count) fails the kernel-graph spec, so the pools are scored on the fixed NP axis, invisible pools masked out."""
    P, Dk = self.pool, self.head_dim
    k_pool, q, qpos = self._write_and_query(x, start_pos, pos, rope_delta)
    # 3. one score per pool (T, NP): pool j's key sits in row P*j+P-1 (compact: row j)
    # ponytail: the fixed axis makes every step cost a max_context-sized selection (262k: 65.7k pools x 128 fp32 = 34 MB read per layer)
    # even at short fills; on NV decode/VERIFY (Q4.4b) and prefill chunks (Q4.6b) take kernels/nv_qsa.py instead
    NP = (self.max_context + self.max_chunk) // P
    keys = (k_pool if self.compact else k_pool.reshape(NP, P, Dk)[:, P-1]).float()                   # (NP, Dk)
    dots = q.transpose(0, 1) @ keys.T                                                                 # (H, T, NP)
    score = (dots > 0).where(dots, 0.0).sum(0) * (1.0 / math.sqrt(Dk))                                # (T, NP), >= +0.0
    j = Tensor.arange(NP, dtype=dtypes.int32).unsqueeze(0)                                            # (1, NP) pool index
    n_vis = ((qpos + 1) // P).unsqueeze(-1)                                                           # (T, 1)
    bits = (j < n_vis).where(score.bitcast(dtypes.int32), -1)                                         # non-negative floats order like int32
    # 4. exact top-n_top: tau = the n_top-th largest bits (radix select, digit_bits per pass); with fewer visible pools tau stays 0 and
    # every visible pool is picked. Ties at tau go to the lowest pool indices: m = the last tie index taken.
    tau = _radix_max(lambda t: (bits.unsqueeze(1) >= t.unsqueeze(-1)).sum(-1) >= self.n_top, 31, digit_bits, x.device)
    gt, ties = bits > tau, bits == tau
    need = self.n_top - gt.sum(-1, keepdim=True)                                                      # (T, 1) ties to take, >= 1
    m = _radix_max(lambda t: (ties.unsqueeze(1) & (j.unsqueeze(1) < t.unsqueeze(-1))).sum(-1) < need, NP.bit_length(), digit_bits, x.device)
    return gt | (ties & (j <= m)), n_vis, qpos

  def update_and_mask(self, x:Tensor, start_pos:int|UOp, pos:Tensor, rope_delta:int|UOp|Tensor=0) -> Tensor:
    """x: (1, T, dim) the block's normed input (T a concrete int or a bound Variable). pos: a realized int32 arange of at least
    max_context + max chunk entries (the block's FFNBlock._positions(x)). rope_delta: rope position - cache position (0 for text), or
    an image chunk's M-RoPE rows (_write_and_query).
    Returns the (1, 1, T, start_pos+T) additive mask (0 keep / -inf drop) that replaces the causal mask (prefill chunks)."""
    T, P, end = x.shape[1], self.pool, start_pos + x.shape[1]
    picked, n_vis, qpos = self._select(x, start_pos, pos, rope_delta, 4)
    NP = picked.shape[1]
    cell_picked = picked.unsqueeze(-1).expand(T, NP, P).reshape(T, NP * P)[:, :end]                  # pool -> its P cells
    c = pos[:end].unsqueeze(0)                                                                        # (1, end) cell index
    keep = (c <= qpos.unsqueeze(-1)) & (cell_picked | (c >= n_vis * P))   # picked pools (all visible ones in the dense regime) + the tail
    return keep.where(0.0, float("-inf")).cast(x.dtype).reshape(1, 1, T, end)

  def update_and_bitmap(self, x:Tensor, start_pos:int|UOp, pos:Tensor, n_keys:int, rope_delta:int|UOp|Tensor=0) -> Tensor:
    """Q4.5b: update_and_mask's selection for the NV prefill attention kernels (nv_attn.py pool_bit): (T, n_keys/(32*pool)) uint32, bit
    j%32 of word j//32 = pool j is picked or not yet complete (j >= n_vis) -- the kernel's causal limit drops the future cells, so a key
    passes exactly where update_and_mask keeps it. n_keys: the attention cache's length (a multiple of 32*pool)."""
    P, T = self.pool, x.shape[1]
    assert n_keys % (32 * P) == 0 and n_keys // P <= (self.max_context + self.max_chunk) // P
    # Q4.6b: score + exact select + the bitmap as two NV kernels over the visible pools only (NV_QSA_PREFILL_SELECT=0: the graph below)
    if NV_QSA_PREFILL_SELECT.value and nv_qsa_select_ok(x.device) and qsa_bitmap_ok(n_keys, P):
      k_pool, q, _ = self._write_and_query(x, start_pos, pos, rope_delta)
      return qsa_bitmap(q, k_pool, start_pos, P, self.n_top, n_keys, compact=self.compact)
    picked, n_vis, _ = self._select(x, start_pos, pos, rope_delta, 4)
    j = Tensor.arange(n_keys // P, dtype=dtypes.int32).unsqueeze(0)
    keep = (picked[:, :n_keys // P] | (j >= n_vis)).cast(dtypes.uint32).reshape(T, n_keys // (32 * P), 32)
    return keep.lshift(Tensor.arange(32, dtype=dtypes.uint32)).sum(-1, dtype=dtypes.uint32)  # distinct bits: the sum is the OR

  def update_and_gather(self, x:Tensor, start_pos:int|UOp, pos:Tensor, rope_delta:int|UOp|Tensor=0) -> tuple[Tensor, Tensor]:
    """Q4.4a, for a concrete small T (decode, VERIFY): the same selection as update_and_mask as (cells, valid), both (T, top_k + pool - 1):
    the cache rows of the picked pools (ascending) then the incomplete tail; valid marks the slots in use (invalid slots point at row 0)."""
    T, P, n_top = x.shape[1], self.pool, self.n_top
    assert isinstance(T, int)
    if nv_qsa_select_ok(x.device):  # Q4.4b: score + exact select + this table as two NV kernels bounded by the visible pools
      k_pool, q, _ = self._write_and_query(x, start_pos, pos, rope_delta, nv=True)
      return qsa_select(q, k_pool, start_pos, P, n_top, compact=self.compact)
    picked, n_vis, qpos = self._select(x, start_pos, pos, rope_delta, 8)
    rank = picked.cast(dtypes.int32).cumsum(-1)                                                       # (T, NP) picked pools up to j
    s = pos[:n_top].reshape(1, n_top, 1)
    idx = (rank.unsqueeze(1) <= s).sum(-1)                                                            # (T, n_top) the (s+1)-th picked pool
    pool_ok = s[..., 0] < rank[:, -1:]
    cells = (idx.unsqueeze(-1) * P + pos[:P]).reshape(T, n_top * P)
    tail = n_vis * P + pos[:P-1]                                                                      # (T, P-1) the incomplete pool
    valid = pool_ok.unsqueeze(-1).expand(T, n_top, P).reshape(T, n_top * P).cat(tail <= qpos.unsqueeze(-1), dim=1)
    return valid.where(cells.cat(tail, dim=1), 0), valid

def _radix_max(ok:Callable[[Tensor], Tensor], nbits:int, digit_bits:int, device:str|tuple[str, ...]|None) -> Tensor:
  """The largest v in [0, 2**nbits) with ok(v), (T, 1) int32, for an ok monotone (true up to some v, false above) and true at 0 (else 0).
  ok maps (T, n) candidates to (T, n) bools. One pass per digit_bits-wide digit, most significant first."""
  v = Tensor.zeros(1, 1, dtype=dtypes.int32, device=device)  # broadcasts to (T, 1) after the first pass
  for lo in reversed(range(0, nbits, digit_bits)):
    cand = v + Tensor.arange(1 << min(digit_bits, nbits - lo), dtype=dtypes.int32).unsqueeze(0) * (1 << lo)
    v = v + (ok(cand).sum(-1, keepdim=True) - 1).maximum(0).cast(dtypes.int32) * (1 << lo)
  return v
