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

Selection is exact: a per-row binary search on the scores' fp32 bit patterns (non-negative floats order like int32) finds the
k-th score; ties at the threshold go to the lowest pool index (llama.cpp's std::partial_sort leaves ties unspecified).
"""
import math
from tinygrad import Tensor, nn, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import UOp

def _rope(x:Tensor, pos:Tensor, inv_freq:Tensor) -> Tensor:
  """NEOX rope on the first 2*len(inv_freq) dims of x's last axis (pairs i, i+rope_dim/2), the rest passes through.
  pos broadcasts against x's leading axes (one entry per row). Same float(pos) * inv_freq product as precompute_freqs_cis."""
  r = inv_freq.shape[0]
  ang = pos.float().unsqueeze(-1) * inv_freq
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

  def init_state(self, max_context:int, device:str|tuple[str, ...]|None=None, dtype:DType=dtypes.float32, max_chunk:int=512) -> None:
    """The indexer cache, llama.cpp's layout (memory-hybrid-idx: one [raw | pooled] row per cell, the pooled half read only in a pool's
    last cell). k_raw: the raw key of cell c at row c+pool-1 (pool-1 leading zero rows, so a cell's pool window is a plain slice).
    k_pool: row c = the pooled key of the window ending at c (meaningful when (c+1)%pool == 0). Both are what a snapshot copies."""
    if hasattr(self, "k_raw"): return
    assert max_context % self.pool == 0 and max_chunk % self.pool == 0
    # max_chunk rows of headroom: a symbolic chunk's reads [.., start_pos+T) must be provably in bounds (CHECK_OOB), and
    # start_pos+T's bound is (max_context-1) + max_chunk; generate() never writes there
    self.max_context, self.max_chunk = max_context, max_chunk
    self.k_raw = Tensor.zeros(max_context + max_chunk + self.pool - 1, self.head_dim, dtype=dtype, device=device).contiguous().realize()
    self.k_pool = Tensor.zeros(max_context + max_chunk, self.head_dim, dtype=dtype, device=device).contiguous().realize()

  @property
  def state_tensors(self) -> tuple[Tensor, Tensor]: return (self.k_raw, self.k_pool)

  def snapshot(self, pos:int, device:str|None=None) -> dict[str, Tensor]:
    """Q4.3a: clones of the rows cells 0..pos-1 own -- k_raw rows [0, pos+pool-1) (the pool-1 leading zero rows included), k_pool rows
    [0, pos). Keys idx_* sit next to cache_kv in a Transformer snapshot block (one row per token: snapshot_nbytes_for)."""
    return {"idx_k_raw": self.k_raw[:pos + self.pool - 1].clone(device), "idx_k_pool": self.k_pool[:pos].clone(device)}

  def restore(self, bs:dict[str, Tensor]) -> list[Tensor]:
    """Q4.3a: the inverse of snapshot -- assigns into the live cache (unrealized; the caller realizes them with its other assigns)"""
    kr, kp = bs["idx_k_raw"], bs["idx_k_pool"]
    return [self.k_raw[:kr.shape[0]].assign(kr.to(self.k_raw.device)), self.k_pool[:kp.shape[0]].assign(kp.to(self.k_pool.device))]

  def update_and_mask(self, x:Tensor, start_pos:int|UOp, pos:Tensor, rope_delta:int|UOp=0) -> Tensor:
    """x: (1, T, dim) the block's normed input (T a concrete int or a bound Variable). pos: a realized int32 arange of at least
    max_context + max chunk entries (the block's FFNBlock._positions(x)). rope_delta: rope position - cache position (0 for text).
    Returns the (1, 1, T, start_pos+T) additive mask (0 keep / -inf drop) that replaces the causal mask.
    Every symbolic size here is T or start_pos+T: a floordiv in a buffer size (pool counts) fails the kernel-graph spec, so pools are
    handled per cell (a pool's 4 cells carry its score 4 times; counts are in cells)."""
    B, T, _ = x.shape
    assert B == 1, "QSA indexer cache is single-sequence"
    assert x.max_shape[1] <= self.max_chunk, f"chunk bound {x.max_shape[1]} > max_chunk {self.max_chunk}"
    P, Dk, end, dev = self.pool, self.head_dim, start_pos + T, x.device
    inv_freq = 1.0 / (self.rope_theta ** ((pos[:self.rope_dim // 2] * 2).float() / self.rope_dim))  # == rope_inv_freq (no yarn)
    # 1. raw keys into the cache (cell c at row c+P-1)
    k_raw = Tensor(self.k_raw.uop.after(self.k_raw[start_pos+P-1:end+P-1].uop.store(self.k_proj(x)[0].cast(self.k_raw.dtype).uop)))
    # 2. for every cell c of the chunk the pooled key of cells c-P+1..c, rotated to c-P+1; read only where c ends a pool
    window = Tensor.stack(*[k_raw[start_pos+k:end+k] for k in range(P)]).float().mean(0)            # (T, Dk)
    qpos = pos[:T] + start_pos  # type: ignore[operator]                                                                      # (T,) cache rank of each query
    pooled = _rope(self.k_norm(window), qpos - (P - 1) + rope_delta, inv_freq)  # type: ignore[operator]
    k_pool = Tensor(self.k_pool.uop.after(self.k_pool[start_pos:end].uop.store(pooled.cast(self.k_pool.dtype).uop)))
    # 3. score of every cell's pool (T, end): its pool's key sits in the pool's last row
    n = (self.max_context + self.max_chunk) // P
    k_cell = k_pool.reshape(n, P, Dk)[:, P-1:P].expand(n, P, Dk).reshape(n*P, Dk)[:end].float()
    q = self.q_norm(self.q_proj(x)[0].float().reshape(T, self.n_heads, Dk))
    q = _rope(q, (qpos + rope_delta).unsqueeze(-1), inv_freq)  # type: ignore[operator]                                 # (T, H, Dk)
    dots = q.transpose(0, 1) @ k_cell.T                                                               # (H, T, end)
    score = (dots > 0).where(dots, 0.0).sum(0) * (1.0 / math.sqrt(Dk))                                # (T, end), >= +0.0
    c = pos[:end].unsqueeze(0)                                                                        # (1, end) cell index
    n_vis = ((qpos + 1) // P).unsqueeze(-1)                                                           # (T, 1) complete pools at or before r
    visible = c < n_vis * P
    bits = visible.where(score.bitcast(dtypes.int32), -1)
    # ponytail: per cell = 4x the pool scoring work, and ~50 reduce passes over (T, end) for the exact search; a pool-level
    # NV kernel with a radix select is Q4.4's job
    # 4. exact top-n_top pools per row: the largest tau with count(bits >= tau) >= n_top pools (31 halvings of [0, +inf bits])
    want = self.n_top * P
    lo, hi = Tensor.zeros(T, 1, dtype=dtypes.int32, device=dev), Tensor.full((T, 1), 0x7F800000, dtype=dtypes.int32, device=dev)
    for _ in range(31):
      mid = lo + (hi - lo + 1) // 2
      ok = (bits >= mid).sum(-1, keepdim=True) >= want
      lo, hi = ok.where(mid, lo), ok.where(hi, mid - 1)
    ties = bits == lo
    need = want - (bits > lo).sum(-1, keepdim=True)              # tie cells to take (whole pools): lowest pool index first
    mlo, mhi = Tensor.zeros(T, 1, dtype=dtypes.int32, device=dev), Tensor.full((T, 1), self.max_context, dtype=dtypes.int32, device=dev)
    for _ in range(self.max_context.bit_length()):               # smallest m with count(ties & c < m) >= need: a pool boundary
      mid = (mlo + mhi) // 2
      ok = (ties & (c < mid)).sum(-1, keepdim=True) >= need
      mlo, mhi = ok.where(mlo, mid + 1), ok.where(mid, mhi)
    picked = (bits > lo) | (ties & (c < mhi))
    # 5. visible picked pools (all of them in the dense regime) + the incomplete tail [P*n_vis, r]
    keep = (c <= qpos.unsqueeze(-1)) & ((visible & ((n_vis <= self.n_top) | picked)) | (c >= n_vis * P))
    return keep.where(0.0, float("-inf")).cast(x.dtype).reshape(1, 1, T, end)
