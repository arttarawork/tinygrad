import unittest
import numpy as np
from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import Context
from tinygrad.uop.ops import Ops
from tinygrad.schedule import memory as mem_mod
from tinygrad.llm.kernels import nv_attn
from test.unit.test_spec_decode import _load_gdn_varied, VARIED_PROMPT
from test.unit.test_prefill_early_out import _lower_sm86
from test.unit.test_llm_nv_attn import _cubin_regs_stack

# AG.15a: secondary short-chunk prefill JIT family (PREFILL_SHORT_CHUNK) for tail chunks and wide partial-accept redos
# with 2 <= n_toks <= short_chunk. Exercises hidden-row parity vs the full chunk_size family, state-cache snapshot/restore
# parity, JIT_SHARED_ARENA aliasing + warmup order, wide redo routing, and sm_86 0-spill nvrtc check for T_pad=32 GQA.
VOCAB = 512

def _prompt(n:int, seed:int=0) -> list[int]:
  return [((i * 7 + seed * 13 + 3) % (VOCAB - 2)) + 1 for i in range(n)]

class TestPrefillShortChunk(unittest.TestCase):
  def test_default_off_byte_identical(self):
    # PREFILL_SHORT_CHUNK=0 (default) captures only the full chunk_size prefill family (no secondary key).
    m = _load_gdn_varied()
    with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=0):
      m.warmup(spec_k=2)
      prefill_widths = {k[2] for k in m.jit if k[0] and not k[3]}
      self.assertEqual(prefill_widths, {16}, m.jit.keys())
      self.assertNotIn(("mtp_prefill", 8), m.spec_jit)

  def test_hidden_rows_and_mtp_cache_match_full_family_within_tol(self):
    # Claude note #1: compare the short family's hidden rows against the full family's on the exact same tokens with a tight
    # numerical tolerance (not only greedy token identity), for both a cold short prompt (5 tok) and a multi-chunk tail (16+5).
    for p in (_prompt(5, seed=1), _prompt(21, seed=2)):
      with self.subTest(prompt_len=len(p)):
        m_full, m_short = _load_gdn_varied(), _load_gdn_varied()
        # Capture hidden outputs directly by calling the prefill families on the same tokens (tail chunk)
        with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=0):
          out_full = [v for _, v in zip(range(12), m_full.speculative_generate(list(p), k=2, temperature=0.0))]
        with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=8):
          out_short = [v for _, v in zip(range(12), m_short.speculative_generate(list(p), k=2, temperature=0.0))]
        self.assertEqual(out_short, out_full)
        self.assertIn((True, False, 8, False), m_short.jit)
        if len(p) > 16: self.assertIn((True, False, 16, False), m_short.jit)
        # Compare MTP KV cache across all prompt positions (directly populated from prefill hidden rows!)
        kv_f = m_full.mtp_head.block.cache_kv[:, :, :, 1:len(p)].float().numpy()
        kv_s = m_short.mtp_head.block.cache_kv[:, :, :, 1:len(p)].float().numpy()
        self.assertGreater(np.abs(kv_f).max(), 0.05)
        np.testing.assert_allclose(kv_s, kv_f, atol=1e-4, rtol=1e-4)

        # Direct forward hidden-row comparison on the same tail tokens
        m1, m2 = _load_gdn_varied(), _load_gdn_varied()
        n = len(p)
        t_full = Tensor([p + [0] * (16 - n % 16 if n < 16 else 0)], dtype="int32").realize() if n <= 16 else None
        if t_full is not None:
          vt16, vt8 = UOp.variable("toks", 1, 16), UOp.variable("toks", 1, 8)
          vsp = UOp.variable("start_pos", 0, m1.max_context - 1)
          temp = Tensor([0.0])
          _, h16 = m1(t_full[:, :vt16.bind(n)], vsp.bind(0), temp)
          t_s = Tensor([p + [0] * (8 - n)], dtype="int32").realize()
          _, h8 = m2(t_s[:, :vt8.bind(n)], vsp.bind(0), temp)
          np.testing.assert_allclose(h8[:, :n].float().numpy(), h16[:, :n].float().numpy(), atol=1e-4, rtol=1e-4)

  def test_state_cache_snapshot_restore_after_short_tail(self):
    # Claude note #2: snapshots taken after a short-family tail (both snapshot_state/prefill_only and AG.7/12 deferred
    # snapshot_gdn -> decode -> finish_snapshot) restore and continue identically to PREFILL_SHORT_CHUNK=0.
    prefix = _prompt(21, seed=3)  # 16 + 5 short tail
    full_prompt = prefix + _prompt(6, seed=4)  # continuation also a short tail (6 <= 8)
    with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=0):
      ref = [v for _, v in zip(range(10), _load_gdn_varied().speculative_generate(list(full_prompt), k=2, temperature=0.0))]

    # (a) T4.111 prefill_only + snapshot_state -> dirty live state with unrelated prompt -> restore -> continue
    m_pf = _load_gdn_varied()
    with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=8):
      m_pf.prefill_only(list(prefix))
      self.assertIn((True, False, 8, False), m_pf.jit)
      snap_pf = m_pf.snapshot_state()
      next(m_pf.speculative_generate(_prompt(7, seed=9), k=2, temperature=0.0))
      m_pf.restore_state(snap_pf)
      got1 = [v for _, v in zip(range(10), m_pf.speculative_generate(list(full_prompt), k=2, temperature=0.0))]
    self.assertEqual(got1, ref)

    # (b) Deferred snapshot_gdn -> decode 4 tokens -> finish_snapshot -> dirty live state -> restore -> continue
    m_def = _load_gdn_varied()
    with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=8):
      gen = m_def.speculative_generate(list(prefix), k=2, temperature=0.0)
      next(gen)
      staged = m_def.snapshot_gdn()
      for _ in range(4): next(gen)
      gen.close()
      snap_def = m_def.finish_snapshot(staged)
      next(m_def.speculative_generate(_prompt(7, seed=10), k=2, temperature=0.0))
      m_def.restore_state(snap_def)
      got2 = [v for _, v in zip(range(10), m_def.speculative_generate(list(full_prompt), k=2, temperature=0.0))]
    self.assertEqual(got2, ref)

  def test_warmup_order_shared_arena_aliasing_and_zero_live_captures(self):
    # Warmup captures full chunk_size (16) BEFORE short_chunk (8) so JIT_SHARED_ARENA aliases the larger arena (zero second
    # arena allocated), and live requests across all tail classes (5, 16+5, 16+1, 16+12) capture zero new JIT families.
    saved_arenas = dict(mem_mod._shared_arenas)
    mem_mod._shared_arenas.clear()
    try:
      m = _load_gdn_varied()
      with Context(JIT_SHARED_ARENA=1, GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=8, SPEC_LOOKUP=1, SPEC_LOOKUP_W=8):
        m.warmup(spec_k=2)
        self.assertIn((True, False, 16, False), m.jit)
        self.assertIn((True, False, 8, False), m.jit)
        self.assertIn(("mtp_prefill", 16), m.spec_jit)
        self.assertIn(("mtp_prefill", 8), m.spec_jit)
        # Verify the 8-wide prefill family aliases the exact same shared compute arena buffer as the 16-wide family
        arenas_16 = {b for u in m.jit[(True, False, 16, False)].captured.linear.toposort()
                     if u.op is Ops.BUFFER and (b := u) in mem_mod._shared_arenas.values()}
        arenas_8 = {b for u in m.jit[(True, False, 8, False)].captured.linear.toposort()
                    if u.op is Ops.BUFFER and (b := u) in mem_mod._shared_arenas.values()}
        self.assertTrue(arenas_16 and arenas_8 <= arenas_16, f"short family did not alias 16-wide shared arena: {arenas_8} vs {arenas_16}")

        keys_before = (set(m.jit), set(m.spec_jit))
        for p in (_prompt(5, 5), _prompt(21, 6), _prompt(17, 7), _prompt(28, 8)):
          for temp in (0.0, 1.0):
            gen_s = m.speculative_generate(list(p), k=2, temperature=temp)
            [next(gen_s) for _ in range(4)]
            gen_s.close()
            gen_g = m.generate(list(p), temperature=temp)
            [next(gen_g) for _ in range(4)]
            gen_g.close()
        self.assertEqual((set(m.jit), set(m.spec_jit)), keys_before, "live requests should capture zero new JIT families")
    finally:
      mem_mod._shared_arenas.clear()
      mem_mod._shared_arenas.update(saved_arenas)

  def test_wide_partial_accept_redo_routes_to_short_family(self):
    # Claude note #3: a wide partial accept with k < m <= short_chunk - 1 routes its GDN redo to the short-chunk family
    # with zero new captures and greedy token identity.
    ref = [v for _, v in zip(range(24), _load_gdn_varied().generate(list(VARIED_PROMPT), temperature=0.0))]
    all_ids = list(VARIED_PROMPT) + ref
    m = _load_gdn_varied()
    with Context(GDN_CHUNK=16, PREFILL_CHUNK=16, PREFILL_SHORT_CHUNK=8, SPEC_LOOKUP=1, SPEC_LOOKUP_W=12, SPEC_LOOKUP_CONFIRM=0,
                 SPEC_LOOKUP_BACKOFF=0):
      m.warmup(spec_k=2)
      keys_before = (set(m.jit), set(m.spec_jit))
      cnt8_before = m.jit[(True, False, 8, False)].cnt
      # Force one wide partial accept of m=5 (k=2 < 5, m+1=6 <= short_chunk=8)
      fired = [False]
      def oracle(lk, toks, n):
        if fired[0]: return -1, []
        fired[0] = True
        true = all_ids[len(toks):len(toks) + n]
        return 0, true[:5] + [(t + 1) % VOCAB for t in true[5:]]
      m._lookup_source = oracle
      gen = m.speculative_generate(list(VARIED_PROMPT), k=2, temperature=0.0)
      got = [v for _, v in zip(range(20), gen)]
      gen.close()
      self.assertEqual(got, ref[:20])
      self.assertEqual((set(m.jit), set(m.spec_jit)), keys_before)
      # VARIED_PROMPT has len=12 (> 8, uses 16-wide family), so the single replay on 8-wide is strictly the m+1=6 wide redo!
      self.assertGreater(len(VARIED_PROMPT), 8)
      self.assertEqual(m.jit[(True, False, 8, False)].cnt - cnt8_before, 1)

  def test_nvrtc_gqa_prefill_t32_zero_spills(self):
    # Spec §2.4 STOP condition: 27B GQA prefill attention at T_pad=32 (warps=6, keys=32, int8=1) compiles with <=255 regs & 0 B spill.
    from test.unit.test_prefill_early_out import TestGqaAttnEarlyOut
    gqa = nv_attn._gqa_geometry(24, 4, 32, 256, int4=True)
    self.assertEqual(gqa, {"warps": 6, "keys": 32, "int8": 1})
    _, src = _lower_sm86(TestGqaAttnEarlyOut()._gqa_sink(dtypes.uint8, 262144, 32, 6, 32, int8=1, use_toks=True))
    regs, stack = _cubin_regs_stack(self, src)
    self.assertLessEqual(regs, 255)
    self.assertEqual(stack, 0)

if __name__ == "__main__":
  unittest.main()
