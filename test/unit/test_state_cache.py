import os, unittest
from unittest.mock import patch
from tinygrad import Tensor, nn
from tinygrad.helpers import getenv
from tinygrad.llm.model import Transformer, TransformerConfig, SSMConfig, snapshot_nbytes, snapshot_matches, kv_cache_dtype

# T4.67: snapshot_state/restore_state round-trip tests. Tiny synthetic models built directly from a
# TransformerConfig (test_llm_sampling.py's _tiny_model pattern) -- no GGUF needed, only that snapshot+restore
# reproduces the model's OWN state exactly. ATTN_CFG is attention-only (plain TransformerBlock everywhere);
# GDN_CFG mixes one GatedDeltaNetBlock with one attention block (test_llm_server.py's SSM_CFG shape) so a
# single round-trip test exercises both block kinds' snapshot/restore code paths at once.
ATTN_CFG = TransformerConfig(num_blocks=2, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                             vocab_size=32, head_dim=8, rope_theta=10000.0, rope_dim=8, v_head_dim=8, max_context=64)
GDN_CFG = TransformerConfig(num_blocks=2, dim=32, hidden_dim=64, n_heads=2, n_kv_heads=2, norm_eps=1e-5,
                            vocab_size=32, head_dim=16, rope_theta=10000.0, rope_dim=16, v_head_dim=16, max_context=64,
                            ssm=SSMConfig(conv_kernel=4, state_size=8, group_count=2, time_step_rank=4, inner_size=32),
                            ssm_layers=(True, False))

def _tiny_model(cfg:TransformerConfig, seed:int=42) -> Transformer:
  Tensor.manual_seed(seed)
  model = Transformer(cfg)
  Tensor.realize(*nn.state.get_parameters(model))
  return model

def _prime(model:Transformer, tokens:list[int]) -> None:
  """Runs exactly one generate() step so the model's caches + _cached_tokens reflect having fully prefilled
  `tokens` -- the same 'prefill just completed' boundary serve.py snapshots at (model.py's generate(): after
  one decode step, _cached_tokens == the fed prefix, since the just-sampled token hasn't been fed back in yet)."""
  next(model.generate(list(tokens), temperature=0.0))

def _cold(model:Transformer, tokens:list[int], n:int) -> list[int]:
  """A truly cold continuation on the SAME model/weights: resetting _cached_tokens (not the cache buffers
  themselves) forces get_start_pos back to 0, so the next generate() call re-prefills `tokens` from scratch,
  overwriting every live position regardless of prior content -- the same idiom test_llm_server.py's
  test_kv_cache_resume_matches_fresh uses to get a 'fresh' comparison run without a second model instance."""
  model._cached_tokens = []
  return [v for _, v in zip(range(n), model.generate(list(tokens), temperature=0.0))]

class TestSnapshotRestoreRoundTrip(unittest.TestCase):
  def _round_trip(self, cfg:TransformerConfig, state_cache_device:str=""):
    import tinygrad.llm.model as model_mod
    model = _tiny_model(cfg)
    prefix, full = [1, 2, 3], [1, 2, 3, 4, 5]
    _prime(model, prefix)
    with patch.object(model_mod, "STATE_CACHE_DEVICE", state_cache_device):
      snap = model.snapshot_state()
    # T4.99: "" (default, patched here to match the module's own unset default) leaves every clone on the
    # block's own device, byte-identical to pre-T4.99; a real device name (e.g. "CPU:1") means every clone
    # actually left it for there -- same assertion, a different expected device.
    for b, bs in zip(model.blk, snap["blocks"]):
      live_dev = (b.cache_kv if hasattr(b, "cache_kv") else b.conv_state).device
      for t in bs.values(): self.assertEqual(t.device, state_cache_device or live_dev)
    _prime(model, [9, 9, 9, 9])  # unrelated traffic clobbers _cached_tokens and the live caches/GDN state
    model.restore_state(snap)
    got = [v for _, v in zip(range(6), model.generate(list(full), temperature=0.0))]
    self.assertEqual(got, _cold(model, full, 6))

  def test_round_trip_attention_only(self): self._round_trip(ATTN_CFG)
  def test_round_trip_gdn_hybrid(self): self._round_trip(GDN_CFG)
  # T4.99: same round trips, but snapshot_state's clones are parked on a distinct real device (CPU:1) --
  # restore_state must copy each one back to its live buffer's own device before the assign.
  def test_round_trip_attention_only_via_state_cache_device(self): self._round_trip(ATTN_CFG, "CPU:1")
  def test_round_trip_gdn_hybrid_via_state_cache_device(self): self._round_trip(GDN_CFG, "CPU:1")

  def test_deferred_snapshot_gdn_hybrid_matches_sync_after_decode(self):
    # AG.7: stage GDN at the prompt boundary, advance decode 4 more steps (mutating live GDN + extending live KV
    # + advancing _cached_tokens), then finish_snapshot() onto CPU:1 -> bit-identical to sync snapshot_state()
    # and token-identical on restore_state() after unrelated traffic clobbers live caches.
    import numpy as np
    import tinygrad.llm.model as model_mod
    model = _tiny_model(GDN_CFG, seed=11)
    prefix, full = [1, 2, 3], [1, 2, 3, 4, 5]
    gen = model.generate(list(prefix), temperature=0.0)
    next(gen)  # prefill just completed: _cached_tokens == prefix
    with patch.object(model_mod, "STATE_CACHE_DEVICE", "CPU:1"):
      snap_sync = model.snapshot_state()
      staged = model.snapshot_gdn()
      for _ in range(4): next(gen)  # mutates GDN + extends live KV[3:7] + advances _cached_tokens
      self.assertGreater(len(model._cached_tokens), len(prefix))
      snap_defer = model.finish_snapshot(staged)
    gen.close()
    self.assertEqual(snap_defer["tokens"], prefix)
    self.assertEqual(snap_defer["pos"], len(prefix))
    self.assertEqual(len(snap_defer["blocks"]), len(snap_sync["blocks"]))
    for bs_d, bs_s in zip(snap_defer["blocks"], snap_sync["blocks"]):
      self.assertEqual(set(bs_d.keys()), set(bs_s.keys()))
      for k in bs_d:
        self.assertEqual(bs_d[k].device, "CPU:1")
        np.testing.assert_array_equal(bs_d[k].numpy(), bs_s[k].numpy())
    _prime(model, [9, 9, 9, 9])
    model.restore_state(snap_defer)
    got = [v for _, v in zip(range(6), model.generate(list(full), temperature=0.0))]
    self.assertEqual(got, _cold(model, full, 6))

  def test_deferred_snapshot_gdn_jit_no_state_cache_device_no_aliasing(self):
    # AG.12: with STATE_CACHE_DEVICE="" and SNAPSHOT_GDN_JIT=1, finish_snapshot() must clone GDN tensors out
    # of the reusable staging pool so a subsequent snapshot_gdn() cannot overwrite an already-stored snapshot.
    import numpy as np
    import tinygrad.llm.model as model_mod
    from tinygrad.helpers import Context
    model = _tiny_model(GDN_CFG, seed=19)
    conv_a, conv_a_full = [1, 2, 3], [1, 2, 3, 4, 5]
    conv_b, conv_b_full = [7, 8, 9, 10], [7, 8, 9, 10, 11]
    with Context(SNAPSHOT_GDN_JIT=1), patch.object(model_mod, "STATE_CACHE_DEVICE", ""):
      gen_a = model.generate(list(conv_a), temperature=0.0)
      next(gen_a)
      snap_a_ref = model.snapshot_state()
      staged_a = model.snapshot_gdn()
      for _ in range(3): next(gen_a)
      snap_a = model.finish_snapshot(staged_a)
      gen_a.close()
      # Second conversation stages into the SAME reusable pool, mutates live state, and finishes
      gen_b = model.generate(list(conv_b), temperature=0.0)
      next(gen_b)
      snap_b_ref = model.snapshot_state()
      staged_b = model.snapshot_gdn()
      for _ in range(3): next(gen_b)
      snap_b = model.finish_snapshot(staged_b)
      gen_b.close()
    # First snapshot must still hold conversation A's exact values (uncorrupted by conversation B's stage)
    for bs_a, bs_ref in zip(snap_a["blocks"], snap_a_ref["blocks"]):
      for k in bs_a: np.testing.assert_array_equal(bs_a[k].numpy(), bs_ref[k].numpy())
    for bs_b, bs_ref in zip(snap_b["blocks"], snap_b_ref["blocks"]):
      for k in bs_b: np.testing.assert_array_equal(bs_b[k].numpy(), bs_ref[k].numpy())
    self.assertIsNot(snap_a["blocks"][0]["conv_state"].uop.buffer, snap_b["blocks"][0]["conv_state"].uop.buffer)
    # Interleaved restores of both conversations match cold runs token-for-token
    _prime(model, [15, 15, 15])
    model.restore_state(snap_a)
    self.assertEqual([v for _, v in zip(range(6), model.generate(list(conv_a_full), temperature=0.0))], _cold(model, conv_a_full, 6))
    model.restore_state(snap_b)
    self.assertEqual([v for _, v in zip(range(6), model.generate(list(conv_b_full), temperature=0.0))], _cold(model, conv_b_full, 6))

  def _longer_prompt_after_restore(self, cfg:TransformerConfig):
    # a bigger extension than the round-trip test above -- proves the TAIL prefill (not just a trivial
    # 1-2 token continuation) reconstructs the true state, not just something close enough to look right.
    model = _tiny_model(cfg, seed=7)
    prefix, full = [2, 3, 4], [2, 3, 4, 5, 6, 7, 8]
    _prime(model, prefix)
    snap = model.snapshot_state()
    _prime(model, [9, 9, 9, 9, 9])
    model.restore_state(snap)
    got = [v for _, v in zip(range(5), model.generate(list(full), temperature=0.0))]
    self.assertEqual(got, _cold(model, full, 5))

  def test_longer_prompt_after_restore_attention_only(self): self._longer_prompt_after_restore(ATTN_CFG)
  def test_longer_prompt_after_restore_gdn_hybrid(self): self._longer_prompt_after_restore(GDN_CFG)

  def test_restore_rejected_on_mismatched_prefix_falls_back_cold(self):
    # snapshot_matches is pure token-list comparison, independent of block type -- one config covers it;
    # GDN vs attention block-state correctness is already covered by the round-trip tests above.
    model = _tiny_model(ATTN_CFG, seed=3)
    prefix = [1, 2, 3]
    _prime(model, prefix)
    snap = model.snapshot_state()
    mismatched = [1, 2, 9, 9, 9]  # diverges from `prefix` at index 2 -- not an extension of it
    self.assertFalse(snapshot_matches(snap, mismatched))
    # a correct caller never calls restore_state here (see serve.py's find_snapshot) -- plain generate()
    # (whatever unrelated partial-prefix reuse get_start_pos finds on its own) must still match a cold run.
    got = [v for _, v in zip(range(6), model.generate(list(mismatched), temperature=0.0))]
    self.assertEqual(got, _cold(model, mismatched, 6))

class TestSnapshotRestoreRoundTripKVInt4(TestSnapshotRestoreRoundTrip):
  """T4.100: the exact same round trips as TestSnapshotRestoreRoundTrip above (every test method is
  inherited, unmodified), just under KV_INT4=1 -- attention blocks' cache_kv packs to uint8 (two 4-bit
  values/byte) and gets a cache_kv_scale alongside it (model.py's TransformerBlock._init_state); GDN blocks
  (GDN_CFG's one GatedDeltaNetBlock) are untouched by this flag, same as KV_INT8."""
  def setUp(self):
    self._old_env, self._had_env = os.environ.get("KV_INT4", ""), "KV_INT4" in os.environ
    os.environ["KV_INT4"] = "1"
    getenv.cache_clear()  # type: ignore[attr-defined]

  def tearDown(self):
    if self._had_env: os.environ["KV_INT4"] = self._old_env
    else: os.environ.pop("KV_INT4", None)
    getenv.cache_clear()  # type: ignore[attr-defined]

class TestSnapshotNbytes(unittest.TestCase):
  def test_matches_hand_computed_size_and_grows_with_longer_prefix(self):
    model = _tiny_model(ATTN_CFG, seed=1)
    _prime(model, [1, 2, 3])
    self.assertEqual(len(model._cached_tokens), 3)
    n3 = snapshot_nbytes(model.snapshot_state())
    # cache_kv shape is (2, B=1, n_kv_heads, pos, head_dim) per attention block -- see TransformerBlock._init_state
    per_block = 2 * 1 * ATTN_CFG.n_kv_heads * 3 * ATTN_CFG.head_dim * kv_cache_dtype().itemsize
    self.assertEqual(n3, per_block * ATTN_CFG.num_blocks)
    self.assertGreater(n3, 0)

    _prime(model, [1, 2, 3, 4, 5])
    n5 = snapshot_nbytes(model.snapshot_state())
    self.assertGreater(n5, n3)

  def test_gdn_block_contributes_a_position_independent_amount(self):
    # conv_state/recurrent_state are fixed-size accumulators, not position-indexed (GatedDeltaNetBlock._init_state)
    # -- unlike an attention block's KV slice, a longer prefix must NOT grow the GDN block's own contribution.
    model = _tiny_model(GDN_CFG, seed=1)
    _prime(model, [1, 2])
    gdn_bytes = sum(snapshot_nbytes(bs) for bs in model.snapshot_state()["blocks"] if "conv_state" in bs)
    self.assertGreater(gdn_bytes, 0)
    _prime(model, [1, 2, 3, 4, 5])
    gdn_bytes2 = sum(snapshot_nbytes(bs) for bs in model.snapshot_state()["blocks"] if "conv_state" in bs)
    self.assertEqual(gdn_bytes, gdn_bytes2)

  def test_unchanged_by_state_cache_device(self):
    # T4.99: STATE_CACHE_DEVICE only changes WHERE the clones live, never their shape/dtype -- the byte count
    # serve.py's LRU cap sizes against must be identical either way.
    import tinygrad.llm.model as model_mod
    model = _tiny_model(ATTN_CFG, seed=1)
    _prime(model, [1, 2, 3])
    local = snapshot_nbytes(model.snapshot_state())
    with patch.object(model_mod, "STATE_CACHE_DEVICE", "CPU:1"):
      remote = snapshot_nbytes(model.snapshot_state())
    self.assertEqual(local, remote)

class TestSnapshotGdnJit(unittest.TestCase):
  def test_warmup_captures_and_warm_snapshot_gdn_has_zero_eager_launches(self):
    # AG.12: warmup() captures ("snapshot_gdn",), leaves pool free, and a warm snapshot_gdn() runs only the JIT
    # with zero eager run_linear calls and zero _apply_map_to_tensors live-graph walks.
    import tinygrad.tensor as tensor_mod
    import tinygrad.engine.jit as jit_mod
    from tinygrad.helpers import Context
    model = _tiny_model(GDN_CFG, seed=23)
    with Context(SNAPSHOT_GDN_JIT=1):
      model.warmup()
      self.assertIn(("snapshot_gdn",), model.spec_jit)
      self.assertFalse(model._gdn_stage_busy)
      _prime(model, [1, 2, 3])
      orig_apply, orig_eager, orig_jit = tensor_mod._apply_map_to_tensors, tensor_mod.run_linear, jit_mod.run_linear
      walks, eager_runs, jit_runs = [0], [0], [0]
      def counted_apply(*a, **kw):
        walks[0] += 1
        return orig_apply(*a, **kw)
      def counted_eager(*a, **kw):
        eager_runs[0] += 1
        return orig_eager(*a, **kw)
      def counted_jit(*a, **kw):
        jit_runs[0] += 1
        return orig_jit(*a, **kw)
      tensor_mod._apply_map_to_tensors, tensor_mod.run_linear, jit_mod.run_linear = counted_apply, counted_eager, counted_jit
      try: staged = model.snapshot_gdn()
      finally: tensor_mod._apply_map_to_tensors, tensor_mod.run_linear, jit_mod.run_linear = orig_apply, orig_eager, orig_jit
      self.assertEqual(walks[0], 0)
      self.assertEqual(eager_runs[0], 0)
      self.assertEqual(jit_runs[0], 1)
      self.assertTrue(model._gdn_stage_busy)
      model.release_staged_snapshot(staged)
      self.assertFalse(model._gdn_stage_busy)

  def test_pool_busy_guard_prevents_overlap_and_releases_on_error(self):
    # AG.12: overlapping snapshot_gdn() calls raise before overwriting the pool; release_staged_snapshot()
    # (idempotent) and finish_snapshot() error paths always clear the busy flag so later requests recover.
    import numpy as np
    from tinygrad.helpers import Context
    model = _tiny_model(GDN_CFG, seed=29)
    with Context(SNAPSHOT_GDN_JIT=1):
      _prime(model, [1, 2, 3])
      staged1 = model.snapshot_gdn()
      conv1 = staged1["gdn"][0]["conv_state"].numpy().copy()
      _prime(model, [9, 9, 9])
      with self.assertRaises(AssertionError): model.snapshot_gdn()
      # The failed overlapping call must not have clobbered staged1's pooled buffers
      np.testing.assert_array_equal(staged1["gdn"][0]["conv_state"].numpy(), conv1)
      model.release_staged_snapshot(staged1)
      model.release_staged_snapshot(staged1)  # idempotent
      self.assertFalse(model._gdn_stage_busy)
      staged2 = model.snapshot_gdn()
      # Simulated MemoryError inside finish_snapshot must still release _gdn_stage_busy
      with patch.object(Tensor, "clone", side_effect=MemoryError("oom")):
        with self.assertRaises(MemoryError): model.finish_snapshot(staged2)
      self.assertFalse(model._gdn_stage_busy)
      staged3 = model.snapshot_gdn()
      model.release_staged_snapshot(staged3)

  def test_snapshot_gdn_jit_off_fallback_and_attention_only(self):
    # AG.12: SNAPSHOT_GDN_JIT=0 skips warmup capture and falls back to independent eager clones;
    # attention-only models (no GDN blocks) skip the JIT cleanly under SNAPSHOT_GDN_JIT=1.
    import numpy as np
    from tinygrad.helpers import Context
    model = _tiny_model(GDN_CFG, seed=31)
    with Context(SNAPSHOT_GDN_JIT=0):
      model.warmup()
      self.assertNotIn(("snapshot_gdn",), model.spec_jit)
      _prime(model, [1, 2, 3])
      ref = model.snapshot_state()
      s1 = model.snapshot_gdn()
      _prime(model, [4, 5, 6])
      s2 = model.snapshot_gdn()  # eager fallback allocates fresh buffers: no busy assert
      self.assertFalse(model._gdn_stage_busy)
      np.testing.assert_array_equal(s1["gdn"][0]["conv_state"].numpy(), ref["blocks"][0]["conv_state"].numpy())
      self.assertIsNot(s1["gdn"][0]["conv_state"].uop.buffer, s2["gdn"][0]["conv_state"].uop.buffer)
    attn = _tiny_model(ATTN_CFG, seed=37)
    with Context(SNAPSHOT_GDN_JIT=1):
      attn.warmup()
      self.assertNotIn(("snapshot_gdn",), attn.spec_jit)
      _prime(attn, [1, 2, 3])
      staged = attn.snapshot_gdn()
      self.assertEqual(staged["gdn"], {})
      self.assertFalse(attn._gdn_stage_busy)
      snap = attn.finish_snapshot(staged)
      self.assertEqual(snap["tokens"], [1, 2, 3])

if __name__ == '__main__':
  unittest.main()
