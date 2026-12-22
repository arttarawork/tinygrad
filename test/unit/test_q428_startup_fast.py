"""Q4.28: warm-start ~30 s speedup tests:
(1) engine/realize.py lower_and_compile: direct structural PROGRAM swap == old linear.substitute(...) by UOp identity.
(2) schedule/prepare.py fix_store_hazard + schedule/indexing.py realize_store_after_src: mechanical CHECK_STORE_HAZARD_GATE=1
    proof across real Qwen4 schedules (decode forward, prefill chunk, speculative VERIFY + adopt, snapshot/restore) plus
    explicit in-place movement-op / WAR diamond hazard unit cases.
"""
import pathlib, tempfile, unittest
import numpy as np
from tinygrad import Tensor, Context
from tinygrad.uop.ops import Ops, UOp
from tinygrad.engine import realize as eng_realize
from tinygrad.schedule import indexing as sched_indexing
from tinygrad.llm.model import Transformer
from test.unit.test_qwen4_core import build_gguf, MAX_CTX, VOCAB

class TestLowerAndCompileDirectSwap(unittest.TestCase):
  """Q4.28 #1: lower_and_compile produces the exact same UOp graph as the old nested substitute, without walking Ops.PROGRAM."""
  def test_direct_swap_matches_old_substitute_exact_uop(self):
    # Build a multi-kernel Ops.LINEAR containing fresh SINK calls, a COPY call, and an already-compiled PROGRAM call
    a = Tensor.randn(16, 16).realize()
    b = Tensor.randn(16, 16).realize()
    out = ((a + b).contiguous() * (a - b).contiguous()).sum()
    lin = out.linear_with_vars()[0]
    # Run lower_and_compile (uses new direct _swap)
    got = eng_realize.lower_and_compile(lin)
    # Build reference using the exact old substitute formula against to_program_cache
    ar = {c: a_ for c in lin.toposort() if c.op is Ops.CALL and (a_ := eng_realize._get_call_to_compile(c)) is not None}
    self.assertGreater(len(ar), 0)
    keys = {c: eng_realize.to_program_key(*a_) for c, a_ in ar.items()}
    want = lin.substitute(
      {c: c.replace(src=(c.src[0].substitute({a_[0]: eng_realize.to_program_cache[keys[c]]}), *c.src[1:])) for c, a_ in ar.items()},
      name="precompile kernels")
    self.assertIs(got, want)
    # Calling lower_and_compile a second time on already-compiled PROGRAMs is an O(N) no-op
    self.assertIs(eng_realize.lower_and_compile(got), got)

  def test_nested_custom_function_graph_swap(self):
    """Ops.CUSTOM_FUNCTION('hcq', src=(sink,)) and nested Ops.CUSTOM_FUNCTION('graph', src=(sub_linear,)) swap identically."""
    a = Tensor.randn(8, 8).realize()
    lin = (a + 1.0).linear_with_vars()[0]
    calls = [c for c in lin.src if c.op is Ops.CALL and eng_realize._get_call_to_compile(c) is not None]
    self.assertTrue(calls)
    c0 = calls[0]
    hcq_c = c0.replace(src=(UOp(Ops.CUSTOM_FUNCTION, src=(c0.src[0],), arg="hcq"), *c0.src[1:]))
    for outer, enter in ((UOp(Ops.LINEAR, src=(c0, hcq_c)), False),
                         (UOp(Ops.LINEAR, src=(c0, UOp(Ops.CALL, src=(UOp(Ops.CUSTOM_FUNCTION, src=(UOp(Ops.LINEAR, src=(hcq_c,)),),
                                                                          arg="graph"), *c0.src[1:])))), True)):
      got = eng_realize.lower_and_compile(outer)
      ar = {c: a_ for c in outer.toposort() if c.op is Ops.CALL and (a_ := eng_realize._get_call_to_compile(c)) is not None}
      self.assertEqual(len(ar), 2)
      keys = {c: eng_realize.to_program_key(*a_) for c, a_ in ar.items()}
      want = outer.substitute(
        {c: c.replace(src=(c.src[0].substitute({a_[0]: eng_realize.to_program_cache[keys[c]]}), *c.src[1:])) for c, a_ in ar.items()},
        name="precompile kernels", enter_calls=enter)
      self.assertIs(got, want)

class TestStoreHazardGateProof(unittest.TestCase):
  """Q4.28 #2: mechanical proof via CHECK_STORE_HAZARD_GATE=1 that gated and unbounded walks agree on every STORE."""
  tmp: tempfile.TemporaryDirectory
  path: pathlib.Path

  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.path = pathlib.Path(cls.tmp.name) / "qwen4_tiny.gguf"
    build_gguf(cls.path, np.random.default_rng(7))

  @classmethod
  def tearDownClass(cls): cls.tmp.cleanup()

  def test_explicit_inplace_and_war_hazards(self):
    """Explicit permute, flip, overlapping shrink, chained AFTER+permute, and double-diamond WAR hazards all match old==new."""
    sched_indexing._store_hazard_checked[:] = [0, 0]
    with Context(CHECK_STORE_HAZARD_GATE=1):
      # 1. In-place permute hazard
      x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).realize()
      want = x.numpy().T.copy()
      x.assign(x.T).realize()
      np.testing.assert_array_equal(x.numpy(), want)
      # 2. In-place flip hazard
      y = Tensor(np.arange(16, dtype=np.float32)).realize()
      want_y = y.numpy()[::-1].copy()
      y.assign(y.flip(0)).realize()
      np.testing.assert_array_equal(y.numpy(), want_y)
      # 3. Overlapping shrink hazard
      z = Tensor(np.arange(10, dtype=np.float32)).realize()
      want_z = z.numpy().copy()
      want_z[1:9] = want_z[0:8]
      z[1:9].assign(z[0:8]).realize()
      np.testing.assert_array_equal(z.numpy(), want_z)
      # 4. Double-diamond reduce WAR hazard (TestAssign.test_assign_double_diamond_reduce)
      a = Tensor.full((4, 4), 1.0).contiguous().realize()
      a.assign(a.sum(0, keepdim=True).expand(4, 4) + a.sum(1, keepdim=True).expand(4, 4)).realize()
      np.testing.assert_array_equal(a.numpy(), np.full((4, 4), 8.0, dtype=np.float32))
    self.assertGreater(sched_indexing._store_hazard_checked[0], 0)
    self.assertGreater(sched_indexing._store_hazard_checked[1], 0)

  def test_qwen4_real_schedules_mechanical_proof(self):
    """Exercise CHECK_STORE_HAZARD_GATE=1 across Qwen4 prefill chunk, T=1 decode, speculative VERIFY+adopt, and snapshot/restore."""
    rng = np.random.default_rng(19)
    ids = rng.integers(0, VOCAB, 10).tolist()
    sched_indexing._store_hazard_checked[:] = [0, 0]
    with Context(CHECK_STORE_HAZARD_GATE=1, GDN_CHUNK=4):
      model = Transformer.from_gguf(self.path, MAX_CTX)[0]
      # 1. Chunked prefill + T=1 decode (generate) + full & deferred snapshot/restore
      ga = model.generate(list(ids))
      first = next(ga)
      snap = model.snapshot_state()
      snap_def = model.finish_snapshot(model.snapshot_gdn())
      rest = [next(ga) for _ in range(2)]
      gen_out = [first, *rest]
      # 2. Restore snapshot + continue generation (run 1 dummy step first to init states, matching test_qwen4_core)
      model2 = Transformer.from_gguf(self.path, MAX_CTX)[0]
      list(zip(range(2), model2.generate(list(ids[::-1]))))
      model2.restore_state(snap)
      self.assertEqual([tok for _, tok in zip(range(2), model2.generate(list(ids) + [first]))], rest)
      model2.restore_state(snap_def)
      self.assertEqual([tok for _, tok in zip(range(2), model2.generate(list(ids) + [first]))], rest)
      # 3. Speculative generate (DRAFT + VERIFY + partial/full accept + _adopt_step)
      with Context(MTP=1):
        model3 = Transformer.from_gguf(self.path, MAX_CTX)[0]
        spec_out = [tok for _, tok in zip(range(4), model3.speculative_generate(list(ids), k=2, temperature=0.0))]
      self.assertEqual(spec_out[:3], gen_out)
    # Mechanical non-vacuity check: hundreds of real STOREs verified in both passes
    self.assertGreater(sched_indexing._store_hazard_checked[0], 50)
    self.assertGreater(sched_indexing._store_hazard_checked[1], 50)

if __name__ == "__main__": unittest.main()
