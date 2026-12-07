"""Q4.28: warm-start ~30 s speedup tests:
(1) engine/realize.py lower_and_compile: direct structural PROGRAM swap == old linear.substitute(...) by UOp identity.
"""
import unittest
from tinygrad import Tensor
from tinygrad.uop.ops import Ops, UOp
from tinygrad.engine import realize as eng_realize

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

if __name__ == "__main__": unittest.main()
