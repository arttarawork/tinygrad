import contextlib, itertools, re, sys, unittest
from unittest import mock
from tinygrad import Tensor, nn
from tinygrad.uop.ops import Ops
from tinygrad.llm.model import Transformer, TransformerConfig

def _tiny_model():
  Tensor.manual_seed(42)
  model = Transformer(TransformerConfig(num_blocks=2, dim=32, hidden_dim=64, n_heads=4, n_kv_heads=2, norm_eps=1e-5,
                                        vocab_size=100, head_dim=8, rope_theta=10000.0, rope_dim=8, v_head_dim=8, max_context=32))
  Tensor.realize(*nn.state.get_parameters(model))
  return model

class TestGreedySampling(unittest.TestCase):
  def _forward_linear(self, temperature):
    linear, _ = _tiny_model().forward(Tensor([[1]], dtype="int32"), 0, temperature).linear_with_vars()
    return linear

  def test_greedy_has_no_rng_kernels(self):
    self.assertFalse(any(u.op is Ops.THREEFRY for u in self._forward_linear(None).toposort()))
    self.assertTrue(any(u.op is Ops.THREEFRY for u in self._forward_linear(Tensor([0.7])).toposort()))

  def test_greedy_matches_old_temp0(self):
    # old temp=0 path (logits/1e-12 - gumbel noise) must pick the same token as plain argmax (up to exact-tie logits)
    model = _tiny_model()
    tok = Tensor([[1]], dtype="int32")
    self.assertEqual(model.forward(tok, 0, None).item(), model.forward(tok, 0, Tensor([0.0])).item())

  def test_no_recapture_across_temperature_switch(self):
    model = _tiny_model()
    def take(n, temp): return [t for _, t in zip(range(n), model.generate([1, 2, 3], temperature=temp))]
    a = take(4, 0.0)
    caps = {k: j.captured for k, j in model.jit.items()}
    self.assertIsNotNone(caps[(False, False, None, False)])  # greedy rollout was jitted
    take(4, 0.7)
    b = take(4, 0.0)
    self.assertEqual(a, b)  # greedy is deterministic and unaffected by sampled runs
    # the sampled run captured its own jits and did not recapture the greedy ones
    # (jit entries are now created lazily, T4.12 -- a key absent from `caps` just wasn't hit yet)
    for k, j in model.jit.items():
      if caps.get(k) is not None: self.assertIs(j.captured, caps[k])
    self.assertIsNotNone(model.jit[(False, False, None, False)].captured)

class TestPrefillFamilySampling(unittest.TestCase):
  """T4.139: the pruned prefill family samples every request's first token; its Gumbel draw must advance Tensor.rand's counter on every
  replay -- a pruned draw repeated the capture's noise, so a prompt at temperature 1.0 got the same first token every time."""
  def test_first_token_draw_advances_every_request(self):
    model = _tiny_model()
    dev = model.blk[-1].device
    def first(prompt):
      before = Tensor._device_rng_counters[dev].tolist()[0]
      tok = next(model.generate(prompt, temperature=1.0))  # the prefill chunk's own draw, no decode step
      return tok, Tensor._device_rng_counters[dev].tolist()[0] - before
    got = [first([1, 2, 3]) for _ in range(6)] + [first([4, 5, 6]) for _ in range(2)]
    self.assertEqual([d for _, d in got], [100] * 8)  # one vocab-sized draw per request
    self.assertGreater(len({t for t, _ in got[:6]}), 1, got)

if __name__ == '__main__':
  unittest.main()


class TestMinPSampling(unittest.TestCase):
  """T4.85: min-p drops the tail below min_p x top probability; the top token always survives; min_p=0 leaves the tail reachable."""
  def test_tail_never_sampled_with_min_p(self):
    from tinygrad.llm.model import sample_logits
    logits = Tensor([[6.0, 5.9, -4.0, -4.0]]).expand(64, 4).contiguous()   # two near-ties on top, two tokens ~1e-4 of the top
    ids = sample_logits(logits, Tensor([1.0]), min_p=0.5).numpy().ravel().tolist()
    self.assertTrue(set(ids) <= {0, 1}, ids)
    self.assertEqual(sample_logits(logits, Tensor([1.0]), min_p=1.0).numpy().ravel().tolist(), [0]*64)   # only the top survives
    ids0 = sample_logits(Tensor([[0.0, 0.0, 0.0, 0.0]]).expand(256, 4).contiguous(), Tensor([1.0]), min_p=0.0).numpy().ravel().tolist()
    self.assertEqual(set(ids0), {0, 1, 2, 3})   # uniform logits, no cut: every token reachable


class TestMinPMaskLogDomain(unittest.TestCase):
  """T4.125c: `scaled >= scaled.max() + log(min_p)` (the mask sample_logits uses now) must select exactly the same
  tokens as the softmax-based mask it replaced, `probs >= probs.max() * min_p` (softmax is monotone in `scaled`
  and its normalizer cancels out of the ratio -- these are the same test by construction, not by luck) -- checked
  on random logits that include ties, -inf entries (what a presence penalty or a vocab mask produces) and both
  very small and very large temperatures."""
  def test_new_mask_matches_old_softmax_mask(self):
    import math
    import numpy as np
    rng = np.random.default_rng(125)
    for min_p in (1e-6, 0.1, 0.5, 0.9, 1.0):
      for temperature in (1e-3, 0.6, 1.0, 5.0, 100.0):
        logits_np = rng.normal(size=(16, 37)).astype(np.float32)
        logits_np[:, 2] = -np.inf                 # a masked-out token (presence penalty / vocab mask)
        logits_np[0, 3] = logits_np[0, 4] = 10.0   # an explicit tie at the top of row 0
        logits = Tensor(logits_np)
        temp_t = Tensor([temperature])
        scaled = logits / temp_t.maximum(1e-12)
        probs = scaled.softmax(-1)
        old_mask = (probs >= probs.max(-1, keepdim=True) * min_p).numpy()
        new_mask = (scaled >= scaled.max(-1, keepdim=True) + math.log(min_p)).numpy()
        np.testing.assert_array_equal(old_mask, new_mask, err_msg=f"min_p={min_p} temperature={temperature}")
        # the top token always survives, every row, under both masks
        top = logits_np.argmax(-1)
        self.assertTrue(old_mask[np.arange(16), top].all())
        self.assertTrue(new_mask[np.arange(16), top].all())
        # the tied pair at row 0's top both survive (a tie is not accidentally broken by the log-domain rewrite)
        self.assertTrue(old_mask[0, 3] and old_mask[0, 4] and new_mask[0, 3] and new_mask[0, 4])


class TestNVSampleKernels(unittest.TestCase):
  """T4.146: kernels/nv_sample.py -- the head's pick as head_max_nv / head_draw_nv / head_pick_nv -- EXECUTED on the PYTHON emulator (the
  xor shuffle swapped for a block-shared exchange) against the generic graph forward() builds (argmax; (temp > 0).where(sample_logits,
  argmax)), from the same logits and, after the same Tensor.manual_seed, the same Tensor.rand_like uniforms: the ids must be EQUAL, so
  the distribution is the generic one. Ties at the top, -inf entries, a vocabulary that is not a multiple of a block (2048) and one that
  is, the head gemv's split-K partials or plain logits, two rows, temperatures 0 / 0.7 / 1.3, min_p 0 / 0.05 / 0.5, several seeds."""
  _slot = itertools.count(400)

  @classmethod
  def _emulated_xor(cls, val, off:int):
    from tinygrad import UOp, dtypes
    from tinygrad.dtype import AddrSpace
    from tinygrad.uop.ops import AxisType
    from tinygrad.llm.kernels import nv_sample
    if not any(u.op is Ops.RANGE and u.arg[-1] is AxisType.WARP for u in val.toposort()): return val  # the same in every lane
    lane, warp = UOp.range(32, -1, AxisType.WARP), UOp.range(nv_sample.WARPS, 1, AxisType.LOCAL)
    tid = warp * 32 + lane
    buf = UOp.placeholder((nv_sample.THREADS,), dtypes.float32, slot=next(cls._slot), addrspace=AddrSpace.LOCAL)
    return buf.after(buf[tid].store(val))[tid + off - (tid // off) % 2 * (2 * off)].load()  # tid ^ off, z3-boundable

  @contextlib.contextmanager
  def _emulated(self):
    from tinygrad.llm.kernels import nv_sample
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(nv_sample, "_xor", self._emulated_xor))
      for n in ("_head_max_kernel", "_head_draw_kernel", "_head_pick_kernel", "_radix_pass_kernel", "_spec_norm_kernel", "_spec_resid_kernel",
                "_spec_finish_kernel"):  # uncached: the emulated shuffle built in
        stack.enter_context(mock.patch.object(nv_sample, n, getattr(nv_sample, n).__wrapped__))
      yield

  @staticmethod
  def _logits(rows:int, vocab:int, C:int, seed:int):
    import numpy as np
    rng = np.random.default_rng(seed)
    parts = (rng.standard_normal((rows, vocab, max(C, 1))) * 1.5).astype(np.float32)
    parts[0, [7, vocab - 3], :] = parts[0].max() + 1  # a tie at the top of row 0: the first index wins
    parts[:, 11, 0] = -np.inf  # -inf entries (a presence penalty / vocab mask shape)
    return parts if C else parts[..., 0]

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_ids_equal_the_generic_pick(self):
    from tinygrad.llm.model import sample_logits
    from tinygrad.llm.kernels.nv_sample import nv_sample
    for (rows, vocab, C), seed in itertools.product(((2, 3000, 3), (1, 4096, 0)), range(3)):
      src = Tensor(self._logits(rows, vocab, C, seed), device="PYTHON")
      logits = src.sum(-1) if C else src
      for temp, min_p in ((None, 0.0), (0.0, 0.05), (0.7, 0.0), (0.7, 0.05), (1.3, 0.5)):
        with self.subTest(rows=rows, vocab=vocab, C=C, seed=seed, temp=temp, min_p=min_p):
          t = None if temp is None else Tensor([temp], device="PYTHON")
          Tensor.manual_seed(100 + seed)
          want = (logits.argmax(-1, keepdim=True) if t is None else
                  (t > 0).reshape(1, 1).where(sample_logits(logits, t, min_p), logits.argmax(-1, keepdim=True))).numpy()
          Tensor.manual_seed(100 + seed)
          with self._emulated(): got = nv_sample(logits, t, min_p, src if C else None).numpy()
          self.assertEqual(got.dtype, want.dtype)
          self.assertEqual(got.tolist(), want.tolist())
          if temp is None: self.assertEqual(got[0, 0], 7)  # the tie at the top of row 0

  def test_rng_counter_advance_matches_sample_logits(self):
    # T4.139's counter logic: one vocab-sized Tensor.rand_like per draw, as sample_logits (graphs built, never run)
    from tinygrad.llm.model import sample_logits
    from tinygrad.llm.kernels.nv_sample import nv_sample
    logits = Tensor.empty(1, 4096)
    def advance(fn) -> int:
      Tensor.manual_seed(5)
      fn(logits, Tensor([0.7]), 0.05)
      return Tensor._device_rng_counters[logits.device].tolist()[0]
    self.assertEqual(advance(nv_sample), advance(sample_logits))

  def test_render_at_27b(self):
    # the 27B head (248320 logits, the Q6_K gemv's 5 split-K partials) on sm_86 source: 122 blocks of 256 threads for the sum + block argmax
    # and for the draw, one 256-thread block for the pick; greedy-only: no draw kernel and no uniforms
    from tinygrad.llm.kernels.nv_sample import nv_sample
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_llm_nv_gdn_prep import TestNvrtcRegisters
    for temp in (Tensor.empty(1), None):
      tok = nv_sample(Tensor.empty(1, 248320), temp, 0.05, Tensor.empty(1, 248320, 5))
      calls = [u.src[0] for u in tok.uop.toposort() if u.op is Ops.CALL and u.src[0].arg.name.startswith("head_")]
      self.assertEqual([c.arg.name for c in calls], ["head_max_nv", "head_draw_nv", "head_pick_nv"][::1 if temp is not None else 2])
      self.assertEqual(any(u.op is Ops.THREEFRY for u in tok.uop.toposort()), temp is not None)
      for sink in calls:
        with self.subTest(kernel=sink.arg.name, sampled=temp is not None):
          src = _render_cuda(sink)
          self.assertIn("__launch_bounds__(256)", src)
          self.assertEqual(re.findall(r"blockIdx\.[xyz]; /\* (\d+) \*/", src), [] if sink.arg.name == "head_pick_nv" else ["122"])
          try: regs, stack = TestNvrtcRegisters._attrs(src)  # docker nvrtc lane; 11-01: 40 / 45 / 35 registers, no stack
          except Exception as e: self.skipTest(f"nvrtc lane unavailable: {e!r}")
          self.assertEqual(stack, 0)

  def test_forward_takes_the_kernels_under_the_gate(self):
    # model.py's wiring, scheduled only (the gate mocked open on CPU): the pick is the head_* kernels -- no generic vocab-wide argmax reduce
    # left -- and the sampled family still draws its uniforms (THREEFRY); a presence penalty keeps the generic graph
    from tinygrad.uop.ops import KernelInfo
    def names(temperature, penalty=None) -> list[str]:
      model = _tiny_model()
      if penalty is not None: model.penalty_mask = Tensor.zeros(1, 100).contiguous().realize()
      with mock.patch("tinygrad.llm.model.nv_sample_ok", return_value=True):
        linear, _ = model.forward(Tensor([[1]], dtype="int32"), 0, temperature, presence_penalty=penalty).linear_with_vars()
      calls = [u.src[0] for u in linear.src if u.op is Ops.CALL]
      return [c.arg.name for c in calls if isinstance(c.arg, KernelInfo) and c.arg.name.startswith("head_")], \
             any(u.op is Ops.THREEFRY for u in linear.toposort())
    self.assertEqual(names(Tensor([0.7])), (["head_max_nv", "head_draw_nv", "head_pick_nv"], True))
    self.assertEqual(names(None), (["head_max_nv", "head_pick_nv"], False))
    self.assertEqual(names(Tensor([0.7]), Tensor([1.5]))[0], [])

class TestNVSampleFilter(unittest.TestCase):
  """Q4.8a: nv_sample_filtered (head_max_nv, 16 radix_pass_nv, head_draw_nv with the top_k / top_p cut, head_pick_nv) EXECUTED on the
  PYTHON emulator against forward()'s generic graph ((temp > 0).where(sample_logits(.., filt), argmax)) from the same uniforms, on flat
  logits where the cut decides the pick (the unfiltered draw differs). top_k counts are exact; the top_p masses are summed in another order,
  so a top_p cut within float rounding of its target could differ (not hit here). ~2 min per case on the emulator: one case per test."""
  def _check(self, top_k:int, top_p:float):
    import numpy as np
    from tinygrad.llm.model import sample_logits, split_temp
    from tinygrad.llm.kernels.nv_sample import nv_sample_filtered
    src = Tensor((np.random.default_rng(0).standard_normal((2, 2048, 2)) * 0.4).astype(np.float32), device="PYTHON")
    logits = src.sum(-1)
    t3 = Tensor([1.0, top_k, top_p], device="PYTHON").realize()
    t, filt = split_temp(t3)
    Tensor.manual_seed(7)
    want = (t > 0).reshape(1, 1).where(sample_logits(logits, t, 0.0, filt), logits.argmax(-1, keepdim=True)).numpy()
    Tensor.manual_seed(7)
    unfiltered = sample_logits(logits, t, 0.0).numpy()
    Tensor.manual_seed(7)
    with TestNVSampleKernels()._emulated(): got = nv_sample_filtered(logits, t3, 0.0, src).numpy()
    self.assertEqual(got.dtype, want.dtype)
    self.assertEqual(got.tolist(), want.tolist())
    self.assertNotEqual(got.tolist(), unfiltered.tolist())  # the cut changed the pick

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_top_k(self): self._check(3, 1.0)
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_top_p(self): self._check(0, 0.3)
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_top_k_then_top_p(self): self._check(50, 0.2)

  def test_every_parameter_bound(self):
    from tinygrad.llm.kernels.nv_sample import nv_sample_filtered
    tok = nv_sample_filtered(Tensor.empty(1, 248320), Tensor.empty(3), 0.05, Tensor.empty(1, 248320, 5))
    calls = [u.src[0] for u in tok.uop.toposort() if u.op is Ops.CALL and u.src[0].arg.name.endswith("_nv")]
    self.assertEqual(sorted(c.arg.name for c in calls), sorted(["head_max_nv", "head_draw_nv", "head_pick_nv"] + ["radix_pass_nv"] * 16))
    from test.unit.test_qwen4_decode_glue import _bound_globals
    def n_params(sink) -> int: return len([u for u in sink.toposort() if u.op is Ops.PARAM])
    for sink in {(c.arg.name, n_params(c)): c for c in calls}.values():  # each kernel and radix variant (3 / 6 / 7 parameters) once
      n = n_params(sink)
      with self.subTest(kernel=sink.arg.name, params=n): self.assertEqual(_bound_globals(sink), tuple(range(n)))

class TestNVSpecAccept(unittest.TestCase):
  """Q4.13: nv_spec_accept (head_max_nv, 16 radix_pass_nv, 2 spec_norm_nv, spec_resid_nv, spec_finish_nv) EXECUTED on the PYTHON emulator
  against the generic spec_accept_tensor (on CPU) from the same explicit uniforms: (m, final) must be EQUAL. Each case forces one branch:
  full accept, a reject at 0 / in the middle, a draft outside the top_k cut, the zero-residual fallback (p == q, no cut), top_p cutting
  inside top_k; vocabularies of one and two blocks (2048, 4096), k = 1, 2, 3."""
  def _check(self, vocab:int, k:int, top_k:int, top_p:float, case:str, B:int=1, shift:float=0.0) -> tuple[list, list]:
    import numpy as np
    from tinygrad.llm.model import spec_accept_tensor
    from tinygrad.llm.kernels.nv_sample import nv_spec_accept
    rng = np.random.default_rng(vocab + k)
    p = (rng.standard_normal((B, k + 1, vocab)) * 0.4 + shift).astype(np.float32)
    q = p[:, :k].copy() if case == "fallback" else (rng.standard_normal((B, k, vocab)) * 0.4).astype(np.float32)
    d = p[:, :k].argmax(-1).astype(np.int32)  # p's mode: in every cut, p(d) > q(d) -> accepted at u = 0.5
    ua = np.full((B, k), 0.5, np.float32)
    rej = {"reject0": 0, "middle": 1, "outside": 0, "top_p": 0}.get(case)
    if case in ("reject0", "middle"): q[:, rej, d[:, rej]] += 8.0  # q(d) ~0.6 >> p(d): rejected at u = 0.5
    if case == "outside": d[:, 0] = p[:, 0].argmin(-1)  # outside the top_k cut: lp = -inf, rejected even at u ~ 0
    if case == "top_p": d[:, 0] = np.argsort(-p[:, 0], -1)[:, 30]  # inside top_k = 50, outside the top_p = 0.2 nucleus
    if case in ("outside", "top_p"): ua[:] = 1e-9
    us = rng.random((B, k + 1, vocab)).astype(np.float32)
    def run(dev:str, nv:bool):
      t3 = Tensor([1.0, top_k, top_p], device=dev).realize()
      a = [Tensor(x, device=dev) for x in (d, q, p)]
      m, f = (nv_spec_accept(*a, t3, Tensor(ua, device=dev), Tensor(us, device=dev)) if nv else
              spec_accept_tensor(*a, t3[:1], Tensor(ua, device=dev), Tensor(us, device=dev), filt=t3[1:]))
      return m.numpy().tolist(), f.numpy().tolist()
    want = run("CPU", False)
    with TestNVSampleKernels()._emulated(): got = run("PYTHON", True)
    self.assertEqual(got, want)
    m = got[0][0]
    self.assertEqual(m, {"reject0": 0, "middle": 1, "outside": 0, "top_p": 0}.get(case, k), case)
    if case == "fallback": self.assertEqual(got[1][0][:k], p[0, :k].argmax(-1).tolist())  # the all-zero residual: argmax p
    return got

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_full_accept(self): self._check(2048, 2, 50, 0.9, "full")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_reject_at_0(self): self._check(4096, 1, 0, 0.5, "reject0")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_reject_in_middle(self): self._check(2048, 3, 20, 0.95, "middle")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_draft_outside_top_k(self): self._check(4096, 2, 3, 1.0, "outside")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_zero_residual_fallback(self): self._check(2048, 2, 0, 1.0, "fallback")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_top_p_inside_top_k(self): self._check(2048, 1, 50, 0.2, "top_p")
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_negative_logits_filter_off(self):
    # every logit < 0 (the ordered keys' negative half) and a filter that is present but off (top_k 0, top_p 1): nothing is clipped, so the
    # draft at row 1 (q(d) ~0.6 >> p(d)) is rejected and the redraw ranges over the whole vocabulary, equal to the generic graph
    self._check(3000, 2, 0, 1.0, "middle", shift=-30.0)

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_statistical_marginal_matches_filtered_p(self):
    # Leviathan's theorem on the new path: drafts d ~ q, the token emitted at the drafted position (d if accepted, else the correction) is
    # distributed as the FILTERED p (top_k 3 of 5 here), whatever q is. B trials batched over the leading dim, 5-token vocabulary, k = 1; the
    # emulator costs ~0.33 s per trial, so B = 400 (~2 min) on 32-thread blocks (the kernels read the module's geometry when they build)
    import numpy as np
    from tinygrad.llm.kernels import nv_sample
    B, qd, pd = 400, [0.10, 0.50, 0.05, 0.30, 0.05], [0.40, 0.10, 0.20, 0.05, 0.25]
    rng = np.random.default_rng(13)
    d = rng.choice(5, size=(B, 1), p=qd).astype(np.int32)
    q = np.ascontiguousarray(np.broadcast_to(np.log(qd).astype(np.float32), (B, 1, 5)))
    p = np.ascontiguousarray(np.broadcast_to(np.log(pd).astype(np.float32), (B, 2, 5)))
    with mock.patch.multiple(nv_sample, THREADS=32, PER_THREAD=1, WARPS=1, GROUPS=2), TestNVSampleKernels()._emulated():
      m, f = nv_sample.nv_spec_accept(*(Tensor(x, device="PYTHON") for x in (d, q, p)), Tensor([1.0, 3, 1.0], device="PYTHON").realize(),
                                      Tensor(rng.random((B, 1)).astype(np.float32), device="PYTHON"),
                                      Tensor(rng.random((B, 2, 5)).astype(np.float32), device="PYTHON"))
      m, f = m.numpy(), f.numpy()
    counts = np.bincount(np.where(m == 1, d[:, 0], f[:, 0]), minlength=5) / B
    self.assertEqual((counts[1], counts[3]), (0.0, 0.0))  # outside top_k 3: never emitted (q's mode is id 1)
    np.testing.assert_allclose(counts, np.array([0.40, 0.0, 0.20, 0.0, 0.25]) / 0.85, atol=0.1)  # ~4 sigma at B = 400

  def test_render_at_real_shape(self):
    # the served shape (k = 2: 3 verify rows of 248320 logits): lowered to sm_86 source only, never executed; every parameter bound
    from tinygrad.llm.kernels.nv_sample import nv_spec_accept
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    import math
    V = 248320
    m, f = nv_spec_accept(Tensor.empty(1, 2, dtype="int32"), Tensor.empty(1, 2, V), Tensor.empty(1, 3, V), Tensor.empty(3), Tensor.empty(1, 2),
                          Tensor.empty(1, 3, V))
    calls = list({u.src[0]: None for t in (m, f) for u in t.uop.toposort() if u.op is Ops.CALL and u.src[0].arg.name.endswith("_nv")})
    self.assertEqual(sorted(c.arg.name for c in calls),
                     sorted(["head_max_nv", "spec_resid_nv", "spec_finish_nv"] + ["spec_norm_nv"] * 2 + ["radix_pass_nv"] * 16))
    grids = {"spec_resid_nv": "366", "spec_finish_nv": "3"}
    for sink in (c for c in calls if c.arg.name.startswith("spec_")):
      n = len([u for u in sink.toposort() if u.op is Ops.PARAM])
      with self.subTest(kernel=sink.arg.name, params=n):
        self.assertEqual(_bound_globals(sink), tuple(range(n)))
        src = _render_cuda(sink)
        self.assertIn("__launch_bounds__(256)", src)
        grid = grids.get(sink.arg.name, "366" if n == 6 else "244")  # spec_norm_nv: the p rows (with the cut's 3 inputs), the q rows
        self.assertEqual(math.prod(int(g) for g in re.findall(r"blockIdx\.[xyz]; /\* (\d+) \*/", src)), int(grid))

  def test_lookup_render_at_real_shape(self):
    # Q4.14: nv_lookup_accept's 11-param spec_resid_nv / spec_norm_nv at the served vocabulary: lowered only, every parameter bound
    from tinygrad.llm.kernels.nv_sample import nv_lookup_accept
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    V = 248320
    m, f = nv_lookup_accept(Tensor.empty(1, 2, dtype="int32"), Tensor.empty(1, 3, V), Tensor.empty(3), Tensor.empty(1, 2), Tensor.empty(1, V))
    calls = list({u.src[0]: None for t in (m, f) for u in t.uop.toposort() if u.op is Ops.CALL and u.src[0].arg.name.startswith("spec_")})
    self.assertEqual(sorted(c.arg.name for c in calls), ["spec_finish_nv", "spec_norm_nv", "spec_resid_nv"])
    for sink in calls:
      n = len([u for u in sink.toposort() if u.op is Ops.PARAM])
      with self.subTest(kernel=sink.arg.name, params=n):
        self.assertEqual(_bound_globals(sink), tuple(range(n)))
        self.assertIn("__launch_bounds__(256)", _render_cuda(sink))

  def test_vocab_past_one_block_row_is_rejected(self):
    # Q4.14: the finish kernels reduce the nb block partials with one block of THREADS threads: a vocabulary of more than THREADS blocks
    # (THREADS * THREADS * PER_THREAD = 524288 logits) would silently drop blocks -> assert, not a wrong token
    from tinygrad.llm.kernels.nv_sample import nv_spec_accept, THREADS, PER_THREAD
    V = THREADS * THREADS * PER_THREAD + 1
    with self.assertRaises(AssertionError):
      nv_spec_accept(Tensor.empty(1, 1, dtype="int32"), Tensor.empty(1, 1, V), Tensor.empty(1, 2, V), Tensor.empty(3), Tensor.empty(1, 1),
                     Tensor.empty(1, 2, V))

  def test_accept_step_wiring(self):
    # model.py's _accept_step, scheduled only (the gate mocked open on CPU): a sample_filter process's sampled accept takes the spec_* kernels
    # and draws the same uniforms (THREEFRY); NV_SPEC_ACCEPT=0, a plain [temperature] input or greedy keep the generic graph (the same
    # kernels as with the gate closed); the readback layout (2n+1,) [m, chunk, final] is the same either way
    from types import SimpleNamespace
    from tinygrad import Context, UOp
    from tinygrad.uop.ops import KernelInfo
    V, D, n = 64, 8, 3
    fake = SimpleNamespace(mtp_head=SimpleNamespace(_block_in=lambda *a: None, block=lambda x, pos: Tensor.zeros(1).contiguous()))
    def names(temp:Tensor, greedy:bool=False, gate:bool=True, nv:int=1) -> tuple[list[str], bool, tuple]:
      Tensor.manual_seed(1)
      args = (Tensor.randn(1, n, V).realize(), Tensor.randn(1, n, D).realize(), Tensor([[5, 6, 7]], dtype="int32").realize(), temp,
              UOp.variable("mtp_pos", 0, 31).bind(4), *(Tensor.randn(1, 1, V).realize() for _ in range(n - 1)))
      with mock.patch("tinygrad.llm.model.nv_sample_ok", return_value=gate), Context(NV_SPEC_ACCEPT=nv):
        outs = Transformer._accept_step(fake, greedy, *args)  # type: ignore[arg-type]
      linear, _ = outs[0].linear_with_vars()
      calls = [u.src[0] for u in linear.src if u.op is Ops.CALL]
      return [c.arg.name for c in calls if isinstance(c.arg, KernelInfo)], any(u.op is Ops.THREEFRY for u in linear.toposort()), outs[0].shape
    t3 = Tensor([1.0, 20, 0.95]).realize()
    on, rng_on, shape_on = names(t3)
    self.assertEqual(sorted(x for x in on if x.endswith("_nv")),
                     sorted(["head_max_nv", "spec_resid_nv", "spec_finish_nv"] + ["spec_norm_nv"] * 2 + ["radix_pass_nv"] * 16))
    self.assertTrue(rng_on)
    generic = names(t3, gate=False)
    self.assertEqual(names(t3, nv=0), generic)
    self.assertFalse(any(x.endswith("_nv") for x in generic[0]))
    self.assertEqual(shape_on, generic[2])
    self.assertEqual(shape_on, (2 * n + 1,))
    self.assertFalse(any(x.endswith("_nv") for x in names(Tensor([1.0]).realize())[0]))
    self.assertFalse(any(x.startswith("spec_") for x in names(t3, greedy=True)[0]))
    # _accept_lookup_step (tier-1 copy drafts): the same switch, no q (one spec_norm_nv), readback (2,) [m, final]
    def lookup(temp:Tensor, gate:bool=True, nv:int=1) -> tuple[list[str], tuple]:
      Tensor.manual_seed(1)
      args = (Tensor.randn(1, n, V).realize(), Tensor.randn(1, n, D).realize(), Tensor([[5, 6, 7]], dtype="int32").realize(),
              Tensor.randn(1, 1, D).realize(), temp, UOp.variable("mtp_pos", 0, 31).bind(4))
      with mock.patch("tinygrad.llm.model.nv_sample_ok", return_value=gate), Context(NV_SPEC_ACCEPT=nv):
        outs = Transformer._accept_lookup_step(fake, False, *args)  # type: ignore[arg-type]
      linear, _ = outs[0].linear_with_vars()
      return [c.arg.name for c in (u.src[0] for u in linear.src if u.op is Ops.CALL) if isinstance(c.arg, KernelInfo)], outs[0].shape
    lk_on = lookup(t3)
    self.assertEqual(sorted(x for x in lk_on[0] if x.endswith("_nv")),
                     sorted(["head_max_nv", "spec_norm_nv", "spec_resid_nv", "spec_finish_nv"] + ["radix_pass_nv"] * 16))
    self.assertEqual(lookup(t3, nv=0), lookup(t3, gate=False))
    self.assertEqual(lk_on[1], (2,))

  def _check_lookup(self, vocab:int, k:int, top_k:int, top_p:float, full:bool):
    import numpy as np
    from tinygrad.llm.model import lookup_accept_tensor
    from tinygrad.llm.kernels.nv_sample import nv_lookup_accept
    rng = np.random.default_rng(vocab + k + 7)
    p = (rng.standard_normal((1, k + 1, vocab)) * 0.4).astype(np.float32)
    d = p[:, :k].argmax(-1).astype(np.int32)
    ua = np.full((1, k), 1e-9 if full else 0.99, np.float32)
    if not full: ua[0, 0], p[0, 0, d[0, 0]] = 1e-9, p[0, 0].max() + 6  # row 0 accepted (p(d) ~ 1), row 1 rejected (p(d) << 0.99)
    us = rng.random((1, vocab)).astype(np.float32)
    def run(dev:str, nv:bool):
      t3 = Tensor([1.0, top_k, top_p], device=dev).realize()
      a = [Tensor(x, device=dev) for x in (d, p)]
      m, f = (nv_lookup_accept(*a, t3, Tensor(ua, device=dev), Tensor(us, device=dev)) if nv else
              lookup_accept_tensor(*a, t3[:1], Tensor(ua, device=dev), Tensor(us, device=dev), filt=t3[1:]))
      return m.numpy().tolist(), f.numpy().tolist()
    want = run("CPU", False)
    with TestNVSampleKernels()._emulated(): got = run("PYTHON", True)
    self.assertEqual(got, want)
    self.assertEqual(got[0], [k if full else 1])
    if not full: self.assertNotEqual(got[1][0][0], d[0, 1])  # the rejected draft id is never the redraw

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_lookup_reject_in_middle(self): self._check_lookup(4096, 2, 50, 0.9, full=False)
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_lookup_full_accept(self): self._check_lookup(2048, 3, 20, 0.95, full=True)
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_lookup_top_k_1_draft_is_argmax(self): self._check_lookup(2048, 2, 1, 1.0, full=True)  # Q4.14: p's cut is one key, the draft's rows all masked
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator")
  def test_lookup_partial_block_vocab(self): self._check_lookup(3000, 2, 50, 0.9, full=False)  # Q4.14: 3000 = one full block + a partial one
