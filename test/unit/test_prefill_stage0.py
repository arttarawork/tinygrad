"""AG.8 (Prefill Stage 0): bytes-packed token row (_packed_int32_row) and direct int32 scalar readback
(_read_int32_scalar) for generate() / speculative_generate()."""
import time, unittest
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes, nn
from tinygrad.engine.jit import _prepare_jit_inputs
from tinygrad.helpers import GlobalCounters
from tinygrad.llm.model import (
  MTPHead, SSMConfig, Transformer, TransformerBlock, TransformerConfig, _packed_int32_row, _read_int32_scalar,
)

TINY_CFG = TransformerConfig(
  num_blocks=2, dim=32, hidden_dim=64, n_heads=2, n_kv_heads=1, norm_eps=1e-6, vocab_size=16, head_dim=16,
  rope_theta=1e4, rope_dim=8, v_head_dim=16, max_context=64, qk_norm=16, attn_output_gate=True,
  ssm_layers=(True, False), ssm=SSMConfig(conv_kernel=4, state_size=8, group_count=2, time_step_rank=2, inner_size=16),
)

def _tiny_model(seed:int=0) -> Transformer:
  m = Transformer(TINY_CFG)
  m.mtp_head = MTPHead(TINY_CFG, TransformerBlock)
  Tensor.manual_seed(seed)
  for p in nn.state.get_parameters(m): p.replace(Tensor.randn(*p.shape) * 0.1)
  Tensor.realize(*nn.state.get_parameters(m))
  return m

class TestPackedInt32Row(unittest.TestCase):
  def test_values_dtype_shape_match_list_form(self):
    for toks, width in (([7], 1), ([7], 8), ([1, 2, 3, 248319], 16), (list(range(16)), 16), ([], 4)):
      with self.subTest(n=len(toks), width=width):
        got = _packed_int32_row(toks, width, "CPU")
        ref = Tensor(toks + [0] * (width - len(toks)), dtype="int32", device="CPU").reshape(1, width)
        self.assertEqual(got.shape, (1, width))
        self.assertEqual(got.dtype, dtypes.int32)
        self.assertEqual(got.device, "CPU")
        np.testing.assert_array_equal(got.numpy(), ref.numpy())

  def test_jit_input_signature_matches_list_form(self):
    # TinyJit._prepare_jit_inputs compares expected_input_info (view spine + unbound vars + dtype + device)
    width = 32
    v_sp, v_nt = UOp.variable("start_pos", 0, width - 1), UOp.variable("toks", 1, 8)
    t_old = Tensor([5, 6, 7] + [0] * (width - 3), dtype="int32", device="CPU").reshape(1, width)
    t_new = _packed_int32_row([5, 6, 7], width, "CPU")
    sp, nt = v_sp.bind(0), v_nt.bind(3)
    _, vars_old, _, info_old = _prepare_jit_inputs((t_old[:, sp:sp + nt].contiguous(), sp), {}, {})
    _, vars_new, _, info_new = _prepare_jit_inputs((t_new[:, sp:sp + nt].contiguous(), sp), {}, {})
    self.assertEqual(vars_new, vars_old)
    self.assertEqual(info_new, info_old)

  def test_262k_row_packs_fast_and_exact(self):
    width = 262144
    toks = [151644, 872, 198, 9707, 0, 151645]
    t0 = time.perf_counter()
    row = _packed_int32_row(toks, width, "CPU")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    self.assertLess(elapsed_ms, 50.0, f"_packed_int32_row(262144) took {elapsed_ms:.1f} ms")
    arr = row.numpy()
    self.assertEqual(arr.shape, (1, width))
    self.assertEqual(arr.dtype, np.int32)
    self.assertEqual(arr[0, :len(toks)].tolist(), toks)
    self.assertEqual(int(arr[0, len(toks):].sum()), 0)

  def test_overlong_raises(self):
    with self.assertRaises(AssertionError): _packed_int32_row([1, 2, 3], 2, "CPU")

class TestReadInt32Scalar(unittest.TestCase):
  def test_realized_buffer_reads_without_scheduling_kernels(self):
    t = Tensor([[42]], dtype="int32", device="CPU").realize()
    before = GlobalCounters.kernel_count
    self.assertEqual(_read_int32_scalar(t), 42)
    self.assertEqual(GlobalCounters.kernel_count, before)

  def test_fallbacks_for_lazy_and_non_int32(self):
    lazy = (Tensor([[20]], dtype="int32", device="CPU") + 7)
    self.assertEqual(_read_int32_scalar(lazy), 27)
    f = Tensor([[9.0]], dtype="float32", device="CPU").realize()
    self.assertEqual(_read_int32_scalar(f), 9)

class TestStage0EndToEndParity(unittest.TestCase):
  def test_generate_and_speculative_generate_match_jit0(self):
    prompt = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
    with Context(GDN_CHUNK=8, JIT=0):
      ref = [v for _, v in zip(range(8), _tiny_model(0).generate(list(prompt), chunk_size=8, temperature=0.0))]
    with Context(GDN_CHUNK=8):
      m_gen = _tiny_model(0)
      m_gen.warmup(spec_k=2)
      got_gen = [v for _, v in zip(range(8), m_gen.generate(list(prompt), chunk_size=8, temperature=0.0))]
      m_spec = _tiny_model(0)
      m_spec.warmup(spec_k=2)
      got_spec = [v for _, v in zip(range(8), m_spec.speculative_generate(list(prompt), k=2, chunk_size=8, temperature=0.0))]
    self.assertEqual(got_gen, ref)
    self.assertEqual(got_spec, ref)

  def test_mtp_prefill_full_width_matches_sliced_and_reuses_one_copy_kernel(self):
    from tinygrad.codegen import to_program_cache
    chunk = 8
    m_full, m_ref = _tiny_model(1), _tiny_model(1)
    v_t, v_p = UOp.variable("mtp_toks", 1, chunk), UOp.variable("mtp_pos", 0, TINY_CFG.max_context - 1)
    h_buf = Tensor.randn(1, chunk, TINY_CFG.dim, device="CPU").realize()
    # warm the single full-width copy + mtp_prefill TinyJit (call 0 eager + call 1 capture)
    m_full.mtp_head.prefill(m_full, h_buf, [1], 1, v_t, v_p)
    m_full.mtp_head.prefill(m_full, h_buf, [1, 2], 1, v_t, v_p)
    m_ref.mtp_head.prefill(m_ref, h_buf[:, :1], [1], 1, v_t, v_p)
    m_ref.mtp_head.prefill(m_ref, h_buf[:, :2], [1, 2], 1, v_t, v_p)
    for T in (3, 5, 7, 8):
      tok_next = [(i + 1) % TINY_CFG.vocab_size for i in range(T)]
      before = len(to_program_cache)
      m_full.mtp_head.prefill(m_full, h_buf, tok_next, 1, v_t, v_p)
      # no new concrete pad+copy kernel compiled for any distinct tail width T
      self.assertEqual(len(to_program_cache), before, f"new program compiled at tail width {T=}")
      m_ref.mtp_head.prefill(m_ref, h_buf[:, :T], tok_next, 1, v_t, v_p)
      ca = m_full.mtp_head.block.cache_kv[:, :, :, 1:1 + T, :].float().numpy()
      cb = m_ref.mtp_head.block.cache_kv[:, :, :, 1:1 + T, :].float().numpy()
      np.testing.assert_array_equal(ca, cb, err_msg=f"cache_kv mismatch at {T=}")

  def test_speculative_generate_varied_tail_widths_jit0_and_jit1(self):
    # exercises hidden[:, :chunk_size] across distinct tail widths under both JIT=1 (warmed) and JIT=0 (eager)
    with Context(GDN_CHUNK=8):
      m_jit = _tiny_model(2)
      m_jit.warmup(spec_k=2)
      for prompt in ([1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]):
        with self.subTest(prompt_len=len(prompt)):
          got = [v for _, v in zip(range(5), m_jit.speculative_generate(list(prompt), k=2, chunk_size=8, temperature=0.0))]
          with Context(JIT=0):
            m_eager = _tiny_model(2)
            ref = [v for _, v in zip(range(5), m_eager.speculative_generate(list(prompt), k=2, chunk_size=8, temperature=0.0))]
          self.assertEqual(got, ref)
          # MTP cache slots 1..len(prompt)-1 must match eager too
          ca = m_jit.mtp_head.block.cache_kv[:, :, :, 1:len(prompt), :].float().numpy()
          cb = m_eager.mtp_head.block.cache_kv[:, :, :, 1:len(prompt), :].float().numpy()
          np.testing.assert_allclose(ca, cb, rtol=1e-4, atol=1e-5)

if __name__ == "__main__":
  unittest.main()
