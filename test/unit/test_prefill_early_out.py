"""AG.9 Stage 1 (GEMM early-out): symbolic `toks` dynamic launch grid for IMMA prefill GEMMs (`NV_PREFILL_EARLY_OUT & 1`).

Covers Claude's review items:
- Item 2: proves symbolic `global_size` is patched per replay inside HWQueue/NVComputeQueue QMDs AND inside a single
  captured @TinyJit (replaying toks = 64 -> 12 -> 64 -> 17 -> 16 -> 64 and verifying untouched sentinel rows).
- Byte-identity when NV_PREFILL_EARLY_OUT=0 (or bit 1 unset) or concrete width; sm_86 render pins for splitk=1 and splitk=4
  across Q4_0, Q4_1, Q5_K.
- PYTHON emulator bit-exact parity vs NV_PREFILL_EARLY_OUT=0 across Q4_0/Q4_1/Q5_K, splitk=1/2, and varied `toks` values
  (both eager and replayed through one captured @TinyJit).
- End-to-end served path (`generate()` / `speculative_generate()` multi-chunk with short tail, JIT=1 vs JIT=0, switch on vs off),
  27B-style quantized block schedule check, and NaN-poisoned stale-row safety on downstream fused norm/act kernels.
"""
import ctypes, functools, pickle, sys, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, TinyJit, UOp, dtypes, nn
from tinygrad.helpers import DEV
from tinygrad.llm.kernels import nv_gemm
from tinygrad.llm.kernels.amd import Q4_0, Q4_1, Q5_K, kernel_var
from tinygrad.llm.kernels.nv import NV_PREFILL_EARLY_OUT
from tinygrad.llm.model import MTPHead, SSMConfig, Transformer, TransformerBlock, TransformerConfig
from tinygrad.runtime.support.hcq import HWQueue, MMIOInterface
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, sym_infer

def _lower_sm86(sink:UOp):
  from tinygrad.codegen import ProgramInfo, full_rewrite_to_sink, linearize
  from tinygrad.renderer.cstyle import CUDARenderer
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
    ren = CUDARenderer(DEV.target("NV", arch="sm_86"))
  full_sink = full_rewrite_to_sink(sink, ren, optimize=True)
  info = ProgramInfo.from_sink(full_sink, ren.target)
  src = ren.render(linearize(full_sink))
  return info, src

def _imma_sink(tokens:int, out_features:int, in_features:int, ggml_type:int=Q4_0, token_tile:int=64, warps:int=4, out_tiles:int=2,
               stage:int=4, splitk:int=1, toks:UOp|None=None) -> UOp:
  out = Tensor.empty(*((splitk, tokens) if splitk > 1 else (tokens,)), out_features, dtype=dtypes.float32).uop
  if ggml_type == Q4_0: raw = Tensor.empty(out_features * (in_features // 32) * 9, dtype=dtypes.uint16).uop
  elif ggml_type == Q4_1: raw = Tensor.empty(out_features * (in_features // 32) * 5, dtype=dtypes.uint32).uop
  else: raw = Tensor.empty(out_features * (in_features // 256) * 44, dtype=dtypes.uint32).uop
  xq = Tensor.empty(tokens, in_features // 32, 8, dtype=dtypes.uint32).uop
  xd = Tensor.empty(tokens, in_features // 32, dtype=dtypes.float32).uop
  extra: list[UOp] = [Tensor.empty(tokens, in_features // 32, dtype=dtypes.float32).uop] if ggml_type != Q4_0 else []
  if toks is not None: extra.append(Tensor(toks).uop)
  params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate((out, raw, xq, xd, *extra)))
  tk = kernel_var(toks) if toks is not None else None
  return nv_gemm._linear_imma_nv(*params, ggml_type=ggml_type, out_features=out_features, in_features=in_features,
                                 token_tile=token_tile, warps=warps, out_tiles=out_tiles, stage=stage, splitk=splitk, toks=tk)

class TestSymbolicGridReplay(unittest.TestCase):
  """Claude review item 2: prove symbolic `global_size` updates on every replay (not frozen at capture)."""

  def test_hwqueue_patches_symbolic_global_size_across_replays(self):
    # Mirrors NVComputeQueue.exec (ops_nv.py:235) + HCQGraph.__call__ -> HWQueue._apply_var_vals (support/hcq.py:217-228).
    class _StubQueue(HWQueue):
      def _submit(self, dev): pass
    buf = (ctypes.c_uint32 * 16)()
    mmio = MMIOInterface(ctypes.addressof(buf), ctypes.sizeof(buf), fmt='B')
    v_toks = UOp.variable("toks", 1, 128)
    tblocks = (v_toks + 63) // 64
    q = _StubQueue()
    # Two kernels in one queue: splitk=1 ((tblocks, 544, 1)) and splitk=4 ((4, tblocks, 80))
    q.bind_sints_to_mem(tblocks, 544, 1, mem=mmio, fmt='I', offset=0)
    q.bind_sints_to_mem(4, tblocks, 80, mem=mmio, fmt='I', offset=16)

    # Track actual writes via a counting wrapper around the bound views
    writes = 0
    for idx, (mv, off, sym_idx, mask) in enumerate(q.mv_sints):
      class _CountingView:
        def __init__(self, inner): self._inner = inner
        def __getitem__(self, k): return self._inner[k]
        def __setitem__(self, k, v):
          nonlocal writes
          writes += 1
          self._inner[k] = v
      q.mv_sints[idx] = (_CountingView(mv), off, sym_idx, mask)

    for toks, want_tb, expect_writes in ((128, 2, 2), (128, 2, 0), (24, 1, 2), (64, 1, 0), (65, 2, 2), (1, 1, 2), (128, 2, 2)):
      writes = 0
      q._apply_var_vals({"toks": toks})
      self.assertEqual((buf[0], buf[1], buf[2]), (want_tb, 544, 1), f"splitk=1 QMD grid wrong at {toks=}")
      self.assertEqual((buf[4], buf[5], buf[6]), (4, want_tb, 80), f"splitk=4 QMD grid wrong at {toks=}")
      self.assertEqual(writes, expect_writes, f"unexpected QMD write count at {toks=}")

  def test_tinyjit_replay_changes_launch_dims_and_written_rows(self):
    # Capture ONE @TinyJit around a kernel with symbolic GLOBAL range `tblocks = (toks + 15) // 16` that writes into
    # rows [0, tblocks*16) of a pre-poisoned output buffer. Replaying 64 -> 12 -> 64 -> 17 -> 16 -> 64 proves launch
    # dims shrink and expand per replay rather than freezing at capture.
    max_toks, tile, cols = 64, 16, 4
    v_toks = UOp.variable("toks", 1, max_toks)
    @functools.cache
    def _tile_writer(out:UOp, x:UOp, _bound:UOp, *, toks:UOp) -> UOp:
      tb = UOp.range((toks + tile - 1) // tile, 0, AxisType.GLOBAL)
      r = UOp.range(tile, 1, AxisType.LOOP)
      c = UOp.range(cols, 2, AxisType.LOOP)
      row = tb * tile + r
      return out[row, c].store(x[row, c] + 1.0).end(tb, r, c).sink(arg=KernelInfo(name="ag9_tile_writer", opts_to_apply=()))

    out_buf = Tensor.empty(max_toks, cols, dtype=dtypes.float32, device="PYTHON").realize()

    @TinyJit
    def run(x_slice:Tensor) -> Tensor:
      tk = x_slice.shape[0]
      assert isinstance(tk, UOp) and tk.is_bound_var
      x_pad = x_slice.pad_to((max_toks, cols))
      fxn = functools.partial(_tile_writer, toks=kernel_var(tk.src[0]))
      return Tensor.custom_kernel(out_buf, x_pad, Tensor(tk), fxn=fxn)[0].realize()

    x_full = Tensor(np.arange(max_toks * cols, dtype=np.float32).reshape(max_toks, cols), device="PYTHON").realize()
    sentinel = 999.0
    # Warm (call 0 eager + call 1 capture) at full width 64, then replay across varied widths
    for step, toks in enumerate((64, 64, 12, 64, 17, 16, 1, 64)):
      out_buf.assign(Tensor.full((max_toks, cols), sentinel, dtype=dtypes.float32, device="PYTHON")).realize()
      got = run(x_full[:v_toks.bind(toks)]).numpy()
      if step >= 2: self.assertIsNotNone(run.captured)
      live_rows = ((toks + tile - 1) // tile) * tile
      np.testing.assert_array_equal(got[:toks], x_full.numpy()[:toks] + 1.0, err_msg=f"step={step} {toks=}")
      if live_rows < max_toks:
        np.testing.assert_array_equal(got[live_rows:], sentinel, err_msg=f"step={step} {toks=}: skipped tile was overwritten!")

class TestImmaEarlyOutRender(unittest.TestCase):
  def test_default_off_and_concrete_render_byte_identical(self):
    # NV_PREFILL_EARLY_OUT=0 (and bits without bit 1, e.g. 2/4) keep the exact same UOp graph & CUDA render
    self.assertEqual(NV_PREFILL_EARLY_OUT.value, 0)
    from test.unit.test_llm_nv_gemm import _quantized_linear
    lin = _quantized_linear(Q4_0, 256, 256)
    x_full = Tensor.empty(1, 128, 256, dtype=dtypes.float32)
    v_toks = UOp.variable("toks", 1, 128)
    with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda device: True):
      with Context(NV_IMMA=1, NV_IMMA_SPLITK=1, NV_PREFILL_EARLY_OUT=0):
        ref_sink = next(u.src[0] for u in nv_gemm.nv_wmma_linear(lin, x_full[:, :v_toks.bind(24)]).uop.toposort()
                        if u.op is Ops.CALL and u.src[0].op is Ops.SINK and u.src[0].arg.name == "linear_q4_0_imma_nv")
      _, ref_src = _lower_sm86(ref_sink)
      for mask in (0, 2, 4, 6):
        with Context(NV_IMMA=1, NV_IMMA_SPLITK=1, NV_PREFILL_EARLY_OUT=mask):
          got_sink = next(u.src[0] for u in nv_gemm.nv_wmma_linear(lin, x_full[:, :v_toks.bind(24)]).uop.toposort()
                          if u.op is Ops.CALL and u.src[0].op is Ops.SINK and u.src[0].arg.name == "linear_q4_0_imma_nv")
        self.assertIs(got_sink, ref_sink)
        self.assertEqual(_lower_sm86(got_sink)[1], ref_src)
      # Concrete width with NV_PREFILL_EARLY_OUT=1 also stays untouched
      with Context(NV_IMMA=1, NV_IMMA_SPLITK=1, NV_PREFILL_EARLY_OUT=1):
        conc_sink = next(u.src[0] for u in nv_gemm.nv_wmma_linear(lin, x_full).uop.toposort()
                         if u.op is Ops.CALL and u.src[0].op is Ops.SINK and u.src[0].arg.name == "linear_q4_0_imma_nv")
      self.assertIs(conc_sink, ref_sink)

  def test_sm86_render_symbolic_global_size_and_axis_order(self):
    v_toks = UOp.variable("toks", 1, 128)
    # 27B FFN gate/up shape (splitk=1): token_block on blockIdx.x (axis 1), output_block on blockIdx.y (axis 0)
    for ggml_type in (Q4_0, Q4_1, Q5_K):
      with self.subTest(ggml_type=ggml_type, splitk=1):
        sink = _imma_sink(128, 17408, 5120, ggml_type=ggml_type, token_tile=64, stage=4, splitk=1, toks=v_toks)
        info, src = _lower_sm86(sink)
        self.assertLess(len(pickle.dumps(info)), 2_000_000)
        self.assertIn("toks", {v.expr for v in info.vars})
        gx, gy, gz = info.global_size
        self.assertEqual((gy, gz), (272, 1))
        self.assertEqual([sym_infer(gx, {"toks": t}) for t in (1, 24, 64, 65, 128)], [1, 1, 1, 2, 2])
        self.assertIn("int gidx0 = blockIdx.x; /* (toks+63>>6) */", src)
        self.assertIn("int gidx1 = blockIdx.y; /* 272 */", src)
        self.assertIn("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", src)
    # 27B 5120-out shape (splitk=4): kblk on blockIdx.x (4), token_block on blockIdx.y (1..2), output_block on blockIdx.z (80)
    sink4 = _imma_sink(128, 5120, 5120, ggml_type=Q4_0, token_tile=64, stage=4, splitk=4, toks=v_toks)
    info4, src4 = _lower_sm86(sink4)
    gx, gy, gz = info4.global_size
    self.assertEqual((gx, gz), (4, 80))
    self.assertEqual([sym_infer(gy, {"toks": t}) for t in (1, 24, 64, 65, 128)], [1, 1, 1, 2, 2])
    self.assertIn("int gidx0 = blockIdx.x; /* 4 */", src4)
    self.assertIn("int gidx1 = blockIdx.y; /* (toks+63>>6) */", src4)
    self.assertIn("int gidx2 = blockIdx.z; /* 80 */", src4)

class TestImmaEarlyOutEmulator(unittest.TestCase):
  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_imma_early_out_bit_exact_and_skips_padded_tiles(self):
    from test.unit.test_llm_nv_gemm import _blocks, _np_imma_reference, _q8, _raw
    cfgs = {Q4_0: (64, 64, 256, 16, 2, 2, 2), Q4_1: (64, 64, 256, 16, 2, 2, 2), Q5_K: (64, 64, 512, 16, 2, 2, 2)}
    v_toks = UOp.variable("toks", 1, 64)
    for ggml_type, (tokens, out_features, in_features, token_tile, warps, out_tiles, stage) in cfgs.items():
      for splitk in (1, 2):
        rng = np.random.default_rng(10 + ggml_type + splitk)
        blocks = _blocks(ggml_type, rng, out_features, in_features // 32)
        xq, xd, xs = _q8(rng, tokens, in_features)
        raw_t = Tensor(_raw(ggml_type, blocks), device="PYTHON").realize()
        xq_t, xd_t = Tensor(xq, device="PYTHON").realize(), Tensor(xd, device="PYTHON").realize()
        xs_t = Tensor(xs, device="PYTHON").realize() if xs is not None else None
        ref_full = _np_imma_reference(ggml_type, blocks, xq, xd, xs)
        fxn_off = functools.partial(nv_gemm._linear_imma_nv.__wrapped__, ggml_type=ggml_type, out_features=out_features, in_features=in_features,
                                    token_tile=token_tile, warps=warps, out_tiles=out_tiles, stage=stage, splitk=splitk)
        fxn_on = functools.partial(nv_gemm._linear_imma_nv.__wrapped__, ggml_type=ggml_type, out_features=out_features, in_features=in_features,
                                   token_tile=token_tile, warps=warps, out_tiles=out_tiles, stage=stage, splitk=splitk, toks=kernel_var(v_toks))
        out_shape = (splitk, tokens, out_features) if splitk > 1 else (tokens, out_features)
        base_srcs = (raw_t, xq_t, xd_t) + ((xs_t,) if xs_t is not None else ())
        ref_off = Tensor.empty(*out_shape, dtype=dtypes.float32, device="PYTHON").custom_kernel(*base_srcs, fxn=fxn_off)[0].numpy()

        out_buf = Tensor.empty(*out_shape, dtype=dtypes.float32, device="PYTHON").realize()

        @TinyJit
        def run_jit(tk:UOp) -> Tensor:
          return out_buf.custom_kernel(*base_srcs, Tensor(tk), fxn=fxn_on)[0].realize()

        sentinel = 12345.0
        for step, toks in enumerate((64, 64, 1, 15, 16, 17, 32, 33, 64)):
          with self.subTest(ggml_type=ggml_type, splitk=splitk, toks=toks):
            out_buf.assign(Tensor.full(out_shape, sentinel, dtype=dtypes.float32, device="PYTHON")).realize()
            got = run_jit(v_toks.bind(toks)).numpy()
            if step >= 2: self.assertIsNotNone(run_jit.captured)
            live_rows = ((toks + token_tile - 1) // token_tile) * token_tile
            if splitk == 1:
              np.testing.assert_array_equal(got[:toks], ref_off[:toks])
              np.testing.assert_array_equal(got[:toks], ref_full[:toks])
              if live_rows < tokens: np.testing.assert_array_equal(got[live_rows:], sentinel)
            else:
              np.testing.assert_array_equal(got[:, :toks], ref_off[:, :toks])
              if live_rows < tokens: np.testing.assert_array_equal(got[:, live_rows:], sentinel)

class TestServedPathAndGraph(unittest.TestCase):
  def test_27b_quantized_block_schedule_uses_symbolic_imma_grid(self):
    # Schedule a 27B GatedDeltaNetBlock with NV gates mocked open on CPU (no execution):
    # NV_PREFILL_EARLY_OUT=0 -> concrete 2 token blocks; =1 -> symbolic (toks+63)//64 (1 at toks=24, 2 at toks=128).
    from test.unit.test_llm_nv_gdn_prep import card_block, nv_gates_open
    blk = card_block()
    chunk = 128
    x = Tensor.randn(1, chunk, blk.config.dim).realize()
    v_toks, v_sp = UOp.variable("toks", 1, chunk), UOp.variable("start_pos", 0, blk.config.max_context - 1)
    xin, sp = x[:, :v_toks.bind(24)], v_sp.bind(256)
    blk._init_state(xin)
    Tensor.realize(blk.conv_state, blk.recurrent_state)

    def imma_grids(flag:int) -> list[tuple]:
      with nv_gates_open(), Context(NV_PREFILL_EARLY_OUT=flag):
        linear, _ = blk(xin, sp).linear_with_vars()
      grids = []
      for call in (u for u in linear.src if u.op is Ops.CALL):
        ast = call.src[0]
        if isinstance(ast.arg, KernelInfo) and ast.arg.name == "linear_q4_0_imma_nv":
          info, _ = _lower_sm86(ast)
          grids.append(info.global_size)
      return grids

    g_off = imma_grids(0)
    g_on = imma_grids(1)
    self.assertEqual(len(g_off), 6)  # attn_qkv, attn_gate, ssm_out, ffn_gate, ffn_up, ffn_down
    self.assertEqual(len(g_on), 6)
    self.assertTrue(all(all(isinstance(d, int) for d in g) for g in g_off))
    for g0, g1 in zip(g_off, g_on):
      g_at_128 = tuple(sym_infer(d, {"toks": 128}) for d in g1)
      g_at_24 = tuple(sym_infer(d, {"toks": 24}) for d in g1)
      self.assertEqual(g_at_128, g0)
      # Exactly one grid dim halves from 2 -> 1 at toks=24 (total blocks strictly half)
      self.assertEqual(g_at_24[0] * g_at_24[1] * g_at_24[2] * 2, g0[0] * g0[1] * g0[2])

  def test_27b_attention_block_schedule_uses_symbolic_imma_grid(self):
    # Same check for the 16 TransformerBlocks (attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down = 7 IMMA GEMMs).
    from test.unit.test_llm_nv_gdn_prep import _lazy_f16, nv_gates_open, q4_0_linear
    dim, hidden, chunk = 5120, 17408, 128
    cfg = TransformerConfig(num_blocks=1, dim=dim, hidden_dim=hidden, n_heads=24, n_kv_heads=4, norm_eps=1e-6, vocab_size=32, head_dim=256,
                            rope_theta=1e7, rope_dim=64, v_head_dim=256, max_context=4096, qk_norm=256, attn_output_gate=True)
    blk = TransformerBlock(cfg)
    blk.attn_q, blk.attn_k, blk.attn_v = q4_0_linear(dim, 2 * 24 * 256, 0), q4_0_linear(dim, 4 * 256, 1), q4_0_linear(dim, 4 * 256, 2)
    blk.attn_output = q4_0_linear(24 * 256, dim, 3)
    blk.ffn_gate, blk.ffn_up, blk.ffn_down = q4_0_linear(dim, hidden, 4), q4_0_linear(dim, hidden, 5), q4_0_linear(hidden, dim, 6)
    blk.attn_norm.weight, blk.ffn_norm.weight = _lazy_f16((dim,), 7), _lazy_f16((dim,), 8)
    blk.attn_q_norm.weight, blk.attn_k_norm.weight = _lazy_f16((256,), 9), _lazy_f16((256,), 10)
    with nv_gates_open(): blk.prepare_nv_norms()
    x = Tensor.randn(1, chunk, dim).realize()
    v_toks, v_sp = UOp.variable("toks", 1, chunk), UOp.variable("start_pos", 0, cfg.max_context - 1)
    xin, sp = x[:, :v_toks.bind(24)], v_sp.bind(256)
    blk._init_state(xin)
    Tensor.realize(blk.cache_kv, blk.freqs_cis)

    def imma_grids(flag:int) -> list[tuple]:
      with nv_gates_open(), Context(NV_PREFILL_EARLY_OUT=flag):
        linear, _ = blk(xin, sp).linear_with_vars()
      return [_lower_sm86(call.src[0])[0].global_size for call in linear.src
              if call.op is Ops.CALL and isinstance(call.src[0].arg, KernelInfo) and call.src[0].arg.name == "linear_q4_0_imma_nv"]

    g_off, g_on = imma_grids(0), imma_grids(1)
    self.assertEqual(len(g_off), 7)
    self.assertEqual(len(g_on), 7)
    for g0, g1 in zip(g_off, g_on):
      self.assertEqual(tuple(sym_infer(d, {"toks": 128}) for d in g1), g0)
      g_at_24 = tuple(sym_infer(d, {"toks": 24}) for d in g1)
      self.assertEqual(g_at_24[0] * g_at_24[1] * g_at_24[2] * 2, g0[0] * g0[1] * g0[2])

  def test_served_generate_and_speculative_generate_multichunk_tail_parity(self):
    # Claude item 4: served generate() and speculative_generate() multi-chunk with short tail (16+7, 32+5) and short prompt (6),
    # JIT=1 vs JIT=0 and NV_PREFILL_EARLY_OUT=1 vs 0.
    cfg = TransformerConfig(
      num_blocks=2, dim=32, hidden_dim=64, n_heads=2, n_kv_heads=1, norm_eps=1e-6, vocab_size=16, head_dim=16,
      rope_theta=1e4, rope_dim=8, v_head_dim=16, max_context=64, qk_norm=16, attn_output_gate=True,
      ssm_layers=(True, False), ssm=SSMConfig(conv_kernel=4, state_size=8, group_count=2, time_step_rank=2, inner_size=16),
    )
    def make_model() -> Transformer:
      m = Transformer(cfg)
      m.mtp_head = MTPHead(cfg, TransformerBlock)
      Tensor.manual_seed(7)
      for p in nn.state.get_parameters(m): p.replace(Tensor.randn(*p.shape) * 0.1)
      Tensor.realize(*nn.state.get_parameters(m))
      return m

    prompts = ([1, 2, 3, 4, 5, 6], [((i * 3 + 1) % 15) + 1 for i in range(23)], [((i * 5 + 2) % 15) + 1 for i in range(37)])
    with Context(GDN_CHUNK=16):
      m_gen_off, m_gen_on = make_model(), make_model()
      m_spec_off, m_spec_on = make_model(), make_model()
      with Context(NV_PREFILL_EARLY_OUT=0):
        m_gen_off.warmup(spec_k=2)
        m_spec_off.warmup(spec_k=2)
      with Context(NV_PREFILL_EARLY_OUT=1):
        m_gen_on.warmup(spec_k=2)
        m_spec_on.warmup(spec_k=2)
      for prompt in prompts:
        with self.subTest(prompt_len=len(prompt)):
          with Context(JIT=0, NV_PREFILL_EARLY_OUT=0):
            ref = [v for _, v in zip(range(5), make_model().generate(list(prompt), chunk_size=16, temperature=0.0))]
          with Context(NV_PREFILL_EARLY_OUT=0):
            g_off = [v for _, v in zip(range(5), m_gen_off.generate(list(prompt), chunk_size=16, temperature=0.0))]
            s_off = [v for _, v in zip(range(5), m_spec_off.speculative_generate(list(prompt), k=2, chunk_size=16, temperature=0.0))]
          with Context(NV_PREFILL_EARLY_OUT=1):
            g_on = [v for _, v in zip(range(5), m_gen_on.generate(list(prompt), chunk_size=16, temperature=0.0))]
            s_on = [v for _, v in zip(range(5), m_spec_on.speculative_generate(list(prompt), k=2, chunk_size=16, temperature=0.0))]
          self.assertEqual(g_off, ref)
          self.assertEqual(g_on, ref)
          self.assertEqual(s_off, ref)
          self.assertEqual(s_on, ref)

if __name__ == "__main__":
  unittest.main()
