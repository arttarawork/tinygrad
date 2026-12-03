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
import ctypes, functools, itertools, pickle, re, sys, unittest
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
  from tinygrad.codegen import ProgramInfo, do_linearize, full_rewrite_to_sink
  from tinygrad.renderer.cstyle import CUDARenderer
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
    ren = CUDARenderer(DEV.target("NV", arch="sm_86"))
  full_sink = full_rewrite_to_sink(sink, ren, optimize=True)
  info = ProgramInfo.from_sink(full_sink, ren.target)
  prg = do_linearize(ren, UOp(Ops.PROGRAM, src=(full_sink,), arg=info), full_sink)
  src = ren.render(list(prg.src[1].src))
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

class TestGdnScanEarlyOut(unittest.TestCase):
  """AG.9 Stage 1b (bit 2): symbolic `toks` loop bound in gated_delta_prefill_nv."""

  def _gdn_scan_sink(self, tokens:int=128, heads:int=48, kd:int=128, vd:int=128, toks:UOp|None=None) -> UOp:
    from tinygrad.llm.kernels.nv import _gated_delta_prefill_kernel
    sp = UOp.variable("start_pos", 0, 262143)
    srcs = [Tensor.empty(1, heads, tokens, vd, dtype=dtypes.float32).uop, Tensor.empty(1, heads, tokens, kd, dtype=dtypes.float32).uop,
            Tensor.empty(1, heads, tokens, kd, dtype=dtypes.float32).uop, Tensor.empty(1, heads, tokens, vd, dtype=dtypes.float32).uop,
            Tensor.empty(1, heads, tokens, dtype=dtypes.float32).uop, Tensor.empty(1, heads, tokens, dtype=dtypes.float32).uop,
            Tensor.empty(1, heads, vd, kd, dtype=dtypes.float32).uop, Tensor.empty(1, heads, tokens, dtype=dtypes.float32).uop]
    if toks is not None: srcs.append(Tensor(toks).uop)
    params = tuple(UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs))
    return _gated_delta_prefill_kernel(*params, start_pos=kernel_var(sp), toks=kernel_var(toks) if toks is not None else None, lanes=32)

  def test_gdn_scan_default_off_byte_identical_and_sm86_render(self):
    from tinygrad.llm.kernels.nv_gdn_prep import gdn_prefill
    v_toks, v_sp = UOp.variable("toks", 1, 128), UOp.variable("start_pos", 0, 4095)
    # 27B scan sm_86 render: baseline vs toks early-out
    info_off, src_off = _lower_sm86(self._gdn_scan_sink(toks=None))
    info_on, src_on = _lower_sm86(self._gdn_scan_sink(toks=v_toks))
    self.assertNotIn("toks", {v.expr for v in info_off.vars})
    self.assertIn("toks", {v.expr for v in info_on.vars})
    self.assertIn("< 128;", src_off)
    self.assertIsNotNone(re.search(r"< (?:toks|data\d+_);", src_on))
    self.assertNotIn("< 128;", src_on)
    self.assertEqual(info_on.global_size, info_off.global_size)
    self.assertLess(len(pickle.dumps(info_on)), 2_000_000)

    # Dispatch gate: bits without bit 2 (0, 1, 4, 5) and concrete int `toks` stay byte-identical
    B, H, KH, K, V, T = 1, 4, 2, 32, 32, 16
    C = 2 * KH * K + H * V
    qkv, ba = Tensor.empty(B, T, C, dtype=dtypes.float16), Tensor.empty(B, T, 2 * H, dtype=dtypes.float16)
    cs, st = Tensor.empty(B, 3, C, dtype=dtypes.float16), Tensor.empty(B, H, V, K, dtype=dtypes.float32)
    cw, dt, sa = Tensor.empty(C, 4, dtype=dtypes.float32), Tensor.empty(H, dtype=dtypes.float32), Tensor.empty(H, dtype=dtypes.float32)
    vt = UOp.variable("toks", 1, T)
    def scan_sink(flag:int, tk) -> UOp:
      with Context(NV_PREFILL_EARLY_OUT=flag):
        out = gdn_prefill(qkv, ba, cs, st, cw, dt, sa, v_sp.bind(10), tk, k_heads=KH, qk_eps=1e-6)
      return next(u.src[0] for u in out.uop.toposort() if u.op is Ops.CALL and u.src[0].op is Ops.SINK
                  and u.src[0].arg.name == "gated_delta_prefill_nv")
    ref = scan_sink(0, vt.bind(5))
    for mask in (0, 1, 4, 5): self.assertIs(scan_sink(mask, vt.bind(5)), ref)
    self.assertIs(scan_sink(2, T), ref)
    self.assertIsNot(scan_sink(2, vt.bind(5)), ref)
    self.assertIs(scan_sink(3, vt.bind(5)), scan_sink(2, vt.bind(5)))

  def test_gdn_prefill_and_post_value_exact_across_toks_and_jit_replay(self):
    # CPU (lanes=1) execution through gdn_prefill + gdn_post: value-exact (`==`) parity vs NV_PREFILL_EARLY_OUT=0,
    # including -0.0 initial state (Claude review item 3), start_pos=0 and >0, NaN-poisoned unwritten `core` rows,
    # and replay through ONE captured @TinyJit across varied widths.
    from tinygrad.llm.kernels.nv_gdn_prep import gdn_post, gdn_prefill
    rng = np.random.default_rng(42)
    B, H, KH, K, V, T = 1, 4, 2, 32, 32, 32
    C = 2 * KH * K + H * V
    qkv_np = rng.standard_normal((B, T, C)).astype(np.float16) * 0.25
    ba_np = rng.standard_normal((B, T, 2 * H)).astype(np.float16) * 0.25
    gate_np = rng.standard_normal((B, T, H * V)).astype(np.float16) * 0.25
    cw_np = rng.standard_normal((C, 4)).astype(np.float32) * 0.2
    dt_np = rng.standard_normal((H,)).astype(np.float32) * 0.1
    sa_np = -np.abs(rng.standard_normal((H,)).astype(np.float32)) - 0.1
    nw_np = rng.standard_normal((V,)).astype(np.float32) * 0.5 + 1.0
    cs0_np = rng.standard_normal((B, 3, C)).astype(np.float16) * 0.2
    # Include explicit -0.0 entries in initial recurrent state (Claude item 3: value `==` holds even if sign of 0 differs)
    st0_np = rng.standard_normal((B, H, V, K)).astype(np.float32) * 0.1
    st0_np[0, 0, 0, :] = -0.0

    cw, dt, sa, nw = (Tensor(a).realize() for a in (cw_np, dt_np, sa_np, nw_np))
    v_toks, v_sp = UOp.variable("toks", 1, T), UOp.variable("start_pos", 0, 4095)

    def run_once(flag:int, sp_val:int, tk_val:int):
      qkv, ba, gate = Tensor(qkv_np).realize(), Tensor(ba_np).realize(), Tensor(gate_np).realize()
      cs, st = Tensor(cs0_np.copy()).realize(), Tensor(st0_np.copy()).realize()
      with Context(NV_PREFILL_EARLY_OUT=flag):
        core = gdn_prefill(qkv, ba, cs, st, cw, dt, sa, v_sp.bind(sp_val), v_toks.bind(tk_val), k_heads=KH, qk_eps=1e-6)
        z, xq, xd, xs = gdn_post(core, gate, nw, v_toks.bind(tk_val), 1e-6)
        Tensor.realize(z, xq, xd, xs)
      return st.numpy(), cs.numpy(), z.numpy(), xq.numpy(), xd.numpy(), xs.numpy()

    for sp_val in (0, 100):
      for tk_val in (1, 4, 17, 24, 32):
        with self.subTest(sp=sp_val, toks=tk_val):
          ref = run_once(0, sp_val, tk_val)
          got = run_once(2, sp_val, tk_val)
          for name, a, b in zip(("state", "conv_state", "z", "xq", "xd", "xs"), got, ref):
            self.assertFalse(np.isnan(a).any(), f"NaN in {name}")
            self.assertTrue(bool(np.all(a == b)), f"value mismatch in {name} at {sp_val=} {tk_val=}")

    # Poisoned NaN `core` rows >= toks through gdn_post must still yield exact 0.0 / 1e-8 (no NaN leakage)
    core_poison = Tensor(np.where(np.arange(T)[None, None, :, None] < 13, rng.standard_normal((B, H, T, V)).astype(np.float32), np.nan)).realize()
    core_clean = Tensor(np.where(np.arange(T)[None, None, :, None] < 13, core_poison.numpy(), 0.0).astype(np.float32)).realize()
    gate_t = Tensor(gate_np).realize()
    got_p = gdn_post(core_poison, gate_t, nw, v_toks.bind(13), 1e-6)
    ref_p = gdn_post(core_clean, gate_t, nw, v_toks.bind(13), 1e-6)
    Tensor.realize(*got_p, *ref_p)
    for g, r in zip(got_p, ref_p):
      ga, ra = g.numpy(), r.numpy()
      self.assertFalse(np.isnan(ga).any())
      np.testing.assert_array_equal(ga, ra)

    # Single captured @TinyJit replayed across 32 -> 32 -> 7 -> 32 -> 1 -> 19 -> 32
    cs_j, st_j = Tensor(cs0_np.copy()).realize(), Tensor(st0_np.copy()).realize()
    qkv_j, ba_j, gate_j = Tensor(qkv_np).realize(), Tensor(ba_np).realize(), Tensor(gate_np).realize()

    @TinyJit
    def jit_gdn(sp:UOp, tk:UOp):
      with Context(NV_PREFILL_EARLY_OUT=2):
        core = gdn_prefill(qkv_j, ba_j, cs_j, st_j, cw, dt, sa, sp, tk, k_heads=KH, qk_eps=1e-6)
        z, xq, xd, xs = gdn_post(core, gate_j, nw, tk, 1e-6)
        Tensor.realize(z, xq, xd, xs)
        return z, xq, xd, xs

    for step, tk_val in enumerate((32, 32, 7, 32, 1, 19, 32)):
      cs_j.assign(Tensor(cs0_np.copy())).realize()
      st_j.assign(Tensor(st0_np.copy())).realize()
      z, xq, xd, xs = jit_gdn(v_sp.bind(100), v_toks.bind(tk_val))
      if step >= 2: self.assertIsNotNone(jit_gdn.captured)
      ref = run_once(0, 100, tk_val)
      for name, a, b in zip(("state", "conv_state", "z", "xq", "xd", "xs"),
                            (st_j.numpy(), cs_j.numpy(), z.numpy(), xq.numpy(), xd.numpy(), xs.numpy()), ref):
        self.assertTrue(bool(np.all(a == b)), f"JIT step={step} {tk_val=} mismatch in {name}")

  def test_27b_gdn_block_schedule_uses_symbolic_scan_loop(self):
    from test.unit.test_llm_nv_gdn_prep import card_block, nv_gates_open
    blk = card_block()
    chunk = 128
    x = Tensor.randn(1, chunk, blk.config.dim).realize()
    v_toks, v_sp = UOp.variable("toks", 1, chunk), UOp.variable("start_pos", 0, blk.config.max_context - 1)
    xin, sp = x[:, :v_toks.bind(24)], v_sp.bind(256)
    blk._init_state(xin)
    Tensor.realize(blk.conv_state, blk.recurrent_state)
    with nv_gates_open(), Context(NV_PREFILL_EARLY_OUT=3):
      linear, _ = blk(xin, sp).linear_with_vars()
    scans = [call.src[0] for call in linear.src if call.op is Ops.CALL and isinstance(call.src[0].arg, KernelInfo)
             and call.src[0].arg.name == "gated_delta_prefill_nv"]
    self.assertEqual(len(scans), 1)
    info, src = _lower_sm86(scans[0])
    self.assertIn("toks", {v.expr for v in info.vars})
    self.assertIsNotNone(re.search(r"< (?:toks|data\d+_);", src))
    self.assertNotIn("< 128;", src)

class TestGqaAttnEarlyOut(unittest.TestCase):
  """AG.9 Stage 1c (bit 4): symbolic `toks` mgroup early-out in flash_prefill_gqa_nv."""

  def _gqa_sink(self, dtype, N:int, M:int, warps:int, keys:int, int8:int, use_toks:bool):
    from tinygrad.llm.kernels import nv_attn
    B, H, KVH, D = 1, 24, 4, 256
    chunks = min(nv_attn.PREFILL_CHUNKS * 32 // max(M, 32), N // nv_attn.BLOCK_N)
    sp, vt = UOp.variable("start_pos", 0, N - M), UOp.variable("toks", 1, M)
    kv = Tensor.empty(2, B, KVH, N, D // 2 if dtype == dtypes.uint8 else D, dtype=dtype).uop
    sc = Tensor.empty(2, B, KVH, N, D // 32, dtype=dtypes.float16).uop if dtype != dtypes.float16 else None
    srcs = [Tensor.empty(B, H, M, chunks, D, dtype=dtypes.float32).uop, Tensor.empty(B, H, M, chunks, 2, dtype=dtypes.float32).uop,
            Tensor.empty(B, H, M, D, dtype=dtypes.float16).uop, kv] + ([sc] if sc is not None else []) + ([Tensor(vt).uop] if use_toks else [])
    params = [UOp.placeholder_like(s, slot=i) for i, s in enumerate(srcs)]
    if dtype == dtypes.uint8: params[3] = UOp.placeholder((2, B, KVH, N, D // 8), dtypes.uint32, slot=3)
    return nv_attn._prefill_gqa_kernel(*params, valid_kv_len=sp + (vt if use_toks else M), q_start=sp, max_kv_len=N,
                                       warps=warps, keys=keys, int8=int8, toks=vt if use_toks else None)

  def test_gqa_default_off_byte_identical_and_sm86_render(self):
    from tinygrad.llm.kernels import nv_attn
    # 27B sm_86 render pins: blockIdx.x = mgroup (1..6), blockIdx.y = B*H_KV*group_count, threadIdx.x = 32, threadIdx.y = 8
    for dtype, int8 in ((dtypes.uint8, 1), (dtypes.uint8, 0), (dtypes.float16, 0)):
      with self.subTest(dtype=dtype, int8=int8):
        info, src = _lower_sm86(self._gqa_sink(dtype, 262144, 128, 8, 32, int8, use_toks=True))
        self.assertLess(len(pickle.dumps(info)), 2_000_000)
        self.assertEqual({v.expr for v in info.vars}, {"toks", "start_pos"})
        self.assertIn("int gidx0 = blockIdx.x; /* ((toks+15>>4)*3+3>>2) */", src)
        self.assertIn("int gidx1 = blockIdx.y;", src)
        self.assertIn("int lidx0 = threadIdx.x; /* 32 */", src)
        self.assertIn("int lidx1 = threadIdx.y; /* 8 */", src)
        gx, gy, gz = info.global_size
        self.assertEqual(gz, 1)
        self.assertEqual([sym_infer(gx, {"start_pos": 65536, "toks": t}) for t in (1, 16, 17, 32, 43, 64, 103, 128)],
                         [1, 1, 2, 2, 3, 3, 6, 6])
        self.assertEqual((sym_infer(gy, {"start_pos": 0, "toks": 43}), sym_infer(gy, {"start_pos": 65536, "toks": 43})), (4, 64))

    # Dispatch gate: bits without bit 4 (0, 1, 2, 3) and concrete T stay byte-identical
    kv = Tensor.zeros(2, 1, 4, 256, 128, dtype=dtypes.uint8).contiguous().realize()
    sc = Tensor.ones(2, 1, 4, 256, 8, dtype=dtypes.float16).contiguous().realize()
    q_full = Tensor.ones(1, 24, 128, 256, dtype=dtypes.float16).realize()
    vt, sp = UOp.variable("toks", 1, 128), UOp.variable("start_pos", 0, 127)
    def gqa_sink(flag:int, q_in:Tensor, valid):
      with Context(NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_INT8=1, NV_PREFILL_EARLY_OUT=flag):
        out = nv_attn.nv_prefill_attention(q_in, kv, sc, valid, sp.bind(10))
      return next(u.src[0] for u in out.uop.toposort() if u.op is Ops.CALL and u.src[0].op is Ops.SINK
                  and u.src[0].arg.name == "flash_prefill_gqa_nv")
    tk = vt.bind(24)
    ref = gqa_sink(0, q_full[:, :, :tk], sp.bind(10) + tk)
    for mask in (0, 1, 2, 3): self.assertIs(gqa_sink(mask, q_full[:, :, :tk], sp.bind(10) + tk), ref)
    self.assertIs(gqa_sink(4, q_full, sp.bind(10) + 128), gqa_sink(0, q_full, sp.bind(10) + 128))
    self.assertIsNot(gqa_sink(4, q_full[:, :, :tk], sp.bind(10) + tk), ref)
    self.assertIs(gqa_sink(7, q_full[:, :, :tk], sp.bind(10) + tk), gqa_sink(4, q_full[:, :, :tk], sp.bind(10) + tk))

  def test_gqa_int8_early_out_zero_spills_on_nvrtc_lane(self):
    # STOP condition 1: sm_86 cubin stays <= 255 regs and 0 B spill stack with symbolic toks
    from test.unit.test_llm_nv_attn import _cubin_regs_stack
    for keys in (32, 16):
      with self.subTest(keys=keys):
        _, src = _lower_sm86(self._gqa_sink(dtypes.uint8, 262144, 128, 8, keys, int8=1, use_toks=True))
        regs, stack = _cubin_regs_stack(self, src)
        self.assertLessEqual(regs, 255)
        self.assertEqual(stack, 0)

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_gqa_early_out_matches_off_and_numpy_on_python_emulator(self):
    # Exercises partial live_mgroups (surplus warps running rows >= toks), pre-merge partial[:, :, :T] slice,
    # both int8=1 (int4 cache) and int8=0 (fp16 cache), and single-@TinyJit replay across varied widths.
    from test.unit.test_llm_nv_attn import TestPrefillGQAKernel, TestPrefillKernel, _dequant_int4_np, _q8_round_np
    from tinygrad.llm.kernels import nv_attn
    rng = np.random.default_rng(19)
    B, Hq, KVH, Dh, N, M = 1, 6, 1, 64, 256, 64  # G=6, 24 m-tiles; warps=8 -> 3 mgroups (1/2/3 live)
    q_start = 93
    q_np = (rng.standard_normal((B, Hq, M, Dh)) * 0.5).astype(np.float16)
    raw_u8 = rng.integers(0, 256, size=(2, B, KVH, N, Dh // 2), dtype=np.uint8)
    sc_np = rng.uniform(0.02, 0.2, size=(2, B, KVH, N, Dh // 32)).astype(np.float16)
    kv_f16_np = (rng.standard_normal((2, B, KVH, N, Dh)) * 0.5).astype(np.float16)

    q_t = Tensor(q_np, device="PYTHON").realize()
    kv_u8, sc_t = Tensor(raw_u8, device="PYTHON").realize(), Tensor(sc_np, device="PYTHON").realize()
    kv_f16 = Tensor(kv_f16_np, device="PYTHON").realize()
    kvd_int4 = _dequant_int4_np(raw_u8[:, 0], sc_np[:, 0], Dh)
    vt, vsp = UOp.variable("toks", 1, M), UOp.variable("start_pos", 0, N - M)

    # Emulated warp shuffle for _prefill_gqa_kernel (clamped for CHECK_OOB=1, matching test_llm_nv_attn._emulated_shfl)
    from tinygrad.dtype import AddrSpace
    shfl_slot = itertools.count(300)
    def _emulated_shfl_xor(val:UOp, off:int, maximum:bool=False) -> UOp:
      lane, warp = UOp.range(nv_attn.WARP_SIZE, -1, AxisType.WARP), UOp.range(8, 1, AxisType.LOCAL)
      buf = UOp.placeholder((8 * 32,), dtypes.float32, slot=next(shfl_slot), addrspace=AddrSpace.LOCAL)
      partner = (warp * 32 + (lane ^ off)).maximum(0).minimum(8 * 32 - 1)
      other = buf.after(buf[warp * 32 + lane].store(val))[partner].load()
      return val.maximum(other) if maximum else val + other
    _ = TestPrefillGQAKernel  # imported for reference consistency

    with mock.patch.object(nv_attn, "_shfl_xor", _emulated_shfl_xor), \
         mock.patch.object(nv_attn, "_prefill_gqa_kernel", nv_attn._prefill_gqa_kernel.__wrapped__):
      for dtype, kv_t, scale_t, int8, kv_ref in (
          (dtypes.uint8, kv_u8, sc_t, 1, kvd_int4),
          (dtypes.float16, kv_f16, None, 0, kv_f16_np[:, 0].astype(np.float64))):
        for tk_val in (1, 16, 17, 43, 64):
          with self.subTest(dtype=dtype, int8=int8, toks=tk_val):
            tk, sp = vt.bind(tk_val), vsp.bind(q_start)
            with Context(NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_WARPS=8, NV_ATTN_GQA_KEYS=32, NV_ATTN_GQA_INT8=int8,
                         NV_PREFILL_EARLY_OUT=0):
              ref_off = nv_attn.nv_prefill_attention(q_t[:, :, :tk], kv_t, scale_t, sp + tk, sp)[:, :, :tk_val].numpy()[0]
            with Context(NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_WARPS=8, NV_ATTN_GQA_KEYS=32, NV_ATTN_GQA_INT8=int8,
                         NV_PREFILL_EARLY_OUT=4):
              got_on = nv_attn.nv_prefill_attention(q_t[:, :, :tk], kv_t, scale_t, sp + tk, sp)[:, :, :tk_val].numpy()[0]
            self.assertFalse(np.isnan(got_on).any())
            np.testing.assert_array_equal(got_on, ref_off)
            q_ref = _q8_round_np(q_np[0, :, :tk_val].astype(np.float32)) if int8 else q_np[0, :, :tk_val]
            ref_np = TestPrefillKernel._reference(self, q_ref, kv_ref, q_start + tk_val, q_start)
            np.testing.assert_allclose(got_on, ref_np, rtol=2e-3, atol=2e-3 * max(1.0, float(np.abs(kv_ref[1]).max())))

      # Single captured @TinyJit replayed across 64 -> 64 -> 15 -> 64 -> 1 -> 24 -> 43 -> 64 (int8=1)
      @TinyJit
      def jit_attn(q_sl:Tensor, sp:UOp, tk:UOp) -> Tensor:
        with Context(NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_WARPS=8, NV_ATTN_GQA_KEYS=32, NV_ATTN_GQA_INT8=1, NV_PREFILL_EARLY_OUT=4):
          return nv_attn.nv_prefill_attention(q_sl, kv_u8, sc_t, sp + tk, sp).realize()

      for step, tk_val in enumerate((64, 64, 15, 64, 1, 24, 43, 64)):
        tk, sp = vt.bind(tk_val), vsp.bind(q_start)
        got = jit_attn(q_t[:, :, :tk], sp, tk)[:, :, :tk_val].numpy()[0]
        if step >= 2: self.assertIsNotNone(jit_attn.captured)
        ref_np = TestPrefillKernel._reference(self, _q8_round_np(q_np[0, :, :tk_val].astype(np.float32)), kvd_int4, q_start + tk_val, q_start)
        self.assertFalse(np.isnan(got).any())
        np.testing.assert_allclose(got, ref_np, rtol=2e-3, atol=2e-3 * max(1.0, float(np.abs(kvd_int4[1]).max())))

  def test_27b_attention_block_schedule_uses_symbolic_gqa_and_imma(self):
    from test.unit.test_llm_nv_gdn_prep import _lazy_f16, nv_gates_open, q4_0_linear
    from tinygrad.llm import model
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
    from tinygrad.helpers import getenv
    getenv.cache_clear()  # getenv is lru_cached: an earlier test in this process may have read KV_INT4 as 0
    with mock.patch.dict("os.environ", {"KV_INT4": "1"}):
      blk._init_state(xin)
      Tensor.realize(blk.cache_kv, blk.cache_kv_scale, blk.freqs_cis)
    getenv.cache_clear()
    with nv_gates_open(), mock.patch.object(model, "nv_decode_attention_ok", lambda *a: True), \
         Context(NV_CUSTOM_ATTN=1, NV_ATTN_WMMA=1, NV_ATTN_GQA=1, NV_ATTN_GQA_INT8=1, NV_PREFILL_EARLY_OUT=5):
      linear, _ = blk(xin, sp).linear_with_vars()
    gqa_asts = [call.src[0] for call in linear.src if call.op is Ops.CALL and isinstance(call.src[0].arg, KernelInfo)
                and call.src[0].arg.name == "flash_prefill_gqa_nv"]
    self.assertEqual(len(gqa_asts), 1)
    info, _ = _lower_sm86(gqa_asts[0])
    gx = info.global_size[0]
    self.assertEqual([sym_infer(gx, {"start_pos": 256, "toks": t}) for t in (16, 24, 43, 128)], [1, 2, 3, 6])

if __name__ == "__main__":
  unittest.main()
