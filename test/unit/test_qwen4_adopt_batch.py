"""Q4.32: batched GDN _adopt_step / _lookup_ckpt_step state copy (NV_ADOPT_BATCH=1) -- bit-identical outputs on CPU & PYTHON emulator,
TinyJit replay across m = 0, 1, 2, sm_86 CUDA render verifying float4/half4 vectorization and distinct block guards, plus a DEV=NV helper."""
import sys, unittest
from types import SimpleNamespace
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.kernels.nv import ADOPT_BATCH_BLOCKS, ADOPT_THREADS, _gdn_batch_copy_kernel, gdn_batch_copy
from tinygrad.llm.model import GatedDeltaNetBlock, Transformer
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo


def compare_adopt_batch(dev:str="NV", count:int=8, slots:int=3, shape:tuple[int, ...]=(1, 32, 128, 128),
                        dtype=dtypes.float32, seed:int=17):
  """Card/emulator helper: compare gdn_batch_copy (adopt across m=0..slots-1 and ckpt to slot 0) against numpy ground truth."""
  rng = np.random.default_rng(seed)
  np_dt = np.float16 if dtype == dtypes.float16 else np.float32
  tracks_np = [rng.standard_normal((slots, *shape)).astype(np_dt) for _ in range(count)]
  live_np = [rng.standard_normal(shape).astype(np_dt) for _ in range(count)]
  dsts = [Tensor(a.copy(), device=dev).contiguous().realize() for a in live_np]
  srcs = [Tensor(a.copy(), device=dev).contiguous().realize() for a in tracks_np]
  mv = UOp.variable("adopt_m", 0, slots - 1)
  for m in range(slots):
    Tensor.realize(gdn_batch_copy(dsts, srcs, mv.bind(m)))
    for k in range(count):
      np.testing.assert_array_equal(dsts[k].numpy(), tracks_np[k][m], err_msg=f"adopt m={m} block={k}")
  # now test ckpt: copy distinct live tensors into slot 0 of tracks, leaving slots 1..slots-1 untouched
  new_live_np = [rng.standard_normal(shape).astype(np_dt) for _ in range(count)]
  new_live = [Tensor(a.copy(), device=dev).contiguous().realize() for a in new_live_np]
  Tensor.realize(gdn_batch_copy(srcs, new_live, to_slot0=True))
  for k in range(count):
    got = srcs[k].numpy()
    np.testing.assert_array_equal(got[0], new_live_np[k], err_msg=f"ckpt slot0 block={k}")
    np.testing.assert_array_equal(got[1:], tracks_np[k][1:], err_msg=f"ckpt untouched slots block={k}")


class TestAdoptBatchCopy(unittest.TestCase):
  def test_adopt_and_ckpt_cpu(self):
    for count, shape, dtype in ((6, (1, 3, 256), dtypes.float16), (8, (1, 4, 16, 16), dtypes.float32), (3, (1, 3, 260), dtypes.float16)):
      with self.subTest(count=count, shape=shape, dtype=dtype):
        compare_adopt_batch("CPU", count=count, slots=3, shape=shape, dtype=dtype, seed=count)

  @unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
  def test_adopt_and_ckpt_python_emulator(self):
    # PYTHON has has_local=True so this exercises the full 256-thread LOCAL CUDA layout on the emulator (including tail masking).
    for count, shape, dtype in ((2, (1, 3, 64), dtypes.float16), (3, (1, 2, 16, 16), dtypes.float32), (2, (1, 3, 300), dtypes.float16)):
      with self.subTest(count=count, shape=shape, dtype=dtype), Context(DEV="PYTHON"):
        compare_adopt_batch("PYTHON", count=count, slots=3, shape=shape, dtype=dtype, seed=50 + count)

  def test_transformer_adopt_and_ckpt_jit_replay(self):
    """End-to-end Transformer._adopt_step + _lookup_ckpt_step inside TinyJit with 10 GDN blocks (chunks 8 + 2) across m = 2, 0, 1."""
    rng = np.random.default_rng(7)
    n_blocks, slots = 10, 3
    class _FakeGDN(GatedDeltaNetBlock):
      def __init__(self, c_live, r_live, c_trk, r_trk):
        self.conv_state, self.recurrent_state, self.spec_track = c_live, r_live, (c_trk, r_trk)
    c_trks = [rng.standard_normal((slots, 1, 3, 32)).astype(np.float16) for _ in range(n_blocks)]
    r_trks = [rng.standard_normal((slots, 1, 2, 8, 8)).astype(np.float32) for _ in range(n_blocks)]
    def make_model():
      blks = [_FakeGDN(Tensor.zeros(1, 3, 32, dtype=dtypes.float16, device="CPU").realize(),
                       Tensor.zeros(1, 2, 8, 8, dtype=dtypes.float32, device="CPU").realize(),
                       Tensor(c_trks[i].copy(), device="CPU").realize(),
                       Tensor(r_trks[i].copy(), device="CPU").realize()) for i in range(n_blocks)]
      m = SimpleNamespace(blk=blks, ple=None, spec_jit={})
      m._batch_gdn_copies = Transformer._batch_gdn_copies.__get__(m)
      m._adopt_step = Transformer._adopt_step.__get__(m)
      m._lookup_ckpt_step = Transformer._lookup_ckpt_step.__get__(m)
      return m
    mv = UOp.variable("adopt_m", 0, slots - 1)
    with mock.patch("tinygrad.llm.model.nv_custom_kernels_supported", return_value=True):
      # Verify kernel launch count drops from 20 -> 4 (conv: 8+2, rec: 8+2) on fresh models
      m_cnt = make_model()
      pairs = [p for b in m_cnt.blk for p in ((b.conv_state, b.spec_track[0]), (b.recurrent_state, b.spec_track[1]))]
      with Context(NV_ADOPT_BATCH=1): ops_on = m_cnt._batch_gdn_copies(pairs, mv.bind(0))
      with Context(NV_ADOPT_BATCH=0): ops_off = m_cnt._batch_gdn_copies(pairs, mv.bind(0))
      self.assertEqual(len(ops_on), 4)
      self.assertEqual(len(ops_off), 20)
      names = [u.arg.name for op in ops_on for u in op.uop.toposort() if u.op is Ops.SINK and isinstance(u.arg, KernelInfo)]
      self.assertEqual(names, ["gdn_adopt_batch_nv"] * 4)
      m_batched, m_plain = make_model(), make_model()
      # Capture and replay inside TinyJit across m = 2, 0, 1
      j_on, j_off = TinyJit(m_batched._adopt_step), TinyJit(m_plain._adopt_step)
      j_on.cnt = j_off.cnt = 1
      for mval in (2, 0, 1):
        with Context(NV_ADOPT_BATCH=1): j_on(mv.bind(mval))
        with Context(NV_ADOPT_BATCH=0): j_off(mv.bind(mval))
        for i in range(n_blocks):
          np.testing.assert_array_equal(m_batched.blk[i].conv_state.numpy(), m_plain.blk[i].conv_state.numpy())
          np.testing.assert_array_equal(m_batched.blk[i].recurrent_state.numpy(), m_plain.blk[i].recurrent_state.numpy())
          np.testing.assert_array_equal(m_batched.blk[i].conv_state.numpy(), c_trks[i][mval])
          np.testing.assert_array_equal(m_batched.blk[i].recurrent_state.numpy(), r_trks[i][mval])
      # Checkpoint live state (currently m=1) into slot 0 via TinyJit and verify slots 1..2 untouched
      jc = TinyJit(m_batched._lookup_ckpt_step)
      jc.cnt = 1
      with Context(NV_ADOPT_BATCH=1): jc()
      for i in range(n_blocks):
        np.testing.assert_array_equal(m_batched.blk[i].spec_track[0].numpy()[0], c_trks[i][1])
        np.testing.assert_array_equal(m_batched.blk[i].spec_track[0].numpy()[1:], c_trks[i][1:])
        np.testing.assert_array_equal(m_batched.blk[i].spec_track[1].numpy()[0], r_trks[i][1])
        np.testing.assert_array_equal(m_batched.blk[i].spec_track[1].numpy()[1:], r_trks[i][1:])


class TestAdoptBatchRender(unittest.TestCase):
  def test_sm86_render_vectorized_and_guarded(self):
    from test.unit.test_llm_nv_scan import _render_cuda
    from test.unit.test_qwen4_decode_glue import _bound_globals
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.helpers import Target
    from tinygrad.llm.kernels.amd import kernel_var
    from tinygrad.renderer.cstyle import CUDARenderer
    ren = CUDARenderer(Target("NV", arch="sm_86"))
    mv = kernel_var(UOp.variable("adopt_m", 0, 2))
    self.assertLessEqual(2 * ADOPT_BATCH_BLOCKS * 8 + 4, 160)  # stays within ops_nv.py's 0x200 - 0x160 QMD margin
    for to_slot0 in (False, True):
      for count, shape, dtype, vec_frag in ((8, (1, 32, 128, 128), dtypes.float32, "float4"),
                                            (6, (1, 3, 8192), dtypes.float16, "half4"),
                                            (8, (1, 3, 8192), dtypes.float16, "half4")):
        n_elems = int(np.prod(shape))
        if to_slot0:
          dsts = [UOp.placeholder((3, *shape), dtype, slot=k) for k in range(count)]
          srcs = [UOp.placeholder(shape, dtype, slot=count + k) for k in range(count)]
          slot = None
        else:
          dsts = [UOp.placeholder(shape, dtype, slot=k) for k in range(count)]
          srcs = [UOp.placeholder((3, *shape), dtype, slot=count + k) for k in range(count)]
          slot = mv
        sink = _gdn_batch_copy_kernel(*dsts, *srcs, count=count, n_elems=n_elems, vec=4, threads=ADOPT_THREADS, slot=slot, to_slot0=to_slot0)
        with self.subTest(to_slot0=to_slot0, count=count, dtype=dtype):
          self.assertEqual(_bound_globals(sink), tuple(range(2 * count)))
          full = full_rewrite_to_sink(sink, ren, optimize=False)
          pi = ProgramInfo.from_sink(full, ren.target)
          self.assertEqual(pi.local_size, (ADOPT_THREADS, 1, 1))
          src = _render_cuda(sink)
          self.assertIn(vec_frag, src)
          # every dst buffer must appear in its own guarded store
          for k in range(count):
            self.assertIn(f"data{k}_", src)
          self.assertGreaterEqual(src.count("if ("), count)


if __name__ == "__main__":
  unittest.main()
