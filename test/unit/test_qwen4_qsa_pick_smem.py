"""Q4.40: qsa_pick_nv / qsa_bitmap_nv shared-memory survivor compaction (NV_QSA_PICK_SMEM=1) -- bit-identical vs NV_QSA_PICK_SMEM=0 across
exact switch-over (4096 and 4097 survivors), tie groups straddling 4096, adversarial all-equal global fallback, small fills (every visible
pool survives the compaction), and prefill bitmap; sm_86 CUDA render + nvrtc compile at 262k/393k (bound and int start_pos) + reusable
DEV=NV card check helpers."""
import functools, os, re, shutil, unittest
from unittest import mock
import numpy as np
from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.llm.kernels import nv_qsa
from tinygrad.llm.kernels.nv_qsa import PICK_SMEM_CAP, PICK_SMEM_LO
from tinygrad.uop.ops import ProgramInfo


def _make_bits(rng:np.random.Generator, T:int, NPpad:int, n_vis:int, mode:str) -> np.ndarray:
  """Construct fp32-bit-pattern score rows exercising specific Q4.35 survivor counts right after resolving bits 30..PICK_SMEM_LO."""
  v_bin = np.int32(0x40800000)  # float32(4.0), aligned to 1 << 19
  v_lo = np.int32(0x40000000)   # float32(2.0) < v_bin
  span = (1 << PICK_SMEM_LO) - 1
  arr = np.zeros((T, NPpad), dtype=np.int32)
  for t in range(T):
    if n_vis == 0: continue
    if mode in ("exact_4096", "exact_4097", "realistic_compact"):
      k_surv = {"exact_4096": PICK_SMEM_CAP, "exact_4097": PICK_SMEM_CAP + 1, "realistic_compact": min(1200, n_vis)}[mode]
      assert n_vis >= k_surv
      row = rng.integers(int(v_lo) - 50000, int(v_lo) + 50000, size=n_vis, dtype=np.int32)
      idx = rng.choice(n_vis, size=k_surv, replace=False)
      vals = rng.integers(0, span, size=k_surv, dtype=np.int32) + v_bin
      # inject a tie cluster right around the 512th largest value so tie-breaking order is also verified
      if k_surv >= 600:
        order = np.argsort(vals)
        tie_val = vals[order[-512]]
        vals[order[-540:-480]] = tie_val
      row[idx] = vals
    elif mode == "straddle_tie":
      # 300 strictly above + 4200 equal ties at v_bin+500 (tie group straddles 4096 and n_top=512) + rest below v_bin
      assert n_vis >= 4500
      row = np.full(n_vis, v_lo, dtype=np.int32)
      perm = rng.permutation(n_vis)
      row[perm[:300]] = v_bin + np.int32(1000)
      row[perm[300:4500]] = v_bin + np.int32(500)
    elif mode == "all_equal":
      row = np.full(n_vis, v_bin + np.int32(7), dtype=np.int32)
    elif mode == "pass0_ties":
      vals = rng.integers(int(v_lo), int(v_bin) + span, size=n_vis, dtype=np.int32)
      if n_vis >= 64: vals[rng.choice(n_vis, size=min(80, n_vis), replace=False)] = vals[n_vis // 2]
      row = vals
    elif mode == "zero_scores":
      row = np.zeros(n_vis, dtype=np.int32)
    else:
      raise ValueError(f"unknown mode {mode}")
    arr[t, :n_vis] = row
  return arr


def compare_qsa_pick_smem(dev:str="NV", T:int=3, NP:int=49152, sp:int=190000, pool:int=4, n_top:int=512,
                          mode:str="realistic_compact", seed:int=23, max_ctx:int|None=None):
  """Card/emulator helper: run _qsa_pick_kernel with smem=True vs smem=False; pass max_ctx to bind a symbolic start_pos Variable (as the model
  does in qsa_select / mtp_head.prefill). Returns ((cells_new, valid_new), (cells_old, valid_old))."""
  step = nv_qsa.SEL_THREADS * nv_qsa.PER
  NPpad = -(-NP // step) * step
  n_vis_max = (sp + T) // pool
  rng = np.random.default_rng(seed)
  bits_t = Tensor(_make_bits(rng, T, NPpad, n_vis_max, mode), device=dev).contiguous().realize()
  S = n_top * pool + pool - 1
  if max_ctx is not None:
    sp_var = UOp.variable("start_pos", 0, max_ctx - 1).bind(sp)
    binds, sp_arg = [Tensor(sp_var)], nv_qsa._unbind(sp_var)
  else:
    binds, sp_arg = [], sp
  outs = []
  for sm in (True, False):
    fxn = functools.partial(nv_qsa._qsa_pick_kernel, start_pos=sp_arg, pool=pool, n_top=n_top, smem=sm)
    c, v = Tensor.custom_kernel(Tensor.empty(T, S, dtype=dtypes.int32, device=dev),
                                Tensor.empty(T, S, dtype=dtypes.bool, device=dev), bits_t, *binds, fxn=fxn)[:2]
    outs.append((c.numpy(), v.numpy()))
  return outs[0], outs[1]


def compare_qsa_bitmap_smem(dev:str="NV", T:int=2, NP:int=6144, sp:int=18400, pool:int=4, n_top:int=512,
                            mode:str="exact_4096", seed:int=29, max_ctx:int|None=None, Tm:int|None=None):
  """Card/emulator helper: run _qsa_bitmap_kernel with smem=True vs smem=False; pass max_ctx (and optional Tm) to bind symbolic start_pos /
  toks Variables (as the model's qsa_bitmap does). Returns (words_new, words_old)."""
  step = nv_qsa.SEL_THREADS * nv_qsa.PER
  NPpad = -(-NP // step) * step
  n_words = NPpad // 32
  rows_alloc = T if Tm is None else Tm
  n_vis_max = (sp + T) // pool
  rng = np.random.default_rng(seed)
  bits_t = Tensor(_make_bits(rng, rows_alloc, NPpad, n_vis_max, mode), device=dev).contiguous().realize()
  if max_ctx is not None:
    sp_var = UOp.variable("start_pos", 0, max_ctx - 1).bind(sp)
    t_var = UOp.variable("toks", 1, rows_alloc).bind(T)
    binds = [Tensor(sp_var), Tensor(t_var)]
    sp_arg, rows_arg = nv_qsa._unbind(sp_var), nv_qsa._unbind(t_var)
  else:
    binds, sp_arg, rows_arg = [], sp, T
  outs = []
  for sm in (True, False):
    fxn = functools.partial(nv_qsa._qsa_bitmap_kernel, start_pos=sp_arg, pool=pool, n_top=n_top, rows=rows_arg,
                            end=sp_arg + rows_arg, smem=sm)
    w = Tensor.custom_kernel(Tensor.empty(rows_alloc, n_words, dtype=dtypes.uint32, device=dev), bits_t, *binds, fxn=fxn)[0]
    outs.append(w.numpy()[:T])
  return outs[0], outs[1]


class TestQSAPickSmemEmulator(unittest.TestCase):
  def _emu(self, warps:int=2):
    from test.unit.test_llm_nv_qsa import emulated
    return emulated(warps)

  def test_decode_switchover_ties_and_pass0(self):
    # Every edge case at full PICK_SMEM_CAP=4096: exact 4096 (compacts), 4097 (global), tie straddling 4096 (global), all-equal (global),
    # realistic <4096 (compacts), small fills where every visible pool survives: 4096, 500, 100 (below budget), 0 pools.
    cases = [
      ("exact_4096",        4608, 18400, 1, 512),  # n_vis = 4600, c_surv == 4096 -> pass-6 smem compact
      ("exact_4097",        4608, 18400, 1, 512),  # n_vis = 4600, c_surv == 4097 -> global fallback
      ("straddle_tie",      4608, 18400, 1, 512),  # 300 strict + 4200 ties straddling 4096 -> global fallback
      ("all_equal",         4608, 18400, 1, 512),  # all 4600 equal -> global fallback
      ("realistic_compact", 4608, 18400, 2, 512),  # n_vis = 4600, 1200 survivors, T=2 -> pass-6 smem compact
      ("pass0_ties",        4096, 16383, 1, 512),  # n_vis == 4096 exact -> smem
      ("pass0_ties",         512,  2000, 2, 512),  # n_vis == 500 (2k fill), T=2 -> smem
      ("pass0_ties",         256,   400, 2, 512),  # n_vis == 100 < n_top (below budget) -> smem
      ("zero_scores",        256,     0, 2, 512),  # n_vis == 0 (zero complete pools) -> smem
      ("zero_scores",       4608, 18400, 1, 512),  # n_vis == 4600 all zeros -> global fallback
    ]
    with Context(DEV="PYTHON"), self._emu(2):
      for i, (mode, NP, sp, T, n_top) in enumerate(cases):
        with self.subTest(mode=mode, NP=NP, sp=sp, T=T):
          (cn, vn), (co, vo) = compare_qsa_pick_smem("PYTHON", T=T, NP=NP, sp=sp, pool=4, n_top=n_top, mode=mode, seed=100 + i)
          np.testing.assert_array_equal(vn, vo)
          np.testing.assert_array_equal(cn, co)
      # Symbolic bound start_pos (matching mtp_head.prefill T=1 sp=0 and VERIFY T=2 at switch-over):
      for i, (mode, NP, sp, T, mc) in enumerate([("zero_scores", 4608, 0, 1, 18432), ("exact_4096", 4608, 18400, 1, 18432)]):
        with self.subTest(bound=True, mode=mode, sp=sp, T=T):
          (cn, vn), (co, vo) = compare_qsa_pick_smem("PYTHON", T=T, NP=NP, sp=sp, pool=4, n_top=512, mode=mode, seed=150 + i, max_ctx=mc)
          np.testing.assert_array_equal(vn, vo)
          np.testing.assert_array_equal(cn, co)

  def test_prefill_bitmap_switchover_and_pass0(self):
    cases = [
      ("exact_4096", 4608, 18400, 1),
      ("exact_4097", 4608, 18400, 1),
      ("all_equal",  4608, 18400, 1),
      ("pass0_ties",  512,  2000, 2),
    ]
    with Context(DEV="PYTHON"), self._emu(2), \
         mock.patch.object(nv_qsa, "_qsa_bitmap_kernel", functools.cache(nv_qsa._qsa_bitmap_kernel.__wrapped__)):
      for i, (mode, NP, sp, T) in enumerate(cases):
        with self.subTest(mode=mode, NP=NP, sp=sp, T=T):
          got, want = compare_qsa_bitmap_smem("PYTHON", T=T, NP=NP, sp=sp, pool=4, n_top=512, mode=mode, seed=200 + i)
          np.testing.assert_array_equal(got, want)
      # bound start_pos and token count Variables, as the model's qsa_bitmap passes them (compacts, then the global fallback)
      for i, mode in enumerate(("exact_4096", "exact_4097")):
        with self.subTest(bound=True, mode=mode):
          got, want = compare_qsa_bitmap_smem("PYTHON", T=1, NP=4608, sp=18400, pool=4, n_top=512, mode=mode, seed=250 + i, max_ctx=18432, Tm=2)
          np.testing.assert_array_equal(got, want)


def _assert_valid_cuda_scopes(src:str) -> None:
  """Lexical C++ brace-scope check: every alu/val/cast/buf/Ridx/gidx/lidx identifier used in a rendered CUDA kernel must be declared in an
  enclosing scope before use (catches linearizer scope leaks like void-RANGE hoisting without needing nvrtc)."""
  decl_re = re.compile(r"\b(?:int|uint|float|bool|long|half|float4|int4|uint4|short)\s+([A-Za-z_]\w*)\b")
  for_re = re.compile(r"\bfor\s*\(\s*(?:int|uint)\s+([A-Za-z_]\w*)\b")
  id_re = re.compile(r"\b(?:alu|val|cast|buf|Ridx|gidx|lidx|data)\d+\w*\b")
  scopes: list[set[str]] = [set()]
  in_body = False
  for lineno, raw in enumerate(src.splitlines(), 1):
    line = raw.split("/*")[0].strip()
    if not in_body:
      if "__global__" in line:
        scopes[0].update(re.findall(r"\b(data\d+\w*)\b", line))
        if "{" in line:
          in_body = True
          scopes.append(set())
      continue
    if line.startswith("}"):
      scopes.pop()
      if len(scopes) == 1: break
      continue
    m_for = for_re.search(line)
    if m_for:
      # check RHS of for-header before pushing loop body scope
      hdr_ids = set(id_re.findall(line)) - {m_for.group(1)}
      defined = set().union(*scopes)
      missing = sorted(hdr_ids - defined)
      assert not missing, f"line {lineno}: undefined {missing} in {raw.strip()}"
      scopes.append({m_for.group(1)})
      continue
    if line.startswith(("for (", "if (")) and line.endswith("{"):
      used = set(id_re.findall(line))
      defined = set().union(*scopes)
      missing = sorted(used - defined)
      assert not missing, f"line {lineno}: undefined {missing} in {raw.strip()}"
      scopes.append(set())
      continue
    lhs_decl: set[str] = set()
    if "=" in line and not line.startswith(("if ", "*(", "*((float")):
      lhs, rhs = line.split("=", 1)
      lhs_decl.update(decl_re.findall(lhs))
      used = set(id_re.findall(rhs))
    else:
      lhs_decl.update(decl_re.findall(line))
      used = set(id_re.findall(line)) - lhs_decl
    defined = set().union(*scopes)
    missing = sorted(used - defined)
    assert not missing, f"line {lineno}: undefined {missing} in {raw.strip()}"
    scopes[-1].update(lhs_decl)


_CASES = [(kind, T, max_ctx, bound) for max_ctx in (262144, 393216) for bound in (True, False)
          for kind, T in (("decode", 1), ("decode", 3), ("decode", 4), ("bitmap", 128))]

@functools.cache
def _render(kind:str, T:int, max_ctx:int, bound:bool) -> tuple[str, tuple[int, ...]]:
  """sm_86 CUDA source + global slots of the smem kernel as the model builds it: start_pos the bound Variable (kernel_var) or an int, the
  bitmap's token count a Variable 1..128 when bound (else T rows)"""
  from tinygrad.codegen import full_rewrite_to_sink, pm_to_program
  from tinygrad.helpers import DEV
  from tinygrad.llm.kernels.amd import kernel_var
  from tinygrad.renderer.cstyle import CUDARenderer
  from tinygrad.uop.ops import Ops, PatternMatcher, graph_rewrite
  with mock.patch("tinygrad.runtime.support.compiler_cuda._get_server", return_value=None):
    ren = CUDARenderer(DEV.target("NV", arch="sm_86"))
  NPpad = -(-((max_ctx + 128) // 4) // 2048) * 2048
  sp = kernel_var(UOp.variable("start_pos", 0, max_ctx - 1)) if bound else 190000
  if kind == "decode":
    S = 512 * 4 + 3
    sink = nv_qsa._qsa_pick_kernel(UOp.placeholder((T, S), dtypes.int32, slot=0), UOp.placeholder((T, S), dtypes.bool, slot=1),
                                   UOp.placeholder((T, NPpad), dtypes.int32, slot=2), start_pos=sp, pool=4, n_top=512, smem=True)
  else:
    rows = kernel_var(UOp.variable("toks", 1, T)) if bound else T
    sink = nv_qsa._qsa_bitmap_kernel(UOp.placeholder((T, NPpad // 32), dtypes.uint32, slot=0), UOp.placeholder((T, NPpad), dtypes.int32, slot=1),
                                     start_pos=sp, pool=4, n_top=512, rows=rows, end=sp + rows, smem=True)
  full = full_rewrite_to_sink(sink, ren)
  pi = ProgramInfo.from_sink(full, ren.target)
  prg = graph_rewrite(UOp(Ops.PROGRAM, src=(full,), arg=pi), PatternMatcher([p for p in pm_to_program.patterns if p[1].__name__ != "do_compile"]),
                      ctx=ren)
  return next(u.arg for u in prg.src if u.op is Ops.SOURCE), pi.globals

class TestQSAPickSmemRender(unittest.TestCase):
  def test_sm86_render_262k_and_393k(self):
    for kind, T, max_ctx, bound in _CASES:
      with self.subTest(kind=kind, T=T, max_ctx=max_ctx, bound=bound):
        src, globs = _render(kind, T, max_ctx, bound)
        self.assertEqual(globs, (0, 1, 2) if kind == "decode" else (0, 1))
        self.assertIn("__shared__ __align__(16) int", src)
        self.assertIn(f"[{PICK_SMEM_CAP}]", src)
        self.assertIn("__shfl_sync", src)
        _assert_valid_cuda_scopes(src)

@unittest.skipIf(shutil.which("docker") is None or os.environ.get("NVRTC_GATE", "1") == "0", "nvrtc runs in the docker compile lane")
class TestQSAPickSmemCompile(unittest.TestCase):
  def test_nvrtc_compiles(self):
    from tinygrad.helpers import DEV
    from tinygrad.renderer.cstyle import CUDARenderer
    compiler = CUDARenderer(DEV.target("NV", arch="sm_86")).compiler
    for kind, T, max_ctx, bound in _CASES:
      with self.subTest(kind=kind, T=T, max_ctx=max_ctx, bound=bound):
        self.assertGreater(len(compiler.compile(_render(kind, T, max_ctx, bound)[0])), 0)


if __name__ == "__main__":
  unittest.main()
