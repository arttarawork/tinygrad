import unittest, tempfile, os, sqlite3, pickle
from dataclasses import replace
import numpy as np
from tinygrad import Tensor, Device
from tinygrad.helpers import Context, getenv, diskcache_put, diskcache_get_raw, VERSION
import tinygrad.helpers as helpers
import tinygrad.codegen as cg
from tinygrad.uop.ops import UOp, Ops, KernelInfo, ProgramInfo
from tinygrad.codegen.opt import Opt, OptOps
import tinygrad.codegen.opt.search  # noqa: F401  # registers BEAM_CACHE_ONLY

class TestProgramDiskcache(unittest.TestCase):
  def setUp(self):
    # lower in this process (the worker pool would lower in other processes, out of reach of the spy and the temp database)
    self.par = Context(PARALLEL=0)
    self.par.__enter__()
    # a temp cache database: never the real one
    self.tmp = tempfile.TemporaryDirectory()
    self.old_db, helpers.CACHEDB = helpers.CACHEDB, os.path.join(self.tmp.name, "cache.db")
    helpers._db_connection.conn, helpers._db_tables = None, set()
    cg.to_program_cache.clear()
    for k in cg.program_diskcache_stats: cg.program_diskcache_stats[k] = 0
    self.calls = 0
    self.orig = cg.do_to_program
    def spy(ast, ren):
      self.calls += 1
      return self.orig(ast, ren)
    cg.do_to_program = spy

  def tearDown(self):
    cg.do_to_program = self.orig
    if (c:=getattr(helpers._db_connection, "conn", None)) is not None: c.close()
    helpers.CACHEDB, helpers._db_connection.conn, helpers._db_tables = self.old_db, None, set()
    cg.to_program_cache.clear()
    self.tmp.cleanup()
    self.par.__exit__()

  def tables(self) -> set[str]:
    with sqlite3.connect(helpers.CACHEDB) as c: return {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}

  def plain_ast(self) -> tuple[UOp, object]:
    got: list = []
    def grab(ast, ren):
      got.append((ast, ren))
      return self.orig(ast, ren)
    cg.do_to_program = grab
    with Context(PROGRAM_DISKCACHE=0): (Tensor.arange(256).float().reshape(16, 16).contiguous() * 3 + 1).numpy()
    cg.do_to_program = lambda ast, ren: (setattr(self, "calls", self.calls+1), self.orig(ast, ren))[1]
    cg.to_program_cache.clear()
    return [g for g in got if g[0].op is Ops.SINK][-1]

  def program_ast(self) -> UOp:
    src = "void k(float* restrict data0, float* restrict data1) { for (int i=0;i<4;i++) data0[i]=data1[i]*2.0f; }"
    b0, b1 = UOp.new_buffer("CPU", 4, Tensor([0.]).dtype), UOp.new_buffer("CPU", 4, Tensor([0.]).dtype)
    sink = UOp.sink(b0, b1, arg=KernelInfo(name="k"))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src)),
               arg=ProgramInfo(name="k", global_size=(1, 1, 1), local_size=(1, 1, 1), globals=(0, 1)))

  def twice(self, ast, ren):
    p1 = cg.to_program(ast, ren)
    cg.to_program_cache.clear()
    p2 = cg.to_program(ast, ren)
    cg.to_program_cache.clear()
    return p1, p2

  def assert_same_program(self, p1:UOp, p2:UOp):
    self.assertIs(p2.op, Ops.PROGRAM)
    self.assertEqual(p1.key, p2.key)
    self.assertEqual([u.arg for u in p1.src if u.op is Ops.SOURCE], [u.arg for u in p2.src if u.op is Ops.SOURCE])
    self.assertEqual(p1.arg, p2.arg)

  def test_default_off(self):
    ast, ren = self.plain_ast()
    self.calls = 0
    self.twice(ast, ren)
    self.assertEqual(self.calls, 2)
    self.assertNotIn(f"program_{VERSION}", self.tables())
    self.assertEqual(sum(cg.program_diskcache_stats.values()), 0)

  def test_on_plain_kernel(self):
    ast, ren = self.plain_ast()
    self.calls = 0
    with Context(PROGRAM_DISKCACHE=1): p1, p2 = self.twice(ast, ren)
    self.assertEqual(self.calls, 1)
    self.assert_same_program(p1, p2)
    self.assertEqual((cg.program_diskcache_stats["stores"], cg.program_diskcache_stats["hits"]), (1, 1))
    self.assertIn("hits 1", cg.program_diskcache_report())

  def test_on_program_rooted(self):
    ren = Device["CPU"].renderer
    with Context(PROGRAM_DISKCACHE=1): p1, p2 = self.twice(self.program_ast(), ren)
    self.assertEqual(self.calls, 1)
    self.assert_same_program(p1, p2)
    self.assertEqual(p1.src[-1].arg, p2.src[-1].arg)  # same BINARY

  def test_program_runs(self):
    def f(): return ((Tensor.arange(64).float().reshape(8, 8) @ Tensor.ones(8, 8)).relu().sum(axis=1) + 2).numpy()
    with Context(PROGRAM_DISKCACHE=1):
      ref = f()
      stores = cg.program_diskcache_stats["stores"]
      self.assertGreater(stores, 0)
      cg.to_program_cache.clear()
      self.calls = 0
      out = f()
    self.assertEqual(self.calls, 0)
    self.assertGreaterEqual(cg.program_diskcache_stats["hits"], 1)
    np.testing.assert_allclose(out, ref)
    np.testing.assert_allclose(ref, (np.arange(64, dtype=np.float32).reshape(8, 8) @ np.ones((8, 8), np.float32)).sum(axis=1) + 2)

  def test_salt_contextvar(self):
    ast, ren = self.plain_ast()
    self.calls = 0
    with Context(PROGRAM_DISKCACHE=1):
      cg.to_program(ast, ren)
      cg.to_program_cache.clear()
      self.assertFalse(any(v is helpers.ContextVar._cache["SPLIT_REDUCEOP"] for v in cg.to_program_config))
      with Context(SPLIT_REDUCEOP=0): cg.to_program(ast, ren)
    self.assertEqual(self.calls, 2)
    self.assertEqual(cg.program_diskcache_stats["misses"], 2)

  def test_key_ignores_path_and_user(self):
    # Q4.34: the same kernel keyed from two differently started processes (another PATH / USER) is one entry
    from unittest.mock import patch
    ast, ren = self.plain_ast()
    k = cg._program_disk_key(ast, ren)
    with patch.dict(os.environ, {"PATH": "/somewhere/else", "USER": "nobody"}): self.assertEqual(cg._program_disk_key(ast, ren), k)
    with patch.dict(os.environ, {"BEAM_CACHE_ONLY": "7"}): self.assertNotEqual(cg._program_disk_key(ast, ren), k)

  def test_key_ignores_contextvar_registration(self):
    # modules imported by the first lowering register ContextVars: the key must not depend on whether that happened yet
    ast, ren = self.plain_ast()
    k1 = cg._program_disk_key(ast, ren)
    helpers.ContextVar("Q420_LAZY_TEST_VAR", 0)
    self.assertEqual(k1, cg._program_disk_key(ast, ren))
    with Context(Q420_LAZY_TEST_VAR=1): self.assertNotEqual(k1, cg._program_disk_key(ast, ren))

  def test_review_fixes(self):
    # Gemini's review of 9626a825d: tag in the key; worker-pinned and serve-only knobs out of the salt; CCACHE=0 keeps off the disk
    from unittest.mock import patch
    ast, ren = self.plain_ast()
    k = cg._program_disk_key(ast, ren)
    self.assertEqual(ast.key, ast.rtag("x").key)
    self.assertNotEqual(k, cg._program_disk_key(ast.rtag("x"), ren))
    tms = helpers.ContextVar._cache["TRACK_MATCH_STATS"].value
    with Context(ALLOW_DEVICE_USAGE=0, TRACK_MATCH_STATS=tms + 1): self.assertEqual(k, cg._program_disk_key(ast, ren))
    with patch.dict(os.environ, {"STARTUP_STACKS": "5"}): self.assertEqual(k, cg._program_disk_key(ast, ren))
    with patch.dict(os.environ, {"BEAM_UPCAST_MAX": "3"}): self.assertNotEqual(k, cg._program_disk_key(ast, ren))
    self.calls = 0
    with Context(PROGRAM_DISKCACHE=1, CCACHE=0):
      cg.to_program(ast, ren)
      cg.to_program_cache.clear()
      cg.to_program(ast, ren)
    self.assertEqual((self.calls, cg.program_diskcache_stats["stores"], cg.program_diskcache_stats["hits"]), (2, 0, 0))

  def test_salt_source(self):
    ast, ren = self.plain_ast()
    self.calls = 0
    orig = cg._source_salt
    with Context(PROGRAM_DISKCACHE=1):
      cg.to_program(ast, ren)
      cg.to_program_cache.clear()
      try:
        cg._source_salt = lambda: ("another tree", orig()[1], orig()[2])
        cg.to_program(ast, ren)
      finally: cg._source_salt = orig
    self.assertEqual(self.calls, 2)
    self.assertEqual(cg.program_diskcache_stats["misses"], 2)

  def test_beam_winner_change_is_never_served(self):
    # the served path: a jit kernel with beam set, BEAM_CACHE_ONLY on this device: lowering reads the beam_search table, a miss means
    # hand-coded opts. A winner that appears, changes or is purged after the program was stored must relower.
    ast, ren = self.plain_ast()
    ast = ast.replace(arg=replace(ast.arg, beam=1))
    old_env = os.environ.get("BEAM_CACHE_ONLY_DEVS")
    os.environ["BEAM_CACHE_ONLY_DEVS"] = "CPU"
    getenv.cache_clear()
    try:
      with Context(PROGRAM_DISKCACHE=1, BEAM_CACHE_ONLY=1):
        p_hand = cg.to_program(ast, ren)
        cg.to_program_cache.clear()
        deps, _ = pickle.loads(diskcache_get_raw("program", cg._program_disk_key(ast, ren)))
        beam_deps = [d for d in deps if d[0] == "beam_search"]
        self.assertEqual(len(beam_deps), 1)
        self.assertIsNone(beam_deps[0][2])  # no winner when it was lowered
        beam_key = dict(beam_deps[0][1])
        self.assertIs(cg.to_program(ast, ren), p_hand)  # unchanged table: a hit
        self.assertEqual(self.calls, 1)
        cg.to_program_cache.clear()

        # a winner appears (no opts at all: different from the hand-coded ones)
        self.assertNotEqual(p_hand.src[0].arg.applied_opts, ())
        diskcache_put("beam_search", beam_key, [])
        p_win = cg.to_program(ast, ren)
        cg.to_program_cache.clear()
        self.assertEqual(self.calls, 2)
        self.assertEqual(cg.program_diskcache_stats["stale"], 1)
        self.assertEqual(p_win.src[0].arg.applied_opts, ())
        self.assertNotEqual(p_win.key, p_hand.key)
        self.assertIs(cg.to_program(ast, ren), p_win)  # stored again with the winner: a hit
        cg.to_program_cache.clear()

        # the winner changes
        diskcache_put("beam_search", beam_key, [Opt(OptOps.UPCAST, 0, 2)])
        p_win2 = cg.to_program(ast, ren)
        cg.to_program_cache.clear()
        self.assertEqual(p_win2.src[0].arg.applied_opts, (Opt(OptOps.UPCAST, 0, 2),))

        # the winner is purged
        with sqlite3.connect(helpers.CACHEDB) as c: c.execute(f"DELETE FROM 'beam_search_{VERSION}'")
        self.assertEqual(cg.to_program(ast, ren).key, p_hand.key)
        self.assertEqual(self.calls, 4)
        self.assertEqual(cg.program_diskcache_stats["stale"], 3)
    finally:
      if old_env is None: os.environ.pop("BEAM_CACHE_ONLY_DEVS")
      else: os.environ["BEAM_CACHE_ONLY_DEVS"] = old_env
      getenv.cache_clear()

  def test_compile_entry_purged_relowers(self):
    ast, ren = self.plain_ast()
    with Context(PROGRAM_DISKCACHE=1):
      cg.to_program(ast, ren)
      cg.to_program_cache.clear()
      with sqlite3.connect(helpers.CACHEDB) as c:
        for t in self.tables():
          if t.startswith("compile"): c.execute(f"DELETE FROM '{t}'")
      self.calls = 0
      cg.to_program(ast, ren)
    self.assertEqual(self.calls, 1)
    self.assertEqual(cg.program_diskcache_stats["stale"], 1)

  def test_corrupt_value_falls_back(self):
    ast, ren = self.plain_ast()
    self.calls = 0
    with Context(PROGRAM_DISKCACHE=1):
      p1 = cg.to_program(ast, ren)
      cg.to_program_cache.clear()
      diskcache_put("program", cg._program_disk_key(ast, ren), b"\x80\x04not a pickle", prepickled=True)
      p2 = cg.to_program(ast, ren)
    self.assertEqual(self.calls, 2)
    self.assertEqual(cg.program_diskcache_stats["errors"], 1)
    self.assertEqual(p1.key, p2.key)

  def test_llm_excluded_from_salt(self):
    # Q4.31: tinygrad/llm/ is excluded from _source_salt() (src_hash and env/ContextVar salt): serve-only knobs hit the cache,
    # while a one-constant edit to a kernel body (or KernelInfo field) changes ast.key and misses.
    from unittest.mock import patch
    from tinygrad.dtype import dtypes
    from tinygrad.uop.ops import AxisType
    _, core_names, llm_only = cg._source_salt()
    for knob in ("VISION_MIN_PIXELS", "SPEC_K_COST", "PLE_MLOCK"):
      self.assertNotIn(knob, core_names)
      self.assertIn(knob, llm_only)
    for knob in ("BEAM_UPCAST_MAX", "SPLIT_REDUCEOP"):
      self.assertIn(knob, core_names)
      self.assertNotIn(knob, llm_only)
    def build_sink(cval:float, min_blocks:int=0) -> UOp:
      out, x = UOp.placeholder((16,), dtypes.float32, slot=0), UOp.placeholder((16,), dtypes.float32, slot=1)
      i = UOp.range(16, 0, AxisType.GLOBAL)
      return out[i].store(x[i].load() + UOp.const(cval, dtypes.float32)).end(i).sink(
        arg=KernelInfo(name="q431_test_k", opts_to_apply=(), min_blocks=min_blocks))
    ren = Device["CPU"].renderer
    s1, s2, s3 = build_sink(1.0), build_sink(2.0), build_sink(1.0, min_blocks=2)
    self.calls = 0
    with Context(PROGRAM_DISKCACHE=1):
      with patch.dict(os.environ, {"VISION_MIN_PIXELS": "1003520", "SPEC_K_COST": "1"}):
        p1 = cg.to_program(s1, ren)
      cg.to_program_cache.clear()
      # serve-only env var change + llm-only ContextVar override both hit
      import tinygrad.llm.model as llm_model
      v_old = llm_model.PLE_MLOCK.value
      with patch.dict(os.environ, {"VISION_MIN_PIXELS": "2007040", "SPEC_K_COST": "2"}), Context(PLE_MLOCK=1 - v_old):
        p2 = cg.to_program(s1, ren)
      self.assertEqual((self.calls, cg.program_diskcache_stats["hits"]), (1, 1))
      self.assert_same_program(p1, p2)
      cg.to_program_cache.clear()
      # one-constant edit to kernel body misses
      p3 = cg.to_program(s2, ren)
      self.assertEqual(self.calls, 2)
      self.assertNotEqual(p1.key, p3.key)
      cg.to_program_cache.clear()
      # KernelInfo field edit (min_blocks) also misses
      p4 = cg.to_program(s3, ren)
      self.assertEqual(self.calls, 3)
      self.assertNotEqual(p1.key, p4.key)

if __name__ == "__main__":
  unittest.main()
