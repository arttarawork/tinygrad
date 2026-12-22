"""Q4.43: a fourth draft -- the decode / VERIFY width 4 -> 5 (NV_VERIFY_T5). Scheduled on CPU with the NV gates mocked open (nothing touches
a device): (1) every decode-width site at T = 1..4 builds the kernels it built at 72ea70514 (their sm_86 renders, md5 per scenario, the list
taken from that commit: RENDER_MD5), (2) at T = 5 the same sites build the same kernel names as at T = 4 (no generic kernel), and with
NV_VERIFY_T5=0 a width-5 run takes today's paths; (3) the widened kernels at T = 5 on the PYTHON emulator against the generic graph;
(4) speculative_generate at k = 4 greedy == generate(); (5) the T = 5 renders compile with nvrtc (docker lane, skipped without docker).
`python test/unit/test_qwen4_verify_t5.py --dump` prints the md5 table of the tree it runs in (how RENDER_MD5 was made at 72ea70514)."""
import contextlib, functools, hashlib, json, sys, unittest
from typing import Callable, cast
from unittest import mock
import numpy as np
from tinygrad import Tensor, UOp, Context, dtypes, nn
from tinygrad.uop.ops import Ops, KernelInfo
from tinygrad.device import CompileError
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels.amd import Linear, Q4_K, Q6_K
from tinygrad.llm.model import Transformer, TransformerConfig, GatedDeltaNetBlock
from test.unit.test_llm_nv_quant import TestDecodeStepCensus, TestSpecIterationCensus, _nv_gates_open
from test.unit.test_llm_nv_scan import _render_cuda

Q8_0 = 8
_ASTS:dict[str, UOp]|None = None  # set to {} to also collect every custom kernel's ast by 'name md5' (the nvrtc test)

def _census(*ts:Tensor) -> list[str]:
  """the kernels the scheduler launches to realize ts (never executed): a custom kernel as 'name md5(sm_86 render)', a generic one as
  test_llm_nv_quant._decode_census's 'reduce|elementwise out <- ins' line"""
  lin, _ = ts[0].linear_with_vars(*ts[1:])
  out = []
  for call in (u for u in lin.src if u.op is Ops.CALL):
    ast = call.src[0]
    if isinstance(ast.arg, KernelInfo) and ast.arg.opts_to_apply == ():
      out.append(f"{ast.arg.name} {hashlib.md5(_render_cuda(ast).encode()).hexdigest()}")
      if _ASTS is not None: _ASTS[out[-1]] = ast
      continue
    bufs = [f"{b.dtype.name}[{b.max_numel()}]" for b in call.src[1:] if b.dtype not in dtypes.weaks]
    out.append(f"{'reduce' if any(u.op is Ops.REDUCE for u in ast.toposort()) else 'elementwise'} {bufs[0]} <- {','.join(bufs[1:])}")
  return out

def _sinks(*sinks:UOp) -> list[str]:
  out = [f"{s.arg.name} {hashlib.md5(_render_cuda(s).encode()).hexdigest()}" for s in sinks]
  if _ASTS is not None: _ASTS.update(zip(out, sinks))
  return out

def _decode_sinks5(gemv:bool=False, q8:bool=False) -> tuple[UOp, UOp]:
  """test_llm_nv_scan._decode_sinks(5, track=True, ...) with the 4 track slots a 5-token run writes (that helper has 3)"""
  from tinygrad.llm.kernels.amd import kernel_var
  from tinygrad.llm.kernels.nv import _gdn_conv_decode_kernel, _gdn_decode_kernel
  sp, tokens = kernel_var(UOp.variable("start_pos", 0, 262143)), 5
  heads, key_dim, value_dim, k_heads, parts = 48, 128, 128, 16, 5
  channels = 2*k_heads*key_dim + heads*value_dim
  def ph(shape, dtype, slot): return UOp.placeholder(shape, dtype, slot=slot)
  folded = (ph((tokens, 2*heads), dtypes.float16, 4), ph((tokens, 5120), dtypes.float16, 5), ph((2*heads*5120,), dtypes.float16, 6)) if gemv else ()
  zq8 = (ph((tokens, heads*value_dim//32, 8), dtypes.uint32, 8), ph((tokens, heads*value_dim//32), dtypes.float32, 9)) if q8 else ()
  conv = _gdn_conv_decode_kernel(ph((tokens, channels), dtypes.float32, 0), ph((1, 3, channels), dtypes.float16, 1),
                                 ph((tokens, channels, parts), dtypes.float32, 2), ph((channels, 4), dtypes.float32, 3), *folded,
                                 ph((4, 1, 3, channels), dtypes.float16, 4 + len(folded)), sp, start_pos=sp, tokens=tokens, gemv=gemv)
  step = _gdn_decode_kernel(ph((tokens, heads*value_dim), dtypes.float16, 0), ph((1, heads, value_dim, key_dim), dtypes.float32, 1),
    ph((tokens, channels), dtypes.float32, 2), ph((tokens, 2*heads), dtypes.float16, 3), ph((heads,), dtypes.float32, 4),
    ph((heads,), dtypes.float32, 5), ph((tokens, heads*value_dim, parts), dtypes.float32, 6), ph((value_dim,), dtypes.float32, 7),
    *zq8, ph((4, 1, heads, value_dim, key_dim), dtypes.float32, 8 + len(zq8)), sp, start_pos=sp, k_heads=k_heads, qk_eps=1e-6,
    norm_eps=1e-6, tokens=tokens, q8=q8)
  return conv, step

@contextlib.contextmanager
def _gates():
  # test_llm_nv_quant's gates + the QSA selection's (nv_qsa) and the HC/expert sites' device checks
  with _nv_gates_open(), mock.patch("tinygrad.llm.kernels.nv_qsa.nv_quant_supported", return_value=True), \
       mock.patch("tinygrad.llm.kernels.nv_sample.nv_quant_supported", return_value=True):
    yield

def _raw(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int) -> Tensor:
  from test.unit.test_qwen4_decode_glue import _raw as glue_raw
  return glue_raw(rng, rows, in_features, ggml_type)

def _quant(rng:np.random.Generator, in_features:int, out_features:int, ggml_type:int) -> Linear:
  lin = Linear(in_features, out_features, bias=False)
  lin.set_quantized(ggml_data_to_tensor(_raw(rng, out_features, in_features, ggml_type), out_features * in_features, ggml_type)
                    .reshape(out_features, in_features))
  return lin

# ---- scenarios: width T -> census lines. Each builds its own objects (a census marks its graph realized)

def sc_spec_verify(T:int) -> list[str]:
  """TestSpecIterationCensus's 2-block qwen35 model (GDN + gated attention, Q4_0) + MTP head: VERIFY (forward spec=True) at width T"""
  v_sp = UOp.variable("start_pos", 0, 127)
  with _gates():
    model = TestSpecIterationCensus()._model()
    with Context(DEBUG=0): chunk = Tensor([list(range(1, T + 1))], dtype="int32").realize()
    model.spec_slots = 4
    return _census(*cast(tuple[Tensor, Tensor], model._forward_step(chunk, v_sp.bind(5), None, True, None, None, None, None, None)))

def sc_gemv(T:int) -> list[str]:
  """nv_q8_linear per format, the fused q/k/v gemv and the fp16 gemv at T tokens"""
  from tinygrad.llm.kernels.nv_quant import nv_q8_linear, nv_q8_qkv_linear
  from tinygrad.llm.kernels.nv_dense import nv_f16_gemv_raw
  rng, out = np.random.default_rng(1), []
  with _gates():
    for ggml_type in (Q8_0, Q4_K, Q6_K):
      lin = _quant(rng, 512, 64, ggml_type)
      out += _census(cast(Tensor, nv_q8_linear(lin, Tensor.empty(1, T, 512))))
    out += _census(cast(Tensor, nv_q8_linear(TestDecodeStepCensus._q4_0(2048, 64, 2), Tensor.empty(1, T, 2048))))
    q, k, v = (_quant(rng, 256, o, Q8_0) for o in (128, 64, 64))
    out += _census(*cast(tuple[Tensor, ...], nv_q8_qkv_linear(q, k, v, Tensor.empty(1, T, 256))))
    out += _census(nv_f16_gemv_raw(Tensor.empty(48, 256, dtype=dtypes.float16), Tensor.empty(1, T, 256, dtype=dtypes.float16), 48))
  return out

def sc_norm_act(T:int) -> list[str]:
  """add_rmsnorm_q8 (plain, with split-K partials, with the fp16 copy), ffn_act_q8 and q8_quantize at T tokens"""
  from tinygrad.llm.kernels.nv_quant import add_rmsnorm_q8, ffn_act_q8, q8_quantize
  out = []
  with _gates():
    w = Tensor.empty(5120)
    out += _census(*add_rmsnorm_q8(Tensor.empty(T, 5120), w, 1e-6)[:3])
    out += _census(*add_rmsnorm_q8(Tensor.empty(T, 5120), w, 1e-6, partials=Tensor.empty(T, 5120, 2))[:3])
    out += _census(*cast(tuple[Tensor, ...], add_rmsnorm_q8(Tensor.empty(T, 2048), Tensor.empty(2048), 1e-6, want_fp16=True)))
    out += _census(*ffn_act_q8(Tensor.empty(T, 512, 3), Tensor.empty(T, 512, 3), T, 512))
    out += _census(*q8_quantize(Tensor.empty(T, 1024), T, 1024))
  return out

def sc_gdn_sinks(T:int) -> list[str]:
  """the card form (32 lanes) of gdn_decode's two kernels at the 27B geometry (test_llm_nv_scan._decode_sinks), track + gemv + q8"""
  from test.unit.test_llm_nv_scan import _decode_sinks
  if T == 1: return _sinks(*_decode_sinks(1)) + _sinks(*_decode_sinks(1, gemv=True, q8=True))
  # the beta_alpha fold fits a run of <= 3 tokens at this geometry (T*96 outputs <= 10240/32 lanes); wider runs take the separate gemv
  if T == 5: return _sinks(*_decode_sinks5()) + _sinks(*_decode_sinks5(q8=True))
  return _sinks(*_decode_sinks(T, track=True)) + _sinks(*_decode_sinks(T, track=True, gemv=T <= 3, q8=True))

def sc_hc_gdn(T:int) -> list[str]:
  """HCGatedDeltaNetBlock's attention through gdn_decode (CPU form), sigmoid gate, track slots for a VERIFY run"""
  from test.unit.test_qwen4_decode_glue import _gdn_block
  b = _gdn_block(0)
  with mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True):
    b.prepare_nv_decode()
    x = Tensor(np.random.default_rng(T).standard_normal((1, T, 256)).astype(np.float32)).realize()
    return _census(b(x, UOp.variable("start_pos", 0, 63).bind(3), None, 4 if T > 1 else 0))

def sc_hc_mixer(T:int) -> list[str]:
  """HCMixer at a decode/VERIFY step: hc_norm_q8 -> the down gemv -> hc_up_mix (test_qwen4_decode_glue's TestHCMixer mixer)"""
  from test.unit.test_qwen4_decode_glue import TestHCMixer
  m = TestHCMixer()._mixer()
  with _gates():
    xo, inj = m(Tensor.empty(1, T, TestHCMixer.HC * TestHCMixer.DIM))
    return _census(xo, *([inj] if inj is not None else []))

def sc_experts(T:int) -> list[str]:
  """FFNBlock._feed_forward's MoE branch with a Q8_0 shared expert (TestExpertRouting's block): the expert gemvs, the shared expert fold"""
  from test.unit.test_qwen4_decode_glue import TestExpertRouting
  from tinygrad.llm.model import merged_rows_linear
  b = TestExpertRouting()._block(shexp=True)
  with _gates():
    b.nv_shexp_gate_up = merged_rows_linear(b.ffn_gate_shexp, b.ffn_up_shexp)  # HCBlockMixin.prepare_nv_norms's Q4.16 decode fold
    return _census(b._feed_forward(Tensor.empty(1, T, 256, dtype=dtypes.float16)))

def sc_hc_attention(T:int) -> list[str]:
  """HCTransformerBlock._attention at a decode/VERIFY step: attn_prep_nv, the QSA selection (qsa_prep / score / pick) and qsa_attn_nv
  (TestHCAttnPrep's block on CPU, fp32 projections)"""
  from tinygrad.llm.model import HCTransformerBlock, precompute_freqs_cis
  rng = np.random.default_rng(7)
  def f32(*shape, lo=None, hi=None, s=0.2):
    a = rng.uniform(lo, hi, shape) if lo is not None else rng.standard_normal(shape) * s
    return Tensor(a.astype(np.float32)).contiguous().realize()
  # rope_dim 64 / indexer head_dim 64: qsa_prep_ok's geometry (whole warps of rope pairs), so the NV indexer prep runs too
  cfg = TransformerConfig(num_blocks=1, dim=64, hidden_dim=128, n_heads=4, n_kv_heads=2, norm_eps=1e-6, vocab_size=8, head_dim=64,
                          rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=128, qk_norm=64, attn_output_gate=True, hc=4, hc_rank=8,
                          indexer_heads=2, indexer_head_dim=64, indexer_top_k=8, compress_ratio=4)
  b = HCTransformerBlock(cfg)
  for lin, out_f, in_f in ((b.attn_q, 512, 64), (b.attn_k, 128, 64), (b.attn_v, 128, 64), (b.attn_output, 64, 256),
                           (b.indexer.q_proj, 128, 64), (b.indexer.k_proj, 64, 64)):
    lin.weight = f32(out_f, in_f)
  b.attn_q_norm.weight, b.attn_k_norm.weight = f32(64, lo=0.5, hi=1.5), f32(64, lo=0.5, hi=1.5)
  b.indexer.q_norm.weight, b.indexer.k_norm.weight = f32(64, lo=0.5, hi=1.5), f32(64, lo=0.5, hi=1.5)
  with _gates():
    b.prepare_nv_norms()
    b.freqs_cis = precompute_freqs_cis(64, 128, 10000.0).realize()
    b.cache_kv = Tensor.zeros(2, 1, 2, 128, 32, dtype=dtypes.uint8).contiguous().realize()
    b.cache_kv_scale = Tensor.zeros(2, 1, 2, 128, 2, dtype=dtypes.float16).contiguous().realize()
    b.indexer.init_state(128, "CPU")
    b.indexer.prepare_nv()
    with Context(NV_QSA_ATTN_KEYS=4):
      return _census(b._attention(f32(1, T, 64, s=1.0), UOp.variable("start_pos", 0, 120).bind(90)))

def sc_mtp_block_in(T:int) -> list[str]:
  """Qwen4MTPHead._block_in (eh_proj over [enorm(embed) | hnorm(h)]) for a T-position MTP cache rewrite: one decode gemv per position"""
  import types
  from tinygrad.llm.model import Qwen4MTPHead
  cfg = TransformerConfig(num_blocks=1, dim=256, hidden_dim=256, n_heads=4, n_kv_heads=2, norm_eps=1e-6, vocab_size=64, head_dim=64,
                          rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=64, hc=4, hc_rank=32)
  head = Qwen4MTPHead(cfg)
  head.eh_proj = _quant(np.random.default_rng(3), 512, 256, Q8_0)
  head.enorm.weight, head.hnorm.weight = Tensor.ones(256).contiguous().realize(), Tensor.ones(1024).contiguous().realize()
  owner = types.SimpleNamespace(token_embd=nn.Embedding(64, 256))
  with Context(DEBUG=0): owner.token_embd.weight = Tensor(np.random.default_rng(4).standard_normal((64, 256)).astype(np.float32)).realize()
  with _gates():
    return _census(head._block_in(cast(Transformer, owner), Tensor.empty(1, T, 1024), Tensor.zeros(1, T, dtype=dtypes.int32).contiguous()))

def sc_verify_attn(T:int) -> list[str]:
  """nv_verify_attention (the dense blocks' VERIFY on the decode mma kernel) at G = 6 and 8 q heads per kv head, KV_INT4 cache"""
  from tinygrad.llm.kernels.nv_attn import nv_verify_attention
  if T == 1: return []
  out = []
  with mock.patch("tinygrad.llm.kernels.nv_gemm._nv_wmma_ok", return_value=True):
    for G in (6, 8):
      N, D = 1024, 128
      got = nv_verify_attention(Tensor.empty(1, G, T, D), Tensor.empty(2, 1, 1, N, D // 2, dtype=dtypes.uint8),
                                Tensor.empty(2, 1, 1, N, D // 32, dtype=dtypes.float16), UOp.variable("start_pos", 0, N - 8).bind(100) + T)
      out += ["none"] if got is None else _census(got)
  return out

def sc_accept(T:int) -> list[str]:
  """nv_spec_accept / nv_lookup_accept for k = T-1 drafts (sampled speculative accept: T verify rows)"""
  from tinygrad.llm.kernels.nv_sample import nv_spec_accept, nv_lookup_accept
  if T == 1: return []
  k, V = T - 1, 4096
  temp3 = Tensor.empty(3)
  a = nv_spec_accept(Tensor.empty(1, k, dtype=dtypes.int32), Tensor.empty(1, k, V), Tensor.empty(1, T, V), temp3, Tensor.empty(1, k),
                     Tensor.empty(1, T, V))
  b = nv_lookup_accept(Tensor.empty(1, k, dtype=dtypes.int32), Tensor.empty(1, T, V), temp3, Tensor.empty(1, k), Tensor.empty(1, V))
  return _census(*a) + _census(*b)

SCENARIOS:dict[str, Callable[[int], list[str]]] = {
  "spec_verify": sc_spec_verify, "gemv": sc_gemv, "norm_act": sc_norm_act, "gdn_sinks": sc_gdn_sinks, "hc_gdn": sc_hc_gdn,
  "hc_mixer": sc_hc_mixer, "experts": sc_experts, "hc_attention": sc_hc_attention, "mtp_block_in": sc_mtp_block_in,
  "verify_attn": sc_verify_attn, "accept": sc_accept}

def _digest(lines:list[str]) -> str: return hashlib.md5("\n".join(lines).encode()).hexdigest()

# taken at 72ea70514 (python test/unit/test_qwen4_verify_t5.py --dump in that tree): md5 of each scenario's census at T = 1..4
RENDER_MD5:dict[str, list[str]] = {
  "spec_verify": [
    "848051f1eab9dc0c7bb37f3481540463", "32350c38c7dfec4327d068b39485ce0f",
    "8aad0793d0283e71193bfcea407ac132", "cbf18bfe2c1555bf2888a3eb6fcb76db"],
  "gemv": [
    "27272820539ae41a07cd137059619970", "024f03521a8bbb1a23dd0a5e1dcfde06",
    "aaedac6c698658cfa7aeca2d9b190004", "87d8560989a0c408072b04f693fb12c0"],
  "norm_act": [
    "df3457accdf0054203636038665c46ad", "7df8f5ccb919b587308c05bb6723a3d3",
    "545587db40bb2168c34643e31bfa78ad", "3814700ba158879a40d7ce49385892f1"],
  "gdn_sinks": [
    "bed7761b49ba1bff98c6558acbcd0c56", "8185a5763c660a4efcc4210529cc1db7",
    "4cb6dc90f70195d5523920032ef3b5b1", "6521b8ce9806c006b57e8e78c41cee8a"],
  "hc_gdn": [
    "65adbcf0110f3978a72f30fd4c62cd2b", "a3f37e78a161b77da76dce3228236f67",
    "fdbc362c9efa8406c2be5f8bca9dc767", "38a4997a9d9d2d066e6cd5ef058f6a16"],
  "hc_mixer": [
    "958f711d47f74813487d852344907e7a", "800e1ee13e2c62f5f1cd3cb59f148297",
    "48582622bd661049147c26227cca0f1c", "98127a5e305ddd3370ce05c9fec2e2ea"],
  "experts": [
    "6662538d5ec21d37462c519bc0c54517", "4c6bc32f4f157fb243f9a9a5346bbe41",
    "93338c64696ad13646b42c20237c9496", "47d6c1baf6fd6737bb1512845b4c33b3"],
  "hc_attention": [
    "5a91f57f36ba61243365b3db4732d249", "633650e74072bf71ee4126b662f42098",
    "88099fdbe5a9baf5dd9bb36267141287", "8290dae514ac703267bd69994e399ab7"],
  "mtp_block_in": [
    "d4cb4b4b4461d52a3a9dceae7817ea60", "4eac5cb24cea463c043e6d6c48d96a90",
    "48153963acd6deabdaff429414d5b078", "8f90eedbcc6dac6b70566a06560743c5"],
  "verify_attn": [
    "d41d8cd98f00b204e9800998ecf8427e", "14e7f70cce3de903ae2f03e5a583c487",
    "6b7a298cb292cd0fb44d3b5a96d297d0", "c505a3ddb07182b3bd3d2e8fe9281f0e"],
  "accept": [
    "d41d8cd98f00b204e9800998ecf8427e", "8590fafaf20e8edf20a2159612951049",
    "7ebd61920612c8e02c18cc672b1e1f30", "fc5c31f5a4b244505875a0b11371e625"],
}

# taken at 72ea70514 the same way, the T = 5 census of the scenarios that build there (--dump5): NV_VERIFY_T5=0 must give exactly these
BASE_T5_MD5:dict[str, str] = {
  "spec_verify": "5111cd8c7f51ee03b7f80a0d62c941cb",
  "norm_act": "f351bba0082b4889df31ee70a667f53c",
  "hc_gdn": "8bd1dfd8a9c666506b1d270668913fcc",
  "hc_mixer": "d5ee9e45aeab3be2c182f63959170304",
  "experts": "024a9c5ec1d0c062a3ac41f31faa176c",
  "hc_attention": "790a3757693eea0c6db57be360ffdc0e",
  "mtp_block_in": "7205e6197ca723dd1b4feb4df888e3f4",
  "verify_attn": "891b4756d2d6406ba3107b88a93c8f2c",
  "accept": "d750de25a7ea4a7d1ffee9b1ec8fcd24",
}

def _kernel_names(lines:list[str]) -> list[str]: return ["generic" if l.startswith(("reduce", "elementwise")) else l.split(" ")[0] for l in lines]

class TestRendersUpToT4Unchanged(unittest.TestCase):
  """T = 1..4: every scenario's census (kernel names + sm_86 render md5s, generic kernels by their buffers) equals 72ea70514's"""

class TestWidth5TakesTheNVKernels(unittest.TestCase):
  """T = 5 under NV_VERIFY_T5 (default): the same kernels by name as T = 4 (the custom ones, and as many generic ones as at T = 4);
  NV_VERIFY_T5=0: exactly 72ea70514's T = 5 census (today's paths)"""

def _add_scenario_tests() -> None:
  for name, fn in SCENARIOS.items():
    for T in range(1, 5):
      def t4(self, fn=fn, name=name, T=T): self.assertEqual(_digest(fn(T)), RENDER_MD5[name][T - 1], f"{name} T={T}: the render changed")
      setattr(TestRendersUpToT4Unchanged, f"test_{name}_T{T}", t4)
    def t5(self, fn=fn, name=name):
      at4, at5 = _kernel_names(fn(4)), _kernel_names(fn(5))
      if name == "verify_attn":  # G = 8 at T = 5 (40 rows) is not the decode mma kernel's: nv_verify_attention returns None (see nv_attn.py)
        self.assertEqual(at5, at4[:len(at4) // 2] + ["none"])
      elif name == "mtp_block_in":  # one q8 + eh_proj gemv per position (and its row slice, generic as at every T > 1): 5 where T = 4 has 4
        self.assertEqual([n for n in at5 if n != "generic"], ["q8_quantize_nv"] * 5 + ["linear_q8_0_nv"] * 5)
        self.assertEqual(at5.count("generic"), at4.count("generic") + 1)
      else: self.assertEqual(at5, at4, f"{name}: T = 5 builds other kernels than T = 4")
    setattr(TestWidth5TakesTheNVKernels, f"test_{name}", t5)
    if name in BASE_T5_MD5:
      def t5_off(self, fn=fn, name=name):
        with Context(NV_VERIFY_T5=0): self.assertEqual(_digest(fn(5)), BASE_T5_MD5[name], f"{name}: NV_VERIFY_T5=0 at T = 5 differs from 72ea70514")
      setattr(TestWidth5TakesTheNVKernels, f"test_{name}_switch_off", t5_off)
_add_scenario_tests()

class TestSwitch(unittest.TestCase):
  def test_cap_follows_the_switch(self):
    from tinygrad.llm.kernels.nv import nv_small_t
    from tinygrad.llm.model import spec_k_clamped
    self.assertEqual((nv_small_t(), spec_k_clamped(4), spec_k_clamped(9)), (5, 4, 4))
    with Context(NV_VERIFY_T5=0): self.assertEqual((nv_small_t(), spec_k_clamped(4), spec_k_clamped(9)), (4, 3, 3))

  def test_adopt_variable_bound(self):
    # the adopt family's slot Variable: 0..2 as before up to 3 track slots (k <= 3: a SPEC_TOKENS=3 server captures what it did), 0..3 at k = 4
    from tinygrad.llm.model import Transformer
    for slots, hi in ((0, 2), (2, 2), (3, 2), (4, 3)):
      owner = cast(Transformer, type("M", (), {"spec_slots": slots})())
      self.assertEqual(Transformer._adopt_var(owner).vmax, hi, f"{slots=}")

@unittest.skipIf(sys.version_info < (3, 12), "the PYTHON emulator has no float16 before 3.12")
class TestWidth5OnEmulator(unittest.TestCase):
  """the T = 5 forms of the widened kernels EXECUTED on the PYTHON emulator, against the same references and tolerances their T <= 4
  tests use (each reuses that test's helper)"""
  def test_gdn_decode_run_equals_the_chain_and_fp64(self):
    # test_llm_nv_scan.TestGDNDecodeOnEmulator at T = 5: the run == 5 chained one-token calls bit for bit (z, both states, the 4 track
    # slots), and fp64 within its tolerances
    import test.unit.test_llm_nv_scan as scan
    t = scan.TestGDNDecodeOnEmulator()
    B, Hk, H, K, V, P, T = t.B, t.Hk, t.H, t.K, t.V, t.P, 5
    C = 2*Hk*K + H*V
    rng = np.random.default_rng(143)
    def f32(*s, scale=1.0): return (rng.standard_normal(s) * scale).astype(np.float32)
    conv0, state0 = f32(B, 3, C).astype(np.float16), f32(B, H, V, K, scale=0.3)
    weights = (f32(C, 4, scale=0.5), f32(V), f32(H), -np.abs(f32(H)))
    qkv = (rng.integers(-24, 25, (B*T, C, P)) / 16).astype(np.float32)
    gate, beta_alpha = f32(B*T, H*V, 2), f32(B*T, 2*H)
    with mock.patch.object(scan, "GDN_DECODE_TOKENS", 5):  # the helper's track buffers: 4 slots
      for pos in (0, 5):
        with self.subTest(start_pos=pos):
          z, conv, state, conv_tr, state_tr = t._run(qkv, gate, beta_alpha, conv0, state0, weights, pos, T)
          want_z, w_conv, w_state = [], conv0.astype(np.float64), state0.astype(np.float64)
          for i in range(T):
            r = slice(i, B*T, T)
            zt, w_conv, w_state = scan.decode_reference(*(x.astype(np.float64) for x in (qkv[r], gate[r], beta_alpha[r, :H], beta_alpha[r, H:])),
                                                        w_conv, w_state, *(w.astype(np.float64) for w in weights), pos + i, Hk)
            want_z.append(zt)
          np.testing.assert_allclose(z, np.concatenate(want_z, axis=1), rtol=5e-3, atol=2e-3)
          np.testing.assert_allclose(state, w_state, rtol=1e-5, atol=1e-5)
          c_conv, c_state, c_z = conv0, state0, []
          for i in range(T):
            r = slice(i, B*T, T)
            zt, c_conv, c_state, _, _ = t._run(qkv[r], gate[r], beta_alpha[r], c_conv, c_state, weights, pos + i, 1)
            c_z.append(zt)
            if i < T-1:
              np.testing.assert_array_equal(conv_tr[i], c_conv, f"conv track slot {i}")
              np.testing.assert_array_equal(state_tr[i], c_state, f"state track slot {i}")
          np.testing.assert_array_equal(z, np.concatenate(c_z, axis=1))
          np.testing.assert_array_equal(conv, c_conv)
          np.testing.assert_array_equal(state, c_state)

  def test_gdn_decode_q8_epilogue(self):
    # test_llm_nv_scan.TestGDNDecodeQ8Epilogue at T = 5: with q8 == without, bit for bit (z, states, track slots)
    import test.unit.test_llm_nv_scan as scan
    t = scan.TestGDNDecodeQ8Epilogue()
    t.dims = t.fold.CARD
    with mock.patch.object(scan, "GDN_DECODE_TOKENS", 5):
      inp = t.fold()._inputs(5, 351, t.dims)
      names, *with_q8 = t._run(inp, 5, 5, "PYTHON", True)
      _, *plain = t._run(inp, 5, 5, "PYTHON", False)
    self.assertIn("gdn_decode_nv", names)
    for a, b in zip(with_q8[:5], plain): np.testing.assert_array_equal(a, b)
    self.assertEqual(with_q8[3].shape[0], 4)  # 4 conv track slots written

  def test_decode_gemv_rows_equal_one_token_runs(self):
    # test_llm_nv_quant's T4.132 check at 5 tokens: each token's row == the one-token kernel on that token, bit for bit, 4 formats
    from tinygrad.llm.kernels import nv_quant
    from tinygrad.llm.kernels.amd import Q4_0
    from test.unit.test_llm_nv_quant import TestKernelGraphAndRender, _emulated_warp_reduce_one_warp
    def emu_dp4a(a:UOp, b:UOp, c:UOp) -> UOp:
      def sbytes(x:UOp) -> list[UOp]: return [(((x.cast(dtypes.uint32) >> (8*i)) & 0xff).cast(dtypes.int32) ^ 0x80) - 0x80 for i in range(4)]
      return c + sum((p*q for p, q in zip(sbytes(a), sbytes(b))), UOp.const(0, dtypes.int32))
    in_features, out_features, tokens = 256, 8, 5
    rng = np.random.default_rng(43)
    for ggml_type in (Q4_0, Q8_0, Q6_K, Q4_K):
      shape, dtype = TestKernelGraphAndRender._raw_shape(ggml_type, out_features, in_features)
      raw = rng.integers(0, 256, int(np.prod(shape)) * dtype.itemsize, dtype=np.uint8)
      raw[1::2] &= 0x3b
      groups = in_features // 32
      xq = rng.integers(0, 2**32, (tokens, groups, 8), dtype=np.uint32)
      xd = rng.standard_normal((tokens, groups)).astype(np.float32)
      def run(xq_:np.ndarray, xd_:np.ndarray) -> np.ndarray:
        fxn = functools.partial(nv_quant._quant_decode_kernel.__wrapped__, out_features=out_features, in_features=in_features,
                                ggml_type=ggml_type, rows_per_warp=4)
        w = Tensor(raw, device="PYTHON").bitcast(dtype).reshape(shape)
        return Tensor.custom_kernel(Tensor.empty(xq_.shape[0], out_features, 1, device="PYTHON"), w, Tensor(xq_, device="PYTHON"),
                                    Tensor(xd_, device="PYTHON"), fxn=fxn)[0].numpy()
      with self.subTest(ggml_type=ggml_type), mock.patch.object(nv_quant, "warp_reduce", _emulated_warp_reduce_one_warp), \
           mock.patch.object(nv_quant, "_nv_dp4a", emu_dp4a):
        multi = run(xq, xd)
        for i in range(tokens): np.testing.assert_array_equal(multi[i], run(xq[i:i+1], xd[i:i+1])[0], err_msg=f"token {i}")
        self.assertTrue(np.isfinite(multi).all() and np.abs(multi).max() > 0)

  def test_f16_gemv_verify_tile(self):
    # nv_dense's VERIFY tile at 5 tokens (_gemv_tile: 5 x 1) == the 1 x 1 kernel bit for bit, and numpy within test_llm_nv_dense's tolerance
    from tinygrad.llm.kernels import nv_dense
    from tinygrad.llm.kernels.nv_dense import _nv_f16_gemv_kernel
    from test.unit.test_llm_nv_gdn_prep import _emulated_warp_reduce
    from test.unit.test_llm_nv_dense import _numpy_gemv
    self.assertEqual(nv_dense._gemv_tile(5, 24), {"tile_tokens": 5, "tile_rows": 1})
    rng = np.random.default_rng(45)
    tokens, in_features, out_features = 5, 256, 24
    w = rng.standard_normal((out_features, in_features)).astype(np.float16)
    x = rng.standard_normal((tokens, in_features)).astype(np.float16)
    got = {}
    for tile in ((1, 1), (5, 1)):
      fxn = functools.partial(_nv_f16_gemv_kernel.__wrapped__, in_features=in_features, out_features=out_features, tokens=tokens,
                              tile_tokens=tile[0], tile_rows=tile[1])
      with mock.patch.object(nv_dense, "warp_reduce", _emulated_warp_reduce):
        got[tile] = Tensor.custom_kernel(Tensor.empty(tokens, out_features, dtype=dtypes.float16, device="PYTHON"),
                                         Tensor(w.reshape(-1), device="PYTHON"), Tensor(x, device="PYTHON"), fxn=fxn)[0].numpy()
    np.testing.assert_allclose(got[(1, 1)].astype(np.float32), _numpy_gemv(w, x, in_features), rtol=2e-3, atol=2e-2)
    np.testing.assert_array_equal(got[(5, 1)], got[(1, 1)])

  def test_add_rmsnorm_q8_split(self):
    # add_rmsnorm_q8 at 5 tokens takes the decode split (NV_NORM_SPLIT): test_llm_nv_norm's numpy check at the 27B shape
    from test.unit.test_llm_nv_norm import TestKernelRunsOnPythonEmulator
    TestKernelRunsOnPythonEmulator()._check(5, 5120, 6, None, True)

  def test_q8_quantize(self):
    # q8_quantize at 5 tokens: the decode layout (one-warp blocks), against numpy
    from tinygrad.llm.kernels import nv_quant
    from test.unit.test_llm_nv_gemm import _emulated_lane_reduce
    from test.unit.test_llm_nv_quant import np_q8_quantize
    x = (np.random.default_rng(46).standard_normal((5, 96)) * 3).astype(np.float32)
    ref_q, ref_scale, _ = np_q8_quantize(x)
    with mock.patch.object(nv_quant, "warp_reduce", _emulated_lane_reduce), \
         mock.patch.object(nv_quant, "_q8_quantize_kernel", nv_quant._q8_quantize_kernel.__wrapped__):
      q, scale = (t.numpy() for t in nv_quant.q8_quantize(Tensor(x, device="PYTHON"), 5, 96)[:2])
    np.testing.assert_array_equal(q.view(np.int8).reshape(ref_q.shape), ref_q)
    np.testing.assert_allclose(scale, ref_scale, rtol=1e-6)

  def test_verify_attention_g6(self):
    # test_llm_nv_attn's VERIFY check at T = 5: G = 6 (30 rows, 4 row groups in 2 m-tiles), 3 and 2, against fp64 numpy with q rounded
    import math
    from tinygrad.llm.kernels import nv_attn, nv_gemm
    from test.unit.test_llm_nv_attn import _emulated_shfl, _dequant_int4_np, _q8_round_np
    configs = [(1, 6, 64, 128, 40, 2, 1, 1, False, 1), (1, 6, 128, 128, 98, 2, 2, 1, False, 2), (2, 3, 64, 128, 14, 2, 1, 1, True, 1),
               (1, 2, 64, 128, 0, 4, 1, 1, False, 1)]
    rng, T = np.random.default_rng(47), 5
    for kvh, G, Dh, N, start, slots, warps, k_tiles, symbolic, d_split in configs:
      with self.subTest(kvh=kvh, G=G, D=Dh, start=start, symbolic=symbolic, d_split=d_split):
        Hq, valid = kvh * G, start + T
        raw = rng.integers(0, 256, size=(2, 1, kvh, N, Dh // 2), dtype=np.uint8)
        scale = rng.uniform(0.01, 0.2, size=(2, 1, kvh, N, Dh // 32)).astype(np.float16)
        q_np = (rng.standard_normal((1, Hq, T, Dh)) * 2).astype(np.float16)
        kv, sc, q = (Tensor(a, device="PYTHON").contiguous().realize() for a in (raw, scale, q_np))
        vl = UOp.variable("start_pos", 0, N - T).bind(start) + T if symbolic else valid
        with mock.patch.object(nv_gemm, "_nv_wmma_ok", lambda device: True), mock.patch.object(nv_attn, "_shfl", _emulated_shfl(warps)), \
             mock.patch.object(nv_attn, "_decode_mma_kernel", nv_attn._decode_mma_kernel.__wrapped__), \
             Context(NV_ATTN_DEC_SLOTS=slots, NV_ATTN_DEC_WARPS=warps, NV_ATTN_DEC_KTILES=k_tiles, NV_ATTN_DEC_DSPLIT=d_split):
          out = nv_attn.nv_verify_attention(q, kv, sc, vl)
          assert out is not None
          got = out.numpy()[0]
        kvd = _dequant_int4_np(raw[:, 0], scale[:, 0], Dh)
        ref = np.zeros((Hq, T, Dh))
        for h in range(Hq):
          for t in range(T):
            lim = valid - (T - 1) + t
            s = kvd[0, h // G, :lim] @ _q8_round_np(q_np[0, h, t].astype(np.float32)).astype(np.float64) / math.sqrt(Dh)
            p = np.exp(s - s.max())
            ref[h, t] = p @ kvd[1, h // G, :lim] / p.sum()
        self.assertFalse(np.isnan(got).any())
        np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)

  def test_attn_prep(self):
    # test_llm_nv_attn_prep's kernel check at T = 5 (the model geometry and a symbolic start)
    from test.unit.test_llm_nv_attn_prep import TestKernelOnEmulator
    TestKernelOnEmulator()._run(1, 24, 4, 256, 64, 5, 5, 120, seed=11)
    TestKernelOnEmulator()._run(1, 4, 2, 128, 64, 2, 5, 0, symbolic=True, seed=12)

  def test_hc_kernels(self):
    # the per-(token, stream) hc kernels at T = 5: the split forms == the old ones bit for bit (test_qwen4_hc_norm_split / hc_ffn_split)
    from tinygrad.llm.kernels import nv_hc
    from test.unit.test_llm_nv_norm import _emulated_warp_reduce
    from test.unit.test_qwen4_hc_norm_split import compare_hc_norm_split
    from test.unit.test_qwen4_hc_ffn_split import compare_hc_ffn_split
    with Context(DEV="PYTHON"), mock.patch.object(nv_hc, "warp_reduce", _emulated_warp_reduce), \
         mock.patch.object(nv_hc, "_hc_norm_q8_kernel", nv_hc._hc_norm_q8_kernel.__wrapped__), \
         mock.patch.object(nv_hc, "_hc_ffn_combine_norm_q8_kernel", nv_hc._hc_ffn_combine_norm_q8_kernel.__wrapped__):
      for combine in (False, True):
        got, want = compare_hc_norm_split("PYTHON", T=5, dim=256, hc=4, combine=combine, C=2, seed=50 + int(combine))
        for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
      got, want = compare_hc_ffn_split("PYTHON", T=5, dim=256, hc=4, k=8, Cd=1, Cs=2, has_sg=True, flat_invalids=False, seed=52)
      for a, b in zip(got, want): np.testing.assert_array_equal(a, b)
      self.assertTrue(np.isfinite(got[0]).all() and np.abs(got[0]).max() > 0)

  def test_hc_up_mix_tile(self):
    # hc_up_mix_nv's VERIFY tile at T = 5 == untiled, bit for bit (test_qwen4_hc_up_mix_tile's helper)
    from test.unit.test_qwen4_decode_glue import TestHCUpMix
    from test.unit.test_qwen4_hc_up_mix_tile import _build_mixer
    from tinygrad.llm.kernels.nv_quant import q8_quantize, clear_step_caches
    with Context(DEV="PYTHON"):
      m = _build_mixer(128, 4, 256, True, Q8_0, seed=75)
      with mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True): m.prepare_nv()
      res = Tensor(np.random.default_rng(75).standard_normal((1, 5, 512)).astype(np.float32)).realize()
      outs = []
      for tile in (1, 0):
        clear_step_caches()
        with TestHCUpMix()._emulated(), Context(NV_HC_UP_MIX=1, NV_HC_UP_MIX_TILE=tile):
          mixed, inj = m(res, True)
          q, sc = q8_quantize(mixed, 5, 128)
          outs.append([t.numpy() for t in (mixed, q, sc, inj)])
      clear_step_caches()
    for a, b in zip(outs[0], outs[1]): np.testing.assert_array_equal(a, b)

  def test_qsa_pick(self):
    # QSA selection at T = 5 (its kernels take up to QSA_GATHER_T = 8 rows already): test_llm_nv_qsa's numpy table check
    from test.unit.test_llm_nv_qsa import TestKernelsOnEmulator
    TestKernelsOnEmulator()._run(5, 250, 8, seed=5)

  def test_spec_accept_k4(self):
    # nv_spec_accept / nv_lookup_accept at k = 4 (5 verify rows) == the generic graph (test_llm_sampling's checks)
    from test.unit.test_llm_sampling import TestNVSpecAccept
    t = TestNVSpecAccept()
    t._check(2048, 4, 20, 0.95, "middle")
    t._check(2048, 4, 50, 0.9, "full")
    t._check_lookup(2048, 4, 20, 0.95, full=True)

class TestSpeculativeK4(unittest.TestCase):
  """speculative_generate at k = 4 (VERIFY at width 5, 4 spec_track slots, adopt slot 0..3), greedy == generate() (the small qwen35
  GDN + attention model of test_spec_decode); NV_VERIFY_T5=0 clamps k = 4 to 3 and is token-identical too"""
  def test_greedy_k4_equals_plain(self):
    from test.unit.test_spec_decode import _load_gdn_varied, _run, VARIED_PROMPT, _spec_keys, _verify_key
    ref = _run(_load_gdn_varied(), VARIED_PROMPT, 16, spec=False)
    model = _load_gdn_varied()
    self.assertEqual(_run(model, VARIED_PROMPT, 16, spec=True, k=4), ref)
    self.assertEqual(model.spec_slots, 4)
    self.assertIn(_verify_key(5), _spec_keys(model))
    gdn = [b for b in model.blk if isinstance(b, GatedDeltaNetBlock)]
    self.assertEqual({cast(tuple, b.spec_track)[1].shape[0] for b in gdn}, {4})
    with Context(NV_VERIFY_T5=0):
      off = _load_gdn_varied()
      self.assertEqual(_run(off, VARIED_PROMPT, 16, spec=True, k=4), ref)
      self.assertEqual(off.spec_slots, 3)
      self.assertNotIn(_verify_key(5), _spec_keys(off))

  def test_warmup_k3_captures_no_width5(self):
    # a SPEC_TOKENS=3 server: warmup + a run at k = 3 capture no width-5 family and keep 3 slots
    from test.unit.test_spec_decode import _load_gdn_varied, _run, VARIED_PROMPT, _spec_keys, _verify_key
    model = _load_gdn_varied()
    model.warmup(spec_k=3)
    _run(model, VARIED_PROMPT, 8, spec=True, k=3)
    self.assertEqual(model.spec_slots, 3)
    self.assertNotIn(_verify_key(5), _spec_keys(model))

class TestWidth5CompilesWithNvrtc(unittest.TestCase):
  """every custom kernel a scenario builds at T = 5 (start_pos bound, as the model calls them) through the real compiler (the docker
  nvrtc lane, as the server; skipped when it cannot start); prints registers / spill stack (bytes per thread) at T = 4 and 5 per kernel"""
  def _compile(self, fn:Callable[[int], list[str]], name:str) -> None:
    global _ASTS
    from test.unit.test_llm_nv_gdn_prep import TestNvrtcRegisters
    per_t:dict[int, dict[str, UOp]] = {}
    for T in (4, 5):
      _ASTS = {}
      try: fn(T)
      finally: per_t[T], _ASTS = _ASTS, None
    rows = []
    for key5, ast in per_t[5].items():
      if key5 in per_t[4]: continue  # the same kernel as at T = 4 (e.g. a T = 1 gemv per MTP position)
      kname = key5.split(" ")[0]
      key4 = next((k for k in per_t[4] if k.split(" ")[0] == kname), None)
      try:
        r5 = TestNvrtcRegisters._attrs(_render_cuda(ast))
        r4 = TestNvrtcRegisters._attrs(_render_cuda(per_t[4][key4])) if key4 is not None else None
      except CompileError: raise
      except Exception as e: self.skipTest(f"nvrtc lane unavailable: {e!r}")
      rows.append(f"Q4.43 nvrtc {name:13s} {kname:28s} T=4 (regs, stack) {r4}  T=5 {r5}")
    print("\n" + "\n".join(rows))

for _name, _fn in SCENARIOS.items():
  # spec_verify is left out: its model lives on CPU, where gdn_decode builds its one-lane form (nv._decode_lanes) -- 6.5 MB of CUDA source
  # at T = 5 that nvrtc works on for tens of minutes and the card never runs; gdn_sinks compiles the card form (32 lanes) of that kernel
  if _name != "spec_verify": setattr(TestWidth5CompilesWithNvrtc, f"test_{_name}", lambda self, fn=_fn, name=_name: self._compile(fn, name))

if __name__ == "__main__" and "--dump" in sys.argv:
  print(json.dumps({name: [_digest(fn(T)) for T in range(1, 5)] for name, fn in SCENARIOS.items()}, indent=1))
  sys.exit(0)
if __name__ == "__main__" and "--dump5" in sys.argv:
  out5 = {}
  for name, fn in SCENARIOS.items():
    try: out5[name] = _digest(fn(5))
    except Exception as e: print(f"{name}: {e!r}", file=sys.stderr)
  print(json.dumps(out5, indent=1))
  sys.exit(0)
