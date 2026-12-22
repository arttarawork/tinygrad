"""Q4.1a: qwen4exp (Qwen4-35B-A3B) core -- a tiny random-weight GGUF built with the `gguf` package, loaded through Transformer.from_gguf,
checked against numpy oracles transcribed from llama.cpp src/models/qwen4exp.cpp (hyper-connection mixer/combine, the PLE hash, injection and
dilated conv, the IQ4_NL n-gram rows), plus chunked prefill == token-by-token, causality and the qwen4 tokenizer preset."""
import os, pathlib, tempfile, unittest
# fp32 caches: chunked == token-by-token then holds to float rounding (the fp16 GDN conv state / KV cache round the per-token path's
# inputs, ~2e-3 on these logits -- pre-existing, not this arch's)
os.environ["KV_F32"] = "1"
import numpy as np
import gguf
from tinygrad import Tensor, UOp, Context, dtypes
from tinygrad.llm.model import Transformer, Qwen4MTPHead, HCGatedDeltaNetBlock, HCTransformerBlock, PLETable, ple_row_ids, hc_combine
from tinygrad.llm.model import VisionInput, _VisionPlan, positions
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.cli import SimpleTokenizer

A = "qwen4exp"
DIM, HC, RANK, N_HEADS, N_KV, HEAD_DIM, ROPE_DIM = 32, 4, 8, 4, 2, 16, 8
N_EXP, N_USED, EXP_FF, SH_FF = 8, 2, 16, 16
SSM_K, SSM_STATE, SSM_GROUPS, SSM_VHEADS, SSM_INNER = 4, 8, 2, 4, 32
IDX_HEADS, IDX_DIM = 2, 8
TRUNK, VOCAB, MAX_CTX, EPS = 8, 64, 64, 1e-6
EOS, IMG = 5, 7
PLE_LAYER, NGRAM, HPN, PLE_K, PLE_HD = 1, 3, 2, 4, 32
MULTS = [23703573157769, 20109073645365, 8052911324071]
SIZES = [13, 17, 19, 23]
OFFS = [0, 13, 30, 49]
PLE_ROWS = 72
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)

def iq4nl_bytes(rng:np.random.Generator, rows:int, width:int) -> np.ndarray:
  """random IQ4_NL rows: per 32 values an fp16 scale (sane magnitude) + 16 bytes of nibbles"""
  blk = rng.integers(0, 256, (rows, width // 32, 18), dtype=np.uint8)
  blk[..., :2] = rng.uniform(0.002, 0.02, (rows, width // 32)).astype(np.float16)[..., None].view(np.uint8)
  return blk.reshape(rows, -1)

def build_gguf(path:pathlib.Path, rng:np.random.Generator) -> np.ndarray:
  w = gguf.GGUFWriter(str(path), A)
  w.add_block_count(TRUNK + 1)
  w.add_uint32(f"{A}.nextn_predict_layers", 1)
  w.add_context_length(MAX_CTX)
  w.add_embedding_length(DIM)
  w.add_head_count(N_HEADS)
  w.add_head_count_kv(N_KV)
  w.add_key_length(HEAD_DIM)
  w.add_value_length(HEAD_DIM)
  w.add_layer_norm_rms_eps(EPS)
  w.add_rope_dimension_count(ROPE_DIM)
  w.add_rope_freq_base(10000.0)
  w.add_expert_count(N_EXP)
  w.add_expert_used_count(N_USED)
  w.add_expert_feed_forward_length(EXP_FF)
  w.add_uint32(f"{A}.expert_shared_feed_forward_length", SH_FF)
  for k, v in (("conv_kernel", SSM_K), ("state_size", SSM_STATE), ("group_count", SSM_GROUPS), ("time_step_rank", SSM_VHEADS),
               ("inner_size", SSM_INNER)): w.add_uint32(f"{A}.ssm.{k}", v)
  w.add_array(f"{A}.attention.recurrent_layers", [(i + 1) % 4 != 0 for i in range(TRUNK)] + [False])
  w.add_uint32(f"{A}.full_attention_interval", 4)
  w.add_uint32(f"{A}.hyper_connection.count", HC)
  w.add_uint32(f"{A}.hyper_connection.low_rank", RANK)
  w.add_uint32(f"{A}.attention.indexer.head_count", IDX_HEADS)
  w.add_uint32(f"{A}.attention.indexer.key_length", IDX_DIM)
  w.add_uint32(f"{A}.attention.indexer.top_k", 16)
  w.add_array(f"{A}.attention.compress_ratios", [0 if (i + 1) % 4 else 4 for i in range(TRUNK)] + [4])
  w.add_array(f"{A}.ple.layers", [PLE_LAYER])
  for k, v in (("ngram_size", NGRAM), ("heads_per_ngram", HPN), ("conv_kernel", PLE_K), ("eos_token_id", EOS), ("image_token_id", IMG)):
    w.add_uint32(f"{A}.ple.{k}", v)
  w.add_uint32(f"{A}.embedding_length_per_layer_input", PLE_HD)
  for k, v in (("layer_multipliers", MULTS), ("head_offsets", OFFS), ("head_vocab_sizes", SIZES)):
    w.add_key_value(f"{A}.ple.{k}", v, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
  w.add_token_list([f"<t{i}>" for i in range(VOCAB)])

  def t(name:str, *shape:int, scale:float=0.2, mean:float=0.0, f32:bool=False):
    a = rng.normal(mean, scale, shape).astype(np.float32)
    w.add_tensor(name, a if f32 else a.astype(np.float16))
  C, conv_ch = HC * DIM, SSM_INNER + 2 * SSM_GROUPS * SSM_STATE
  for i in range(TRUNK + 1):
    p = f"blk.{i}"
    for s in ("attn", "ffn"):
      t(f"{p}.hc_{s}_norm.weight", C, mean=1.0, scale=0.1, f32=True)
      t(f"{p}.hc_{s}_down_inject.weight", RANK + HC, C)
      t(f"{p}.hc_{s}_up.weight", C, RANK)
    t(f"{p}.ffn_gate_inp.weight", N_EXP, DIM, f32=True)
    t(f"{p}.ffn_gate_exps.weight", N_EXP, EXP_FF, DIM)
    t(f"{p}.ffn_up_exps.weight", N_EXP, EXP_FF, DIM)
    t(f"{p}.ffn_down_exps.weight", N_EXP, DIM, EXP_FF)
    t(f"{p}.ffn_gate_inp_shexp.weight", DIM, f32=True)
    t(f"{p}.ffn_gate_shexp.weight", SH_FF, DIM)
    t(f"{p}.ffn_up_shexp.weight", SH_FF, DIM)
    t(f"{p}.ffn_down_shexp.weight", DIM, SH_FF)
    if i < TRUNK and (i + 1) % 4:
      t(f"{p}.attn_qkv_gate.weight", conv_ch + SSM_INNER, DIM)
      t(f"{p}.ssm_conv1d.weight", conv_ch, SSM_K, f32=True)
      t(f"{p}.ssm_dt.bias", SSM_VHEADS, f32=True)
      w.add_tensor(f"{p}.ssm_a", -np.exp(rng.normal(0, 0.5, SSM_VHEADS)).astype(np.float32))
      t(f"{p}.ssm_beta_alpha.weight", 2 * SSM_VHEADS, DIM)
      t(f"{p}.ssm_norm.weight", SSM_INNER // SSM_VHEADS, mean=1.0, scale=0.1, f32=True)
      t(f"{p}.ssm_out.weight", DIM, SSM_INNER)
    else:
      t(f"{p}.attn_q.weight", N_HEADS * HEAD_DIM * 2, DIM)
      t(f"{p}.attn_k.weight", N_KV * HEAD_DIM, DIM)
      t(f"{p}.attn_v.weight", N_KV * HEAD_DIM, DIM)
      t(f"{p}.attn_output.weight", DIM, N_HEADS * HEAD_DIM)
      t(f"{p}.attn_q_norm.weight", HEAD_DIM, mean=1.0, scale=0.1, f32=True)
      t(f"{p}.attn_k_norm.weight", HEAD_DIM, mean=1.0, scale=0.1, f32=True)
      t(f"{p}.indexer.q_proj.weight", IDX_HEADS * IDX_DIM, DIM)
      t(f"{p}.indexer.k_proj.weight", IDX_DIM, DIM)
      t(f"{p}.indexer.q_norm.weight", IDX_DIM, mean=1.0, scale=0.1, f32=True)
      t(f"{p}.indexer.k_norm.weight", IDX_DIM, mean=1.0, scale=0.1, f32=True)
  # the MTP block's own extras (not loaded: Q4.2)
  t(f"blk.{TRUNK}.nextn.eh_proj.weight", DIM, 2 * DIM)
  t(f"blk.{TRUNK}.nextn.enorm.weight", DIM, f32=True)
  t(f"blk.{TRUNK}.nextn.hnorm.weight", C, f32=True)
  t(f"blk.{TRUNK}.nextn.hc_head_norm.weight", C, f32=True)
  t(f"blk.{TRUNK}.nextn.hc_head_down.weight", RANK, C)
  t(f"blk.{TRUNK}.nextn.hc_head_up.weight", C, RANK)
  p = f"blk.{PLE_LAYER}"
  t(f"{p}.ple_key.weight", C, HPN * (NGRAM - 1) * PLE_HD, scale=0.1)
  t(f"{p}.ple_value.weight", DIM, HPN * (NGRAM - 1) * PLE_HD, scale=0.1)
  for n in ("key", "query", "conv"): t(f"{p}.ple_norm_{n}.weight", C, mean=1.0, scale=0.1, f32=True)
  t(f"{p}.ple_conv1d.weight", C, PLE_K, scale=0.5)
  t("output_hc_norm.weight", C, mean=1.0, scale=0.1, f32=True)
  t("output_hc_down.weight", RANK, C)
  t("output_hc_up.weight", C, RANK)
  t("token_embd.weight", VOCAB, DIM, scale=1.0)
  t("output.weight", VOCAB, DIM)
  table = iq4nl_bytes(rng, PLE_ROWS, PLE_HD)
  w.add_tensor("per_layer_token_embd.weight", table, raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
  w.write_header_to_file()
  w.write_kv_data_to_file()
  w.write_tensors_to_file()
  w.close()
  return table

# ---- numpy oracles (transcribed from qwen4exp.cpp, not from model.py) ----

def np_grouped_rms(x:np.ndarray, g:np.ndarray) -> np.ndarray:  # x (T, hc*E) -> (T, hc, E)
  xs = x.reshape(x.shape[0], HC, -1).astype(np.float64)
  return xs / np.sqrt((xs ** 2).mean(-1, keepdims=True) + EPS) * g.reshape(HC, -1)

def silu(x): return x / (1 + np.exp(-x))
def sigmoid(x): return 1 / (1 + np.exp(-x))

def np_hc_mix(res:np.ndarray, g:np.ndarray, down:np.ndarray, up:np.ndarray, inject:bool):
  """build_hc_mix: xn = grouped rms; lo|inj = xn @ down_inject.T / hc; gate = silu(lo) @ up.T; mixed = mean_s(xn * sigmoid(gate))"""
  T = res.shape[0]
  xn = np_grouped_rms(res, g).reshape(T, -1)
  lo_inj = xn @ down.T / HC
  lo, inj = (lo_inj[:, :RANK], lo_inj[:, RANK:]) if inject else (lo_inj, None)
  gate = silu(lo) @ up.T
  return (xn * sigmoid(gate)).reshape(T, HC, -1).mean(1), inj

def np_hc_combine(res:np.ndarray, y:np.ndarray, inj:np.ndarray) -> np.ndarray:
  return (res.reshape(res.shape[0], HC, -1) + y[:, None, :] * (2 * sigmoid(inj))[:, :, None]).reshape(res.shape[0], -1)

def np_ple_rows(toks:list[int], p:int) -> list[int]:
  """set_input of llm_graph_input_qwen4exp_ple, in numpy uint64 (wrapping multiply)"""
  ctx, cut = [toks[p]], False
  for s in (1, 2):
    tk = -1 if cut or p - s < 0 else toks[p - s]
    cut = cut or tk < 0 or tk == EOS
    ctx.append(EOS if cut else tk)
  m, rows = np.array(MULTS, dtype=np.uint64), []
  with np.errstate(over="ignore"):
    for n in (2, 3):
      mixed = np.uint64(ctx[0]) * m[0]
      for j in range(1, n): mixed = mixed ^ (np.uint64(ctx[j]) * m[j])
      rows += [int(mixed % np.uint64(SIZES[(n - 2) * HPN + g])) + OFFS[(n - 2) * HPN + g] for g in range(HPN)]
  return rows

def np_iq4nl(table:np.ndarray, rows:list[int]) -> np.ndarray:
  b = table[rows].reshape(len(rows), -1, 18)
  d = b[..., :2].copy().view(np.float16).astype(np.float32)
  out = np.zeros((len(rows), b.shape[1], 32), np.float32)
  for j in range(16):
    out[..., j] = d[..., 0] * KVALUES[b[..., 2 + j] & 15]
    out[..., j + 16] = d[..., 0] * KVALUES[b[..., 2 + j] >> 4]
  return out.reshape(len(rows), -1)

def np_ple(res:np.ndarray, emb:np.ndarray, W:dict) -> np.ndarray:
  """build_ple over a whole sequence from position 0 (zero history)"""
  T = res.shape[0]
  key, value = emb @ W["key"].T, emb @ W["value"].T
  s = (np_grouped_rms(key, W["norm_key"]) * np_grouped_rms(res, W["norm_query"])).sum(-1) / np.sqrt(DIM)
  gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
  gated = (value[:, None, :] * gate[:, :, None]).reshape(T, -1)
  nconv = np_grouped_rms(gated, W["norm_conv"]).reshape(T, -1)
  conv = np.zeros_like(nconv)
  for t in range(T):
    for k in range(PLE_K):
      if (src := t - (PLE_K - 1 - k) * NGRAM) >= 0: conv[t] += W["conv1d"][:, k] * nconv[src]
  return res + gated + silu(conv)

def npw(t:Tensor) -> np.ndarray: return t.float().numpy().astype(np.float64)

class TestQwen4Core(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.path = pathlib.Path(cls.tmp.name) / "qwen4-tiny.gguf"
    cls.table = build_gguf(cls.path, np.random.default_rng(0))
  @classmethod
  def tearDownClass(cls): cls.tmp.cleanup()
  def load(self) -> Transformer: return Transformer.from_gguf(self.path, MAX_CTX)[0]

  def test_load(self):
    with Context(MTP=1): model = self.load()  # Q4.2: the MTP block loads (test_qwen4_mtp.py)
    self.assertIsInstance(model.mtp_head, Qwen4MTPHead)
    self.assertIsNone(self.load().mtp_head)
    self.assertEqual(len(model.blk), TRUNK)
    self.assertEqual([type(b) for b in model.blk[:4]], [HCGatedDeltaNetBlock] * 3 + [HCTransformerBlock])
    self.assertTrue(model.blk[0].config.gdn_sigmoid_gate and model.blk[0].config.hc == HC)
    self.assertEqual(model.blk[3].config.compress_ratio, 4)
    self.assertTrue(hasattr(model.blk[3], "indexer") and not hasattr(model.blk[0], "attn_norm"))
    assert model.ple is not None and model.ple.table is not None
    self.assertIsInstance(model.ple.table.raw, np.memmap)  # never a device tensor

  def test_iq4nl_rows(self):
    tbl = PLETable(self.table, PLE_HD)
    ids = [0, 5, 71, 13, 5]
    got = tbl.rows(ids)
    ref = ggml_data_to_tensor(Tensor(self.table.reshape(-1)), PLE_ROWS * PLE_HD, 20).reshape(PLE_ROWS, PLE_HD).numpy()[ids]
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(got, np_iq4nl(self.table, ids))

  def test_ple_hash(self):
    model = self.load()
    assert model.ple is not None
    rng = np.random.default_rng(1)
    for toks in ([3, 9, 2, EOS, 11, 12, EOS, EOS, 40], [EOS, 1, 2, 3], rng.integers(0, VOCAB, 20).tolist()):
      got = ple_row_ids(model.ple.cfg, toks, 0, len(toks))
      self.assertEqual(got, [r for p in range(len(toks)) for r in np_ple_rows(toks, p)])
      self.assertTrue(all(0 <= r < PLE_ROWS for r in got))
    # spot values: position 0 hashes (tok, EOS, EOS); after an EOS predecessor the window is EOS-filled
    self.assertEqual(ple_row_ids(model.ple.cfg, [3, EOS, 11], 2, 1), ple_row_ids(model.ple.cfg, [11], 0, 1))
    self.assertNotEqual(ple_row_ids(model.ple.cfg, [3, 4, 11], 2, 1), ple_row_ids(model.ple.cfg, [11], 0, 1))

  def test_hc_mixer_oracle(self):
    model = self.load()
    blk = model.blk[0]
    assert isinstance(blk, HCGatedDeltaNetBlock)
    rng = np.random.default_rng(2)
    res = rng.normal(0, 1, (5, HC * DIM)).astype(np.float32)
    mixed, inj = blk.hc_attn(Tensor(res).reshape(1, 5, -1))
    assert inj is not None
    m_ref, i_ref = np_hc_mix(res.astype(np.float64), npw(blk.hc_attn.norm["weight"]), npw(blk.hc_attn.down.weight), npw(blk.hc_attn.up.weight), True)
    np.testing.assert_allclose(mixed.numpy()[0], m_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(inj.numpy()[0], i_ref, rtol=1e-4, atol=1e-4)
    y = rng.normal(0, 1, (5, DIM)).astype(np.float32)
    got = hc_combine(Tensor(res).reshape(1, 5, -1), Tensor(y).reshape(1, 5, -1), inj).numpy()[0]
    np.testing.assert_allclose(got, np_hc_combine(res, y, i_ref), rtol=1e-4, atol=1e-4)
    out_m, out_i = model.output_norm(Tensor(res).reshape(1, 5, -1))  # the final mixer: no inject rows
    self.assertIsNone(out_i)
    ref, _ = np_hc_mix(res.astype(np.float64), npw(model.output_norm.norm["weight"]), npw(model.output_norm.down.weight),
                       npw(model.output_norm.up.weight), False)
    np.testing.assert_allclose(out_m.numpy()[0], ref, rtol=1e-4, atol=1e-4)

  def test_hc_block_wiring(self):
    """attention/FFN stubbed: block(res) = combine(h, ffn(mix_ffn(h))), h = combine(res, attn(mix_attn(res)))"""
    model = self.load()
    rng = np.random.default_rng(3)
    res = rng.normal(0, 1, (4, HC * DIM)).astype(np.float32)
    for blk in (model.blk[0], model.blk[3]):
      blk._attention = lambda x, start_pos, rope=None, capture=False: x.tanh()  # type: ignore[method-assign]
      blk._feed_forward = lambda x: x * 3.0  # type: ignore[method-assign]
      got = blk(Tensor(res).reshape(1, 4, -1), 0).numpy()[0]
      W = {s: [npw(getattr(blk, s).norm["weight"]), npw(getattr(blk, s).down.weight), npw(getattr(blk, s).up.weight)] for s in ("hc_attn", "hc_ffn")}
      m1, i1 = np_hc_mix(res.astype(np.float64), *W["hc_attn"], True)
      h = np_hc_combine(res, np.tanh(m1), i1)
      m2, i2 = np_hc_mix(h, *W["hc_ffn"], True)
      np.testing.assert_allclose(got, np_hc_combine(h, 3 * m2, i2), rtol=2e-4, atol=2e-4)

  def test_ffn_stream_fold_matches(self):
    """Q4.6a: _feed_forward(x, streams) (the routed sum, shared expert and combine's stream axis in one reduce: NV_HC_FFN_FOLD) == the
    plain expert sum broadcast by hc_combine"""
    model = self.load()
    blk = next(b for b in model.blk if hasattr(b, "ffn_gate_exps"))
    rng = np.random.default_rng(5)
    h = Tensor(rng.normal(0, 1, (1, 2, HC * DIM)).astype(np.float32))
    m = Tensor(rng.normal(0, 1, (1, 2, DIM)).astype(np.float32))
    inj = Tensor(rng.normal(0, 1, (1, 2, HC)).astype(np.float32))
    np.testing.assert_allclose(hc_combine(h, blk._feed_forward(m, HC), inj).numpy(), hc_combine(h, blk._feed_forward(m), inj).numpy(),
                               rtol=1e-5, atol=1e-6)

  def test_ple_injection_oracle_chunked(self):
    """build_ple over 11 positions in chunks of 4/4/3 (the conv history carries) == the whole sequence from zero history"""
    model = self.load()
    ple = model.ple
    assert ple is not None
    rng = np.random.default_rng(4)
    toks = rng.integers(0, VOCAB, 11).tolist()
    res = rng.normal(0, 1, (11, HC * DIM)).astype(np.float32)
    emb = ple.embed(toks, 0, 11, 11, None).numpy()[0]
    np.testing.assert_array_equal(emb, np_iq4nl(self.table, [r for p in range(11) for r in np_ple_rows(toks, p)]).reshape(11, -1))
    W = {n: npw(getattr(ple, n)["weight"]) for n in ("norm_key", "norm_query", "norm_conv", "conv1d")} | \
        {"key": npw(ple.key.weight), "value": npw(ple.value.weight)}
    ref = np_ple(res.astype(np.float64), emb.astype(np.float64), W)
    outs = []
    for sp, n in ((0, 4), (4, 4), (8, 3)):
      outs.append(ple(Tensor(res[sp:sp+n]).reshape(1, n, -1), ple.embed(toks, sp, n, n, None), sp).numpy()[0])
    np.testing.assert_allclose(np.concatenate(outs), ref, rtol=1e-4, atol=1e-4)
    # start_pos 0 resets the history: a fresh first chunk reproduces the first rows again
    np.testing.assert_allclose(ple(Tensor(res[:4]).reshape(1, 4, -1), ple.embed(toks, 0, 4, 4, None), 0).numpy()[0], ref[:4], rtol=1e-4, atol=1e-4)

  def _logits(self, model:Transformer, toks:list[int], chunk:int) -> np.ndarray:
    """per-position logits through Transformer.__call__(spec=True): symbolic chunks of `chunk` tokens, or concrete 1-token steps"""
    assert model.ple is not None
    v_sp, v_t = UOp.variable("start_pos", 0, MAX_CTX - 1), UOp.variable("toks", 1, chunk)
    t = Tensor([toks + [0] * chunk], dtype=dtypes.int32).realize()
    out = []
    for sp in range(0, len(toks), chunk):
      n = min(chunk, len(toks) - sp)
      if chunk == 1: inp, w = Tensor([[toks[sp]]], dtype=dtypes.int32), 1
      else: inp, w = t[:, v_sp.bind(sp):v_sp.bind(sp)+v_t.bind(n)], chunk
      full, _ = model(inp, v_sp.bind(sp), None, spec=True, ple_e=model.ple.embed(toks, sp, n, w, None))
      out += [full[:, i, :].numpy()[0] for i in range(n)]
    return np.stack(out)

  def test_chunked_prefill_matches_token_by_token(self):
    model = self.load()
    toks = np.random.default_rng(5).integers(0, VOCAB, 13).tolist()
    toks[6] = EOS
    chunked = self._logits(model, toks, 4)
    stepped = self._logits(model, toks, 1)
    np.testing.assert_allclose(chunked, stepped, rtol=1e-4, atol=1e-4)
    # and generate() (host n-gram rows per chunk / per decode step) agrees with itself across chunk widths
    with Context(GDN_CHUNK=1): a = [x for _, x in zip(range(5), self.load().generate(list(toks)))]
    with Context(GDN_CHUNK=4): b = [x for _, x in zip(range(5), self.load().generate(list(toks)))]
    self.assertEqual(a, b)

  def test_causality(self):
    model = self.load()
    toks = np.random.default_rng(6).integers(0, VOCAB, 12).tolist()
    alt = list(toks)
    alt[7] = (alt[7] + 1) % VOCAB
    la, lb = self._logits(model, toks, 4), self._logits(model, alt, 4)
    np.testing.assert_allclose(la[:7], lb[:7], rtol=1e-5, atol=1e-5)
    self.assertGreater(np.abs(la[7:] - lb[7:]).max(), 1e-3)

  def test_snapshot_restores_ple_history(self):
    model = self.load()
    rng = np.random.default_rng(7)
    p, q = rng.integers(0, VOCAB, 9).tolist(), rng.integers(0, VOCAB, 6).tolist()
    with Context(GDN_CHUNK=4):
      cold = [x for _, x in zip(range(4), self.load().generate(p + q))]
      for deferred in (False, True):  # snapshot_state, and the STATE_CACHE_DEFER pair snapshot_gdn + finish_snapshot
        model.prefill_only(p)
        snap = model.finish_snapshot(model.snapshot_gdn()) if deferred else model.snapshot_state()
        self.assertIn("ple_conv", snap)
        list(zip(range(3), model.generate(q + q)))  # clobber every state
        model.restore_state(snap)
        self.assertEqual(model.get_start_pos(p + q), len(p))
        warm = [x for _, x in zip(range(4), model.generate(p + q))]
        self.assertEqual(warm, cold)

  def test_snapshot_restores_qsa_indexer(self):
    """Q4.3a: the indexer rows ride in the snapshot. Sparse regime (top_k 16: > 19 cells drop pools) -- there the selection reads them;
    a clobbered, unrestored indexer changes the tokens. Both snapshot paths, and the size estimate counts them per token."""
    from tinygrad.llm.model import snapshot_nbytes, snapshot_nbytes_for
    model = self.load()
    rng = np.random.default_rng(8)
    p, q, other = rng.integers(0, VOCAB, 26).tolist(), rng.integers(0, VOCAB, 6).tolist(), rng.integers(0, VOCAB, 40).tolist()
    with Context(GDN_CHUNK=4):
      cold = [x for _, x in zip(range(6), self.load().generate(p + q))]
      for deferred in (False, True):
        model.prefill_only(p)
        snap = model.finish_snapshot(model.snapshot_gdn()) if deferred else model.snapshot_state()
        ix = model.blk[3].indexer
        if ix.compact:  # Q4.8c: the complete pools' fp16 rows + the whole raw ring (fixed size)
          self.assertEqual(snap["blocks"][3]["idx_k_ring"].shape, ix.k_raw.shape)
          self.assertEqual(snap["blocks"][3]["idx_k_pool"].shape[0], len(p) // 4)
        else:
          self.assertEqual(snap["blocks"][3]["idx_k_raw"].shape[0], len(p) + 3)
          self.assertEqual(snap["blocks"][3]["idx_k_pool"].shape[0], len(p))
        self.assertAlmostEqual(snapshot_nbytes_for(snap, len(p)) / snapshot_nbytes(snap), 1.0, delta=0.01)
        list(zip(range(3), model.generate(other)))  # clobber every state, the indexer rows included
        model.restore_state(snap)
        self.assertEqual([x for _, x in zip(range(6), model.generate(p + q))], cold)

  def test_deferred_snapshot_keeps_the_ring(self):
    """Q4.8c: with an 8-token max chunk the compact raw ring is 16 rows; a drafted reply of 20 tokens between snapshot_gdn and
    finish_snapshot wraps it, so the snapshot must carry the rings staged at the boundary. Restored: the trunk's pools and incomplete-pool
    raw keys equal a cold prefill's, the MTP block's equal what it held at the boundary, and the continuation equals a cold run."""
    from unittest import mock
    from tinygrad.llm.qsa import QSAIndexer
    init = QSAIndexer.init_state
    def small(ix, max_context, device=None, dtype=dtypes.float32, max_chunk=512): init(ix, max_context, device, dtype, max_chunk=8)
    rng = np.random.default_rng(12)
    p, q = rng.integers(0, VOCAB, 26).tolist(), rng.integers(0, VOCAB, 6).tolist()
    with mock.patch.object(QSAIndexer, "init_state", small), Context(GDN_CHUNK=4, QSA_STATE_COMPACT=1, MTP=1):
      model = self.load()
      gen = model.speculative_generate(list(p), k=2)
      next(gen)
      ctx = list(model._cached_tokens)
      L = len(ctx)
      mix = model.mtp_head.block.indexer
      mtp_at = (mix.k_raw.numpy(), mix.k_pool[:L // 4].numpy())
      staged = model.snapshot_gdn()
      self.assertEqual(len(staged["idx_rings"]), sum(isinstance(b, HCTransformerBlock) for b in model.blk))
      self.assertIn("mtp_idx_ring", staged)
      list(zip(range(20), gen))  # the reply: 20 more cells through the 16-row ring
      snap = model.finish_snapshot(staged)
      self.assertIn("mtp_idx_k_ring", snap)
      model.restore_state(snap)
      ref = self.load()
      ref.prefill_only(ctx)
      rows = [c % 16 for c in range(L - 3, L)]
      for i, (a, b) in enumerate(zip(model.blk, ref.blk)):
        if not isinstance(a, HCTransformerBlock): continue
        self.assertEqual(a.indexer.k_raw.shape[0], 16)
        np.testing.assert_array_equal(a.indexer.k_raw.numpy()[rows], b.indexer.k_raw.numpy()[rows], err_msg=f"blk {i} raw tail")
        np.testing.assert_array_equal(a.indexer.k_pool[:L // 4].numpy(), b.indexer.k_pool[:L // 4].numpy(), err_msg=f"blk {i} pools")
      np.testing.assert_array_equal(mix.k_raw.numpy(), mtp_at[0])
      np.testing.assert_array_equal(mix.k_pool[:L // 4].numpy(), mtp_at[1])
      cold = [x for _, x in zip(range(6), self.load().generate(ctx + q))]
      self.assertEqual([x for _, x in zip(range(6), model.generate(ctx + q))], cold)

  def test_ple_image_positions(self):
    """Q4.3a: image positions hash as image_token_id, as the token and as a predecessor"""
    model = self.load()
    assert model.ple is not None
    cfg = model.ple.cfg
    self.assertEqual(cfg.image_token_id, IMG)
    toks = [3, 9, 40, 41, 42, 12, 13]
    sub = [3, 9, IMG, IMG, IMG, 12, 13]
    self.assertEqual(ple_row_ids(cfg, toks, 0, 7, [(2, 3)]), ple_row_ids(cfg, sub, 0, 7))
    self.assertNotEqual(ple_row_ids(cfg, toks, 5, 2, [(2, 3)]), ple_row_ids(cfg, toks, 5, 2))
    # Q4.3d: a (offset, count, id) run (a video frame pair) hashes as its own id
    self.assertEqual(ple_row_ids(cfg, toks, 0, 7, [(2, 3, IMG + 1)]), ple_row_ids(cfg, [3, 9, IMG + 1, IMG + 1, IMG + 1, 12, 13], 0, 7))
    self.assertEqual(ple_row_ids(cfg, toks, 0, 7, [(2, 3, IMG)]), ple_row_ids(cfg, toks, 0, 7, [(2, 3)]))

def np_mrope(x:np.ndarray, p3:np.ndarray) -> np.ndarray:
  """IMROPE on the first ROPE_DIM dims of x (..., d): pair i (dims i, i+ROPE_DIM/2) rotates by p3[..., i % 3] * theta^(-2i/ROPE_DIM)"""
  r = ROPE_DIM // 2
  inv = 1.0 / (10000.0 ** (np.arange(r) * 2 / ROPE_DIM))
  ang = p3[..., np.arange(r) % 3] * inv
  x1, x2 = x[..., :r], x[..., r:2*r]
  return np.concatenate([x1 * np.cos(ang) - x2 * np.sin(ang), x2 * np.cos(ang) + x1 * np.sin(ang), x[..., 2*r:]], -1)

class TestQwen4Images(unittest.TestCase):
  """Q4.3c: image spans on qwen4exp -- M-RoPE in the attention blocks and the QSA indexer (pools by rank, a pooled key rotated to its first
  member's (t, h, w)), PLE image rows, chunking, decode after images, snapshots across an image. 30+ cells: past the 16-key QSA budget."""
  IDS = np.random.default_rng(31).integers(0, VOCAB, 30).tolist()
  VIS = [(9, 8, (1, 4, 8)), (19, 4, (1, 4, 4))]  # a 2x4 and a 2x2 merged grid
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.path = pathlib.Path(cls.tmp.name) / "qwen4-tiny.gguf"
    build_gguf(cls.path, np.random.default_rng(0))
    cls.vision = VisionInput(cls.VIS, Tensor(np.random.default_rng(32).normal(0, 1, (12, DIM)).astype(np.float32)))
  @classmethod
  def tearDownClass(cls): cls.tmp.cleanup()
  def load(self) -> Transformer: return Transformer.from_gguf(self.path, MAX_CTX)[0]
  def gen(self, ids:list[int], n:int, chunk:int, vision:VisionInput|None=None, model:Transformer|None=None) -> list[int]:
    with Context(GDN_CHUNK=chunk): return [x for _, x in zip(range(n), (model or self.load()).generate(list(ids), vision=vision))]

  def _vis_logits(self, model:Transformer, toks:list[int], vision:VisionInput, chunk:int) -> np.ndarray:
    """per-position logits of an image prompt through Transformer.__call__(spec=True) in symbolic chunks, generate()'s side inputs"""
    assert model.ple is not None
    plan = _VisionPlan(vision, len(toks), 0, 0, chunk, DIM, None, model.rope_pad)
    v_sp, v_t = UOp.variable("start_pos", 0, MAX_CTX - 1), UOp.variable("toks", 1, chunk)
    t = Tensor([toks + [0] * chunk], dtype=dtypes.int32).realize()
    out = []
    for sp in range(0, len(toks), chunk):
      n = min(chunk, len(toks) - sp)
      e, m, p3 = plan.chunk(sp, n)
      full, _ = model(t[:, v_sp.bind(sp):v_sp.bind(sp)+v_t.bind(n)], v_sp.bind(sp), None, spec=True, vis_e=e, vis_m=m, vis_pos=p3,
                      ple_e=model.ple.embed(toks, sp, n, chunk, None, [(o, c) for o, c, _ in vision.spans]))
      out += [full[:, i, :].numpy()[0] for i in range(n)]
    return np.stack(out)

  def test_rope_pad_rows(self):
    model = self.load()
    self.assertEqual(model.rope_pad, 3)
    plan = _VisionPlan(self.vision, 30, 0, 0, 4, DIM, None, 3)
    _, _, p3 = plan.chunk(8, 4)
    self.assertEqual(p3.shape, (1, 7, 3))
    self.assertEqual(p3.numpy()[0, :4].tolist(), [[5, 5, 5], [6, 6, 6], [7, 7, 7], [8, 8, 8]])  # cells 5..7 then the chunk's text cell 8
    self.assertEqual(p3.numpy()[0, 4:].tolist(), [[9, 9, 9], [9, 9, 10], [9, 9, 11]])          # the image's first row
    # a resumed plan (start 13, deficit 2 behind it): the pad cells before the start are the prefix's text positions
    _, _, p3 = _VisionPlan(None, 20, 13, 2, 4, DIM, None, 3).chunk(13, 4)
    self.assertEqual(p3.numpy()[0, :3, 0].tolist(), [8, 9, 10])

  def test_indexer_text_rows_equal_rope_delta(self):
    """an M-RoPE row block of text cells (t = h = w = rank + d) selects and stores exactly what rope_delta d does, both layouts"""
    rng = np.random.default_rng(33)
    x = rng.normal(0, 1, (1, 30, DIM)).astype(np.float32)
    d, chunk = 5, 7
    for compact in (0, 1):
      a, b = self.load().blk[3].indexer, self.load().blk[3].indexer
      with Context(QSA_STATE_COMPACT=compact):
        for ix in (a, b): ix.init_state(MAX_CTX)
      self.assertEqual(a.compact, bool(compact))
      pos = positions(MAX_CTX + chunk)
      for sp in range(0, 30, chunk):
        n = min(chunk, 30 - sp)
        xs = Tensor(x[:, sp:sp+n])
        rows = Tensor(np.repeat(np.arange(sp - 3, sp + chunk)[:, None] + d, 3, axis=1).astype(np.int32))
        np.testing.assert_array_equal(a.update_and_mask(xs, sp, pos, d).numpy(), b.update_and_mask(xs, sp, pos, rows).numpy())
      np.testing.assert_array_equal(a.k_pool.numpy(), b.k_pool.numpy())

  def test_indexer_pool_rotated_to_first_member(self):
    """the oracle: pooled key j = rope(rms(mean of raw keys of cells 4j..4j+3) * k_norm) at cell 4j's (t, h, w), across chunk edges"""
    rng = np.random.default_rng(34)
    x = rng.normal(0, 1, (1, 30, DIM)).astype(np.float32)
    p3 = rng.integers(0, 40, (30, 3)).astype(np.int32)
    chunk = 5
    for compact in (0, 1):
      ix = self.load().blk[3].indexer
      with Context(QSA_STATE_COMPACT=compact): ix.init_state(MAX_CTX)
      self.assertEqual(ix.compact, bool(compact))
      pos = positions(MAX_CTX + chunk)
      for sp in range(0, 30, chunk):
        rows = np.zeros((chunk + 3, 3), np.int32)
        for i, c in enumerate(range(sp - 3, sp + chunk)):
          if 0 <= c < 30: rows[i] = p3[c]
        ix.update_and_mask(Tensor(x[:, sp:sp+chunk]), sp, pos, Tensor(rows)).realize()
      raw = x[0].astype(np.float64) @ npw(ix.k_proj.weight).T
      mean = raw[:28].reshape(7, 4, -1).mean(1)
      normed = mean / np.sqrt((mean ** 2).mean(-1, keepdims=True) + EPS) * npw(ix.k_norm.weight)
      ref = np_mrope(normed, p3[0:28:4].astype(np.float64))
      got = ix.k_pool.numpy()[:7] if ix.compact else ix.k_pool.numpy()[3:28:4]
      np.testing.assert_allclose(got, ref, rtol=2e-3 if compact else 1e-4, atol=2e-3 if compact else 1e-4)

  def test_chunked_prefill_matches_token_by_token(self):
    """atol 5e-3: past ~14 cells this model's TEXT path already differs by up to 3e-3 between chunk 1 and chunk 4 (pre-Q4.3c; the
    13-token text test above stays below it); the image prompt shows the same size, within the image span below 1e-4"""
    model = self.load()
    stepped = self._vis_logits(model, self.IDS, self.vision, 1)
    for chunk in (4, 5):
      got = self._vis_logits(model, self.IDS, self.vision, chunk)
      np.testing.assert_allclose(got[:17], stepped[:17], rtol=1e-4, atol=1e-4, err_msg=f"chunk {chunk}")
      np.testing.assert_allclose(got, stepped, rtol=0, atol=5e-3, err_msg=f"chunk {chunk}")
    text = TestQwen4Core._logits(None, model, self.IDS, 4)  # type: ignore[arg-type]
    self.assertGreater(np.abs(text[9:] - stepped[9:]).max(), 1e-2)  # the image rows change the output
    np.testing.assert_allclose(text[:9], stepped[:9], rtol=1e-4, atol=1e-4)  # and nothing before the first image

  def test_decode_after_images_matches_prefill(self):
    """generate()'s decode steps (rope_start: the indexer's rope_delta is a Variable expression) == the same tokens prefilled as prompt"""
    out = self.gen(self.IDS, 5, 4, self.vision)
    self.assertEqual(out, self.gen(self.IDS, 5, 2, self.vision))  # (GDN_CHUNK=1: a 1-wide prompt chunk shares the decode jit key, pre-existing)
    self.assertEqual(out, self.gen(self.IDS, 5, 5, self.vision))
    logits = self._vis_logits(self.load(), self.IDS + out[:-1], self.vision, 4)
    self.assertEqual(logits[len(self.IDS) - 1:].argmax(-1).tolist(), out)

  def test_text_through_the_vision_plan(self):
    """no spans: every chunk carries text M-RoPE rows (rope_pad included) and decode a rope_start -- the text path's tokens"""
    ref = self.gen(self.IDS, 6, 4)
    self.assertEqual(self.gen(self.IDS, 6, 4, VisionInput([], Tensor.zeros(0, DIM))), ref)

  def test_text_fingerprint(self):
    """recorded before Q4.3c (base ebb5b8770, this file's GGUF, seed 21): a text request is unchanged"""
    toks = np.random.default_rng(21).integers(0, VOCAB, 30).tolist()
    self.assertEqual(self.gen(toks, 8, 4), [52, 47, 44, 30, 52, 29, 19, 31])

  def test_snapshot_across_an_image(self):
    with Context(GDN_CHUNK=4):
      ref = self.load()
      ga = ref.generate(list(self.IDS), vision=self.vision)
      first = next(ga)
      rest = [next(ga) for _ in range(4)]
      for deferred in (False, True):
        a = self.load()
        ga = a.generate(list(self.IDS), vision=self.vision)
        self.assertEqual(next(ga), first)
        snap = a.finish_snapshot(a.snapshot_gdn()) if deferred else a.snapshot_state()
        self.assertEqual(snap["rope_delta"], 6)  # the 2x4 image spans 4 positions for 8 cells, the 2x2 one 2 for 4
        b = self.load()
        list(zip(range(3), b.generate(list(self.IDS[::-1]))))  # every state clobbered
        b.restore_state(snap)
        self.assertEqual(b.get_start_pos(self.IDS + [first]), len(self.IDS))
        # the continuation, with the images re-sent (deferred) or as plain text extending the cached image prefix
        got = [x for _, x in zip(range(4), b.generate(list(self.IDS) + [first], vision=self.vision if deferred else None))]
        self.assertEqual(got, rest)

  def test_warmup_vision(self):
    model = self.load()
    with Context(GDN_CHUNK=4): model.warmup(vision=True)
    toks = np.random.default_rng(21).integers(0, VOCAB, 30).tolist()
    self.assertEqual(self.gen(toks, 8, 4, model=model), [52, 47, 44, 30, 52, 29, 19, 31])

class TestQwen4Tokenizer(unittest.TestCase):
  def test_ignore_merges(self):
    # "abc" is a vocab entry with no merge path to it (no "ab"/"bc"): ignore_merges emits it whole; "ab" is not an entry -> bytes
    tok = SimpleTokenizer({"a": 0, "b": 1, "c": 2, "abc": 3, "Ġ": 4, "Ġabc": 5}, {"<|im_end|>": 6}, preset="qwen4")
    self.assertEqual(tok.encode("abc"), [3])
    self.assertEqual(tok.encode("ab"), [0, 1])
    self.assertEqual(tok.encode("abc abc<|im_end|>"), [3, 5, 6])

  def test_regex_is_qwen35(self):
    q4, q35 = (SimpleTokenizer({"a": 0}, {}, preset=p) for p in ("qwen4", "qwen35"))
    text = "Café 123 xहिंदी it's\n\n  ok!?\r\n"
    self.assertEqual(q4._split_to_word.findall(text), q35._split_to_word.findall(text))
    self.assertIn("Café", q4._split_to_word.findall(text))  # combining marks stay in the word

if __name__ == "__main__":
  unittest.main()
