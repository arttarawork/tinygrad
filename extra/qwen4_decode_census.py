# Q4.4c: the kernels of ONE qwen4exp T=1 decode step at the real geometry (hidden 2048, 4 streams, mixer rank 256, 256 experts x 512, top 8
# + shared, GDN 32 v-heads / 16 groups / state 128, attention 16 x 256 / 2 kv heads + the QSA indexer), on a zero-filled 2-block GGUF
# (one GDN block, one attention block; the card file's per-tensor formats). Runs on DEV=NULL:CUDA:sm_86 -- the CUDA renderer's kernel
# names, so they match the card profile -- with every NV gate mocked open; nothing executes. Usage:
#   DEV=NULL:CUDA:sm_86 NULL_ALLOW_COPYOUT=1 PYTHONPATH=. python extra/qwen4_decode_census.py [gguf path]
# Prints the decode jit's kernels per block (attention / GDN / head) with launch counts. ~1.1 GB file in /tmp unless a path is given.
# Q4.5b: PREFILL=128 (or 32) prints the prefill family's kernels instead (one chunk of that width); the file then also carries the PLE
# layer (in front of block 0, a GDN block like the card's blk.1) with a small n-gram table, and BF16 indexer/PLE projections (the card's)
# Q4.6a: MTP=1 adds the MTP block (blk.2, nextn.*, Q5_K experts like the card files; another file) and also prints one draft step's kernels
import os, re, sys, pathlib, collections, tempfile, contextlib
from unittest import mock
import numpy as np

A = "qwen4exp"
DIM, HC, RANK, NH, NKV, HD, ROPE = 2048, 4, 256, 16, 2, 256, 64
NE, NU, EFF, SFF = 256, 8, 512, 512
SK, SS, SG, SV, SI = 4, 128, 16, 32, 4096
IDXH, IDXD, VOCAB = 4, 128, 1024
PLE_HPN, PLE_HD, PLE_VOCAB = 8, 128, 64  # 16 heads of 64 rows: a 1024-row table

def build(path:pathlib.Path, mtp:bool=False) -> None:
  import gguf
  Q = gguf.GGMLQuantizationType
  w = gguf.GGUFWriter(str(path), A)
  w.add_block_count(3 if mtp else 2)
  if mtp: w.add_uint32(f"{A}.nextn_predict_layers", 1)
  w.add_context_length(1 << 20)
  w.add_embedding_length(DIM)
  w.add_head_count(NH)
  w.add_head_count_kv(NKV)
  w.add_key_length(HD)
  w.add_value_length(HD)
  w.add_layer_norm_rms_eps(1e-6)
  w.add_rope_dimension_count(ROPE)
  w.add_rope_freq_base(1e7)
  w.add_expert_count(NE)
  w.add_expert_used_count(NU)
  w.add_expert_feed_forward_length(EFF)
  w.add_uint32(f"{A}.expert_shared_feed_forward_length", SFF)
  for k, v in (("conv_kernel", SK), ("state_size", SS), ("group_count", SG), ("time_step_rank", SV), ("inner_size", SI)):
    w.add_uint32(f"{A}.ssm.{k}", v)
  w.add_array(f"{A}.attention.recurrent_layers", [True, False] + [False] * mtp)
  w.add_uint32(f"{A}.full_attention_interval", 4)
  w.add_uint32(f"{A}.hyper_connection.count", HC)
  w.add_uint32(f"{A}.hyper_connection.low_rank", RANK)
  w.add_uint32(f"{A}.attention.indexer.head_count", IDXH)
  w.add_uint32(f"{A}.attention.indexer.key_length", IDXD)
  w.add_uint32(f"{A}.attention.indexer.top_k", 2048)
  w.add_array(f"{A}.attention.compress_ratios", [0, 4] + [4] * mtp)
  w.add_array(f"{A}.ple.layers", [0])
  for k, v in (("ngram_size", 3), ("heads_per_ngram", PLE_HPN), ("conv_kernel", 4), ("eos_token_id", 5), ("image_token_id", 7)):
    w.add_uint32(f"{A}.ple.{k}", v)
  w.add_uint32(f"{A}.embedding_length_per_layer_input", PLE_HD)
  for k, v in (("layer_multipliers", [3, 5, 7]), ("head_offsets", [h * PLE_VOCAB for h in range(2 * PLE_HPN)]),
               ("head_vocab_sizes", [PLE_VOCAB] * (2 * PLE_HPN))):
    w.add_key_value(f"{A}.ple.{k}", v, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
  w.add_token_list([f"<t{i}>" for i in range(VOCAB)])
  def t(name:str, *shape:int, q=Q.F32):  # shape in the torch order (out, in); quant blocks along the last axis
    bs, ts = gguf.GGML_QUANT_SIZES[q]
    if q in (Q.F32, Q.F16): w.add_tensor(name, np.zeros(shape, np.float32 if q == Q.F32 else np.float16))
    else: w.add_tensor(name, np.zeros((*shape[:-1], shape[-1] // bs * ts), np.uint8), raw_dtype=q)
  C, conv_ch = HC * DIM, SI + 2 * SG * SS
  for i in range(3 if mtp else 2):
    p = f"blk.{i}"
    for s in ("attn", "ffn"):
      t(f"{p}.hc_{s}_norm.weight", C)
      t(f"{p}.hc_{s}_down_inject.weight", RANK + HC, C, q=Q.Q8_0)
      t(f"{p}.hc_{s}_up.weight", C, RANK, q=Q.Q8_0)
    t(f"{p}.ffn_gate_inp.weight", NE, DIM)
    xq = Q.Q5_K if i == 2 else Q.Q4_K  # the MTP block's experts are Q5_K on the card files
    t(f"{p}.ffn_gate_exps.weight", NE, EFF, DIM, q=xq)
    t(f"{p}.ffn_up_exps.weight", NE, EFF, DIM, q=xq)
    t(f"{p}.ffn_down_exps.weight", NE, DIM, EFF, q=Q.Q5_K if i == 2 else Q.Q6_K)
    t(f"{p}.ffn_gate_inp_shexp.weight", DIM)
    t(f"{p}.ffn_gate_shexp.weight", SFF, DIM, q=Q.Q8_0)
    t(f"{p}.ffn_up_shexp.weight", SFF, DIM, q=Q.Q8_0)
    t(f"{p}.ffn_down_shexp.weight", DIM, SFF, q=Q.Q8_0)
    if i == 0:
      t(f"{p}.attn_qkv_gate.weight", conv_ch + SI, DIM, q=Q.Q8_0)
      t(f"{p}.ssm_conv1d.weight", conv_ch, SK)
      t(f"{p}.ssm_dt.bias", SV)
      t(f"{p}.ssm_a", SV)
      t(f"{p}.ssm_beta_alpha.weight", 2 * SV, DIM, q=Q.Q8_0)
      t(f"{p}.ssm_norm.weight", SI // SV)
      t(f"{p}.ssm_out.weight", DIM, SI, q=Q.Q8_0)
    else:
      t(f"{p}.attn_q.weight", NH * HD * 2, DIM, q=Q.Q8_0)
      t(f"{p}.attn_k.weight", NKV * HD, DIM, q=Q.Q8_0)
      t(f"{p}.attn_v.weight", NKV * HD, DIM, q=Q.Q8_0)
      t(f"{p}.attn_output.weight", DIM, NH * HD, q=Q.Q8_0)
      t(f"{p}.attn_q_norm.weight", HD)
      t(f"{p}.attn_k_norm.weight", HD)
      t(f"{p}.indexer.q_proj.weight", IDXH * IDXD, DIM, q=Q.BF16)
      t(f"{p}.indexer.k_proj.weight", IDXD, DIM, q=Q.BF16)
      t(f"{p}.indexer.q_norm.weight", IDXD)
      t(f"{p}.indexer.k_norm.weight", IDXD)
  if mtp:
    t("blk.2.nextn.eh_proj.weight", DIM, 2 * DIM, q=Q.Q8_0)
    t("blk.2.nextn.enorm.weight", DIM)
    for n in ("hnorm", "hc_head_norm"): t(f"blk.2.nextn.{n}.weight", C)
    t("blk.2.nextn.hc_head_down.weight", RANK, C, q=Q.Q8_0)
    t("blk.2.nextn.hc_head_up.weight", C, RANK, q=Q.Q8_0)
  din = 2 * PLE_HPN * PLE_HD
  t("blk.0.ple_key.weight", C, din, q=Q.BF16)
  t("blk.0.ple_value.weight", DIM, din, q=Q.BF16)
  for n in ("key", "query", "conv"): t(f"blk.0.ple_norm_{n}.weight", C)
  t("blk.0.ple_conv1d.weight", C, 4, q=Q.F16)
  t("per_layer_token_embd.weight", 2 * PLE_HPN * PLE_VOCAB, PLE_HD, q=Q.IQ4_NL)
  t("output_hc_norm.weight", C)
  t("output_hc_down.weight", RANK, C, q=Q.Q8_0)
  t("output_hc_up.weight", C, RANK, q=Q.Q8_0)
  t("token_embd.weight", VOCAB, DIM, q=Q.F16)
  t("output.weight", VOCAB, DIM, q=Q.Q8_0)
  w.write_header_to_file()
  w.write_kv_data_to_file()
  w.write_tensors_to_file()
  w.close()

@contextlib.contextmanager
def nv_gates_open():
  from tinygrad import Context
  with Context(NV_CUSTOM_QUANT=1), mock.patch("tinygrad.llm.model.nv_quant_supported", return_value=True), \
       mock.patch("tinygrad.llm.kernels.nv_quant.nv_quant_supported", return_value=True), \
       mock.patch("tinygrad.llm.kernels.nv_qsa.nv_quant_supported", return_value=True), \
       mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True), \
       mock.patch("tinygrad.llm.model.nv_decode_attention_ok", return_value=True), \
       mock.patch("tinygrad.llm.model.nv_custom_kernels_supported", return_value=True), \
       mock.patch("tinygrad.llm.kernels.nv._decode_lanes", return_value=32), \
       mock.patch("tinygrad.llm.kernels.nv_gdn_prep.lanes_for", return_value=32), \
       mock.patch("tinygrad.llm.kernels.nv_gemm._nv_wmma_ok", return_value=True):  # _decode_lanes / lanes_for: the card forms (else 1 lane)
    yield

def census(path:pathlib.Path, max_context:int=4096, prefill:int=0) -> tuple[dict[str, collections.Counter], list[str]]:
  """kernel name -> count per decode step (prefill: per prefill chunk of that width), and the kernel names in launch order"""
  from tinygrad import Tensor, dtypes
  from tinygrad.llm.model import Transformer
  from tinygrad.uop.ops import Ops
  from tinygrad.llm import gguf as tg_gguf
  orig = tg_gguf._parse_header
  def header(h:Tensor): return orig(Tensor(path)[:h.shape[0]].to("CPU").realize())  # NULL reads back nothing: parse the header on CPU
  with nv_gates_open(), mock.patch.object(tg_gguf, "_parse_header", header):
    model, _ = Transformer.from_gguf(path, max_context)
    toks = list(range(1, 9 + prefill))
    it = model.generate(toks, chunk_size=prefill or None, temperature=0.0)
    for _ in range(1 if prefill else 3): next(it)  # prefill (captured on its first call) + the decode family's eager + capture calls
    jit = model.jit[(True, False, prefill, False)] if prefill else model.jit[(False, False, None, False)]
    calls = []
    for call in jit.captured.linear.src:
      if call.op is not Ops.CALL: continue
      if call.src[0].op is Ops.CUSTOM_FUNCTION and call.src[0].arg == "graph": calls += [c for c in call.src[0].src[0].src if c.op is Ops.CALL]
      else: calls.append(call)
    names = [re.sub(r"\x1b\[[0-9;]*m", "", c.src[0].arg.name if hasattr(c.src[0].arg, "name") else str(c.src[0].op)) for c in calls]
    bufs = [" ".join(f"{b.dtype.name}[{b.max_numel()}]" for b in c.src[1:] if b.dtype not in dtypes.weaks) for c in calls]
  if os.getenv("SEQ"): print("\n".join(f"{i:4d} {n:32s} {b}" for i, (n, b) in enumerate(zip(names, bufs))))
  return {"all": collections.Counter(names)}, names

def draft_census(path:pathlib.Path, max_context:int=4096) -> tuple[list[str], bool]:
  """Q4.6a: the kernels of one MTP draft step (Qwen4MTPHead.draft_step at T=1, scheduled, never run), and whether the MTP block's experts
  were prepared for the NV expert kernels"""
  from tinygrad import Tensor, dtypes, Context
  from tinygrad.llm.model import Transformer
  from tinygrad.uop.ops import Ops, KernelInfo
  from tinygrad.llm import gguf as tg_gguf
  orig = tg_gguf._parse_header
  def header(h:Tensor): return orig(Tensor(path)[:h.shape[0]].to("CPU").realize())
  with nv_gates_open(), mock.patch.object(tg_gguf, "_parse_header", header), Context(MTP=1):
    model, _ = Transformer.from_gguf(path, max_context)
    mh = model.mtp_head
    assert mh is not None
    mh.ready(model, 1)
    dev = model.output.weight.device
    logits, x = mh.draft_step(model, Tensor.empty(1, 1, HC * DIM, device=dev), Tensor([[3]], dtype=dtypes.int32, device=dev), 9)
    lin, _ = logits.linear_with_vars(x)
    names = []
    for call in (u for u in lin.src if u.op is Ops.CALL):
      ast = call.src[0]
      if isinstance(ast.arg, KernelInfo) and ast.arg.opts_to_apply == (): names.append(ast.arg.name)
      else: names.append("generic " + " ".join(f"{b.dtype.name}[{b.max_numel()}]" for b in call.src[1:] if b.dtype not in dtypes.weaks))
    return names, mh.block.ffn_gate_exps.nv_probe is not None

if __name__ == "__main__":
  mtp = bool(int(os.getenv("MTP", "0")))
  default = "qwen4_census_mtp.gguf" if mtp else "qwen4_census_ple.gguf"
  path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(tempfile.gettempdir()) / default
  if not path.exists(): build(path, mtp)
  if mtp:
    dnames, prepared = draft_census(path)
    print(f"{len(dnames)} launches / MTP draft step (experts on the NV kernels: {prepared})")
    for k, v in collections.Counter(dnames).most_common(): print(f"{v:4d}  {k}")
    sys.exit(0)
  prefill = int(os.getenv("PREFILL", "0"))
  cnt, names = census(path, prefill=prefill)
  print(f"{len(names)} launches / {f'prefill chunk of {prefill}' if prefill else 'decode step'}")
  for k, v in cnt["all"].most_common(): print(f"{v:4d}  {k}")
