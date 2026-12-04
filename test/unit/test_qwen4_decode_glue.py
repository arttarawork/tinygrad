"""Q4.4c: the qwen4exp decode-step glue on the NV paths -- (1) Linear.set_quantized's row ranges (the merged attn_qkv_gate split into
attn_qkv/attn_gate keeps packed views of its own rows), (2) HCGatedDeltaNetBlock's decode step through nv.gdn_decode (sigmoid output gate,
CPU form) against the generic graph. CPU only: the NV gates are mocked open, nothing touches a device."""
import unittest
from unittest import mock
import numpy as np
from tinygrad import Tensor, nn, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kernels.amd import Linear, Q4_K
from tinygrad.llm.model import TransformerConfig, SSMConfig, HCGatedDeltaNetBlock

Q8_0 = 8

def _raw(rng:np.random.Generator, rows:int, in_features:int, ggml_type:int) -> Tensor:
  """random packed blocks with finite fp16 scales, as a realized byte buffer at a 4-byte offset (like gguf.py's staged batches)"""
  block_bytes, elems = {Q8_0: (34, 32), Q4_K: (144, 256)}[ggml_type]
  b = rng.integers(0, 256, (rows * in_features // elems, block_bytes), dtype=np.uint8)
  b[:, 0:2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
  if ggml_type == Q4_K: b[:, 2:4] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
  return Tensor(np.pad(b.reshape(-1), (4, 0))).contiguous().realize()[4:]

class TestRowSlicedQuant(unittest.TestCase):
  def test_views_cover_their_rows(self):
    rng = np.random.default_rng(0)
    for ggml_type, in_features in ((Q8_0, 64), (Q4_K, 256)):
      R, r0, r1 = 12, 4, 10
      decoded = ggml_data_to_tensor(_raw(rng, R, in_features, ggml_type), R * in_features, ggml_type).reshape(R, in_features)
      lin = Linear(in_features, r1 - r0, bias=False)
      nn.state.load_state_dict(lin, {"weight": decoded[r0:r1]}, verbose=False, realize=False)
      u = lin.weight.uop
      lin.set_quantized(Tensor(u.src[0]), rows=(u.marg[0][0], u.marg[0][0] + u.marg[0][1]))
      with self.subTest(ggml_type=ggml_type):
        self.assertEqual(lin.ggml_type, ggml_type)
        packed = lin.packed_bytes if lin.packed_bytes is not None else lin.weight
        self.assertEqual(packed.dtype, dtypes.uint8)
        got = ggml_data_to_tensor(packed, (r1 - r0) * in_features, ggml_type).reshape(r1 - r0, in_features).numpy()
        want = decoded.numpy()[r0:r1]
        np.testing.assert_array_equal(got, want)
        x = Tensor(rng.standard_normal((1, 1, in_features)).astype(np.float32))
        np.testing.assert_allclose(lin(x).numpy()[0, 0], want @ x.numpy()[0, 0], rtol=1e-4, atol=1e-4)

  def test_unaligned_row_start_stays_generic(self):
    rng = np.random.default_rng(1)
    decoded = ggml_data_to_tensor(_raw(rng, 4, 32, Q8_0), 4 * 32, Q8_0).reshape(4, 32)  # 34-byte rows: row 1 starts at byte 34
    lin = Linear(32, 2, bias=False)
    lin.set_quantized(decoded, rows=(1, 3))
    self.assertIsNone(lin.ggml_type)

def _gdn_block(seed:int) -> HCGatedDeltaNetBlock:
  ssm = SSMConfig(conv_kernel=4, state_size=32, group_count=2, time_step_rank=4, inner_size=32*4)
  config = TransformerConfig(num_blocks=1, dim=64, hidden_dim=64, n_heads=1, n_kv_heads=1, norm_eps=1e-6, vocab_size=32, head_dim=64,
                             rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=64, ssm_layers=(True,), ssm=ssm, hc=4, hc_rank=8,
                             gdn_sigmoid_gate=True)
  block = HCGatedDeltaNetBlock(config, ssm)
  Tensor.manual_seed(seed)
  params = nn.state.get_parameters(block)
  for p in params: p.replace(Tensor.randn(*p.shape) * 0.3)
  Tensor.realize(*params)
  return block

class TestHCGDNDecode(unittest.TestCase):
  def test_nv_decode_matches_generic(self):
    """decode steps from position 0 through gdn_decode's CPU form (sigmoid gate) == the generic graph (sigmoid(z) in model.py)"""
    xs = [Tensor(np.random.default_rng(i).standard_normal((1, 1, 256)).astype(np.float32)).realize() for i in range(4)]
    generic = _gdn_block(0)
    want = [generic(x, i).numpy() for i, x in enumerate(xs)]
    fused = _gdn_block(0)
    with mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True):
      fused.prepare_nv_decode()
      self.assertIsNotNone(fused.nv_decode_weights)
      got = [fused(x, i).numpy() for i, x in enumerate(xs)]
    for i, (g, w) in enumerate(zip(got, want)):
      np.testing.assert_allclose(g, w, rtol=2e-2, atol=2e-2, err_msg=f"step {i}")

  def test_silu_gate_differs(self):
    # the flag reaches the kernel: with silu the same steps give different outputs
    from tinygrad.llm.kernels import nv
    xs = [Tensor(np.random.default_rng(i).standard_normal((1, 1, 256)).astype(np.float32)).realize() for i in range(2)]
    generic = _gdn_block(0)
    want = [generic(x, i).numpy() for i, x in enumerate(xs)]
    fused = _gdn_block(0)
    orig = nv.gdn_decode
    with mock.patch("tinygrad.llm.model.nv_decode_kernel_supported", return_value=True), \
         mock.patch("tinygrad.llm.model.nv_gdn_decode", lambda *a, **kw: orig(*a, **{**kw, "sigmoid_gate": False})):
      fused.prepare_nv_decode()
      got = [fused(x, i).numpy() for i, x in enumerate(xs)]
    self.assertGreater(np.abs(got[1] - want[1]).max(), 1e-2)

if __name__ == "__main__":
  unittest.main()
