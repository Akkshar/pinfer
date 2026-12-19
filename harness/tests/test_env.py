"""W1 smoke tests: the pinned harness environment imports and agrees with
the GGUF block layouts pinfer will implement (PLAN.md §3.3)."""

import gguf
import numpy as np


def test_block_layouts():
    q = gguf.GGMLQuantizationType
    # (elements per block, bytes per block): fp16 scale + 32 x i8 / 32 x u4
    assert gguf.GGML_QUANT_SIZES[q.Q8_0] == (32, 34)
    assert gguf.GGML_QUANT_SIZES[q.Q4_0] == (32, 18)
    assert gguf.GGML_QUANT_SIZES[q.F16] == (1, 2)
    assert gguf.GGML_QUANT_SIZES[q.BF16] == (1, 2)


def test_q8_0_dequant_roundtrip():
    # One Q8_0 block: scale 0.5 (fp16) then int8 values -16..15.
    qs = np.arange(-16, 16, dtype=np.int8)
    block = np.float16(0.5).tobytes() + qs.tobytes()
    raw = np.frombuffer(block, dtype=np.uint8)
    out = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q8_0)
    np.testing.assert_array_equal(out.reshape(-1), qs.astype(np.float32) * 0.5)
