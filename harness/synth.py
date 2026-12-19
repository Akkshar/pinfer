"""A small GGUF written by the `gguf` Python package, for tests that must not
need the real models: every scalar metadata type, arrays, unicode strings, and
tensors in each storage type pinfer reads (F32, F16, BF16, Q8_0, Q4_0).

The data is seeded, so the file is the same on every run.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
from gguf import GGMLQuantizationType as Q


def write_synthetic(path: Path, seed: int = 20260101) -> Path:
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "qwen3", use_temp_file=False)
    w.add_name("synthetic edge fixture")
    w.add_uint8("t.u8", 200)
    w.add_int8("t.i8", -100)
    w.add_uint16("t.u16", 65000)
    w.add_int16("t.i16", -30000)
    w.add_uint32("t.u32", 4_000_000_000)
    w.add_int32("t.i32", -2_000_000_000)
    w.add_uint64("t.u64", 2**63 + 5)
    w.add_int64("t.i64", -(2**62))
    w.add_float32("t.f32", 0.1)
    w.add_float64("t.f64", 1 / 3)
    w.add_bool("t.bool_true", True)
    w.add_bool("t.bool_false", False)
    w.add_string("t.str", "héllo ✓ 日本語 🙂")
    w.add_string("t.empty", "")
    w.add_array("t.arr_str", ["a", "", "日本", "🙂", "Ġthe"])
    # add_array() types an array by its first element (any int becomes INT32),
    # so the other element types go through add_key_value with an explicit one.
    Gv = gguf.GGUFValueType
    w.add_array("t.arr_i32", [1, -2, 3])
    w.add_array("t.arr_f32", [0.5, -1.25, 3.0])
    w.add_array("t.arr_bool", [True, False, True])
    w.add_key_value("t.arr_u32", [0, 4_000_000_000], Gv.ARRAY, sub_type=Gv.UINT32)
    w.add_key_value("t.arr_u8", [1, 2, 255], Gv.ARRAY, sub_type=Gv.UINT8)
    w.add_key_value("t.arr_i8", [-128, 0, 127], Gv.ARRAY, sub_type=Gv.INT8)
    w.add_key_value("t.arr_u16", [0, 65535], Gv.ARRAY, sub_type=Gv.UINT16)
    w.add_key_value("t.arr_i16", [-32768, 32767], Gv.ARRAY, sub_type=Gv.INT16)
    w.add_key_value("t.arr_u64", [2**64 - 1, 7], Gv.ARRAY, sub_type=Gv.UINT64)
    w.add_key_value("t.arr_i64", [-(2**63), 2**63 - 1], Gv.ARRAY, sub_type=Gv.INT64)
    w.add_key_value("t.arr_f64", [1 / 3, -2.5], Gv.ARRAY, sub_type=Gv.FLOAT64)
    # (gguf-py refuses to write an empty array; the Rust tests cover that case.)

    # 2-D tensors: rows x cols with cols a multiple of 32 (a block).
    f32 = rng.standard_normal((5, 64)).astype(np.float32)
    w.add_tensor("w.f32", f32)
    w.add_tensor("w.f16", f32.astype(np.float16))
    w.add_tensor("w.bf16", gguf.quantize(f32, Q.BF16), raw_dtype=Q.BF16)
    w.add_tensor("w.q8_0", gguf.quantize(f32, Q.Q8_0), raw_dtype=Q.Q8_0)
    w.add_tensor("w.q4_0", gguf.quantize(f32, Q.Q4_0), raw_dtype=Q.Q4_0)
    # A 3-D F32 tensor and a 1-D norm vector.
    w.add_tensor("w.f32_3d", rng.standard_normal((2, 3, 4)).astype(np.float32))
    w.add_tensor("w.norm", rng.standard_normal(64).astype(np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return path


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic.gguf")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(write_synthetic(out))
