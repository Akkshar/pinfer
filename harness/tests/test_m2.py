"""M2 parity checks on the synthetic GGUF, so CI needs no model files.

* `pinfer inspect --json --arrays` equals `gguf-dump --json --json-array`;
* pinfer-gguf dequantises every tensor bit for bit like the `gguf` package.

The same scripts run on the real Qwen3 files (inspect_diff.py, dequant_check.py)
and tokcheck.py covers the tokenizer; see docs/ and data/raw/m2/.
"""

import shutil

import pytest

import dequant_check
import inspect_diff
from synth import write_synthetic


def test_synthetic_fixture_is_deterministic(tmp_path):
    a = write_synthetic(tmp_path / "a.gguf")
    b = write_synthetic(tmp_path / "b.gguf")
    assert a.read_bytes() == b.read_bytes()


def test_inspect_matches_gguf_dump(tmp_path):
    try:
        pinfer = inspect_diff.find_pinfer(None)
    except FileNotFoundError:
        pytest.skip("pinfer binary not built (cargo build -p pinfer-cli)")
    f = write_synthetic(tmp_path / "synthetic.gguf")
    assert inspect_diff.diff_file(pinfer, f) == []


def test_dequant_is_bit_exact(tmp_path):
    if shutil.which("cargo") is None:
        pytest.skip("cargo not on PATH")
    f = write_synthetic(tmp_path / "synthetic.gguf")
    log: list[str] = []
    assert dequant_check.check_model(f, tmp_path, keep=False, log=log), "\n".join(log)
