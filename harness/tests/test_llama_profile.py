"""llama_profile.py: samples become ms per token and thread, and a failed or lossy run is refused."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llama_profile as P  # noqa: E402


def run(functions, **more):
    return {"cmd": ["llama-bench", "-t", "3", "-n", "128"], "exit_code": 0, "hz": 500, "samples": sum(functions.values()), "lost": 0, "functions": functions} | more


def test_samples_become_ms_per_token_and_thread():
    # 1920 samples at 500 Hz are 3.84 s of CPU time: 10 ms for each of 128 tokens on each of 3 threads.
    x = P.per_token(run({"dot(int, float*)": 960, "dot(int)": 960, "wait": 192}))
    assert x == {"dot": pytest.approx(10.0), "wait": pytest.approx(1.0)}


@pytest.mark.parametrize("bad", [{"exit_code": 1}, {"lost": 50}, {"samples": 0}])
def test_a_bad_run_is_refused(bad):
    with pytest.raises(ValueError):
        P.per_token(run({"dot": 1920}, **bad))


def test_the_cases_stand_side_by_side(tmp_path):
    for case, n in (("d0", 192), ("d2048", 1920), ("d2048-fa-off", 960)):
        (tmp_path / f"qwen3-0.6b-q8_0-{case}.json").write_text(json.dumps(run({"attn": n, "matmul": 3840})), encoding="utf-8")
    cases = P.read(tmp_path)["qwen3-0.6b-q8_0"]
    assert set(cases) == set(P.CASES)
    lines = P.table(cases, 1)
    assert "| other | 1.0 | 10.0 | 5.0 |" in lines and lines[-1] == "| **all** | 21.0 | 30.0 | 25.0 |"


def test_the_shares_are_of_the_added_time(tmp_path):
    before, after = {"ggml_gemv_q8_0_4x4_q8_0": 1920}, {"ggml_gemv_q8_0_4x4_q8_0": 2112, P.FLASH: 960, "ggml_vec_dot_f16_f32": 480, "ggml_barrier": 192, "x": 96}
    for case, f in (("d0", before), ("d2048", after)):
        (tmp_path / f"m-{case}.json").write_text(json.dumps(run(f)), encoding="utf-8")
    assert P.shares(P.read(tmp_path)["m"]) == {"attention": pytest.approx(75), "waiting": pytest.approx(10), "weights": pytest.approx(10)}
    assert P.facts(tmp_path)["llama_prof/attention/max"] == pytest.approx(75)
