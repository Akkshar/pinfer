"""m7_table.py: the prefill done test at T = 4 and best T, and the decode no-regression check against M6."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m7_table as m7  # noqa: E402


def run(engine, model, test, t, ts, i):
    return {
        "run_id": f"{engine}-{model}-t{t}-{i}", "warmup": False, "engine": engine, "model": model,
        "quant": model.split("-")[-1].upper(), "threads": t,
        "measure": {"stopped": False, "maxrss_kb": 1}, "verdict": {"valid": True, "reasons": [], "flags": []},
        "results": [{"test": test, "avg_ts": ts, "samples_ts": [ts], "raw": {}}],
    }


def campaign(root: Path, name: str, model: str, test: str, speeds: dict) -> Path:
    raw = root / name
    (raw / "ceilings").mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"campaign": name, "kind": "results"}))
    runs = [run(e, model, test, t, ts * (1 + 0.002 * (i - 2)), i) for (e, t), ts in speeds.items() for i in range(5)]
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return raw


Q8 = "qwen3-1.7b-q8_0"


def prefill(tmp_path, capsys, pinfer4):
    # llama.cpp's Q8_0 anomaly: T=4 below T=3; the done test takes the faster build at T=4.
    raw = campaign(tmp_path, "m7-prefill", Q8, "pp512", {
        ("llama-default", 3): 59.6, ("llama-default", 4): 42.3, ("llama-pthread", 3): 59.0, ("llama-pthread", 4): 42.5,
        ("pinfer", 3): 30.0, ("pinfer", 4): pinfer4})
    code = m7.main(["prefill", str(raw), "--model", Q8, "--out", str(tmp_path / "out")])
    return code, capsys.readouterr().out


def test_prefill_passes_at_t4_against_the_faster_build(tmp_path, capsys):
    code, out = prefill(tmp_path, capsys, 30.0)
    assert code == 0
    assert "over llama-pthread T=4 42.50" in out and "**PASS**" in out
    # best T: pinfer 30.0 (T=3 or 4) over llama-default T=3 59.6 = 0.503, reported, not the gate
    assert "over llama-default T=3 59.60: ratio 0.503" in out and "(< 0.6)" in out


def test_prefill_fails_below_the_target(tmp_path, capsys):
    code, out = prefill(tmp_path, capsys, 25.0)
    assert code == 1 and "**FAIL**" in out


def decode(tmp_path, capsys, m7_ts):
    m6 = campaign(tmp_path, "m6-decode", "qwen3-1.7b-q4_0", "tg128", {("pinfer", 1): 10.76, ("pinfer", 2): 11.66})
    new = campaign(tmp_path, "m7-decode", "qwen3-1.7b-q4_0", "tg128", {("pinfer", 1): m7_ts, ("pinfer", 2): 11.66})
    code = m7.main(["decode", str(new), "--model", "qwen3-1.7b-q4_0", "--m6-raw", str(m6), "--m6-engine", "pinfer",
                    "--out", str(tmp_path / "out")])
    return code, capsys.readouterr().out


def test_decode_equal_to_m6_is_no_regression(tmp_path, capsys):
    code, out = decode(tmp_path, capsys, 10.76)
    assert code == 0 and "REGRESSION" not in out


def test_decode_five_percent_down_is_a_regression(tmp_path, capsys):
    code, out = decode(tmp_path, capsys, 10.76 * 0.95)
    assert code == 1 and "| 1 |" in out and "REGRESSION" in out


def test_decode_two_percent_down_is_not_a_regression(tmp_path, capsys):
    code, out = decode(tmp_path, capsys, 10.76 * 0.98)
    assert code == 0
