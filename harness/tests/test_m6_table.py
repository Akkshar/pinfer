"""m6_table.py q8: the Q8_0 no-regression check compares each build with its M5 counterpart at the same T."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m6_table as m6  # noqa: E402

MODEL = "qwen3-1.7b-q8_0"


def run(engine, t, ts, i):
    return {
        "run_id": f"{engine}-t{t}-{i}",
        "warmup": False,
        "engine": engine,
        "model": MODEL,
        "quant": "Q8_0",
        "threads": t,
        "measure": {"stopped": False, "maxrss_kb": 1},
        "verdict": {"valid": True, "reasons": [], "flags": []},
        "results": [{"test": m6.TEST, "avg_ts": ts, "samples_ts": [ts], "raw": {}}],
    }


def campaign(root: Path, name: str, speeds: dict) -> Path:
    raw = root / "data" / "raw" / name
    (raw / "ceilings").mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"campaign": name, "kind": "results"}))
    runs = [run(e, t, ts + 0.005 * (i - 2), i) for (e, t), ts in speeds.items() for i in range(5)]
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return raw


def check(tmp_path, m6_ts, capsys, **kw):
    m5 = campaign(tmp_path, "m5", {("pinfer-musl", 1): 6.915, ("pinfer-gnu", 1): 6.955, ("pinfer-musl", 2): 6.29})
    new = campaign(tmp_path, "m6", {("pinfer-q8", 1): m6_ts, ("pinfer-q8", 2): 6.29})
    args = ["q8", str(new), "--model", MODEL, "--pinfer", "pinfer-q8", "--m5-raw", str(m5), "--out", str(tmp_path / "out")]
    code = m6.main(args + [f"--{k.replace('_', '-')}={v}" for k, v in kw.items()])
    return code, capsys.readouterr().out


def test_a_musl_build_equal_to_m5_musl_passes_although_below_the_gnu_figure(tmp_path, capsys):
    code, out = check(tmp_path, 6.915, capsys)  # below the brief's 6.96, equal to M5's musl
    assert code == 0
    assert "**PASS**" in out and "FAIL" not in out
    assert "against M5 `pinfer-musl` 6.915" in out
    assert "`pinfer-gnu` 6.955 tok/s" in out and "no other pairing gives a verdict" in out


def test_a_real_drop_against_the_same_build_fails(tmp_path, capsys):
    code, out = check(tmp_path, 6.3, capsys)  # about 9 % below M5's musl at T=1
    assert code == 1
    assert "**FAIL**" in out and "pinfer-q8 slower" in out


def test_the_counterpart_can_be_chosen(tmp_path, capsys):
    code, out = check(tmp_path, 6.955, capsys, m5_engine="pinfer-gnu")
    assert code == 0
    assert "against M5 `pinfer-gnu` 6.955" in out
