"""m5_table.py: the interim decode done test from raw records only (PLAN.md §6, W7)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m5_table as m5  # noqa: E402


def run(engine, t, ts, i):
    return {
        "run_id": f"{engine}-t{t}-{i}",
        "warmup": False,
        "engine": engine,
        "model": m5.MODEL,
        "quant": "Q8_0",
        "threads": t,
        "measure": {"stopped": False, "maxrss_kb": 1},
        "verdict": {"valid": True, "reasons": [], "flags": []},
        "results": [{"test": m5.TEST, "avg_ts": ts, "samples_ts": [ts], "raw": {}}],
    }


def campaign(root: Path, speeds: dict) -> Path:
    raw = root / "data" / "raw" / "m5"
    (raw / "ceilings").mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"campaign": "m5", "kind": "results"}))
    runs = [run(e, t, ts + 0.01 * i, i) for (e, t), ts in speeds.items() for i in range(5)]
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    ceil = [
        {"tool": "membw", "kernel": "read", "threads": t, "size_bytes": 512 << 20, "gbps_median": g}
        for t, g in ((1, 13.75), (2, 12.5))
    ]
    (raw / "ceilings" / "s01-start-membw.jsonl").write_text("".join(json.dumps(c) + "\n" for c in ceil))
    return raw


def test_done_test_passes_and_reports_best_over_best(tmp_path):
    raw = campaign(
        tmp_path,
        {
            ("llama-default", 1): 6.9,
            ("llama-default", 2): 7.0,
            ("llama-pthread", 1): 6.9,
            ("llama-pthread", 2): 7.02,
            ("pinfer-musl", 1): 6.9,
            ("pinfer-musl", 2): 6.3,
            ("pinfer-gnu", 1): 6.95,
            ("pinfer-gnu", 2): 6.2,
        },
    )
    gemv = tmp_path / "k.log"
    gemv.write_text('noise\n{"tool":"pinfer gemv","n_threads":1,"avg_gb_s":13.3}\n{"tool":"pinfer gemv","n_threads":2,"avg_gb_s":12.7}\n')
    out = tmp_path / "out"
    assert m5.main([str(raw), "--kernels", str(gemv), "--out", str(out)]) == 0
    md = (out / "m5-decode.md").read_text()
    assert "pinfer-musl T=1" in md and "llama-pthread T=2" in md
    assert "**PASS**" in md
    assert "13.30 | 97 %" in md  # GEMV against membw read at T=1
    assert (out / "m5-decode.csv").read_text().startswith("engine,threads,")
    dt = m5.done_test(m5.cells(m5.load(raw)[1]))
    assert abs(dt["ratio"] - 6.92 / 7.04) < 1e-9  # medians: i = 0..4 adds 0.02 at the middle


def test_done_test_fails_below_target(tmp_path):
    raw = campaign(tmp_path, {("llama-default", 1): 7.0, ("llama-pthread", 1): 7.0, ("pinfer-musl", 1): 4.0})
    assert m5.main([str(raw), "--out", str(tmp_path / "out")]) == 1
    assert "**FAIL**" in (tmp_path / "out" / "m5-decode.md").read_text()
