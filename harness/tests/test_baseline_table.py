"""baseline_table.py builds the table from raw records only (PLAN.md §4, W2)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import baseline_table as bt  # noqa: E402


def rec(engine, model, t, ts, *, valid=True, warmup=False, stopped=False, run_id=None, rss=500_000):
    return {
        "run_id": run_id or f"{engine}-{model}-t{t}-{ts}",
        "warmup": warmup,
        "engine": engine,
        "model": model,
        "quant": model.rsplit("-", 1)[-1].upper(),
        "threads": t,
        "measure": {"stopped": stopped, "maxrss_kb": rss},
        "verdict": {"valid": valid, "reasons": [] if valid else ["temp"], "flags": []},
        "results": [
            {"test": "pp512", "avg_ts": ts * 10, "samples_ts": [ts * 10], "raw": {}},
            {"test": "tg128", "avg_ts": ts, "samples_ts": [ts], "raw": {}},
        ],
    }


def write_campaign(root: Path, runs, ceil=None, kind="pilot") -> Path:
    raw = root / "data" / "raw" / "camp"
    (raw / "ceilings").mkdir(parents=True)
    manifest = {
        "campaign": "camp",
        "kind": kind,
        "spec_git": None,
        "spec_dirty": True,
        "sessions": [{"kernel": "6.12.105-rt-v2+"}],
        "valid_runs": sum(1 for r in runs if r["verdict"]["valid"] and not r["warmup"]),
        "planned_runs": 8,
    }
    (raw / "manifest.json").write_text(json.dumps(manifest))
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs) + '{"truncated":')
    if ceil:
        (raw / "ceilings" / "s01-start-membw.jsonl").write_text("".join(json.dumps(c) + "\n" for c in ceil))
    return raw


M = "qwen3-0.6b-q4_0"


@pytest.fixture
def runs():
    r = []
    for ts in (10.0, 11.0, 12.0, 13.0):
        r.append(rec("llama-default", M, 2, ts))
        r.append(rec("llama-pthread", M, 2, ts + 14))
    r.append(rec("llama-default", M, 2, 99.0, warmup=True, run_id="s01-warmup1"))
    r.append(rec("llama-default", M, 2, 1.0, valid=False, run_id="bad"))
    r.append(rec("llama-pthread", M, 2, 1.0, stopped=True, valid=False, run_id="stopped"))
    # Duplicate valid record of an id already counted: ignored.
    r.append(rec("llama-default", M, 2, 10.0))
    return r


def test_cells_skip_warmup_invalid_stopped_and_duplicates(runs):
    cs = bt.cells(runs)
    d = cs[("llama-default", M, "tg128", 2)]
    assert d["ts"] == [10.0, 11.0, 12.0, 13.0]
    assert (d["attempts"], d["invalid"]) == (5, 1)
    p = cs[("llama-pthread", M, "tg128", 2)]
    assert (p["attempts"], p["invalid"]) == (4, 0)
    assert cs[("llama-default", M, "pp512", 2)]["ts"] == [100.0, 110.0, 120.0, 130.0]


def test_rows_median_iqr_ratio_ci(runs):
    rows = bt.table_rows({"campaign": "camp", "kind": "pilot"}, runs)
    tg = {r["engine"]: r for r in rows if r["test"] == "tg128"}
    d, p = tg["llama-default"], tg["llama-pthread"]
    assert d["median_ts"] == pytest.approx(11.5)
    assert (d["q1_ts"], d["q3_ts"]) == pytest.approx((10.75, 12.25))
    assert d["best_engine"] == p["best_engine"] == "llama-pthread"
    assert d["ratio"] == pytest.approx(11.5 / 25.5)
    assert d["ratio_ci_lo"] <= d["ratio"] <= d["ratio_ci_hi"]
    # Disjoint samples: every resampled ratio is below 1.
    assert d["ratio_ci_hi"] < 1.0
    assert d["ratio_words"] == "llama-default slower"
    # pp rows come before tg rows.
    assert [r["test"] for r in rows][:2] == ["pp512", "pp512"]


def test_bootstrap_is_deterministic(runs):
    a = bt.table_rows({}, runs)
    b = bt.table_rows({}, runs)
    assert [r.get("ratio_ci_lo") for r in a] == [r.get("ratio_ci_lo") for r in b]


def test_build_writes_csv_and_md_with_pilot_banner_and_done_checks(tmp_path, runs):
    ceil = [
        {"tool": "membw", "kernel": "read", "threads": 1, "size_bytes": 512 << 20, "gbps_median": 13.6},
        {"tool": "membw", "kernel": "read", "threads": 1, "size_bytes": 32 << 10, "gbps_median": 70.0},
        {"tool": "peakops", "kernel": "sdot", "threads": 1, "gops_median": 153.4, "gops_per_core_median": 153.4,
         "pct_of_paper_peak": 99.9, "ops_per_cycle_per_core": 64.0, "unit": "GOP/s"},
    ]
    raw = write_campaign(tmp_path, runs, ceil)
    csv_path, md_path = bt.build(raw, tmp_path / "out")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 4
    assert {r["engine"] for r in rows} == {"llama-default", "llama-pthread"}
    md = md_path.read_text(encoding="utf-8")
    assert "PILOT, not the baseline" in md
    assert "membw read T=1 512 MiB: 13.60 GB/s" in md and "PASS" in md
    assert "peakops sdot T=1: 153.4 GOP/s per core" in md
    assert "not checked: no end-of-session ceilings" in md
    # Best tg for 0.6B Q4_0 is pthread at 25.5 tok/s: within ±25 % of 32.3 (24.2-40.4).
    assert "25.5 tok/s vs ~32.3 ±25% (sanity, METHOD.md §5) → PASS" in md
    assert "| tg128 | 2 | 11.50 [10.75–12.25] (4) | 25.50 [24.75–26.25] (4) | llama-pthread |" in md


def test_baseline_kind_has_no_banner_and_main_default_out(tmp_path, runs):
    raw = write_campaign(tmp_path, runs, kind="baseline")
    assert bt.main([str(raw)]) == 0
    md = (tmp_path / "data" / "derived" / "camp" / "baseline.md").read_text(encoding="utf-8")
    assert "PILOT" not in md
    assert "membw read T=1 (>= 256 MiB): no data" in md


def test_single_engine_has_no_ratio():
    rows = bt.table_rows({}, [rec("llama-pthread", M, 4, x) for x in (10.0, 11.0, 12.0)])
    assert all("ratio" not in r for r in rows)
    assert rows[1]["median_ts"] == pytest.approx(11.0)
    assert np.isclose(rows[0]["median_ts"], 110.0)


def test_claim_words():
    assert bt.claim_words(1.10, 1.05, 1.15, "a") == "a faster"
    assert bt.claim_words(0.90, 0.85, 0.95, "a") == "a slower"
    assert bt.claim_words(1.01, 0.98, 1.02, "a") == "parity"
    # CI excludes 1 but the difference is under 3 %.
    assert bt.claim_words(1.02, 1.01, 1.04, "a") == "no detectable difference"
    assert bt.claim_words(1.05, 0.95, 1.15, "a") == "no detectable difference"


def test_ceiling_drift_flags_over_3_percent():
    def m(f, v, size=512 << 20):
        return {"_file": f, "tool": "membw", "kernel": "read", "threads": 1, "size_bytes": size, "gbps_median": v}

    ceil = [m("s01-start-membw.jsonl", 13.8), m("s01-end-membw.jsonl", 13.0),
            m("s01-start-membw.jsonl", 70.0, 32 << 10), m("s01-end-membw.jsonl", 70.5, 32 << 10),
            m("s02-start-membw.jsonl", 13.8)]
    out = bt.ceiling_drift(ceil)
    assert out == ["s01 membw read T=1 512 MiB: 13.80 → 13.00 (-5.8%)"]


def test_tg_anchor_reads_method_md(tmp_path):
    assert bt.tg_anchor() == (32.3, 0.25)
    doc = tmp_path / "METHOD.md"
    doc.write_text("- Qwen3-0.6B Q4_0 tg128, best cell: within ±10 % of 40 tok/s.\n", encoding="utf-8")
    assert bt.tg_anchor(doc) == (40.0, 0.10)
    doc.write_text("nothing here\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bt.tg_anchor(doc)
