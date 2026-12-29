"""The verdicts of analysis/llama_newest.py on invented runs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
import llama_newest as W  # noqa: E402

USUAL = {("unchanged", 3): (59.0, 90.0), ("unchanged", 4): (42.0, 220.0), ("4", 3): (59.0, 90.0), ("4", 4): (42.0, 220.0),
         ("16", 3): (62.0, 23.0), ("16", 4): (79.0, 23.0)}  # tok/s, L3 refills in GB


def campaign(raw, edit=None, drop=0, says=None):
    (raw / "logs").mkdir()
    rows = [{"index": None}]
    for (v, t), (ts, l3) in (USUAL | (edit or {})).items():
        said = (says or {}).get(v, "" if v == "unchanged" else f"pieces per thread: {v}\n")
        for i in range(W.N):
            rid = f"{v}-{t}-{i}"
            (raw / "logs" / f"{rid}.err").write_text(said, encoding="utf-8")
            rows.append({"index": len(rows), "run_id": rid, "engine": f"llama-newest-{v}", "model": W.MODEL, "threads": t, "verdict": {"valid": True},
                         "logs": {"stderr": f"logs/{rid}.err"}, "results": [{"avg_ts": ts + i / 10}],
                         "measure": {"pmu": {"l3d_cache_refill": {"value": l3 * 1e9 / 64}}}})
    (raw / "runs.jsonl").write_text("\n".join(map(json.dumps, rows[:len(rows) - drop])), encoding="utf-8")
    return raw


@pytest.mark.parametrize("edit, fails", [
    ({}, []),
    ({("unchanged", 4): (76.0, 40.0), ("4", 4): (76.0, 40.0)}, [1, 4]),
    ({("4", 4): (46.0, 220.0)}, [2]),
    ({("16", 4): (61.0, 23.0)}, [3]),
    ({("16", 4): (79.0, 150.0)}, [4]),
])
def test_each_prediction_can_fail(tmp_path, edit, fails):
    got = W.judge(W.read(campaign(tmp_path, edit)))
    assert [int(k[0]) for k, (ok, _) in got.items() if not ok] == fails


@pytest.mark.parametrize("says", [{"unchanged": "pieces per thread: 4\n"}, {"16": "pieces per thread: 4\n"}, {"4": ""}])
def test_the_wrong_variant_is_refused(tmp_path, says):
    with pytest.raises(ValueError, match="not the variant"):
        W.read(campaign(tmp_path, says=says))


def test_missing_runs_are_refused(tmp_path):
    with pytest.raises(ValueError, match="cells without 3 valid runs"):
        W.read(campaign(tmp_path, drop=1))
