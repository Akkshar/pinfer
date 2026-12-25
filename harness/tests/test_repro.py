"""repro.py: the spec repeats the published campaign, and the comparison is strict."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repro  # noqa: E402

CELLS = json.loads((repro.ROOT / "docs" / "repro-cells.json").read_text(encoding="utf-8"))
CELL = "qwen3-1.7b-q4_0/tg128"


@pytest.mark.parametrize("cell", CELLS)
def test_the_spec_keeps_gates_arguments_and_model(cell):
    p = CELLS[cell]
    old = tomllib.loads((repro.ROOT / "campaigns" / f"{p['campaign']}.toml").read_text(encoding="utf-8"))
    new = tomllib.loads(repro.spec(cell, 10, "x", "/b", "/l", "/m"))
    assert new["gates"] == old["gates"] and new["matrix"]["tests"] == old["matrix"]["tests"]
    assert set(new["matrix"]["threads"]) == {p["pinfer_t"], p["llama_t"]}
    args = {e["name"]: (e["args"], e["pinning"], e.get("env")) for e in old["engine"]}
    assert {e["name"]: (e["args"], e["pinning"], e.get("env")) for e in new["engine"]} == {k: args[k] for k in (p["llama"], "pinfer")}
    assert new["model"][0]["sha256"] in {m["sha256"] for m in old["model"] if m["name"] == cell.split("/")[0]}


@pytest.mark.parametrize("cell", CELLS)
def test_the_published_data_reproduce_themselves(cell):
    ok, text = repro.compare(cell, 10, repro.ROOT / "data" / "raw" / CELLS[cell]["campaign"])
    assert ok, text


def runs(tmp_path, pinfer, llama, valid=True):
    p = CELLS[CELL]
    rows = [
        {"run_id": f"{e}{i}", "engine": e, "model": CELL.split("/")[0], "threads": t, "verdict": {"valid": valid, "reasons": ["temp_max:76.0"]},
         "results": [{"test": "pp512", "avg_ts": 1.0}, {"test": "tg128", "avg_ts": v}]}
        for e, t, vs in (("pinfer", p["pinfer_t"], pinfer), (p["llama"], p["llama_t"], llama)) for i, v in enumerate(vs)
    ]
    (tmp_path / "runs.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return repro.compare(CELL, 3, tmp_path)


def test_verdicts(tmp_path):
    r, hi = CELLS[CELL]["ratio"], CELLS[CELL]["hi"]
    assert runs(tmp_path, [10 * r] * 3, [10.0] * 3)[0]
    ok, text = runs(tmp_path, [10 * hi * 1.05] * 3, [10.0] * 3)
    assert not ok and "do not overlap" in text
    ok, text = runs(tmp_path, [10 * r, 10 * hi * 1.01, 10 * hi * 1.02], [10.0] * 3)
    assert not ok and "overlap" in text and "do not" not in text
    ok, text = runs(tmp_path, [10 * r] * 2, [10.0] * 3)
    assert not ok and "NOT FINISHED" in text
    ok, text = runs(tmp_path, [10 * r] * 3, [10.0] * 3, valid=False)
    assert not ok and "temp_max" in text
