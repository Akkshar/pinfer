"""The verdicts of analysis/llama_pieces.py on invented runs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
import llama_pieces as P  # noqa: E402

FAST3, SLOW4, FAST4 = (58.0, 90.0), (40.0, 220.0), (77.0, 60.0)  # tok/s, L3 refills in GB


def campaign(raw, edit=None, drop=0, says=None):
    speed = {(P.Q8, p, 3): FAST3 for p in P.PIECES} | {(P.Q8, 4, 4): SLOW4, (P.Q8, 8, 4): FAST4, (P.Q8, 16, 4): FAST4}
    speed |= {(P.Q4, p, t): (73.0 if t == 3 else 92.0, 17.0) for p in P.PIECES for t in P.THREADS} | (edit or {})
    (raw / "logs").mkdir()
    rows = [{"index": None}]
    for (m, p, t), (ts, l3) in speed.items():
        for i in range(P.N):
            rid = f"{m}-{p}-{t}-{i}"
            (raw / "logs" / f"{rid}.err").write_text(f"pieces per thread: {says or p}\n", encoding="utf-8")
            pmu = {"inst_retired": 2e11, "cpu_cycles": 1e11, "l2d_cache_refill": 1e9, "l3d_cache_refill": l3 * 1e9 / 64}
            rows.append({"index": len(rows), "run_id": rid, "engine": f"llama-pieces-{p}", "model": m, "threads": t, "verdict": {"valid": True},
                         "logs": {"stderr": f"logs/{rid}.err"}, "results": [{"avg_ts": ts + i / 10}],
                         "measure": {"pmu": {k: {"value": v} for k, v in pmu.items()}}})
    (raw / "runs.jsonl").write_text("\n".join(map(json.dumps, rows[:len(rows) - drop])), encoding="utf-8")
    return raw


@pytest.mark.parametrize(("edit", "said"), [
    ({}, "the explanation is supported"),
    ({(P.Q8, 4, 4): (60.0, 90.0)}, "no conclusion"),
    ({(P.Q8, 16, 4): SLOW4}, "the explanation is wrong"),
    ({(P.Q8, 16, 4): (77.0, 200.0)}, "not every prediction holds"),
    ({(P.Q4, 16, 4): (110.0, 17.0)}, "not every prediction holds"),
])
def test_verdicts(tmp_path, edit, said):
    assert said in P.judge(P.read(campaign(tmp_path, edit)))[1]


def test_a_missing_run_or_a_lost_setting_gives_no_verdict(tmp_path):
    with pytest.raises(ValueError, match="without 3 valid runs"):
        P.read(campaign(tmp_path, drop=1))
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError, match="did not reach"):
        P.read(campaign(tmp_path / "x", says=5))


def test_the_document_shows_what_the_data_says(capsys, monkeypatch):
    root = Path(__file__).parents[2]
    monkeypatch.setattr(sys, "argv", ["llama_pieces.py", str(root / "data/raw/explore-llama-pieces")])
    P.main()
    lines = [s for s in capsys.readouterr().out.splitlines() if s]
    assert lines[-1] == "the explanation is supported"
    doc = (root / "docs/llama-four-threads.md").read_text(encoding="utf-8").splitlines()
    assert [s for s in lines[:-1] if s not in doc] == []


def test_no_facts_for_the_texts_unless_the_explanation_is_supported(tmp_path):
    (tmp_path / "good").mkdir()
    (tmp_path / "bad").mkdir()
    assert P.facts(campaign(tmp_path / "good"))[f"pieces_tok_s/{P.Q8}/4/T4"] == pytest.approx(40.1)
    with pytest.raises(ValueError, match="explanation is wrong"):
        P.facts(campaign(tmp_path / "bad", {(P.Q8, 16, 4): SLOW4}))
