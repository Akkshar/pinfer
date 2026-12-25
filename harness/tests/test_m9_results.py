"""m9_results.py: refuses bad campaigns, and its gap values are report.py's."""

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m9_results as M  # noqa: E402
import report  # noqa: E402

ROOT = report.ROOT
V1 = ["results-v1a", "results-v1b"]


@pytest.fixture
def block(tmp_path):
    """A copy of a good block, whose runs a test can change."""
    dst = tmp_path / "data" / "raw" / "results-v1b"
    dst.mkdir(parents=True)
    for f in ("manifest.json", "runs.jsonl"):
        shutil.copy(ROOT / "data" / "raw" / "results-v1b" / f, dst / f)

    def change(n, edit):
        rows = [json.loads(x) for x in (dst / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        for r in [r for r in rows if not r.get("warmup")][:n]:
            edit(r)
        (dst / "runs.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        return M.check_campaign(tmp_path, "results-v1b")[0]

    return change


def invalid(reason):
    return lambda r: r["verdict"].update(valid=False, reasons=[reason])


def test_a_good_block_passes(block):
    assert block(0, None) == []


def test_heat_fails_even_once(block):
    assert any("heat" in p for p in block(1, invalid("temp_max:75.4")))


def test_too_many_invalid_runs_fail(block):
    assert block(24, invalid("engine_exit")) == []  # exactly 10 % of 240 is allowed
    assert any("invalid" in p for p in block(25, invalid("engine_exit")))


def test_a_hot_run_counted_as_valid_fails(block):
    assert any("above 75" in p for p in block(1, lambda r: r["thermal"].update(temp_c_max=75.1)))


def test_the_hot_pilot_is_refused():
    assert M.check_campaign(ROOT, "pilot-m9-d2048")[0]


def test_the_values_are_those_of_the_report():
    d = M.load(ROOT, V1)
    f, g = report.facts(d), dict(M.gaps(d))
    assert g["intro and §4: 1.7B Q4_0 pp512, best T"].startswith(f"{f['ratio/qwen3-1.7b-q4_0/pp512/best']:.2f}×")
    assert "no data" not in " ".join(g.values())
    assert len(M.expectations(d)) == 10


def test_an_expectation_can_fail():
    d = M.load(ROOT, V1)
    d.cells[report.PINFER, M.Q4, "tg128", 4]["ts"] = [99.0] * 10
    assert not all(holds for _, holds, _ in M.expectations(d))
