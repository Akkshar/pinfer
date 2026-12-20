"""M4 harness tests: the sampler reference fixture is reproducible."""

import json
from pathlib import Path

import sampling_ref

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "crates/pinfer-sample/tests/data/sampling_cases.json"


def test_sampling_fixture_is_regenerated_exactly(tmp_path):
    out = tmp_path / "cases.json"
    assert sampling_ref.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(FIXTURE.read_text())


def test_rng_first_outputs_are_stable():
    r = sampling_ref.Rng(0)
    assert [r.next_u64() for _ in range(2)] == [11091344671253066420, 13793997310169335082]
