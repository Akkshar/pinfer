"""The per-op table names a bound only for the ops its two ceilings apply to."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
from m6_roofline import report  # noqa: E402


def test_only_matrix_products_get_a_share_of_sdot_and_a_bound():
    def op(name, gbytes, gops):
        return {"name": name, "ticks": 100, "bytes": gbytes * 1e9, "ops": gops * 1e9, "layer_ticks": [50, 50, 0]}

    rec = {
        "hz": 100, "tokens": 1, "wall_ticks": 500, "n_threads": 1, "test": "tg128", "fuse": "all",
        "ops": [op("proj_o", 9, 10), op("proj_down", 1, 90), op("head", 1, 1), op("attention", 0, 30), op("residual_ffn", 15, 1)],
    }  # fmt: skip
    rows = {}
    for line in report(rec, {1: 10.0}, 100.0)[0]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 9:
            rows[cells[0]] = (cells[5], cells[7], cells[8])
    assert rows["proj_o"] == ("90", "10", "memory")
    assert rows["proj_down"] == ("10", "90", "compute")
    assert rows["head"] == ("10", "1", "overhead")
    # f32 work, and data in the caches: more than DRAM can give, but no bound.
    assert rows["attention"] == ("0", "–", "–")
    assert rows["residual_ffn"] == ("150", "–", "–")
