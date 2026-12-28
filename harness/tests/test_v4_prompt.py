"""v4_prompt.py: refuses a day that isn't complete, and calls something a gain only if both days show it."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness" / "analysis"))
import v4_prompt as V  # noqa: E402

MODELS = ("qwen3-0.6b-q4_0", "qwen3-0.6b-q8_0", "qwen3-1.7b-q4_0", "qwen3-1.7b-q8_0")
SPEED = {"llama-default": 50.0, "llama-pthread": 50.5, V.OLD: 80.0, V.NEW: 86.0}


def day(root, n, speed=SPEED, edit=None, complete=True, start_h=None, sha="a"):
    """160 made-up runs, each within 0.4 % of its cell's speed; four threads are 10 % faster than three."""
    t0 = (n * 24 if start_h is None else start_h) * 3_600_000
    runs = [
        {"run_id": f"{e}-{m}-{t}-{i}", "engine": e, "model": m, "quant": m[-4:], "threads": t, "warmup": False, "measure": {"stopped": False, "maxrss_kb": 1},
         "start": {"laptop_utc_ms_est": t0 + i * 60_000}, "thermal": {"temp_c_max": 70.0}, "verdict": {"valid": True, "reasons": [], "flags": []},
         "results": [{"test": "pp512", "avg_ts": speed[e] * (1.1 if t == 4 else 1.0) * (1 + 0.002 * (i - 2))}]}
        for m in MODELS for e in V.ENGINES for t in V.THREADS for i in range(V.N)
    ]
    if edit:
        edit(runs)
    raw = root / f"day{n}"
    raw.mkdir()
    man = {"complete": complete, "sessions": [{"engine_files": {e: {"bin": sha} for e in V.ENGINES}}]}
    (raw / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (raw / "runs.jsonl").write_text("\n".join(map(json.dumps, runs)) + "\n", encoding="utf-8")
    return raw


def test_a_gain_on_both_days(tmp_path):
    x = V.read(day(tmp_path, 1), day(tmp_path, 2))
    assert x["problems"] == [] and set(x["cells"]) == set(MODELS)
    c = x["cells"][MODELS[3]]
    assert c["best"] == {"old": (V.OLD, 4), "new": (V.NEW, 4), "llama": ("llama-pthread", 4)}
    assert c["new_old"]["ratio"] == pytest.approx(86 / 80) and c["new_old"]["words"] == "with fused multiply-add faster"
    assert c["new_llama"]["ratio"] == pytest.approx(86 / 50.5) and c["new_llama"]["words"] == "pinfer faster"
    assert c["new_old"]["lo"] < 86 / 80 < c["new_old"]["hi"]
    text = "\n".join(V.table(x))
    assert text.count("\n") == 13 and "1.075 [" in text


def test_a_gain_on_one_day_only_is_no_gain(tmp_path):
    x = V.read(day(tmp_path, 1), day(tmp_path, 2, SPEED | {V.NEW: 80.0}))
    r = x["cells"][MODELS[0]]["new_old"]
    assert r["ratio"] > 1.03 and r["lo"] > 1 and r["words"] == V.DIFFER


def test_two_days_that_differ_by_more_than_three_percent_are_said_to_differ(tmp_path):
    x = V.read(day(tmp_path, 1), day(tmp_path, 2, SPEED | {V.NEW: 90.0}))
    r = x["cells"][MODELS[0]]["new_old"]
    assert all(d["lo"] > 1.03 for d in r["days"]) and r["words"] == V.DIFFER


def test_two_percent_is_not_a_gain(tmp_path):
    x = V.read(day(tmp_path, 1, SPEED | {V.NEW: 81.6}), day(tmp_path, 2, SPEED | {V.NEW: 81.6}))
    r = x["cells"][MODELS[0]]["new_old"]
    assert r["lo"] > 1 and r["words"] == "parity"


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"complete": False}, "not complete"),
        ({"edit": lambda r: r.pop()}, "4 of 5 valid runs"),
        ({"edit": lambda r: r[0]["verdict"].update(valid=False)}, "4 of 5 valid runs"),
        ({"edit": lambda r: r[0]["thermal"].update(temp_c_max=75.0)}, "75 °C or more"),
        ({"edit": lambda r: r[0]["results"][0].update(test="tg128")}, "not pp512"),
        ({"edit": lambda r: [x.update(engine="other") for x in r[:5]]}, "unexpected engines: other"),
        ({"edit": lambda r: [r.remove(x) for x in list(r) if x["model"] == MODELS[0]]}, "3 of 4 models"),
        ({"start_h": 30}, "h between the days"),
        ({"sha": "b"}, "engine files differ"),
    ],
)
def test_a_bad_day_publishes_nothing(tmp_path, kw, why):
    x = V.read(day(tmp_path, 1), day(tmp_path, 2, **kw))
    assert x["cells"] == {} and any(why in p for p in x["problems"]), x["problems"]
    assert "No number of this campaign may be published" in V.table(x)[0]


def test_a_day_resumed_much_later_is_not_one_day(tmp_path):
    def late(runs):
        for r in runs[-20:]:
            r["start"]["laptop_utc_ms_est"] += 15 * 3_600_000

    x = V.read(day(tmp_path, 1, edit=late), day(tmp_path, 3))
    assert x["cells"] == {} and any("day 1 took 15" in p for p in x["problems"])


def test_a_missing_day_publishes_nothing(tmp_path):
    assert V.read(day(tmp_path, 1), tmp_path / "day2")["problems"] == ["day2: it did not run"]


def test_the_specs_are_what_the_evaluation_expects():
    spec = {n: tomllib.loads((ROOT / "campaigns" / f"{n}.toml").read_text(encoding="utf-8")) for n in ("results-v4p-day1", "results-v4p-day2", "pilot-v4p", "results-v2a")}
    a, b, pilot = spec["results-v4p-day1"], spec["results-v4p-day2"], spec["pilot-v4p"]
    assert tuple(e["name"] for e in a["engine"]) == V.ENGINES and tuple(a["matrix"]["threads"]) == V.THREADS
    assert a["matrix"]["tests"] == [V.TEST] and a["campaign"]["n"] == V.N and {m["name"] for m in a["model"]} == set(MODELS)
    own = ("name", "description", "order_seed")
    assert {k: v for k, v in a["campaign"].items() if k not in own} == {k: v for k, v in b["campaign"].items() if k not in own}
    assert all(a[k] == b[k] for k in a if k != "campaign") and a["campaign"]["order_seed"] != b["campaign"]["order_seed"]
    assert a["gates"] == pilot["gates"] == spec["results-v2a"]["gates"]
    old, new = (next(e for e in a["engine"] if e["name"] == n) for n in (V.OLD, V.NEW))
    assert old["args"] == new["args"] and old["pinning"] == new["pinning"] and old["bin"] != new["bin"]
