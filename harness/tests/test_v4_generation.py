"""v4_generation.py: all 480 runs or nothing, both parts of a day together, and llama.cpp with and without flash attention."""

import json
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness" / "analysis"))
import v4_generation as G  # noqa: E402
import v4_prompt as V  # noqa: E402

MODELS = ("qwen3-0.6b-q4_0", "qwen3-0.6b-q8_0", "qwen3-1.7b-q4_0", "qwen3-1.7b-q8_0")
OFF = "llama-pthread-fa-off"
SPEED = {"llama-default": 10.0, "llama-pthread": 10.1, OFF: 14.0, V.OLD: 20.0, V.NEW: 20.1}
SHAS = {e: {"bin": e} for e in (*SPEED,)}


def write(raw, d, test, speed=SPEED, edit=None, complete=True, start_h=None, files=SHAS):
    """One part of one made-up day, each run within 0.4 % of its cell's speed; two threads are 10 % slower than one."""
    t0 = (d * 24 if start_h is None else start_h) * 3_600_000 + (test == G.LONG) * 3 * 3_600_000
    runs = [
        {"run_id": f"{e}-{m}-{t}-{i}", "engine": e, "model": m, "quant": m[-4:], "threads": t, "warmup": False, "measure": {"stopped": False, "maxrss_kb": 1},
         "start": {"laptop_utc_ms_est": t0 + i * 60_000}, "thermal": {"temp_c_max": 70.0}, "verdict": {"valid": True, "reasons": [], "flags": []},
         "results": [{"test": test, "avg_ts": speed[e] * (0.9 if t == 2 else 1.0) * (1 + 0.002 * (i - 2)), "raw": {"flash_attn": int(e != OFF)}}]}
        for m in MODELS for e in G.engines(test) for t in G.PARTS[test][1] for i in range(V.N)
    ]
    if edit:
        edit(runs)
    p = G.folders(raw, test)[d - 1]
    p.mkdir(parents=True)
    (p / "manifest.json").write_text(json.dumps({"complete": complete, "sessions": [{"engine_files": {e: files[e] for e in G.engines(test)}}]}), encoding="utf-8")
    (p / "runs.jsonl").write_text("\n".join(map(json.dumps, runs)) + "\n", encoding="utf-8")


def campaign(raw, last=None, v4p=SHAS):
    """Both days, both parts; last changes day 2's long-prompt part."""
    p = raw / "results-v4p-day1"
    p.mkdir()
    (p / "manifest.json").write_text(json.dumps({"sessions": [{"engine_files": v4p}]}), encoding="utf-8")
    for d in (1, 2):
        for test in G.PARTS:
            write(raw, d, test, **((last or {}) if (d, test) == (2, G.LONG) else {}))
    return G.read(raw)


def test_a_complete_campaign(tmp_path):
    x = campaign(tmp_path)
    assert x["problems"] == [] and set(x["cells"]) == {(t, m) for t in G.PARTS for m in MODELS}
    short, long = x["cells"]["tg128", MODELS[3]], x["cells"][G.LONG, MODELS[3]]
    assert short["best"] == {"old": (V.OLD, 1), "new": (V.NEW, 1), "llama": ("llama-pthread", 1)} and "new_llama_off" not in short
    assert long["best"] == {"old": (V.OLD, 3), "new": (V.NEW, 3), "llama": ("llama-pthread", 3), "llama_off": (OFF, 3)}
    assert short["new_old"]["words"] == "parity" and short["new_llama"]["words"] == "pinfer faster"
    assert long["new_llama"]["ratio"] == pytest.approx(20.1 / 10.1) and long["new_llama_off"]["ratio"] == pytest.approx(20.1 / 14)
    assert long["old_llama_off"]["ratio"] == pytest.approx(20 / 14)
    assert len(G.table(x)) == 2 + 4 * 3 + 4 * 5


def test_days_that_differ_make_no_claim(tmp_path):
    x = campaign(tmp_path, {"speed": SPEED | {V.NEW: 22.0}})
    assert x["cells"][G.LONG, MODELS[0]]["new_old"]["words"] == V.DIFFER
    assert x["cells"]["tg128", MODELS[0]]["new_old"]["words"] == "parity"


def late(runs):
    for r in runs[-4:]:
        r["start"]["laptop_utc_ms_est"] += 12 * 3_600_000


@pytest.mark.parametrize(
    ("last", "why"),
    [
        ({"complete": False}, "day 2, tg128@d2048: the campaign is not complete"),
        ({"edit": lambda r: r.pop()}, "4 of 5 valid runs"),
        ({"edit": lambda r: r[0]["thermal"].update(temp_c_max=75.0)}, "75 °C or more"),
        ({"edit": lambda r: r[0]["results"][0].update(test="tg128")}, "not tg128@d2048 at T=3"),
        ({"edit": lambda r: r[0]["results"][0]["raw"].update(flash_attn=0)}, "does not report flash_attn 1"),
        ({"edit": lambda r: [r.append(r[0] | {"run_id": f"x{i}", "verdict": {"valid": False}}) for i in range(9)]}, "9 of 89 attempts invalid"),
        ({"edit": late}, "day 2 took 15"),
        ({"start_h": 23}, "day 2 began 1.1 h before day 1's last run"),
        ({"files": SHAS | {OFF: {"bin": "other"}}}, "engine files differ between the days"),
    ],
)
def test_one_bad_part_publishes_nothing_at_all(tmp_path, last, why):
    x = campaign(tmp_path, last)
    assert x["cells"] == {} and any(why in p for p in x["problems"]), x["problems"]
    assert "No number of this campaign may be published" in G.table(x)[0]


def test_the_days_in_the_wrong_order_publish_nothing(tmp_path):
    assert any("before day 1's last run" in p for p in campaign(tmp_path, {"start_h": -40})["problems"])


def test_day_2_may_follow_directly(tmp_path):
    """Changed on 2026-12-31, during day 1 (METHOD.md §13). Day 1's last run starts at 27.07 h."""
    campaign(tmp_path)
    for test in G.PARTS:
        shutil.rmtree(G.folders(tmp_path, test)[1])
        write(tmp_path, 2, test, start_h=27.1)
    assert G.read(tmp_path)["problems"] == []


def test_another_build_than_v4ps_publishes_nothing(tmp_path):
    x = campaign(tmp_path, v4p=SHAS | {V.NEW: {"bin": "newer"}})
    assert x["cells"] == {} and "campaign v4p" in x["problems"][0]


def test_a_missing_part_publishes_nothing(tmp_path):
    write(tmp_path, 1, "tg128")
    assert "results-v4g-day2-d2048: it did not run" in G.read(tmp_path)["problems"]


def test_the_specs_are_what_the_evaluation_expects():
    def spec(n):
        return tomllib.loads((ROOT / "campaigns" / f"{n}.toml").read_text(encoding="utf-8"))

    v4p, v3e, pilot, own = spec("results-v4p-day1"), spec("results-v3e-fa-d2048"), spec("pilot-v4g"), ("name", "description", "order_seed")
    known = {e["name"]: e for e in (*v3e["engine"], *v4p["engine"])}
    seeds = [pilot["campaign"]["order_seed"]]
    for test, (_, threads, _) in G.PARTS.items():
        a, b = (spec(p.name) for p in G.folders(Path(), test))
        assert {e["name"] for e in a["engine"]} == set(G.engines(test)) and all(e == known[e["name"]] for e in a["engine"])
        assert a["matrix"]["tests"] == [test] and tuple(a["matrix"]["threads"]) == threads and a["campaign"]["n"] == V.N
        assert a["matrix"]["cpusets"] == {str(t): [[3], [2, 3], [1, 2, 3]][t - 1] for t in threads}
        assert a["model"] == v4p["model"] and a["gates"] == v4p["gates"] == pilot["gates"] and a["ceilings"] == v4p["ceilings"]
        assert {k: v for k, v in a["campaign"].items() if k not in own} == {k: v for k, v in b["campaign"].items() if k not in own}
        assert all(a[k] == b[k] for k in a if k != "campaign")
        seeds += [x["campaign"]["order_seed"] for x in (a, b)]
    assert len(set(seeds)) == 5
    assert pilot["matrix"]["tests"] == [G.LONG] and pilot["matrix"]["threads"] == [3] and pilot["campaign"]["n"] == 3
    assert {e["name"] for e in pilot["engine"]} == set(G.PINFER) and {m["name"] for m in pilot["model"]} == set(MODELS[2:])
