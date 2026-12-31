"""v4_main.py: once campaign v4g is valid the README's table shows the engine on main only; tried on made-up runs."""

import json
import re
import shutil
from datetime import timedelta

import claims
import pytest
import report as R
import test_v4_generation as T
import test_v4_report as P
import v4_main as M
import v4_report as W

G, V = T.G, T.V
Q8 = "qwen3-1.7b-q8_0"
SHAS = {e: {"bin": "a"} for e in T.SPEED}  # as test_v4_prompt.day() names them


def made_up(root, ceilings=False, **last):
    """Both campaigns; `last` changes day 2's long prompt."""
    v4p = P.campaign(root)
    raw, log = root / "data" / "raw", ""
    for d in (1, 2):
        for test in G.PARTS:
            T.write(raw, d, test, **({"files": SHAS} | (last if (d, test) == (2, G.LONG) else {})))
            f = G.folders(raw, test)[d - 1]
            man = json.loads((f / "manifest.json").read_text(encoding="utf-8"))
            man["sessions"][0]["boot_id"] = "one"
            (f / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            log += P.CHAIN.format(f.name, d, 6000)
    if ceilings:
        for f in raw.glob("results-*"):
            shutil.copytree(R.ROOT / "data" / "raw" / "results-v4p-day1" / "ceilings", f / "ceilings")
    (root / M.LOG).parent.mkdir()
    (root / M.LOG).write_text(log, encoding="utf-8")
    return v4p, M.read(root, v4p)


def pages(v4p, x):
    return "\n".join(M.readme_table(x, v4p, R.name)), "\n".join(M.section(x, R.MODELS, R.name))


def test_the_table_shows_one_engine_and_both_leads_after_the_long_prompt(tmp_path):
    v4p, x = made_up(tmp_path)
    readme, results = pages(v4p, x)
    rows = [r for r in readme.splitlines() if r.startswith("| Qwen3")]
    assert len(rows) == 4 * (1 + 1 + 2) and [r.split(" | ")[2] for r in rows[:4]] == ["pp512", "tg128", G.LONG, G.LONG]
    assert f"| Qwen3-1.7B | Q8_0 | {G.LONG} | 20.10 / 20.10 (3) | 10.10 / 10.10 (pthread, 3, flash attention on) | 1.990 " in readme
    assert f"| Qwen3-1.7B | Q8_0 | {G.LONG} | 20.10 / 20.10 (3) | 14.00 / 14.00 (pthread, 3, flash attention off) | 1.436 " in readme
    assert "| Qwen3-1.7B | Q8_0 | pp512 | 94.60 / 94.60 (4) | 55.55 / 55.55 (pthread, 4) | 1.703 " in readme
    for r in rows:  # the claim is the smaller lead
        assert ("not the claim" in r) == ("attention on" in r) and ("pinfer faster" in r) != ("not the claim" in r)
    assert "80.00" not in readme and "20.00" not in readme  # nothing of the engine before
    assert "failed one smaller check" in readme and "failed one smaller check" in results
    assert results.count("| with / before | 1.005 ") == 8 and "| 14.00 / 14.00 (pthread, 3) |" in results
    assert "| 2 | tg128@d2048 | " in results and "| 2 in 100 min |" in results and "without a reboot" in results
    assert "| – / – |" in readme and "Neither drifted" in results and "other readings" not in results
    for page in (readme, results):  # the made-up days lie 21 h apart
        assert "day 2 began 21 h after day 1's last run had started." in page and "The plan had asked" not in page


@pytest.mark.parametrize(("h", "words"), [(0.1, "day 2 began directly after day 1. So"), (5, "day 2 began only 5 h after day 1. So"), (12, "day 2 began 12 h after")])
def test_days_closer_than_planned_are_named_on_both_pages(tmp_path, h, words):
    v4p, x = made_up(tmp_path)
    last = max(d["last"] for d in x["days"] if d["day"] == 1)
    for d in x["days"]:
        if d["day"] == 2:
            d["first"] = last + timedelta(hours=h)
    for page in pages(v4p, x):
        assert words in page and ("changed during day 1, before any speed had been read" in page) == (h < 12)


def test_the_ceilings_come_from_the_same_session(tmp_path):
    v4p, x = made_up(tmp_path, ceilings=True)
    _, _, records = R.load(R.ROOT / "data" / "raw" / "results-v4p-day1")
    c, f = R.read_ceilings(records), M.facts(x)
    assert f[f"main_ceiling_pct/pinfer/{Q8}/tg128"] == pytest.approx(100 * 20.1 * R.read_bytes(Q8, "tg128") / 1e9 / c.membw[1])
    assert f[f"main_ceiling_pct/pinfer/{Q8}/pp512"] == pytest.approx(100 * 94.6 * 2 * R.layer_weights(Q8) / 1e9 / c.sdot[4])
    readme, results = pages(v4p, x)
    assert "– / –" not in readme and "54 other readings" in results and "Neither drifted" in results
    x["drift"].append("results-v4g-day1-tg128 s01 membw read T=1 512 MiB: 14.00 → 15.00 (+7.1%)")
    assert "These drifted by more than 3 %:\n\n- results-v4g-day1-tg128 s01 membw read T=1 512 MiB" in pages(v4p, x)[1]


def test_the_facts_have_the_names_that_claims_py_expects(tmp_path):
    f = M.facts(made_up(tmp_path)[1])
    assert f[f"main_ratio/{Q8}/{G.LONG}"] == pytest.approx(20.1 / 10.1) and f[f"main_ratio/{Q8}/{G.LONG}/fa-off"] == pytest.approx(20.1 / 14)
    assert f[f"main_before_ratio/{Q8}/pp512"] == pytest.approx(1.075) and f[f"main_best_t/llama/{Q8}/tg128"] == 1
    ratios = [k for k in f if re.match(r"main_(?:\w+_)?ratio/", k)]
    assert len(ratios) == 16 + 12 + 4 and all(isinstance(f[claims.words_fact(k)], str) for k in ratios)
    assert not any(k.startswith(claims.BEFORE_MAIN) for k in f)


def test_a_loss_and_days_that_differ_are_said_as_plainly(tmp_path):
    v4p, x = made_up(tmp_path, speed=T.SPEED | {V.NEW: 13.0})
    rows = [r for r in pages(v4p, x)[0].splitlines() if G.LONG in r and r.startswith("| Qwen3")]
    assert len(rows) == 8 and sum(V.DIFFER in r for r in rows) == 4 and sum("not the claim" in r for r in rows) == 4


@pytest.mark.parametrize("last", [{"edit": lambda r: r.pop()}, {"complete": False}])
def test_a_broken_rule_keeps_the_old_table_and_says_so(tmp_path, last):
    v4p, x = made_up(tmp_path, **last)
    assert x["problems"] and M.facts(x) == {} and x["rows"] == {}
    d = R.gather()
    d.v4p, d.v4g = None, None
    old = [r for r in R.readme_table(d).splitlines() if r.startswith("| Qwen3")]
    d.v4p, d.v4g = v4p, x
    readme, results = R.readme_table(d), R.results_md(d)
    assert [r for r in readme.splitlines() if r.startswith("| Qwen3")] == old
    assert "broke a rule of METHOD.md §13" in readme and W.AGAIN not in readme
    said = results.split("## The engine on main: generation")[1].split("\n## ")[0]
    assert "broke a rule" in said and "tok/s" not in said and not re.search(r"\d\.\d{2}", said)
    assert "README's table shows" not in results


def test_no_prompt_speeds_no_table(tmp_path):
    P.campaign(tmp_path)
    assert "campaign v4p, whose prompt speeds belong beside it, has none" in M.read(tmp_path, {"problems": ["x"], "cells": {}})["problems"]


def test_the_report_switches_table_and_the_readme_text_must_follow(tmp_path):
    d = R.gather()
    d.v4g = None  # as before the campaign
    before = R.results_md(d)
    assert not R.main_engine(d) and "891e21e" in R.readme_table(d)
    d.v4p, d.v4g = made_up(tmp_path)
    table, results = R.readme_table(d), R.results_md(d)
    assert R.main_engine(d) and table.startswith(R.BEGIN) and table.endswith(R.END) and "Qwen3-1.7B | Q8_0 | pp512 | 94.60" in table
    assert "further down" in results and M.ALSO in results and W.AGAIN not in results
    first = before.index("## Every cell"), before.index("## The engine on main")
    assert before[slice(*first)] in results  # §11's tables stay beside it, unchanged
    assert f"main_ratio/{Q8}/tg128" in R.facts(d)
