"""v4_report.py: campaign v4p's words in RESULTS.md and the README, for every outcome; tried on made-up runs."""

import json
import re

import pytest
import report as R
import v4_report as W
from test_v4_prompt import MODELS, SPEED, V, day

NAMES = ["results-v4p-day1", "results-v4p-day2"]
CHAIN = "2026-12-28T20:40:00Z {}: kernel lines: {} in {} s\n"


def campaign(root, day2=SPEED, log=True, **kw):
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    for i, (n, speed) in enumerate(zip(NAMES, (SPEED, day2), strict=True), 1):
        d = day(raw, i, speed, **(kw if i == 2 else {})).rename(raw / n)
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        man["sessions"][0]["boot_id"] = f"boot{i}"
        (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    if log:
        (root / W.LOG).parent.mkdir()
        text = "x pilot-v4p: kernel lines: 7 in 900 s\n" + CHAIN.format(NAMES[0], 3, 600) + CHAIN.format(NAMES[0], 4, 5400) + CHAIN.format(NAMES[1], 5280, 6000)
        (root / W.LOG).write_text(text, encoding="utf-8")
    return W.read(root, NAMES)


def page(x):
    return "\n".join(W.section(x, R.MODELS, R.name)), W.note(x, R.MODELS, R.name)


def test_a_gain_is_reported_with_both_days_and_the_failed_check(tmp_path):
    x = campaign(tmp_path)
    text, note = page(x)
    assert text.count("| with fused multiply-add faster |") == 4 and text.count("| pinfer faster |") == 8
    assert "| Qwen3-1.7B Q8_0 | 88.00 / 88.00 (4) | 94.60 / 94.60 (4) | 55.55 / 55.55 (pthread, 4) |" in text
    assert "| 7 in 100 min |" in text and "| 5280 in 100 min |" in text  # a resumed day's two counts are added up
    assert "without a reboot" not in text
    pause = f"{(x['days'][1]['first'] - x['days'][0]['last']).total_seconds() / 3600:.0f} h"
    assert f"day 2 began {pause} after day 1 had ended" in text and f"two sessions, the second {pause} after the first" in note
    assert "1.075 (Qwen3-1.7B Q8_0)" in note and "1.703 (Qwen3-1.7B Q8_0)" in note and "level" not in note
    for t in (text, note):
        assert "failed one smaller check" in t and W.AGAIN in t and W.BEFORE + W.WITH not in t
    f = W.facts(x)
    assert f["v4p_ratio/new_old/qwen3-1.7b-q8_0"] == pytest.approx(1.075) and f["v4p_words/new_llama/qwen3-0.6b-q4_0"] == "pinfer faster"


@pytest.mark.parametrize(("new", "said"), [(81.0, "1.013 (Qwen3-0.6B Q8_0, level)"), (70.0, "0.875 (Qwen3-0.6B Q8_0)")])
def test_no_gain_and_a_loss_are_said_as_plainly(tmp_path, monkeypatch, new, said):
    monkeypatch.setitem(SPEED, V.NEW, new)
    assert said in page(campaign(tmp_path, SPEED))[1]


def test_days_that_differ_get_no_claim_and_no_number_in_the_readme(tmp_path):
    text, note = page(campaign(tmp_path, SPEED | {V.NEW: 90.0}))
    assert note.count("no claim for") == 2 and not re.search(r"\d\.\d{3}", note)
    assert all(note.count(" ".join(R.name(m))) == 2 for m in MODELS)  # every model is named in both sentences
    assert f"| {V.DIFFER} |" in text  # the table still shows both days


def test_one_model_without_a_claim_is_named_beside_the_others(tmp_path):
    x = campaign(tmp_path)
    x["cells"]["qwen3-1.7b-q4_0"]["new_old"]["words"] = V.DIFFER
    note = page(x)[1]
    assert note.count("no claim for") == 1
    assert "1.075 (Qwen3-1.7B Q8_0), no claim for Qwen3-1.7B Q4_0, because the two sessions differ too much. To llama.cpp" in note


def test_a_broken_rule_leaves_no_speed_anywhere(tmp_path):
    x = campaign(tmp_path, log=False, edit=lambda r: r.pop())
    for t in page(x):
        assert "broke a rule" in t and "4 of 5 valid runs" in t and "failed one smaller check" in t
        assert "tok/s" not in t and not re.search(r"\d\.\d{2}", t)
    assert W.facts(x) == {} and x["days"] == []


def test_the_kernel_line_count_must_be_there(tmp_path):
    with pytest.raises(ValueError, match="no kernel-line count for results-v4p-day1, results-v4p-day2"):
        campaign(tmp_path, log=False)


def test_two_days_are_named():
    with pytest.raises(ValueError, match="two days"):
        W.read(R.ROOT, NAMES[:1])


def test_the_report_shows_it_only_when_claims_toml_names_it(tmp_path):
    d = R.gather()
    d.v4p, d.v4g = None, None  # with v4g the table shows the engine on main anyway
    without = R.results_md(d), R.readme_table(d)
    d.v4p = campaign(tmp_path)
    for old, new in zip(without, (R.results_md(d), R.readme_table(d)), strict=True):
        assert "190508b" not in old and "190508b" in new
        gone = [x for x in old.splitlines() if x not in new.splitlines()]
        assert len(gone) <= 1  # only the README's one-line note under the table grows
    assert "v4p_ratio/new_old/qwen3-1.7b-q4_0" in R.facts(d)
    assert set(MODELS) == set(R.MODELS)
