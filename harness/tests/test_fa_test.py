"""fa_test.py: refuses an incomplete or mislabelled campaign and reads the ratios by METHOD.md §11."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report as R  # noqa: E402  (it puts analysis/ on the path)

import fa_test as F  # noqa: E402

NAME = "results-v3e-fa-d2048"
SPEED = {F.PINFER: 10.0, F.ON: 5.0, F.OFF: 5.0}


def campaign(root, speed=SPEED, edit=None, complete=True):
    """60 made-up runs, each within 0.4 % of its cell's speed. `edit` may change the list."""
    runs = [
        {"run_id": f"{e}-{m}-{i}", "engine": e, "model": m, "quant": m[-4:], "threads": 3, "warmup": False, "measure": {"stopped": False, "maxrss_kb": 1},
         "thermal": {"temp_c_max": 70.0}, "verdict": {"valid": True, "reasons": [], "flags": []},
         "results": [{"test": F.TEST, "avg_ts": (v := s * (1 + 0.002 * (i - 2))), "samples_ts": [v], "raw": {"flash_attn": F.FLASH[e]} if e in F.FLASH else {}}]}
        for m in R.MODELS for e, s in ((e, speed[(e, m)] if (e, m) in speed else speed[e]) for e in (F.PINFER, F.ON, F.OFF)) for i in range(5)
    ]
    if edit:
        edit(runs)
    raw = root / "data" / "raw" / NAME
    raw.mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"campaign": NAME, "kind": "results", "complete": complete}), encoding="utf-8")
    (raw / "runs.jsonl").write_text("\n".join(map(json.dumps, runs)) + "\n", encoding="utf-8")
    return F.read(root, NAME)


def test_same_speed_is_not_faster(tmp_path):
    x = campaign(tmp_path)
    assert x["problems"] == [] and len(x["cells"]) == 4
    assert not any(c["off_faster"] for c in x["cells"].values())
    c = x["cells"][R.MODELS[0]]
    assert c["pinfer_off"]["ratio"] == pytest.approx(2.0) and c["pinfer_off"]["words"] == "pinfer faster"
    text = "\n".join(F.section(x, R.MODELS, R.name))
    assert "does not make llama.cpp faster in any" in text and text.count("| 2.000 [") == 4


def test_faster_in_one_cell_is_named(tmp_path):
    x = campaign(tmp_path, SPEED | {(F.OFF, R.MODELS[3]): 6.0})
    assert [m for m, c in x["cells"].items() if c["off_faster"]] == [R.MODELS[3]]
    text = "\n".join(F.section(x, R.MODELS, R.name))
    assert f"faster here for {' '.join(R.name(R.MODELS[3]))}:" in text
    f = F.facts(x)
    assert f[f"fa_ratio/off_on/{R.MODELS[3]}"] == pytest.approx(1.2) and f[f"fa_words/off_on/{R.MODELS[3]}"] == "off faster"
    assert f[f"fa_ratio/pinfer_off/{R.MODELS[3]}"] == pytest.approx(10 / 6)


def test_two_percent_is_not_a_gain(tmp_path):
    """The interval excludes 1, but the rule also asks for 3 %."""
    x = campaign(tmp_path, SPEED | {F.OFF: 5.1})
    c = x["cells"][R.MODELS[0]]
    assert c["off_on"]["lo"] > 1 and not c["off_faster"]


def test_slower_is_said(tmp_path):
    x = campaign(tmp_path, SPEED | {F.OFF: 4.0})
    assert {c["off_on"]["words"] for c in x["cells"].values()} == {"off slower"}
    assert "| slower |" in "\n".join(F.section(x, R.MODELS, R.name))


def first(engine):
    return lambda runs: next(r for r in runs if r["engine"] == engine)


@pytest.mark.parametrize(("edit", "said"), [
    (lambda runs: runs.pop(), "4 of 5 valid runs"),
    (lambda runs: runs[0]["verdict"].update(valid=False), "4 of 5 valid runs"),
    (lambda runs: runs[1].update(run_id=runs[0]["run_id"]), "4 of 5 valid runs"),
    (lambda runs: runs.__delitem__(slice(0, 15)), "3 of 4 models"),
    (lambda runs: first(F.OFF)(runs)["results"][0]["raw"].update(flash_attn=1), "does not report flash_attn 0"),
    (lambda runs: first(F.ON)(runs)["results"][0]["raw"].clear(), "does not report flash_attn 1"),
    (lambda runs: runs[0].update(threads=2), "not tg128@d2048 at T=3"),
    (lambda runs: runs[0]["thermal"].update(temp_c_max=75.5), "above 75 °C"),
    (lambda runs: runs.extend([runs[0] | {"run_id": f"x{i}", "verdict": {"valid": False, "reasons": ["temp"], "flags": []}} for i in range(7)]), "over 10%"),
])
def test_no_number_without_sixty_valid_runs(tmp_path, edit, said):
    x = campaign(tmp_path, edit=edit)
    assert any(said in p for p in x["problems"]), x["problems"]
    assert x["cells"] == {} and F.facts(x) == {}
    text = "\n".join(F.section(x, R.MODELS, R.name))
    assert "The setting was not measured" in text and "tok/s" not in text


def test_incomplete_or_missing_campaign(tmp_path):
    assert campaign(tmp_path / "a", complete=False)["problems"] == ["the campaign is not complete"]
    x = F.read(tmp_path / "b", NAME)
    assert x["problems"] == ["it did not run"] and "not measured" in "\n".join(F.section(x, R.MODELS, R.name))


def test_the_note_names_only_the_cells_where_off_is_faster(tmp_path):
    x = campaign(tmp_path)
    order = list(x["cells"])
    for m in order:
        x["cells"][m]["off_faster"] = False
    assert F.note(x, order, R.name) == ""
    x["cells"][order[0]]["off_faster"] = True
    said = F.note(x, order, R.name)
    assert f"{x['cells'][order[0]]['pinfer_off']['ratio']:.3f} ({' '.join(R.name(order[0]))})" in said and said.count("Qwen3") == 1


def test_the_time_saved_is_the_difference_per_token(tmp_path):
    x = campaign(tmp_path)
    f = F.facts(x)
    each = [1000 / f[f"fa_tok_s/on/{m}"] - 1000 / f[f"fa_tok_s/off/{m}"] for m in x["cells"]]
    assert f["fa_saved_ms/min"] == pytest.approx(min(each)) and f["fa_saved_ms/max"] == pytest.approx(max(each))


def test_other_tables_never_see_it(tmp_path):
    """E's engines and cells are in no campaign that report.py compares."""
    cfg = R.gather().cfg
    assert NAME not in cfg["campaigns"] + cfg.get("before", [])
    assert F.OFF not in R.LLAMA


def test_report_adds_the_section_and_the_facts(tmp_path):
    d = R.gather()
    assert "flash attention off" not in R.results_md(d) or d.fa
    d.fa, d.fa_short = campaign(tmp_path), []  # E alone; F and G have sections of their own
    page = R.results_md(d)
    assert page.count("## Extra test: llama.cpp with flash attention off") == 1
    assert R.facts(d)[f"fa_words/pinfer_off/{R.MODELS[0]}"] == "pinfer faster"


def test_memory_and_extra_time_are_kept_apart_by_prompt_length():
    """The long prompt turns the order of the two engines' memory round, so one range over both would hide it."""
    cfg = {"threads": {"tg128@d2048": [1, 2, 3]}}
    f = R.facts(R.campaigns(R.ROOT, cfg, ["results-v3a", "results-v3b", "results-v3d-d2048"]))
    assert f["rss_words/short/min"] == f["rss_words/short/max"] == "more"
    assert f["rss_words/long/min"] == f["rss_words/long/max"] == "less"
    assert "rss_ratio/min" not in f
    m = R.MODELS[0]
    want = 1000 / f[f"tok_s/pinfer/{m}/tg128@d2048/T3"] - 1000 / f[f"tok_s/pinfer/{m}/tg128/T3"]
    assert f[f"extra_ms/pinfer/{m}/T3"] == pytest.approx(want) and 0 < want < f[f"extra_ms/llama/{m}/T3"]
    assert f"extra_ms/pinfer/{R.MODELS[2]}/T3" not in f  # the 1.7B block has not run


# ---- tests F and G ----


def short(root, speed, test="tg128", edit=None):
    """120 made-up runs. `speed`: engine or (engine, T) or (engine, model) -> tok/s."""
    def s(e, m, t):
        return next(speed[k] for k in ((e, m), (e, t), e) if k in speed)
    runs = [
        {"run_id": f"{e}-{m}-{t}-{i}", "engine": e, "model": m, "quant": m[-4:], "threads": t, "warmup": False, "measure": {"stopped": False, "maxrss_kb": 1},
         "thermal": {"temp_c_max": 70.0}, "verdict": {"valid": True, "reasons": [], "flags": []},
         "results": [{"test": test, "avg_ts": (v := s(e, m, t) * (1 + 0.002 * (i - 2))), "samples_ts": [v], "raw": {"flash_attn": F.FLASH[e]} if e in F.FLASH else {}}]}
        for m in R.MODELS for e in (F.PINFER, F.ON, F.OFF) for t in F.SHORT[test] for i in range(5)
    ]
    if edit:
        edit(runs)
    raw = root / "data" / "raw" / "short"
    raw.mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"campaign": "short", "kind": "results", "complete": True}), encoding="utf-8")
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    return F.short_read(root, "short", test)


def test_short_compares_each_engine_at_its_own_best_thread_count(tmp_path):
    x = short(tmp_path, {(F.PINFER, 1): 10.0, (F.PINFER, 2): 9.0, F.ON: 8.0, (F.OFF, 1): 7.0, (F.OFF, 2): 9.6})
    c = x["cells"][R.MODELS[0]]
    assert c["T"][F.PINFER] == 1 and c["T"][F.OFF] == 2
    assert c["pinfer_off"]["ratio"] == pytest.approx(10 / 9.6) and c["off_on"]["ratio"] == pytest.approx(1.2)
    f = F.short_facts(x)
    assert f[f"fa_ratio/pinfer_off/{R.MODELS[0]}/tg128"] == pytest.approx(10 / 9.6) and f[f"fa_words/off_on/{R.MODELS[0]}/tg128"] == "off faster"


def test_short_counts_two_percent_unlike_the_long_test(tmp_path):
    x = short(tmp_path, {F.PINFER: 10.0, F.ON: 9.7, F.OFF: 9.7, (F.OFF, R.MODELS[1]): 9.9})
    assert [m for m, c in x["cells"].items() if c["off_counts"]] == [R.MODELS[1]]
    assert x["cells"][R.MODELS[1]]["off_on"]["words"] == "parity"
    said = F.short_note([x], R.MODELS, R.name)
    assert "for 1 of 4 models" in said and f"1.010 ({' '.join(R.name(R.MODELS[1]))})" in said and "off: pp512." in said
    page = "\n".join(F.short_section(x, R.MODELS, R.name))
    assert page.count("| yes |") == 1 and page.count("| no |") == 3


def test_short_says_when_the_setting_does_not_help(tmp_path):
    x = short(tmp_path, {F.PINFER: 10.0, F.ON: 9.0, F.OFF: 8.0}, "pp512")
    assert "In pp512, turning it off doesn't make llama.cpp faster." in F.short_note([x], R.MODELS, R.name)


@pytest.mark.parametrize(("edit", "said"), [
    (lambda runs: runs.pop(), "4 of 5 valid runs"),
    (lambda runs: runs[0]["verdict"].update(valid=False), "4 of 5 valid runs"),
    (lambda runs: runs[0].update(threads=3), "not tg128 at T=1 or 2"),
    (lambda runs: runs[-1]["results"][0]["raw"].update(flash_attn=1), "does not report flash_attn 0"),
])
def test_short_gives_no_number_without_all_valid_runs(tmp_path, edit, said):
    x = short(tmp_path, {F.PINFER: 10.0, F.ON: 5.0, F.OFF: 6.0}, edit=edit)
    assert not x["cells"] and any(said in p for p in x["problems"]) and F.short_facts(x) == {}
    page = "\n".join(F.short_section(x, R.MODELS, R.name))
    assert "was not measured for tg128" in page and "1.6" not in page
    assert "off: tg128, pp512." in F.short_note([x], R.MODELS, R.name)


def test_the_specs_ask_for_what_the_analysis_reads():
    for test, threads, name in (("tg128", (1, 2), "results-v3f-fa-tg128"), ("pp512", (3, 4), "results-v3g-fa-pp512")):
        spec = R.tomllib.loads((R.ROOT / "campaigns" / f"{name}.toml").read_text(encoding="utf-8"))
        assert spec["matrix"]["tests"] == [test] and tuple(spec["matrix"]["threads"]) == F.SHORT[test] == threads
        assert spec["campaign"]["name"] == name and spec["campaign"]["n"] == F.N and len(spec["model"]) == F.MODEL_COUNT
        fa = {e["name"]: e["args"][e["args"].index("-fa") + 1] for e in spec["engine"] if "-fa" in e["args"]}
        assert fa == {F.ON: "on", F.OFF: "off"} and {e["name"] for e in spec["engine"]} == {F.ON, F.OFF, F.PINFER}
        assert set(spec["matrix"]["cpusets"]) == {str(t) for t in threads}


def test_the_report_takes_the_short_tests(tmp_path):
    d = R.gather()
    d.fa_short = [short(tmp_path, {F.PINFER: 10.0, F.ON: 9.0, F.OFF: 9.5})]
    assert "## Extra test: llama.cpp with flash attention off, tg128" in R.results_md(d)
    assert R.facts(d)[f"fa_tok_s/off/{R.MODELS[0]}/tg128"] == pytest.approx(9.5)


def test_the_engine_commit_is_printed_only_if_every_spec_names_it():
    d = R.gather()
    assert R.engine(d) == f" of pinfer's engine commit {d.cfg['engine']}"
    d.cfg = d.cfg | {"engine": "0000000"}
    with pytest.raises(SystemExit, match="results-v3a"):
        R.engine(d)
