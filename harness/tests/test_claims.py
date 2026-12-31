"""report.py and claims.py: the committed files hold, and any changed number makes the check fail."""

import json
import re
import shutil
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import claims  # noqa: E402
import report  # noqa: E402
import v4_generation  # noqa: E402

CAMPAIGN = "m7-prefill"
FIGURES = [f"docs/fig-{x}.svg" for x in ("roofline", "threads", "time", "perplexity")]


@pytest.fixture
def repo(tmp_path):
    """A copy of what the check reads, so a test can break it."""
    cfg = (report.ROOT / "claims.toml").read_text(encoding="utf-8")
    paths = ["claims.toml", "README.md", "docs/RESULTS.md", "docs/ROOFLINE.md", "docs/roofline.svg", "docs/repro-cells.json", "docs/writeup-1.md", *FIGURES]
    paths += re.findall(r'"(data/(?:raw|derived)/[^"]+)"', cfg)
    rep = report.tomllib.loads(cfg)["report"]
    v4g = [p.name for t in v4_generation.PARTS for p in v4_generation.folders(report.ROOT, t)] if rep.get("v4g") else []
    for name in v4g + rep["campaigns"] + rep.get("before", []) + [rep["fa_test"]] * ("fa_test" in rep) + list(rep.get("fa_short", {}).values()) + rep.get("v4p", []):
        raw = report.ROOT / "data" / "raw" / name
        paths += [f"data/raw/{name}/{p}" for p in ("manifest.json", "runs.jsonl")]
        paths += [p.relative_to(report.ROOT).as_posix() for p in (raw / "ceilings").glob("*.jsonl")]
    paths += [report.v4_main.LOG] * bool(v4g) + [report.v4_report.LOG] * ("v4p" in rep) + [f"data/raw/{rep['pieces']}"] * ("pieces" in rep)
    for p in paths:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (report.ROOT / p).is_dir() else shutil.copy)(report.ROOT / p, tmp_path / p)
    return tmp_path


def edit(path: Path, a: str, b: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    assert a in text, a
    path.write_text(text.replace(a, b, count), encoding="utf-8", newline="\n")


def cfg_of(repo) -> dict:
    return report.tomllib.loads((repo / "claims.toml").read_text(encoding="utf-8"))


def claim(repo, cid: str) -> dict:
    return next(c for c in cfg_of(repo)["claim"] if c["id"] == cid)


def edit_claim(repo, cid: str, a: str, b: str) -> None:
    """edit(), inside one claim of claims.toml."""
    p = repo / "claims.toml"
    block = p.read_text(encoding="utf-8").split("[[claim]]")
    i = next(i for i, x in enumerate(block) if f'id = "{cid}"\n' in x)
    assert a in block[i], a
    block[i] = block[i].replace(a, b, 1)
    p.write_text("[[claim]]".join(block), encoding="utf-8", newline="\n")


def test_the_committed_files_hold(repo):
    assert claims.check(repo) == []


def test_a_changed_table_number_fails(repo):
    text = (repo / "README.md").read_text(encoding="utf-8")
    row = next(x for x in text.split(report.BEGIN)[1].splitlines() if x.startswith("| Qwen3"))
    speed = re.search(r"\d+\.\d\d", row).group(0)
    edit(repo / "README.md", speed, f"{float(speed) + 0.01:.2f}")
    assert any("README.md: differs" in e for e in claims.check(repo))


@pytest.mark.parametrize("name", ["docs/RESULTS.md", "docs/ROOFLINE.md", "docs/roofline.svg", "docs/repro-cells.json", *FIGURES])
def test_a_changed_generated_file_fails(repo, name):
    edit(repo / name, "1", "2")
    assert any(name in e for e in claims.check(repo))


def test_a_changed_prose_number_fails(repo):
    c = report.tomllib.loads((repo / "claims.toml").read_text(encoding="utf-8"))["claim"][0]
    edit(repo / "README.md", c["text"], c["text"].replace(str(c["value"]), "9.99"))
    errors = claims.check(repo)
    assert any("text not found" in e for e in errors) and any("9.99" in e for e in errors)


def test_a_claim_and_its_prose_changed_together_still_fail(repo):
    c = report.tomllib.loads((repo / "claims.toml").read_text(encoding="utf-8"))["claim"][0]
    edit(repo / "README.md", c["text"], c["text"].replace(str(c["value"]), "9.99"))
    edit(repo / "claims.toml", f"value = {c['value']}", "value = 9.99")
    edit(repo / "claims.toml", c["text"], c["text"].replace(str(c["value"]), "9.99"))
    assert any("the claim says 9.99" in e for e in claims.check(repo))


def scale(folder: Path, engine: str, speed: float = 1.0, rss: float = 1.0) -> None:
    """The runs of one engine in one campaign folder, `speed` times as fast and with `rss` times the memory."""
    p = folder / "runs.jsonl"
    runs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    mine = [r for r in runs if r.get("engine") == engine]
    assert mine
    for r in mine:
        r["measure"]["maxrss_kb"] *= rss
        for x in r["results"]:
            x["avg_ts"] *= speed
    p.write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")


@pytest.mark.parametrize("name, engine, page, text", [
    ("results-v3a", "pinfer", "docs/RESULTS.md", "docs/writeup-1.md"),  # the article keeps the engine before
    ("results-v4p-day1", v4_generation.V.NEW, "README.md", "README.md"),
    ("results-v4g-day1-tg128", v4_generation.V.NEW, "README.md", "README.md"),
])
def test_changed_raw_data_fails(repo, name, engine, page, text):
    scale(repo / "data" / "raw" / name, engine, speed=1.1)
    errors = claims.check(repo)
    broken = {e.split()[1].rstrip(":") for e in errors if e.startswith("claim ")}
    assert any(f"{page}: differs" in e for e in errors) and any(text in claim(repo, c)["files"] for c in broken)


def test_an_unclaimed_number_and_unearned_words_fail(repo):
    edit(repo / "README.md", "## Licence", "It is 3.5× faster.\n\n## Licence")
    edit(repo / "claims.toml", 'words = "pinfer slower"', 'words = "pinfer faster"')
    errors = claims.check(repo)
    assert any("'3.5×' is not covered" in e for e in errors) and any("does not allow the words" in e for e in errors)


def test_a_changed_number_in_the_post_fails(repo):
    share = claim(repo, "post-q4-decode-share")["value"]
    edit(repo / "docs" / "writeup-1.md", f"pinfer reaches {share} %", f"pinfer reaches {share + 1} %")
    assert any("post-q4-decode-share" in e and "text not found" in e for e in claims.check(repo))


@pytest.mark.parametrize("cid, tol", [("post-q4-decode-share", "5"), ("q8-prefill-best", "0.04")])
def test_a_tolerance_wider_than_the_printed_digit_fails(repo, cid, tol):
    edit_claim(repo, cid, f"tol = {claim(repo, cid)['tol']}\n", f"tol = {tol}\n")
    assert any("half the last printed digit" in e for e in claims.check(repo))


def test_printed_keeps_the_digits_of_the_tolerance():
    assert [claims.printed(*x) for x in ((0.9, 0.005), (0.908, 0.0005), (19.6, 0.5), (4, 0.5))] == ["0.90", "0.908", "20", "4"]


def switch(repo, speed=lambda run, test: 1.0, rss=1.0, logs=True, source=True) -> str:
    """The reported runs again as the next version's campaigns, with a pinfer `speed` times as fast, and claims.toml pointed at them."""
    raw, rep = repo / "data" / "raw", cfg_of(repo)["report"]
    now, names = rep["version"], rep["campaigns"]
    new = f"v{int(now[1:]) + 1}"

    def renamed(text: str) -> str:
        for n in names:
            text = text.replace(n, n.replace(f"-{now}", f"-{new}"))
        return text

    for n in names:
        to = raw / renamed(n)
        shutil.copytree(raw / n, to)
        man = to / "manifest.json"
        man.write_text(renamed(man.read_text(encoding="utf-8")), encoding="utf-8")
        p = to / "runs.jsonl"
        runs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        for r in (r for r in runs if r["engine"] == "pinfer"):
            r["measure"]["maxrss_kb"] *= rss
            for x in r["results"]:
                x["avg_ts"] *= speed(r, x["test"])
        p.write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    toml = repo / "claims.toml"
    s = toml.read_text(encoding="utf-8")
    if logs:
        shutil.copytree(raw / f"m9{now}-extras", raw / f"m9{new}-extras")
        s = s.replace(f"data/raw/m9{now}-extras/", f"data/raw/m9{new}-extras/")
    s = re.sub(r"(?m)^before = .*$", lambda _: f"before = {json.dumps(names)}", s)
    s = re.sub(r"(?m)^campaigns = .*$", lambda m: renamed(m[0]), s)
    toml.write_text(s.replace(f'version = "{now}"', f'version = "{new}"'), encoding="utf-8", newline="\n")
    if source:
        post = repo / "docs" / "writeup-1.md"
        edit(post, f"results campaign {now} ", f"results campaign {new} ")
        post.write_text(renamed(post.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    return new


def updated(repo) -> tuple[list[str], list[str]]:
    """(what --update asks a person to rewrite, what the check still says) once report.py has run."""
    assert report.main(["--root", str(repo)]) == 0
    rewrite = [x for x in claims.update(repo) if x.startswith("REWRITE")]
    return rewrite, claims.check(repo)


def test_update_moves_every_number_to_the_new_data(repo):
    old = claim(repo, "post-intro-q4-prefill")["value"]
    new = switch(repo, lambda r, test: 1.03 if test == "pp512" else 1.11 if r["model"] == "qwen3-1.7b-q4_0" else 1)
    rewrite, left = updated(repo)
    assert f"results-{new}a" in (repo / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    # Every number is right now. What is left are the sentences whose wording the new data no longer allows.
    words = [x for x in left if "does not allow the words" in x]
    assert words and len(words) == len(rewrite)
    assert all("no longer true" in x for x in left if x not in words)
    f = report.facts(report.gather(repo))
    post = (repo / "docs" / "writeup-1.md").read_text(encoding="utf-8")
    assert f"only at {f['ratio/qwen3-1.7b-q4_0/pp512/best']:.2f} times in 4-bit" in post and f"only at {old:.2f} times" not in post
    assert any(x.startswith("REWRITE claim post-intro-q4-decode") and "'pinfer slower' is now" in x for x in rewrite)
    assert claims.update(repo) == rewrite  # it says so again until a person has rewritten them


def test_update_asks_for_the_memory_sentences_when_pinfer_needs_less(repo):
    switch(repo, rss=0.89)
    rewrite, left = updated(repo)
    asked = {x.split()[2].rstrip(':') for x in rewrite}
    # After a long prompt only the upper end said "more"; the lower end already said "less".
    assert asked == {f"post-memory-{e}" for e in ("min", "max", "long-max")}
    assert sum("does not allow the words" in x for x in left) == len(asked)


def test_update_asks_for_the_readmes_memory_sentences_too(repo):
    """The README's are about the engine on main, so they follow campaigns v4p and v4g, not the article's."""
    raw = repo / "data" / "raw"
    for folder in [raw / n for n in cfg_of(repo)["report"]["v4p"]] + [x for t in v4_generation.PARTS for x in v4_generation.folders(raw, t)]:
        scale(folder, v4_generation.V.NEW, rss=0.89)
    rewrite, left = updated(repo)
    asked = {x.split()[2].rstrip(":") for x in rewrite}
    assert asked == {f"memory-{e}" for e in ("min", "max", "long-max")}
    assert sum("does not allow the words" in x for x in left) == len(asked)


def test_a_slower_thread_count_inside_a_range_is_seen(repo):
    # "With one to three threads each, pinfer is ahead": two threads have no number of their own in the text.
    switch(repo, lambda r, test: 0.9 if (r["model"], test, r["threads"]) == ("qwen3-1.7b-q8_0", "pp512", 2) else 1)
    rewrite, left = updated(repo)
    assert {x.split()[2].rstrip(':') for x in rewrite} >= {"post-q8-prefill-t13-low", "post-q8-prefill-t13-high"}
    assert any("does not allow the words" in x for x in left)


def test_a_sentence_without_a_number_is_checked(repo):
    # "fastest on two threads in both engines" has no number, so no claim either.
    switch(repo, lambda r, test: 1.2 if (r["model"], test, r["threads"]) == ("qwen3-1.7b-q4_0", "tg128", 3) else 1)
    _, left = updated(repo)
    assert any("no longer true" in x and "Q4_0" in x for x in left)


def test_the_write_up_names_the_campaigns_it_reports(repo):
    names = cfg_of(repo)["report"]["campaigns"]
    switch(repo, source=False)
    _, left = updated(repo)
    assert len(left) == 1 + 2 * len(names) and all("docs/writeup-1.md" in x for x in left)  # the version, the new names missing, the old ones there


def test_an_older_builds_profile_is_refused(repo):
    new = switch(repo, logs=False)
    with pytest.raises(ValueError, match=f"not from campaign {new}"):
        report.gather(repo)


def test_a_value_with_more_digits_than_its_text_fails(repo):
    # The fact with two decimals is within `tol` and rounds to the number in the text; the two must still be the same number.
    c = claim(repo, "post-q4-decode-share")
    fact = f"{report.facts(report.gather(repo))[c['fact']]:.2f}"
    assert float(fact) != c["value"]
    edit_claim(repo, c["id"], f"value = {c['value']}\n", f"value = {fact}\n")
    assert any("more digits than its text" in e for e in claims.check(repo))


def outdated_share(repo) -> int:
    """The right number, after the claim (not the write-up) has been set to one less."""
    n = claim(repo, "post-q4-decode-share")["value"]
    edit_claim(repo, "post-q4-decode-share", f"value = {n}\n", f"value = {n - 1}\n")
    edit_claim(repo, "post-q4-decode-share", f"pinfer reaches {n} %", f"pinfer reaches {n - 1} %")
    return n


def test_update_leaves_a_text_it_does_not_find(repo):
    n = outdated_share(repo)
    edit(repo / "docs" / "writeup-1.md", f"pinfer reaches {n} %", f"pinfer gets to {n} %")
    assert any("can't be replaced safely" in x for x in claims.update(repo))


def test_update_leaves_a_text_that_stands_twice(repo):
    post = repo / "docs" / "writeup-1.md"
    n = outdated_share(repo)
    text = claim(repo, "post-q4-decode-share")["text"]
    edit(post, text.replace(str(n - 1), str(n)), f"{text}, yes, {text}")
    before = post.read_text(encoding="utf-8")
    assert any("can't be replaced safely" in x for x in claims.update(repo))
    assert post.read_text(encoding="utf-8") == before


def test_update_keeps_overlapping_texts_right(repo):
    # One sentence, two claims: the second one's text also holds the first one's number.
    first, mine = claim(repo, "post-q4-decode-share"), claim(repo, "post-q4-decode-share-llama")
    was = str(first["value"])
    whole = f"{first['text']}, and {mine['text']}"
    edit_claim(repo, mine["id"], f'text = "{mine["text"]}"\n', f'text = "{whole}"\n')
    assert claims.check(repo) == []
    switch(repo, lambda r, test: 1.03)
    _, left = updated(repo)
    assert not [x for x in left if "does not allow the words" not in x and "no longer true" not in x]
    texts = [c["text"] for c in cfg_of(repo)["claim"]]
    now = f"{report.facts(report.gather(repo))['ceiling_pct/pinfer/qwen3-1.7b-q4_0/tg128/best']:.0f}"
    assert now != was and whole not in texts and whole.replace(was, now) in texts


def test_a_number_is_found_only_where_it_stands_alone():
    n = claims.number("4")
    assert [m.span() for m in n.finditer("| Q4_0 | 4 | T4 4.5 0.4")] == [(9, 10)]


# ---- report.py on made-up campaigns ----


def passes(cut=False):
    return [{"tool": "membw", "measure": {"exit_code": 0, "stopped": False}},
            {"tool": "peakops", "measure": {"exit_code": None if cut else 0, "stopped": cut}}]


def campaign(root: Path, name: str, speeds: dict, n=10, kind="results", bad=0, boots=("b1",), read=13.0, cut=False):
    raw = root / "data" / "raw" / name
    (raw / "ceilings").mkdir(parents=True)
    runs = []
    for (e, m, t), tests in speeds.items():
        for i in range(n):
            runs.append({
                "run_id": f"{e}-{m}-{t}-{i}", "campaign": name, "warmup": False, "engine": e, "model": m, "quant": "", "threads": t,
                "measure": {"stopped": False, "maxrss_kb": 2048}, "verdict": {"valid": True, "reasons": [], "flags": []},
                "thermal": {"temp_c_max": 70.0},
                "results": [{"test": k, "avg_ts": v * (1 + 0.001 * (i % 3 - 1))} for k, v in tests.items()],
            })
    for i in range(bad):
        runs.append(runs[0] | {"run_id": f"bad{i}", "verdict": {"valid": False, "reasons": ["temp_max:75.5"], "flags": []}})
    (raw / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    (raw / "manifest.json").write_text(json.dumps({
        "campaign": name, "kind": kind, "complete": True, "sessions": [{"session": f"s{i:02}", "boot_id": b, "kernel": "k", "ceilings_start": passes(), "ceilings_end": passes(cut)}
                                                              for i, b in enumerate(boots, 1)]}))
    ceil = [{"tool": "membw", "kernel": "read", "threads": t, "size_bytes": 512 << 20, "gbps_median": read} for t in (1, 2, 3, 4)]
    ceil += [{"tool": "peakops", "kernel": "sdot", "threads": t, "gops_median": 153.5 * t} for t in (1, 2, 3, 4)]
    (raw / "ceilings" / "s01-start-x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ceil))


def config(root: Path, *names, more=""):
    (root / "claims.toml").write_text(f"[report]\ncampaigns = {json.dumps(names)}\n{more}")


ENGINES = {"pinfer": 1.0, "llama-default": 2.0, "llama-pthread": 1.9}


def full(tests: dict) -> dict:
    return {(e, m, t): {k: v * f * t**0.5 for k, v in tests.items()}
            for e, f in ENGINES.items() for m in report.MODELS for t in report.THREADS}


def test_a_complete_matrix_is_called_complete(tmp_path):
    campaign(tmp_path, "a", full({"pp512": 20.0, "tg128": 3.0}))
    campaign(tmp_path, "b", full({"tg128@d2048": 2.5}))
    config(tmp_path, "a")
    v = report.validity(report.gather(tmp_path))
    assert not v["complete"] and v["want"] == 144 and len(v["short"]) == 48
    config(tmp_path, "a", "b")
    d = report.gather(tmp_path)
    assert report.validity(d)["complete"] and "Part of the planned" not in report.banner(d)
    assert report.facts(d)["ratio/qwen3-1.7b-q8_0/tg128@d2048/best"] == pytest.approx(0.5, abs=0.01)
    report.svg(d)


DEEP3 = 'version = "v2"\nnot_planned = "It got too hot."\nthreads = {"tg128@d2048" = [1, 2, 3]}\n'


def test_cells_left_out_of_the_plan_are_named(tmp_path):
    campaign(tmp_path, "a", full({"pp512": 20.0, "tg128": 3.0}))
    campaign(tmp_path, "b", {k: v for k, v in full({"tg128@d2048": 2.5}).items() if k[2] < 4})
    config(tmp_path, "a", "b")
    assert not report.validity(report.gather(tmp_path))["complete"]
    config(tmp_path, "a", "b", more=DEEP3)
    d = report.gather(tmp_path)
    v, text = report.validity(d), report.banner(d)
    assert v["complete"] and v["want"] == 132
    assert "campaign v2" in text and "Not measured: tg128@d2048 at T=4. It got too hot." in text
    config(tmp_path, "a", more=DEEP3)  # and also while a block is missing
    text = report.banner(report.gather(tmp_path))
    assert "96 of the 132 cells" in text and "Not measured: tg128@d2048 at T=4." in text


@pytest.mark.parametrize("more", ['threads = {"tg128@d2048" = [1]}', 'not_planned = "x"\nthreads = {"tg128@d2084" = [1]}',
                                  'not_planned = "x"\nthreads = {"pp512" = []}'])
def test_a_plan_without_a_reason_or_with_a_wrong_name_is_refused(tmp_path, more):
    campaign(tmp_path, "a", full({"pp512": 20.0}))
    config(tmp_path, "a", more=more)
    with pytest.raises(ValueError, match="threads"):
        report.gather(tmp_path)


def test_an_older_build_is_shown_beside_the_new_one_without_a_ratio(tmp_path):
    old = full({"pp512": 20.0, "tg128": 3.0})
    del old[("pinfer", "qwen3-0.6b-q8_0", 1)]
    campaign(tmp_path, "old", old)
    new = full({"pp512": 20.0, "tg128": 3.0, "tg128@d2048": 2.0})
    campaign(tmp_path, "new", {k: {t: s * (1.25 if k[0] == "pinfer" else 1) for t, s in v.items()} for k, v in new.items()})
    config(tmp_path, "new")
    assert "last pinfer change" not in report.results_md(report.gather(tmp_path))
    config(tmp_path, "new", more='before = ["old"]\n')
    d = report.gather(tmp_path)
    f = report.facts(d)
    assert f["tok_s/pinfer/qwen3-1.7b-q4_0/pp512/T4"] == pytest.approx(50.0)  # the old build is in no other number
    section = report.results_md(d).split("## Before the last pinfer change")[1]
    assert section.count("| Qwen3-") == 4 * 2 * 4 - 2 and "d2048" not in section
    assert "| Qwen3-1.7B Q4_0 | pp512 | 4 | 40.00 → 50.00 | 80.00 → 80.00 |" in section
    assert "1.25" not in section  # METHOD.md §10: no ratio between two campaigns


def test_too_many_invalid_attempts_or_a_pilot_is_not_a_result(tmp_path):
    campaign(tmp_path, "a", full({"pp512": 20.0, "tg128": 3.0, "tg128@d2048": 2.0}), bad=70, boots=("b1", "b2"))
    config(tmp_path, "a")
    d = report.gather(tmp_path)
    assert not report.validity(d)["complete"] and "span a reboot" in report.results_md(d)
    campaign(tmp_path, "p", full({"pp512": 1.0}), kind="pilot")
    config(tmp_path, "p")
    with pytest.raises(ValueError, match="never reported"):
        report.gather(tmp_path)


def test_the_kv_cache_counts_at_depth_only(tmp_path):
    campaign(tmp_path, "a", full({"tg128": 3.0, "tg128@d2048": 3.0}))
    config(tmp_path, "a")
    d = report.gather(tmp_path)
    for m in report.MODELS:
        shallow, at_depth = (report.ceiling_pct(d, "pinfer", m, t, 1) for t in ("tg128", "tg128@d2048"))
        assert at_depth - shallow == pytest.approx(100 * 3.0 * 0.2422 / 13.0, rel=0.001)  # 242.2 MB per token
        assert shallow == pytest.approx(100 * 3.0 * report.STREAMED[m] / 1e9 / 13.0)
    # The figure's points and the table say the same: share of the ceiling = y / (x * bandwidth), up to the
    # tokenizer bytes in STREAMED.
    for p in report.points(d):
        m = p["label"].split()[0].lower() + "-" + p["label"].split()[1].lower()
        assert 100 * p["y"] / p["x"] / 13.0 == pytest.approx(report.ceiling_pct(d, p["engine"], m, p["label"].split()[2], p["t"]), rel=0.04)
    assert "KV cache" in report.roofline_md(d) and "KV cache" in report.readme_table(d)


def test_the_prompt_block_comes_from_the_runs(tmp_path):
    campaign(tmp_path, "a", full({"pp512": 20.0}))
    config(tmp_path, "a")
    p = tmp_path / "data" / "raw" / "a" / "runs.jsonl"

    def blocking(*by_run):
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        for i, r in enumerate(r for r in rows if r["engine"] == "pinfer"):
            r["results"][0]["raw"] = {"gemm_blocking": by_run[i % len(by_run)]}
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return report.gather(tmp_path)

    d = blocking("1,2,128,96")
    assert report.nc(d) == 128
    assert {round(p["x"], 6) for p in report.points(d) if "Q8_0" in p["label"]} == {round(64 / 34 * 128, 6)}
    assert "once per 128 tokens" in report.roofline_md(d) and "KV cache" not in report.roofline_md(d)
    with pytest.raises(ValueError, match="different prompt blockings"):
        report.nc(blocking("1,2,128,96", "1,2,64,64"))


def test_blocks_keep_their_own_ceilings_and_invalid_share(tmp_path):
    speeds = full({"pp512": 20.0, "tg128": 3.0})
    a = {k: v for k, v in speeds.items() if "1.7b" in k[1]}
    b = {k: v for k, v in speeds.items() if "0.6b" in k[1]}
    campaign(tmp_path, "a", a, read=13.0)
    campaign(tmp_path, "b", b, read=6.5, bad=60, boots=("b2",))  # 60 of 300 in b, but only 60 of 540 in all
    config(tmp_path, "a", "b")
    d = report.gather(tmp_path)
    want = 100 * 3.0 * report.STREAMED["qwen3-0.6b-q8_0"] / 1e9 / 6.5
    assert report.ceiling_pct(d, "pinfer", "qwen3-0.6b-q8_0", "tg128", 1) == pytest.approx(want, rel=0.01)
    v = report.validity(d)
    assert v["share"] == {"a": 0.0, "b": pytest.approx(0.2)} and v["invalid"] == pytest.approx(0.2)
    assert "span a reboot" not in report.results_md(d)  # one boot each


def test_missing_end_ceilings_are_named(tmp_path):
    campaign(tmp_path, "a", full({"pp512": 20.0, "tg128": 3.0, "tg128@d2048": 2.0}), cut=True)
    config(tmp_path, "a")
    d = report.gather(tmp_path)
    assert not report.validity(d)["complete"] and "Ceilings missing:** a s01 (end)" in report.results_md(d)


@pytest.mark.parametrize("text", ["45 tokens/s", "3.5 times", "30 percent", "12 MiB", "80 ms", "twice", "It is faster", "a 2-times gain"])
def test_measured_wordings_are_found(text):
    assert claims.MEASURED.search(text)


def test_a_wide_tolerance_or_a_repeated_text_fails(repo):
    c = report.tomllib.loads((repo / "claims.toml").read_text(encoding="utf-8"))["claim"][0]
    edit(repo / "claims.toml", f"tol = {c['tol']}", "tol = 10")
    edit(repo / "README.md", "## Licence", f"The 0.6B model runs at {c['text']}.\n\n## Licence")
    errors = claims.check(repo)
    assert any("half the last printed digit" in e for e in errors) and any("found 2 times" in e for e in errors)


def test_a_cell_in_two_campaigns_is_refused(tmp_path):
    for n in "ab":
        campaign(tmp_path, n, full({"pp512": 20.0}))
    config(tmp_path, "a", "b")
    with pytest.raises(ValueError, match="also in another campaign"):
        report.gather(tmp_path)


def test_ceiling_shares():
    # 1.7B: 2 x 1409.3 M weights per token; the profiler counts the same (M7 window 1, proj_qkv 240518168576 / 512).
    assert report.layer_weights("qwen3-1.7b-q8_0") == 1_409_286_144
    assert 2 * 28 * (2048 * 2048 + 2 * 2048 * 1024) == 240_518_168_576 // 512
    assert report.layer_weights("qwen3-0.6b-q4_0") == 440_401_920


def test_profile_and_load_logs(tmp_path):
    rec = {"tool": "pinfer prof", "test": "pp512"}
    log = tmp_path / "x.log"
    line = json.dumps(rec, separators=(",", ":"))
    log.write_text(f"prof model=qwen3-0.6b-q4_0 T=2\n{line}\nflags: q=q8_0 T=4 prof\n{line}\n")
    assert [m for m, _ in report.read_prof_log(log)] == ["qwen3-0.6b-q4_0", "qwen3-1.7b-q8_0"]


def test_the_figures_show_the_numbers_of_the_tables(repo):
    f, svg = report.facts(report.gather(repo)), {x: (repo / x).read_text(encoding="utf-8") for x in FIGURES}
    for x in svg.values():
        ElementTree.fromstring(x)
    best = max(f[f"tok_s/pinfer/qwen3-1.7b-q4_0/pp512/T{t}"] for t in report.THREADS)
    assert f">{best:.1f}</text>" in svg["docs/fig-threads.svg"]
    rows = json.loads((repo / "data/derived/m8-quality/quality.json").read_text(encoding="utf-8"))["rows"]
    assert all(f"{r['ppl']['ratio']:.5f}</text>" in svg["docs/fig-perplexity.svg"] for r in rows)
    # Each bar of the time split adds up to the whole run.
    shares = [float(x) for x in re.findall(r": ([\d.]+) %</title>", svg["docs/fig-time.svg"])]
    assert len(shares) == 24 and all(abs(sum(shares[i:i + 3]) - 100) < 0.2 for i in range(0, 24, 3))


def test_changed_data_of_the_four_thread_test_fails(repo):
    p = repo / "data" / "raw" / "explore-llama-pieces" / "runs.jsonl"
    runs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    for r in runs:
        if r.get("engine") == "llama-pieces-16":
            r["results"][0]["avg_ts"] *= 1.02
    p.write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
    bad = {e.split()[1].rstrip(":") for e in claims.check(repo) if e.startswith("claim ")}
    assert bad == {"pieces-after", "pieces-lead-main"} | {f"post-pieces-{y}" for y in ("after", "lead-table", "lead-main")}


def test_no_readme_sentence_may_quote_the_engine_before(repo):
    """METHOD.md §13: the table shows the engine on main, so no sentence beside it may still quote the engine before."""
    assert "| 891e21e" not in (repo / "README.md").read_text(encoding="utf-8").split(report.BEGIN)[1].split(report.END)[0]
    f = report.facts(report.gather(repo))
    old = "ratio/qwen3-1.7b-q8_0/pp512/best"
    now, before = "1.57× llama.cpp for Q8_0", f"{f[old]:.2f}× llama.cpp for Q8_0"
    assert now != before
    # The older engine's number, right by its own campaign, in the README's sentence and in its claim.
    edit(repo / "README.md", now, before)
    edit_claim(repo, "q8-prefill-best", 'fact = "main_ratio/qwen3-1.7b-q8_0/pp512"', f'fact = "{old}"')
    edit_claim(repo, "q8-prefill-best", "value = 1.57", f"value = {f[old]:.2f}")
    edit_claim(repo, "q8-prefill-best", now, before)
    errors = claims.check(repo)
    assert len(errors) == 1 and f"the README's table shows the engine on main, but {old} is the engine before it" in errors[0]

