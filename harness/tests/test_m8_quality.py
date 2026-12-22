"""M8 analysis: parsing both engines' per-chunk output and the equivalence rule."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m8_quality as m8  # noqa: E402

N = 584


def write_llama(path, nll, final=True):
    run = np.cumsum(nll) / np.arange(1, len(nll) + 1)
    rows = [f"{i // 4 * 4 * 512:8d}  {np.exp(r):.4f}  {r:4f}  {0.01:4f}" for i, r in enumerate(run)]
    text = f"0.01 I perplexity: calculating perplexity over {len(nll)} chunks, n_ctx=512, batch_size=2048, n_seq=4\n"
    text += "0.02 I perplexity: 10.00 seconds per pass - ETA 1.00 minutes\n" + "\n".join(rows) + "\n"
    path.write_text(text + (f"0.03 I Final estimate: PPL = {np.exp(run[-1]):.4f} +/- 0.10000\n" if final else ""))


def write_pinfer(path, nll, model):
    head = {"id": {"model": model, **m8.PPL_IDENT}, "run": {"threads": 4}}
    rows = [f"{i}\t255\t{float(x) * 255!r}\t{float(x) ** 2 * 300!r}\t8.000" for i, x in enumerate(nll)]
    rows.insert(5, "# resumed at chunk 5 {}")
    path.write_text("\n".join(["# pinfer-ppl 1", "# " + json.dumps(head), "chunk\ttokens\tnll_sum\tnll2_sum\tseconds", *rows]) + "\n")


def data(shift, sd=0.01):
    rng = np.random.default_rng(1)
    a = rng.normal(2.7, 0.4, N)
    return a, a + shift + rng.normal(0, sd, N)


def test_per_chunk_nll_survives_the_running_mean(tmp_path):
    a, b = data(0.0)
    write_llama(tmp_path / "l", a)
    write_pinfer(tmp_path / "p", b, "m")
    la, _ = m8.llama_chunks(tmp_path / "l")
    pb, _, ppl = m8.pinfer_chunks(tmp_path / "p")
    assert np.abs(la - a).max() < 1e-3 and abs(la.mean() - a.mean()) < 1e-6
    assert np.abs(pb - b).max() < 1e-12
    assert ppl[0] == pytest.approx(np.exp(b.mean()))


def test_unfinished_or_plain_llama_logs_are_refused(tmp_path):
    write_llama(tmp_path / "l", data(0)[0], final=False)
    with pytest.raises(SystemExit):
        m8.llama_chunks(tmp_path / "l")
    (tmp_path / "plain").write_text(
        "calculating perplexity over 2 chunks, n_ctx=512, batch_size=2048, n_seq=4\n[1]11.4,[2]15.0,\nFinal estimate: PPL = 15.0 +/- 0.5\n"
    )
    with pytest.raises(SystemExit):
        m8.llama_chunks(tmp_path / "plain")


@pytest.mark.parametrize(
    ("shift", "sd", "passes", "has_one"),
    [
        (0.0, 0.01, True, True),
        (0.002, 0.01, True, False),  # a real but harmless 0.2 %
        (0.0048, 0.01, False, False),  # point estimate inside the margin, CI not
        (0.01, 0.01, False, False),
        (0.0, 0.2, False, True),  # too noisy to show equivalence
    ],
)
def test_the_whole_interval_must_be_inside(shift, sd, passes, has_one):
    d = np.random.default_rng(3).normal(0, sd, N)
    e = m8.equivalence(d - d.mean() + shift)
    assert (e["pass"], e["ci_contains_1"]) == (passes, has_one)
    assert e["ratio"] == pytest.approx(np.exp(shift))
    assert e == m8.equivalence(d - d.mean() + shift)


ROWS = "chunk   PPL   KL Divergence   Same top p\n" + "".join(f"  {i:2}      12.6730 ±    3.2055\n" for i in range(1, 41))
STATS = """tokens: the first 20480 of 299078 equal the base file's
Mean PPL(Q)                   : 15.0 ± 0.5
Mean PPL(base)                : 14.9 ± 0.5
Mean    KLD: {kld} ± 0.0001
Same top p: {top} ± 0.2 %
"""


STEPS = ("kld-llama-f16", "kld-pinfer-f16", "kld-pinfer-llama", "kld-floor", "ppl-llama", "ppl-pinfer")


def start(c, q="q8_0"):
    return f"2026-12-22T18:00:00Z block {q} start, deadline x, pinfer {c * 40}, kernel k\n"


def done(*steps):
    return "".join(f"2026-12-22T18:00:00Z {s}: rc=0, 9 s\n" for s in steps)


def campaign(root, shift=0.0, g1=1.0):
    for q in m8.QUANTS:
        d = root / q
        d.mkdir(parents=True)
        a, b = data(shift)
        write_llama(d / "ppl-llama.log", a)
        write_pinfer(d / "ppl-pinfer.tsv", b, f"qwen3-1.7b-{q}.gguf")
        for name, kld, top in [
            (f"llama-{q}-vs-f16", 0.003, 97.0),
            (f"pinfer-{q}-vs-f16", 0.003 * g1, 97.0),
            (f"pinfer-{q}-vs-llama-{q}", 0.002, 98.0),
            ("llama-nofa-vs-llama-fa", 0.002, 98.0),
        ]:
            (d / f"{name}.log").write_text(ROWS + STATS.format(kld=kld, top=top), encoding="utf-8")
            if name.startswith("pinfer"):
                base = "1.7b-f16.kld" if name.endswith("f16") else f"1.7b-{q}.kld"
                ident = {**m8.KLD_IDENT, "model": f"qwen3-1.7b-{q}.gguf", "base": base}
                (d / f"{name}.json").write_text(json.dumps({**ident, "chunks": 40, "summary": {"count": 10200}}))
        (d / "block.log").write_text(start("a", q) + done("kld-base") + start("b", q) + done(*STEPS))
        (d / "health-1.txt").write_text("# epoch temp throttled clock\n1 61.0 0x0 2400000000\n2 63.5 0x0 2400000000\n")


def test_table_passes_and_fails(tmp_path):
    campaign(tmp_path / "ok")
    assert m8.main(["table", str(tmp_path / "ok"), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out/quality.md").read_text(encoding="utf-8")
    assert "D3 verdict: PASS" in text and "peak 63.5 °C (0 above the 75 °C gate), throttle bits 0x0" in text
    assert "speed figures" not in text
    campaign(tmp_path / "ppl", shift=0.01)
    assert m8.main(["table", str(tmp_path / "ppl"), "--out", str(tmp_path / "out")]) == 1
    campaign(tmp_path / "kld", g1=1.06)
    assert m8.main(["table", str(tmp_path / "kld"), "--out", str(tmp_path / "out")]) == 1


def test_health_counts_active_soft_limit_and_says_so(tmp_path):
    campaign(tmp_path / "hot")
    rows = "1 74.0 0x0 2400000000\n2 81.8 0x80008 2366000000\n3 80.0 0x80000 2400000000\n"
    for h in (tmp_path / "hot").glob("*/health-1.txt"):
        h.write_text("# epoch temp throttled clock\n" + rows)
        (h.parent / "pace-1.log").write_text(
            "t pace start: pause at 78000, continue at 68000\nt pause pid 9 at 78.1 C\n"
            "t resume pid 9 at 67.9 C after 100.500 s\nt pause pid 9 at 78.0 C\n"
            "t resume pid 9 at 68.0 C after 80.000 s\nt pace end: 2 pauses, 180 s paused of 900 s\n"
        )
    assert m8.main(["table", str(tmp_path / "hot"), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out/quality.md").read_text(encoding="utf-8")
    assert "(2 above the 75 °C gate), throttle bits 0x80008; soft temperature limit active in 1 samples" in text
    assert "hard throttling in 0; lowest clock 2.366 GHz" in text
    assert "paused 2 times to cool down, 3 min in all" in text
    assert "none of their timings may be used as speed figures" in text


def test_cut_off_kld_run_is_refused(tmp_path):
    campaign(tmp_path / "ok")
    assert m8.main(["table", str(tmp_path / "ok"), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out/quality.md").read_text(encoding="utf-8")
    assert "pinfer vs llama.cpp 40, floor 40; perplexity llama.cpp 584, pinfer 584" in text
    for name in ("llama-q4_0-vs-f16.log", "llama-nofa-vs-llama-fa.log"):
        f = tmp_path / "ok/q4_0" / name
        full = f.read_text(encoding="utf-8")
        f.write_text(full.replace("  40      12.6730", "  xx      12.6730"), encoding="utf-8")
        with pytest.raises(SystemExit, match="expected in each"):
            m8.main(["table", str(tmp_path / "ok"), "--out", str(tmp_path / "out")])
        f.write_text(full, encoding="utf-8")


def test_commits_are_those_that_ran_pinfer(tmp_path):
    f = tmp_path / "block.log"
    # an earlier build that ran only llama.cpp steps doesn't count
    f.write_text(start("a") + done("kld-base") + start("b") + done(*STEPS))
    assert m8.pinfer_commits(f) == {"b" * 40}
    f.write_text(start("a") + done(*STEPS[:2]) + start("b") + done(*STEPS[2:]))
    assert m8.pinfer_commits(f) == {"a" * 40, "b" * 40}
    # eval ppl was cut off under b and resumed under c
    f.write_text(start("b") + done(*STEPS[:5]) + start("c") + done("ppl-pinfer"))
    assert m8.pinfer_commits(f) == {"b" * 40, "c" * 40}
    f.write_text(start("b") + done(*STEPS[:5]))
    with pytest.raises(SystemExit, match="ppl-pinfer"):
        m8.pinfer_commits(f)


def edit(name, a, b):
    def go(root):
        f = root / "q4_0" / name
        text = f.read_text(encoding="utf-8")
        assert a in text
        f.write_text(text.replace(a, b), encoding="utf-8")

    return go


@pytest.mark.parametrize(
    "spoil",
    [
        edit("ppl-pinfer.tsv", '"isa": "dotprod"', '"isa": "scalar"'),
        edit("ppl-pinfer.tsv", '"kv": "f16"', '"kv": "f32"'),
        edit("ppl-pinfer.tsv", m8.TOKENS_FNV, "0"),
        edit("pinfer-q4_0-vs-f16.json", "1.7b-q4_0.gguf", "0.6b-q4_0.gguf"),
        edit("pinfer-q4_0-vs-llama-q4_0.json", "1.7b-q4_0.kld", "1.7b-f16.kld"),
        edit("block.log", "b" * 40, "c" * 40),
    ],
)
def test_wrong_setup_is_refused_and_leaves_no_old_verdict(tmp_path, spoil):
    campaign(tmp_path / "raw")
    args = ["table", str(tmp_path / "raw"), "--out", str(tmp_path / "out")]
    assert m8.main(args) == 0
    assert f"pinfer commit `{'b' * 40}`" in (tmp_path / "out/quality.md").read_text(encoding="utf-8")
    spoil(tmp_path / "raw")
    with pytest.raises(SystemExit):
        m8.main(args)
    assert not list((tmp_path / "out").iterdir())


def test_missing_and_empty_health_files_are_named(tmp_path):
    campaign(tmp_path / "raw")
    (tmp_path / "raw/q8_0/health-1.txt").unlink()
    (tmp_path / "raw/q4_0/health-0.txt").write_text("# epoch temp throttled clock\n")
    assert m8.main(["table", str(tmp_path / "raw"), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out/quality.md").read_text(encoding="utf-8")
    assert "qwen3-1.7b-q8_0: **no health samples**" in text and "`health-0.txt`: no samples." in text


def test_match_refuses_nan(tmp_path):
    a, b = data(0.0)
    b[7] = np.nan
    write_llama(tmp_path / "l", a)
    write_pinfer(tmp_path / "p", b, "m")
    with pytest.raises(SystemExit, match="not finite"):
        m8.main(["match", str(tmp_path / "l"), str(tmp_path / "p")])
