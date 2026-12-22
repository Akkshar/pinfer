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
    head = {"id": {"model": model}, "run": {"threads": 4}}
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
                (d / f"{name}.json").write_text('{"chunks": 40, "summary": {"count": 10200}}')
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
