"""The A/B verdict of a binary needs that binary's own dumps."""

import json

import q4_ab

ROUNDS = 6


def log(gains, dumps=(), peak=70000):
    out = []
    for i in range(ROUNDS):
        for b, g in {"old": 1.0, **gains}.items():
            out.append(f"RUN stage=pp round={i} bin={b} model=1.7b-q4_0 T=4 start_mC=54000 peak_mC={peak} throttled=0x0 killed=0")
            out.append(json.dumps({"avg_ts": 80.0 * g * (1 + 0.001 * (i % 3))}))
    return "\n".join([*out, *dumps, "ALL DONE"])


def verdicts(tmp_path, capsys, *texts):
    paths = []
    for i, t in enumerate(texts):
        p = tmp_path / f"{i}.log"
        p.write_text(t, encoding="utf-8")
        paths.append(str(p))
    q4_ab.main(["q4_ab.py", *paths])
    out = capsys.readouterr().out.splitlines()
    return {ln.split(":")[0]: ln.split(": ")[1].startswith("KEEP") for ln in out if ln.startswith(("new: ", "big: "))}


def test_dumps_of_new_say_nothing_about_big(tmp_path, capsys):
    speed = log({"new": 1.03, "big": 1.05})
    first = "SAME 1.7b-q4_0 T=4 12 files"  # written before the script named the binary
    assert verdicts(tmp_path, capsys, speed) == {"new": False, "big": False}
    assert verdicts(tmp_path, capsys, speed, first) == {"new": True, "big": False}
    assert verdicts(tmp_path, capsys, speed, first, "SAME 1.7b-q4_0 T=4 12 files bin=big") == {"new": True, "big": True}


def test_one_different_dump_or_too_little_gain_refuses(tmp_path, capsys):
    dumps = "SAME m T=1 12 files bin=big\nDIFFERENT m T=4 bin=big\nSAME m T=1 12 files bin=new"
    assert verdicts(tmp_path, capsys, log({"new": 1.01, "big": 1.05}), dumps) == {"new": False, "big": False}


def test_hot_runs_give_no_verdict(tmp_path, capsys):
    dumps = "SAME m T=1 12 files bin=big\nSAME m T=1 12 files bin=new"
    assert verdicts(tmp_path, capsys, log({"new": 1.03, "big": 1.05}, peak=75000), dumps) == {"new": False, "big": False}
