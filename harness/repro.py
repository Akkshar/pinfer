"""The two calculating steps of harness/repro.sh. Standard library only (Python 3.11+), so a bare Pi can run it.

    repro.py cells                                        the published cells that can be repeated
    repro.py spec CELL N NAME BIN LLAMA MODELS            a campaign spec for one cell, on stdout
    repro.py need CELL                                    shell variables: model file, its sha256, llama.cpp build
    repro.py compare CELL N RUNS_DIR                      the repeated ratio beside the published one

CELL is <model>/<test>, for example qwen3-1.7b-q4_0/tg128. docs/repro-cells.json, written by report.py from the
published data, names each cell's campaign, thread counts, ratio and interval. The gates, engine arguments and CPU sets
come from that campaign's own spec, so the repeat measures the same thing in the same way.
"""

from __future__ import annotations

import json
import random
import shlex
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 10_000


def published(cell: str, root: Path = ROOT) -> dict:
    cells = json.loads((root / "docs" / "repro-cells.json").read_text(encoding="utf-8"))
    if cell not in cells:
        raise SystemExit(f"unknown cell {cell}; one of: {', '.join(cells)}")
    return cells[cell]


def base(p: dict, cell: str, root: Path = ROOT) -> tuple[dict, dict, dict]:
    """(the published campaign's spec, its engines by name, the cell's model)."""
    s = tomllib.loads((root / "campaigns" / f"{p['campaign']}.toml").read_text(encoding="utf-8"))
    return s, {e["name"]: e for e in s["engine"]}, next(m for m in s["model"] if m["name"] == cell.split("/")[0])


def toml(v) -> str:
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {toml(x)}" for k, x in v.items()) + " }"
    if isinstance(v, list):
        return "[" + ", ".join(map(toml, v)) + "]"
    return json.dumps(v)


def spec(cell: str, n: int, name: str, bin_dir: str, llama_dir: str, models: str, root: Path = ROOT) -> str:
    p = published(cell, root)
    s, engines, model = base(p, cell, root)
    old = s["campaign"]
    # Both tests stay in, as in the published runs: the prompt test warms the chip before the generation test.
    parts = [
        ("[campaign]", {
            "name": name, "kind": "pilot", "description": f"repeat of {cell} from {p['campaign']}", "n": n,
            **{k: old[k] for k in ("order_seed", "run_timeout_s", "max_attempts", "session_warmups")},
            "max_block_minutes": max(60, 5 * n),
        }),
        ("[gates]", s["gates"]),
        ("[matrix]", {"threads": sorted({p["pinfer_t"], p["llama_t"]}), "tests": s["matrix"]["tests"], "cpusets": s["matrix"]["cpusets"]}),
    ]
    where = {p["llama"]: f"{llama_dir}/bin/llama-bench", "pinfer": f"{bin_dir}/pinfer-bench"}
    for e, path in where.items():
        parts.append(("[[engine]]", engines[e] | {"bin": path, "build": "built by harness/repro.sh"}))
    parts.append(("[[model]]", model | {"file": f"{models}/{Path(model['file']).name}"}))
    return "\n".join(f"{head}\n" + "".join(f"{k} = {toml(v)}\n" for k, v in body.items()) for head, body in parts)


def need(cell: str, root: Path = ROOT) -> str:
    p = published(cell, root)
    m = base(p, cell, root)[2]
    v = {"MODEL_FILE": Path(m["file"]).name, "MODEL_SHA": m["sha256"], "LLAMA_BUILD": p["llama"].removeprefix("llama-")}
    return "\n".join(f"{k}={shlex.quote(x)}" for k, x in v.items())


def interval(a: list[float], b: list[float]) -> tuple[float, float]:
    """95 % bootstrap interval of the ratio of medians, as in the published tables."""
    rng = random.Random(20261224)
    r = sorted(median(rng.choices(a, k=len(a))) / median(rng.choices(b, k=len(b))) for _ in range(RESAMPLES))
    return r[int(0.025 * RESAMPLES)], r[int(0.975 * RESAMPLES)]


def compare(cell: str, n: int, runs_dir: Path, root: Path = ROOT) -> tuple[bool, str]:
    """(reproduced, report). Reproduced means: n valid runs of each engine, and a ratio inside the published interval."""
    p = published(cell, root)
    model, test = cell.split("/")
    speed, seen, bad = defaultdict(list), set(), Counter()
    for line in (runs_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {"warmup": True}
        if r.get("warmup") or r["model"] != model or (r.get("measure") or {}).get("stopped"):
            continue
        if not r["verdict"]["valid"]:
            bad.update(r["verdict"].get("reasons", []))
        elif r["run_id"] not in seen:
            seen.add(r["run_id"])
            speed[r["engine"], r["threads"]] += [x["avg_ts"] for x in r["results"] if x["test"] == test]
    a, b = speed["pinfer", p["pinfer_t"]], speed[p["llama"], p["llama_t"]]
    out = [f"{cell}: pinfer on {p['pinfer_t']} thread(s), llama.cpp ({p['llama']}) on {p['llama_t']}"]
    if bad:
        out.append(f"rejected runs: {dict(bad)}")
    if min(len(a), len(b)) < n:
        return False, "\n".join([*out, f"NOT FINISHED: {len(a)} and {len(b)} valid runs, {n} needed of each"])
    ratio, (lo, hi) = median(a) / median(b), interval(a, b)
    ok = p["lo"] <= ratio <= p["hi"]
    out += [
        f"{'':<11}{'pinfer tok/s':>13}{'llama tok/s':>13}{'ratio':>8}  95 % interval",
        f"{'published':<11}{p['pinfer_tok_s']:>13.2f}{p['llama_tok_s']:>13.2f}{p['ratio']:>8.3f}  {p['lo']:.3f} to {p['hi']:.3f}  ({p['campaign']})",
        f"{'here':<11}{median(a):>13.2f}{median(b):>13.2f}{ratio:>8.3f}  {lo:.3f} to {hi:.3f}  (N = {len(a)} and {len(b)})",
    ]
    if ok:
        out.append("REPRODUCED: the ratio measured here is inside the published interval")
    elif lo <= p["hi"] and p["lo"] <= hi:
        out.append("NOT REPRODUCED by the strict rule: the ratio is outside the published interval, although the two intervals overlap")
    else:
        out.append("NOT REPRODUCED: the two intervals do not overlap")
    return ok, "\n".join(out)


def main(argv: list[str]) -> int:
    match argv:
        case ["cells"]:
            print("\n".join(json.loads((ROOT / "docs" / "repro-cells.json").read_text(encoding="utf-8"))))
        case ["spec", cell, n, name, bin_dir, llama_dir, models]:
            print(spec(cell, int(n), name, bin_dir, llama_dir, models), end="")
        case ["need", cell]:
            print(need(cell))
        case ["compare", cell, n, runs]:
            ok, text = compare(cell, int(n), Path(runs))
            print(text)
            return 0 if ok else 1
        case _:
            print(__doc__, file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
