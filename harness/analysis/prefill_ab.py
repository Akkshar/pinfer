"""Summarise pi/prefill-ab.sh's log: medians, paired ratios, peaks, per-op times."""

import json
import statistics as st
import sys

RUN, runs = None, []
for line in open(sys.argv[1], encoding="utf-8"):
    if line.startswith("RUN "):
        head, args = line[4:].strip().split(" args=")
        RUN = dict(kv.split("=", 1) for kv in head.split()) | {"args": args, "json": []}
        runs.append(RUN)
    elif line.startswith("{") and RUN is not None:
        RUN["json"].append(json.loads(line))
    elif line.startswith(("SAME", "DIFF", "test result", "exit", "THROTTLE", "warning", "ALL DONE")):
        print(line.strip())
for r in runs:
    r["ok"] = int(r["peak_mC"]) < 75000 and r["throttled"] == "0x0" and r["killed"] == "0" and bool(r["json"])
    r["ts"] = next((j["avg_ts"] for j in r["json"] if "avg_ts" in j), None)
print(len(runs), "runs, not valid:", [(r["stage"], r["bin"], r["model"], r["peak_mC"]) for r in runs if not r["ok"]])
for stage in ("pp", "tg"):
    for m in dict.fromkeys(r["model"] for r in runs if r["stage"] == stage):
        g = {}
        for r in runs:
            if r["stage"] == stage and r["model"] == m and r["ok"]:
                g.setdefault(r["bin"], {})[r["round"]] = r
        for b, d in sorted(g.items(), key=lambda x: ["base", "rows", "attn"].index(x[0])):
            v = [r["ts"] for r in d.values()]
            q = [r["ts"] / g["base"][k]["ts"] for k, r in d.items() if k in g["base"]]
            pk = max(int(r["peak_mC"]) for r in d.values()) / 1000
            print(f"{stage} {m} {b:5} n={len(v)} median {st.median(v):7.2f} [{min(v):.2f}, {max(v):.2f}] tok/s "
                  f"ratio {st.median(q):.3f} [{min(q):.3f}, {max(q):.3f}] peak {pk:.1f} C")
OLD, NEW = sys.argv[2:4] if len(sys.argv) > 3 else ("attn", "dec")
for stage in ("dtg", "dpp", "ddeep"):
    for m, t in dict.fromkeys((r["model"], r["T"]) for r in runs if r["stage"] == stage):
        g = {}
        for r in runs:
            if (r["stage"], r["model"], r["T"]) == (stage, m, t) and r["ok"]:
                g.setdefault(r["bin"], {})[r["round"]] = r
        q = [d["ts"] / g[OLD][k]["ts"] for k, d in g.get(NEW, {}).items() if k in g.get(OLD, {})]
        for b, d in sorted(g.items()):
            v = [r["ts"] for r in d.values()]
            pk = max(int(r["peak_mC"]) for r in d.values()) / 1000
            print(f"{stage} {m} T={t} {b:5} n={len(v)} median {st.median(v):6.2f} [{min(v):.2f}, {max(v):.2f}] tok/s peak {pk:.1f} C"
                  + (f" {NEW}/{OLD} {st.median(q):.3f} [{min(q):.3f}, {max(q):.3f}]" if b == NEW and q else ""))
for stage in ("fpp", "ftg"):
    for m in dict.fromkeys(r["model"] for r in runs if r["stage"] == stage):
        g = {}
        for r in runs:
            if r["stage"] == stage and r["model"] == m and r["ok"]:
                g.setdefault(r["bin"], {})[r["round"]] = r
        for b, old in (("gaps", "gaps"), ("fma", "gaps"), ("fast", "fma"), ("fast", "gaps")):
            q = [r["ts"] / g[old][k]["ts"] for k, r in g.get(b, {}).items() if k in g.get(old, {})]
            if q:
                v = st.median(r["ts"] for r in g[b].values())
                print(f"{stage} {m} {b:4}/{old} n={len(q)} median {v:.2f} tok/s ratio {st.median(q):.3f} [{min(q):.3f}, {max(q):.3f}]")
for r in runs:
    if r["stage"] in ("deep", "deepprof", "prof", "dprof"):
        print(r["stage"], r["bin"], r["model"], "T=" + r["T"], "peak", int(r["peak_mC"]) / 1000, "ok", r["ok"], "tok/s", r["ts"])
        for j in r["json"]:
            if "ops" in j:
                w = j["wall_ticks"]
                ops = sorted(j["ops"], key=lambda o: -o["ticks"])
                print("  ", j.get("test"), f"{1e3 * w / j['hz']:.0f} ms for {j['tokens']} tokens:",
                      ", ".join(f"{o['name']} {1e3 * o['ticks'] / j['hz']:.0f} ({100 * o['ticks'] / w:.0f}%)" for o in ops[:12]))
