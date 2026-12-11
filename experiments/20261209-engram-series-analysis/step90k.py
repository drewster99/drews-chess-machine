#!/usr/bin/env python3
"""Step-90,000 comparison of R-mxrv and the four ray runs that reached 90k (Rays, Rays-tall, Early rays-tall,
Rays-file). Every run trained on the same batches (batch hashes compared below), so differences are the network's.

Reads the probe summaries, the per-puzzle records (paired statistics, analyze.py's definitions), telemetry.json and
the checkpoints' lichess-wide test-set metadata. Writes step90k.json (everything the page draws) and prints tables.
Usage: step90k.py   (after probe_all.py and telemetry.py)
"""
import json, os, re, statistics as st, sys

X = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, X)
import analyze
from probe_all import RUNS, BASELINE_PAIR_BUILD

S = 90000
WINDOW = range(81000, S + 1, 1000)          # ten checkpoints ending at S
RAY_RUNS = ["rays", "rays-tall", "early-rays-tall", "rays-file"]
RUN_INFO = {r[0]: r for r in RUNS}


def summaries(run):
    d = {}
    for line in open(os.path.join(X, "summaries", f"{run}.jsonl")):
        r = json.loads(line)
        d[(r["step"], r["variant"], r["build"])] = r["probe"]
    return d


def mxrv_legacy():
    d = {}
    for line in open(RUN_INFO["rmxrv"][4]):
        r = json.loads(line)
        m = re.search(r"-step(\d+)\.safetensors$", r["model"])
        if m:
            d[int(m.group(1))] = r
    return d


def mean(values):
    v = [x for x in values if x is not None]
    return st.mean(v) if v else None


def main():
    tele = json.load(open(os.path.join(X, "telemetry.json")))
    mx = mxrv_legacy()
    mx_bin = analyze.load_bin("rmxrv", S, "intact", BASELINE_PAIR_BUILD)
    mx_pair = summaries("rmxrv")[(S, "intact", BASELINE_PAIR_BUILD)]
    assert mx_bin, "R-mxrv 90k per-puzzle record (same build as the ray runs) is missing"
    out = {"step": S, "window": [WINDOW[0], WINDOW[-1]], "runs": {}}

    for run in ["rmxrv"] + RAY_RUNS:
        _, stem, build, sets, _ = RUN_INFO[run]
        tel = tele[run]["replay"]
        o = {"stem": stem, "build": build,
             "batch_hash": tele[run]["batch_hash"].get(str(S)),
             "loss_line": tel.get(str(S)),
             "loss10": mean(tel.get(str(s), {}).get("loss") for s in WINDOW),
             "ploss10": mean(tel.get(str(s), {}).get("pLoss") for s in WINDOW),
             "vloss10": mean(tel.get(str(s), {}).get("vLoss") for s in WINDOW)}
        if run == "rmxrv":
            p = mx[S]
            o.update(large=p["pElo"], nll=p["nll"], top1=p["argmaxCorrect"] / p["n"], top5=p["top5Correct"] / p["n"],
                     params=p["params"], large10=mean(mx[s]["pElo"] for s in WINDOW if s in mx),
                     nll10=mean(mx[s]["nll"] for s in WINDOW if s in mx),
                     large_same_build=mx_pair["pElo"], nll_same_build=mx_pair["nll"],
                     breakdown=analyze.breakdown(mx_bin[0]))
            o["wide"], o["wide_nll"] = analyze.wide_pelo(p["model"])
            out["runs"][run] = o
            continue
        d = summaries(run)
        on = {s: d.get((s, "intact", build)) for s in WINDOW}
        off = {s: d.get((s, "off", build)) for s in WINDOW}
        p, q = on[S], off[S]
        assert p and q, (run, "90k intact/off probe missing")
        ri, ro = analyze.load_bin(run, S, "intact", build), analyze.load_bin(run, S, "off", build)
        o.update(large=p["pElo"], nll=p["nll"], top1=p["argmaxCorrect"] / p["n"], top5=p["top5Correct"] / p["n"],
                 off=q["pElo"], off_nll=q["nll"], params=p["params"],
                 large10=mean(x and x["pElo"] for x in on.values()), nll10=mean(x and x["nll"] for x in on.values()),
                 off10=mean(x and x["pElo"] for x in off.values()), off_nll10=mean(x and x["nll"] for x in off.values()),
                 n10=sum(1 for x in on.values() if x),
                 intact_vs_off=analyze.paired(ri, ro, p["pElo"], q["pElo"]),
                 intact_vs_mxrv=analyze.paired(ri, mx_bin, p["pElo"], mx_pair["pElo"]),
                 off_vs_mxrv=analyze.paired(ro, mx_bin, q["pElo"], mx_pair["pElo"]),
                 groups_vs_mxrv=analyze.grouped_paired(ri[0], mx_bin[0]),
                 breakdown=analyze.breakdown(ri[0]))
        o["wide"], o["wide_nll"] = analyze.wide_pelo(os.path.join(analyze.MODELS, f"{stem}-step{S}.safetensors"))
        e = tele[run]["engram"].get(str(S), {})
        o["contrib"], o["gate_mean"] = e.get("contrib"), e.get("gate_mean")
        if isinstance(sets, list):
            sv = {}
            for name, _ in sets:
                dp, op = d.get((S, f"drop-{name}", build)), d.get((S, f"only-{name}", build))
                if dp and op:
                    rd = analyze.load_bin(run, S, f"drop-{name}", build)
                    rn = analyze.load_bin(run, S, f"only-{name}", build)
                    sv[name] = {"drop": dp["pElo"], "only": op["pElo"],
                                "intact_vs_drop": analyze.paired(ri, rd, p["pElo"], dp["pElo"]),
                                "only_vs_off": analyze.paired(rn, ro, op["pElo"], q["pElo"])}
            o["sets"] = sv
        out["runs"][run] = o

    # Trajectory: pElo minus R-mxrv's at the same step, every 1,000 steps to S.
    traj = {}
    for run in RAY_RUNS:
        d = summaries(run)
        build = RUN_INFO[run][2]
        rows = []
        for s in range(1000, S + 1, 1000):
            a, b = d.get((s, "intact", build)), d.get((s, "off", build))
            if a and s in mx:
                rows.append([s, a["pElo"] - mx[s]["pElo"], b and b["pElo"] - mx[s]["pElo"]])
        traj[run] = rows
    out["trajectory_vs_mxrv"] = traj
    out["mxrv_pelo"] = [[s, mx[s]["pElo"]] for s in sorted(mx) if s <= S]
    with open(os.path.join(X, "step90k.json"), "w") as f:
        json.dump(out, f, indent=1)

    hashes = {r: o["batch_hash"] for r, o in out["runs"].items()}
    print("batch hash at 90k:", hashes, "identical" if len(set(hashes.values())) == 1 else "DIFFER")
    for r, o in out["runs"].items():
        print(r, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
                  if k in ("large", "nll", "top1", "top5", "off", "off_nll", "large10", "off10", "nll10", "off_nll10",
                           "wide", "wide_nll", "loss10", "ploss10", "vloss10", "contrib", "gate_mean", "params",
                           "large_same_build")})
        for k in ("intact_vs_off", "intact_vs_mxrv", "off_vs_mxrv"):
            if k in o:
                v = o[k]
                print(f"   {k}: dElo {v['d_pelo']:+.1f}±{v['d_pelo_se']:.1f} z {v['mcnemar_z']:+.2f} "
                      f"dNLL×1000 {1000 * v['d_nll']:+.2f}±{1000 * v['d_nll_se']:.2f}")
        for n, v in o.get("sets", {}).items():
            print(f"   {n}: drop {v['drop']:.1f} only {v['only']:.1f}  "
                  f"intact-drop {v['intact_vs_drop']['d_pelo']:+.1f}±{v['intact_vs_drop']['d_pelo_se']:.1f}  "
                  f"only-off {v['only_vs_off']['d_pelo']:+.1f}±{v['only_vs_off']['d_pelo_se']:.1f}")


if __name__ == "__main__":
    main()
