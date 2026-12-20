#!/usr/bin/env python3
"""Builds analysis.json (everything the report draws) from the probe summaries, the per-puzzle records and the
training telemetry.

Statistics (all paired: two networks on the same 90,378 puzzles):
  top-1   b = puzzles only A solves, c = only B; McNemar z = (b - c) / sqrt(b + c).
  NLL     mean of the per-puzzle difference, standard error = sd / sqrt(n).
  pElo    the probe's maximum-likelihood rating E solves sum_i p_i(E) = solves, p_i(E) = 1 / (1 + 10^((R_i - E)/400))
          (LichessProbeHistory.mlePuzzleElo). Linearising at E: dE = (solves_A - solves_B) / D, D = sum_i p_i'(E),
          p' = ln10/400 * p(1 - p); its standard error is sqrt(b + c - (b - c)^2 / n) / D. The pElo difference itself
          is always the two probes' own values.
Usage: analyze.py
"""
import array, json, math, os, re, struct, sys
sys.path.insert(0, "/Users/andrew/cursor/drews-chess-machine/scripts")
import dcm_arch

X = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(X)
POSITIONS = os.environ.get("DCM_PROBE_POSITIONS", os.path.expanduser("~/Library/Application Support/DrewsChessMachine/ProbePositions"))
SUPPORT = os.path.expanduser("~/Library/Application Support/DrewsChessMachine")
MODELS = os.path.join(SUPPORT, "Models")
PUZZLES = json.load(open(os.path.join(SUPPORT, "OpsScripts", "lichess_probes_large.json")))["puzzles"]
N = len(PUZZLES)
RATINGS = [p["rating"] for p in PUZZLES]
THEMES = [p["theme"] for p in PUZZLES]
RATING_BINS = [(0, 1200), (1200, 1600), (1600, 2000), (2000, 2400), (2400, 4000)]
sys.path.insert(0, X)
from probe_all import RUNS, RAY_SETS, POC3_SETS, BASELINE_PAIR_BUILD   # one definition of the runs

LEGACY_BUILDS = {r[0]: r[2] for r in RUNS}


def mle_elo(ranks):
    target = sum(1 for r in ranks if r == 1)
    counts = {}
    for rt in RATINGS:
        counts[rt] = counts.get(rt, 0) + 1
    lo, hi = -1000.0, 4000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        s = sum(c / (1 + 10 ** ((rt - mid) / 400)) for rt, c in counts.items())
        lo, hi = (mid, hi) if s < target else (lo, mid)
    return (lo + hi) / 2


def elo_slope(e):
    counts = {}
    for rt in RATINGS:
        counts[rt] = counts.get(rt, 0) + 1
    total = 0.0
    for rt, c in counts.items():
        p = 1 / (1 + 10 ** ((rt - e) / 400))
        total += c * math.log(10) / 400 * p * (1 - p)
    return total


SHARED_STEPS = [90000, 113000, 515000]


def load_bin(run, step, variant, build):
    path = os.path.join(POSITIONS, run, f"{step}-{variant}-{build}.bin")
    if not os.path.exists(path):
        return None
    raw = open(path, "rb").read()
    ranks = array.array("H", raw[:2 * N])
    nlls = array.array("f", raw[2 * N:])
    assert len(ranks) == N and len(nlls) == N, path
    return ranks, nlls


def paired(a, b, elo_a, elo_b):
    """A vs B on the same puzzles; positive = A better."""
    ra, na = a
    rb, nb = b
    only_a = sum(1 for x, y in zip(ra, rb) if x == 1 and y != 1)
    only_b = sum(1 for x, y in zip(ra, rb) if y == 1 and x != 1)
    diffs = [y - x for x, y in zip(na, nb)]   # nll_B - nll_A: positive = A better
    mean = sum(diffs) / N
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (N - 1))
    disc = only_a + only_b
    d = elo_slope((elo_a + elo_b) / 2)
    return {"only_a": only_a, "only_b": only_b,
            "mcnemar_z": (only_a - only_b) / math.sqrt(disc) if disc else 0.0,
            "d_pelo": elo_a - elo_b, "d_pelo_se": math.sqrt(max(disc - (only_a - only_b) ** 2 / N, 0)) / d,
            "d_nll": mean, "d_nll_se": sd / math.sqrt(N)}


def breakdown(ranks):
    themes, bins = {}, {}
    for r, t, rt in zip(ranks, THEMES, RATINGS):
        th = themes.setdefault(t, [0, 0])
        th[1] += 1
        th[0] += r == 1
        for lo, hi in RATING_BINS:
            if lo <= rt < hi:
                b = bins.setdefault(f"{lo}-{hi}", [0, 0])
                b[1] += 1
                b[0] += r == 1
    return {"themes": themes, "rating_bins": bins}


def grouped_paired(a, b):
    """Per theme and rating bin: (only A solves, only B solves, puzzles) for A vs B on the same puzzles."""
    out = {"themes": {}, "rating_bins": {}}
    for x, y, t, rt in zip(a, b, THEMES, RATINGS):
        keys = [("themes", t)] + [("rating_bins", f"{lo}-{hi}") for lo, hi in RATING_BINS if lo <= rt < hi]
        for kind, k in keys:
            g = out[kind].setdefault(k, [0, 0, 0])
            g[2] += 1
            g[0] += x == 1 and y != 1
            g[1] += y == 1 and x != 1
    return out


def wide_pelo(path):
    try:
        r = json.loads(dcm_arch.read_header(path)[0]["__metadata__"]["dcm_test_set_results"])
        w = [t for t in r["sets"] if t["id"] == "lichess-wide"][0]
        return w.get("pelo"), w.get("nll")
    except Exception as e:   # recorded as missing, with the reason, never a value
        return None, f"unreadable: {e}"


def main():
    summaries = {}
    for f in os.listdir(os.path.join(X, "summaries")):
        for line in open(os.path.join(X, "summaries", f)):
            r = json.loads(line)
            summaries[(r["run"], r["step"], r["variant"], r["build"])] = r["probe"]
    legacy = {}
    for run, stem, build, sets, path in RUNS:
        if path and os.path.exists(path):
            for line in open(path):
                d = json.loads(line)
                legacy[(run, int(re.search(r"step(\d+)\.safetensors", d["model"]).group(1)))] = d

    # Check the per-puzzle records against the probes' own numbers.
    checked = 0
    for (run, step, variant, build), p in summaries.items():
        if checked >= 6:
            break
        rec = load_bin(run, step, variant, build)
        if rec:
            e = mle_elo(rec[0])
            assert abs(e - p["pElo"]) < 1e-6, (run, step, variant, e, p["pElo"])
            assert abs(sum(rec[1]) / N - p["nll"]) < 1e-5, (run, step, variant)
            checked += 1

    tele = json.load(open(os.path.join(X, "telemetry.json")))
    mx = {s: d for (r, s), d in legacy.items() if r == "rmxrv"}
    out = {"n_puzzles": N, "rating_bins": [f"{a}-{b}" for a, b in RATING_BINS], "runs": {}}
    for run, stem, build, sets, path in RUNS:
        if run == "rmxrv" or sets == "plain":   # the baseline and non-Engram runs have no memory to ablate
            continue
        steps = sorted({s for (r, s, v, b) in summaries if r == run})
        if not steps:   # a run whose first checkpoint isn't probed yet
            print(run, "no probes yet")
            continue
        rows = []
        for s in steps:
            intact = summaries.get((run, s, "intact", build)) or legacy.get((run, s))
            off = summaries.get((run, s, "off", build))
            row = {"step": s, "intact_pelo": intact and intact["pElo"], "intact_nll": intact and intact["nll"],
                   "intact_top1": intact and intact["argmaxCorrect"],
                   "off_pelo": off and off["pElo"], "off_nll": off and off["nll"], "off_top1": off and off["argmaxCorrect"],
                   "mxrv_pelo": mx[s]["pElo"] if s in mx else None, "mxrv_nll": mx[s]["nll"] if s in mx else None}
            ri = load_bin(run, s, "intact", build)
            ro = load_bin(run, s, "off", build)
            if ri and ro and intact and off:
                row["intact_vs_off"] = paired(ri, ro, intact["pElo"], off["pElo"])
            rm = load_bin("rmxrv", s, "intact", BASELINE_PAIR_BUILD)
            pm = summaries.get(("rmxrv", s, "intact", BASELINE_PAIR_BUILD))
            if ri and rm and pm:
                row["intact_vs_mxrv"] = paired(ri, rm, intact["pElo"], pm["pElo"])
                row["off_vs_mxrv"] = paired(ro, rm, off["pElo"], pm["pElo"]) if ro else None
                row["mxrv_pelo_same_build"] = pm["pElo"]
            if sets:
                sv = {}
                for name, _ in sets:
                    dp = summaries.get((run, s, f"drop-{name}", build))
                    op = summaries.get((run, s, f"only-{name}", build))
                    if not (dp and op):
                        continue
                    rd = load_bin(run, s, f"drop-{name}", build)
                    ro2 = load_bin(run, s, f"only-{name}", build)
                    sv[name] = {"drop_pelo": dp["pElo"], "drop_nll": dp["nll"], "only_pelo": op["pElo"], "only_nll": op["nll"],
                                "intact_vs_drop": paired(ri, rd, intact["pElo"], dp["pElo"]) if ri and rd else None,
                                "only_vs_off": paired(ro2, ro, op["pElo"], off["pElo"]) if ro2 and ro else None}
                if sv:
                    row["sets"] = sv
            path_s = os.path.join(MODELS, f"{stem}-step{s}.safetensors")
            row["wide_pelo"], row["wide_nll"] = wide_pelo(path_s)
            rows.append(row)
        final = steps[-1]
        fb = {}
        for label, key in (("intact", (run, final, "intact", build)), ("off", (run, final, "off", build))):
            rec = load_bin(*key)
            if rec:
                fb[label] = breakdown(rec[0])
        ri_f, ro_f = load_bin(run, final, "intact", build), load_bin(run, final, "off", build)
        if ri_f and ro_f:
            fb["intact_vs_off_groups"] = grouped_paired(ri_f[0], ro_f[0])
        pair_step = max((s for s in range(0, final + 1, 1000)
                         if load_bin("rmxrv", s, "intact", BASELINE_PAIR_BUILD)), default=None)
        if pair_step:
            fb["mxrv"] = breakdown(load_bin("rmxrv", pair_step, "intact", BASELINE_PAIR_BUILD)[0])
            fb["mxrv_step"] = pair_step
        out["runs"][run] = {"stem": stem, "build": build, "sets": [n for n, _ in sets] if sets else None,
                            "rows": rows, "final_step": final, "final_breakdown": fb,
                            "telemetry": {"replay": tele[run]["replay"], "engram": tele[run]["engram"]},
                            "params": (summaries.get((run, final, "intact", build)) or {}).get("params")}
        print(run, len(rows), "rows; final", final)
    mxsteps = sorted(mx)
    out["rmxrv"] = {"rows": [{"step": s, "pelo": mx[s]["pElo"], "nll": mx[s]["nll"], "top1": mx[s]["argmaxCorrect"]}
                             for s in mxsteps],
                    "telemetry": {"replay": tele["rmxrv"]["replay"]},
                    "params": mx[mxsteps[-1]]["params"]}
    # Steps every run that reached them shares (90,000: all five ray runs; 113,000: the three still training; 515,000:
    # file-every-block), each with its paired control: R-mxrv, trained without memory on the same batches, against
    # the run's memory-off network on the same puzzles.
    out["shared_breakdown"] = {}
    for s in SHARED_STEPS:
        mx_rec = load_bin("rmxrv", s, "intact", BASELINE_PAIR_BUILD)
        per_run = {}
        for run, stem, build, sets, path in RUNS:
            if run == "rmxrv" or run not in out["runs"]:
                continue
            ri, ro = load_bin(run, s, "intact", build), load_bin(run, s, "off", build)
            if ri and ro:
                per_run[run] = {"on_off": grouped_paired(ri[0], ro[0]),
                                "mxrv_off": grouped_paired(mx_rec[0], ro[0]) if mx_rec else None}
        if per_run:
            out["shared_breakdown"][str(s)] = per_run
    with open(os.path.join(X, "analysis.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("checked", checked, "per-puzzle records against their probes")


if __name__ == "__main__":
    main()
