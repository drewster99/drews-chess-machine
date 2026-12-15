#!/usr/bin/python3
"""Phase 5 summaries (NETWORK_INSIGHT_PLAN.md phase 5).

usage:
  summarize.py stats <statistics folder>          F3: per site, dead / rarely-on / constant channels (all folds),
                                                  debiased linear CKA of every site against the next state site
                                                  on (position, square) rows, train fold
  summarize.py r7 <map folder>                    R7 product: per site, the units with the largest |mean| / std,
                                                  and the correlation of |mean| / std with each unit's zero-ablation cost
  summarize.py quiet <map folder>                 A5: cards, exact matches, unmatched, median Hamming distance per site
"""
import glob
import json
import math
import os
import sys

import numpy as np


def stats(folder):
    m = json.load(open(os.path.join(folder, "manifest.json")))
    data = os.path.join(folder, "stats.bin")

    def block(name, fold, site=None):
        b = next(b for b in m["blocks"] if b["name"] == name and b["fold"] == fold and b.get("site") == site)
        return np.fromfile(data, "<f8", b["count"], offset=8 * b["offset"]), b

    folds = ", ".join("%s %d" % (k, v["positions"]) for k, v in sorted(m["sample"]["folds"].items()))
    print(f"model {m['models'][0]['model_id']}, build {m['build']}, {m['sample']['positions']} positions "
          f"({folds}), chunk {m['chunk_positions']}")
    print("site | units | dead (max <= 0) | on < 1% | on > 99% | median fraction > 0 | median std | readback")
    agreements = {a["sites"][0]: a for a in m["agreements"]}
    for s in m["sites"]:
        name, units, squares = s["name"], s["units"], s["squares"]
        tot = {k: 0 for k in ["n"]}
        sums = {}
        for fold in ["train", "validation", "test"]:
            for key in ["sum", "sum_squares", "positive_count", "maximum"]:
                v, b = block(key, fold, name)
                v = v.reshape(units, squares)
                if key == "maximum":
                    sums[key] = v if key not in sums else np.maximum(sums[key], v)
                else:
                    sums[key] = sums.get(key, 0) + v
            tot["n"] += b["observations"]
        n = tot["n"] * squares
        frac = sums["positive_count"].sum(1) / n
        mean = sums["sum"].sum(1) / n
        std = np.sqrt(np.maximum(0, sums["sum_squares"].sum(1) / n - mean ** 2))
        dead = int((sums["maximum"].max(1) <= 0).sum())
        a = agreements[name]
        note = f"{a['solve_differences']} off" + (" (allowed)" if a["difference_allowed"] else "")
        print(f"{name} | {units} | {dead} | {int((frac < 0.01).sum())} | {int((frac > 0.99).sum())} | "
              f"{np.median(frac):.3f} | {np.median(std):.4f} | {note}")
    # Debiased linear CKA (Song et al. 2012 unbiased HSIC) from the train fold's (position, square) Gram.
    g, b = block("gram_square", "train")
    d = b["dimension"]
    g = g.reshape(d, d)
    nrows = g[0, 0]
    blocks = {(x["kind"], x["name"]): x for x in m["square_layout"]["blocks"]}

    def hsic(a, c):
        fa, fc = blocks[("site", a)], blocks[("site", c)]
        na, nc = blocks[("norm", a)]["offset"], blocks[("norm", c)]["offset"]
        sa = slice(fa["offset"], fa["offset"] + fa["width"])
        sc = slice(fc["offset"], fc["offset"] + fc["width"])
        xy = g[sa, sc]
        tr = (xy ** 2).sum() - g[na, nc]                      # tr(K~ L~)
        sx, sy = g[0, sa], g[0, sc]
        ka = (sx ** 2).sum() - g[0, na]                        # 1' K~ 1
        kc = (sy ** 2).sum() - g[0, nc]
        # 1' K~ L~ 1 = sx' XY sy - (Σ|x|²y)·sy - (Σ|y|²x)·sx + Σ|x|²|y|²
        kl = sx @ xy @ sy - g[na, sc] @ sy - g[nc, sa] @ sx + g[na, nc]
        n = nrows
        return (tr + ka * kc / ((n - 1) * (n - 2)) - 2 / (n - 2) * kl) / (n * (n - 3))

    names = [s["name"] for s in m["sites"] if s["squares"] == 64]
    print(f"\ndebiased linear CKA, train fold, {int(nrows)} (position, square) rows")
    states = [n for n in names if n.endswith(".state") or n in ("stem", "tower")]
    print("site | " + " | ".join(states))
    for a in names:
        row = []
        for c in states:
            v = hsic(a, c) / math.sqrt(hsic(a, a) * hsic(c, c))
            row.append(f"{v:.3f}")
        print(f"{a} | " + " | ".join(row))


def r7(folder):
    man = json.load(open(os.path.join(folder, "analysis/stats/manifest.json")))
    cost = {}
    for line in open(os.path.join(folder, "units.jsonl")):
        u = json.loads(line)
        if u["method"] == "zero":
            cost[u["unit"]] = u["lost"] - u["gained"]
    print(f"sample {man['payload']['sample']}")
    print("site | units | readback | top |mean|/std unit (ratio, mean, std, net lost) | Spearman(|mean|/std, net lost)")
    for e in man["payload"]["sites"]:
        f = json.load(open(os.path.join(folder, "analysis/stats", e["file"])))
        ratios = []
        for name, s in zip(f["unit_names"], f["summaries"]):
            r = abs(s["mean"]) / s["std"] if s["std"] > 0 else float("inf")
            ratios.append((r, name, s["mean"], s["std"]))
        ratios.sort(reverse=True)
        top = ratios[0]
        paired = [(r, cost[n]) for r, n, _, _ in ratios if n in cost and math.isfinite(r)]
        rho = float("nan")
        if len(paired) > 3:
            x = np.argsort(np.argsort([p[0] for p in paired]))
            y = np.argsort(np.argsort([p[1] for p in paired]))
            rho = float(np.corrcoef(x, y)[0, 1])
        rb = f["readback"]
        print(f"{f['site']} | {f['units']} | {rb['solve_differences']} off{' (allowed)' if rb['difference_allowed'] else ''} | "
              f"{top[1]} ({top[0]:.2f}, {top[2]:+.3f}, {top[3]:.3f}, {cost.get(top[1], 'n/a')}) | {rho:+.2f}")


def quiet(folder):
    man = json.load(open(os.path.join(folder, "analysis/stats/manifest.json")))
    print("site | channels | cards | exact neighbourhood | no match | median Hamming | max top-value difference")
    for e in man["payload"]["quiet_matches"]:
        f = json.load(open(os.path.join(folder, "analysis/stats", e["file"])))
        cards = [c for ch in f["channels"] for c in ch["cards"]]
        d = [c["hamming_distance"] for c in cards if c.get("match")]
        print(f"{f['site']} | {len(f['channels'])} | {len(cards)} | {sum(1 for x in d if x == 0)} | "
              f"{sum(1 for c in cards if not c.get('match'))} | {np.median(d) if d else 'n/a'} | {f['max_top_value_difference']}")


if __name__ == "__main__":
    {"stats": stats, "r7": r7, "quiet": quiet}[sys.argv[1]](sys.argv[2])
