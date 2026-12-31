#!/usr/bin/env python3
"""Final ranking: round-robin Elo (average 0) with 95% ranges from resampling each match's opening pairs, Stockfish scores, and how the puzzle measures rank the same 15."""
import json, math, pathlib, random, re, statistics, csv
here = pathlib.Path(__file__).resolve().parent
C = {c["run"]: c for c in json.loads((here / "competitors.json").read_text())}
runs = list(C)
read = lambda n: [json.loads(l) for l in (here / n).read_text().splitlines()]
pairs, sf = read("round_robin.jsonl"), {(s["network"], s["level"]): s for s in read("stockfish.jsonl")}
levels = ["elo1320", "elo1600", "elo1900", "nodes1", "nodes100"]
assert len(pairs) == 105 and len({frozenset((m["run_a"], m["run_b"])) for m in pairs}) == 105 and all(m["games"] == 400 and len(m["pair_scores"]) == 200 for m in pairs)
assert all((r, l) in sf for r in runs for l in levels)
index = {r: i for i, r in enumerate(runs)}
def rate(scores):
    n = len(runs); points = [0.0] * n
    for m, s in zip(pairs, scores):
        points[index[m["run_a"]]] += s; points[index[m["run_b"]]] += 1 - s
    v = [1.0] * n
    for _ in range(400):
        new = [points[i] / sum(1 / (v[i] + v[j]) for j in range(n) if j != i) for i in range(n)]
        mean = math.exp(sum(map(math.log, new)) / n); new = [x / mean for x in new]
        if max(abs(a / b - 1) for a, b in zip(new, v)) < 1e-7: break
        v = new
    return [400 * math.log10(x) for x in new]
elo = rate([m["score"] for m in pairs])
random.seed(1)
boot = [rate([statistics.fmean(random.choices(m["pair_scores"], k=200)) for m in pairs]) for _ in range(300)]
low, high = zip(*((sorted(b[i] for b in boot)[7], sorted(b[i] for b in boot)[292]) for i in range(len(runs))))
params = {k: v.get("params") for k, v in json.loads((here.parents[1] / "documentation/dashboards/registry.json").read_text())["runs"].items()}
order = sorted(runs, key=lambda r: -elo[index[r]])
total = {r: sum(m["score"] if m["run_a"] == r else 1 - m["score"] for m in pairs if r in (m["run_a"], m["run_b"])) / 14 for r in runs}
for k, r in enumerate(order, 1):
    i = index[r]
    print(f"{k:2} {r:<18} {elo[i]:+5.0f} ({low[i]:+.0f} to {high[i]:+.0f}) {100*total[r]:.1f}% params {params.get(r)} pElo {C[r]['pelo']:.1f} #{runs.index(r)+1} nll {C[r]['nll']:.3f} | " + " ".join(f"{100*sf[r,l]['score']:.1f}" for l in levels))
rank = lambda xs: [sorted(xs).index(x) for x in xs]
def spearman(a, b): return statistics.correlation(rank(a), rank(b)) if hasattr(statistics, "correlation") else (lambda x, y: sum((p-statistics.fmean(x))*(q-statistics.fmean(y)) for p, q in zip(x, y)) / math.sqrt(sum((p-statistics.fmean(x))**2 for p in x)*sum((q-statistics.fmean(y))**2 for q in y)))(rank(a), rank(b))
print("rank agreement with game Elo: pElo %.2f, NLL %.2f, Stockfish mean %.2f" % (spearman(elo, [C[r]["pelo"] for r in runs]), spearman(elo, [-C[r]["nll"] for r in runs]), spearman(elo, [statistics.fmean(sf[r, l]["score"] for l in levels) for r in runs])))
get = {(m["run_a"], m["run_b"]): m["score"] for m in pairs}; get.update({(b, a): 1 - s for (a, b), s in list(get.items())})
print("crosstable, row's score %"); 
for r in order: print(f"{r:<18}" + " ".join("  -- " if r == o else f"{100*get[r,o]:5.1f}" for o in order))
