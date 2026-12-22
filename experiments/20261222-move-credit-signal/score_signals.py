#!/usr/bin/env python3
"""Compare ways of crediting a played move, against the referee's win-probability loss.

Input: moves.json.gz and positions.json from sample_and_referee.py, and one --probe-positions-out file per network.
v = p_win - p_loss from the side to move. Every signal is (target - v(position before the move)), mover's view:
  final result        target = the mover's game result (what training uses today)
  value after n plies target = v after n plies (the game's result once the game has ended)
  blend, lambda L     target = lambda-return over 8 plies: (1-L) sum L^(n-1) v_n, the rest on v_8
Columns: AUC for spotting moves that lose >= .10 (95% bootstrap interval), correlation with move quality, the share of
push-down weight that lands on moves losing >= .05, and the weights the current normalization (RMS, floor 0.2) would give.
"""
import argparse, gzip, json, math, random
from statistics import mean

FLOOR = 0.2
BOOTSTRAPS = 120


def auc(signal, bad):
    order = sorted(range(len(signal)), key=signal.__getitem__)
    rank, i = [0.0] * len(signal), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and signal[order[j + 1]] == signal[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(bad)
    return 1 - (sum(r for r, b in zip(rank, bad) if b) - n1 * (n1 + 1) / 2) / (n1 * (len(bad) - n1))


def correlation(a, b):
    ma, mb = mean(a), mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def evaluate(name, moves, fens, probe_path, shards):
    value, played = {}, {}
    for line in open(probe_path):
        p = json.loads(line)
        value[fens[p["index"]]] = p["valueWin"] - p["valueLoss"]
        played[fens[p["index"]]] = p["expectedProb"]
    rows = [x for x in moves if x["shard"] in shards]

    def after(x, n):
        if n >= x["left"]:
            return float(x["z"])
        v = value[x["fens"][n]]
        return v if n % 2 == 0 else -v

    def blend(x, lam, horizon=8):
        total, weight = 0.0, 1.0
        for n in range(1, horizon):
            total += (1 - lam) * weight * after(x, n)
            weight *= lam
        return total + weight * after(x, horizon)

    v0 = [value[x["fens"][0]] for x in rows]
    signals = {"final result (now)": [x["z"] - v for x, v in zip(rows, v0)]}
    for n in (1, 2, 4, 8):
        signals[f"value after {n} plies"] = [after(x, n) - v for x, v in zip(rows, v0)]
    for lam in (0.5, 0.8, 0.9, 1.0):
        signals[f"blend, lambda {lam}"] = [blend(x, lam) - v for x, v in zip(rows, v0)]
    loss = [x["wp_loss"] for x in rows]
    bad, mistake = [l >= .10 for l in loss], [l >= .05 for l in loss]
    rng = random.Random(1)
    draws = [[rng.randrange(len(rows)) for _ in rows] for _ in range(BOOTSTRAPS)]
    print(f"\n### {name}\n\n{len(rows)} moves; {100 * mean(bad):.1f}% lose >= .10, {100 * mean(mistake):.1f}% lose >= .05\n")
    print("| signal | AUC | correlation | push-down on mistakes | RMS | mean weight up | mean weight down |\n|---|---:|---:|---:|---:|---:|---:|")
    for label, s in signals.items():
        boot = sorted(auc([s[i] for i in d], [bad[i] for i in d]) for d in draws)
        down = [max(0, -a) for a in s]
        rms = math.sqrt(mean(a * a for a in s))
        scale = 1 / max(rms, FLOOR)
        print(f"| {label} | {auc(s, bad):.3f} [{boot[3]:.3f}, {boot[-4]:.3f}] | {-correlation(s, loss):.3f} | "
              f"{100 * sum(d for d, m in zip(down, mistake) if m) / sum(down):.1f}% | {rms:.3f} | "
              f"{scale * mean(max(0, a) for a in s):.3f} | {scale * mean(down):.3f} |")
    own = [played[x["fens"][0]] for x in rows]
    print(f"| network's own probability of the move | {auc(own, bad):.3f} | {-correlation([math.log(max(1e-9, p)) for p in own], loss):.3f} | | | | |")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", required=True, help="folder with moves.json.gz and positions.json")
    a.add_argument("--network", action="append", nargs=3, required=True, metavar=("NAME", "PROBE_JSONL", "SHARDS"))
    o = a.parse_args()
    moves = json.load(gzip.open(f"{o.data}/moves.json.gz"))
    fens = [p["fen"] for p in json.load(open(f"{o.data}/positions.json"))["puzzles"]]
    for name, probe, shards in o.network:
        evaluate(name, moves, fens, probe, {int(s) for s in shards.split(",")})
