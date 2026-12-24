#!/usr/bin/env python3
"""Puzzle pElo when the network samples at temperature tau instead of playing its first choice.

    tau_pelo.py <positions.jsonl> [tau ...]

At tau, P(move) is proportional to p(move)^(1/tau) over the legal moves (the sampler's legal-only softmax of
logits / tau). A puzzle's expected solve is the probability of the expected move (on these sets a first choice is right
exactly when it is the expected move: top1Prob equals expectedProb in every right row). Only the top 5 moves and the expected move are known, so the rest of the legal
mass r over the k unknown moves contributes between r^(1/tau) * k^(1 - 1/tau) (spread evenly) and
min(r, p5)^(1/tau) * floor + ... (concentrated as much as the top-5 ordering allows); both bounds are reported.
pElo is the project's rule (LichessProbeHistory.mlePuzzleElo): the rating R with sum over puzzles of
1 / (1 + 10^((rating - R) / 400)) equal to the expected number solved.
"""
import json
import math
import sys

FIRST_RIGHT = {"correctAndConfident", "correctButFlat"}  # 'correctInTop5' is right only within the top 5


def mle(ratings, solved):
    target = sum(solved)
    if target <= 0:
        return -math.inf
    if target >= len(ratings):
        return math.inf
    lo, hi = -1000.0, 4000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        s = sum(1 / (1 + 10 ** ((r - mid) / 400)) for r in ratings)
        if s < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def solve_probability(row, tau):
    a = 1 / tau
    scale = row["top1Prob"]  # every term is a power of degree a: dividing all by the largest avoids underflow
    top = [(row[f"top{i}Move"], row[f"top{i}Prob"] / scale) for i in range(1, 6) if row.get(f"top{i}Move")]
    probs = {m: p for m, p in top}
    known = list(probs.values())
    pe = row["expectedProb"] / scale
    expected_in_top = any(abs(p - pe) < 1e-9 for p in known)
    if not expected_in_top:
        known.append(pe)
    k = row["legalCount"] - len(known)
    # Legal mass: 1 - illegal (full softmax) or 1 (legal-renormalized); take the wider range.
    r_hi = max(0.0, 1.0 / scale - sum(known))
    r_lo = max(0.0, (1.0 - row["illegalMass"]) / scale - sum(known))
    smallest_top = min(p for _, p in top)
    if k <= 0:
        rest_lo = rest_hi = 0.0
    else:
        rest_lo = k * (r_lo / k) ** a                       # spread evenly: the least sum of powers
        full, left = divmod(r_hi, smallest_top)            # packed into moves no larger than the 5th: the most
        full = min(int(full), k)
        left = r_hi - full * smallest_top if full < k else 0.0
        rest_hi = full * smallest_top ** a + left ** a
    denominator_lo = sum(p ** a for p in known) + rest_lo
    denominator_hi = sum(p ** a for p in known) + rest_hi
    numerator = pe ** a
    return numerator / denominator_hi, numerator / denominator_lo


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    taus = [float(t) for t in sys.argv[2:]] or [0.5]
    ratings = [r["rating"] for r in rows]
    first = mle(ratings, [1.0 if r["verdict"] in FIRST_RIGHT else 0.0 for r in rows])
    out = {"model": rows[0]["model"].split("/")[-1], "set": rows[0]["set"], "n": len(rows), "first_choice_pelo": first,
           "first_choice_solved": sum(r["verdict"] in FIRST_RIGHT for r in rows)}
    for tau in taus:
        lo = [solve_probability(r, tau)[0] for r in rows]
        hi = [solve_probability(r, tau)[1] for r in rows]
        out[f"tau{tau}"] = {"pelo_low": mle(ratings, lo), "pelo_high": mle(ratings, hi),
                            "solved_low": sum(lo), "solved_high": sum(hi)}
    print(json.dumps(out))


main()
