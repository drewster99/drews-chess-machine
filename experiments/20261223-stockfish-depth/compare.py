import json, math, sys
MATE = 100000
def load(p): return {r["fen"]: r["scores"] for r in map(json.loads, open(p))}
def es(cp):  # Lichess expected score; mates clamp
    cp = max(-1500, min(1500, cp)); return 1 / (1 + math.exp(-0.00368208 * cp))
def cap(cp): return max(-1500, min(1500, cp))
def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2
        i = j + 1
    return r
def spearman(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None
def compare(A, B, name):
    common = [f for f in A if f in B]
    best_same = blunder_n = 0; agree = {100: [0, 0, 0, 0], 300: [0, 0, 0, 0], "es": [0, 0, 0, 0]}; rho = []; diffs = []; moves = 0
    for f in common:
        a, b = A[f], B[f]; ms = [m for m in a if m in b]
        if len(ms) < 2: continue
        ba, bb = max(a[m] for m in ms), max(b[m] for m in ms)
        best_same += max(ms, key=lambda m: a[m]) == max(ms, key=lambda m: b[m]) or a[max(ms, key=lambda m: b[m])] == ba
        r = spearman([a[m] for m in ms], [b[m] for m in ms]);  rho.append(r) if r is not None else None
        for m in ms:
            la, lb = cap(ba) - cap(a[m]), cap(bb) - cap(b[m]); moves += 1; diffs.append(abs(la - lb))
            for t in (100, 300):
                x, y = la >= t, lb >= t; agree[t][2 * x + y] += 1
            x, y = es(ba) - es(a[m]) >= 0.2, es(bb) - es(b[m]) >= 0.2; agree["es"][2 * x + y] += 1
    n = len(common); diffs.sort()
    print(f"== {name}: {n} positions, {moves} moves")
    print(f"  same best move: {best_same}/{n} ({100*best_same/n:.1f}%)   median move-rank correlation {sorted(rho)[len(rho)//2]:.3f}")
    print(f"  |loss difference| median {diffs[len(diffs)//2]} cp, 90th pct {diffs[int(.9*len(diffs))]} cp")
    for t, (nn, ny, yn, yy) in agree.items():
        label = f"loss >= {t} cp" if t != "es" else "expected-score drop >= 0.20"
        print(f"  {label:28}: both {yy}, only shallow {yn}, only deep {ny}, neither {nn}; flags agree {100*(yy+nn)/(nn+ny+yn+yy):.2f}%, shallow flags confirmed {100*yy/max(1,yy+yn):.1f}%, deep flags found {100*yy/max(1,yy+ny):.1f}%")
d14, d20, d28 = load("d14.jsonl"), load("d20.jsonl"), load("d28-sample.jsonl")
compare(d14, d20, "depth 14 vs 20"); compare(d20, d28, "depth 20 vs 28 (sample)"); compare(d14, d28, "depth 14 vs 28 (sample)")
