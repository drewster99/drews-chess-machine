import json, collections
import numpy as np
D = "/private/tmp/claude-501/s/382961172324/scratchpad/botgames"
M = [json.loads(l) for l in open(f"{D}/moves.jsonl")]
by = collections.defaultdict(list)
for m in M: by[m["gameID"]].append(m)
det = json.load(open(f"{D}/draws.json"))
cls = collections.Counter(); ex = []
for gid, kind, maxv, last, off, pcs, fen in det:
    if kind != "threefold" or maxv < 300: continue
    tail = by[gid][-4:]  # last 4 DCM moves
    winning = sum(m["vb"] >= 300 for m in tail)
    checks = sum(m["givesCheck"] for m in tail); inch = sum(m["inCheck"] for m in tail)
    alt = sum(m["vb"] >= 300 and not m["playedBest"] for m in tail)
    mate = sum(m["mateBeforeForUs"] for m in tail)
    c = ("DCM giving checks" if checks >= 3 else "DCM in check (opp perpetual)" if inch >= 3 else "quiet shuffling")
    c += " | still winning" if winning >= 3 else " | not winning at end"
    cls[c] += 1
    if winning >= 3: ex.append((gid, c, last, mate, tail[-1]["fen"], [m["san"] for m in tail], [m["bestSan"] for m in tail]))
for k, v in cls.most_common(): print(v, k)
print("threefold-from-winning games where a forced mate for DCM existed in the last 4 DCM moves:", sum(1 for e in ex if e[3]))
for e in ex[:10]: print(e)
