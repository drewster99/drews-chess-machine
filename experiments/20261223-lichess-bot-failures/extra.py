import json, collections, math, sys
import numpy as np, chess
sys.path.insert(0, "/private/tmp/claude-501/s/382961172324/scratchpad/botgames")
from evalgames import selected
paths = dict(selected())
D = "/private/tmp/claude-501/s/382961172324/scratchpad/botgames"
M = [json.loads(l) for l in open(f"{D}/moves.jsonl")]
G = {g["gameID"]: g for g in map(json.loads, open(f"{D}/games.jsonl"))}
for m in M:
    m["L"] = max(0.0, m["esb"] - m["esa"]); m["B"] = m["L"] >= .2
def npmb(n): return "a" if n >= 50 else "b" if n >= 35 else "c" if n >= 20 else "d" if n >= 10 else "e"
def st(v): return "W" if v >= 300 else "b" if v >= 100 else "e" if v > -100 else "w"
def legb(n): return "1-3" if n <= 3 else "4-10" if n <= 10 else "11+"
def MH(rows, key):
    S = collections.defaultdict(lambda: [0, 0, 0, 0])  # a=check&B, b=check&notB, c=nocheck&B, d=nocheck&notB
    for m in rows:
        s = S[key(m)]; i = (0 if m["inCheck"] else 2) + (0 if m["B"] else 1); s[i] += 1
    num = den = 0; 
    for a, b, c, d in S.values():
        n = a + b + c + d
        if n: num += a * d / n; den += b * c / n
    return num / den if den else float("nan")
nl = [m for m in M if m["vb"] > -300]
ic = [m for m in nl if m["inCheck"]]; nc = [m for m in nl if not m["inCheck"]]
print("non-losing in-check", len(ic), sum(m["B"] for m in ic), "not", len(nc), sum(m["B"] for m in nc))
print("MH OR strat npm x state:", round(MH(nl, lambda m: (npmb(m["npm"]), st(m["vb"]))), 2))
print("MH OR strat npm x state x legal:", round(MH(nl, lambda m: (npmb(m["npm"]), st(m["vb"]), legb(m["legal"]))), 2))
for ph in "abcde":
    r = [m for m in nl if npmb(m["npm"]) == ph]
    print(" phase", ph, "MH(state)", round(MH(r, lambda m: st(m["vb"])), 2), "ic n", sum(m["inCheck"] for m in r), "ic B", sum(m["B"] and m["inCheck"] for m in r))
# bootstrap CI over games for MH OR (npm x state)
gids = list({m["gameID"] for m in nl}); by = collections.defaultdict(list)
for m in nl: by[m["gameID"]].append(m)
rng = np.random.default_rng(1); ors = []
for _ in range(300):
    s = [x for g in rng.choice(gids, len(gids)) for x in by[g]]
    ors.append(MH(s, lambda m: (npmb(m["npm"]), st(m["vb"]))))
print("bootstrap 95% CI", np.percentile(ors, [2.5, 97.5]).round(2))
# endgame in-check (npm<20, non-losing): king moves vs other; evasions with options
eg = [m for m in nl if m["inCheck"] and m["npm"] < 20]
print("endgame non-losing in-check n", len(eg), "B", sum(m["B"] for m in eg), "kingmoves", sum(m["piece"]=="king" for m in eg),
      "kingB", sum(m["B"] and m["piece"]=="king" for m in eg), "mean L", round(np.mean([m["L"] for m in eg]),4))
egn = [m for m in nl if not m["inCheck"] and m["npm"] < 20]
print("endgame non-losing not-in-check n", len(egn), "B", sum(m["B"] for m in egn), "meanL", round(np.mean([m["L"] for m in egn]),4))
# Mate handling
mf = [m for m in M if m["mateBeforeForUs"]]
def kept(m): return "mate" in m["rawa"] and (m["rawa"]["mate"] <= 0)  # opponent to move, mated/being mated
print("positions with forced mate for us:", len(mf), "kept mate:", sum(kept(m) for m in mf))
for n in (1, 2, 3):
    r = [m for m in mf if m["rawb"]["mate"] == n]
    print(f"  mate-in-{n}: n={len(r)} kept={sum(kept(m) for m in r)} delivered/shortest={sum(m['uci']==m['best'] for m in r) if n==1 else ''} dropped-to-<+3={sum(m['va']<300 for m in r)}")
# mate-in-1 missed: how often played move was a check?
m1 = [m for m in mf if m["rawb"]["mate"] == 1 and not (m["rawa"].get("terminal") == "checkmate")]
print("mate-in-1 not delivered:", len(m1), "of", sum(1 for m in mf if m["rawb"]["mate"]==1))
# allows mate from non-losing
am = [m for m in M if m["vb"] > -300 and "mate" in m["rawa"] and m["rawa"]["mate"] > 0]
print("allowed forced mate from non-losing:", len(am), "of", len([m for m in M if m['vb']>-300]), "by mate len", collections.Counter(min(m['rawa']['mate'],4) for m in am))
# Draw analysis of non-converted winning games
rep = collections.Counter(); details = []
for gid, g in G.items():
    if g["ourScore"] != 0.5: continue
    d = json.load(open(paths[gid])); b = chess.Board(); cnt = collections.Counter()
    for mv in d["moves"]:
        b.push(chess.Move.from_uci(mv["uciAsGiven"])); cnt[b._transposition_key()] += 1
    kind = ("threefold" if max(cnt.values()) >= 3 else "50-move" if b.halfmove_clock >= 100 else
            "stalemate" if b.is_stalemate() else "insufficient" if b.is_insufficient_material() else "other(agreed/claim?)")
    offered = sum(1 for mv in d["moves"] if mv.get("offeredDraw"))
    ms = [m for m in M if m["gameID"] == gid]
    last = ms[-1]["vb"] if ms else None
    rep[(g["maxV"] >= 300, kind)] += 1
    details.append((gid, kind, g["maxV"], last, offered, len(b.piece_map()), b.fen()))
print("drawn games (reached>=+3?, kind):", sorted(rep.items()))
w3 = [x for x in details if x[2] >= 300]
print("drawn after >=+3: final DCM-eval (last DCM move) >= +3:", sum(1 for x in w3 if x[3] is not None and x[3] >= 300), "of", len(w3))
print("drawn games where DCM offered draw:", sum(1 for x in details if x[4]))
json.dump(details, open(f"{D}/draws.json", "w"))
for x in sorted(w3, key=lambda x: -(x[3] or 0))[:8]: print(x)
# Repetition-specific: DCM moves in drawn-by-threefold games while >= +3
print("score missing game:", [g for g in G.values() if g["ourScore"] is None])
