"""Aggregate per-move features into markdown tables (stats.md)."""
import json, collections, math
import numpy as np
D = "/private/tmp/claude-501/s/382961172324/scratchpad/botgames"
M = [json.loads(l) for l in open(f"{D}/moves.jsonl")]
G = [json.loads(l) for l in open(f"{D}/games.jsonl")]
for m in M:
    m["L"] = max(0.0, m["esb"] - m["esa"]); m["cpL"] = max(0, m["vb"] - m["va"])
    m["cls"] = "B" if m["L"] >= .2 else "M" if m["L"] >= .1 else "I" if m["L"] >= .05 else "-"
out = []
def P(s=""): out.append(s)

def state(vb):
    return ("1 winning >=+3" if vb >= 300 else "2 better +1..+3" if vb >= 100 else "3 equal -1..+1" if vb > -100
            else "4 worse -3..-1" if vb > -300 else "5 losing <=-3")
def mvb(n): return "01-10" if n <= 10 else "11-20" if n <= 20 else "21-30" if n <= 30 else "31-40" if n <= 40 else "41-60" if n <= 60 else "61+"
def pcb(n): return "26-32" if n >= 26 else "20-25" if n >= 20 else "14-19" if n >= 14 else "8-13" if n >= 8 else "2-7"
def npmb(n): return ("a >=50 opening/early mid" if n >= 50 else "b 35-49 middlegame" if n >= 35 else "c 20-34 late mid" if n >= 20
                     else "d 10-19 endgame" if n >= 10 else "e 1-9 light endgame" if n >= 1 else "f 0 pawn/K endgame")
def legb(n): return "01-03" if n <= 3 else "04-10" if n <= 10 else "11-20" if n <= 20 else "21-35" if n <= 35 else "36+"
def mtype(m):
    if m["promo"]: return "promotion"
    if m["castle"]: return "castle"
    if m["capture"]: return "capture"
    if m["givesCheck"]: return "check (non-capture)"
    if m["piece"] == "king": return "king move (quiet)"
    if m["piece"] == "pawn": return "pawn push (quiet)"
    return "quiet piece move"
def bestType(m):
    if m["bestCapture"]: return "best=capture"
    if m["bestCheck"]: return "best=check"
    return "best=quiet"
def pb(p):
    if p is None: return "n/a"
    return "a <0.10" if p < .1 else "b 0.10-0.30" if p < .3 else "c 0.30-0.60" if p < .6 else "d 0.60-0.90" if p < .9 else "e >=0.90"
def rb(r):
    if r is None: return "n/a"
    return "<1200" if r < 1200 else "1200-1599" if r < 1600 else "1600-1999" if r < 2000 else "2000-2399" if r < 2400 else "2400+"

def table(title, key, rows=None, note=None):
    rows = M if rows is None else rows
    g = collections.defaultdict(list)
    for m in rows:
        k = key(m)
        if k is not None: g[k].append(m)
    P(f"### {title}"); 
    if note: P(note)
    P(); P("| group | moves | inacc | mistakes | blunders | blunder % | mistake+ % | mean ES loss | mean cp loss | SF-best match % |")
    P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(g, key=str):
        v = g[k]; n = len(v); c = collections.Counter(x["cls"] for x in v)
        P(f"| {k} | {n} | {c['I']} | {c['M']} | {c['B']} | {100*c['B']/n:.2f} | {100*(c['B']+c['M'])/n:.2f} | {sum(x['L'] for x in v)/n:.4f} | {sum(x['cpL'] for x in v)/n:.1f} | {100*sum(x['playedBest'] for x in v)/n:.1f} |")
    P()

def cross(title, rkey, ckey, rows=None, metric="B"):
    rows = M if rows is None else rows
    g = collections.defaultdict(list)
    for m in rows: g[(rkey(m), ckey(m))].append(m)
    rk = sorted({k[0] for k in g}, key=str); ck = sorted({k[1] for k in g}, key=str)
    P(f"### {title}"); P("cells: blunders/moves (blunder %)"); P()
    P("| | " + " | ".join(map(str, ck)) + " |"); P("|---|" + "---:|" * len(ck))
    for r in rk:
        cells = []
        for c in ck:
            v = g.get((r, c), [])
            b = sum(1 for x in v if x["cls"] == "B")
            cells.append(f"{b}/{len(v)} ({100*b/len(v):.1f})" if v else "-")
        P(f"| {r} | " + " | ".join(cells) + " |")
    P()

# ---- overview
res = collections.Counter((g["oppKind"], g["ourScore"]) for g in G)
P("## Overview"); P()
P(f"Games analysed: {len(G)}; DCM moves analysed: {len(M)}"); P()
P("| opponent | games | W | D | L | score missing | score % |"); P("|---|---:|---:|---:|---:|---:|---:|")
for k in ("bot", "human"):
    gs = [g for g in G if g["oppKind"] == k]; w = sum(g["ourScore"] == 1 for g in gs); dr = sum(g["ourScore"] == .5 for g in gs)
    l = sum(g["ourScore"] == 0 for g in gs); mi = sum(g["ourScore"] is None for g in gs)
    P(f"| {k} | {len(gs)} | {w} | {dr} | {l} | {mi} | {100*(w+.5*dr)/max(1,w+dr+l):.1f} |")
P()
c = collections.Counter(m["cls"] for m in M)
P(f"All moves: inaccuracies {c['I']}, mistakes {c['M']}, blunders {c['B']} ({100*c['B']/len(M):.2f}%); mean ES loss {sum(m['L'] for m in M)/len(M):.4f}; mean cp loss {sum(m['cpL'] for m in M)/len(M):.1f}"); P()

P("## 1. Phase / material"); P()
table("By move number", lambda m: mvb(m["moveNo"]))
table("By pieces on board (incl. kings & pawns)", lambda m: pcb(m["pieces"]))
table("By non-pawn material on board (both sides; Q9 R5 B3 N3, start = 62)", lambda m: npmb(m["npm"]))

P("## 2. In check before moving"); P()
table("In check vs not (all)", lambda m: "in check" if m["inCheck"] else "not in check")
cross("In check x material (blunder rate)", lambda m: npmb(m["npm"]), lambda m: "in check" if m["inCheck"] else "not in check")
cross("In check x eval state (blunder rate)", lambda m: state(m["vb"]), lambda m: "in check" if m["inCheck"] else "not in check")
cross("In check x legal-move count (blunder rate)", lambda m: legb(m["legal"]), lambda m: "in check" if m["inCheck"] else "not in check")
cross("In check x material, restricted to roughly-level positions (-3..+3 pawns)", lambda m: npmb(m["npm"]), lambda m: "in check" if m["inCheck"] else "not in check",
      rows=[m for m in M if -300 < m["vb"] < 300])
table("In check: king move vs block/capture", lambda m: ("king moves" if m["piece"] == "king" else "non-king (block/capture)") if m["inCheck"] else None,
      note="Evasions only.")
table("In check, roughly level (-3..+3): played SF best evasion?", lambda m: ("played best" if m["playedBest"] else "not best") if m["inCheck"] and -300 < m["vb"] < 300 else None)

P("## 3. Position state before move"); P()
table("By eval before move (DCM perspective)", lambda m: state(m["vb"]))
cross("Eval state x material", lambda m: state(m["vb"]), lambda m: npmb(m["npm"])[:1])

P("## 4. Move type"); P()
table("Played move type", mtype)
table("SF best move type", bestType)
cross("Best move type x played type (blunder rate)", bestType, mtype)
table("Played piece", lambda m: m["piece"])

P("## 5. Legal moves / DCM decision data"); P()
table("By legal-move count", lambda m: legb(m["legal"]))
table("Played DCM's top policy move?", lambda m: {True: "top-1", False: "not top-1", None: "n/a"}[m["top1"]])
table("Sampling probability of chosen move (post-temperature chosenProbability)", lambda m: pb(m["chosenP"]))
table("DCM's top-1 raw policy probability (policy sharpness)", lambda m: pb(m["top1P"]))
table("Temperature", lambda m: m["temp"])
table("Randomish flag", lambda m: m["randomish"])
def vgap(m):
    if m["dcmES"] is None: return None
    d = m["dcmES"] - m["esb"]
    return ("a DCM <= SF-0.3 (pessimistic)" if d <= -.3 else "b DCM SF-0.3..-0.1" if d <= -.1 else "c within 0.1" if d < .1
            else "d DCM SF+0.1..+0.3" if d < .3 else "e DCM >= SF+0.3 (overoptimistic)")
table("DCM value (W+D/2) minus Stockfish ES before move", vgap)
# value-head calibration
P("### DCM value calibration vs Stockfish ES (before move)"); P()
P("| DCM ES bucket | moves | mean DCM ES | mean SF ES | final score of those games |"); P("|---|---:|---:|---:|---:|")
cb = collections.defaultdict(list)
for m in M:
    if m["dcmES"] is not None and m["ourScore"] is not None: cb[min(9, int(m["dcmES"] * 10))].append(m)
for k in sorted(cb):
    v = cb[k]; P(f"| {k/10:.1f}-{(k+1)/10:.1f} | {len(v)} | {np.mean([x['dcmES'] for x in v]):.3f} | {np.mean([x['esb'] for x in v]):.3f} | {np.mean([x['ourScore'] for x in v]):.3f} |")
P()

P("## 6. Opponent / time control"); P()
table("Opponent kind", lambda m: m["oppKind"])
table("Opponent rating band", lambda m: f"{m['oppKind']} {rb(m['oppRating'])}")
table("Speed", lambda m: m["speed"])
P("### Results by opponent rating band (games)"); P()
P("| band | games | W | D | L | score % |"); P("|---|---:|---:|---:|---:|---:|")
gb = collections.defaultdict(list)
for g in G: gb[f"{g['oppKind']} {rb(g['oppRating'])}"].append(g)
for k in sorted(gb):
    v = [g for g in gb[k] if g["ourScore"] is not None]
    w = sum(g["ourScore"] == 1 for g in v); dr = sum(g["ourScore"] == .5 for g in v); l = sum(g["ourScore"] == 0 for g in v)
    P(f"| {k} | {len(gb[k])} | {w} | {dr} | {l} | {100*(w+.5*dr)/max(1,len(v)):.1f} |")
P()

# ---- logistic regression for blunder
P("## Logistic regression: P(blunder) on joint features"); P()
def feats(m):
    s = state(m["vb"])[0]
    return [1, m["inCheck"], m["npm"] < 20, 20 <= m["npm"] < 35, s == "1", s == "2", s == "4", s == "5",
            m["legal"] <= 10, m["top1"] is False, (m["chosenP"] or 1) < .3, m["oppKind"] == "human", m["capture"], m["piece"] == "king"]
names = ["const", "inCheck", "npm<20", "npm20-34", "winning", "better", "worse", "losing", "legal<=10", "not top-1",
         "chosenP<0.3", "human opp", "played capture", "king move"]
X = np.array([feats(m) for m in M], dtype=float); y = np.array([m["cls"] == "B" for m in M], dtype=float)
w = np.zeros(X.shape[1])
for _ in range(50):
    p = 1 / (1 + np.exp(-X @ w)); W = p * (1 - p)
    H = X.T @ (X * W[:, None]) + 1e-3 * np.eye(len(w)); gr = X.T @ (y - p)
    w += np.linalg.solve(H, gr)
se = np.sqrt(np.diag(np.linalg.inv(H)))
P("Baseline: equal position (-1..+1), npm>=35, not in check, legal>10, top-1 played, bot opponent, non-capture, non-king."); P()
P("| feature | odds ratio | 95% CI | z | n with feature |"); P("|---|---:|---:|---:|---:|")
for i, nme in enumerate(names):
    P(f"| {nme} | {math.exp(min(50,w[i])):.2f} | {math.exp(min(50,w[i]-1.96*se[i])):.2f}-{math.exp(min(50,w[i]+1.96*se[i])):.2f} | {w[i]/se[i]:.1f} | {int(X[:, i].sum())} |")
P()

# ---- lost games: decisive error
byg = collections.defaultdict(list)
for m in M: byg[m["gameID"]].append(m)
gm = {g["gameID"]: g for g in G}
P("## Lost games: first decisive error"); P()
dec = []
nolost = 0; nodec = 0
for gid, ms in byg.items():
    if gm[gid]["ourScore"] != 0: continue
    nolost += 1
    for m in ms:
        if (m["vb"] >= -100 and m["va"] <= -300) or m["L"] >= .3:
            dec.append(m); break
    else:
        nodec += 1
P(f"Lost games: {nolost}; with an identifiable decisive DCM error: {len(dec)}; without one (gradual drift or lost from opening / opponent superior throughout): {nodec}"); P()
def decision_kind(m):
    if m["mateAfterAgainstUs"]: return "allows forced mate"
    if m["mateBeforeForUs"]: return "missed own forced mate"
    if m["replyCapture"] and m["replyCapture"] != "pawn": return f"allows capture of {m['replyCapture']}"
    if m["bestCapture"] and not m["capture"]: return "missed a capture (SF best was capture)"
    if m["replyCapture"] == "pawn": return "allows pawn capture"
    if m["replyCheck"]: return "allows check (SF reply)"
    return "positional/other"
for title, key in [("Phase (non-pawn material)", lambda m: npmb(m["npm"])), ("Move number", lambda m: mvb(m["moveNo"])),
                   ("In check", lambda m: m["inCheck"]), ("Eval state before", lambda m: state(m["vb"])),
                   ("Played move type", mtype), ("Piece moved", lambda m: m["piece"]), ("SF best type", bestType),
                   ("Error kind (heuristic, from SF best reply)", decision_kind),
                   ("Played DCM top-1?", lambda m: m["top1"]), ("Chosen sampling prob", lambda m: pb(m["chosenP"])),
                   ("Opponent kind", lambda m: m["oppKind"]), ("Speed", lambda m: m["speed"])]:
    c = collections.Counter(key(m) for m in dec)
    P(f"**{title}:** " + "; ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))); P()
# baseline comparison: share in check among decisive vs all moves
P(f"Share of decisive errors made while in check: {sum(m['inCheck'] for m in dec)}/{len(dec)} vs all moves {sum(m['inCheck'] for m in M)}/{len(M)}"); P()

P("### Top decisive errors (largest ES drop, from equal-or-better positions)"); P()
P("| # | game | move | FEN (before) | played | SF best | eval before -> after (pawns, DCM POV) | in check | DCM p(chosen) | kind |"); P("|---|---|---|---|---|---|---|---|---|---|")
def fmt(raw, sign):
    if "mate" in raw: return f"M{sign*raw['mate']}" if raw["mate"] != 0 else ("mated" if sign == 1 else "mates")
    return f"{sign*raw['cp']/100:+.2f}"
top = sorted([m for m in dec if m["vb"] >= 0], key=lambda m: -(m["esb"] - m["esa"]))[:12]
for i, m in enumerate(top, 1):
    P(f"| {i} | [{m['gameID']}](https://lichess.org/{m['gameID']}#{m['ply']+1}) | {m['moveNo']}{'.' if m['ply']%2==0 else '...'} | `{m['fen']}` | {m['san']} | {m['bestSan']} | {fmt(m['rawb'],1)} -> {fmt(m['rawa'],-1)} | {'Y' if m['inCheck'] else ''} | {m['chosenP'] if m['chosenP'] is None else round(m['chosenP'],3)} | {decision_kind(m)} |")
P()

# ---- conversions
P("## Conversion of winning positions"); P()
for thr in (300, 500):
    won = [g for g in G if g["maxV"] >= thr and g["ourScore"] is not None]
    c = collections.Counter(g["ourScore"] for g in won)
    P(f"Games where DCM had >= +{thr/100:.0f} at some move: {len(won)}; won {c[1]}, drew {c[.5]}, lost {c[0]} (not converted: {c[.5]+c[0]}, {100*(c[.5]+c[0])/max(1,len(won)):.1f}%)"); P()
won = [g for g in G if g["maxV"] >= 300 and g["ourScore"] in (0, .5)]
P("Final status of non-converted (>= +3) games: " + "; ".join(f"{k}: {v}" for k, v in collections.Counter((g['ourScore'], g['status']) for g in won).most_common())); P()
# where the advantage was thrown away: first move that drops from >=+3 to <=+1 (after last time >=3?)
throw = []
for g in won:
    ms = byg[g["gameID"]]
    for m in ms:
        if m["vb"] >= 300 and m["va"] < 100:
            throw.append(m); break
P(f"Non-converted games with a single move dropping >=+3 to <+1: {len(throw)} of {len(won)} (rest: gradual drift / draw by stalemate/repetition with eval not crossing)"); P()
for title, key in [("Phase", lambda m: npmb(m["npm"])), ("In check", lambda m: m["inCheck"]), ("Move type", mtype),
                   ("Kind", decision_kind), ("Piece", lambda m: m["piece"]), ("Top-1", lambda m: m["top1"])]:
    c = collections.Counter(key(m) for m in throw)
    P(f"**{title}:** " + "; ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))); P()
# stalemate/draw from winning: positions where va == 0 by terminal stalemate
stal = [m for m in M if m["rawa"].get("terminal") == "STALEMATE"]
P(f"DCM moves that stalemated the opponent: {len(stal)}; of those from eval >= +3: {sum(m['vb']>=300 for m in stal)}"); P()
insuf = collections.Counter(m["rawa"].get("terminal") for m in M if m["rawa"].get("terminal"))
P("Terminal positions right after a DCM move: " + "; ".join(f"{k}: {v}" for k, v in insuf.items())); P()
# winning endgame moves: blunder rate when winning by npm
cross("Winning (>=+3) positions: blunder rate by material x in check", lambda m: npmb(m["npm"]), lambda m: "in check" if m["inCheck"] else "not in check",
      rows=[m for m in M if m["vb"] >= 300])
# long winning stretches: number of moves spent >= +5 in drawn games
dd = [g for g in G if g["ourScore"] == .5 and g["maxV"] >= 500]
P(f"Drawn games that reached >= +5: {len(dd)}; median DCM moves spent at >= +5 in them: {np.median([sum(m['vb']>=500 for m in byg[g['gameID']]) for g in dd]) if dd else 'n/a'}"); P()

open(f"{D}/stats.md", "w").write("\n".join(out))
json.dump([{k: m[k] for k in ("gameID","ply","moveNo","fen","san","bestSan","vb","va","esb","esa","inCheck","npm","chosenP","top1","oppKind")} for m in dec], open(f"{D}/decisive.json","w"))
print("ok", len(M), len(G))
