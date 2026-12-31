#!/usr/bin/env python3
"""Writes the model strength report from the recorded matches: documentation/model-strength-rankings.md with its SVG charts
in documentation/model-strength-rankings/, and the self-contained page documentation/artifacts/model-strength-rankings.html.
Both come from the same tables, charts and text, so they cannot disagree. Numbers are read, never typed, except where a
sentence interprets them; `check` stops the script if a sentence's figure no longer matches the data."""
import csv, html, json, pathlib, re, statistics as st

here = pathlib.Path(__file__).resolve().parent
root = here.parents[1]
read = lambda p: [json.loads(l) for l in open(p) if l.strip()]
credit = root / "experiments/20261222-move-credit-signal"
CE_THROUGH = 855_000  # the training run goes on; this report covers its matches through this step

INFO = {  # run: (short name, size, what it is)
    "relitecyc": ("relitecyc", 8.27, "Main large network; learning rate cycled, then decayed"),
    "relitecyc_unlik": ("relitecyc_unlik", 8.27, "relitecyc from step 384,964 with a different penalty for moves in lost games (unlikelihood)"),
    "relitecyc_fp32fix": ("relitecyc_fp32fix", 8.27, "relitecyc from step 384,964 in 32-bit precision"),
    "relitecyc_anneal": ("relitecyc_anneal", 8.27, "relitecyc from step 384,964 with a quick learning-rate drop; steps count from the branch"),
    "mxrv_ce_from_init": ("CE", 1.79, "R-mxrv's network and data from step 0, trained with plain cross-entropy: copy every move alike"),
    "relitecyc_hilr": ("relitecyc_hilr", 8.27, "relitecyc from step 384,964 keeping the high learning-rate cycle"),
    "rmxrv": ("R-mxrv", 1.79, "Small baseline network; moves weighted by the game's result"),
    "mxrv_lambda095": ("lambda 0.95", 1.79, "R-mxrv from step 500,000; a move is judged by how the position's value changes, about 20 plies ahead"),
    "file_every_block": ("file_every_block", 2.31, "R-mxrv's network and data plus Engram memory tables after every block"),
    "mxrv_lambda08": ("lambda 0.8", 1.79, "As lambda 0.95, but judged over about 5 plies"),
    "mxrv_lambda09": ("lambda 0.9", 1.79, "As lambda 0.95, but judged over about 10 plies; stopped at 510,463"),
    "v5": ("v5", 8.45, "Older large network, trained on ordinary Lichess games"),
    "Ejp0": ("Ejp0", 3.93, "Self-play run 2, started from a later qeu8 checkpoint; an early champion"),
    "qeu8": ("qeu8", 3.93, "Older mid-size network, trained on ordinary Lichess games"),
    "Ejp0r1": ("Ejp0r1", 3.93, "Self-play run 1, same start as Ejp0"),
}
STOCKFISH = [("elo1320", "1320 Elo"), ("elo1600", "1600 Elo"), ("elo1900", "1900 Elo"), ("nodes1", "1 position"), ("nodes100", "100 positions")]
LADDER = STOCKFISH[:3] + [("elo2200", "2200 Elo"), ("elo2500", "2500 Elo"), ("nodes1", "1 position"), ("nodes10", "10 positions"), ("nodes30", "30 positions"),
                          ("nodes100", "100 positions"), ("nodes300", "300 positions"), ("nodes1000", "1,000 positions")]
competitors = json.loads((here / "competitors.json").read_text())
runs = []
for line in (here / "report.txt").read_text().splitlines()[:15]:
    m = re.match(r"\s*(\d+) (\S+)\s+([+-]\d+) \(([+-]\d+) to ([+-]\d+)\) ([\d.]+)%", line)
    c = next(c for c in competitors if c["run"] == m[2])
    runs.append(dict(run=m[2], name=INFO[m[2]][0], size=INFO[m[2]][1], what=INFO[m[2]][2], rank=int(m[1]), elo=int(m[3]), low=int(m[4]), high=int(m[5]), score=float(m[6]),
                     puzzle=competitors.index(c) + 1, best=c["best_mean_pelo"], pelo=c["pelo"], nll=c["nll"], step=c["step"], stretch=c["stretch"], file=c["path"].split("/")[-1]))
by = {r["run"]: r for r in runs}
pairs = read(here / "round_robin.jsonl")
versus = {}
for m in pairs:
    versus[m["run_a"], m["run_b"]], versus[m["run_b"], m["run_a"]] = m["score"], 1 - m["score"]
sf = {(m["network"], m["level"]): m for m in read(here / "stockfish.jsonl")}
ladder = {(m["network"], m["level"]): m for m in read(root / "experiments/20261231-stockfish-ladder/ladder.jsonl")}
equal = {m["name"]: m for m in read(here / "equal_footing.jsonl")}
arms = {(re.search(r"mxrv-(\w+)-latest", m["a"]["path"])[1], "elite" in m["b"]["path"]): m for m in read(credit / "matches-step550000-10000games.jsonl")}
lambda095 = next(m for m in read(credit / "matches-lambda095.jsonl") if m["a"]["trainer_step"] == m["b"]["trainer_step"] == 550_000 and "elite" in m["b"]["path"])
long_run = sorted((m for m in read(credit / "matches-ce-from-init-10000games.jsonl") if m["a"]["trainer_step"] <= CE_THROUGH), key=lambda m: m["a"]["trainer_step"])
assert [m["a"]["trainer_step"] for m in long_run] == list(range(1000, CE_THROUGH + 1, 1000)), "a checkpoint has no match"
large = next(m for m in pairs if {m["run_a"], m["run_b"]} == {"relitecyc", "rmxrv"})
assert large["run_a"] == "relitecyc"


def wide(run, step, count=10, limit=float("inf")):
    """Mean wide-set pElo of the `count` recorded checkpoints nearest to `step`, none later than `limit`."""
    rows = [(abs(int(r["cum_step"]) - step), float(r["pElo"])) for r in csv.DictReader(open(root / f"documentation/dashboards/data/{run}.csv")) if r.get("pElo") and r.get("cum_step") and int(r["cum_step"]) <= limit]
    return st.fmean(p for _, p in sorted(rows)[:count])


ce_now = [m for m in long_run if m["a"]["trainer_step"] > CE_THROUGH - 10_000]
last = long_run[-1]
# what changed, both sides, match, wide-pElo change, whether only training time changed
CHANGES = [
    ("4.6× larger network", "relitecyc 760k vs R-mxrv 954k", large, by["relitecyc"]["best"] - by["rmxrv"]["best"], "other"),
    ("Plain cross-entropy loss, from step 0", f"CE vs R-mxrv, both at {CE_THROUGH // 1000}k", last, wide("mxrv_ce_from_init", CE_THROUGH, limit=CE_THROUGH) - wide("rmxrv", CE_THROUGH, limit=CE_THROUGH), "loss"),
    ("446,000 more training steps, small network", "R-mxrv 954k vs 508k", equal["rmxrv-954k-vs-508k"], wide("rmxrv", 954000) - wide("rmxrv", 508000), "time"),
    ("Plain cross-entropy loss, last 50,000 steps only", "fork at 550k vs R-mxrv 550k", arms["uniform", True], wide("mxrv_uniform", 550000) - wide("rmxrv", 550000), "loss"),
    ("350,000 more training steps, large network", "relitecyc 760k vs 410k", equal["relitecyc-760k-vs-410k"], wide("relitecyc", 760000) - wide("relitecyc", 410000), "time"),
    ("Judge moves about 20 plies ahead (lambda 0.95)", "fork at 550k vs R-mxrv 550k", lambda095, wide("mxrv_lambda095", 550000) - wide("rmxrv", 550000), "loss"),
    ("Self-play, run 2, early champion", "Ejp0 after 20k steps vs its start", equal["selfplay-Ejp0-vs-seed"], wide("Ejp0", 20241) - wide("Ejp0", 0), "self"),
    ("Engram memory tables", "file_every_block 508k vs R-mxrv 508k", equal["memory-vs-baseline-508k"], wide("file_every_block", 508000) - wide("rmxrv", 508000), "other"),
    ("Judge moves about 5 plies ahead (lambda 0.8)", "fork at 550k vs R-mxrv 550k", arms["lambda08", True], wide("mxrv_lambda08", 550000) - wide("rmxrv", 550000), "loss"),
    ("Self-play, run 1", "Ejp0r1 after 105k steps vs its start", equal["selfplay-Ejp0r1-vs-seed"], wide("Ejp0r1", 104903) - wide("Ejp0r1", 0), "self"),
    ("Self-play, run 2, final champion", "Ejp0 after 1.18M steps, 66 promotions, vs its start", equal["selfplay-final-champion-vs-seed"], wide("Ejp0", 1183795) - wide("Ejp0", 0), "self"),
]
CHANGES.sort(key=lambda c: -c[2]["elo"])
num = lambda v: "0" if round(v) == 0 else f"{v:+,.0f}".replace("-", "−")
pct = lambda v: f"{100 * v:.1f}%"
esc = html.escape


# ---- charts: SVG with class names; each output supplies the colors -------------------------------------------------
def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">{body}</svg>'
T = lambda x, y, s, anchor="start", cls="": f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{esc(str(s))}</text>'
L = lambda x1, y1, x2, y2, cls="grid": f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'
def dot(x, y, tip, cls="", r=5.5): return f'<g class="hit"><title>{esc(tip)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="13" class="pad"/><circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="dot {cls}"/></g>'
key = lambda items, x, y: "".join(f'<circle cx="{x + dx}" cy="{y - 4}" r="5" class="dot {c}"/>' + T(x + dx + 10, y, t) for dx, c, t in items)


def ranges(rows, lo, hi, step, left, width, axis, right=60):
    """Rows of (label, sublabel, value, low, high, class, tip) as dots with 95% ranges on one Elo axis."""
    pitch = 38 if rows[0][1] else 27
    h = len(rows) * pitch + 52
    X = lambda v: left + (v - lo) / (hi - lo) * (width - left - right)
    out = ""
    for v in range(lo, hi + 1, step):
        out += L(X(v), 8, X(v), h - 40, "zero" if v == 0 else "grid") + T(X(v), h - 24, num(v) if v else "0", "middle")
    out += T((X(lo) + X(hi)) / 2, h - 5, axis, "middle")
    for i, (label, sub, v, a, b, cls, tip) in enumerate(rows):
        y = 8 + pitch * (i + .5)
        out += T(0, y + (-2 if sub else 4), label, cls="name" + (" bold" if cls == "hot" else "")) + (T(0, y + 14, sub) if sub else "")
        out += L(X(a), y, X(b), y, "range " + cls) + dot(X(v), y, tip, cls) + T(X(max(b, v)) + 10, y + 4, num(v), cls="value")
    return width, h, out


def ranking():
    rows = [(f"{r['rank']}  {r['name']}", "", r["elo"], r["low"], r["high"], "hot" if r["name"] == "CE" else "", f"{r['name']}: {num(r['elo'])} Elo ({num(r['low'])} to {num(r['high'])}), {r['size']}M parameters") for r in runs]
    return svg(*ranges(rows, -200, 150, 50, 160, 760, "Elo against the average of the 15 models"), "Elo of the 15 models with 95% ranges")


def changes():
    rows = [(n, s, m["elo"], m["elo_low"], m["elo_high"], "hot" if k == "loss" else "", f"{n}: {num(m['elo'])} Elo ({num(m['elo_low'])} to {num(m['elo_high'])}), {m['games']:,} games") for n, s, m, _, k in CHANGES]
    w, h, body = ranges(rows, -150, 150, 50, 370, 860, "Elo gained over the opponent")
    return svg(w, h + 24, key([(0, "hot", "the training loss changed"), (190, "", "something else changed")], 6, h + 18) + body, "Elo gained by each change, with 95% ranges")


def slope():
    w, h, x1, x2 = 640, 15 * 28 + 44, 190, 450
    Y = lambda k: 38 + 28 * (k - .5)
    out = T(x1, 18, "Puzzle rank", "end", "name bold") + T(x2, 18, "Game rank", cls="name bold")
    for r in runs:
        cls = "hot" if r["name"] == "CE" else "ink" if r["name"] == "lambda 0.8" else "" if abs(r["puzzle"] - r["rank"]) >= 4 else "quiet"
        out += f'<g class="hit"><title>{esc(r["name"])}: puzzles {r["puzzle"]}, games {r["rank"]}</title>' + L(x1 + 14, Y(r["puzzle"]), x2 - 14, Y(r["rank"]), "slope " + cls) + "</g>"
        out += dot(x1 + 14, Y(r["puzzle"]), r["name"], cls, 4.5) + dot(x2 - 14, Y(r["rank"]), r["name"], cls, 4.5)
        out += T(x1, Y(r["puzzle"]) + 4, f"{r['name']}  {r['puzzle']}", "end", "name") + T(x2, Y(r["rank"]) + 4, f"{r['rank']}  {r['name']}", cls="name")
    return svg(w, h, out, "Rank on puzzles against rank in games")


def size():
    w, h, X, Y = 760, 400, lambda v: 60 + v / 10 * 670, lambda v: 20 + (150 - v) / 350 * 320
    out = "".join(L(60, Y(v), 730, Y(v), "zero" if v == 0 else "grid") + T(52, Y(v) + 4, num(v) if v else "0", "end") for v in range(-200, 151, 50))
    out += "".join(T(X(v), 362, f"{v}M", "middle") for v in range(0, 11, 2)) + T(395, 388, "Parameters", "middle") + T(0, 12, "Elo")
    place = {"mxrv_ce_from_init": 1, "rmxrv": 1, "mxrv_lambda095": 1, "file_every_block": 1, "mxrv_lambda08": -1, "mxrv_lambda09": -1, "v5": -1, "Ejp0": 1, "qeu8": 1, "Ejp0r1": 1}
    for r in runs:
        out += dot(X(r["size"]), Y(r["elo"]), f"{r['name']}: {r['size']}M parameters, {num(r['elo'])} Elo", "hot" if r["name"] == "CE" else "")
        if r["run"] in place:
            side = place[r["run"]]
            dy = {"mxrv_lambda095": 9, "rmxrv": 0, "mxrv_lambda09": 12, "mxrv_lambda08": -1}.get(r["run"], 4)
            out += T(X(r["size"]) + 11 * side, Y(r["elo"]) + dy, r["name"], "start" if side > 0 else "end", "name" + (" bold" if r["name"] == "CE" else ""))
    return svg(w, h, out + T(X(8.27) - 14, Y(118), "the five relitecyc runs", "end", "name"), "Network size against Elo")


def stockfish_panels():
    w, h, left, gap = 860, 15 * 24 + 60, 130, 12
    pw = (w - left - 4 * gap) / 5
    out = ""
    for i, r in enumerate(runs):
        out += T(0, 48 + 24 * i + 14, r["name"], cls="name" + (" bold" if r["name"] == "CE" else ""))
    for k, (level, title) in enumerate(STOCKFISH):
        x = left + k * (pw + gap)
        out += T(x, 14, "Stockfish", cls="") + T(x, 32, title, cls="name bold") + L(x, 42, x, h - 14, "zero")
        for i, r in enumerate(runs):
            s = sf[r["run"], level]["score"]
            b = s * (pw - 44)
            y = 48 + 24 * i
            out += f'<g class="hit"><title>{esc(r["name"])} against Stockfish {title}: {pct(s)}</title><path d="M{x:.1f} {y}h{b - 3:.1f}q3 0 3 3v12q0 3 -3 3h{3 - b:.1f}z" class="bar {"hot" if r["name"] == "CE" else ""}"/></g>' + T(x + b + 5, y + 14, f"{100 * s:.1f}", cls="value")
    return svg(w, h, out, "Score of each model against five Stockfish levels, percent")


def ladder_chart():
    w, h, X = 760, len(LADDER) * 28 + 78, lambda s: 150 + s * 580
    out = key([(0, "hot", "CE"), (60, "", "R-mxrv")], 156, 14)
    out += "".join(L(X(v), 26, X(v), h - 44, "zero" if v == .5 else "grid") + T(X(v), h - 28, f"{v:.0%}", "middle") for v in (0, .25, .5, .75, 1)) + T(X(.5), h - 6, "Score against Stockfish (50% = equal)", "middle")
    for i, (level, title) in enumerate(LADDER):
        y, a, b = 40 + 28 * i, ladder["ce", level], ladder["mxrv", level]
        out += T(0, y + 4, title, cls="name") + L(X(b["score"]), y, X(a["score"]), y, "range quiet") + dot(X(b["score"]), y, f"R-mxrv, {title}: {pct(b['score'])}") + dot(X(a["score"]), y, f"CE, {title}: {pct(a['score'])}", "hot")
    return svg(w, h, out, "CE and R-mxrv against 11 Stockfish levels")


def lead():
    LOW, TOP = 0, 250
    shown = [m for m in long_run if LOW <= m["elo"] <= TOP]
    assert len(long_run) - len(shown) <= 3
    w, h, X, Y = 760, 330, lambda s: 50 + s / 900_000 * 675, lambda e: 18 + (TOP - e) / (TOP - LOW) * 250
    out = "".join(L(50, Y(v), 725, Y(v), "zero" if v == 0 else "grid") + T(42, Y(v) + 4, num(v) if v else "0", "end") for v in range(LOW, TOP + 1, 50))
    out += "".join(T(X(s), 292, f"{s // 1000}k" if s else "0", "middle") for s in range(0, 900_001, 100_000)) + T(395, 318, "Training step (both networks at the same step)", "middle") + T(0, 10, "Elo")
    out += "".join(f'<circle cx="{X(m["a"]["trainer_step"]):.1f}" cy="{Y(m["elo"]):.1f}" r="1.6" class="faint"/>' for m in shown)
    points = []
    for lo in range(0, CE_THROUGH, 10_000):
        g = [m for m in long_run if lo < m["a"]["trainer_step"] <= lo + 10_000]
        points.append((X(st.fmean(m["a"]["trainer_step"] for m in g)), Y(st.fmean(m["elo"] for m in g)), f"{lo + 1000:,} to {g[-1]['a']['trainer_step']:,}: {num(st.fmean(m['elo'] for m in g))} Elo, mean of {len(g)} matches"))
    out += f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)}" class="line hot"/>' + "".join(f'<g class="hit"><title>{esc(t)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="8" class="pad"/></g>' for x, y, t in points)
    return svg(w, h, out, "CE's Elo lead over R-mxrv by training step")


def trust():
    w, h, X, Y = 760, 440, lambda p: 60 + (p + 150) / 350 * 670, lambda e: 40 + (120 - e) / 240 * 330
    out = key([(0, "hot", "different loss, same step"), (190, "", "same run, later step")], 66, 16)
    out += "".join(L(60, Y(v), 730, Y(v), "zero" if v == 0 else "grid") + T(52, Y(v) + 4, num(v) if v else "0", "end") for v in range(-100, 101, 50))
    out += "".join(L(X(v), 40, X(v), 370, "zero" if v == 0 else "grid") + T(X(v), 388, num(v) if v else "0", "middle") for v in range(-150, 201, 50))
    out += T(395, 414, "Change in puzzle score (wide pElo, mean of 10 checkpoints)", "middle") + T(0, 32, "Elo change")
    names = {"loss": {"from step 0": "cross-entropy from step 0", "last 50,000": "cross-entropy, 50k steps", "0.95": "lambda 0.95", "0.8": "lambda 0.8"},
             "time": {"small": "R-mxrv +446k steps", "large": "relitecyc +350k steps"}, "self": {"early": "self-play 2, early", "run 1": "self-play 1", "final": "self-play 2, final"}}
    for n, s, m, p, k in CHANGES:
        if k in names:
            label = next(v for q, v in names[k].items() if q in n)
            out += dot(X(p), Y(m["elo"]), f"{n}: puzzles {num(p)} pElo, games {num(m['elo'])} Elo", "hot" if k == "loss" else "") + T(X(p) + (11 if p < 150 else -11), Y(m["elo"]) + (-7 if "early" in n else 4), label, "start" if p < 150 else "end", "name")
    return svg(w, h, out, "Change in puzzle score against change in game strength")


# ---- tables and text -----------------------------------------------------------------------------------------------
def table(head, rows, text_columns=1): return ("table", head, rows, text_columns)
main = table(["#", "Model", "Elo", "95% range", "Score", "Size", "Puzzle rank", "Best puzzle pElo", "Checkpoint pElo", "Checkpoint NLL"],
             [[r["rank"], r["name"], num(r["elo"]), f"{num(r['low'])} to {num(r['high'])}", f"{r['score']}%", f"{r['size']}M", r["puzzle"], f"{r['best']:,.0f}", f"{r['pelo']:,.0f}", f"{r['nll']:.3f}"] for r in runs], 2)
what = table(["Model", "What it is", "Checkpoint step", "File"], [[r["name"], r["what"], f"{r['step']:,}", f"`{r['file']}`"] for r in runs], 4)
changed = table(["Change", "Match", "Games", "Score", "Elo", "95% range", "Puzzle pElo change"], [[n, s, f"{m['games']:,}", pct(m["score"]), num(m["elo"]), f"{num(m['elo_low'])} to {num(m['elo_high'])}", num(p)] for n, s, m, p, _ in CHANGES], 2)
fish = table(["Model"] + [t for _, t in STOCKFISH], [[r["name"]] + [pct(sf[r["run"], l]["score"]) for l, _ in STOCKFISH] for r in runs])
eleven = table(["Stockfish level", "Games each", "CE", "R-mxrv", "CE's lead in Elo"], [[t, f"{ladder['ce', l]['games']:,}", pct(ladder["ce", l]["score"]), pct(ladder["mxrv", l]["score"]), num(ladder["ce", l]["elo"] - ladder["mxrv", l]["elo"])] for l, t in LADDER])
cross = ("cross", ["Row's score, %"] + [str(r["rank"]) for r in runs], [[f"{r['rank']} {r['name']}"] + ["–" if r is o else f"{100 * versus[r['run'], o['run']]:.0f}" for o in runs] for r in runs], 1)
elo_table = table(["Elo lead", "Expected score"], [[num(e), f"{100 / (1 + 10 ** (-e / 400)):.0f}%"] for e in (0, 25, 50, 100, 200, 400)])
bands = table(["Steps", "Matches", "CE's mean lead in Elo"], [[f"{lo + 1000:,}–{min(lo + 100_000, CE_THROUGH):,}", len(g), num(st.fmean(m["elo"] for m in g))] for lo in range(0, CE_THROUGH, 100_000) for g in [[m for m in long_run if lo < m["a"]["trainer_step"] <= lo + 100_000]]])


def check(text, *facts):
    """The sentence, after confirming that each figure in it rounds from the data."""
    for shown, value in facts:
        assert abs(shown - value) <= 0.5 + 1e-9, (shown, value, text)
    return text
E_ = lambda name: equal[name]["elo"]
P = lambda s: ("p", s)
H = lambda s: ("h", s)
B = lambda *items: ("ul", items)
C = lambda name, svg_, caption: ("chart", name, svg_, caption)
late = st.fmean(m["elo"] for m in ce_now)
TITLE = "Plain cross-entropy nearly matches networks 4.6 times larger"
LEAD = "Fifteen of our best networks played each other and Stockfish: 42,000 games among themselves and 39,000 against Stockfish. How a network was trained mattered almost as much as how big it was, and puzzle scores hid that."
body = [
    C("ranking", ranking(), "All 15 models ranked by games. Dots are Elo against the group's average; lines are 95% ranges. CE, the run now training, is highlighted."),
    H("What surprised us"),
    B(check(f"**A small network almost caught the big ones.** CE has 1.79M parameters and is 32 Elo behind the best 8.27M network. The same small network trained with our usual loss (R-mxrv) is 93 Elo behind CE.", (32, by["relitecyc"]["elo"] - by["mxrv_ce_from_init"]["elo"]), (93, by["mxrv_ce_from_init"]["elo"] - by["rmxrv"]["elo"])),
      "**The second-best puzzle solver is a middling player.** Lambda 0.8 is 2nd on puzzles and 10th in games. CE is the reverse: 12th on puzzles, 5th in games.",
      check(f"**Self-play made our network worse.** After 66 promotions, each after beating the previous champion in our arena, the final self-play champion loses to the network it started from by 91 Elo. An early champion from the same run is only level with it.", (-91, E_("selfplay-final-champion-vs-seed")), (3, E_("selfplay-Ejp0-vs-seed"))),
      check("**The memory tables added nothing in games.** At the same training step, the network with Engram memory scores exactly 50.0% against the plain one. Its low place in the ranking comes from having trained for less time.", (50, 100 * equal["memory-vs-baseline-508k"]["score"])),
      check(f"**An old large network loses to a new small one.** v5 has 8.45M parameters and scores 26% against CE and 39% against R-mxrv.", (26, 100 * versus["v5", "mxrv_ce_from_init"]), (39, 100 * versus["v5", "rmxrv"])),
      "**No rock-paper-scissors.** One Elo number per model predicts all 105 pairings about as well as chance allows. No model has a style that specially beats another."),
    H("What each change was worth"),
    P("The ranking mixes many differences at once. This chart isolates them: each row is a direct match in which one main thing changed. The size comparison is the exception, because those two runs also differ in learning rate and loss details."),
    C("changes", changes(), "Elo gained by each change, with 95% ranges over openings. A range does not say how much a second training run would differ."),
    changed,
    H("What we can learn"),
    B("**Copying strong players' moves works better than judging them by the result.** Our usual loss trusts a move less if its player lost. In games between strong players, most moves by the loser are still good, so that throws away useful examples. CE copies them all. This explanation fits the data but is not proven: we have not tried it on weaker players' games, where it could fail.",
      "**Choosing between losses needs games, not puzzles.** Every puzzle has a winning tactic; most positions in a game do not. In our earlier test on ordinary positions, the lambda 0.8 network captured more often and made more serious mistakes than R-mxrv, while the cross-entropy fork made fewer.",
      "**Puzzles are still a fair progress meter within one run.** When only training time changed, puzzle score and game strength mostly moved together, including the decline in self-play run 2. Self-play run 1 is an exception: its puzzles held steady while it lost 53 Elo.",
      "**Promotion needs a fixed yardstick.** Beating the previous champion 66 times did not add up to progress. A self-play run should also play a frozen reference, such as its own starting network, before a promotion counts.",
      check("**More training still pays, but slowly.** The small network gained 68 Elo from 446,000 more steps; the large one gained 30 from 350,000.", (68, E_("rmxrv-954k-vs-508k")), (30, E_("relitecyc-760k-vs-410k"))),
      "**Training data may matter more than size.** The four models that descend from ordinary Lichess games hold the last four places. They are also older designs, so we cannot yet separate the data from the design."),
    H("Puzzles against games"),
    P("**Puzzle rank** is a model's place among these 15 by puzzle score alone, 1 being best. The score is pElo on 4,435 Lichess puzzles, averaged over the model's best 10 checkpoints in a row. No games count toward it."),
    C("puzzle-rank", slope(), "Rank on puzzles (left) against rank in games (right). Faint lines moved fewer than four places."),
    P("Across the 15, rank agreement with the game results is 0.95 for Stockfish scores, 0.68 for puzzle pElo and 0.38 for puzzle loss (NLL), where 1 means the same order."),
    C("trust", trust(), "When only training time changes, puzzles and games mostly agree. When the loss changes, they do not: the lambda networks gained the most on puzzles and almost nothing in games."),
    H("Size against strength"),
    C("size", size(), "Network size against Elo. The smallest networks span 167 Elo, so size alone predicts little here."),
    H("Against Stockfish"),
    P("Stockfish played at three of its Elo settings with 0.1 seconds per move (200 games each), and at full strength but limited to 1 or 100 positions per move (1,000 games each). It only measures our networks; it never trains them."),
    C("stockfish", stockfish_panels(), "Score against each Stockfish level, in percent. 50 is equal; higher is better."),
    fish,
    P("Treat these levels as fixed opponents, not true ratings. CE's results against the Elo settings imply anything from about 1,570 to 2,150."),
    H("CE and R-mxrv against 11 levels"),
    P("These two are the same network trained on the same data in the same order. Only the loss differs. Both played at step 838,000."),
    C("ladder", ladder_chart(), "CE scores higher at every level, and its lead does not shrink against stronger opponents. 1, 10 and 30 positions are effectively one opponent."),
    eleven,
    H("CE's lead during training"),
    C("lead", lead(), f"CE's Elo lead over R-mxrv at the same step: 10,000 games at every 1,000 steps from 1,000 to {CE_THROUGH:,}. The line is the mean of each 10 checkpoints; faint dots are single matches."),
    P(f"The lead averaged {num(st.fmean(m['elo'] for m in long_run[:100]))} Elo over the first 100,000 steps, shrank as R-mxrv caught up, and has held near {num(late)} since about step 600,000. CE learns faster and has stayed ahead so far. The run continues to 1,000,000."),
    bands,
    H("Every pairing"),
    P("Each cell is the row's score in percent over 400 games. Columns follow the same ranking."),
    cross,
    H("What to try next"),
    ("ol", ["**Plain cross-entropy on the large network.** Fork relitecyc with the cross-entropy loss for 50,000 steps. The same change gave the small network 59 Elo in 50,000 steps, so this is the cheapest test with the largest likely gain.",
            "**Test the \"strong games\" explanation.** Train the cross-entropy loss on ordinary Lichess games against our usual loss. If the explanation is right, its lead should shrink or vanish.",
            "**Add a fixed opponent to the arena** before any new self-play run, so that promotions cannot drift downhill.",
            "**Pick checkpoints and losses by games.** 10,000 games between two of our networks take under a minute on an idle Mac."]),
    P("None of these has been started. The first two need the owner's go-ahead."),
    H("Full ranking table"),
    main,
    H("Reading the numbers"),
    B("**Elo** measures game strength. Only differences matter; here the average of the 15 models is 0.",
      "**Score** counts a win as 1 and a draw as half.",
      "**pElo** is the puzzle rating at which a model would find the right first move half the time. Higher is better.",
      "**NLL** is how surprised the model is by the right puzzle move. Lower is better.",
      "**Size** is the number of parameters, the values that training adjusts.",
      "**Lambda** sets how far ahead the value-change loss looks when it judges a move."),
    elo_table,
    H("How the models were chosen"),
    P("We ranked every recorded run by its best mean puzzle score over 10 checkpoints in a row, and took the top 15. Each is represented by the saved checkpoint closest to that mean, not the luckiest one. Runs with fewer than 10 scored checkpoints were left out. For the two self-play runs, the checkpoint is a promoted champion."),
    what,
    H("Limits"),
    B("One checkpoint stands for each run. The ranges cover games and openings, not how much another checkpoint or a second training run would differ.",
      "The top three are too close to separate, and so are 4th and 5th.",
      "The runs differ in training length, data, size and loss, so a place in the ranking does not say which of these caused it.",
      "All our networks play their first choice with no search. Openings are the first 8 plies of held-out strong games, each played with both colors.",
      "Models with different board encodings met through an outside match program (cutechess). In a 200-game check, the two programs gave the same pair 63.5% and 60.0%."),
    H("Reproduce"),
    ("code", "cd experiments/20261231-top15-tournament\npython3 choose_competitors.py      # the 15 checkpoints\npython3 round_robin.py 400         # every pairing\npython3 equal_footing.py           # the same-step and before/after matches\npython3 report.py > report.txt     # ratings\npython3 strength_report.py         # this report"),
    P("Our build: DCM-3240-f4e179df. Stockfish: dev-20260529-b1053e60. The Stockfish commands and every match record are in `experiments/20261231-top15-tournament/` and `experiments/20261231-stockfish-ladder/`; the loss experiments are in `experiments/20261222-move-credit-signal/`."),
]
assert all(by[r]["rank"] >= 12 for r in ("v5", "qeu8", "Ejp0", "Ejp0r1")) and by["mxrv_ce_from_init"]["elo"] - by["mxrv_lambda09"]["elo"] == 167
assert sum(m["games"] for m in pairs) == 42_000 and sum(m["games"] for m in sf.values()) == 39_000
assert round(arms["uniform", True]["elo"]) == 59 and round(E_("selfplay-Ejp0r1-vs-seed")) == -53

# ---- Markdown ------------------------------------------------------------------------------------------------------
COLORS = {"light": dict(bg="#ffffff", ink="#111a30", soft="#56607a", grid="#e3e6ee", zero="#a9b1c4", base="#2f5fc4", hot="#d6105a", quiet="#b9c4dd"),
          "dark": dict(bg="#101a33", ink="#eef1fa", soft="#a9b3cc", grid="#26324f", zero="#5a678a", base="#6f98f0", hot="#ff4d8d", quiet="#47557c")}
chart_css = """text{font:13px system-ui,-apple-system,"Segoe UI",sans-serif;fill:var(--soft);font-variant-numeric:tabular-nums}.name,.value{fill:var(--ink)}.bold{font-weight:700}
.grid{stroke:var(--grid)}.zero{stroke:var(--zero)}.range{stroke:var(--base);stroke-width:2;opacity:.6}.range.hot{stroke:var(--hot)}.range.quiet{stroke:var(--quiet);opacity:1}
.dot{fill:var(--base);stroke:var(--bg);stroke-width:2}.dot.hot,.bar.hot{fill:var(--hot)}.dot.ink{fill:var(--ink)}.dot.quiet{fill:var(--quiet)}.bar{fill:var(--base)}.pad{fill:transparent}
.slope{stroke:var(--base);stroke-width:2}.slope.hot{stroke:var(--hot);stroke-width:3}.slope.ink{stroke:var(--ink);stroke-width:3}.slope.quiet{stroke:var(--quiet)}
.line{fill:none;stroke-width:2.5;stroke:var(--hot)}.faint{fill:var(--quiet)}"""
def flat_css(c): return re.sub(r"var\(--(\w+)\)", lambda m: c[m[1]], chart_css)
folder = root / "documentation/model-strength-rankings"
folder.mkdir(exist_ok=True)
md = [f"# Model strength rankings (2026-12-31)\n\n**{TITLE}.** {LEAD}\n\nThe same report as a page: `documentation/artifacts/model-strength-rankings.html`. Both are written by `experiments/20261231-top15-tournament/strength_report.py`; edit that, not this file.\n"]
def md_table(head, rows, n): return "| " + " | ".join(head) + " |\n|" + "".join("---|" if i < n else "---:|" for i in range(len(head))) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"
for b in body:
    k = b[0]
    if k == "h": md.append(f"## {b[1]}\n")
    elif k == "p": md.append(b[1] + "\n")
    elif k == "ul": md.append("\n".join("- " + i for i in b[1]) + "\n")
    elif k == "ol": md.append("\n".join(f"{i}. {t}" for i, t in enumerate(b[1], 1)) + "\n")
    elif k == "code": md.append("```bash\n" + b[1] + "\n```\n")
    elif k == "chart":
        w, h = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', b[2]).groups())
        pic = b[2].replace(f'viewBox="0 0 {w} {h}"', f'width="{w + 32}" height="{h + 32}" viewBox="-16 -16 {w + 32} {h + 32}"', 1)
        pic = pic.replace('xmlns="http://www.w3.org/2000/svg">', f'xmlns="http://www.w3.org/2000/svg"><style>{flat_css(COLORS["light"])}</style><rect x="-16" y="-16" width="100%" height="100%" fill="#ffffff"/>', 1)
        (folder / f"{b[1]}.svg").write_text(pic + "\n")
        md.append(f"![{b[3]}](model-strength-rankings/{b[1]}.svg)\n\n*{b[3]}*\n")
    else: md.append(md_table(*b[1:]))
(root / "documentation/model-strength-rankings.md").write_text("\n".join(md))

# ---- page ----------------------------------------------------------------------------------------------------------
def rich(s): return re.sub(r"`(.+?)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(str(s), quote=False)))
def html_table(kind, head, rows, n):
    def cell(i, v, first):
        cls = ("name" if i == (1 if head[0] == "#" else 0) else "") if i < n else "n"
        shade = ""
        if kind == "cross" and i and v != "–":
            d = (int(v) - 50) / 40
            shade = f' style="background:color-mix(in srgb,var({"--base" if d > 0 else "--hot"}) {min(abs(d), 1) * 55:.0f}%,transparent)"'
        return f'<td class="{cls}"{shade}>{rich(v)}</td>'
    return f'<div class="scroll" tabindex="0"><table class="{kind}"><thead><tr>' + "".join(f'<th class="{"" if i < n else "n"}">{esc(h)}</th>' for i, h in enumerate(head)) + "</tr></thead><tbody>" + "".join(f'<tr class="{"ce" if "CE" in (r[0], r[1]) or r[0] == "5 CE" else ""}">' + "".join(cell(i, v, i == 0) for i, v in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>"
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
def block(b):
    k = b[0]
    if k == "p": return f"<p>{rich(b[1])}</p>"
    if k in ("ul", "ol"): return f"<{k}>" + "".join(f"<li>{rich(i)}</li>" for i in b[1]) + f"</{k}>"
    if k == "code": return f"<pre>{esc(b[1])}</pre>"
    if k == "chart": return f'<figure><div class="scroll" tabindex="0">{b[2]}</div><figcaption>{rich(b[3])}</figcaption></figure>'
    return html_table(*b)
sections, current = [], None
for b in body[1:]:
    if b[0] == "h": current = [b[1], []]; sections.append(current)
    else: current[1].append(block(b))
nav = ["What surprised us", "What each change was worth", "What we can learn", "Puzzles against games", "Against Stockfish", "CE's lead during training", "What to try next", "Full ranking table"]
theme = lambda c: "".join(f"--{k}:{v};" for k, v in c.items())
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Model strength rankings</title>
<meta name="claude:search" content="A report ranking fifteen chess neural networks by games against each other and against Stockfish, with charts and tables. It compares puzzle scores with game strength, shows what each training change was worth in Elo, and lists surprises, lessons and next tests. A tournament crosstable and leaderboard for the Drew's Chess Machine project.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=EB+Garamond:wght@400;600;700&display=swap">
<style>
:root{{color-scheme:light;{theme(COLORS['light'])}--band:#0b1f4b}}
@media(prefers-color-scheme:dark){{:root{{color-scheme:dark;{theme(COLORS['dark'])}--band:#070f26}}}}
:root[data-theme=light]{{color-scheme:light;{theme(COLORS['light'])}--band:#0b1f4b}}
:root[data-theme=dark]{{color-scheme:dark;{theme(COLORS['dark'])}--band:#070f26}}
*{{box-sizing:border-box;min-width:0}}html{{scroll-padding-top:16px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:19px/1.5 "Apple Garamond","EB Garamond",Garamond,Georgia,serif;overflow-x:clip}}
header{{background:var(--band);color:#fff;padding:clamp(28px,5vw,60px) max(5vw,16px)}}
header>div,main,nav{{max-width:1040px;margin-inline:auto}}
h1{{font-size:clamp(34px,5vw,52px);line-height:1.05;margin:0 0 14px;font-weight:700;text-wrap:balance}}
header p{{font-size:21px;margin-block:0;max-width:44em}}header .when{{font-size:16px;opacity:.8;margin-top:14px}}
nav{{display:flex;gap:4px 22px;padding:16px max(5vw,16px);overflow-x:auto;white-space:nowrap}}nav a{{flex:none;color:var(--base);padding:10px 0}}
main{{padding:0 16px 64px}}section{{padding-top:36px}}
h2{{font-size:32px;line-height:1.1;margin:0 0 14px;font-weight:700}}p,li{{max-width:68ch}}ul,ol{{padding-left:22px}}li{{margin-bottom:10px}}
figure{{margin:22px 0 28px}}figcaption{{color:var(--soft);font-size:17px;max-width:70ch;margin-top:8px}}
.scroll{{overflow-x:auto}}.scroll svg{{display:block;width:100%;min-width:600px;height:auto}}
table{{border-collapse:collapse;font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums;margin:18px 0;min-width:min(100%,420px)}}
th,td{{padding:8px 12px 8px 0;text-align:left;border-bottom:1px solid var(--grid);vertical-align:top}}th{{color:var(--soft);font-weight:600;vertical-align:bottom}}.n{{text-align:right;padding:8px 0 8px 14px;white-space:nowrap}}
.name{{font-weight:600}}.ce .name{{color:var(--hot)}}.cross td.n,.cross th.n{{text-align:center;padding:7px 4px;min-width:36px}}.cross .name{{white-space:nowrap}}
td code{{font-size:12px}}code,pre{{font-family:ui-monospace,Menlo,monospace;font-size:14px;overflow-wrap:anywhere}}pre{{overflow-x:auto;border:1px solid var(--grid);padding:14px;overflow-wrap:normal}}
a:focus-visible,.scroll:focus-visible{{outline:2px solid var(--base);outline-offset:3px}}.hit:hover .dot{{stroke:var(--ink)}}.hit:hover .bar{{opacity:.8}}
@media(max-width:600px){{table{{font-size:13px}}figcaption::before{{content:"Swipe the chart sideways to see all of it. "}}.scroll .name{{position:sticky;left:0;background:var(--bg);max-width:38vw}}}}
{chart_css}
</style></head><body>
<header><div><h1>{esc(TITLE)}</h1><p>{esc(LEAD)}</p><p class="when">Drew's Chess Machine, December 31, 2026. CE is still training; it played this tournament from step 769,000.</p></div></header>
<nav aria-label="Sections">{"".join(f'<a href="#{slug(n)}">{esc(n)}</a>' for n in nav)}</nav>
<main>{block(body[0])}
{"".join(f'<section id="{slug(t)}"><h2>{esc(t)}</h2>{"".join(c)}</section>' for t, c in sections)}
</main></body></html>
"""
assert all(any(slug(n) == slug(t) for t, _ in sections) for n in nav)
(root / "documentation/artifacts/model-strength-rankings.html").write_text(page)
for n, s, m, p, k in CHANGES: print(f"{m['elo']:+5.0f} Elo {p:+5.0f} pElo  {n}")
print("late lead", round(late, 1), "first ten", round(st.fmean(m["elo"] for m in long_run[:10]), 1), "| arms", list(arms), "|", len(page))
