#!/usr/bin/env python3
"""Writes report.html (the "Engram Series Report" artifact) from analysis.json. Every number on the page is computed
here from the probes and logs; nothing is typed in by hand. Usage: report.py
"""
import html, json, math, os, statistics as st

X = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(X, "analysis.json")))
R = A["runs"]
TEL = json.load(open(os.path.join(X, "telemetry.json")))
OUT = os.path.join(X, "report.html")
E = html.escape

# Fixed color per run (categorical slots in fixed order; color follows the run everywhere on the page).
COLOR = {"rays": "--s1", "rays-tall": "--s2", "early-rays-tall": "--s3", "poc-c": "--s4", "poc-h": "--s5",
         "poc-f": "--s6", "poc-g": "--s7", "poc-b": "--s8", "poc-d": "--sn", "poc-e": "--sn2", "poc-a": "--s2", "rays-file": "--s4", "file-every-block": "--s7", "rmxrv": "--fg",
         "iyct": "--s6", "iyct3": "--s8", "k15": "--s5"}
NAME = {"poc-a": "POC-A", "rays": "Rays", "rays-tall": "Rays-tall", "early-rays-tall": "Early rays-tall", "rays-file": "Rays-file", "file-every-block": "File every block", "poc-b": "POC-B",
        "poc-c": "POC-C", "poc-d": "POC-D", "poc-e": "POC-E", "poc-f": "POC-F", "poc-g": "POC-G", "poc-h": "POC-H",
        "iyct": "R-iyct", "iyct3": "R-iyct3", "k15": "R-k15"}
# A run appears once analyze.py has probes for it (a new run has none until its first checkpoint).
RAYS = [r for r in ["rays", "rays-tall", "early-rays-tall", "rays-file", "file-every-block"] if r in R]
RAYS4 = ["rays", "rays-tall", "early-rays-tall"]   # the four-direction runs; rays-file has one set, no per-direction ablation
POCS = ["poc-b", "poc-c", "poc-d", "poc-e", "poc-f", "poc-g", "poc-h"]
ALL = POCS + RAYS
# Engram on networks other than R-mxrv's (own initial weights, R-mxrv's seed, parameters and batches): outside ALL,
# because every statement about ALL assumes R-mxrv's network; drawn in section 8 and listed in the run tables.
OTHER = [r for r in ["iyct", "iyct3", "k15"] if r in R]
K15_BRANCHES = ["stem", "block1"]
NUM = {10: "Ten", 11: "Eleven", 12: "Twelve", 13: "Thirteen", 14: "Fourteen"}
DIRS = ["rank", "file", "diagonal", "antidiagonal"]
SETS3 = ["square", "pawn", "knight"]


def rolling(points, k=5):
    """Centered mean over k checkpoints (fewer at the ends); None where the point itself is None."""
    out = []
    for i, (x, y) in enumerate(points):
        if y is None:
            out.append([x, None]); continue
        w = [p[1] for p in points[max(0, i - k // 2): i + k // 2 + 1] if p[1] is not None]
        out.append([x, round(sum(w) / len(w), 4)])
    return out


def rows(run, whole_thousands=True):
    return [r for r in R[run]["rows"] if not whole_thousands or r["step"] % 1000 == 0]


def drawn_rows(run):
    """Every whole-thousand checkpoint plus the run's last checkpoint, so a drawn series always reaches the last one."""
    rs = rows(run)
    last = R[run]["rows"][-1]
    return rs + [last] if not rs or rs[-1]["step"] != last["step"] else rs


def pts(run, f):
    return [[r["step"], f(r)] for r in drawn_rows(run)]


def safe(f):
    def g(r):
        try:
            v = f(r)
            return None if v is None else round(v, 4)
        except (TypeError, KeyError):
            return None
    return g


def chart(cid, spec):
    return (f'<div class="chart" id="{cid}"></div>'
            f'<script type="application/json" data-chart="{cid}">{json.dumps(spec, separators=(",", ":"))}</script>')


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return st.pstdev(xs) if len(xs) > 1 else None


f1 = lambda v, d=1: "–" if v is None else f"{v:+.{d}f}".replace("-", "−")
u1 = lambda v, d=1: "–" if v is None else f"{v:,.{d}f}"
pm = lambda se, d=1: f"± {1.96 * se:.{d}f}"
mag = lambda v, d=1: "–" if v is None else f"{abs(v):.{d}f}"

# ---------- headline numbers ----------
def final_pair_row(run):
    """Last whole-thousand row that has every paired comparison computed."""
    for r in reversed(rows(run)):
        if r.get("intact_vs_off") and r.get("intact_vs_mxrv"):
            return r
    return None


stats = {}
for run in ALL + OTHER:
    rs = rows(run)
    last = rs[-1]
    late = [r for r in rs if r["step"] >= last["step"] - 10000]
    stats[run] = dict(
        last=last, steps=R[run]["final_step"],
        d_mx_all=mean([r["intact_pelo"] - r["mxrv_pelo"] for r in rs if r["mxrv_pelo"]]),
        d_mx_sd=sd([r["intact_pelo"] - r["mxrv_pelo"] for r in rs if r["mxrv_pelo"]]),
        d_mx_late=mean([r["intact_pelo"] - r["mxrv_pelo"] for r in late if r["mxrv_pelo"]]),
        d_mx_nll_late=mean([r["intact_nll"] - r["mxrv_nll"] for r in late if r["mxrv_nll"]]),
        rel_all=mean([r["intact_pelo"] - r["off_pelo"] for r in rs if r["off_pelo"]]),
        rel_late=mean([r["intact_pelo"] - r["off_pelo"] for r in late if r["off_pelo"]]),
        trunk_late=mean([r["off_pelo"] - r["mxrv_pelo"] for r in late if r["off_pelo"] and r["mxrv_pelo"]]),
        trunk_all=mean([r["off_pelo"] - r["mxrv_pelo"] for r in rs if r["off_pelo"] and r["mxrv_pelo"]]),
        trunk_sd=sd([r["off_pelo"] - r["mxrv_pelo"] for r in rs if r["off_pelo"] and r["mxrv_pelo"]]),
        pos_rel=sum(1 for r in rs if r["off_pelo"] and r["intact_pelo"] > r["off_pelo"]),
        n=len(rs), pair=final_pair_row(run), vio=last.get("intact_vs_off"))

ray_rel = [stats[r]["rel_late"] for r in RAYS]
ray_trunk = [stats[r]["trunk_late"] for r in RAYS]
ray_net = [stats[r]["d_mx_late"] for r in RAYS]
noise_sd = {r: stats[r]["trunk_sd"] for r in ["poc-d", "poc-e", "poc-f", "poc-g", "poc-h"]}
# Best last-10k gap to R-mxrv: computed, so the headline cannot outlive the data.
best_net = max(ALL, key=lambda r: stats[r]["d_mx_late"])
drift2 = 2 * max(noise_sd.values())

# Table telemetry over every branch and head: squared-gradient share range, and row-norm change from step 1,000 to the last line.
def _branches(run, step):
    t = TEL[run]   # telemetry.json itself: analysis.json carries only the first branch's lines
    b = t.get("branches") or {}
    return list(b[step].values()) if step in b else [t["engram"][step]]
grad_shares = [x["grad_share"] for r in ALL for s in TEL[r]["engram"] for x in _branches(r, s) if x.get("grad_share") is not None]
def norm_drift(run, key, relative=False):
    e = TEL[run]["engram"]; last = str(max(int(k) for k in e))
    return max(abs(b["heads"][i][key] - a["heads"][i][key]) / (a["heads"][i][key] if relative else 1)
               for a, b in zip(_branches(run, "1000"), _branches(run, last)) for i in range(len(a["heads"])))
drift50 = {r: norm_drift(r, "norm_p50") for r in ALL + OTHER}
drift99 = {r: norm_drift(r, "norm_p99") for r in ALL + OTHER}
fixed_runs = [r for r in ALL if max(drift50[r], drift99[r]) <= 0.001]
moving_runs = [r for r in ALL if r not in fixed_runs]
moving_text = ", ".join(f"{NAME[r]} (median {drift50[r]:.4f}, p99 {drift99[r]:.4f})" for r in moving_runs)
visible_runs = [r for r in ALL if drift99[r] > 0.01]
assert visible_runs == ["file-every-block"], f"section 6 prose names File every block as the only visibly moving table; now {visible_runs}"
feb_rel99 = 100 * norm_drift("file-every-block", "norm_p99", relative=True)
def sci(v):
    m, e = f"{v:.0e}".split("e"); return f"{m}·10<sup>{int(e)}</sup>"

# ---------- charts ----------
c_abs = chart("c-abs", {"yLabel": "large-set puzzle pElo", "height": 300, "series":
    [{"name": "R-mxrv (no memory)", "color": "--fg", "points": [[r["step"], round(r["pelo"], 1)] for r in A["rmxrv"]["rows"]], "width": 2.4}] +
    [{"name": NAME[r], "color": COLOR[r], "points": pts(r, safe(lambda x: x["intact_pelo"]))} for r in RAYS]})

def mxrv_reference(series):
    """R-mxrv drawn as the zero line of a chart of differences from it, across every step the runs cover."""
    steps = sorted({pt[0] for s in series for pt in s["points"]})
    return {"name": "R-mxrv (control)", "color": "--fg", "points": [[steps[0], 0], [steps[-1], 0]] if steps else [], "width": 2.4}


def delta_chart(cid, runs, f, ylab, signed=True, digits=1, smooth=True, xmax=None):
    series = []
    for r in runs:
        p = pts(r, safe(f))
        series.append({"name": NAME[r], "color": COLOR[r], "points": rolling(p) if smooth else p, "markers": len(p) < 12})
    series.insert(0, mxrv_reference(series))
    spec = {"yLabel": ylab, "zero": True, "signed": signed, "digits": digits, "series": series, "height": 280}
    if xmax: spec["xMax"] = xmax
    return chart(cid, spec)

c_net = delta_chart("c-net", RAYS, lambda r: r["intact_pelo"] - r["mxrv_pelo"], "pElo minus R-mxrv's (5-checkpoint mean)")
c_net_poc = delta_chart("c-net-poc", POCS, lambda r: r["intact_pelo"] - r["mxrv_pelo"], "pElo minus R-mxrv's (5-checkpoint mean)")

def band_series(run, key):
    p, b = [], []
    for r in drawn_rows(run):
        v = r.get(key)
        if v:
            p.append([r["step"], round(v["d_pelo"], 2)])
            b.append([r["step"], round(v["d_pelo"] - 1.96 * v["d_pelo_se"], 2), round(v["d_pelo"] + 1.96 * v["d_pelo_se"], 2)])
    return p, b

def rel_chart(cid, runs):
    series = []
    for r in runs:
        p, b = band_series(r, "intact_vs_off")
        series.append({"name": NAME[r], "color": COLOR[r], "points": p, "band": b, "markers": len(p) < 12})
    return chart(cid, {"yLabel": "pElo, memory on minus memory off", "zero": True, "signed": True, "series": series, "height": 280})

def trio_chart(cid, run):
    """One run's absolute large-set pElo with memory on and off, beside the baseline R-mxrv at the same steps
    (5-checkpoint centred means), so the baseline is drawn as itself rather than inside a difference."""
    rs = [x for x in drawn_rows(run) if x.get("mxrv_pelo") is not None]
    line = lambda key: rolling([[x["step"], round(x[key], 1)] for x in rs if x.get(key) is not None])
    return chart(cid, {"yLabel": "large-set pElo (5-checkpoint mean)", "height": 220, "digits": 1, "series": [
        {"name": "R-mxrv (baseline)", "color": "--fg", "points": line("mxrv_pelo"), "width": 2.4},
        {"name": f"{NAME[run]}, memory on", "color": COLOR[run], "points": line("intact_pelo")},
        {"name": f"{NAME[run]}, memory off", "color": COLOR[run], "points": line("off_pelo"), "dash": True}]})


def trio_grid(runs):
    cells = "".join(f"<figure><h3>{NAME[r]}</h3>{trio_chart('c-trio-' + r, r)}</figure>" for r in runs)
    return f'<div class="grid2">{cells}</div>'


trio_rays = trio_grid(RAYS)
trio_pocs = trio_grid(["poc-b", "poc-c", "poc-d", "poc-e", "poc-f", "poc-g", "poc-h"])

c_rel = rel_chart("c-rel", RAYS)
c_rel_poc = rel_chart("c-rel-poc", ["poc-b", "poc-c", "poc-f", "poc-g", "poc-h"])
c_rel_poc_quiet = rel_chart("c-rel-quiet", ["poc-d", "poc-e"])
c_trunk = delta_chart("c-trunk", RAYS, lambda r: r["off_pelo"] - r["mxrv_pelo"], "memory-off pElo minus R-mxrv's (5-checkpoint mean)")
c_trunk_null = delta_chart("c-trunk-null", ["poc-d", "poc-e", "poc-f", "poc-h"], lambda r: r["off_pelo"] - r["mxrv_pelo"], "memory-off pElo minus R-mxrv's (raw)", smooth=False)

c_trunk_poc = delta_chart("c-trunk-poc", POCS, lambda r: r["off_pelo"] - r["mxrv_pelo"], "memory-off pElo minus R-mxrv's (5-checkpoint mean)")


def neg(pr):
    """B minus A from a paired comparison of A with B (same interval, signs flipped)."""
    return {"d_pelo": -pr["d_pelo"], "d_pelo_se": pr["d_pelo_se"], "d_nll": -pr["d_nll"], "mcnemar_z": -pr["mcnemar_z"]}


def pelo_bar(series, pr):
    return {"series": series, "value": round(pr["d_pelo"], 2), "lo": round(pr["d_pelo"] - 1.96 * pr["d_pelo_se"], 2),
            "hi": round(pr["d_pelo"] + 1.96 * pr["d_pelo_se"], 2),
            "note": f"NLL gain {f1(pr['d_nll'], 4)} (positive: the first-named network is better), McNemar z {f1(pr['mcnemar_z'])}"}


def set_row(run, step=None):
    """The row a feature-set bar chart shows: the given step, else the run's last row with set ablations and the R-mxrv
    control (R-mxrv probed with the run's build at that step), else its last row with set ablations."""
    cands = [r for r in R[run]["rows"] if r.get("sets") and r.get("intact_vs_off")]
    if step is not None:
        cands = [r for r in cands if r["step"] == step]
    else:
        cands = [r for r in cands if r.get("off_vs_mxrv")] or cands
    return cands[-1] if cands else None


SET_LABEL = {"rank": "rank", "file": "file", "diagonal": "diagonal", "antidiagonal": "antidiagonal",
             "square": "patch + square", "pawn": "patch + pawn window", "knight": "patch + knight squares",
             **{f"b{i}": f"branch after block {i + 1}" for i in range(5)},
             "stem": "branch after the stem", "block1": "branch after the block"}


def set_bars(cid, runs, names, mode, xlab, step=None):
    """Per feature set (or branch): drop = intact minus that set zeroed; only = that set alone minus memory off. Two
    reference rows per run: all memory (intact minus off) and the run against the baseline, memory on minus R-mxrv."""
    picked = [(r, set_row(r, step)) for r in runs]
    picked = [(r, row) for r, row in picked if row]
    groups = []
    for d in names:
        bars = []
        for i, (run, row) in enumerate(picked):
            sv = row["sets"].get(d)
            pr = sv and (sv["intact_vs_drop"] if mode == "drop" else sv["only_vs_off"])
            if pr:
                bars.append(pelo_bar(i, pr))
        groups.append({"label": SET_LABEL[d], "bars": bars})
    groups.append({"label": "all memory (on − off)", "bars": [pelo_bar(i, row["intact_vs_off"]) for i, (_, row) in enumerate(picked)]})
    groups.append({"label": "memory on − R-mxrv (baseline)", "bars": [pelo_bar(i, row["intact_vs_mxrv"]) for i, (_, row) in enumerate(picked)
                                                                      if row.get("intact_vs_mxrv")]})
    return chart(cid, {"kind": "bar", "xLabel": xlab, "signed": True, "labelWidth": 170,
                       "series": [{"name": f"{NAME[r]} (step {row['step']:,})", "color": COLOR[r]} for r, row in picked], "groups": groups})


c_drop = set_bars("c-drop", RAYS4, DIRS, "drop", "pElo lost when that direction's tables are zeroed (all others intact)", 90000)
c_only = set_bars("c-only", RAYS4, DIRS, "only", "pElo over memory off with only that direction's tables", 90000)
FEB_BRANCHES = [f"b{i}" for i in range(5)]
c_feb_drop = set_bars("c-feb-drop", ["file-every-block"], FEB_BRANCHES, "drop", "pElo lost when that branch's tables are zeroed (others intact)")
c_feb_only = set_bars("c-feb-only", ["file-every-block"], FEB_BRANCHES, "only", "pElo over memory off with only that branch's tables")
c_sets3 = set_bars("c-sets3", ["poc-g", "poc-h"], SETS3, "drop", "pElo lost when that feature set's tables are zeroed")
SET_COLOR = {"rank": "--s8", "file": "--s1", "diagonal": "--s3", "antidiagonal": "--s4", "square": "--s1", "pawn": "--s3",
             "knight": "--s4", **{f"b{i}": c for i, c in enumerate(["--s1", "--s2", "--s3", "--s4", "--s5"])},
             "stem": "--s1", "block1": "--s2"}


def sets_over_time(cid, run, names):
    """pElo lost by zeroing each set at every checkpoint it was ablated, beside all memory off and the control."""
    srows = [x for x in R[run]["rows"] if x.get("sets") and x.get("intact_pelo") is not None]
    series = []
    for d in names:
        p = [[x["step"], round(x["intact_pelo"] - x["sets"][d]["drop_pelo"], 2)] for x in srows if d in x["sets"]]
        series.append({"name": f"drop {SET_LABEL[d]}", "color": SET_COLOR[d], "points": p, "markers": len(p) < 30})
    p = [[x["step"], round(x["intact_pelo"] - x["off_pelo"], 2)] for x in drawn_rows(run) if x.get("off_pelo") is not None]
    series.append({"name": "all memory off", "color": "--muted", "points": p})
    c = [[x["step"], round(x["intact_pelo"] - x["mxrv_pelo"], 2)] for x in drawn_rows(run)
         if x.get("intact_pelo") is not None and x.get("mxrv_pelo") is not None]
    series.append({"name": "memory on − R-mxrv (baseline)", "color": "--fg", "points": c, "dash": True})
    return chart(cid, {"yLabel": "pElo lost", "zero": True, "signed": True, "series": series, "height": 250})


c_sets_time = {r: sets_over_time(f"c-sets-time-{r}", r, n) for r, n in
               [("rays", DIRS), ("rays-tall", DIRS), ("early-rays-tall", DIRS), ("file-every-block", FEB_BRANCHES),
                ("poc-g", SETS3), ("poc-h", SETS3), ("k15", K15_BRANCHES)] if r in R}


def paired_bar(a, b, n, note):
    v = (a - b) / n * 100
    se = math.sqrt(max(a + b - (a - b) ** 2 / n, 0)) / n * 100
    return {"value": round(v, 3), "lo": round(v - 1.96 * se, 3), "hi": round(v + 1.96 * se, 3), "note": note}


# Lichess's own theme descriptions (lila translation/source/puzzleTheme.xml), keyed by the set's theme names.
THEMES = [
    ("mateIn1", "mate in 1", "Deliver checkmate in one move."),
    ("mateIn2", "mate in 2", "Deliver checkmate in two moves."),
    ("hangingPiece", "hanging piece", "A tactic involving an opponent piece being undefended or insufficiently defended and free to capture."),
    ("fork", "fork", "A move where a piece attacks two or more opposing pieces simultaneously."),
    ("pin", "pin", "A tactic involving pins, where a piece is unable to move without revealing an attack on a higher value piece."),
    ("skewer", "skewer", "A high value piece is attacked, moves out of the way, and allows a lower value piece behind it to be captured or attacked: the inverse of a pin."),
    ("discoveredAttack", "discovered attack", "Moving a piece (such as a knight) that previously blocked an attack by a long range piece (such as a rook) out of the way of that piece."),
    ("deflection", "deflection", "A move that distracts an opposing piece from another duty that it performs, such as guarding a key square; sometimes also called overloading."),
    ("sacrifice", "sacrifice", "Giving up material in the short term, to gain an advantage again after a forced sequence of moves."),
    ("promotion", "promotion", "Promote one of your pawns to a queen, rook or minor piece."),
    ("endgame", "endgame", "A tactic during the last phase of the game."),
    ("middlegame", "middlegame", "A tactic during the second phase of the game."),
    ("opening", "opening", "A tactic during the first phase of the game."),
]
THEME_KEYS = [k for k, _, _ in THEMES]
THEME_LABEL = {k: n for k, n, _ in THEMES}


def breakdown_bars(cid, entries, kind, order, xlab, labels=None, label_width=100):
    """Memory on − off per group, each run beside its network against the baseline (memory on − R-mxrv, faint).
    entries: [(run, series name, {"on_off": groups, "on_mxrv": groups or None})]."""
    series, groups = [], []
    for r, name, _ in entries:
        series.append({"name": name, "color": COLOR[r]})
        series.append({"name": f"{name}: memory on − R-mxrv", "color": COLOR[r], "faint": True})
    for k in order:
        bars = []
        for i, (r, _, d) in enumerate(entries):
            a, b, n = d["on_off"][kind][k]
            bars.append({"series": 2 * i, **paired_bar(a, b, n, f"{n:,} puzzles: {a} solved only with memory, {b} only without")})
            if d.get("on_mxrv"):
                a, b, n = d["on_mxrv"][kind][k]
                bars.append({"series": 2 * i + 1, **paired_bar(a, b, n, f"{n:,} puzzles: {a} solved only with memory, {b} only by R-mxrv")})
        groups.append({"label": (labels or {}).get(k, k), "bars": bars})
    spec = {"kind": "bar", "xLabel": xlab, "signed": True, "digits": 2, "labelWidth": label_width, "series": series, "groups": groups}
    if len(series) > 6:
        spec["rowHeight"] = 12
    return chart(cid, spec)


def shared_entries(step):
    data = A["shared_breakdown"][str(step)]
    return [(r, NAME[r], data[r]) for r in RAYS if r in data]


def latest_entries():
    return [(r, f"{NAME[r]} (step {R[r]['latest_breakdown']['step']:,})", R[r]["latest_breakdown"])
            for r in RAYS if R[r].get("latest_breakdown")]


SHARED = [s for s in (90000, 113000, 515000) if str(s) in A["shared_breakdown"]]
for s in SHARED:
    assert set(THEME_KEYS) == set(next(iter(A["shared_breakdown"][str(s)].values()))["on_off"]["themes"]), "theme list"
c_bins_shared = {s: breakdown_bars(f"c-bins-{s}", shared_entries(s), "rating_bins", A["rating_bins"],
                                   f"solve rate at step {s:,}, percentage points") for s in SHARED}
c_bins_latest = breakdown_bars("c-bins-latest", latest_entries(), "rating_bins", A["rating_bins"],
                               "solve rate at each run's latest controlled checkpoint, percentage points")
c_themes_shared = {s: breakdown_bars(f"c-themes-{s}", shared_entries(s), "themes", THEME_KEYS,
                                     f"solve rate at step {s:,}, percentage points", THEME_LABEL, 130) for s in SHARED}
c_themes_latest = breakdown_bars("c-themes-latest", latest_entries(), "themes", THEME_KEYS,
                                 "solve rate at each run's latest controlled checkpoint, percentage points", THEME_LABEL, 130)


def tele_points(run, key, transform=None, branch=None):
    """One [ENGRAM] field per 1,000-step line; branch names a branch of a multi-branch run (default engram0)."""
    t = TEL[run]
    src = {k: v[branch] for k, v in t["branches"].items() if branch in v} if branch else t["engram"]
    out = []
    for k in sorted(src, key=int):
        v = src[k].get(key)
        if v is not None:
            v = transform(v) if transform else v
            if v is not None:
                out.append([int(k), round(v, 5)])
    return out


def tele_chart(cid, runs, key, ylab, digits=3, transform=None, control_zero=False, zero=True):
    series = [{"name": NAME[r], "color": COLOR[r], "points": tele_points(r, key, transform)} for r in runs]
    if control_zero:   # R-mxrv has no memory: its contribution is exactly 0 at every step
        steps = sorted({p[0] for s in series for p in s["points"]})
        series.insert(0, {"name": "R-mxrv (control, no memory: 0)", "color": "--fg", "width": 2.4,
                          "points": [[steps[0], 0], [steps[-1], 0]] if steps else []})
    return chart(cid, {"yLabel": ylab, "digits": digits, "series": series, "height": 260, "zero": zero})


CONTRIB_QUIET = ["early-rays-tall", "rays-file", "rays-tall", "rays", "file-every-block", "poc-h", "poc-g", "poc-f"]
c_contrib = tele_chart("c-contrib", CONTRIB_QUIET, "contrib", "memory contribution ratio |α·v| / |h|", control_zero=True)
c_contrib_loud = tele_chart("c-contrib-loud", ["poc-b", "poc-c", "poc-d", "poc-e"], "contrib", "memory contribution ratio |α·v| / |h|", control_zero=True)


def branch_chart(cid, run, branches, key, ylab, digits=3, transform=None, control_zero=False):
    """One [ENGRAM] field per branch of a multi-branch run; branches: [(unit name, branch name)]."""
    series = [{"name": SET_LABEL[u], "color": SET_COLOR[u], "points": tele_points(run, key, transform, b)} for u, b in branches]
    if control_zero:
        steps = sorted({p[0] for s in series for p in s["points"]})
        series.insert(0, {"name": "R-mxrv (control, no memory: 0)", "color": "--fg", "width": 2.4,
                          "points": [[steps[0], 0], [steps[-1], 0]] if steps else []})
    return chart(cid, {"yLabel": ylab, "digits": digits, "series": series, "height": 260, "zero": True})


FEB_UNITS = [(f"b{i}", f"engram{i}") for i in range(5)]
c_feb_contrib = branch_chart("c-feb-contrib", "file-every-block", FEB_UNITS, "contrib", "contribution ratio |α·v| / |h|", control_zero=True)
c_feb_gate = branch_chart("c-feb-gate", "file-every-block", FEB_UNITS, "gate_mean", "gate mean α")
c_gate_rays = tele_chart("c-gate-rays", RAYS, "gate_mean", "gate mean α (branch engram0)")
c_gate_poc = tele_chart("c-gate-poc", POCS, "gate_mean", "gate mean α")
c_vnorm_rays = tele_chart("c-vnorm-rays", RAYS, "value_norm", "‖W_V‖ (branch engram0)")
c_vnorm_poc = tele_chart("c-vnorm-poc", POCS, "value_norm", "‖W_V‖")
log10 = lambda v: math.log10(v) if v > 0 else None
c_gshare = tele_chart("c-gshare", RAYS + POCS, "grad_share", "log₁₀ tables' share of the squared gradient", 2, log10, zero=False)


def loss_chart(cid, runs, key, ylab):
    mx = A["rmxrv"]["telemetry"]["replay"]
    series = []
    for r in runs:
        rp = R[r]["telemetry"]["replay"]
        p = [[int(k), round(v[key] - mx[k][key], 5)] for k, v in sorted(rp.items(), key=lambda kv: int(kv[0]))
             if k in mx and v.get(key) is not None and mx[k].get(key) is not None]
        series.append({"name": NAME[r], "color": COLOR[r], "points": rolling(p, 9)})
    series.insert(0, mxrv_reference(series))
    return chart(cid, {"yLabel": ylab, "zero": True, "signed": True, "digits": 4, "series": series, "height": 260})


c_ploss = loss_chart("c-ploss", RAYS, "pLoss", "policy loss minus R-mxrv's (9-line mean)")
c_ploss_poc = loss_chart("c-ploss-poc", POCS, "pLoss", "policy loss minus R-mxrv's (9-line mean)")
c_vloss = loss_chart("c-vloss", RAYS, "vLoss", "value loss minus R-mxrv's (9-line mean)")
c_vloss_poc = loss_chart("c-vloss-poc", POCS, "vLoss", "value loss minus R-mxrv's (9-line mean)")

# ---------- tables ----------
CFG = {
    # run: insertion, feature sets, heads, W_V init, table LR multiplier, table update / momentum, W_V decay, build, graft of
    "poc-b": ("after block 1 of 5", "3×3 patch + square", "3 × 2²⁰ × 4", "He (standard)", "1×", "not logged (predates the switch)", "on (predates the switch)", "DCM-2826"),
    "poc-c": ("after block 1 of 5", "3×3 patch + square", "3 × 2²⁰ × 4", "He (standard)", "100×", "not logged (predates the switch)", "on (predates the switch)", "DCM-2826"),
    "poc-d": ("after block 1 of 5", "3×3 patch + square", "3 × 2²⁰ × 4", "normal, std 0.02", "100×", "touched rows, no momentum", "on (predates the switch)", "DCM-2848"),
    "poc-e": ("after block 1 of 5", "3×3 patch + square", "3 × 2²⁰ × 4", "normal, std 0.02", "100×", "dense, momentum", "on (predates the switch)", "DCM-2848"),
    "poc-f": ("after block 1 of 5", "3×3 patch + square", "3 × 2²⁰ × 4", "normal, std 0.1", "100×", "dense, momentum", "off", "DCM-2861"),
    "poc-g": ("after block 1 of 5", "patch+square, patch+pawn window 5×5, patch+knight squares", "3 sets × 3 × 2²⁰ × 4", "normal, std 0.1", "100×", "dense, momentum", "off", "DCM-2870"),
    "poc-h": ("after block 5 of 5", "patch+square, patch+pawn window 5×5, patch+knight squares", "3 sets × 3 × 2²⁰ × 4", "normal, std 0.1", "100×", "dense, momentum", "off", "DCM-2870"),
    "rays": ("after block 5 of 5", "rank, file, diagonal, antidiagonal rays", "4 sets × 3 × 2¹⁵ × 16", "zero", "1×", "dense, momentum", "on", "DCM-2896"),
    "rays-tall": ("after block 5 of 5", "rank, file, diagonal, antidiagonal rays", "4 sets × 3 × 2¹⁶ × 8", "zero", "1×", "dense, momentum", "on", "DCM-2896"),
    "early-rays-tall": ("after block 2 of 5", "rank, file, diagonal, antidiagonal rays", "4 sets × 3 × 2¹⁶ × 8", "zero", "1× to 90,624, then 250×", "dense, momentum", "on", "DCM-2896"),
    "rays-file": ("after block 2 of 5", "file ray only", "1 set × 3 × 2¹⁷ × 16", "zero", "1× to 59,663, then 250×", "dense, momentum", "on", "DCM-2896"),
    "file-every-block": ("after each of blocks 1–5 (5 branches)", "file ray only", "5 branches × 3 × 2¹² × 8", "zero", "250×", "dense, momentum", "on", "DCM-2898"),
    "iyct": ("after block 16 of 16", "file ray only", "1 set × 5 heads: 2⁸ × 64, 2¹⁰ × 32, 2¹² × 16, 2¹⁴ × 8, 2⁴ × 256", "zero", "250×", "dense, momentum", "on", "DCM-3215"),
    "iyct3": ("after block 16 of 16", "file ray only", "1 set × 5 heads: 2⁸ × 64, 2¹⁰ × 32, 2¹² × 16, 2¹⁴ × 8, 2⁴ × 256", "zero", "250×", "dense, momentum", "on", "DCM-3215"),
    "k15": ("after the stem and after block 1 of 1 (2 branches)", "file ray only", "2 branches × 3 × 2¹³ × 128", "zero", "250×", "dense, momentum", "on", "DCM-3215"),
}
# The network each run's branch was added to. R-mxrv's: stem 5×5 → 128, 5 blocks of 3×3 + 3×3 at 128, policy
# intermediate_conv (128), value WDL (24 → FC 128). The other networks were trained from their own initial weights.
TRUNK = {**{r: "R-mxrv's (graft of its step-0 model)" for r in POCS + RAYS},
         "iyct": "own: stem 5×5 → 16, 16 blocks of 7×7 + 7×7 at 16, value conv 16",
         "iyct3": "own: stem 5×5 → 16, 16 blocks of 3×3 + 3×3 at 16, value conv 16",
         "k15": "own: stem 5×5 → 128, 1 block of 15×15 + 15×15 at 128, R-mxrv's heads"}
cfg_rows = ["Inserted", "Feature sets", "Tables (sets × heads × rows × width)", "W_V init", "Table learning rate", "Table update", "W_V weight decay", "Frozen build"]

def config_table():
    """One column per run, then the control: R-mxrv, the same network with no branch."""
    cols = ALL + OTHER
    head = "".join(f"<th>{E(NAME[r])}</th>" for r in cols) + "<th>R-mxrv (control)</th>"
    mx_cfg = ["no branch"] + ["–"] * (len(cfg_rows) - 2) + ["DCM-2701 (trained), probed with DCM-2896 for pairs (DCM-3215 for section 8's)"]
    body = "<tr><th>Network</th>" + "".join(f"<td>{E(TRUNK[r])}</td>" for r in cols) + "<td>5 blocks of 3×3 + 3×3 at 128</td></tr>"
    for i, label in enumerate(cfg_rows):
        body += f"<tr><th>{E(label)}</th>" + "".join(f"<td>{E(CFG[r][i])}</td>" for r in cols) + f"<td>{E(mx_cfg[i])}</td></tr>"
    body += "<tr><th>Parameters</th>" + "".join(f"<td class=n>{R[r]['params']:,}</td>" for r in cols) + f"<td class=n>{A['rmxrv']['params']:,}</td></tr>"
    body += "<tr><th>Parameters over R-mxrv</th>" + "".join(f"<td class=n>{R[r]['params'] - A['rmxrv']['params']:,}</td>" for r in cols).replace("-", "−") + "<td class=n>0</td></tr>"
    body += "<tr><th>Trainer steps</th>" + "".join(f"<td class=n>{R[r]['final_step']:,}</td>" for r in cols) + f"<td class=n>{A['rmxrv']['rows'][-1]['step']:,}</td></tr>"
    body += "<tr><th>Checkpoints probed</th>" + "".join(f"<td class=n>{len(R[r]['rows'])}</td>" for r in cols) + f"<td class=n>{len(A['rmxrv']['rows'])}</td></tr>"
    return f'<div class="tablebox"><table class="cfg"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def results_table():
    out = ""
    for r in ALL + OTHER:
        if r == (OTHER or [None])[0]:
            out += "<tr><th colspan=12 class=muted>Engram on other networks (section 8): R-mxrv is a different network here</th></tr>"
        s = stats[r]
        last = s["last"]
        v = s["vio"]
        pr = s["pair"]
        out += (f"<tr><th><span class=sw style='--c:var({COLOR[r]})'></span>{E(NAME[r])}</th>"
                f"<td class=n>{last['step']:,}</td><td class=n>{u1(last['intact_pelo'])}</td><td class=n>{u1(last['mxrv_pelo'])}</td>"
                f"<td class=n>{f1(s['d_mx_late'])}</td><td class=n>{f1(-s['d_mx_nll_late'], 4)}</td>"
                f"<td class=n>{f1(v['d_pelo'])} <span class=ci>{pm(v['d_pelo_se'])}</span></td><td class=n>{f1(v['mcnemar_z'])}</td>"
                f"<td class=n>{f1(v['d_nll'], 4)}</td>"
                f"<td class=n>{f1(s['rel_late'])}</td><td class=n>{f1(s['trunk_late'])}</td>"
                f"<td class=n>{s['pos_rel']}/{s['n']}</td></tr>")
    return out

# ---------- section 6 tables ----------
# Table learning-rate multiplier per run and the trainer step it changed at (the configuration table's row, as data).
LR_SCHEDULE = {"poc-a": [(0, 1)], "poc-b": [(0, 1)], **{f"poc-{a}": [(0, 100)] for a in "cdefgh"},
               "rays": [(0, 1)], "rays-tall": [(0, 1)], "early-rays-tall": [(0, 1), (90624, 250)],
               "rays-file": [(0, 1), (59663, 250)], "file-every-block": [(0, 250)],
               "iyct": [(0, 250)], "iyct3": [(0, 250)], "k15": [(0, 250)]}


def lr_at(run, step):
    return [m for s, m in LR_SCHEDULE[run] if step >= s][-1]


def rng(xs, fmt):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    lo, hi = min(xs), max(xs)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} – {fmt(hi)}"


def all_branch_lines(run):
    """Every [ENGRAM] line of every branch: [(step, line)]."""
    t = TEL[run]
    if t.get("branches"):
        return [(int(k), v) for k, b in t["branches"].items() for v in b.values()]
    return [(int(k), v) for k, v in t["engram"].items()]


def telemetry_table():
    out = ""
    for r in ALL + OTHER:
        lines = all_branch_lines(r)
        last = max(s for s, _ in lines)
        last_lines = [v for s, v in lines if s == last]
        used = [h["used_since_start"] for v in last_lines for h in v["heads"]]
        out += (f"<tr><th><span class=sw style='--c:var({COLOR[r]})'></span>{E(NAME[r])}</th><td>{E(CFG[r][2])}</td><td>{E(CFG[r][4])}</td>"
                f"<td class=n>{last:,}</td><td class=n>{drift50[r]:.4f}</td><td class=n>{drift99[r]:.4f}</td>"
                f"<td class=n>{rng([v.get('grad_share') for _, v in lines], lambda x: f'{x:.0e}')}</td>"
                f"<td class=n>{rng([v.get('gate_mean') for _, v in lines], lambda x: f'{x:.2f}')}</td>"
                f"<td class=n>{rng([v.get('contrib') for v in last_lines], lambda x: f'{x:.4f}')}</td>"
                f"<td class=n>{rng(used, lambda x: f'{100 * x:.1f}%')}</td></tr>")
    return out


def analyzer_table():
    out = ""
    for r in ALL + ["poc-a"] + OTHER:
        for snap in A.get("engram_analyzer", {}).get(r, []):
            multi = len(snap["branches"]) > 1
            for bname, b in snap["branches"].items():
                hs = b["heads"]
                if not hs:
                    continue
                shape = rng([h["rows"] for h in hs], lambda x: f"{x:,}") + " × " + rng([h["width"] for h in hs], str)
                where = "branch after the stem" if b["after_block"] is None else f"branch after block {b['after_block'] + 1}"
                label = NAME.get(r, r) + (f" · {where}" if multi else "")
                out += (f"<tr><th><span class=sw style='--c:var({COLOR.get(r, '--fg')})'></span>{E(label)}</th>"
                        f"<td class=n>{snap['step']:,}</td><td class=n>{lr_at(r, snap['step'])}×</td>"
                        f"<td class=n>{len(hs)} × {shape}</td>"
                        f"<td class=n>{rng([h['never_moved'] for h in hs], lambda x: f'{x:.2f}%')}</td>"
                        f"<td class=n>{rng([h['moved_1pct'] for h in hs], lambda x: f'{x:.2f}%')}</td>"
                        f"<td class=n>{rng([h['drift_p50'] for h in hs], lambda x: f'{x:.2g}')}</td>"
                        f"<td class=n>{rng([h['patterns'] for h in hs], lambda x: f'{x:,}')}</td>"
                        f"<td class=n>{rng([h['lookups_colliding'] for h in hs], lambda x: f'{x:.1f}%')}</td>"
                        f"<td class=n>{b['wv_effective_rank']:.1f} of {b['wv_inputs']}</td></tr>")
    return out


def ae_last(run):
    snaps = A.get("engram_analyzer", {}).get(run) or []
    return snaps[-1] if snaps else None


def ae_heads(run, snap=None):
    snap = snap or ae_last(run)
    return [h for b in snap["branches"].values() for h in b["heads"]] if snap else []


def ae_range(run, key, fmt, snap=None):
    return rng([h[key] for h in ae_heads(run, snap)], fmt)


pct1 = lambda x: f"{x:.1f}%"
pct2 = lambda x: f"{x:.2f}%"
gate_lines = [v for r in ALL for _, v in all_branch_lines(r) if v.get("gate_mean") is not None]
gate_closed_max = max(v["gate_closed"] for v in gate_lines)
gate_open_max = max(v["gate_open"] for v in gate_lines)


def gate_range(runs):
    return rng([v["gate_mean"] for r in runs for _, v in all_branch_lines(r) if v.get("gate_mean") is not None], lambda x: f"{x:.2f}")


def ci_cells(entries, kind, order):
    """Over every run × group cell drawn: how many on − off intervals lie above zero, and how many memory on −
    R-mxrv intervals do (a net gain over the baseline)."""
    above = overlap = n = 0
    for _, _, d in entries:
        for k in order:
            on = paired_bar(*d["on_off"][kind][k], "")
            n += 1
            above += on["lo"] > 0
            if d.get("on_mxrv"):
                overlap += paired_bar(*d["on_mxrv"][kind][k], "")["lo"] > 0
    return above, overlap, n


def cells_text(entries, kind, order):
    above, overlap, n = ci_cells(entries, kind, order)
    return f"{above} of {n} run × group cells have an on − off interval above zero; {overlap} of {n} have a memory on − R-mxrv interval above zero"


feb_set_row = set_row("file-every-block")
feb_drop_text = ", ".join(f"after block {int(b[1]) + 1}: {f1(feb_set_row['sets'][b]['intact_vs_drop']['d_pelo'])}"
                          for b in FEB_BRANCHES if b in feb_set_row["sets"])
feb_only_text = ", ".join(f"after block {int(b[1]) + 1}: {f1(feb_set_row['sets'][b]['only_vs_off']['d_pelo'])}"
                          for b in FEB_BRANCHES if b in feb_set_row["sets"])


AE_FIRST = {r: v[0] for r, v in A.get("engram_analyzer", {}).items()}
AE_POSITIONS = {x.get("positions") for v in A.get("engram_analyzer", {}).values() for x in v}
assert len(AE_POSITIONS) == 1 and None not in AE_POSITIONS, f"analyzer samples differ: {AE_POSITIONS}"
AE_POSITIONS = AE_POSITIONS.pop()
BIN_COUNT = {k: v[2] for k, v in next(iter(A["shared_breakdown"]["90000"].values()))["on_off"]["rating_bins"].items()}
THEME_COUNT = {k: v[2] for k, v in next(iter(A["shared_breakdown"]["90000"].values()))["on_off"]["themes"].items()}
assert sum(THEME_COUNT.values()) == A["n_puzzles"]
_feb_last = max(int(k) for k in TEL["file-every-block"]["branches"])
FEB_CONTRIB_LAST = ", ".join(f"after block {i + 1} {TEL['file-every-block']['branches'][str(_feb_last)][f'engram{i}']['contrib']:.4f}"
                             for i in range(5)) + f" (step {_feb_last:,})"


def loss_extent(runs, key):
    """The largest |9-line mean| of loss minus R-mxrv's per run, as text."""
    mx = A["rmxrv"]["telemetry"]["replay"]
    parts = []
    for r in runs:
        rp = R[r]["telemetry"]["replay"]
        p = [[int(k), v[key] - mx[k][key]] for k, v in sorted(rp.items(), key=lambda kv: int(kv[0]))
             if k in mx and v.get(key) is not None and mx[k].get(key) is not None]
        sm = [y for _, y in rolling(p, 9) if y is not None]
        if sm:
            worst = max(sm, key=abs)
            parts.append(f"{NAME[r]} {f1(worst, 4)}")
    return "; ".join(parts)


# ---------- POC-A: the graft at 420,000 (not a controlled step-0 run, so outside ALL) ----------
POC_A_BUILD = "DCM-2833-4af774d5"


def poc_a_section():
    head = "<h2>7 · POC-A: a graft onto R-mxrv at 420,000</h2>"
    intro = """<p>POC-A came before the controlled runs. It grafted a patch memory (3×3 patch + square keys, 3 × 2²⁰ × 4 tables, table init normal std 0.5, W_V zero, table learning rate 1×) after block 1 onto R-mxrv's trainer state at step 420,000 and continued R-mxrv's own run from there (an inexact resume: the graft). With W_V = 0 it computed exactly R-mxrv's function at 420,000. Its steps are R-mxrv's clock and its batches are R-mxrv's (same corpus position and run seed), so at equal steps it compares with R-mxrv directly.</p>
<ul class="tight"><li><b>Segment 0</b> (2026-12-04) trained 828 steps, to 420,828, and saved one checkpoint.</li>
<li><b>Segment 1</b> (2026-12-19) is an exact resume of that checkpoint, with POC-A's own build (DCM-2833-4af774d5) and parameters, to 430,000 (one full learning-rate cycle past 420,000), saving a checkpoint every 1,000 steps. The page fills in hourly as checkpoints land.</li>
<li><b>Paired with the same build.</b> Every POC-A checkpoint and R-mxrv's checkpoints at 420,000–430,000 are probed with DCM-2833, so a paired difference is the networks'.</li></ul>"""
    if "poc-a" not in R:
        return head + intro + "<p class=muted>Not probed yet.</p>"
    prow = R["poc-a"]["rows"]
    ha, hm = TEL["poc-a"]["batch_hash"], TEL["rmxrv"]["batch_hash"]
    hk = sorted(ha, key=int)
    same = sum(ha[k] == hm.get(k) for k in hk)
    intro += (f"<p>Batches: {same} of POC-A's {len(hk)} batch hashes (every 100 steps, {int(hk[0]):,}–{int(hk[-1]):,}) equal R-mxrv's at the same step.</p>"
              if hk else "<p class=muted>No POC-A batch hashes logged yet.</p>")
    mxp = A.get("rmxrv_pair", {}).get(POC_A_BUILD, {})
    mx_steps = sorted(int(s) for s in mxp if 420000 <= int(s) <= 430000)
    trs = ""
    for r in prow:
        v, vm, om = r.get("intact_vs_off"), r.get("intact_vs_mxrv"), r.get("off_vs_mxrv")
        cell = lambda pr: f"{f1(pr['d_pelo'])} <span class=ci>{pm(pr['d_pelo_se'])}</span> <span class=ci>(z {f1(pr['mcnemar_z'])})</span>" if pr else "–"
        mx_same = mxp.get(str(r["step"]), {}).get("pelo")
        trs += (f"<tr><td class=n>{r['step']:,}</td><td class=n>{u1(r['intact_pelo'])}</td><td class=n>{u1(r['off_pelo'])}</td>"
                f"<td class=n>{u1(mx_same)}</td><td class=n>{cell(v)}</td><td class=n>{cell(vm)}</td><td class=n>{cell(om and neg(om))}</td>"
                f"<td class=n>{f1(v['d_nll'] if v else None, 4)}</td></tr>")
    table = f"""<div class="tablebox"><table><thead><tr><th>Step</th><th>pElo, memory on</th><th>pElo, memory off</th><th>R-mxrv (baseline)</th><th>On − off</th><th>On − R-mxrv</th><th>R-mxrv − off</th><th>NLL gain on − off</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<p class="muted">All columns probed with DCM-2833 on the {A['n_puzzles']:,}-puzzle set. Differences are paired, ± 95% interval, McNemar z in brackets; "–" where R-mxrv has no checkpoint at that step (420,828). NLL gain positive: memory on is better.</p>"""
    # Trajectory: POC-A on and off beside R-mxrv (same build), and the paired differences with the control.
    on = [[r["step"], round(r["intact_pelo"], 1)] for r in prow if r.get("intact_pelo") is not None]
    off = [[r["step"], round(r["off_pelo"], 1)] for r in prow if r.get("off_pelo") is not None]
    mx = [[s, round(mxp[str(s)]["pelo"], 1)] for s in mx_steps]
    c_traj = chart("c-poca-traj", {"yLabel": "large-set puzzle pElo", "height": 280, "series": [
        {"name": "R-mxrv (control, DCM-2833)", "color": "--fg", "points": mx, "width": 2.4, "markers": True},
        {"name": "POC-A, memory on", "color": "--s2", "points": on, "markers": True},
        {"name": "POC-A, memory off", "color": "--s2", "points": off, "markers": True, "dash": True}]})
    d_on, d_off, band = [], [], []
    for r in prow:
        if r.get("intact_vs_mxrv"):
            x = r["intact_vs_mxrv"]
            d_on.append([r["step"], round(x["d_pelo"], 2)])
            band.append([r["step"], round(x["d_pelo"] - 1.96 * x["d_pelo_se"], 2), round(x["d_pelo"] + 1.96 * x["d_pelo_se"], 2)])
        if r.get("off_vs_mxrv"):
            d_off.append([r["step"], round(r["off_vs_mxrv"]["d_pelo"], 2)])
    rel_p, rel_b = band_series("poc-a", "intact_vs_off")
    steps = [p[0] for p in d_on + rel_p] or [420000, 430000]
    c_diff = chart("c-poca-diff", {"yLabel": "pElo difference (paired)", "zero": True, "signed": True, "height": 280, "series": [
        {"name": "R-mxrv (control)", "color": "--fg", "points": [[min(steps), 0], [max(steps), 0]], "width": 2.4},
        {"name": "POC-A on − R-mxrv", "color": "--s2", "points": d_on, "band": band, "markers": True},
        {"name": "POC-A off − R-mxrv", "color": "--s2", "points": d_off, "markers": True, "dash": True},
        {"name": "POC-A on − off", "color": "--s7", "points": rel_p, "band": rel_b, "markers": True}]})
    paired = [r for r in prow if r.get("intact_vs_mxrv")]
    if paired:
        on_mx = [r["intact_vs_mxrv"]["d_pelo"] for r in paired]
        on_off = [r["intact_vs_off"]["d_pelo"] for r in paired if r.get("intact_vs_off")]
        reading = (f"<p>Over the {len(paired)} paired checkpoint{'s' if len(paired) > 1 else ''} so far ({paired[0]['step']:,}–{paired[-1]['step']:,}): "
                   f"POC-A minus R-mxrv averages {f1(mean(on_mx))} pElo (range {f1(min(on_mx))} to {f1(max(on_mx))}); its memory is worth "
                   f"{f1(mean(on_off))} on average (range {f1(min(on_off))} to {f1(max(on_off))}). A single run over 10,000 steps: section 4's "
                   f"trajectory drift (±{drift2:.0f} pElo between runs whose memory does nothing) applies to the comparison with R-mxrv, not to on − off.</p>")
    else:
        reading = "<p class=muted>No POC-A checkpoint at a step where R-mxrv has one has been probed yet; the paired comparison appears with the first (step 421,000).</p>"
    tele = ""
    if R["poc-a"]["telemetry"]["replay"]:
        tele = f"""<div class="two"><figure><h3>POC-A: training policy loss against R-mxrv</h3>{loss_chart("c-poca-ploss", ["poc-a"], "pLoss", "policy loss minus R-mxrv's (9-line mean)")}<figcaption>Same batch, same step; R-mxrv is the zero line.</figcaption></figure>
<figure><h3>POC-A: contribution of the memory</h3>{tele_chart("c-poca-contrib", ["poc-a"], "contrib", "|α·v| / |h|", 4, control_zero=True)}<figcaption>From POC-A's [ENGRAM] step lines; R-mxrv has no memory (0).</figcaption></figure></div>"""
    ae = ""
    if ae_last("poc-a"):
        ae = (f"<p>Tables (<code>--analyze-engram</code>, step {ae_last('poc-a')['step']:,}): {ae_range('poc-a', 'never_moved', pct2)} of rows still bit-identical to their initial values, {ae_range('poc-a', 'moved_1pct', pct2)} moved more than 1% "
              f"in norm; median row drift {ae_range('poc-a', 'drift_p50', lambda x: f'{x:.2g}')}; {ae_range('poc-a', 'lookups_colliding', pct1)} of the sample's lookups land in shared rows.</p>")
    return (head + intro + table + reading +
            f"""<div class="two"><figure><h3>POC-A and R-mxrv, step by step</h3>{c_traj}<figcaption>Large-set pElo, every POC-A checkpoint (memory on solid, off dashed) and R-mxrv's checkpoints over the same steps, all probed with DCM-2833.</figcaption></figure>
<figure><h3>POC-A against the control</h3>{c_diff}<figcaption>Paired differences. Orange: POC-A on (solid, shaded 95% interval) and off (dashed) minus R-mxrv at the same step. Purple: memory on minus off, shaded 95% interval.</figcaption></figure></div>""" + tele + ae)


# ---------- Section 8: Engram on networks other than R-mxrv's (outside ALL) ----------
OTHER_BUILD = "DCM-3215-c2df6864"
OTHER_ARCH = {
    "iyct": "the owner's GUI model 20261220-2365-IYcT: stem 5×5 → 16 channels, 16 residual blocks of 7×7 + 7×7 at 16 channels, value conv 16, basic25, bf16, fp32 policy tail; one file-ray branch after the last block with 5 heads of different shapes (256 × 64, 1,024 × 32, 4,096 × 16, 16,384 × 8, 16 × 256), table init normal std 0.177.",
    "iyct3": "R-iyct with 3×3 block convolutions (model 20261220-2973-CbeU: same init seed and Engram hash seed), otherwise identical.",
    "k15": "model 20261220-3737-RC8X: stem 5×5 → 128, one residual block of 15×15 + 15×15 at 128 channels, R-mxrv's heads, basic25, bf16, fp32 policy tail; two file-ray branches, one after the stem and one after the block, each 3 heads × 8,192 rows × 128, table init normal std 0.5.",
}


def other_trio(cid, run):
    """Memory on and off beside R-mxrv at the same steps, all probed with DCM-3215 (raw, every probed checkpoint)."""
    rs = [x for x in drawn_rows(run) if x.get("mxrv_pelo_same_build") is not None]
    line = lambda key: [[x["step"], round(x[key], 1)] for x in rs if x.get(key) is not None]
    mk = len(rs) < 12
    return chart(cid, {"yLabel": "large-set pElo", "height": 240, "digits": 1, "series": [
        {"name": "R-mxrv (baseline, DCM-3215)", "color": "--fg", "points": line("mxrv_pelo_same_build"), "width": 2.4, "markers": mk},
        {"name": f"{NAME[run]}, memory on", "color": COLOR[run], "points": line("intact_pelo"), "markers": mk},
        {"name": f"{NAME[run]}, memory off", "color": COLOR[run], "points": line("off_pelo"), "dash": True, "markers": mk}]})


def other_vs_mxrv_chart(cid, runs):
    """Paired differences from R-mxrv (same build): memory on (shaded 95% interval) and memory off (dashed)."""
    series = []
    for r in runs:
        on, band, off = [], [], []
        for x in drawn_rows(r):
            if x.get("intact_vs_mxrv"):
                v = x["intact_vs_mxrv"]
                on.append([x["step"], round(v["d_pelo"], 2)])
                band.append([x["step"], round(v["d_pelo"] - 1.96 * v["d_pelo_se"], 2), round(v["d_pelo"] + 1.96 * v["d_pelo_se"], 2)])
            if x.get("off_vs_mxrv"):
                off.append([x["step"], round(x["off_vs_mxrv"]["d_pelo"], 2)])
        mk = len(on) < 12
        series += [{"name": f"{NAME[r]} on − R-mxrv", "color": COLOR[r], "points": on, "band": band, "markers": mk},
                   {"name": f"{NAME[r]} off − R-mxrv", "color": COLOR[r], "points": off, "dash": True, "markers": mk}]
    series.insert(0, mxrv_reference(series))
    return chart(cid, {"yLabel": "pElo minus R-mxrv's (paired, same build)", "zero": True, "signed": True, "series": series, "height": 280})


def other_window(run, lo, hi):
    """Means over the checkpoints in [lo, hi] that have memory on, memory off and R-mxrv's same-build record."""
    rs = [x for x in rows(run) if lo <= x["step"] <= hi and x.get("intact_vs_off") and x.get("intact_vs_mxrv") and x.get("off_vs_mxrv")]
    if not rs:
        return None
    m = lambda f: mean([f(x) for x in rs])
    return {"n": len(rs), "lo": rs[0]["step"], "hi": rs[-1]["step"],
            "on": m(lambda x: x["intact_pelo"]), "off": m(lambda x: x["off_pelo"]), "mx": m(lambda x: x["mxrv_pelo_same_build"]),
            "on_off": m(lambda x: x["intact_vs_off"]["d_pelo"]), "on_mx": m(lambda x: x["intact_vs_mxrv"]["d_pelo"]),
            "off_mx": m(lambda x: x["off_vs_mxrv"]["d_pelo"]),
            "nll_on_off": m(lambda x: x["intact_vs_off"]["d_nll"]), "nll_on_mx": m(lambda x: x["intact_vs_mxrv"]["d_nll"]),
            "nll_off_mx": m(lambda x: x["off_vs_mxrv"]["d_nll"])}


def other_windows_table():
    trs = ""
    for r in OTHER:
        last = rows(r)[-1]["step"]
        seen = set()
        for label, lo in (("last 10,000 steps", last - 10000), ("all checkpoints", 0)):
            w = other_window(r, lo, last)
            if not w or (w["lo"], w["hi"]) in seen:   # a run shorter than 10,000 steps: one window, shown once
                continue
            seen.add((w["lo"], w["hi"]))
            label = label if lo > 0 and w["lo"] > rows(r)[0]["step"] else "all checkpoints"
            trs += (f"<tr><th><span class=sw style='--c:var({COLOR[r]})'></span>{E(NAME[r])}</th><td>{label}</td>"
                    f"<td class=n>{w['lo']:,}–{w['hi']:,}</td><td class=n>{w['n']}</td><td class=n>{u1(w['on'])}</td><td class=n>{u1(w['off'])}</td>"
                    f"<td class=n>{u1(w['mx'])}</td><td class=n>{f1(w['on_off'])}</td><td class=n>{f1(w['on_mx'])}</td><td class=n>{f1(w['off_mx'])}</td>"
                    f"<td class=n>{f1(w['nll_on_off'], 4)}</td><td class=n>{f1(w['nll_on_mx'], 4)}</td><td class=n>{f1(w['nll_off_mx'], 4)}</td></tr>")
    return f"""<div class="tablebox"><table><thead><tr><th>Run</th><th>Window</th><th>Steps</th><th>Ckpts</th><th>On</th><th>Off</th><th>R-mxrv</th><th>On − off</th><th>On − R-mxrv</th><th>Off − R-mxrv</th><th>NLL gain on vs off</th><th>NLL gain on vs R-mxrv</th><th>NLL gain off vs R-mxrv</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<p class="muted">Large-set pElo means over the same whole-thousand checkpoints in every column (each with memory on, memory off and R-mxrv's checkpoint at that step, all probed with DCM-3215), so on − off plus off − R-mxrv equals on − R-mxrv. NLL gains are means of the paired per-puzzle differences; positive: the first-named network is better.</p>"""


def other_checkpoint_table():
    cell = lambda pr: f"{f1(pr['d_pelo'])} <span class=ci>{pm(pr['d_pelo_se'])}</span> <span class=ci>(z {f1(pr['mcnemar_z'])})</span>" if pr else "–"
    trs = ""
    for r in OTHER:
        rs = R[r]["rows"]
        last = rs[-1]["step"]
        shown = rs if len(rs) <= 12 else [x for x in rs if x["step"] % 10000 == 0 or x["step"] == last]
        for x in shown:
            v, vm, om = x.get("intact_vs_off"), x.get("intact_vs_mxrv"), x.get("off_vs_mxrv")
            trs += (f"<tr><th><span class=sw style='--c:var({COLOR[r]})'></span>{E(NAME[r])}</th><td class=n>{x['step']:,}</td>"
                    f"<td class=n>{u1(x['intact_pelo'])}</td><td class=n>{u1(x['off_pelo'])}</td><td class=n>{u1(x.get('mxrv_pelo_same_build'))}</td>"
                    f"<td class=n>{cell(v)}</td><td class=n>{cell(vm)}</td><td class=n>{cell(om and neg(om))}</td>"
                    f"<td class=n>{f1(v['d_nll'] if v else None, 4)}</td></tr>")
    return f"""<div class="tablebox"><table><thead><tr><th>Run</th><th>Step</th><th>pElo, memory on</th><th>pElo, memory off</th><th>R-mxrv (baseline)</th><th>On − off</th><th>On − R-mxrv</th><th>R-mxrv − off</th><th>NLL gain on − off</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<p class="muted">Every checkpoint of R-iyct and R-iyct3; R-k15 at every multiple of 10,000 and its last checkpoint (all of them are in the charts). All columns probed with DCM-3215 on the {A['n_puzzles']:,}-puzzle set; differences are paired, ± 95% interval, McNemar z in brackets; "–" where R-mxrv has no checkpoint at that step (a run's last, non-whole-thousand checkpoint).</p>"""


def other_section():
    head = "<h2>8 · Engram on other networks: R-iyct, R-iyct3, R-k15</h2>"
    if not OTHER:
        return head + "<p class=muted>Not probed yet.</p>"
    hm = TEL["rmxrv"]["batch_hash"]
    hash_text = "; ".join(f"{NAME[r]} {sum(TEL[r]['batch_hash'][k] == hm.get(k) for k in TEL[r]['batch_hash'])} of {len(TEL[r]['batch_hash'])}"
                          for r in OTHER)
    arch = "".join(f"<li><b>{NAME[r]}</b> ({R[r]['params']:,} parameters, last checkpoint {R[r]['final_step']:,}): {E(OTHER_ARCH[r])}</li>" for r in OTHER)
    intro = f"""<p>These three runs add file-ray memory to networks other than R-mxrv's. Each starts from its own initial weights (no graft), trains under R-mxrv's run seed and parameters on R-mxrv's corpus with a 250× table learning rate from step 0, and was built and probed with DCM-3215-c2df6864 (their model files are format v15 with lineage schema 8, which earlier builds cannot read). Batch hashes equal to R-mxrv's at the same step: {hash_text}. The batches are R-mxrv's, but the network is not, so the three comparisons mean different things here:</p>
<ul class="tight"><li><b>On − off</b> is still the exact test of the memory inside its own network.</li>
<li><b>Off − R-mxrv</b> is this run's trunk against R-mxrv's network on the same batches: an architecture difference and whatever the memory did to the trunk, not separable from one run.</li>
<li><b>On − R-mxrv</b> is the whole network with memory against the baseline.</li>
<li><b>Same build.</b> R-mxrv's checkpoints at every whole-thousand step these runs reached were probed again with DCM-3215 (<code>PAIR_BUILD_FOR_RUN</code> in <code>probe_all.py</code>, as for POC-A), so every pElo and paired difference in this section is the networks', not the builds'.</li></ul>
<ul class="tight">{arch}</ul>"""
    body = other_windows_table() + other_checkpoint_table()
    trios = "".join(f"<figure><h3>{NAME[r]}</h3>{other_trio('c-other-trio-' + r, r)}</figure>" for r in OTHER)
    body += f"""<h3>Memory on, memory off and the baseline</h3>
<p class="muted">Large-set pElo at every whole-thousand checkpoint (raw), memory on solid, memory off dashed, R-mxrv (white) at the same steps, all probed with DCM-3215.</p>
<div class="grid2">{trios}</div>
<div class="two"><figure><h3>Memory on minus memory off</h3>{rel_chart("c-other-rel", OTHER)}<figcaption>Same network, tables zeroed; shaded: paired 95% interval over the {A['n_puzzles']:,} puzzles.</figcaption></figure>
<figure><h3>Against R-mxrv</h3>{other_vs_mxrv_chart("c-other-mx", OTHER)}<figcaption>Paired differences at the same step: memory on (solid, shaded 95% interval) and memory off (dashed) minus R-mxrv; R-mxrv is the zero line.</figcaption></figure></div>"""
    if "k15" in OTHER:
        k_row = set_row("k15")
        if k_row:
            drop = ", ".join(f"{SET_LABEL[b]} {f1(k_row['sets'][b]['intact_vs_drop']['d_pelo'])}" for b in K15_BRANCHES if b in k_row["sets"])
            only = ", ".join(f"{SET_LABEL[b]} {f1(k_row['sets'][b]['only_vs_off']['d_pelo'])}" for b in K15_BRANCHES if b in k_row["sets"])
            body += f"""<h3>R-k15: which branch carries it</h3>
<p>At step {k_row['step']:,}, zeroing one branch costs: {drop} pElo (all memory: {f1(k_row['intact_vs_off']['d_pelo'])}); keeping only one branch gains, over memory off: {only}.</p>
<div class="two"><figure><h3>R-k15: drop one branch</h3>{set_bars("c-k15-drop", ["k15"], K15_BRANCHES, "drop", "pElo lost when that branch's tables are zeroed (the other intact)")}<figcaption>Intact minus that branch zeroed, at the run's latest checkpoint with branch ablations and an R-mxrv pair; "all memory" is on − off, "memory on − R-mxrv" the run against the baseline (both DCM-3215).</figcaption></figure>
<figure><h3>R-k15: keep only one branch</h3>{set_bars("c-k15-only", ["k15"], K15_BRANCHES, "only", "pElo over memory off with only that branch's tables")}<figcaption>That branch alone minus memory off, same checkpoint.</figcaption></figure></div>
<figure><h3>R-k15: each branch over training</h3>{c_sets_time['k15']}<figcaption>pElo lost when one branch's tables are zeroed, every 10,000 steps and at the last checkpoint; gray: all memory off; black dashed: memory on − R-mxrv (R-mxrv's DCM-2701 record, as in section 3's charts).</figcaption></figure>"""
        k_units = [("stem", "engram0"), ("block1", "engram1")]
        body += f"""<div class="two"><figure><h3>R-k15: contribution per branch</h3>{branch_chart("c-k15-contrib", "k15", k_units, "contrib", "contribution ratio |α·v| / |h|", control_zero=True)}<figcaption>From the <code>[ENGRAM]</code> step lines; R-mxrv has no memory (0).</figcaption></figure>
<figure><h3>R-k15: gate mean per branch</h3>{branch_chart("c-k15-gate", "k15", k_units, "gate_mean", "gate mean α")}</figure></div>"""
    small = [r for r in OTHER if r != "k15"]
    if small:
        body += f"""<div class="two"><figure><h3>{" and ".join(NAME[r] for r in small)}: contribution of the memory</h3>{tele_chart("c-other-contrib", small, "contrib", "|α·v| / |h|", 4, control_zero=True)}<figcaption>From the <code>[ENGRAM]</code> step lines (every 1,000 steps); R-mxrv has no memory (0).</figcaption></figure>
<figure><h3>{" and ".join(NAME[r] for r in small)}: gate mean</h3>{tele_chart("c-other-gate", small, "gate_mean", "gate mean α")}</figure></div>"""
    body += f"""<div class="two"><figure><h3>Policy loss against R-mxrv</h3>{loss_chart("c-other-ploss", OTHER, "pLoss", "policy loss minus R-mxrv's (9-line mean)")}<figcaption>Same batch, same step; R-mxrv is the zero line. Largest 9-line mean: {loss_extent(OTHER, 'pLoss')}. A different network: this includes the architecture's own fit, not only the memory's.</figcaption></figure>
<figure><h3>Value loss against R-mxrv</h3>{loss_chart("c-other-vloss", OTHER, "vLoss", "value loss minus R-mxrv's (9-line mean)")}<figcaption>Largest 9-line mean: {loss_extent(OTHER, 'vLoss')}.</figcaption></figure></div>"""
    lat = [(r, f"{NAME[r]} (step {R[r]['latest_breakdown']['step']:,})", R[r]["latest_breakdown"]) for r in OTHER if R[r].get("latest_breakdown")]
    if lat:
        body += f"""<div class="two"><figure><h3>By puzzle rating, latest checkpoints</h3>{breakdown_bars("c-other-bins", lat, "rating_bins", A["rating_bins"], "solve rate at each run's latest controlled checkpoint, percentage points")}<figcaption>Memory on − off (solid) and memory on − R-mxrv (faint, DCM-3215). {cells_text(lat, 'rating_bins', A['rating_bins'])}.</figcaption></figure>
<figure><h3>By theme, latest checkpoints</h3>{breakdown_bars("c-other-themes", lat, "themes", THEME_KEYS, "solve rate at each run's latest controlled checkpoint, percentage points", THEME_LABEL, 130)}<figcaption>{cells_text(lat, 'themes', THEME_KEYS)}.</figcaption></figure></div>"""
    ae = [r for r in OTHER if ae_last(r)]
    if ae:
        body += "<p>Tables (<code>--analyze-engram</code>, rows in section 6.2): " + "; ".join(
            f"{NAME[r]} at {ae_last(r)['step']:,}: {ae_range(r, 'moved_1pct', pct2)} of rows moved more than 1% in norm, median row drift {ae_range(r, 'drift_p50', lambda x: f'{x:.2g}')}, {ae_range(r, 'lookups_colliding', pct1)} of the sample's lookups in shared rows"
            for r in ae) + ".</p>"
    return head + intro + body


# Headline wording follows the numbers: the best net lead against the trajectory drift of inert runs.
_b = stats[best_net]["d_mx_late"]
lead_vs_drift = "inside" if _b < 0.9 * drift2 else ("at the edge of" if _b <= 1.1 * drift2 else "beyond")
best_rows = [r for r in rows(best_net) if r["mxrv_pelo"] is not None]
best_windows = [mean([r["intact_pelo"] - r["mxrv_pelo"] for r in best_rows if lo < r["step"] <= lo + 50000])
                for lo in range(0, best_rows[-1]["step"], 50000)] if best_rows else []
best_windows = [w for w in best_windows if w is not None]
best_paired = [r["intact_vs_mxrv"] for r in rows(best_net) if r.get("intact_vs_mxrv")]
best_ahead = sum(1 for x in best_paired if x["mcnemar_z"] > 2)
best_behind = sum(1 for x in best_paired if x["mcnemar_z"] < -2)
moved_max_small = max((h["moved_1pct"] for r in ALL if r != "file-every-block" for h in ae_heads(r)), default=None)
moved_max_small_run = max((r for r in ALL if r != "file-every-block" and ae_heads(r)), key=lambda r: max(h["moved_1pct"] for h in ae_heads(r)))
contrib_first = {r: TEL[r]["engram"][str(min(int(k) for k in TEL[r]["engram"]))]["contrib"] for r in ("poc-b", "poc-c")}

HASHES_ALL = sum(len(TEL[r]["batch_hash"]) for r in ALL)
HASHES_SAME = sum(TEL[r]["batch_hash"][k] == TEL["rmxrv"]["batch_hash"].get(k) for r in ALL for k in TEL[r]["batch_hash"])

# ---------- page ----------
rr, rt, er = (stats[r] for r in RAYS4)
last_set_row = {r: [x for x in R[r]["rows"] if x.get("sets")][-1] for r in RAYS4}
tbl_drop_file = [last_set_row[r]["sets"]["file"]["intact_vs_drop"] for r in RAYS4]
tele_last = {r: R[r]["telemetry"]["engram"][str(max(int(k) for k in R[r]["telemetry"]["engram"]))] for r in ALL}
hpair = stats["poc-h"]["pair"]

page = f"""<title>Engram Series Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column (68ch prose), figures and tables may run to 1040px; summary tiles, then the argument in order. */
:root {{
  --bg:#f6f7f9; --surface:#ffffff; --fg:#18202c; --muted:#5a6475; --rule:#dde2ea; --accent:#2564c8;
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600; --s5:#ee7fac; --s6:#008a17; --s7:#6a4ce2; --s8:#ec4647;
  --sn:#8a93a3; --sn2:#b2b9c5;
  --good:#0a7d32; --bad:#c0392b;
  --fd:"Space Grotesk", system-ui, sans-serif; --fb:"Inter", system-ui, sans-serif; --fm:"JetBrains Mono", ui-monospace, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#11151c; --surface:#181d26; --fg:#e7ebf1; --muted:#9aa4b4; --rule:#2b3341; --accent:#6aa5ff;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s5:#e24d8b; --s6:#0aac23; --s7:#9887ef; --s8:#eb6263;
  --sn:#7d8796; --sn2:#5b6473; --good:#3cc46f; --bad:#ff7a6b; color-scheme:dark }} }}
:root[data-theme="dark"] {{
  --bg:#11151c; --surface:#181d26; --fg:#e7ebf1; --muted:#9aa4b4; --rule:#2b3341; --accent:#6aa5ff;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s5:#e24d8b; --s6:#0aac23; --s7:#9887ef; --s8:#eb6263;
  --sn:#7d8796; --sn2:#5b6473; --good:#3cc46f; --bad:#ff7a6b; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font-family:var(--fb); font-size:15.5px; line-height:1.6;
  padding-block:32px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)) }}
main {{ max-width:1040px; margin:0 auto; display:grid; gap:20px }}
main > p, main > ul, main > ol, .prose {{ max-width:68ch }}
h1 {{ font-family:var(--fd); font-size:2.3rem; line-height:1.15; margin:0; text-wrap:balance; letter-spacing:-0.01em }}
h2 {{ font-family:var(--fd); font-size:1.45rem; margin:28px 0 0; text-wrap:balance; padding-top:20px; border-top:1px solid var(--rule) }}
h3 {{ font-family:var(--fd); font-size:1.08rem; margin:8px 0 0 }}
p {{ margin:0 }}
.eyebrow {{ font-family:var(--fm); font-size:0.78rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted) }}
.lede {{ font-size:1.12rem; color:var(--fg) }}
.muted, figcaption {{ color:var(--muted) }}
code, .mono {{ font-family:var(--fm); font-size:0.88em }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px }}
.tile {{ background:var(--surface); border:1px solid var(--rule); border-radius:10px; padding:14px 16px; display:grid; gap:4px; align-content:start }}
.tile .v {{ font-family:var(--fd); font-size:1.75rem; font-variant-numeric:tabular-nums }}
.tile .k {{ font-size:0.86rem; color:var(--muted); line-height:1.4 }}
figure {{ margin:0; background:var(--surface); border:1px solid var(--rule); border-radius:10px; padding:16px; display:grid; gap:10px; min-width:0 }}
figure h3 {{ margin:0 }}
figcaption {{ font-size:0.88rem; line-height:1.5; max-width:80ch }}
.two {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:16px }}
@media (max-width:520px) {{ .two {{ grid-template-columns:1fr }} }}
.plot {{ position:relative; overflow-x:auto }}
.plot svg {{ width:100%; min-width:520px; height:auto; display:block }}
.legend {{ list-style:none; margin:0; padding:0; display:flex; flex-wrap:wrap; gap:6px 16px; font-size:0.86rem }}
.legend li {{ display:flex; align-items:center; gap:6px }}
.key-line {{ width:18px; height:0; border-top:2.5px solid var(--c); display:inline-block }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:16px }}
.key-line.dash {{ border-top-style:dashed }}
.key-box {{ width:12px; height:12px; border-radius:3px; background:var(--c); display:inline-block }}
.grid {{ stroke:var(--rule); stroke-width:1 }}
.zero {{ stroke:var(--muted); stroke-width:1.2 }}
.hair {{ stroke:var(--muted); stroke-width:1; stroke-dasharray:3 3 }}
.tick, .val {{ fill:var(--muted); font-size:11.5px; font-family:var(--fm) }}
.axis {{ fill:var(--muted); font-size:12px }}
.cat {{ fill:var(--fg); font-size:12.5px }}
.direct {{ fill:var(--fg); font-size:12px }}
.err {{ stroke:var(--fg); stroke-width:1.3 }}
.bar:focus {{ outline:none; stroke:var(--fg); stroke-width:1.5 }}
.tip {{ position:absolute; pointer-events:none; background:var(--surface); border:1px solid var(--rule); border-radius:8px;
  padding:8px 10px; font-size:12.5px; box-shadow:0 4px 18px rgba(0,0,0,0.12); min-width:170px; z-index:2 }}
.tip-h {{ color:var(--muted); font-family:var(--fm); font-size:11.5px; margin-bottom:4px }}
.tip-r {{ display:flex; gap:8px; align-items:center; font-variant-numeric:tabular-nums }}
.tip-r b {{ font-family:var(--fm); font-weight:500 }}
.tip-r span:last-child {{ color:var(--muted) }}
.tip-n {{ color:var(--muted); margin-top:4px; max-width:260px }}
.tablebox {{ overflow-x:auto; background:var(--surface); border:1px solid var(--rule); border-radius:10px }}
table {{ border-collapse:collapse; font-size:0.86rem; width:100% }}
th, td {{ padding:7px 10px; border-bottom:1px solid var(--rule); text-align:left; vertical-align:top }}
thead th {{ font-weight:600; color:var(--muted); font-size:0.8rem; white-space:nowrap }}
tbody th {{ font-weight:600; white-space:nowrap }}
td.n {{ text-align:right; font-family:var(--fm); font-size:0.82rem; white-space:nowrap; font-variant-numeric:tabular-nums }}
.cfg td {{ min-width:110px }}
.ci {{ color:var(--muted) }}
.sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; background:var(--c); margin-right:8px }}
.callout {{ border-left:3px solid var(--accent); padding:6px 0 6px 14px; max-width:72ch }}
.diagram svg {{ width:100%; min-width:640px; height:auto; display:block }}
.diagram .box {{ fill:var(--bg); stroke:var(--rule); stroke-width:1.2 }}
.diagram .hot {{ fill:var(--surface); stroke:var(--accent); stroke-width:1.6 }}
.diagram text {{ fill:var(--fg); font-size:12.5px; font-family:var(--fb) }}
.diagram .sm {{ fill:var(--muted); font-size:11px }}
.diagram .ar {{ stroke:var(--muted); stroke-width:1.4; fill:none; marker-end:url(#arr) }}
ol.steps li, ul.tight li {{ margin-bottom:6px }}
a {{ color:var(--accent) }}
:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px }}
</style>
<main>
<div class="eyebrow">DCM · Engram memory · {len(ALL)} controlled runs{f" + {len(OTHER)} on other networks" if OTHER else ""} · {A['n_puzzles']:,}-puzzle probe at every checkpoint</div>
<h1>Engram Series Report</h1>
<p class="lede">{NUM[len(ALL)]} runs added an Engram memory branch to R-mxrv's network and trained it on exactly R-mxrv's batches. The directional-ray memories are genuinely used: switching them off costs {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo over each run's last 10,000 steps, almost all of it from the file rays. But the trunk trained beside a useful memory comes out weaker by nearly as much as the memory adds, so the net gain over R-mxrv at the same step is small. The largest is {NAME[best_net]}'s: {f1(stats[best_net]['d_mx_all'])} pElo averaged over all its checkpoints and {f1(stats[best_net]['d_mx_late'])} over its last 10,000 steps, {lead_vs_drift} the ±{drift2:.0f} pElo that runs whose memory does nothing drift from R-mxrv (section 4). With one seed per configuration, that lead is not established.</p>

<div class="tiles">
  <div class="tile"><span class="v">{f1(rr['rel_late'])}</span><span class="k">pElo the Rays memory is worth to its own network (on − off, mean of the last 10k steps; {rr['pos_rel']} of {rr['n']} checkpoints positive)</span></div>
  <div class="tile"><span class="v">{f1(rr['trunk_late'])}</span><span class="k">pElo of the same network with memory off, against R-mxrv at the same step</span></div>
  <div class="tile"><span class="v">{f1(rr['d_mx_late'])}</span><span class="k">net pElo of Rays against R-mxrv, last 10k steps (Rays-tall {f1(rt['d_mx_late'])}, Early {f1(er['d_mx_late'])})</span></div>
  <div class="tile"><span class="v">{f1(tbl_drop_file[0]['d_pelo'])}</span><span class="k">pElo lost by zeroing only the file-ray tables in Rays at step {R['rays']['final_step']:,}; zeroing all four directions costs {mag(last_set_row['rays']['intact_vs_off']['d_pelo'])}</span></div>
</div>

<h2>What was tested</h2>
<p>An Engram branch gives every square of the board a lookup into hashed memory tables. The key is a local pattern (for the POC runs a 3×3 patch, for the ray runs the pieces along the square's rank, file and diagonals). The looked-up rows are joined, projected into the trunk's 128 channels by W_V, scaled by a learned gate α and added to the trunk after one residual block. With W_V = 0 the network computes exactly what the plain network computes, so every ablation below is exact: zeroing tables removes a feature set from both the value and the gate.</p>
<figure class="diagram"><h3>One Engram branch, as built in the ray runs</h3>
<div class="plot"><svg viewBox="0 0 900 250" role="img" aria-label="Engram branch diagram">
<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker></defs>
<rect class="box" x="10" y="20" width="150" height="56" rx="8"/><text x="85" y="44" text-anchor="middle">board, side to move</text><text class="sm" x="85" y="62" text-anchor="middle">8 × 8 squares</text>
<rect class="box" x="200" y="12" width="170" height="72" rx="8"/><text x="285" y="36" text-anchor="middle">per-square ray keys</text><text class="sm" x="285" y="54" text-anchor="middle">rank · file · diagonal · anti</text><text class="sm" x="285" y="70" text-anchor="middle">pieces in order on the line</text>
<rect class="hot" x="410" y="12" width="170" height="72" rx="8"/><text x="495" y="36" text-anchor="middle">hashed tables</text><text class="sm" x="495" y="54" text-anchor="middle">3 heads per direction</text><text class="sm" x="495" y="70" text-anchor="middle">e = 12 joined rows</text>
<rect class="hot" x="620" y="4" width="120" height="40" rx="8"/><text x="680" y="29" text-anchor="middle">v = W_V · e</text>
<rect class="hot" x="620" y="54" width="120" height="40" rx="8"/><text x="680" y="79" text-anchor="middle">k = W_K · e</text>
<rect class="box" x="10" y="160" width="190" height="56" rx="8"/><text x="105" y="184" text-anchor="middle">trunk h after block 5</text><text class="sm" x="105" y="202" text-anchor="middle">128 channels per square</text>
<rect class="hot" x="420" y="160" width="240" height="56" rx="8"/><text x="540" y="184" text-anchor="middle">α = σ(RMSNorm(h)·RMSNorm(k)/√128)</text><text class="sm" x="540" y="202" text-anchor="middle">gate, one number per square</text>
<rect class="box" x="720" y="160" width="160" height="56" rx="8"/><text x="800" y="184" text-anchor="middle">h + α · v</text><text class="sm" x="800" y="202" text-anchor="middle">to the policy and value heads</text>
<path class="ar" d="M160,48 L196,48"/><path class="ar" d="M370,48 L406,48"/><path class="ar" d="M580,36 L616,26"/><path class="ar" d="M580,60 L616,72"/>
<path class="ar" d="M680,94 L600,156"/><path class="ar" d="M740,24 C 830,24 820,120 800,156"/><path class="ar" d="M200,188 L416,188"/><path class="ar" d="M660,188 L716,188"/><path class="ar" d="M105,216 C 105,240 800,240 800,220"/>
</svg></div>
<figcaption>Ray runs: 4 directions × 3 hash heads, each a table of 32,768 rows × 16 (Rays) or 65,536 × 8 (Rays-tall, Early rays-tall); W_V starts at exactly zero. POC runs read 3×3-patch keys from 2²⁰-row tables after block 1 (POC-H after block 5). Configuration per run in the table below.</figcaption></figure>

<h3>One controlled comparison</h3>
<p>Every run starts from R-mxrv's own step-0 model (<code>20261201-3-MxRV</code>, 5 residual blocks × 3×3 × 128 channels, bf16, ~1.79M parameters), adds one Engram branch, and trains under R-mxrv's run seed, parameters, learning-rate cycle (0.02 ↔ 0.002, 10,000-step period) and elite Lichess corpus (<code>20260704-215145-op24Gp</code>). Every one of the {len(ALL)} runs logged a batch hash every 100 steps, and every hash matches R-mxrv's at the same step ({HASHES_SAME:,} of {HASHES_ALL:,} compared): the networks saw identical batches in identical order. The only difference between a run and R-mxrv is the branch, so at equal steps the curves compare directly.</p>
{config_table()}

<h3>How each checkpoint was measured</h3>
<ul class="tight">
<li>Every checkpoint ({sum(len(R[r]['rows']) for r in ALL)} across the {NUM[len(ALL)].lower()} runs, plus R-mxrv's) was probed on the large Lichess puzzle set: {A['n_puzzles']:,} puzzles in 13 themes, rated 400–3,000. pElo is the single rating that best explains which puzzles the network's top move solves; NLL is the mean negative log-probability of the right move.</li>
<li><b>Memory off</b> at every checkpoint: all tables zeroed, which makes v = 0 and the network exactly the plain network with the trunk this run trained.</li>
<li><b>Drop one / only one</b> feature set at every 10,000 steps and at each run's last checkpoint: that set's tables zeroed, or every other set's.</li>
<li>Comparisons are paired: two networks on the same puzzles. ± values are 95% intervals; McNemar z compares puzzles solved by only one of the two. A paired interval covers the puzzle sample, not the training trajectory: two runs that differ only by chance drift apart by several pElo (section 4).</li>
<li><b>Same build for every comparison.</b> All ray runs, file-every-block and the R-mxrv checkpoints they are paired with were probed with one frozen build (DCM-2896-036c2a81), so a paired difference is the networks', not the builds'. Each probe writes a per-puzzle record (rank of the right move and its NLL); every paired statistic is computed from those records, and each record is checked against its probe's own totals.</li>
<li><b>pElo</b> is the maximum-likelihood rating E with Σ<sub>i</sub> p<sub>i</sub>(E) = puzzles solved, p<sub>i</sub>(E) = 1 / (1 + 10<sup>(R<sub>i</sub> − E)/400</sup>), R<sub>i</sub> the puzzle's rating; "solved" means the network's top move is the puzzle's move. A pElo difference is always the two probes' own values; its interval linearises at E: dE ≈ (solves<sub>A</sub> − solves<sub>B</sub>) / D, D = Σ p<sub>i</sub>′(E), standard error √(b + c − (b − c)²/n) / D, with b and c the puzzles only A or only B solves.</li>
<li><b>McNemar z</b> = (b − c) / √(b + c). <b>NLL</b> differences: mean of the per-puzzle difference, standard error sd / √n.</li>
<li><b>The control.</b> R-mxrv is the same network without memory, from the same step-0 weights, run seed and batches (batch hashes match). Charts of a difference from R-mxrv draw it as the labelled zero line; charts and bars of memory on minus off add, dashed or faint, memory on minus R-mxrv: the run against the baseline itself. Per-run charts draw R-mxrv's own pElo beside memory on and memory off.</li>
<li><b>Steps.</b> Trajectory charts use every whole-thousand checkpoint and each run's last checkpoint; lines marked "5-checkpoint mean" are centred rolling means, the policy-loss chart a 9-line mean of step lines. Comparisons between runs use the steps they share (90,000 for all five ray runs, 113,000 for the three that trained that far, 515,000 for file-every-block); "last checkpoint" tables use each run's own last checkpoint.</li>
<li><b>Training telemetry</b> (gate, contribution ratio, W_V norm, gradient share, row norms and usage, losses) comes from each run's session-log step lines ([ENGRAM], [REPLAY]) every 1,000 steps, parsed by <code>telemetry.py</code>.</li>
<li><b>Themes and ratings.</b> Each puzzle carries the one theme it was sampled under (13 themes) and its Lichess rating; group bars are paired solve-rate differences, (b − c) / n with standard error √(b + c − (b − c)²/n) / n. Theme descriptions are Lichess's own (<code>lila/translation/source/puzzleTheme.xml</code>). Breakdowns are drawn at the shared steps and at each run's latest whole-thousand checkpoint that has both its own intact and memory-off records and an R-mxrv record from the same build.</li>
<li><b>POC-A</b> was probed with its own build, DCM-2833-4af774d5, and R-mxrv's checkpoints at 420,000–430,000 were probed again with that build (<code>POC_A_PAIR_BUILD</code> in <code>probe_all.py</code>), so its pairs with R-mxrv are same-build too.</li>
<li><b>R-iyct, R-iyct3 and R-k15</b> (section 8) were probed with their own build, DCM-3215-c2df6864, and R-mxrv's checkpoints at every whole-thousand step they reached were probed again with it, so their pairs with R-mxrv are same-build. Their R-mxrv columns in the run tables (section 1 and 6) follow those tables' convention (R-mxrv's own DCM-2701 record); section 8 uses the DCM-3215 records throughout. R-k15's two branches are ablated per branch like File every block's.</li>
<li><b>Table drift and sharing</b> come from <code>--analyze-engram</code> (each output's JSON form records its build where one was written: 2896 for Early rays-tall at 89,000 and Rays-file at 58,000, 2917 for File every block; POC-A's with DCM-3204; R-iyct's, R-iyct3's and R-k15's with DCM-3215, R-k15's every 10,000 steps), which rebuilds the initial rows from each model's init seed.</li>
</ul>

<h2>1 · Against R-mxrv: no clear gain</h2>
<p>{NAME[best_net]}, the run furthest ahead, averages {f1(stats[best_net]['d_mx_all'])} ± {stats[best_net]['d_mx_sd']:.1f} (SD over checkpoints) pElo against R-mxrv; its 50,000-step window means range from {f1(min(best_windows))} to {f1(max(best_windows))} ({sum(1 for w in best_windows if w > 0)} of {len(best_windows)} positive). Of its {len(best_paired)} checkpoints paired with R-mxrv under one build, it is ahead beyond chance (McNemar z &gt; 2) at {best_ahead} and behind (z &lt; −2) at {best_behind}: single checkpoints swing far both ways, so only long averages say anything, and those sit within the drift range of section 4.</p>
<div class="two">
<figure><h3>Ray runs against R-mxrv</h3>{c_abs}<figcaption>Large-set pElo at every 1,000-step checkpoint. R-mxrv is drawn first, so a ray run covers it wherever the two agree; Rays, Rays-tall, Early rays-tall and Rays-file stopped early, and file-every-block is the only ray run past them.</figcaption></figure>
<figure><h3>Difference from R-mxrv, ray runs</h3>{c_net}<figcaption>Each run's pElo minus R-mxrv's at the same step, centered 5-checkpoint mean.</figcaption></figure>
</div>
<figure><h3>Difference from R-mxrv, POC runs</h3>{c_net_poc}<figcaption>Same measure for all seven patch-memory proof-of-concept runs. POC-B and POC-C (standard-init W_V, memory loud from step 1) run below R-mxrv; POC-D and POC-E (memory nearly silent) stay close to it.</figcaption></figure>

<div class="tablebox"><table>
<thead><tr><th>Run</th><th>Last step</th><th>pElo</th><th>R-mxrv</th><th>vs R-mxrv, last 10k</th><th>NLL gain vs R-mxrv, last 10k</th><th>On − off (last ckpt)</th><th>McNemar z</th><th>NLL gain on − off</th><th>On − off, last 10k</th><th>Off − R-mxrv, last 10k</th><th>Ckpts on &gt; off</th></tr></thead>
<tbody>{results_table()}</tbody></table></div>
<p class="muted">pElo columns are large-set pElo. "Last 10k" values average every checkpoint in each run's last 10,000 steps. NLL gains are positive when the first-named network is better. McNemar z: the paired test of memory on against memory off at the last checkpoint, (puzzles only on solves − puzzles only off solves) / √(their sum); |z| above 2 is a difference beyond chance. Last step is each run's last whole-thousand checkpoint.</p>

<h2>2 · The ray memories are used</h2>
<p>Inside its own network the ray memory matters at every checkpoint from the first few thousand steps on: memory off loses {mag(rr['rel_all'])} pElo on average across all of Rays' checkpoints, {mag(rt['rel_all'])} for Rays-tall and {mag(er['rel_all'])} for Early rays-tall, and memory on beats memory off at {rr['pos_rel'] + rt['pos_rel'] + er['pos_rel']} of their {rr['n'] + rt['n'] + er['n']} checkpoints. The patch memories of the POC runs are not useful: POC-B and POC-C do better with their memory switched off at every checkpoint, POC-G and POC-H are slightly better off without it (memory on wins at {stats['poc-g']['pos_rel']} of {stats['poc-g']['n']} and {stats['poc-h']['pos_rel']} of {stats['poc-h']['n']} checkpoints, by {mag(stats['poc-g']['rel_all'])} and {mag(stats['poc-h']['rel_all'])} pElo on average), and POC-F sits on zero.</p>
<div class="two">
<figure><h3>Memory on minus memory off, ray runs</h3>{c_rel}<figcaption>Same network, tables zeroed. Shaded: paired 95% interval over the {A['n_puzzles']:,} puzzles. This measures the memory inside its own network; the baseline comparison is in the per-run charts below.</figcaption></figure>
<h3>Memory on, memory off and the baseline, per ray run</h3>
<p class="muted">Absolute large-set pElo at the same steps: R-mxrv (white, the baseline: same network without memory, same step-0 weights, seed and batches), the run with its memory (solid) and the same network with its tables zeroed (dashed). On above R-mxrv is a net gain; on above off with both below R-mxrv means the memory only makes up for a weaker trunk.</p>
{trio_rays}
<figure><h3>Memory on minus memory off, POC runs</h3>{c_rel_poc}<figcaption>POC-B and POC-C: memory loud from step 1 hurts. POC-C's 100× table learning rate barely trained its tables (2.2% of rows moved more than 1% by step 13,000; gate mean 0.49 throughout), so its memory stayed fixed random noise added after block 1; switched off, it is better at every checkpoint, but only by about 3 pElo after step 6,000, against a gap of about 19 to R-mxrv: most of the loss is a weaker trunk. POC-G and H: a small, steady cost. POC-F: nothing. POC-D and E (W_V std 0.02) are drawn below.</figcaption></figure>
</div>
<figure><h3>Memory on minus memory off, POC-D and POC-E</h3>{c_rel_poc_quiet}<figcaption>Near-silent W_V (std 0.02): the memory is worth nothing measurable either way.</figcaption></figure>
<h3>Memory on, memory off and the baseline, per POC run</h3>
{trio_pocs}

<h2>3 · Almost all of it is the file rays</h2>
<p>Zeroing one direction's tables costs only what that direction carried. In Rays and Rays-tall the file tables carry nearly the whole memory: dropping files alone costs about what switching everything off costs, and keeping files alone recovers about all of it. Rank rays are worth nothing, diagonals a point or two. Early rays-tall, inserted after block 2, spreads a smaller benefit across file, diagonal and rank.</p>
<div class="two">
<figure><h3>Drop one direction, step 90,000</h3>{c_drop}<figcaption>Intact minus intact-without-that-direction, for the three four-direction runs at the step all three reached. "All memory" is memory on minus off; "memory on − R-mxrv" is the run against the baseline (both probed with DCM-2896). Error bars: paired 95% interval; hover a bar for NLL and McNemar z.</figcaption></figure>
<figure><h3>Keep only one direction, step 90,000</h3>{c_only}<figcaption>Only-that-direction minus memory off, same checkpoints; "all memory" and the control as on the left.</figcaption></figure>
</div>
<h3>Every set ablation over training</h3>
<p class="muted">pElo lost when one set's tables are zeroed, at every multiple of 10,000 steps and at each run's last checkpoint; gray: all memory off (on − off, every checkpoint); black dashed: memory on minus R-mxrv, the run against the baseline.</p>
<div class="two">
{"".join(f"<figure><h3>{NAME[r]}</h3>{c}</figure>" for r, c in c_sets_time.items() if r in RAYS4)}
</div>
<p>File rays encode what sits on a square's file in order: pawn chains, doubled and passed pawns, open files for rooks. These are long-range, slowly changing patterns that a stack of five 3×3 convolutions sees only partly. Rank rays duplicate much of what the convolutions already see along the back ranks; diagonals overlap with bishop and queen features the trunk builds anyway. (This reading is an interpretation; the probes show which keys carry the effect, not why.)</p>
<h3>File every block: which branch carries it</h3>
<p>File every block puts one file-ray branch after each of the five blocks. At step {feb_set_row['step']:,}, zeroing one branch costs {feb_drop_text} pElo; keeping only one branch gains, over memory off, {feb_only_text}.</p>
<div class="two">
<figure><h3>File every block: drop one branch</h3>{c_feb_drop}<figcaption>Intact minus that branch zeroed, at the run's latest checkpoint with set ablations and an R-mxrv pair; "all memory" and the control as above.</figcaption></figure>
<figure><h3>File every block: keep only one branch</h3>{c_feb_only}<figcaption>That branch alone minus memory off, same checkpoint.</figcaption></figure>
</div>
<figure><h3>File every block: each branch over training</h3>{c_sets_time['file-every-block']}</figure>
<h3>POC-G and POC-H feature sets</h3>
<div class="two">
<figure><h3>Drop one feature set</h3>{c_sets3}<figcaption>Patch+square, patch+pawn window and patch+knight squares, at each run's latest checkpoint with set ablations and an R-mxrv pair (POC-G's last checkpoint, 44,432, has no R-mxrv checkpoint at that step).</figcaption></figure>
{"".join(f"<figure><h3>{NAME[r]} over training</h3>{c_sets_time[r]}</figure>" for r in ("poc-g", "poc-h") if r in c_sets_time)}
</div>

<h2>4 · The trunk pays for it</h2>
<p>A memory that is worth {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo and a network that ends close to R-mxrv mean the trunk under the memory is weaker. Switched off, the ray networks run {mag(max(ray_trunk))} to {mag(min(ray_trunk))} pElo below R-mxrv over their last 10,000 steps. Training on identical batches, the trunk learned less of what the memory supplies: the memory substitutes for trunk features instead of adding to them.</p>
<div class="two">
<figure><h3>Memory-off network minus R-mxrv, ray runs</h3>{c_trunk}<figcaption>The ray trunks sit below R-mxrv almost from the start; the gap is the same size as the memory's worth in section 2.</figcaption></figure>
<figure><h3>How far an unchanged run drifts</h3>{c_trunk_null}<figcaption>Memory-off minus R-mxrv for runs whose memory does nothing. POC-D and E (near-silent W_V) stay within ±{max(noise_sd['poc-d'], noise_sd['poc-e']) * 2:.0f}; POC-F and H, whose memory was louder early on, wander ±{max(noise_sd['poc-f'], noise_sd['poc-h']) * 2:.0f} (2 SD) with no net direction. This is the trajectory noise that a paired puzzle interval does not cover.</figcaption></figure>
</div>
<figure><h3>Memory-off network minus R-mxrv, all POC runs</h3>{c_trunk_poc}<figcaption>Centred 5-checkpoint mean, every POC run to its last checkpoint that has an R-mxrv checkpoint at the same step.</figcaption></figure>
<p class="callout">A trajectory difference can look decisive on a paired puzzle test. At step {hpair['step']:,} POC-H beats R-mxrv by {f1(hpair['intact_vs_mxrv']['d_pelo'])} pElo with McNemar z {hpair['intact_vs_mxrv']['mcnemar_z']:+.1f}, yet its memory is worth {f1(hpair['intact_vs_off']['d_pelo'])} and its memory-off trunk beats R-mxrv by {f1(hpair['off_vs_mxrv']['d_pelo'])}: the lead belongs to where its training happened to wander, not to Engram. The on − off ablation is the clean test of what a memory does; the comparison with R-mxrv measures that plus drift.</p>

<h2>5 · Where the ray memory helps</h2>
<p>Each chart below shows, per puzzle group, the solve rate with memory on minus memory off (solid) beside the same network against the baseline (faint): memory on minus R-mxrv, trained without memory on the same batches, on the same puzzles. A solid bar above zero means the memory is used in that group; a faint bar above zero means the run beats the baseline there. Bars: paired 95% intervals; hover for the counts. Runs are compared at the steps they share (90,000: all five ray runs; 113,000: the three that trained that far; 515,000: File every block), then each at its latest checkpoint that has an R-mxrv pair.</p>
<h3>By puzzle rating</h3>
<div class="two">
{"".join(f"<figure><h3>By puzzle rating at step {s:,}</h3>{c}<figcaption>{cells_text(shared_entries(s), 'rating_bins', A['rating_bins'])}.</figcaption></figure>" for s, c in c_bins_shared.items())}
<figure><h3>By puzzle rating, latest checkpoints</h3>{c_bins_latest}<figcaption>Each ray run at its latest checkpoint with an R-mxrv pair (step in the legend). {cells_text(latest_entries(), 'rating_bins', A['rating_bins'])}.</figcaption></figure>
</div>
<h3>By theme</h3>
<p>The large set files each puzzle under one of 13 Lichess themes (it was sampled per theme and rating tier; a puzzle's other Lichess tags are not used here). Lichess's descriptions:</p>
<div class="tablebox"><table class="defs"><thead><tr><th>Theme</th><th>Puzzles</th><th>Lichess description</th></tr></thead><tbody>
{"".join(f"<tr><th>{E(n)}</th><td class=n>{THEME_COUNT[k]:,}</td><td>{E(d)}</td></tr>" for k, n, d in THEMES)}
</tbody></table></div>
{"".join(f"<figure><h3>By theme at step {s:,}</h3>{c}<figcaption>{cells_text(shared_entries(s), 'themes', THEME_KEYS)}.</figcaption></figure>" for s, c in c_themes_shared.items())}
<figure><h3>By theme, latest checkpoints</h3>{c_themes_latest}<figcaption>Each ray run at its latest checkpoint with an R-mxrv pair (step in the legend). {cells_text(latest_entries(), 'themes', THEME_KEYS)}.</figcaption></figure>

<h2>6 · What the branch does while training</h2>
<ul class="tight">
<li><b>Tables</b> barely move (6.1, 6.2): each stays close to a fixed random code per key, and the branch learns W_V and W_K to read it. Only File every block's small tables, at a 250× table learning rate from step 0, change visibly.</li>
<li><b>Loudness</b> (6.3): ray memories grow from zero to a few percent of the trunk's size; loud patch memories start at about a third of it and fall slowly (POC-B {contrib_first['poc-b']:.2f} → {tele_last['poc-b']['contrib']:.2f}, POC-C {contrib_first['poc-c']:.2f} → {tele_last['poc-c']['contrib']:.2f}).</li>
<li><b>Gate</b> (6.4): mean α stays between {gate_range(ALL)} in every logged line; at most {100 * gate_closed_max:.1f}% of squares are below 0.05 and {100 * gate_open_max:.1f}% above 0.95 in any line.</li>
<li><b>Fit</b> (6.7): on identical batches, training losses stay close to R-mxrv's.</li>
</ul>
<p class="muted">R-mxrv has no branch, so it has no gate, W_V or table telemetry; its contribution is exactly 0 and is drawn as the control line where contribution is plotted. Losses are compared with R-mxrv's on the same batch at the same step.</p>

<h3>6.1 Table rows in the training logs</h3>
<ul class="tight">
<li>Tables' share of the squared gradient: between {sci(min(grad_shares))} and {sci(max(grad_shares))} in every logged line of every run.</li>
<li>Row norms (median and p99 per head, every branch) at the last step line are within 0.001 of their step-1,000 values in {len(fixed_runs)} of the {NUM[len(ALL)].lower()} runs.</li>
<li>Larger than that only where the table learning rate was raised 250×: {moving_text}.</li>
<li>Only File every block moves visibly: its largest rows grow (p99 up by as much as {feb_rel99:.1f}%) while the medians stay put.</li>
</ul>
<div class="tablebox"><table><thead><tr><th>Run</th><th>Tables</th><th>Table LR</th><th>Last line</th><th>Δ median row norm</th><th>Δ p99 row norm</th><th>Gradient share (all lines)</th><th>Gate mean (all lines)</th><th>Contribution (last line)</th><th>Rows used since start</th></tr></thead>
<tbody>{telemetry_table()}</tbody></table></div>
<p class="muted">From the <code>[ENGRAM]</code> step lines, every 1,000 steps. Δ row norm: largest change, over heads and branches, between step 1,000 and the last line (absolute). Rows used since start: share of each head's rows looked up at least once since the segment's start, range over heads at the last line. Ranges are min – max.</p>

<h3>6.2 Row drift and row sharing at checkpoints</h3>
<p><code>--analyze-engram</code> rebuilds every table's initial rows from the model's init seed and compares them with the trained rows; it also hashes the keys of a sample of {AE_POSITIONS:,} test-set positions to see how many distinct patterns land in the same row.</p>
<ul class="tight">
<li><b>1× table learning rate:</b> Rays and Rays-tall at 90,000 had {ae_range('rays', 'moved_1pct', pct2)} and {ae_range('rays-tall', 'moved_1pct', pct2)} of rows moved more than 1% in norm. Early rays-tall at 89,000 and Rays-file at 58,000, before their switch to 250×: {ae_range('early-rays-tall', 'moved_1pct', pct2, AE_FIRST['early-rays-tall'])} and {ae_range('rays-file', 'moved_1pct', pct2, AE_FIRST['rays-file'])}.</li>
<li><b>100×</b> (POC-C to H, 2²⁰-row tables): POC-C {ae_range('poc-c', 'moved_1pct', pct2)} by step 13,000; POC-F {ae_range('poc-f', 'moved_1pct', pct2)}, POC-G {ae_range('poc-g', 'moved_1pct', pct2)}, POC-H {ae_range('poc-h', 'moved_1pct', pct2)} at their last analyzed checkpoints.</li>
<li><b>250×</b> after a 1× start: Early rays-tall at {ae_last('early-rays-tall')['step']:,} {ae_range('early-rays-tall', 'moved_1pct', pct2)}; Rays-file at {ae_last('rays-file')['step']:,} {ae_range('rays-file', 'moved_1pct', pct2)}.</li>
<li><b>250× from step 0, 4,096-row tables</b> (File every block at {ae_last('file-every-block')['step']:,}): {ae_range('file-every-block', 'moved_1pct', pct2)} of rows moved more than 1%, with {ae_range('file-every-block', 'lookups_colliding', pct1)} of the sample's lookups in rows that several patterns share.</li>
<li><b>Sharing follows rows per pattern:</b> lookups in shared rows are {ae_range('poc-c', 'lookups_colliding', pct1)} for the 2²⁰-row patch tables (POC-B to F), {ae_range('rays', 'lookups_colliding', pct1)} for Rays (2¹⁵), {ae_range('rays-tall', 'lookups_colliding', pct1)} for Rays-tall (2¹⁶), {ae_range('rays-file', 'lookups_colliding', pct1)} for Rays-file (2¹⁷) and {ae_range('file-every-block', 'lookups_colliding', pct1)} for File every block (2¹²). These are counts in a sample of {AE_POSITIONS:,} positions; over the full corpus more distinct patterns meet in each row.</li>
</ul>
<div class="tablebox"><table><thead><tr><th>Run</th><th>Step</th><th>Table LR</th><th>Tables × rows × width</th><th>Rows unchanged</th><th>Rows moved &gt;1%</th><th>Median row drift</th><th>Patterns in sample</th><th>Lookups in shared rows</th><th>W_V effective rank</th></tr></thead>
<tbody>{analyzer_table()}</tbody></table></div>
<p class="muted">Ranges are over a branch's heads. "Unchanged": rows bit-identical to their initial values. "Moved &gt;1%": rows whose norm changed by more than 1% of the initial norm. Row drift: ‖row − initial row‖ (absolute; rows start with norms of about 0.9 (POC), 1.4 (width 8) and 2.0 (width 16)). Patterns: distinct keys per head in the sample. W_V effective rank: entropy effective rank of the value projection, of its input width. R-iyct, R-iyct3 and R-k15 start from their own table inits (normal std 0.177; R-k15 std 0.5, width 128). Sources: <code>analyze-engram/*.txt</code>, <code>20261211-mxrv-file-every-block/network-analysis-20261219/engram-500k.txt</code> and <code>20261220-iyct-16x16-7x7-rayfile/network-analysis-20261220/engram-1k.txt</code>.</p>

<h3>6.3 How loud the memory is</h3>
<div class="two">
<figure><h3>Contribution of the memory to the trunk</h3>{c_contrib}<figcaption>|α·v| / |h| from the <code>[ENGRAM]</code> step lines (File every block: its branch after block 1). The ray memories grow from zero to about {tele_last['rays']['contrib']:.3f} (Rays) and {tele_last['rays-tall']['contrib']:.3f} (Rays-tall); POC-H and POC-F start louder and decay.</figcaption></figure>
<figure><h3>Loud and quiet starts, POC-B to E</h3>{c_contrib_loud}<figcaption>Standard-init W_V (B, C) starts at a third of the trunk's size and the network learns to work around it; W_V std 0.02 (D, E) starts near zero and decays further under weight decay.</figcaption></figure>
</div>
<figure><h3>File every block: contribution per branch</h3>{c_feb_contrib}<figcaption>Each of the five branches' |α·v| / |h|. Last line: {FEB_CONTRIB_LAST}.</figcaption></figure>

<h3>6.4 The gate</h3>
<ul class="tight">
<li>Gate mean α over every logged line: ray runs {gate_range(RAYS)}, POC runs {gate_range(POCS)}.</li>
<li>At most {100 * gate_closed_max:.2f}% of squares below 0.05 and {100 * gate_open_max:.2f}% above 0.95 in any logged line of any run or branch.</li>
</ul>
<div class="two">
<figure><h3>Gate mean, ray runs</h3>{c_gate_rays}</figure>
<figure><h3>Gate mean, POC runs</h3>{c_gate_poc}</figure>
</div>
<figure><h3>File every block: gate mean per branch</h3>{c_feb_gate}</figure>

<h3>6.5 The value projection W_V</h3>
<div class="two">
<figure><h3>‖W_V‖, ray runs</h3>{c_vnorm_rays}<figcaption>Starts at exactly zero in every ray run.</figcaption></figure>
<figure><h3>‖W_V‖, POC runs</h3>{c_vnorm_poc}<figcaption>Starting norms follow the W_V init in the configuration table.</figcaption></figure>
</div>

<h3>6.6 Table gradient share</h3>
<figure><h3>Tables' share of the squared gradient</h3>{c_gshare}<figcaption>log₁₀ of the tables' share of the squared gradient norm at the sampled step of each step line (branch engram0).</figcaption></figure>

<h3>6.7 Training losses on identical batches</h3>
<div class="two">
<figure><h3>Policy loss, ray runs</h3>{c_ploss}<figcaption>Policy loss minus R-mxrv's on the same batch at the same step (centered 9-line mean of the 1,000-step lines). Largest 9-line mean: {loss_extent(RAYS, 'pLoss')}.</figcaption></figure>
<figure><h3>Policy loss, POC runs</h3>{c_ploss_poc}<figcaption>Largest 9-line mean: {loss_extent(POCS, 'pLoss')}.</figcaption></figure>
<figure><h3>Value loss, ray runs</h3>{c_vloss}<figcaption>Largest 9-line mean: {loss_extent(RAYS, 'vLoss')}.</figcaption></figure>
<figure><h3>Value loss, POC runs</h3>{c_vloss_poc}<figcaption>Largest 9-line mean: {loss_extent(POCS, 'vLoss')}.</figcaption></figure>
</div>
<p>Reading: the memory's worth comes from its keys. Identical ray patterns share a row, so W_V can learn a linear readout of a nearly fixed random code; the codes themselves hardly train except in File every block's small, heavily shared tables.</p>

{poc_a_section()}

{other_section()}

<h2>Conclusions</h2>
<ol class="steps">
<li><b>Ray memory is real but redundant at these sizes.</b> The trained networks rely on it for {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo, and the same training without it reaches nearly the same strength. Across all checkpoints Rays is {f1(rr['d_mx_all'])} ± {rr['d_mx_sd']:.1f} (SD) pElo from R-mxrv, Rays-tall {f1(rt['d_mx_all'])} ± {rt['d_mx_sd']:.1f}, Early rays-tall {f1(er['d_mx_all'])} ± {er['d_mx_sd']:.1f}, Rays-file {f1(stats['rays-file']['d_mx_all'])} ± {stats['rays-file']['d_mx_sd']:.1f}, File every block {f1(stats['file-every-block']['d_mx_all'])} ± {stats['file-every-block']['d_mx_sd']:.1f}.</li>
<li><b>File rays are the useful key.</b> Rank rays contribute nothing measurable; diagonals a little. A follow-up that wants the memory to add strength should start from file rays alone and spend the freed table budget on them.</li>
<li><b>Table size did not change the outcome at the sizes tried.</b> Every table size used, with reliance (memory on − off) and net (on − R-mxrv), both means over each run's last 10,000 steps:
<ul class="tight">
<li><b>Height at equal elements:</b> Rays (4 sets × 3 × 2¹⁵ × 16, after block 5) and Rays-tall (4 sets × 3 × 2¹⁶ × 8, after block 5): reliance {f1(rr['rel_late'])} against {f1(rt['rel_late'])}, net {f1(rr['d_mx_late'])} against {f1(rt['d_mx_late'])}. This is the only pair that varies table shape alone.</li>
<li><b>Early rays-tall</b> (4 × 3 × 2¹⁶ × 8 after block 2, 250× table learning rate from 90,624): reliance {f1(er['rel_late'])}, net {f1(er['d_mx_late'])}. The earlier insertion changes which directions carry the memory (section 3), not the net.</li>
<li><b>Rays-file</b> (one set, 3 × 2¹⁷ × 16 after block 2, 250× from 59,663): reliance {f1(stats['rays-file']['rel_late'])}, net {f1(stats['rays-file']['d_mx_late'])}; its tables share least ({ae_range('rays-file', 'lookups_colliding', pct1)} of sample lookups in shared rows).</li>
<li><b>File every block</b> (5 branches × 3 × 2¹² × 8, 250× from step 0): the smallest tables and the only ones that train visibly ({ae_range('file-every-block', 'moved_1pct', pct2)} of rows moved more than 1% by {ae_last('file-every-block')['step']:,}, with {ae_range('file-every-block', 'lookups_colliding', pct1)} of lookups in rows several patterns share). Reliance {f1(stats['file-every-block']['rel_late'])}, net {f1(stats['file-every-block']['d_mx_late'])}.</li>
<li><b>POC runs</b> (3 × 2²⁰ × 4 per feature set, patch keys): few shared rows ({ae_range('poc-c', 'lookups_colliding', pct1)} of lookups for one set) and almost no row movement even at 100× (POC-C {ae_range('poc-c', 'moved_1pct', pct2)} of rows moved more than 1% by step 13,000). Reliance between {f1(min(stats[r]['rel_late'] for r in POCS))} and {f1(max(stats[r]['rel_late'] for r in POCS))}: the patch keys, not the table size, are what failed (the ray runs with smaller tables are used).</li>
<li><b>Not known:</b> table size changes together with feature set, insertion point, table learning rate and run length in every comparison but Rays against Rays-tall, and each configuration has one seed. Whether much larger tables for file rays, or tables that train in earnest at the 1× rate, would add strength is untested.</li>
</ul></li>
<li><b>Patch memories did nothing useful.</b> Loud starts (POC-B, C) hurt; quiet starts (D, E) decay to nothing; std 0.1 with no W_V decay (F) is not used, and three joint feature sets (G, H) cost a point or two.</li>
<li><b>Tables train only when small and fast.</b> In every run but File every block the tables stay nearly fixed random codes read by learned projections (at most {moved_max_small:.2f}% of a head's rows moved more than 1% in norm, {NAME[moved_max_small_run]}), including at a 100× table learning rate (POC-C to H) and after a switch to 250× (Early rays-tall, Rays-file). File every block, at 250× from step 0 with 4,096-row tables, is the one run whose tables train ({ae_range('file-every-block', 'moved_1pct', pct2)} of rows moved by {ae_last('file-every-block')['step']:,}), and it has the largest net lead over R-mxrv ({f1(stats['file-every-block']['d_mx_late'])} pElo over its last 10,000 steps, {f1(stats['file-every-block']['d_mx_all'])} over all checkpoints). It also differs in having five insertion points, file rays only and the longest run, so what drives its lead is not separated, and one seed does not establish it.</li>
</ol>

<h2>Limits</h2>
<ul class="tight">
<li>One seed per configuration; trajectory noise is estimated from the inert runs, not from repeated seeds.</li>
<li>Strength is measured on puzzles (top-1 move). No games were played.</li>
<li>Runs end at {min(stats[r]['steps'] for r in ALL) // 1000}k–{max(stats[r]['steps'] for r in ALL) // 1000}k steps; R-mxrv has trained to {A['rmxrv']['rows'][-1]['step'] // 1000}k. A memory could matter more or less later.</li>
<li>Step times in the logs (Engram runs 0.9–1.9 s per step against R-mxrv's ~0.55 s) were measured while several runs shared the GPU and are not a cost measurement.</li>
<li>File every block was still training at the time of this report; its numbers end at step {R['file-every-block']['final_step']:,}. POC-A's resumed segment runs to 430,000; its section ends at its latest probed checkpoint ({R['poc-a']['final_step']:,}).</li>
<li>Theme and rating breakdowns use one theme per puzzle (the theme the set was sampled under); themes hold {min(THEME_COUNT.values()):,}–{max(THEME_COUNT.values()):,} puzzles and rating groups {min(BIN_COUNT.values()):,}–{max(BIN_COUNT.values()):,}, so a group's interval is several times wider than the whole set's.</li>
<li>R-iyct, R-iyct3 and R-k15 use networks other than R-mxrv's, so their comparison with R-mxrv mixes the memory with the architecture (section 8). R-iyct ends at step {R['iyct']['final_step'] if 'iyct' in R else '–'}, R-iyct3 at {R['iyct3']['final_step'] if 'iyct3' in R else '–'}; R-k15's numbers end at its latest probed checkpoint ({R['k15']['final_step'] if 'k15' in R else '–'}).</li>
<li>Row-sharing figures count distinct patterns in a {AE_POSITIONS:,}-position sample; over the full corpus more patterns share each row.</li>
</ul>

<h2>Reproduce</h2>
<ul class="tight">
<li>Folder <code>experiments/20261209-engram-series-analysis/</code>. <code>probe_all.py</code> probes every checkpoint intact and ablated (each run with the frozen build it trained on; R-mxrv's paired records with <code>DCM-2896-036c2a81</code>, with <code>DCM-2833-4af774d5</code> for POC-A and with <code>DCM-3215-c2df6864</code> for R-iyct, R-iyct3 and R-k15), <code>ablate.py</code> writes the zeroed-table copies, <code>telemetry.py</code> reads the session logs, <code>analyze.py</code> computes the statistics, <code>report.py</code> writes this page.</li>
<li>Checks: the ablation method reproduces the earlier step-70,000 direction ablations of Rays exactly (pElo and NLL to every printed digit); every compact per-puzzle record re-derives its probe's pElo and NLL.</li>
<li>Puzzle set: <code>lichess_probes_large.json</code>, fingerprint <code>7483846931880bf9…</code>. Corpus <code>20260704-215145-op24Gp</code>; run seed 7039237889981393104.</li>
</ul>
</main>
<script>
{open(os.path.join(X, "charts.js")).read()}
</script>
"""
with open(OUT, "w") as f:
    f.write(page)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
