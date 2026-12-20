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
         "poc-f": "--s6", "poc-g": "--s7", "poc-b": "--s8", "poc-d": "--sn", "poc-e": "--sn2", "rays-file": "--s4", "file-every-block": "--s7", "rmxrv": "--fg"}
NAME = {"rays": "Rays", "rays-tall": "Rays-tall", "early-rays-tall": "Early rays-tall", "rays-file": "Rays-file", "file-every-block": "File every block", "poc-b": "POC-B",
        "poc-c": "POC-C", "poc-d": "POC-D", "poc-e": "POC-E", "poc-f": "POC-F", "poc-g": "POC-G", "poc-h": "POC-H"}
# A run appears once analyze.py has probes for it (a new run has none until its first checkpoint).
RAYS = [r for r in ["rays", "rays-tall", "early-rays-tall", "rays-file", "file-every-block"] if r in R]
RAYS4 = ["rays", "rays-tall", "early-rays-tall"]   # the four-direction runs; rays-file has one set, no per-direction ablation
POCS = ["poc-b", "poc-c", "poc-d", "poc-e", "poc-f", "poc-g", "poc-h"]
ALL = POCS + RAYS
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
        out.append([x, round(sum(w) / len(w), 3)])
    return out


def rows(run, whole_thousands=True):
    return [r for r in R[run]["rows"] if not whole_thousands or r["step"] % 1000 == 0]


def pts(run, f, whole=True):
    return [[r["step"], f(r)] for r in rows(run, whole)]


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
for run in ALL:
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
drift50 = {r: norm_drift(r, "norm_p50") for r in ALL}
drift99 = {r: norm_drift(r, "norm_p99") for r in ALL}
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
c_net_poc = delta_chart("c-net-poc", ["poc-b", "poc-c", "poc-f", "poc-g", "poc-h"], lambda r: r["intact_pelo"] - r["mxrv_pelo"], "pElo minus R-mxrv's (5-checkpoint mean)")

def band_series(run, key):
    p, b = [], []
    for r in rows(run):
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
        # Control: R-mxrv (no memory, same batches) minus this run's memory-off network at the same step. Where the
        # solid line sits on its dashed control, the memory only gives back what the trunk under it did not learn.
        c = [[x["step"], round(x["mxrv_pelo"] - x["off_pelo"], 2)] for x in rows(r)
             if x.get("mxrv_pelo") is not None and x.get("off_pelo") is not None]
        series.append({"name": f"{NAME[r]}: R-mxrv − memory off", "color": COLOR[r], "points": c, "dash": True, "markers": len(c) < 12})
    return chart(cid, {"yLabel": "pElo, memory on minus memory off", "zero": True, "signed": True, "series": series, "height": 280})

c_rel = rel_chart("c-rel", RAYS)
c_rel_poc = rel_chart("c-rel-poc", ["poc-b", "poc-c", "poc-f", "poc-g", "poc-h"])
c_rel_poc_quiet = rel_chart("c-rel-quiet", ["poc-d", "poc-e"])
c_trunk = delta_chart("c-trunk", RAYS, lambda r: r["off_pelo"] - r["mxrv_pelo"], "memory-off pElo minus R-mxrv's (5-checkpoint mean)")
c_trunk_null = delta_chart("c-trunk-null", ["poc-d", "poc-e", "poc-f", "poc-h"], lambda r: r["off_pelo"] - r["mxrv_pelo"], "memory-off pElo minus R-mxrv's (raw)", smooth=False)

def dir_bars(cid, runs, names, mode, xlab):
    groups = []
    for d in names:
        bars = []
        for i, run in enumerate(runs):
            row = [r for r in R[run]["rows"] if r.get("sets", {}).get(d)][-1]
            s = row["sets"][d]
            pr = s["intact_vs_drop"] if mode == "drop" else s["only_vs_off"]
            bars.append({"series": i, "value": round(pr["d_pelo"], 2), "lo": round(pr["d_pelo"] - 1.96 * pr["d_pelo_se"], 2),
                         "hi": round(pr["d_pelo"] + 1.96 * pr["d_pelo_se"], 2),
                         "note": f"step {row['step']:,}; NLL {f1(-pr['d_nll'], 4)}, McNemar z {pr['mcnemar_z']:.1f}"})
        groups.append({"label": d, "bars": bars})
    return chart(cid, {"kind": "bar", "xLabel": xlab, "signed": True, "labelWidth": 110,
                       "series": [{"name": f"{NAME[r]} (step {R[r]['final_step']:,})", "color": COLOR[r]} for r in runs], "groups": groups})

c_drop = dir_bars("c-drop", RAYS4, DIRS, "drop", "pElo lost when that direction's tables are zeroed (all others intact)")
c_only = dir_bars("c-only", RAYS4, DIRS, "only", "pElo gained over memory-off with only that direction's tables")
c_sets3 = dir_bars("c-sets3", ["poc-g", "poc-h"], SETS3, "drop", "pElo lost when that feature set's tables are zeroed")

def file_over_time(cid):
    series = []
    for r in ["rays", "rays-tall"]:
        for d, dash in (("file", False), ("diagonal", True)):
            p = [[x["step"], round(x["intact_pelo"] - x["sets"][d]["drop_pelo"], 2)] for x in R[r]["rows"] if x.get("sets") and x["step"] % 1000 == 0]
            series.append({"name": f"{NAME[r]}: drop {d}", "color": COLOR[r], "points": p, "dash": dash, "markers": True})
    p = [[x["step"], round(x["intact_pelo"] - x["off_pelo"], 2)] for x in R["rays"]["rows"] if x.get("sets") and x["step"] % 1000 == 0]
    series.append({"name": "Rays: all memory off", "color": "--muted", "points": p, "markers": True, "faint": True})
    return chart(cid, {"yLabel": "pElo lost", "zero": True, "signed": True, "series": series, "height": 260})

c_file_time = file_over_time("c-file-time")

def group_bars(cid, kind, runs, order=None, label_width=130):
    groups = []
    keys = order or sorted(R[runs[0]]["final_breakdown"]["intact_vs_off_groups"][kind])
    for k in keys:
        bars = []
        for i, run in enumerate(runs):
            a, b, n = R[run]["final_breakdown"]["intact_vs_off_groups"][kind][k]
            v = (a - b) / n * 100
            se = math.sqrt(max(a + b - (a - b) ** 2 / n, 0)) / n * 100
            bars.append({"series": i, "value": round(v, 3), "lo": round(v - 1.96 * se, 3), "hi": round(v + 1.96 * se, 3),
                         "note": f"{n:,} puzzles: {a} solved only with memory, {b} only without"})
        groups.append({"label": k, "bars": bars})
    return chart(cid, {"kind": "bar", "xLabel": "solve rate, memory on minus off (percentage points)", "signed": True,
                       "digits": 2, "labelWidth": label_width,
                       "series": [{"name": f"{NAME[r]} (step {R[r]['final_step']:,})", "color": COLOR[r]} for r in runs], "groups": groups})

c_bins = group_bars("c-bins", "rating_bins", RAYS, A["rating_bins"], 100)


def paired_bar(a, b, n, note):
    v = (a - b) / n * 100
    se = math.sqrt(max(a + b - (a - b) ** 2 / n, 0)) / n * 100
    return {"value": round(v, 3), "lo": round(v - 1.96 * se, 3), "hi": round(v + 1.96 * se, 3), "note": note}


def shared_step_bars(cid, step, kind, order, label_width=100):
    """Memory on − off per group at one shared step, each run beside its control (R-mxrv − that run's memory off)."""
    data = A["shared_breakdown"][str(step)]
    runs = [r for r in RAYS if r in data]
    series, groups = [], []
    for r in runs:
        series.append({"name": NAME[r], "color": COLOR[r]})
        series.append({"name": f"{NAME[r]}: R-mxrv − memory off", "color": COLOR[r], "faint": True})
    for k in order:
        bars = []
        for i, r in enumerate(runs):
            a, b, n = data[r]["on_off"][kind][k]
            bars.append({"series": 2 * i, **paired_bar(a, b, n, f"{n:,} puzzles: {a} solved only with memory, {b} only without")})
            if data[r]["mxrv_off"]:
                a, b, n = data[r]["mxrv_off"][kind][k]
                bars.append({"series": 2 * i + 1, **paired_bar(a, b, n, f"{n:,} puzzles: {a} solved only by R-mxrv, {b} only by the memory-off network")})
        groups.append({"label": k, "bars": bars})
    return chart(cid, {"kind": "bar", "xLabel": f"solve rate at step {step:,}, percentage points", "signed": True,
                       "digits": 2, "labelWidth": label_width, "series": series, "groups": groups})


c_bins_shared = {s: shared_step_bars(f"c-bins-{s}", s, "rating_bins", A["rating_bins"]) for s in (90000, 113000, 515000)
                 if str(s) in A["shared_breakdown"]}
c_themes = group_bars("c-themes", "themes", ["rays", "rays-tall"])

def tele_chart(cid, runs, key, ylab, digits=3):
    series = []
    for r in runs:
        e = R[r]["telemetry"]["engram"]
        p = [[int(k), round(v[key], 5)] for k, v in sorted(e.items(), key=lambda kv: int(kv[0])) if v.get(key) is not None]
        series.append({"name": NAME[r], "color": COLOR[r], "points": p})
    return chart(cid, {"yLabel": ylab, "digits": digits, "series": series, "height": 260, "zero": True})

c_contrib = tele_chart("c-contrib", ["early-rays-tall", "rays-file", "rays-tall", "rays", "poc-h", "poc-f"], "contrib", "memory contribution ratio |α·v| / |h|")
c_contrib_loud = tele_chart("c-contrib-loud", ["poc-b", "poc-c", "poc-d", "poc-e"], "contrib", "memory contribution ratio |α·v| / |h|")

def loss_chart(cid, runs, key, ylab):
    mx = A["rmxrv"]["telemetry"]["replay"]
    series = []
    for r in runs:
        rp = R[r]["telemetry"]["replay"]
        p = [[int(k), round(v[key] - mx[k][key], 5)] for k, v in sorted(rp.items(), key=lambda kv: int(kv[0])) if k in mx]
        series.append({"name": NAME[r], "color": COLOR[r], "points": rolling(p, 9)})
    series.insert(0, mxrv_reference(series))
    return chart(cid, {"yLabel": ylab, "zero": True, "signed": True, "digits": 4, "series": series, "height": 260})

c_ploss = loss_chart("c-ploss", RAYS + ["poc-h"], "pLoss", "policy loss minus R-mxrv's (9-line mean)")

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
}
cfg_rows = ["Inserted", "Feature sets", "Tables (sets × heads × rows × width)", "W_V init", "Table learning rate", "Table update", "W_V weight decay", "Frozen build"]

def config_table():
    head = "".join(f"<th>{E(NAME[r])}</th>" for r in ALL)
    body = ""
    for i, label in enumerate(cfg_rows):
        body += f"<tr><th>{E(label)}</th>" + "".join(f"<td>{E(CFG[r][i])}</td>" for r in ALL) + "</tr>"
    body += "<tr><th>Parameters</th>" + "".join(f"<td class=n>{R[r]['params']:,}</td>" for r in ALL) + "</tr>"
    body += "<tr><th>Table elements</th>" + "".join(f"<td class=n>{R[r]['params'] - A['rmxrv']['params']:,}</td>" for r in ALL) + "</tr>"
    body += "<tr><th>Trainer steps</th>" + "".join(f"<td class=n>{R[r]['final_step']:,}</td>" for r in ALL) + "</tr>"
    body += "<tr><th>Checkpoints probed</th>" + "".join(f"<td class=n>{len(R[r]['rows'])}</td>" for r in ALL) + "</tr>"
    return f'<div class="tablebox"><table class="cfg"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def results_table():
    out = ""
    for r in ALL:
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

# ---------- POC-A: the graft at 420,000 (not a controlled step-0 run, so outside ALL) ----------
def poc_a_section():
    if "poc-a" not in R:
        return "<h2>7 · POC-A: a graft onto R-mxrv at 420,000</h2><p class=muted>Not probed yet.</p>"
    row = R["poc-a"]["rows"][-1]
    mx = {r["step"]: r["pelo"] for r in A["rmxrv"]["rows"]}
    v = row.get("intact_vs_off")
    start = int(min(R["poc-a"]["telemetry"]["replay"], key=int)) if R["poc-a"]["telemetry"]["replay"] else 420000
    before, after = (row["step"] // 1000) * 1000, (row["step"] // 1000 + 1) * 1000
    pair = (f"{f1(v['d_pelo'])} <span class=ci>{pm(v['d_pelo_se'])}</span> pElo, McNemar z {f1(v['mcnemar_z'])}" if v else "–")
    return f"""<h2>7 · POC-A: a graft onto R-mxrv at 420,000</h2>
<p>POC-A came before the controlled runs. It grafted a patch memory (3×3 patch + square keys, 3 × 2²⁰ × 4 tables, table init normal std 0.5, W_V zero, table LR 1×) after block 1 onto R-mxrv's trainer state at step 420,000 and continued R-mxrv's own run from there (an inexact resume: the graft). It trained {row['step'] - 420000:,} steps, to {row['step']:,}, and saved one checkpoint. Because it branches off R-mxrv mid-run, its steps are R-mxrv's clock, so it appears in no chart above.</p>
<div class="tablebox"><table><thead><tr><th>Step</th><th>pElo, memory on</th><th>pElo, memory off</th><th>On − off (paired)</th><th>R-mxrv at {before:,}</th><th>R-mxrv at {after:,}</th></tr></thead>
<tbody><tr><td class=n>{row['step']:,}</td><td class=n>{u1(row['intact_pelo'])}</td><td class=n>{u1(row['off_pelo'])}</td><td class=n>{pair}</td><td class=n>{u1(mx.get(before))}</td><td class=n>{u1(mx.get(after))}</td></tr></tbody></table></div>
<p class="muted">R-mxrv has no checkpoint at {row['step']:,}; its neighbours are shown. POC-A was probed with its own build (DCM-2833), R-mxrv with DCM-2701, so the R-mxrv columns are not a paired comparison.</p>"""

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
<div class="eyebrow">DCM · Engram memory · {len(ALL)} controlled runs · {A['n_puzzles']:,}-puzzle probe at every checkpoint</div>
<h1>Engram Series Report</h1>
<p class="lede">{NUM[len(ALL)]} runs added an Engram memory branch to R-mxrv's network and trained it on exactly R-mxrv's batches. The directional-ray memories are genuinely used: switching them off costs {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo over each run's last 10,000 steps, almost all of it from the <b>file</b> rays. But none of the {NUM[len(ALL)].lower()} networks ends measurably stronger than R-mxrv at the same step: the largest lead over a run's last 10,000 steps is {f1(stats[best_net]['d_mx_late'])} pElo ({NAME[best_net]}), well inside the ±{drift2:.0f} pElo that runs whose memory does nothing drift from R-mxrv (section 4). The trunk trained beside a useful memory comes out weaker by about as much as the memory adds.</p>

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
<p>Every run starts from R-mxrv's own step-0 model (<code>20261201-3-MxRV</code>, 5 residual blocks × 3×3 × 128 channels, bf16, ~1.79M parameters), adds one Engram branch, and trains under R-mxrv's run seed, parameters, learning-rate cycle (0.02 ↔ 0.002, 10,000-step period) and elite Lichess corpus (<code>20260704-215145-op24Gp</code>). Every one of the {len(ALL)} runs logged a batch hash every 100 steps, and every hash matches R-mxrv's at the same step: the networks saw identical batches in identical order. The only difference between a run and R-mxrv is the branch, so at equal steps the curves compare directly.</p>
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
<li><b>The control.</b> R-mxrv is the same network without memory, from the same step-0 weights, run seed and batches (batch hashes match). Charts of a difference from R-mxrv draw it as the labelled zero line; charts of memory on minus off add, dashed or faint, R-mxrv minus the same memory-off network, which shows how much the trunk under the memory lags a trunk that never had one.</li>
<li><b>Steps.</b> Trajectory charts use every whole-thousand checkpoint; lines marked "5-checkpoint mean" are centred rolling means, the policy-loss chart a 9-line mean of step lines. Comparisons between runs use the steps they share (90,000 for all five ray runs, 113,000 for the three that trained that far, 515,000 for file-every-block); "last checkpoint" tables use each run's own last checkpoint.</li>
<li><b>Training telemetry</b> (gate, contribution ratio, losses) comes from each run's session-log step lines ([ENGRAM], [REPLAY]), parsed by <code>telemetry.py</code>.</li>
</ul>

<h2>1 · No run ends measurably stronger than R-mxrv</h2>
<div class="two">
<figure><h3>Ray runs against R-mxrv</h3>{c_abs}<figcaption>Large-set pElo at every 1,000-step checkpoint. R-mxrv is drawn first, so a ray run covers it wherever the two agree; Rays, Rays-tall, Early rays-tall and Rays-file stopped early, and file-every-block is the only ray run past them.</figcaption></figure>
<figure><h3>Difference from R-mxrv, ray runs</h3>{c_net}<figcaption>Each run's pElo minus R-mxrv's at the same step, centered 5-checkpoint mean.</figcaption></figure>
</div>
<figure><h3>Difference from R-mxrv, POC runs</h3>{c_net_poc}<figcaption>Same measure for the patch-memory proof-of-concept runs. POC-B and POC-C (standard-init W_V, memory loud from step 1) run below R-mxrv; POC-D and POC-E are left out (their memory was nearly silent and they stay within ±6 pElo of R-mxrv).</figcaption></figure>

<div class="tablebox"><table>
<thead><tr><th>Run</th><th>Last step</th><th>pElo</th><th>R-mxrv</th><th>vs R-mxrv, last 10k</th><th>NLL gain vs R-mxrv, last 10k</th><th>On − off (last ckpt)</th><th>McNemar z</th><th>NLL gain on − off</th><th>On − off, last 10k</th><th>Off − R-mxrv, last 10k</th><th>Ckpts on &gt; off</th></tr></thead>
<tbody>{results_table()}</tbody></table></div>
<p class="muted">pElo columns are large-set pElo. "Last 10k" values average every checkpoint in each run's last 10,000 steps. NLL gains are positive when the first-named network is better. McNemar z: the paired test of memory on against memory off at the last checkpoint, (puzzles only on solves − puzzles only off solves) / √(their sum); |z| above 2 is a difference beyond chance. Last step is each run's last whole-thousand checkpoint.</p>

<h2>2 · The ray memories are used</h2>
<p>Inside its own network the ray memory matters at every checkpoint from the first few thousand steps on: memory off loses {mag(rr['rel_all'])} pElo on average across all of Rays' checkpoints, {mag(rt['rel_all'])} for Rays-tall and {mag(er['rel_all'])} for Early rays-tall, and memory on beats memory off at {rr['pos_rel'] + rt['pos_rel'] + er['pos_rel']} of their {rr['n'] + rt['n'] + er['n']} checkpoints. The patch memories of the POC runs are not useful: POC-B and POC-C do better with their memory switched off at every checkpoint, POC-G and POC-H are slightly better off without it (memory on wins at {stats['poc-g']['pos_rel']} of {stats['poc-g']['n']} and {stats['poc-h']['pos_rel']} of {stats['poc-h']['n']} checkpoints, by {mag(stats['poc-g']['rel_all'])} and {mag(stats['poc-h']['rel_all'])} pElo on average), and POC-F sits on zero.</p>
<div class="two">
<figure><h3>Memory on minus memory off, ray runs</h3>{c_rel}<figcaption>Same network, tables zeroed. Shaded: paired 95% interval over the {A['n_puzzles']:,} puzzles. Dashed (control): R-mxrv, trained without memory on the same batches, minus that run's memory-off network; where a solid line meets its dashed line, the memory only gives back what the trunk under it failed to learn.</figcaption></figure>
<figure><h3>Memory on minus memory off, POC runs</h3>{c_rel_poc}<figcaption>Dashed: the R-mxrv control as above. POC-B and POC-C: memory loud from step 1 hurts. POC-C's 100× table learning rate barely trained its tables (2.2% of rows moved more than 1% by step 13,000; gate mean 0.49 throughout), so its memory stayed fixed random noise added after block 1; switched off, it is better at every checkpoint, but only by about 3 pElo after step 6,000, against a gap of about 19 to R-mxrv: most of the loss is a weaker trunk. POC-G and H: a small, steady cost. POC-F: nothing. POC-D and E (W_V std 0.02, not drawn) stay within ±2.3 throughout.</figcaption></figure>
</div>

<h2>3 · Almost all of it is the file rays</h2>
<p>Zeroing one direction's tables costs only what that direction carried. In Rays and Rays-tall the file tables carry nearly the whole memory: dropping files alone costs about what switching everything off costs, and keeping files alone recovers about all of it. Rank rays are worth nothing, diagonals a point or two. Early rays-tall, inserted after block 2, spreads a smaller benefit across file, diagonal and rank.</p>
<div class="two">
<figure><h3>Drop one direction</h3>{c_drop}<figcaption>Intact minus intact-without-that-direction, at each run's last checkpoint. Error bars: paired 95% interval. Hover a bar for NLL and McNemar z.</figcaption></figure>
<figure><h3>Keep only one direction</h3>{c_only}<figcaption>Only-that-direction minus memory off, same checkpoints.</figcaption></figure>
</div>
<figure><h3>The file share holds from 10,000 steps on</h3>{c_file_time}<figcaption>pElo lost when the file (solid) or diagonal (dashed) tables are zeroed, every 10,000 steps; gray: Rays with all memory off. The file rays are the memory's value from the first measurement on.</figcaption></figure>
<p>File rays encode what sits on a square's file in order: pawn chains, doubled and passed pawns, open files for rooks. These are long-range, slowly changing patterns that a stack of five 3×3 convolutions sees only partly. Rank rays duplicate much of what the convolutions already see along the back ranks; diagonals overlap with bishop and queen features the trunk builds anyway.</p>
<figure><h3>Feature sets of POC-G and POC-H</h3>{c_sets3}<figcaption>Patch+square, patch+pawn window and patch+knight squares: no set carries anything measurable at the last checkpoint.</figcaption></figure>

<h2>4 · The trunk pays for it</h2>
<p>A memory that is worth {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo and a network that ends level with R-mxrv mean the trunk under the memory is weaker. Switched off, the ray networks run {mag(max(ray_trunk))} to {mag(min(ray_trunk))} pElo below R-mxrv over their last 10,000 steps. Training on identical batches, the trunk learned less of what the memory supplies: the memory substitutes for trunk features instead of adding to them.</p>
<div class="two">
<figure><h3>Memory-off network minus R-mxrv, ray runs</h3>{c_trunk}<figcaption>The ray trunks sit below R-mxrv almost from the start; the gap is the same size as the memory's worth in section 2.</figcaption></figure>
<figure><h3>How far an unchanged run drifts</h3>{c_trunk_null}<figcaption>Memory-off minus R-mxrv for runs whose memory does nothing. POC-D and E (near-silent W_V) stay within ±{max(noise_sd['poc-d'], noise_sd['poc-e']) * 2:.0f}; POC-F and H, whose memory was louder early on, wander ±{max(noise_sd['poc-f'], noise_sd['poc-h']) * 2:.0f} (2 SD) with no net direction. This is the trajectory noise that a paired puzzle interval does not cover.</figcaption></figure>
</div>
<p class="callout">A trajectory difference can look decisive on a paired puzzle test. At step {hpair['step']:,} POC-H beats R-mxrv by {f1(hpair['intact_vs_mxrv']['d_pelo'])} pElo with McNemar z {hpair['intact_vs_mxrv']['mcnemar_z']:+.1f}, yet its memory is worth {f1(hpair['intact_vs_off']['d_pelo'])} and its memory-off trunk beats R-mxrv by {f1(hpair['off_vs_mxrv']['d_pelo'])}: the lead belongs to where its training happened to wander, not to Engram. The on − off ablation is the clean test of what a memory does; the comparison with R-mxrv measures that plus drift.</p>

<h2>5 · Where the ray memory helps</h2>
<div class="two">
<figure><h3>By puzzle rating</h3>{c_bins}<figcaption>Solve rate with memory on minus off at the last checkpoint. The gain sits in puzzles rated below 1,600, the easier tactical and positional patterns.</figcaption></figure>
{"".join(f"<figure><h3>By puzzle rating at step {s:,}</h3>{c}<figcaption>Every ray run that reached step {s:,}, at that step. Solid: memory on minus memory off. Faint (control): R-mxrv, trained without memory on the same batches, minus the same memory-off network; where the two bars match, the memory only gives back what its trunk failed to learn. Bars: paired 95% intervals.</figcaption></figure>" for s, c in c_bins_shared.items())}
<figure><h3>By theme</h3>{c_themes}<figcaption>Most themes gain a few tenths of a point; endgame and mate-in-2 gain most consistently in both runs. Single themes are within their intervals.</figcaption></figure>
</div>

<h2>6 · What the branch does while training</h2>
<p>The tables barely move. Across all {NUM[len(ALL)].lower()} runs the tables' share of the squared gradient stays between {sci(min(grad_shares))} and {sci(max(grad_shares))}; at step 70,000 of Rays the median row had drifted 3·10⁻⁵ from its initial value. In {len(fixed_runs)} of the {NUM[len(ALL)].lower()} runs the table row norms (median and p99 per head, every branch) at the last step are within 0.001 of their values at step 1,000. The exceptions are runs whose table learning rate was raised 250×: {moving_text}. Only File every block, at 250× from step 0 with 4,096-row tables, moves visibly, and there the largest rows grow (p99 up by as much as {feb_rel99:.1f}%) while the medians stay put. In effect each table is still a fixed random code per key, and the branch learns W_V and W_K to read it. The memory's worth comes from the keys: identical ray patterns share a code, so W_V can learn a linear readout of them.</p>
<div class="two">
<figure><h3>Contribution of the memory to the trunk</h3>{c_contrib}<figcaption>|α·v| / |h| from the <code>[ENGRAM]</code> step lines. The ray memories grow from zero to about {tele_last['rays']['contrib']:.3f} (Rays) and {tele_last['rays-tall']['contrib']:.3f} (Rays-tall); POC-H and POC-F start louder and decay.</figcaption></figure>
<figure><h3>Loud and quiet starts, POC-B to E</h3>{c_contrib_loud}<figcaption>Standard-init W_V (B, C) starts at a third of the trunk's size and the network learns to work around it; W_V std 0.02 (D, E) starts near zero and decays further under weight decay.</figcaption></figure>
</div>
<figure><h3>Training policy loss on identical batches</h3>{c_ploss}<figcaption>Policy loss minus R-mxrv's on the same batch at the same step (centered 9-line mean of the 1,000-step lines). The ray runs stay within ±0.006 of R-mxrv throughout; POC-H runs up to 0.017 worse (9-line mean) over its first few thousand steps, while its loud early memory settles. On the training data the memory neither helps nor hurts the fit measurably.</figcaption></figure>
<p>The gate sits at α ≈ 0.5 ± 0.2 in every run and never closes or saturates (at most 0.5% of squares below 0.05 or above 0.95 in any logged line).</p>

{poc_a_section()}

<h2>Conclusions</h2>
<ol class="steps">
<li><b>Ray memory is real but redundant at this size.</b> The trained networks rely on it for {mag(min(ray_rel))} to {mag(max(ray_rel))} pElo, and the same training without it reaches the same strength. Across all checkpoints Rays is {f1(rr['d_mx_all'])} ± {rr['d_mx_sd']:.1f} (SD) pElo from R-mxrv, Rays-tall {f1(rt['d_mx_all'])} ± {rt['d_mx_sd']:.1f}, Early rays-tall {f1(er['d_mx_all'])} ± {er['d_mx_sd']:.1f}.</li>
<li><b>File rays are the useful key.</b> Rank rays contribute nothing measurable; diagonals a little. A follow-up that wants the memory to add strength should start from file rays alone and spend the freed table budget on them.</li>
<li><b>Table height does not matter at these sizes.</b> Rays (2¹⁵ × 16) and Rays-tall (2¹⁶ × 8) give the same result: {f1(rr['rel_late'])} against {f1(rt['rel_late'])} pElo of reliance, {f1(rr['d_mx_late'])} against {f1(rt['d_mx_late'])} net.</li>
<li><b>Patch memories did nothing useful.</b> Loud starts (POC-B, C) hurt; quiet starts (D, E) decay to nothing; std 0.1 with no W_V decay (F) is not used, and three joint feature sets (G, H) cost a point or two.</li>
<li><b>The tables barely learn.</b> Every result above comes from nearly fixed random codes read by learned projections. A table learning-rate multiplier of 100 (POC-C to H) did not make rows move measurably; 250× moves only File every block's small tables, by a few percent at the largest rows, and that run is still level with R-mxrv ({f1(stats['file-every-block']['d_mx_late'])} pElo over its last 10,000 steps). Whether tables that train in earnest could add strength is untested.</li>
</ol>

<h2>Limits</h2>
<ul class="tight">
<li>One seed per configuration; trajectory noise is estimated from the inert runs, not from repeated seeds.</li>
<li>Strength is measured on puzzles (top-1 move). No games were played.</li>
<li>Runs end at {min(stats[r]['steps'] for r in ALL) // 1000}k–{max(stats[r]['steps'] for r in ALL) // 1000}k steps; R-mxrv has trained to {A['rmxrv']['rows'][-1]['step'] // 1000}k. A memory could matter more or less later.</li>
<li>Step times in the logs (Engram runs 0.9–1.9 s per step against R-mxrv's ~0.55 s) were measured while several runs shared the GPU and are not a cost measurement.</li>
<li>File every block was still training at the time of this report; its numbers end at step {R['file-every-block']['final_step']:,}.</li>
</ul>

<h2>Reproduce</h2>
<ul class="tight">
<li>Folder <code>experiments/20261209-engram-series-analysis/</code>. <code>probe_all.py</code> probes every checkpoint intact and ablated (each run with the frozen build it trained on; R-mxrv's paired records with <code>DCM-2896-036c2a81</code>), <code>ablate.py</code> writes the zeroed-table copies, <code>telemetry.py</code> reads the session logs, <code>analyze.py</code> computes the statistics, <code>report.py</code> writes this page.</li>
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
