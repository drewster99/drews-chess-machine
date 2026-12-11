#!/usr/bin/env python3
"""Writes step90k.html, the step-90,000 comparison page, from step90k.json (step90k.py). Usage: step90k_page.py"""
import html, json, os

X = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(X, "step90k.json")))
R = D["runs"]
OUT = os.path.join(X, "step90k.html")

NAMES = {"rmxrv": "R-mxrv", "rays": "Rays", "rays-tall": "Rays-tall", "early-rays-tall": "Early rays-tall",
         "rays-file": "Rays-file"}
ORDER = ["rmxrv", "early-rays-tall", "rays-file", "rays", "rays-tall"]
RAYS = ["early-rays-tall", "rays-file", "rays", "rays-tall"]
SERIES = {"early-rays-tall": 1, "rays-file": 2, "rays": 3, "rays-tall": 4}   # fixed categorical slots
CONFIG = {
    "rmxrv": ("none", "–", "–"),
    "rays": ("after block 4", "rank, file, diagonal, antidiagonal", "1×"),
    "rays-tall": ("after block 4", "rank, file, diagonal, antidiagonal", "1×"),
    "early-rays-tall": ("after block 1", "rank, file, diagonal, antidiagonal", "1× (250× from 90,624)"),
    "rays-file": ("after block 1", "file", "250× from 59,663"),
}
e = html.escape


def f(v, nd=1, sign=False, pct=False):
    if v is None:
        return ""
    if pct:
        return f"{100 * v:.2f}%"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def best(key, runs, high=True):
    vals = [R[r].get(key) for r in runs if R[r].get(key) is not None]
    return (max if high else min)(vals) if vals else None


def metrics_table():
    rows = [
        ("Memory insertion", lambda r: CONFIG[r][0], None),
        ("Feature sets", lambda r: CONFIG[r][1], None),
        ("Table LR multiplier", lambda r: CONFIG[r][2], None),
        ("Parameters", lambda r: f"{R[r]['params']:,}", None),
        ("Large pElo at 90k", lambda r: f(R[r]["large"]), ("large", True)),
        ("Large pElo, memory off", lambda r: f(R[r].get("off")), ("off", True)),
        ("Large pElo, 81–90k mean", lambda r: f(R[r]["large10"]), ("large10", True)),
        ("Large pElo off, 81–90k mean", lambda r: f(R[r].get("off10")), ("off10", True)),
        ("Large NLL at 90k", lambda r: f(R[r]["nll"], 4), ("nll", False)),
        ("Large NLL, memory off", lambda r: f(R[r].get("off_nll"), 4), ("off_nll", False)),
        ("Large NLL, 81–90k mean", lambda r: f(R[r]["nll10"], 4), ("nll10", False)),
        ("Top-1", lambda r: f(R[r]["top1"], pct=True), ("top1", True)),
        ("Top-5", lambda r: f(R[r]["top5"], pct=True), ("top5", True)),
        ("Wide pElo", lambda r: f(R[r]["wide"]), ("wide", True)),
        ("Wide NLL", lambda r: f(R[r]["wide_nll"], 4), ("wide_nll", False)),
        ("Training loss, 81–90k mean", lambda r: f(R[r]["loss10"], 4), ("loss10", False)),
        ("pLoss, 81–90k mean", lambda r: f(R[r]["ploss10"], 4), ("ploss10", False)),
        ("vLoss, 81–90k mean", lambda r: f(R[r]["vloss10"], 4), ("vloss10", False)),
        ("Memory contribution", lambda r: f(R[r].get("contrib"), 4), None),
        ("Gate mean", lambda r: f(R[r].get("gate_mean"), 3), None),
    ]
    head = "".join(f'<th class="{"focus" if r in ("rmxrv", "early-rays-tall", "rays-file") else ""}">{NAMES[r]}</th>'
                   for r in ORDER)
    body = []
    for label, get, b in rows:
        top = best(b[0], ORDER, b[1]) if b else None
        cells = []
        for r in ORDER:
            v = R[r].get(b[0]) if b else None
            cls = "best" if b and v is not None and v == top else ""
            cells.append(f'<td class="{cls}">{e(get(r))}</td>')
        body.append(f"<tr><th>{e(label)}</th>{''.join(cells)}</tr>")
    return f'<table class="data"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def paired_chart():
    """Dot plot: paired pElo difference vs R-mxrv at 90k, memory on and off, ±1.96 SE."""
    W, H, L, RT, T = 640, 300, 150, 24, 28
    lo, hi = -16, 6
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - RT)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="pElo difference from R-mxrv at 90k">']
    for t in range(lo, hi + 1, 2):
        out.append(f'<line class="grid{" zero" if t == 0 else ""}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{T}" y2="{H - 34}"/>'
                   f'<text class="tick" x="{x(t):.1f}" y="{H - 16}" text-anchor="middle">{t:+d}</text>')
    out.append(f'<text class="axis" x="{x(0):.1f}" y="{T - 10}" text-anchor="middle">R-mxrv</text>')
    band = (H - 34 - T) / len(RAYS)
    for i, r in enumerate(RAYS):
        yc = T + band * (i + 0.5)
        out.append(f'<text class="lab" x="{L - 12}" y="{yc + 4:.1f}" text-anchor="end">{NAMES[r]}</text>')
        for j, (key, kind) in enumerate((("intact_vs_mxrv", "on"), ("off_vs_mxrv", "off"))):
            p = R[r][key]
            y = yc + (j - 0.5) * 16
            a, b = p["d_pelo"] - 1.96 * p["d_pelo_se"], p["d_pelo"] + 1.96 * p["d_pelo_se"]
            tip = (f"{NAMES[r]}, memory {kind}: {p['d_pelo']:+.1f} pElo vs R-mxrv (95% interval {a:+.1f} to {b:+.1f}); "
                   f"NLL gain ×1000 {1000 * p['d_nll']:+.2f}")
            fill = f"var(--s{SERIES[r]})" if kind == "on" else "var(--surface)"
            out.append(f'<g><title>{e(tip)}</title><line class="ci s{SERIES[r]}" x1="{x(a):.1f}" x2="{x(b):.1f}" '
                       f'y1="{y:.1f}" y2="{y:.1f}"/><circle cx="{x(p["d_pelo"]):.1f}" cy="{y:.1f}" r="5" '
                       f'style="fill:{fill};stroke:var(--s{SERIES[r]})" class="dot"/>'
                       f'<rect x="{L}" y="{y - 8:.1f}" width="{W - L - RT}" height="16" fill="transparent"/></g>')
    out.append("</svg>")
    return "".join(out)


def trajectory_chart():
    """pElo minus R-mxrv's at the same step, 5-checkpoint rolling mean, 5k to 90k."""
    W, H, L, RT, T, B = 680, 320, 48, 120, 16, 40
    x0, x1, lo, hi = 5000, 90000, -12, 8
    x = lambda s: L + (s - x0) / (x1 - x0) * (W - L - RT)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="pElo minus R-mxrv over training">']
    for t in range(lo, hi + 1, 4):
        out.append(f'<line class="grid{" zero" if t == 0 else ""}" x1="{L}" x2="{W - RT}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                   f'<text class="tick" x="{L - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t:+d}</text>')
    for s in range(10000, 90001, 20000):
        out.append(f'<text class="tick" x="{x(s):.1f}" y="{H - B + 18}" text-anchor="middle">{s // 1000}k</text>')
    out.append(f'<text class="axis" x="{(L + W - RT) / 2:.0f}" y="{H - 4}" text-anchor="middle">trainer step</text>')
    ends = []
    for r in RAYS:
        rows = D["trajectory_vs_mxrv"][r]
        pts = []
        for i in range(4, len(rows)):
            s = rows[i][0]
            if s < x0:
                continue
            m = sum(v[1] for v in rows[i - 4:i + 1]) / 5
            pts.append((s, max(lo, min(hi, m))))
        d = " ".join(f"{'M' if k == 0 else 'L'}{x(s):.1f},{y(v):.1f}" for k, (s, v) in enumerate(pts))
        out.append(f'<path class="line s{SERIES[r]}" d="{d}"/>')
        for s, v in pts:
            out.append(f'<circle class="hit" cx="{x(s):.1f}" cy="{y(v):.1f}" r="6"><title>{e(NAMES[r])} at {s:,}: '
                       f'{v:+.1f} pElo vs R-mxrv (5-checkpoint mean)</title></circle>')
        ends.append([y(pts[-1][1]), r, pts[-1][1]])
    ends.sort()
    for k in range(1, len(ends)):                      # keep end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    for yy, r, v in ends:
        out.append(f'<text class="lab" x="{W - RT + 8}" y="{yy + 4:.1f}">{NAMES[r]} {v:+.1f}</text>')
    out.append("</svg>")
    return "".join(out)


def sets_table():
    head = "<tr><th>Feature set</th>" + "".join(
        f"<th colspan=2>{NAMES[r]}</th>" for r in ("early-rays-tall", "rays", "rays-tall")) + "</tr>"
    sub = "<tr><th></th>" + "<th>removed: cost</th><th>alone: gain</th>" * 3 + "</tr>"
    body = []
    for s in ("rank", "file", "diagonal", "antidiagonal"):
        cells = []
        for r in ("early-rays-tall", "rays", "rays-tall"):
            v = R[r]["sets"][s]
            for p in (v["intact_vs_drop"], v["only_vs_off"]):
                sig = abs(p["d_pelo"]) >= 1.96 * p["d_pelo_se"]
                cells.append(f'<td class="{"sig" if sig else "ns"}">{p["d_pelo"]:+.1f} ± {p["d_pelo_se"]:.1f}</td>')
        body.append(f"<tr><th>{s}</th>{''.join(cells)}</tr>")
    return f'<table class="data"><thead>{head}{sub}</thead><tbody>{"".join(body)}</tbody></table>'


def bins_table():
    bins = sorted(R["rmxrv"]["breakdown"]["rating_bins"], key=lambda k: int(k.split("-")[0]))
    head = "<tr><th>Puzzle rating</th><th>Puzzles</th><th>R-mxrv solved</th>" + "".join(
        f"<th>{NAMES[r]}</th>" for r in RAYS) + "</tr>"
    body = []
    for b in bins:
        s, n = R["rmxrv"]["breakdown"]["rating_bins"][b]
        cells = []
        for r in RAYS:
            a, c, _ = R[r]["groups_vs_mxrv"]["rating_bins"][b]
            z = (a - c) / (a + c) ** 0.5 if a + c else 0
            cells.append(f'<td class="{"sig" if abs(z) >= 1.96 else "ns"}">{a - c:+d}</td>')
        label = b.replace("2400-4000", "2400+").replace("0-1200", "below 1200")
        body.append(f"<tr><th>{label}</th><td>{n:,}</td><td>{100 * s / n:.1f}%</td>{''.join(cells)}</tr>")
    return f'<table class="data"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def paired_table():
    head = "<tr><th></th>" + "".join(f"<th>{NAMES[r]}</th>" for r in RAYS) + "</tr>"
    rows = [("Memory on vs R-mxrv", "intact_vs_mxrv"), ("Memory off vs R-mxrv", "off_vs_mxrv"),
            ("Memory on vs off (same model)", "intact_vs_off")]
    body = []
    for label, k in rows:
        for unit, fn in (("pElo", lambda p: (p["d_pelo"], p["d_pelo_se"], "{:+.1f} ± {:.1f}")),
                         ("NLL gain ×1000", lambda p: (1000 * p["d_nll"], 1000 * p["d_nll_se"], "{:+.2f} ± {:.2f}"))):
            cells = []
            for r in RAYS:
                v, se, fmt = fn(R[r][k])
                cells.append(f'<td class="{"sig" if abs(v) >= 1.96 * se else "ns"}">{fmt.format(v, se)}</td>')
            body.append(f"<tr><th>{label}: {unit}</th>{''.join(cells)}</tr>")
    return f'<table class="data"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


ef, er, mx = R["rays-file"], R["early-rays-tall"], R["rmxrv"]
page = f"""<title>Ray Memory at 90k</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>
/* Layout: one reading column; wide tables scroll inside their own frames. */
:root {{
  --surface: #fbfbf8; --ink: #1d1f22; --muted: #62666d; --rule: #e1e2dd; --hi: #eef3fb;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --good: #006c10;
  --display: "Fraunces", Georgia, serif; --body: "IBM Plex Sans", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --surface: #17181a; --ink: #ececea; --muted: #9c9fa4; --rule: #2e3033; --hi: #1c2533;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good: #3cc35a; color-scheme: dark }} }}
:root[data-theme="dark"] {{
  --surface: #17181a; --ink: #ececea; --muted: #9c9fa4; --rule: #2e3033; --hi: #1c2533;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good: #3cc35a; color-scheme: dark }}
body {{ background: var(--surface); color: var(--ink); font: 15px/1.55 var(--body); }}
main {{ max-width: 980px; margin: 0 auto; padding-block: 32px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }}
h1 {{ font: 600 2.1rem/1.15 var(--display); margin: 0; text-wrap: balance; }}
h2 {{ font: 600 1.25rem/1.3 var(--display); margin: 0 0 6px; }}
p, li {{ max-width: 70ch; }} p {{ margin: 0 0 8px; }}
.eyebrow {{ font: 500 0.75rem var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }}
.note {{ color: var(--muted); font-size: 0.87rem; }}
.frame {{ overflow-x: auto; }}
table.data {{ border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 0.86rem; width: 100%; }}
table.data th, table.data td {{ padding: 5px 10px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }}
table.data thead th {{ font-weight: 600; border-bottom: 1.5px solid var(--ink); }}
table.data tbody th {{ text-align: left; font-weight: 400; color: var(--muted); }}
th.focus {{ background: var(--hi); }}
td.best {{ font-weight: 600; }}
td.sig {{ font-weight: 600; }} td.ns {{ color: var(--muted); }}
ul.findings {{ margin: 0; padding-left: 20px; display: grid; gap: 6px; }}
svg {{ width: 100%; height: auto; font-family: var(--body); }}
.grid {{ stroke: var(--rule); stroke-width: 1; }} .grid.zero {{ stroke: var(--muted); stroke-width: 1.5; }}
.tick {{ fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }}
.axis {{ fill: var(--muted); font-size: 11px; }} .lab {{ fill: var(--ink); font-size: 12px; }}
.line {{ fill: none; stroke-width: 2; }} .ci {{ stroke-width: 2; stroke-linecap: round; }}
.dot {{ stroke-width: 2; }} .hit {{ fill: transparent; }}
.s1 {{ stroke: var(--s1); }} .s2 {{ stroke: var(--s2); }} .s3 {{ stroke: var(--s3); }} .s4 {{ stroke: var(--s4); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.85rem; }}
.legend span::before {{ content: ""; display: inline-block; width: 14px; height: 3px; margin-right: 6px; vertical-align: middle; background: var(--c); }}
</style>
<main>
<header>
  <div class="eyebrow">Engram ray memory · trainer step 90,000 · large Lichess puzzle set, 90,378 puzzles</div>
  <h1>Ray Memory at 90k</h1>
  <p>Four runs add an Engram memory branch to R-mxrv (5 blocks × 3×3, 1.79M parameters). The branch looks up the
  pieces on each square's rays (rank, file, diagonal, antidiagonal) in hashed tables and adds the result to the
  trunk. All five runs trained on identical batches: the batch hash at 90,000 is <code>{e(mx['batch_hash'])}</code> in every run,
  so the differences below come from the network alone.</p>
</header>

<section>
  <h2>Findings</h2>
  <ul class="findings">
    <li><b>No ray run beats R-mxrv at 90k.</b> Paired on the same puzzles, memory-on is within
      {min(R[r]['intact_vs_mxrv']['d_pelo'] for r in RAYS):+.1f} to {max(R[r]['intact_vs_mxrv']['d_pelo'] for r in RAYS):+.1f}
      pElo of R-mxrv ({mx['large']:.1f}). Early rays-tall ({er['large']:.1f}, {er['intact_vs_mxrv']['d_pelo']:+.1f} ± {er['intact_vs_mxrv']['d_pelo_se']:.1f}) is a tie.
      Rays-file ({ef['large']:.1f}, {ef['intact_vs_mxrv']['d_pelo']:+.1f} ± {ef['intact_vs_mxrv']['d_pelo_se']:.1f}) is slightly behind.</li>
    <li><b>Early rays-tall has the best NLL among the ray runs and beats R-mxrv on it</b>: gain ×1000
      {1000 * er['intact_vs_mxrv']['d_nll']:+.2f} ± {1000 * er['intact_vs_mxrv']['d_nll_se']:.2f} (Rays-tall {1000 * R['rays-tall']['intact_vs_mxrv']['d_nll']:+.2f}). Rays-file is level with R-mxrv on NLL
      ({1000 * ef['intact_vs_mxrv']['d_nll']:+.2f} ± {1000 * ef['intact_vs_mxrv']['d_nll_se']:.2f}).</li>
    <li><b>The networks lean on the memory but don't get ahead with it.</b> Switching the memory off costs Rays-file
      {ef['intact_vs_off']['d_pelo']:+.1f} pElo and Early rays-tall {er['intact_vs_off']['d_pelo']:+.1f}. With memory off, both fall below R-mxrv. The trunk has learned to depend on the memory for knowledge R-mxrv learns without it.</li>
    <li><b>The file ray is the set that matters.</b> In Rays and Rays-tall, file alone recovers +4.9 to +5.4 pElo over memory off; the other sets are within noise. In Early rays-tall, diagonal and file each carry about +2.</li>
    <li><b>Training loss is identical to about 0.001</b> across all five runs (81–90k mean {min(R[r]['loss10'] for r in ORDER):.4f}–{max(R[r]['loss10'] for r in ORDER):.4f}).
      R-mxrv's lichess-wide pElo ({mx['wide']:.1f}) is within 8 of every ray run's.</li>
    <li><b>Rays-file had ~30,000 steps at the 250× table learning rate by 90k. Early rays-tall was still at 1× at 90k.</b> The 250× rate has not opened any gap.</li>
  </ul>
</section>

<section>
  <h2>Every metric at 90k</h2>
  <p class="note">Bold = best in row among the five runs. Means use the ten checkpoints from 81k to 90k. Wide = the
  lichess-wide test set recorded in each checkpoint. NLL = mean negative log-likelihood of the puzzle move (lower is better).</p>
  <div class="frame">{metrics_table()}</div>
</section>

<section>
  <h2>Paired difference from R-mxrv at 90k</h2>
  <p class="note">Filled dot = memory on, hollow = memory off; bars = 95% interval (paired standard error over the same 90,378 puzzles). Hover for values.</p>
  <div class="legend">{''.join(f'<span style="--c:var(--s{SERIES[r]})">{NAMES[r]}</span>' for r in RAYS)}</div>
  {paired_chart()}
  <div class="frame">{paired_table()}</div>
  <p class="note">Bold = outside ±1.96 standard errors. Positive = the ray run is better.</p>
</section>

<section>
  <h2>pElo minus R-mxrv, 5k to 90k</h2>
  <p class="note">Each run's large-set pElo minus R-mxrv's at the same checkpoint, as a rolling mean of 5 checkpoints. A single checkpoint swings about ±5. Hover for values.</p>
  {trajectory_chart()}
</section>

<section>
  <h2>Which rays carry the memory (90k)</h2>
  <p class="note">"Removed: cost" = full memory minus memory with that set's tables zeroed. "Alone: gain" = that set alone
  minus memory off. pElo ± standard error; bold = outside ±1.96 SE. Rays-file has only the file set.</p>
  <div class="frame">{sets_table()}</div>
</section>

<section>
  <h2>Where the differences fall, by puzzle rating</h2>
  <p class="note">Net puzzles solved vs R-mxrv at 90k: puzzles only the ray run solves minus puzzles only R-mxrv solves.
  Bold = McNemar |z| ≥ 1.96.</p>
  <div class="frame">{bins_table()}</div>
</section>

<section class="note">
  <h2>Source</h2>
  <p>Folder <code>experiments/20261209-engram-series-analysis/</code>: <code>probe_all.py</code> (probes, each run with its
  own frozen build; R-mxrv paired records with DCM-2896-036c2a81), <code>telemetry.py</code>, <code>step90k.py</code>
  (statistics → <code>step90k.json</code>), <code>step90k_page.py</code> (this page). The rolling curve uses R-mxrv's
  own-build probes; the paired numbers use its same-build record. At 90k both give the same pElo ({mx['large']:.1f}).</p>
</section>
</main>
"""
with open(OUT, "w") as fh:
    fh.write(page)
print("wrote", OUT)
