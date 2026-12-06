#!/usr/bin/env python3
"""Regenerates documentation/artifacts/engram-poc-vs-mxrv.html (the "Engram POCs vs R-mxrv" artifact):
large-set puzzle pElo by trainer step for R-mxrv and every step-0 Engram POC arm, from table.py's rows.
One self-contained HTML file (inline CSS and SVG). Usage: python3 chart.py"""
import html, os, subprocess, sys
X = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(X, "..", "..", "documentation", "artifacts", "engram-poc-vs-mxrv.html")
ARMS = [  # arm, legend text (step-0 grafts only; POC-A grafted at 420,000 and never reached a checkpoint)
    ("b", "Loud W_V (standard init), table LR 1×"),
    ("c", "Loud W_V, table LR 100×"),
    ("d", "Quiet W_V (std 0.02), touched rows, no table momentum, 100×"),
    ("e", "Quiet W_V (std 0.02), dense tables with momentum, 100×"),
    ("f", "W_V std 0.1, no W_V weight decay, dense tables with momentum, 100×"),
    ("g", "F plus two joint-key feature sets (3 sets × 3 heads, one branch)"),
]

def rows(arm):
    r = subprocess.run([sys.executable, os.path.join(X, "table.py"), arm], capture_output=True, text=True, cwd=X)
    out = []
    for line in r.stdout.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) > 4 and c[0].replace(",", "").isdigit() and c[2] and c[3]:
            out.append((int(c[0].replace(",", "")), float(c[2]), float(c[3])))
    return out

series, base = [], {}
for i, (arm, desc) in enumerate(ARMS):
    if not os.path.exists(os.path.join(X, f"large_probe-{arm}.jsonl")):
        continue
    pts = rows(arm)
    if not pts:
        continue
    for s, _, r in pts:
        base[s] = r
    series.append((f"POC-{arm.upper()}", desc, f"--c{i + 1}", [(s, p) for s, p, _ in pts]))
series.insert(0, ("R-mxrv", "No memory (baseline)", "--c0", sorted(base.items())))

allx = [x for *_, pts in series for x, _ in pts]
ally = [y for *_, pts in series for _, y in pts]
X0, X1 = 0, max(24000, ((max(allx) + 3999) // 4000) * 4000)
Y0, Y1 = (min(ally) // 100) * 100, (max(ally) // 100 + 1) * 100
W, H, L, R, T, B = 880, 380, 64, 24, 16, 40
sx = lambda x: L + (x - X0) / (X1 - X0) * (W - L - R)
sy = lambda y: T + (Y1 - y) / (Y1 - Y0) * (H - T - B)
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="large-set puzzle pElo by trainer step">']
for t in range(int(Y0), int(Y1) + 1, 100):
    svg.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>'
               f'<text x="{L - 8}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{t}</text>')
step = 4000 if X1 <= 40000 else 10000
for xt in range(0, X1 + 1, step):
    svg.append(f'<text x="{sx(xt):.1f}" y="{H - B + 20}" class="tick" text-anchor="middle">{xt // 1000}k</text>')
svg.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" class="axis" text-anchor="middle">trainer step</text>')
svg.append(f'<text transform="translate(14,{(T + H - B) / 2}) rotate(-90)" class="axis" text-anchor="middle">large-set puzzle pElo</text>')
for name, _, c, pts in series:
    path = " ".join(f'{"M" if i == 0 else "L"}{sx(x):.1f},{sy(y):.1f}' for i, (x, y) in enumerate(pts))
    svg.append(f'<path d="{path}" fill="none" stroke="var({c})" stroke-width="{2.6 if name == "R-mxrv" else 2}" stroke-linejoin="round"/>')
    for x, y in pts:
        svg.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="var({c})" stroke="var(--bg)" stroke-width="1.5">'
                   f'<title>{name} · step {x:,} · {y:.1f}</title></circle>')
svg.append("</svg>")
def last_text(name, pts):
    if name == "R-mxrv":  # only R-mxrv's opening steps share the POCs' step range; the run itself went much further
        return f"shown to step {pts[-1][0]:,} (the POCs' range); the run reached step 502,757"
    return f"last: step {pts[-1][0]:,}, {pts[-1][1]:.1f}"
legend = "".join(f'<li><span class="sw" style="background:var({c})"></span><b>{n}</b> {html.escape(d)} '
                 f'<span class="last">{last_text(n, pts)}</span></li>' for n, d, c, pts in series)
light = "--bg:#f7f8fa;--fg:#1b2230;--muted:#5d6676;--grid:#dde1e8;--c0:#1b2230;--c1:#2a6fdb;--c2:#e0662a;--c3:#8a4fd1;--c4:#13936b;--c5:#c2367a;--c6:#9a7a00"
dark = "--bg:#12161d;--fg:#e6e9ef;--muted:#9aa3b2;--grid:#2a313d;--c0:#e6e9ef;--c1:#5b9bff;--c2:#ff8a4f;--c3:#b48cf2;--c4:#3cc495;--c5:#f06aa8;--c6:#e0c040;color-scheme:dark"
page = f'''<title>Engram POCs vs R-mxrv</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap">
<style>
/* Layout: one column; legend above one chart */
:root{{{light};--fd:"Space Grotesk",system-ui,sans-serif;--fb:"Inter",system-ui,sans-serif}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{dark}}}}}
:root[data-theme="dark"]{{{dark}}}
body{{background:var(--bg);color:var(--fg);font-family:var(--fb);padding-block:24px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
main{{max-width:920px;margin:0 auto;display:grid;gap:18px}}
h1{{font-family:var(--fd);font-size:1.6rem;margin:0;text-wrap:balance}}
p{{margin:0;color:var(--muted);max-width:68ch;line-height:1.5}}
ul{{list-style:none;padding:0;margin:0;display:grid;gap:6px}} li{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
.last{{color:var(--muted);font-variant-numeric:tabular-nums}}
.sw{{width:22px;height:4px;border-radius:2px;display:inline-block}}
.box{{overflow-x:auto}} svg{{width:100%;min-width:560px;height:auto;display:block}}
.grid{{stroke:var(--grid);stroke-width:1}}
.tick{{fill:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}} .axis{{fill:var(--muted);font-size:12px}}
</style>
<main>
<h1>Engram POCs vs R-mxrv</h1>
<p>Large-set puzzle pElo (lichess, 1,000-step checkpoints). Every POC here starts from R-mxrv's step-0 model plus one Engram branch after block 0, and trains on the same seed, batches and learning-rate cycle as R-mxrv, so the curves compare directly. POC-A (a graft at step 420,000) ran only 828 steps and has no checkpoint to plot.</p>
<ul>{legend}</ul>
<div class="box">{"".join(svg)}</div>
</main>'''
open(OUT, "w").write(page)
print("wrote", os.path.normpath(OUT), "series:", ", ".join(f"{n}→{p[-1][0]}" for n, _, _, p in series))
