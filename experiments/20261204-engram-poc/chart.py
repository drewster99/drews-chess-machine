#!/usr/bin/env python3
"""Regenerates documentation/artifacts/engram-poc-vs-mxrv.html (the "Engram POCs vs R-mxrv" artifact):
large-set puzzle pElo by trainer step for R-mxrv (its whole run) and every step-0 Engram POC arm, with
horizontal zoom (range buttons, From/To sliders, mouse wheel, drag to pan, double-click to reset).
One self-contained HTML file: inline CSS, inline script, data embedded as JSON. Usage: python3 chart.py"""
import json, os, subprocess, sys

X = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(X, "..", "..", "documentation", "artifacts", "engram-poc-vs-mxrv.html")
MXRV = os.path.join(X, "..", "20261201-mxrv-5x3x3-elite")
ARMS = [  # arm, legend text (step-0 grafts only; POC-A grafted at 420,000 and never reached a checkpoint)
    ("b", "Loud W_V (standard init), table LR 1×"),
    ("c", "Loud W_V, table LR 100×"),
    ("d", "Quiet W_V (std 0.02), touched rows, no table momentum, 100×"),
    ("e", "Quiet W_V (std 0.02), dense tables with momentum, 100×"),
    ("f", "W_V std 0.1, no W_V weight decay, dense tables with momentum, 100×"),
    ("g", "F plus two joint-key feature sets (3 sets × 3 heads, one branch)"),
    ("h", "G with the branch after the last block (block 4) instead of block 0"),
]


def table_rows(cwd, args, step_col, value_col):
    """(step, value) pairs from a table.py markdown table; rows without the value are skipped."""
    r = subprocess.run([sys.executable, os.path.join(cwd, "table.py"), *args], capture_output=True, text=True, cwd=cwd)
    out = []
    for line in r.stdout.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) > value_col and c[step_col].replace(",", "").isdigit() and c[value_col]:
            out.append((int(c[step_col].replace(",", "")), float(c[value_col])))
    return out


series = [{"name": "R-mxrv", "desc": "No memory (baseline)", "color": "--c0",
           "points": table_rows(MXRV, [], 0, 3)}]
for i, (arm, desc) in enumerate(ARMS):
    if not os.path.exists(os.path.join(X, f"large_probe-{arm}.jsonl")):
        continue
    pts = table_rows(X, [arm], 0, 2)
    if pts:
        series.append({"name": f"POC-{arm.upper()}", "desc": desc, "color": f"--c{i + 1}", "points": pts})
poc_max = max(p[0] for s in series[1:] for p in s["points"])
data = json.dumps({"series": series, "pocMax": poc_max}, separators=(",", ":"))

light = "--bg:#f7f8fa;--fg:#1b2230;--muted:#5d6676;--grid:#dde1e8;--btn:#e8ebf0;--c0:#1b2230;--c1:#2a6fdb;--c2:#e0662a;--c3:#8a4fd1;--c4:#13936b;--c5:#c2367a;--c6:#9a7a00;--c7:#c0392b"
dark = "--bg:#12161d;--fg:#e6e9ef;--muted:#9aa3b2;--grid:#2a313d;--btn:#222a35;--c0:#e6e9ef;--c1:#5b9bff;--c2:#ff8a4f;--c3:#b48cf2;--c4:#3cc495;--c5:#f06aa8;--c6:#e0c040;--c7:#ff7a6b;color-scheme:dark"
page = f'''<title>Engram POCs vs R-mxrv</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap">
<style>
/* Layout: one column; legend, zoom controls, one chart */
:root{{{light};--fd:"Space Grotesk",system-ui,sans-serif;--fb:"Inter",system-ui,sans-serif}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{dark}}}}}
:root[data-theme="dark"]{{{dark}}}
body{{background:var(--bg);color:var(--fg);font-family:var(--fb);padding-block:24px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
main{{max-width:960px;margin:0 auto;display:grid;gap:16px}}
h1{{font-family:var(--fd);font-size:1.6rem;margin:0;text-wrap:balance}}
p{{margin:0;color:var(--muted);max-width:72ch;line-height:1.5}}
ul{{list-style:none;padding:0;margin:0;display:grid;gap:6px}} li{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
.last{{color:var(--muted);font-variant-numeric:tabular-nums}}
.sw{{width:22px;height:4px;border-radius:2px;display:inline-block}}
.controls{{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}}
.controls button{{font:inherit;color:var(--fg);background:var(--btn);border:1px solid var(--grid);border-radius:6px;padding:4px 10px;cursor:pointer}}
.controls button:focus-visible,.controls input:focus-visible{{outline:2px solid var(--c1);outline-offset:2px}}
.controls label{{display:flex;gap:6px;align-items:center;color:var(--muted);font-variant-numeric:tabular-nums}}
.controls input[type=range]{{width:160px}}
.box{{overflow-x:auto}} svg{{width:100%;min-width:560px;height:auto;display:block;touch-action:pan-y;cursor:grab}}
.grid{{stroke:var(--grid);stroke-width:1}}
.tick{{fill:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}} .axis{{fill:var(--muted);font-size:12px}}
</style>
<main>
<h1>Engram POCs vs R-mxrv</h1>
<p>Large-set puzzle pElo (lichess, 1,000-step checkpoints). Every POC starts from R-mxrv's step-0 model plus one Engram branch (after block 0, except POC-H: after the last block), and trains on the same seed, batches and learning-rate cycle as R-mxrv, so at equal steps the curves compare directly. R-mxrv's whole run is plotted; zoom in to compare the POCs. POC-A (a graft at step 420,000) ran only 828 steps and has no checkpoint to plot.</p>
<ul id="legend"></ul>
<div class="controls">
  <button type="button" id="zoom-poc">POC range</button>
  <button type="button" id="zoom-100k">First 100k</button>
  <button type="button" id="zoom-all">All</button>
  <label for="from">From <input type="range" id="from" min="0" step="1000"> <span id="fromv"></span></label>
  <label for="to">To <input type="range" id="to" min="0" step="1000"> <span id="tov"></span></label>
</div>
<p>Scroll the mouse wheel over the chart to zoom the step axis, drag to pan, double-click to show everything.</p>
<div class="box"><svg id="chart" viewBox="0 0 900 400" role="img" aria-label="large-set puzzle pElo by trainer step"></svg></div>
</main>
<script id="chart-data" type="application/json">{data}</script>
<script>
(function () {{
  const D = JSON.parse(document.getElementById("chart-data").textContent);
  const W = 900, H = 400, L = 64, R = 24, T = 16, B = 44;
  const svg = document.getElementById("chart");
  const maxX = Math.max(...D.series.flatMap(s => s.points.map(p => p[0])));
  const fromIn = document.getElementById("from"), toIn = document.getElementById("to");
  fromIn.max = toIn.max = String(Math.ceil(maxX / 1000) * 1000);
  let x0 = 0, x1 = Math.ceil(D.pocMax * 1.1 / 1000) * 1000;
  const fmt = n => n >= 1000 ? (n / 1000).toLocaleString() + "k" : String(n);
  const legend = document.getElementById("legend");
  for (const s of D.series) {{
    const last = s.points[s.points.length - 1];
    const li = document.createElement("li");
    li.innerHTML = '<span class="sw" style="background:var(' + s.color + ')"></span><b></b> <span class="d"></span> <span class="last"></span>';
    li.querySelector("b").textContent = s.name;
    li.querySelector(".d").textContent = s.desc;
    li.querySelector(".last").textContent = "last: step " + last[0].toLocaleString() + ", " + last[1].toFixed(1);
    legend.appendChild(li);
  }}
  function niceStep(span, target) {{
    const raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 2.5, 5, 10]) if (raw <= m * mag) return m * mag;
    return 10 * mag;
  }}
  function draw() {{
    if (x1 - x0 < 2000) x1 = x0 + 2000;
    fromIn.value = String(x0); toIn.value = String(x1);
    document.getElementById("fromv").textContent = fmt(x0);
    document.getElementById("tov").textContent = fmt(x1);
    const vis = D.series.map(s => s.points.filter(p => p[0] >= x0 && p[0] <= x1));
    const ys = vis.flat().map(p => p[1]);
    if (!ys.length) {{ svg.innerHTML = ""; return; }}
    const ystep = niceStep(Math.max(...ys) - Math.min(...ys) || 100, 6);
    const y0 = Math.floor(Math.min(...ys) / ystep) * ystep, y1 = Math.ceil(Math.max(...ys) / ystep) * ystep || y0 + ystep;
    const sx = x => L + (x - x0) / (x1 - x0) * (W - L - R), sy = y => T + (y1 - y) / (y1 - y0) * (H - T - B);
    const o = [];
    for (let t = y0; t <= y1 + 1e-9; t += ystep)
      o.push('<line class="grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + sy(t).toFixed(1) + '" y2="' + sy(t).toFixed(1) + '"/>' +
             '<text class="tick" text-anchor="end" x="' + (L - 8) + '" y="' + (sy(t) + 4).toFixed(1) + '">' + Math.round(t) + '</text>');
    const xstep = niceStep(x1 - x0, 8);
    for (let t = Math.ceil(x0 / xstep) * xstep; t <= x1; t += xstep)
      o.push('<text class="tick" text-anchor="middle" x="' + sx(t).toFixed(1) + '" y="' + (H - B + 20) + '">' + fmt(t) + '</text>');
    o.push('<text class="axis" text-anchor="middle" x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '">trainer step</text>');
    o.push('<text class="axis" text-anchor="middle" transform="translate(14,' + ((T + H - B) / 2) + ') rotate(-90)">large-set puzzle pElo</text>');
    o.push('<clipPath id="plot"><rect x="' + L + '" y="' + T + '" width="' + (W - L - R) + '" height="' + (H - T - B) + '"/></clipPath><g clip-path="url(#plot)">');
    D.series.forEach((s, i) => {{
      const pts = vis[i];
      if (!pts.length) return;
      const d = pts.map((p, j) => (j ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ");
      o.push('<path fill="none" stroke-linejoin="round" stroke="var(' + s.color + ')" stroke-width="' + (i ? 2 : 2.4) + '" d="' + d + '"/>');
      if (pts.length <= 120) for (const p of pts)
        o.push('<circle r="3.5" stroke="var(--bg)" stroke-width="1.5" fill="var(' + s.color + ')" cx="' + sx(p[0]).toFixed(1) + '" cy="' + sy(p[1]).toFixed(1) + '"><title>' +
               s.name + " · step " + p[0].toLocaleString() + " · " + p[1].toFixed(1) + '</title></circle>');
    }});
    o.push("</g>");
    svg.innerHTML = o.join("");
  }}
  const setRange = (a, b) => {{ x0 = Math.max(0, Math.round(a / 1000) * 1000); x1 = Math.min(+toIn.max, Math.round(b / 1000) * 1000); draw(); }};
  document.getElementById("zoom-poc").onclick = () => setRange(0, Math.ceil(D.pocMax * 1.1 / 1000) * 1000);
  document.getElementById("zoom-100k").onclick = () => setRange(0, 100000);
  document.getElementById("zoom-all").onclick = () => setRange(0, +toIn.max);
  fromIn.oninput = () => setRange(Math.min(+fromIn.value, x1 - 2000), x1);
  toIn.oninput = () => setRange(x0, Math.max(+toIn.value, x0 + 2000));
  const stepAt = ev => {{ const r = svg.getBoundingClientRect(); const px = (ev.clientX - r.left) / r.width * W; return x0 + (px - L) / (W - L - R) * (x1 - x0); }};
  svg.addEventListener("wheel", ev => {{
    ev.preventDefault();
    const at = stepAt(ev), f = ev.deltaY > 0 ? 1.25 : 0.8;
    setRange(at - (at - x0) * f, at + (x1 - at) * f);
  }}, {{ passive: false }});
  let drag = null;
  svg.addEventListener("pointerdown", ev => {{ drag = {{ x: ev.clientX, a: x0, b: x1 }}; svg.setPointerCapture(ev.pointerId); svg.style.cursor = "grabbing"; }});
  svg.addEventListener("pointermove", ev => {{
    if (!drag) return;
    const r = svg.getBoundingClientRect();
    const dx = (ev.clientX - drag.x) / r.width * W / (W - L - R) * (drag.b - drag.a);
    let a = drag.a - dx, b = drag.b - dx;
    if (a < 0) {{ b -= a; a = 0; }}
    if (b > +toIn.max) {{ a -= b - +toIn.max; b = +toIn.max; }}
    setRange(a, b);
  }});
  const end = () => {{ drag = null; svg.style.cursor = "grab"; }};
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  svg.addEventListener("dblclick", () => setRange(0, +toIn.max));
  draw();
}})();
</script>'''
open(OUT, "w").write(page)
print("wrote", os.path.normpath(OUT), "series:", ", ".join(f"{s['name']}→{s['points'][-1][0]}" for s in series))
