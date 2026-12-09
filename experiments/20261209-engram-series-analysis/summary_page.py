#!/usr/bin/env python3
"""Writes experiments/summaries/E-0031_2026-12-04_engram-memory-series.html from analysis.json (via report.py's
numbers), then the caller runs summaries/build.py. Usage: summary_page.py"""
import html, json, os, sys
X = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]
import report as R   # computes stats; also rewrites report.html (same inputs, same bytes)
E = html.escape
OUT = os.path.join(X, "..", "summaries", "E-0031_2026-12-04_engram-memory-series.html")
TAKE = ("Directional-ray Engram memories are used (mostly the file rays) but the trunk learns correspondingly less, "
        "so no Engram run beats R-mxrv at equal steps; the hashed tables themselves barely train.")
rows = ""
for r in R.ALL:
    s = R.stats[r]; v = s["vio"]
    rows += (f"<tr><td>{E(R.NAME[r])}</td><td class=n>{s['last']['step']:,}</td><td class=n>{R.f1(s['d_mx_late'])}</td>"
             f"<td class=n>{R.f1(v['d_pelo'])} {R.pm(v['d_pelo_se'])}</td><td class=n>{R.f1(s['rel_late'])}</td>"
             f"<td class=n>{R.f1(s['trunk_late'])}</td></tr>")
series = []
for r in R.RAYS:
    p, _ = R.band_series(r, "intact_vs_off")
    series.append({"name": R.NAME[r], "points": p})
chart = json.dumps({"x": {"label": "trainer step"}, "y": {"label": "pElo, memory on minus off"}, "series": series})
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="dcm-id" content="E-0031">
<meta name="dcm-date" content="2026-12-04">
<meta name="dcm-title" content="Engram memory series: POC-B to H and directional rays">
<meta name="dcm-status" content="running">
<meta name="dcm-tags" content="architecture, engram, ablation">
<meta name="dcm-takeaway" content="{E(TAKE)}">
<meta name="dcm-related" content="">
<meta name="dcm-superseded-by" content="">
<title>E-0031 · Engram memory series: POC-B to H and directional rays</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<main>
<nav class="dcm-nav"></nav>
<header class="exp">
<div class="exp-id"><span>E-0031</span><span>2026-12-04</span><span class="status running">running</span></div>
<h1>Engram memory series: POC-B to H and directional rays</h1>
<div class="tags"><span class="tag">architecture</span><span class="tag">engram</span><span class="tag">ablation</span></div>
</header>
<section>
<h2>Question</h2>
<p>Does an Engram branch (hashed per-square lookup tables, projected and gated into the trunk) make R-mxrv's 5×3×3@128 network stronger at equal training, and which keys carry any benefit?</p>
</section>
<section>
<h2>Setup</h2>
<dl class="setup">
<dt>Runs / models</dt><dd>Ten grafts of R-mxrv's step-0 model <code>20261201-3-MxRV</code>: POC-B to H (3×3-patch keys, 2²⁰-row tables; <code>20261204-engram-poc-*</code>), Rays and Rays-tall (rank/file/diagonal/antidiagonal ray keys after block 5; <code>20261207-mxrv-rays-step0-all</code>, <code>20261208-mxrv-rays-tall-step0-all</code>), Early rays-tall (after block 2; <code>20261209-mxrv-early-rays-tall-step0-all</code>, still training). Baseline R-mxrv (<code>20261201-mxrv-elite-unlik</code>).</dd>
<dt>Build</dt><dd>Frozen builds DCM-2826, 2848, 2861, 2870 (POCs), DCM-2896-036c2a81 (rays).</dd>
<dt>Data</dt><dd>Corpus <code>20260704-215145-op24Gp</code>, R-mxrv's seed and parameters; every run's batch hashes equal R-mxrv's. Probe: large Lichess set, 90,378 puzzles.</dd>
<dt>Method</dt><dd>Every checkpoint probed intact and with all tables zeroed (memory off); each feature set dropped / kept alone every 10,000 steps. Paired statistics on per-puzzle results.</dd>
</dl>
</section>
<section>
<h2>Findings</h2>
<div class="tablebox"><table>
<caption>Last whole-thousand checkpoint per run; "last 10k" = mean over the run's last 10,000 steps; pElo on the large set.</caption>
<thead><tr><th>run</th><th class="n">step</th><th class="n">vs R-mxrv, last 10k</th><th class="n">on − off, last ckpt (95%)</th><th class="n">on − off, last 10k</th><th class="n">off − R-mxrv, last 10k</th></tr></thead>
<tbody>{rows}</tbody>
</table></div>
<figure class="chart">
<script type="application/json">{chart}</script>
<figcaption>Ray runs: pElo with the memory on minus the same network with its tables zeroed, every 1,000 steps.</figcaption>
</figure>
</section>
<section>
<h2>Interpretation</h2>
<p>The ray memories are used: memory on beats off at nearly every checkpoint, by 4–7 pElo late, and zeroing only the file rays costs about as much as zeroing all four directions. Their memory-off trunks run 4–11 pElo below R-mxrv, so the net result is level with R-mxrv (within the ±8 pElo trajectory drift measured on runs whose memory does nothing). Patch memories were useless or slightly harmful. Table rows stay at their initial values (row-norm change below 0.001), so the branch reads fixed random codes. One seed per configuration; puzzles only, no games.</p>
</section>
<section>
<h2>Takeaway</h2>
<p class="takeaway">{E(TAKE)}</p>
</section>
<section>
<h2>Artifacts</h2>
<ul class="artifacts">
<li><a href="../20261209-engram-series-analysis/README.md">experiments/20261209-engram-series-analysis/</a> — scripts, probe summaries, analysis.json, report.html (published as https://claude.ai/artifact/AaMq6FqoZbU9JHQgPE5hMX).</li>
</ul>
</section>
<section>
<h2>Related</h2>
<div id="related"></div>
</section>
<nav class="dcm-nav"></nav>
</main>
<script src="experiments.js"></script>
<script src="summaries.js"></script>
</body>
</html>
"""
with open(OUT, "x") as f:
    f.write(page)
print("wrote", OUT)
