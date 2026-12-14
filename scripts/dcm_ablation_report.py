#!/usr/bin/env python3
"""Ablation map report: a self-contained page (plus data.json beside it) and ablation.md from one
`--ablation-map` run folder (NETWORK_ABLATION_MAP_PLAN.md, phase 5).

Reads only the run's manifest.json, units.jsonl and breakdowns.jsonl (category cells); every statistic comes from
the app's AblationSummary, never recomputed here.

    scripts/dcm_ablation_report.py <run folder> --out <new folder> [--title <name>]
"""
import argparse
import json
import math
import os
import sys

CATEGORY_LABELS = {
    "lichessMateIn1": "Mate in 1", "lichessMateIn2": "Mate in 2", "lichessFork": "Fork", "lichessPin": "Pin",
    "lichessSkewer": "Skewer", "lichessDiscoveredAttack": "Discovered attack", "lichessHangingPiece": "Hanging piece",
    "lichessDeflection": "Deflection", "lichessSacrifice": "Sacrifice", "lichessPromotion": "Promotion",
    "lichessOpening": "Opening", "lichessMiddlegame": "Middlegame", "lichessEndgame": "Endgame",
}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_data(run):
    manifest = json.load(open(os.path.join(run, "manifest.json")))
    units = load_jsonl(os.path.join(run, "units.jsonl"))
    breakdowns = {(b["unit"], b["method"]): b for b in load_jsonl(os.path.join(run, "breakdowns.jsonl"))}
    categories = sorted({c["key"] for b in breakdowns.values() for c in b["cells"] if c["kind"] == "category"})
    sites = []
    site_index = {}
    passes = []
    for u in units:
        site = u["site"]
        if site not in site_index:
            site_index[site] = len(sites)
            sites.append({"id": site, "units": 0})
        cells = {c["key"]: c for c in breakdowns[(u["unit"], u["method"])]["cells"] if c["kind"] == "category"}
        passes.append({
            "unit": u["unit"], "site": site, "index": u["index"], "method": u["method"],
            "dSolved": u["deltaSolved"], "lost": u["lost"], "gained": u["gained"], "p": u["mcnemarP"],
            "dPElo": u.get("deltaPElo"), "ci": u.get("deltaPEloInterval"),
            "dNLL": u["meanDeltaNLL"], "value": u["value"]["meanDelta"],
            "cat": [round(cells[k]["deltaSolveRate"], 5) if k in cells else None for k in categories],
            "flag": [bool(cells[k]["flagged"]) if k in cells else False for k in categories],
            "spec": [s["category"] for s in u["specialists"]],
        })
    for s in sites:
        s["units"] = max([p["index"] for p in passes if p["site"] == s["id"] and p["index"] is not None], default=-1) + 1
    # Exemplars of the 25 most costly single units per method (when the run recorded them).
    exemplars = {}
    for method in manifest["methods"]:
        ranked = sorted((p for p in passes if p["method"] == method and p["index"] is not None), key=lambda p: p["dSolved"])[:25]
        for p in ranked:
            path = os.path.join(run, "exemplars", f"{p['unit']}.{method}.json")
            if os.path.exists(path):
                e = json.load(open(path))
                exemplars[f"{p['unit']}.{method}"] = [
                    {"id": x.get("puzzleID"), "rating": x.get("rating"), "move": x["rightMove"],
                     "ranks": [x["intactRank"], x["ablatedRank"]],
                     "intact": [f"{m['uci']} {m['prob']*100:.0f}%" for m in x["intactTop"][:3]],
                     "ablated": [f"{m['uci']} {m['prob']*100:.0f}%" for m in x["ablatedTop"][:3]]}
                    for x in e["costed"][:5]]
    intact = units[0]["intactSolved"] if units else None
    return {
        "model": manifest["model_id"], "modelPath": os.path.basename(manifest["model_path"]),
        "architecture": manifest["architecture"], "build": manifest["build"],
        "set": manifest["set"], "methods": manifest["methods"],
        "intactSolved": intact, "intactVsProduction": intact_vs_production(run, manifest),
        "categories": categories, "categoryLabels": [CATEGORY_LABELS.get(c, c) for c in categories],
        "sites": sites, "passes": passes, "exemplars": exemplars,
    }


def intact_vs_production(run, manifest):
    """The intact pass's agreement with production: one manifest entry for a run
    with one network, or (one network per site) the worst site's
    `passes/intact.<site>.json`, with every site's count kept."""
    if "intact_vs_production" in manifest:
        return manifest["intact_vs_production"]
    folder = os.path.join(run, "passes")
    per_site = [json.load(open(os.path.join(folder, name)))
                for name in sorted(os.listdir(folder)) if name.startswith("intact.") and name.endswith(".json")]
    if not per_site:
        raise SystemExit(f"{run}: no intact agreement (neither manifest intact_vs_production nor passes/intact.*.json)")
    worst = max(per_site, key=lambda e: (e["solve_differences"], e["max_nll_difference"]))
    return {"solve_differences": worst["solve_differences"], "max_nll_difference": worst["max_nll_difference"],
            "worst_site": worst["site"], "sites": {e["site"]: e["solve_differences"] for e in per_site}}


def fmt_p(p):
    return "<1e-300" if p == 0 else (f"{p:.2g}" if p < 0.001 else f"{p:.3f}")


def markdown(data, title):
    lines = [f"# {title}", "",
             f"Model {data['model']} (`{data['modelPath']}`), set {data['set']['id']} ({data['set']['puzzles']:,} puzzles), "
             f"intact {data['intactSolved']:,} solved, build {data['build']}. Intact pass vs production: "
             f"{data['intactVsProduction']['solve_differences']} puzzles differ.", "",
             "## Whole sites", "", "| unit | method | delta solved | delta pElo (95% interval) | McNemar p |", "|---|---|---:|---|---:|"]
    for p in data["passes"]:
        if p["index"] is None:
            ci = p["ci"]
            pelo = f"{p['dPElo']:+.0f} ({ci['low']:+.0f} to {ci['high']:+.0f})" if p["dPElo"] is not None and ci else "n/a"
            lines.append(f"| {p['unit']} | {p['method']} | {p['dSolved']:+,} | {pelo} | {fmt_p(p['p'])} |")
    lines += ["", "## Most costly units (top 30 by delta solved)", "",
              "| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |",
              "|---|---|---:|---:|---:|---|---:|"]
    channel = [p for p in data["passes"] if p["index"] is not None]
    for p in sorted(channel, key=lambda p: p["dSolved"])[:30]:
        ci = p["ci"]
        pelo = f"{p['dPElo']:+.0f} ({ci['low']:+.0f} to {ci['high']:+.0f})" if p["dPElo"] is not None and ci else "n/a"
        lines.append(f"| {p['unit']} | {p['method']} | {p['dSolved']:+,} | {p['lost']:,} | {p['gained']:,} | {pelo} | {fmt_p(p['p'])} |")
    by = {}
    for p in channel:
        by.setdefault(p["unit"], {})[p["method"]] = p
    offsets = [(u, m["zero"], m["mean"]) for u, m in by.items() if "zero" in m and "mean" in m
               and m["zero"]["dSolved"] <= -100 and abs(m["mean"]["dSolved"]) < 0.25 * abs(m["zero"]["dSolved"])]
    lines += ["", "## Constant-offset units (zero costs 100+, mean costs under a quarter of that)", "",
              "| unit | zero: delta solved | mean: delta solved |", "|---|---:|---:|"]
    for u, z, m in sorted(offsets, key=lambda t: t[1]["dSolved"]):
        lines.append(f"| {u} | {z['dSolved']:+,} | {m['dSolved']:+,} |")
    return "\n".join(lines) + "\n"


PAGE = r"""<title>__TITLE__</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>
/* Layout: a lab notebook for one network: run facts, then one heat strip per site (categories x units), then ranked tables. */
:root {
  --bg: #f6f7f5; --panel: #ffffff; --fg: #1d2421; --muted: #5c6763; --rule: #d9dedb;
  --cost: #c2410c; --gain: #1d6fa5; --neutral: #e7eae8; --accent: #2f6b57;
  --display: "Fraunces", Georgia, serif; --body: "IBM Plex Sans", system-ui, sans-serif; --mono: "IBM Plex Mono", ui-monospace, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121614; --panel: #1a201d; --fg: #e3e8e5; --muted: #98a39e; --rule: #2c3531;
  --cost: #f0844c; --gain: #5aa9de; --neutral: #2a312e; --accent: #7cc2a6; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #121614; --panel: #1a201d; --fg: #e3e8e5; --muted: #98a39e; --rule: #2c3531;
  --cost: #f0844c; --gain: #5aa9de; --neutral: #2a312e; --accent: #7cc2a6; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font-family: var(--body); line-height: 1.5;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 24px 48px; }
main { max-width: 1180px; margin: 0 auto; display: grid; gap: 28px; }
h1 { font-family: var(--display); font-size: 2rem; margin: 0; text-wrap: balance; }
h2 { font-size: 1.05rem; margin: 0 0 8px; letter-spacing: .02em; }
.facts { display: flex; flex-wrap: wrap; gap: 8px 24px; color: var(--muted); font-size: .9rem; }
.facts b { color: var(--fg); font-weight: 500; font-variant-numeric: tabular-nums; }
.controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.seg button { font: inherit; padding: 4px 12px; border: 1px solid var(--rule); background: var(--panel); color: var(--fg); cursor: pointer; }
.seg button:first-child { border-radius: 6px 0 0 6px; } .seg button:last-child { border-radius: 0 6px 6px 0; }
.seg button[aria-pressed="true"] { background: var(--accent); color: var(--bg); border-color: var(--accent); }
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.legend { display: flex; align-items: center; gap: 8px; font-size: .8rem; color: var(--muted); }
.legend canvas { width: 160px; height: 10px; border-radius: 2px; }
.site { background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; min-width: 0; }
.site header { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: .9rem; margin-bottom: 6px; }
.site header span { color: var(--muted); font-variant-numeric: tabular-nums; }
.strip { display: grid; grid-template-columns: 120px minmax(0, 1fr); gap: 0 8px; align-items: start; }
.labels { font-size: .72rem; color: var(--muted); display: grid; }
.labels div { height: 12px; line-height: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.strip canvas { width: 100%; image-rendering: pixelated; cursor: crosshair; display: block; }
#tip { position: fixed; pointer-events: none; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px;
  padding: 6px 9px; font-size: .78rem; font-family: var(--mono); box-shadow: 0 4px 16px rgb(0 0 0 / .12); z-index: 5; max-width: 320px; }
.tables { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; }
.tablewrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 10px 12px; min-width: 0; }
table { border-collapse: collapse; width: 100%; font-size: .82rem; }
th, td { text-align: right; padding: 3px 8px; border-bottom: 1px solid var(--rule); font-variant-numeric: tabular-nums; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; font-family: var(--mono); }
th { color: var(--muted); font-weight: 500; }
.neg { color: var(--cost); } .pos { color: var(--gain); }
a { color: var(--accent); } a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.note { color: var(--muted); font-size: .85rem; max-width: 70ch; }
</style>
<main>
  <div>
    <h1>__TITLE__</h1>
    <div class="facts" id="facts"></div>
  </div>
  <p class="note">Each strip is one ablation site. Columns are its units (channels or hidden units), rows are the puzzle categories.
  Color is the change in solve rate when that unit is removed: orange where the network loses puzzles, blue where it gains, grey where nothing moves.
  Zero replaces the unit with 0; mean replaces it with its average over 16,384 training positions, so a unit that only carries a constant offset costs little under mean.</p>
  <div class="controls">
    <div class="seg" role="group" aria-label="Ablation method"><button id="m-zero" aria-pressed="true">Zero</button><button id="m-mean" aria-pressed="false">Mean</button></div>
    <div class="legend"><span>-20 pts</span><canvas id="legend" width="160" height="10"></canvas><span>+20 pts</span></div>
  </div>
  <div id="sites" style="display:grid; gap:14px"></div>
  <div class="tables">
    <div class="tablewrap"><h2>Whole sites</h2><table id="whole"></table></div>
    <div class="tablewrap"><h2>Most costly units</h2><table id="costly"></table></div>
    <div class="tablewrap" style="grid-column: 1 / -1"><h2>What the most costly units break</h2><p class="note" style="margin:0 0 6px">For each of the most costly units, the five puzzles it costs most: the right move, its rank intact and ablated, and the network's top three moves each way. Puzzle ids link to Lichess.</p><table id="exemplars"></table></div>
    <div class="tablewrap"><h2>Constant-offset units</h2><p class="note" style="margin:0 0 6px">Zero costs 100 or more; mean costs under a quarter of that.</p><table id="offsets"></table></div>
  </div>
</main>
<div id="tip" hidden></div>
<script>
const LIMIT = 0.20;
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function mix(a, b, t) {
  const pa = a.match(/\w\w/g).map(h => parseInt(h, 16)), pb = b.match(/\w\w/g).map(h => parseInt(h, 16));
  return `rgb(${pa.map((v, i) => Math.round(v + (pb[i] - v) * t)).join(",")})`;
}
function color(delta) {
  if (delta === null) return css("--bg");
  const t = Math.min(1, Math.abs(delta) / LIMIT);
  return mix(css("--neutral").slice(1), (delta < 0 ? css("--cost") : css("--gain")).slice(1), Math.sqrt(t));
}
const fmt = (v, d = 0) => (v > 0 ? "+" : "") + v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtP = p => p === 0 ? "<1e-300" : p < 0.001 ? p.toExponential(1) : p.toFixed(3);
let data, method = "zero";
const tip = document.getElementById("tip");

function drawLegend() {
  const c = document.getElementById("legend"), g = c.getContext("2d");
  for (let x = 0; x < 160; x++) { g.fillStyle = color((x / 159 * 2 - 1) * LIMIT); g.fillRect(x, 0, 1, 10); }
}

function render() {
  const root = document.getElementById("sites");
  root.innerHTML = "";
  const rows = data.categories.length;
  for (const site of data.sites) {
    const passes = data.passes.filter(p => p.site === site.id && p.method === method && p.index !== null);
    if (!passes.length) continue;
    const box = document.createElement("section"); box.className = "site";
    const worst = passes.reduce((a, b) => (a.dSolved < b.dSolved ? a : b));
    const costly = passes.filter(p => p.dSolved <= -20).length;
    box.innerHTML = `<header><b>${site.id}</b><span>${passes.length} units · ${costly} cost 20+ puzzles · worst ${worst.unit.split(".").pop()} ${fmt(worst.dSolved)}</span></header>`;
    const strip = document.createElement("div"); strip.className = "strip";
    const labels = document.createElement("div"); labels.className = "labels";
    labels.innerHTML = data.categoryLabels.map(l => `<div>${l}</div>`).join("");
    const canvas = document.createElement("canvas");
    canvas.width = site.units; canvas.height = rows;
    canvas.style.height = `${rows * 12}px`;
    const g = canvas.getContext("2d");
    for (const p of passes) for (let r = 0; r < rows; r++) { g.fillStyle = color(p.cat[r]); g.fillRect(p.index, r, 1, 1); }
    canvas.addEventListener("mousemove", e => {
      const rect = canvas.getBoundingClientRect();
      const i = Math.floor((e.clientX - rect.left) / rect.width * site.units), r = Math.floor((e.clientY - rect.top) / rect.height * rows);
      const p = passes.find(q => q.index === i);
      if (!p || r < 0 || r >= rows) { tip.hidden = true; return; }
      const v = p.cat[r];
      tip.innerHTML = `${p.unit} · ${method}<br>${data.categoryLabels[r]}: ${v === null ? "no puzzles" : fmt(v * 100, 1) + " pts"}${p.flag[r] ? " (flagged)" : ""}<br>overall ${fmt(p.dSolved)} puzzles (lost ${p.lost}, gained ${p.gained}), p ${fmtP(p.p)}`;
      tip.hidden = false;
      tip.style.left = Math.min(e.clientX + 14, innerWidth - 330) + "px"; tip.style.top = (e.clientY + 14) + "px";
    });
    canvas.addEventListener("mouseleave", () => { tip.hidden = true; });
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${site.id}: change in solve rate per unit and category, ${method} ablation`);
    strip.append(labels, canvas); box.append(strip); root.append(box);
  }
  const pelo = p => p.dPElo === null || !p.ci ? "n/a" : `${fmt(p.dPElo)} (${fmt(p.ci.low)} to ${fmt(p.ci.high)})`;
  const cls = v => v < 0 ? "neg" : v > 0 ? "pos" : "";
  document.getElementById("whole").innerHTML = "<tr><th>Unit</th><th>Δ solved</th><th>Δ pElo (95%)</th></tr>" +
    data.passes.filter(p => p.index === null && p.method === method).map(p =>
      `<tr><td>${p.unit}</td><td class="${cls(p.dSolved)}">${fmt(p.dSolved)}</td><td>${pelo(p)}</td></tr>`).join("");
  document.getElementById("costly").innerHTML = "<tr><th>Unit</th><th>Δ solved</th><th>Δ pElo (95%)</th><th>p</th></tr>" +
    data.passes.filter(p => p.index !== null && p.method === method).sort((a, b) => a.dSolved - b.dSolved).slice(0, 25).map(p =>
      `<tr><td>${p.unit}</td><td class="${cls(p.dSolved)}">${fmt(p.dSolved)}</td><td>${pelo(p)}</td><td>${fmtP(p.p)}</td></tr>`).join("");
  const ex = data.exemplars || {};
  const rowsEx = data.passes.filter(p => p.index !== null && p.method === method).sort((a, b) => a.dSolved - b.dSolved).slice(0, 25)
    .flatMap(p => (ex[p.unit + "." + method] || []).map((x, i) =>
      `<tr><td>${i === 0 ? p.unit : ""}</td><td>${x.id ? `<a href="https://lichess.org/training/${x.id}" target="_blank" rel="noopener">${x.id}</a>` : "?"}</td><td>${x.rating ?? ""}</td><td>${x.move}</td><td>${x.ranks[0]} → ${x.ranks[1]}</td><td style="text-align:left">${x.intact.join(", ")}</td><td style="text-align:left">${x.ablated.join(", ")}</td></tr>`));
  document.getElementById("exemplars").innerHTML = rowsEx.length
    ? "<tr><th>Unit</th><th>Puzzle</th><th>Rating</th><th>Right move</th><th>Rank</th><th style='text-align:left'>Intact top 3</th><th style='text-align:left'>Ablated top 3</th></tr>" + rowsEx.join("")
    : "<tr><td>This run recorded no exemplars.</td></tr>";
  const by = {};
  for (const p of data.passes) if (p.index !== null) (by[p.unit] ??= {})[p.method] = p;
  const offsets = Object.entries(by).filter(([, m]) => m.zero && m.mean && m.zero.dSolved <= -100 && Math.abs(m.mean.dSolved) < 0.25 * Math.abs(m.zero.dSolved))
    .sort((a, b) => a[1].zero.dSolved - b[1].zero.dSolved);
  document.getElementById("offsets").innerHTML = "<tr><th>Unit</th><th>Zero</th><th>Mean</th></tr>" +
    offsets.map(([u, m]) => `<tr><td>${u}</td><td class="${cls(m.zero.dSolved)}">${fmt(m.zero.dSolved)}</td><td class="${cls(m.mean.dSolved)}">${fmt(m.mean.dSolved)}</td></tr>`).join("");
}

function setMethod(m) {
  method = m;
  for (const id of ["zero", "mean"]) document.getElementById("m-" + id).setAttribute("aria-pressed", String(id === m));
  render();
}

fetch("data.json").then(r => r.json()).then(d => {
  data = d;
  document.getElementById("facts").innerHTML =
    `<span>Model <b>${d.model}</b></span><span>Set <b>${d.set.id}</b> · <b>${d.set.puzzles.toLocaleString()}</b> puzzles</span>` +
    `<span>Intact <b>${d.intactSolved.toLocaleString()}</b> solved</span><span>Passes <b>${d.passes.length.toLocaleString()}</b></span>` +
    `<span>Intact vs production <b>${d.intactVsProduction.solve_differences}</b> puzzles differ</span>`;
  if (!d.methods.includes("mean")) document.getElementById("m-mean").disabled = true;
  drawLegend(); render();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawLegend(); render(); });
  new MutationObserver(() => { drawLegend(); render(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
});
document.getElementById("m-zero").addEventListener("click", () => setMethod("zero"));
document.getElementById("m-mean").addEventListener("click", () => setMethod("mean"));
</script>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"refusing: {args.out} exists")
    data = build_data(args.run)
    title = args.title or f"{data['model']} ablation map"
    os.makedirs(args.out)
    with open(os.path.join(args.out, "data.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    with open(os.path.join(args.out, "index.html"), "w") as f:
        f.write(PAGE.replace("__TITLE__", title))
    with open(os.path.join(args.out, "ablation.md"), "w") as f:
        f.write(markdown(data, title))
    print(os.path.join(args.out, "index.html"))


if __name__ == "__main__":
    main()
