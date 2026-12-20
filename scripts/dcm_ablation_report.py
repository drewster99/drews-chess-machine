#!/usr/bin/env python3
"""Ablation map report: a self-contained page (plus data.json beside it) and ablation.md from one
`--ablation-map` run folder (NETWORK_ABLATION_MAP_PLAN.md, phase 5).

Reads only the run's manifest.json, units.jsonl, breakdowns.jsonl (category cells), the intact agreements
(passes/intact.<site>.json, or the manifest's intact_vs_production for a run with one network), the reference sample
(the manifest's reference_sample, or reference_sample.json beside it) and exemplars/; every statistic comes from the
app's AblationSummary, never recomputed here. Each unit is compared with its own site's intact pass, so the intact
solve count is reported per site.

    scripts/dcm_ablation_report.py <run folder> --out <new folder> [--title <name>]
"""
import argparse
import html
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



def category_specialist(specialist):
    """The category a specialist names, or None for a tag or rating-band specialist.

    Summaries from insight-plan phase 2 on write {kind, key}; earlier ones wrote {category} and had
    category specialists only.
    """
    if "kind" in specialist:
        return specialist["key"] if specialist["kind"] == "category" else None
    return specialist["category"]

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
            # R6 spatial units (a rank, file or square cut) carry their cut; every other unit has none.
            "spatial": u.get("spatial"),
            "dSolved": u["deltaSolved"], "lost": u["lost"], "gained": u["gained"], "p": u["mcnemarP"],
            "dPElo": u.get("deltaPElo"), "ci": u.get("deltaPEloInterval"),
            "dNLL": u["meanDeltaNLL"], "value": u["value"]["meanDelta"],
            # The value output's change over the puzzle positions: the only thing a value-head unit can move, since
            # a puzzle is scored by the policy head's top move.
            "valueAbs": u["value"]["meanAbsoluteDelta"], "valueP": u["value"]["wilcoxonP"],
            # ST4: a cell under 30 puzzles (the summary's `small`) shows its count only, never a colour.
            "cat": [round(cells[k]["deltaSolveRate"], 5) if k in cells and not cells[k]["small"] else None
                    for k in categories],
            "n": [cells[k]["puzzles"] if k in cells else 0 for k in categories],
            "flag": [bool(cells[k]["flagged"]) if k in cells else False for k in categories],
            "spec": [category_specialist(s) for s in u["specialists"] if category_specialist(s) is not None],
        })
    # Each pass's column in its site's strip: its channel index, or, for an R6 spatial unit, the unit's place
    # among the site's spatial units in run order (null for whole sites and groups).
    spatial_columns = {}
    for p in passes:
        if p["spatial"]:
            spatial_columns.setdefault(p["site"], {}).setdefault(p["unit"], len(spatial_columns.get(p["site"], {})))
    for p in passes:
        p["col"] = p["index"] if p["index"] is not None else spatial_columns.get(p["site"], {}).get(p["unit"])
    for s in sites:
        here = [p for p in passes if p["site"] == s["id"] and p["col"] is not None]
        # Units the map measured at the site (channels or R6 cuts; 0 for a site mapped whole only), and the strip's
        # width: one column per channel index (a partial map leaves the unmapped channels blank) or per cut.
        s["units"] = len({p["unit"] for p in here})
        s["columns"] = max((p["col"] for p in here), default=-1) + 1
    # Exemplars of the 25 most costly single units per method (when the run recorded them).
    exemplars = {}
    for method in manifest["methods"]:
        ranked = sorted((p for p in passes if p["method"] == method and (p["index"] is not None or p["spatial"])),
                        key=lambda p: p["dSolved"])[:25]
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
    # Each site's intact solve count (every pass of a site carries its site's own).
    intact_by_site = {}
    for u in units:
        seen = intact_by_site.setdefault(u["site"], u["intactSolved"])
        if seen != u["intactSolved"]:
            raise SystemExit(f"{run}: site {u['site']} has passes against different intact counts ({seen}, {u['intactSolved']})")
    for s in sites:
        s["intactSolved"] = intact_by_site[s["id"]]
    return {
        "model": manifest["model_id"], "modelPath": os.path.basename(manifest["model_path"]),
        "architecture": manifest["architecture"], "build": manifest["build"],
        "set": manifest["set"], "methods": manifest["methods"],
        "intactBySite": intact_by_site, "intactVsProduction": intact_vs_production(run, manifest, set(intact_by_site)),
        "reference": reference_sample(run, manifest),
        "categories": categories, "categoryLabels": [CATEGORY_LABELS.get(c, c) for c in categories],
        "sites": sites, "passes": passes, "exemplars": exemplars,
        # The browser's rule (AblationBrowserModel): a spatial map opens on mean where it ran mean (a zeroed rank at a
        # convolution site adds an artificial edge), else on the run's first method.
        "defaultMethod": "mean" if any(p["spatial"] and p["method"] == "mean" for p in passes) else manifest["methods"][0],
    }


def intact_vs_production(run, manifest, mapped_sites):
    """The intact pass's agreement with production: one manifest entry for a run
    with one network, or (one network per site) the worst of the mapped sites'
    `passes/intact.<site>.json`, with every mapped site's count kept. A site the
    run skipped (its intact pass differed from production, no passes) is listed
    apart and never the worst site of the map."""
    if "intact_vs_production" in manifest:
        return dict(manifest["intact_vs_production"], skipped={})
    folder = os.path.join(run, "passes")
    per_site = [json.load(open(os.path.join(folder, name)))
                for name in sorted(os.listdir(folder)) if name.startswith("intact.") and name.endswith(".json")]
    mapped = [e for e in per_site if e["site"] in mapped_sites]
    missing = sorted(mapped_sites - {e["site"] for e in mapped})
    if missing:
        raise SystemExit(f"{run}: no intact agreement for mapped site(s) {', '.join(missing)}")
    if not mapped:
        raise SystemExit(f"{run}: no mapped site (units.jsonl is empty)")
    worst = max(mapped, key=lambda e: (e["solve_differences"], e["max_nll_difference"]))
    return {"solve_differences": worst["solve_differences"], "max_nll_difference": worst["max_nll_difference"],
            "worst_site": worst["site"], "sites": {e["site"]: e["solve_differences"] for e in mapped},
            "skipped": {e["site"]: e["solve_differences"] for e in per_site if e["site"] not in mapped_sites}}


def reference_sample(run, manifest):
    """The mean-ablation reference sample as the run recorded it (positions used, corpus), or None for a run that
    recorded none (zero ablation only)."""
    sample = manifest.get("reference_sample")
    path = os.path.join(run, "reference_sample.json")
    if sample is None and os.path.exists(path):
        sample = json.load(open(path))
    if sample is None:
        if "mean" in manifest["methods"]:
            raise SystemExit(f"{run}: a mean-ablation run without a recorded reference sample")
        return None
    used = sample["used"]
    if isinstance(used, bool):
        # Maps 1-3 recorded `used: true` beside `requested`; their build refused a sample short of the request, so
        # the count is the request.
        if not used:
            raise SystemExit(f"{run}: the reference sample is recorded as not used")
        used = sample["requested"]
    return {"positions": used, "corpus": sample.get("corpus_id")}


def intact_text(data):
    """The intact solve count: one number when every mapped site's intact pass agrees, else the range."""
    counts = sorted(set(data["intactBySite"].values()))
    if len(counts) == 1:
        return f"{counts[0]:,}"
    return f"{counts[0]:,} to {counts[-1]:,} (per site)"


def pelo_text(p):
    """Delta pElo with its interval; the point estimate alone when the interval is unavailable."""
    if p["dPElo"] is None:
        return "n/a"
    ci = p["ci"]
    return f"{p['dPElo']:+.0f} ({ci['low']:+.0f} to {ci['high']:+.0f})" if ci else f"{p['dPElo']:+.0f} (interval n/a)"


def fmt_p(p):
    return "<1e-300" if p == 0 else (f"{p:.2g}" if p < 0.001 else f"{p:.3f}")


def markdown(data, title):
    agreement = data["intactVsProduction"]
    skipped = agreement.get("skipped") or {}
    lines = [f"# {title}", "",
             f"Model {data['model']} (`{data['modelPath']}`), set {data['set']['id']} ({data['set']['puzzles']:,} puzzles), "
             f"intact {intact_text(data)} solved, build {data['build']}. Intact pass vs production: "
             f"{agreement['solve_differences']} puzzles differ"
             + (f" (worst mapped site {agreement['worst_site']})" if "worst_site" in agreement else "") + "."
             + ("" if not skipped else " Skipped (intact pass differs from production): "
                + ", ".join(f"{k} ({v} puzzles)" for k, v in sorted(skipped.items())) + "."), "",
             "## Sites", "", "| site | units | intact solved |", "|---|---:|---:|"]
    for site in data["sites"]:
        lines.append(f"| {site['id']} | {site['units']:,} | {site['intactSolved']:,} |")
    lines += ["", "## Whole sites", "", "| unit | method | delta solved | delta pElo (95% interval) | McNemar p |", "|---|---|---:|---|---:|"]
    for p in data["passes"]:
        if p["index"] is None and not p["spatial"]:
            lines.append(f"| {p['unit']} | {p['method']} | {p['dSolved']:+,} | {pelo_text(p)} | {fmt_p(p['p'])} |")
    lines += ["", "## Most costly units (top 30 by delta solved)", "",
              "| unit | method | delta solved | lost | gained | delta pElo (95% interval) | McNemar p |",
              "|---|---|---:|---:|---:|---|---:|"]
    channel = [p for p in data["passes"] if p["index"] is not None or p["spatial"]]
    for p in sorted(channel, key=lambda p: p["dSolved"])[:30]:
        lines.append(f"| {p['unit']} | {p['method']} | {p['dSolved']:+,} | {p['lost']:,} | {p['gained']:,} | {pelo_text(p)} | {fmt_p(p['p'])} |")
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
#tip.pinned { pointer-events: auto; padding-right: 26px; }
#tip button { display: none; position: absolute; top: 3px; right: 4px; border: 0; background: none; color: var(--muted);
  font: inherit; font-size: .9rem; cursor: pointer; padding: 0 4px; }
#tip.pinned button { display: block; }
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
  Value-head sites (value.conv, value.fc1) cannot change a puzzle, which the policy head's top move scores; their strip shows the mean absolute change of the value output v = p<sub>win</sub> − p<sub>loss</sub> over the same positions instead (darker = larger).
  <span id="method-note"></span></p>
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
<div id="tip" hidden role="tooltip"><span id="tip-text"></span><button id="tip-close" type="button" aria-label="Close">×</button></div>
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
let data, method;
const tip = document.getElementById("tip"), tipText = document.getElementById("tip-text");
// The tip follows the browser's overlay rules (AblationOverlayState): hovering
// a cell previews it; clicking a cell pins it, and a pinned tip closes on
// Escape, a click outside it, its close button, or a click on another cell.
// An unpinned preview also hides on leaving the canvas and on scrolling, so it
// never sticks.
let pinnedCell = null;
function showTip(html, x, y) {
  tipText.innerHTML = html;
  tip.hidden = false;
  tip.style.left = Math.min(x + 14, innerWidth - 330) + "px"; tip.style.top = (y + 14) + "px";
}
function closeTip() { pinnedCell = null; tip.classList.remove("pinned"); tip.hidden = true; }
document.getElementById("tip-close").addEventListener("click", closeTip);
document.addEventListener("keydown", e => { if (e.key === "Escape") closeTip(); });
document.addEventListener("click", e => {
  if (!tip.hidden && !tip.contains(e.target) && !(e.target instanceof HTMLCanvasElement && e.target.dataset.cells)) closeTip();
});
addEventListener("scroll", () => { if (pinnedCell === null) tip.hidden = true; }, { passive: true });

function drawLegend() {
  const c = document.getElementById("legend"), g = c.getContext("2d");
  for (let x = 0; x < 160; x++) { g.fillStyle = color((x / 159 * 2 - 1) * LIMIT); g.fillRect(x, 0, 1, 10); }
}

// A value-head site cannot change a puzzle (the policy head's top move scores it), so its strip shows the one thing
// its units do change: the value output v = p_win − p_loss over the same positions, as mean |Δv| per unit.
function renderValueSite(root, box, site, passes) {
  const top = passes.reduce((a, b) => (a.valueAbs > b.valueAbs ? a : b));
  const max = top.valueAbs || 1;
  box.innerHTML = `<header><b>${site.id}</b><span>${passes.length} units · puzzles unchanged by construction (policy head scores them) · shown: value change · largest ${top.unit.slice(site.id.length + 1)} mean |Δv| ${top.valueAbs.toFixed(4)}</span></header>`;
  const strip = document.createElement("div"); strip.className = "strip";
  const labels = document.createElement("div"); labels.className = "labels";
  labels.innerHTML = "<div>mean |Δv|</div>";
  const canvas = document.createElement("canvas");
  canvas.width = site.columns; canvas.height = 1; canvas.style.height = "24px";
  const g = canvas.getContext("2d");
  for (const p of passes) { g.fillStyle = mix(css("--neutral").slice(1), css("--cost").slice(1), Math.sqrt(p.valueAbs / max)); g.fillRect(p.col, 0, 1, 1); }
  canvas.addEventListener("mousemove", e => {
    const rect = canvas.getBoundingClientRect();
    const i = Math.floor((e.clientX - rect.left) / rect.width * site.columns);
    const p = passes.find(q => q.col === i);
    if (!p) { tip.hidden = true; return; }
    showTip(`${p.unit} · ${method}<br>value v: mean |Δv| ${p.valueAbs.toFixed(4)}, mean Δv ${fmt(p.value, 4)}, Wilcoxon p ${fmtP(p.valueP)}<br>puzzles: ${fmt(p.dSolved)} (cannot change)`, e.clientX, e.clientY);
  });
  canvas.addEventListener("mouseleave", () => { if (pinnedCell === null) tip.hidden = true; });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `${site.id}: mean change in the value output per unit, ${method} ablation`);
  strip.append(labels, canvas); box.append(strip); root.append(box);
}

function render() {
  const root = document.getElementById("sites");
  closeTip();
  root.innerHTML = "";
  const rows = data.categories.length;
  for (const site of data.sites) {
    const passes = data.passes.filter(p => p.site === site.id && p.method === method && p.col !== null);
    if (!passes.length) continue;
    const box = document.createElement("section"); box.className = "site";
    if (site.id.startsWith("value.")) { renderValueSite(root, box, site, passes); continue; }
    const worst = passes.reduce((a, b) => (a.dSolved < b.dSolved ? a : b));
    const costly = passes.filter(p => p.dSolved <= -20).length;
    box.innerHTML = `<header><b>${site.id}</b><span>intact ${site.intactSolved.toLocaleString()} solved · ${passes.length} units · ${costly} cost 20+ puzzles · worst ${worst.unit.slice(site.id.length + 1)} ${fmt(worst.dSolved)}</span></header>`;
    const strip = document.createElement("div"); strip.className = "strip";
    const labels = document.createElement("div"); labels.className = "labels";
    labels.innerHTML = data.categoryLabels.map(l => `<div>${l}</div>`).join("");
    const canvas = document.createElement("canvas");
    canvas.width = site.columns; canvas.height = rows;
    canvas.style.height = `${rows * 12}px`;
    const g = canvas.getContext("2d");
    for (const p of passes) for (let r = 0; r < rows; r++) { g.fillStyle = color(p.cat[r]); g.fillRect(p.col, r, 1, 1); }
    canvas.dataset.cells = "1";
    const cellAt = e => {
      const rect = canvas.getBoundingClientRect();
      const i = Math.floor((e.clientX - rect.left) / rect.width * site.columns), r = Math.floor((e.clientY - rect.top) / rect.height * rows);
      const p = passes.find(q => q.col === i);
      if (!p || r < 0 || r >= rows) return null;
      const v = p.cat[r];
      return { key: `${site.id}|${p.unit}|${r}`,
               html: `${p.unit} · ${method}<br>${data.categoryLabels[r]}: ${p.n[r] === 0 ? "no puzzles" : v === null ? `${p.n[r]} puzzles (under 30: count only)` : fmt(v * 100, 1) + " pts"}${p.flag[r] ? " (flagged)" : ""}<br>overall ${fmt(p.dSolved)} puzzles (lost ${p.lost}, gained ${p.gained}), p ${fmtP(p.p)}` };
    };
    canvas.addEventListener("mousemove", e => {
      if (pinnedCell !== null) return;
      const cell = cellAt(e);
      if (!cell) { tip.hidden = true; return; }
      showTip(cell.html, e.clientX, e.clientY);
    });
    canvas.addEventListener("click", e => {
      const cell = cellAt(e);
      if (!cell) { closeTip(); return; }
      // Selecting another cell closes the pinned tip; the next click pins.
      if (pinnedCell !== null && pinnedCell !== cell.key) { closeTip(); return; }
      pinnedCell = cell.key;
      tip.classList.add("pinned");
      showTip(cell.html, e.clientX, e.clientY);
    });
    canvas.addEventListener("mouseleave", () => { if (pinnedCell === null) tip.hidden = true; });
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${site.id}: change in solve rate per unit and category, ${method} ablation`);
    strip.append(labels, canvas); box.append(strip); root.append(box);
  }
  const pelo = p => p.dPElo === null ? "n/a" : p.ci ? `${fmt(p.dPElo)} (${fmt(p.ci.low)} to ${fmt(p.ci.high)})` : `${fmt(p.dPElo)} (interval n/a)`;
  const cls = v => v < 0 ? "neg" : v > 0 ? "pos" : "";
  document.getElementById("whole").innerHTML = "<tr><th>Unit</th><th>Δ solved</th><th>Δ pElo (95%)</th></tr>" +
    data.passes.filter(p => p.index === null && !p.spatial && p.method === method).map(p =>
      `<tr><td>${p.unit}</td><td class="${cls(p.dSolved)}">${fmt(p.dSolved)}</td><td>${pelo(p)}</td></tr>`).join("");
  document.getElementById("costly").innerHTML = "<tr><th>Unit</th><th>Δ solved</th><th>Δ pElo (95%)</th><th>p</th></tr>" +
    data.passes.filter(p => (p.index !== null || p.spatial) && p.method === method).sort((a, b) => a.dSolved - b.dSolved).slice(0, 25).map(p =>
      `<tr><td>${p.unit}</td><td class="${cls(p.dSolved)}">${fmt(p.dSolved)}</td><td>${pelo(p)}</td><td>${fmtP(p.p)}</td></tr>`).join("");
  const ex = data.exemplars || {};
  const rowsEx = data.passes.filter(p => (p.index !== null || p.spatial) && p.method === method).sort((a, b) => a.dSolved - b.dSolved).slice(0, 25)
    .flatMap(p => (ex[p.unit + "." + method] || []).map((x, i) =>
      `<tr><td>${i === 0 ? p.unit : ""}</td><td>${x.id ? `<a href="https://lichess.org/training/${x.id}" target="_blank" rel="noopener">${x.id}</a>` : "?"}</td><td>${x.rating ?? ""}</td><td>${x.move}</td><td>${x.ranks[0]} → ${x.ranks[1]}</td><td style="text-align:left">${x.intact.join(", ")}</td><td style="text-align:left">${x.ablated.join(", ")}</td></tr>`));
  document.getElementById("exemplars").innerHTML = rowsEx.length
    ? "<tr><th>Unit</th><th>Puzzle</th><th>Rating</th><th>Right move</th><th>Rank</th><th style='text-align:left'>Intact top 3</th><th style='text-align:left'>Ablated top 3</th></tr>" + rowsEx.join("")
    : "<tr><td>This run recorded no exemplars.</td></tr>";
  const by = {};
  for (const p of data.passes) if (p.index !== null || p.spatial) (by[p.unit] ??= {})[p.method] = p;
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
  const counts = [...new Set(Object.values(d.intactBySite))].sort((a, b) => a - b);
  const intact = counts.length === 1 ? counts[0].toLocaleString()
    : `${counts[0].toLocaleString()} to ${counts[counts.length - 1].toLocaleString()} (per site)`;
  const skipped = Object.entries(d.intactVsProduction.skipped || {});
  document.getElementById("facts").innerHTML =
    `<span>Model <b>${d.model}</b></span><span>Set <b>${d.set.id}</b> · <b>${d.set.puzzles.toLocaleString()}</b> puzzles</span>` +
    `<span>Intact <b>${intact}</b> solved</span><span>Passes <b>${d.passes.length.toLocaleString()}</b></span>` +
    `<span>Intact vs production <b>${d.intactVsProduction.solve_differences}</b> puzzles differ${d.intactVsProduction.worst_site ? ` (worst site ${d.intactVsProduction.worst_site})` : ""}</span>` +
    (skipped.length ? `<span>Skipped <b>${skipped.map(([s, n]) => `${s} (${n})`).join(", ")}</b></span>` : "");
  const note = ["Each unit is compared with its own site's intact pass."];
  if (d.methods.includes("zero")) note.push("Zero replaces the unit with 0.");
  // A mean run always has its reference sample (build_data refuses one without).
  if (d.methods.includes("mean")) note.push(`Mean replaces it with its average over ${d.reference.positions.toLocaleString()} positions${d.reference.corpus ? ` of corpus ${d.reference.corpus}` : ""}, so a unit that only carries a constant offset costs little under mean.`);
  document.getElementById("method-note").textContent = note.join(" ");
  for (const id of ["zero", "mean"]) document.getElementById("m-" + id).disabled = !d.methods.includes(id);
  setMethod(d.defaultMethod);
  drawLegend();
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
        f.write(PAGE.replace("__TITLE__", html.escape(title)))
    with open(os.path.join(args.out, "ablation.md"), "w") as f:
        f.write(markdown(data, title))
    print(os.path.join(args.out, "index.html"))


if __name__ == "__main__":
    main()
