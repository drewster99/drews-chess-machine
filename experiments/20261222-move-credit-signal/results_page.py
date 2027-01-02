#!/usr/bin/env python3
"""Write the page that holds every checkpoint of ce-from-init beside R-mxrv's: games, large and wide puzzle sets.

    python3 results_page.py

Reads the match ledgers, both large_probe.jsonl files and the dashboard's run CSVs; writes
documentation/artifacts/cross-entropy-vs-mxrv.html (the repo copy of the published artifact). Refuses to write when a
checkpoint is missing from any source, so the page can never silently leave a step out.
"""
import csv, json, math, pathlib, re, statistics as st

here = pathlib.Path(__file__).resolve().parent
root = here.parents[1]
STEPS = range(1000, 1_000_001, 1000)


def large(path):
    rows = (json.loads(l) for l in path.read_text().splitlines())
    return {int(m[1]): (r["pElo"], r["nll"]) for r in rows if (m := re.search(r"step(\d+)\.safetensors$", r["model"]))}


def wide(run):
    with open(root / f"documentation/dashboards/data/{run}.csv") as f:
        return {int(float(r["cum_step"])): (float(r["pElo"]), float(r["nll"])) for r in csv.DictReader(f) if r["pElo"] and r["nll"]}


def elo(score): return -400 * math.log10(1 / score - 1)


ce, mx = large(here / "large_probe-ce-from-init.jsonl"), large(here / "../20261201-mxrv-5x3x3-elite/large_probe.jsonl")
ce_wide, mx_wide = wide("mxrv_ce_from_init"), wide("rmxrv")
games = {}
for line in (here / "matches-ce-from-init-10000games.jsonl").read_text().splitlines():
    m = json.loads(line)
    if m["a"]["trainer_step"] != m["b"]["trainer_step"] or m["games"] != 10000: raise SystemExit("unexpected match in the ledger")
    games[m["a"]["trainer_step"]] = m
final = json.loads((here / "matches-step1000000-25000games.jsonl").read_text())
for name, source in (("large CE", ce), ("large R-mxrv", mx), ("wide CE", ce_wide), ("wide R-mxrv", mx_wide), ("games", games)):
    if missing := [s for s in STEPS if s not in source]: raise SystemExit(f"{name}: {len(missing)} steps missing, first {missing[:8]}")
if any(games[s]["elo_low"] <= 0 for s in STEPS): raise SystemExit("the headline says every match was won; one was not")

signed = lambda x: f"{x:+.0f}".replace("-", "−")
blocks = ""
for lo in range(1000, 1_000_000, 100_000):
    r = range(lo, lo + 100_000, 1000)
    mean = lambda d, i: st.fmean(d[s][i] for s in r)
    per_opening = [st.fmean(c) for c in zip(*(games[s]["pair_scores"] for s in r))]
    mu, err = st.fmean(per_opening), 1.96 * st.stdev(per_opening) / math.sqrt(len(per_opening))
    blocks += (f'<tr><td class="l">{lo:,}–{lo + 99_000:,}</td><td>{mean(ce, 0):,.0f}</td><td>{mean(mx, 0):,.0f}</td><td>{mean(ce, 1):.3f}</td><td>{mean(mx, 1):.3f}</td>'
               f'<td>{100 * mu:.1f}%</td><td><b>{signed(elo(mu))}</b></td><td>{signed(elo(mu - err))} to {signed(elo(mu + err))}</td></tr>\n')
rows = ""
for s in reversed(STEPS):
    g = games[s]
    rows += (f'<tr id="step-{s}"><td class="l">{s:,}</td><td>{g["wins"]:,}</td><td>{g["draws"]:,}</td><td>{g["losses"]:,}</td><td>{100 * g["score"]:.1f}%</td><td><b>{signed(g["elo"])}</b></td>'
             f'<td>{signed(g["elo_low"])} to {signed(g["elo_high"])}</td><td>{ce[s][0]:,.1f}</td><td>{mx[s][0]:,.1f}</td><td>{ce[s][1]:.3f}</td><td>{mx[s][1]:.3f}</td>'
             f'<td>{ce_wide[s][0]:,.1f}</td><td>{mx_wide[s][0]:,.1f}</td><td>{ce_wide[s][1]:.3f}</td><td>{mx_wide[s][1]:.3f}</td></tr>\n')
data = json.dumps([[round(games[s]["elo"], 1), round(ce[s][0], 1), round(mx[s][0], 1), round(ce[s][1], 4), round(mx[s][1], 4)] for s in STEPS], separators=(",", ":"))
nll_better = sum(ce[s][1] < mx[s][1] for s in STEPS)
total = {k: sum(games[s][k] for s in STEPS) for k in ("wins", "draws", "losses")}
last = st.fmean(games[s]["elo"] for s in range(901_000, 1_000_001, 1000))

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cross-entropy against R-mxrv</title>
<meta name="claude:search" content="Results of training one chess network twice on the same games with two policy losses, plain cross-entropy and R-mxrv's game-result loss. Charts and a full table show match results, puzzle rating and NLL at all 1,000 checkpoints up to one million steps. A training comparison report for Drew's Chess Machine.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=EB+Garamond:wght@400;600;700&display=swap">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#191919);--ink:light-dark(#191919,#efefef);--soft:light-dark(#5c5c5c,#a6a6a6);--grid:light-dark(#dedede,#383838);--ce:light-dark(#257de0,#338ced);--mx:light-dark(#f47230,#e76624);--band:light-dark(#0b1f4b,#070f26)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:19px/1.5 "Apple Garamond","EB Garamond",Garamond,Georgia,serif;overflow-x:clip}}
header{{background:var(--band);color:#fff;padding:clamp(28px,5vw,56px) 16px}}
header>div,main{{max-width:1100px;margin-inline:auto}}
h1{{font-size:clamp(34px,5vw,52px);line-height:1.05;margin:0 0 14px;text-wrap:balance}}
header p{{font-size:21px;margin:0;max-width:44em}}
dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:18px 28px;margin:28px 0 0}}dt{{font-size:17px;opacity:.85}}dd{{margin:0;font-size:38px;line-height:1.1;font-weight:600}}dd small{{display:block;font-size:16px;font-weight:400;opacity:.85;margin-top:4px}}
main{{padding:0 16px 64px}}section{{padding-top:40px}}h2{{font-size:31px;line-height:1.12;margin:0 0 10px}}p,li{{max-width:68ch}}ul{{padding-left:22px}}
.key{{display:flex;flex-wrap:wrap;gap:4px 22px;font-size:17px;margin:0 0 4px;padding:0;list-style:none}}.key i{{display:inline-block;width:22px;height:3px;vertical-align:middle;margin-right:8px}}
svg{{display:block;width:100%;height:320px;font:13px system-ui,sans-serif;touch-action:pan-y}}svg text{{fill:var(--soft)}}
.read{{min-height:1.5em;font-size:17px;color:var(--soft);margin:4px 0 0;font-variant-numeric:tabular-nums}}
.scroll{{overflow-x:auto}}.all{{max-height:75vh;overflow:auto;border-block:1px solid var(--grid)}}
table{{border-collapse:collapse;width:100%;font:14px/1.35 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;white-space:nowrap;padding:7px 0 7px 16px;border-bottom:1px solid var(--grid)}}th{{font-weight:600;color:var(--soft);vertical-align:bottom;background:var(--bg)}}.l{{text-align:left;padding-left:0}}.all thead{{position:sticky;top:0}}
form{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0;font-size:17px}}input,button{{font:16px system-ui,sans-serif;min-height:44px;padding:0 14px;border:1px solid var(--soft);border-radius:6px;background:var(--bg);color:var(--ink)}}input{{width:9.5em}}
tr.at td{{background:color-mix(in srgb,var(--ce) 22%,var(--bg))}}:focus-visible{{outline:2px solid var(--ce);outline-offset:2px}}code{{font:14px ui-monospace,Menlo,monospace;overflow-wrap:anywhere}}
</style></head><body>
<header><div><h1>Copying every move won all 1,000 matches</h1>
<p>One small chess network was trained twice from the same untrained start, on the same games in the same order. One run copied every move played (plain cross-entropy, CE). The other, R-mxrv, was pushed toward moves by players who did better than expected and away from the rest. They met at every 1,000 training steps up to one million.</p>
<dl><div><dt>Final match, 25,000 games</dt><dd>{signed(final["elo"])} Elo<small>for CE, 95% range {signed(final["elo_low"])} to {signed(final["elo_high"])}</small></dd></div>
<div><dt>Mean lead, last 100,000 steps</dt><dd>{signed(last)} Elo<small>100 matches of 10,000 games</small></dd></div>
<div><dt>Puzzle rating at 1,000,000</dt><dd>{ce[1000000][0]:,.0f} vs {mx[1000000][0]:,.0f}<small>CE vs R-mxrv, 90,378 puzzles</small></dd></div></dl></div></header>
<main>
<section><h2>CE's lead in games shrank, then held</h2>
<svg id="c-elo" role="img" aria-label="Elo lead of cross-entropy over R-mxrv at each of 1,000 checkpoints"></svg><p class="read" id="r-elo">Each dot is one 10,000-game match. The line is the mean of the ten checkpoints up to it.</p></section>
<section><h2>Puzzle ratings drew level at about 600,000 steps</h2>
<ul class="key"><li><i style="background:var(--ce)"></i>CE</li><li><i style="background:var(--mx)"></i>R-mxrv</li></ul>
<svg id="c-pelo" role="img" aria-label="Large-set puzzle rating of both networks"></svg><p class="read" id="r-pelo">Puzzle rating (pElo), higher is better. Lines are means of ten checkpoints.</p></section>
<section><h2>CE kept giving the right puzzle move a higher probability</h2>
<ul class="key"><li><i style="background:var(--ce)"></i>CE</li><li><i style="background:var(--mx)"></i>R-mxrv</li></ul>
<svg id="c-nll" role="img" aria-label="Puzzle negative log-likelihood of both networks"></svg><p class="read" id="r-nll">Negative log-likelihood (NLL) of the right move, lower is better. CE was better at {nll_better} of the 1,000 checkpoints. The earliest steps, above 2.6, run off the top of the chart; the table has them.</p></section>
<section><h2>By 100,000 steps</h2><div class="scroll" tabindex="0"><table><thead><tr><th class="l">Steps</th><th>CE pElo</th><th>R-mxrv pElo</th><th>CE NLL</th><th>R-mxrv NLL</th><th>CE score</th><th>CE Elo</th><th>95% range</th></tr></thead><tbody>
{blocks}</tbody></table></div><p>Means over each block's 100 checkpoints, on the large puzzle set. Ranges are over the 5,000 openings.</p></section>
<section><h2>Every checkpoint</h2>
<p>All 1,000 matches: {total["wins"]:,} won, {total["draws"]:,} drawn and {total["losses"]:,} lost by CE. Newest first.</p>
<form id="go"><label for="step">Go to step</label><input id="step" inputmode="numeric" placeholder="704,000"><button>Show</button><span id="msg" role="status"></span></form>
<div class="all" tabindex="0"><table><thead><tr><th class="l">Step</th><th>Won</th><th>Drawn</th><th>Lost</th><th>CE score</th><th>CE Elo</th><th>95% range</th><th>CE pElo,<br>large set</th><th>R-mxrv pElo,<br>large set</th><th>CE NLL,<br>large set</th><th>R-mxrv NLL,<br>large set</th><th>CE pElo,<br>wide set</th><th>R-mxrv pElo,<br>wide set</th><th>CE NLL,<br>wide set</th><th>R-mxrv NLL,<br>wide set</th></tr></thead><tbody>
{rows}</tbody></table></div></section>
<section><h2>How it was measured, and what it can't tell</h2><ul>
<li><b>Network:</b> 5 blocks of 3×3 convolutions at 128 channels, 1,788,975 parameters, no search. Both runs trained on human games by strong Lichess players, with identical batches at all 10,000 logged steps.</li>
<li><b>Games:</b> 10,000 per checkpoint from 5,000 openings, each played twice with colors swapped, both sides playing their first choice. The final match used 12,500 openings. The openings come from games neither network trained on.</li>
<li><b>Puzzles:</b> Lichess puzzles, 90,378 in the large set and 4,435 in the wide set.</li>
<li><b>Limits:</b> one training run per loss, one network and one collection of games. The ranges cover the choice of openings, not how much a second training run would differ. Nothing here applies to training by self-play.</li>
<li><b>Source:</b> <code>experiments/20261222-move-credit-signal/</code>, summary page E-0035. Training ran from 24 December 2026 to 2 January 2027.</li></ul></section>
</main>
<script>{{
const D={data},$=i=>document.getElementById(i),f=(x,n=0)=>x.toLocaleString('en-US',{{minimumFractionDigits:n,maximumFractionDigits:n}});
const avg=k=>D.map((_,i)=>{{const a=D.slice(Math.max(0,i-9),i+1);return a.reduce((t,r)=>t+r[k],0)/a.length}});
const C=[['elo',[[0,'var(--ce)']],[0,250],50,0,1,r=>`CE ${{r[0]<0?'−':'+'}}${{f(Math.abs(r[0]))}} Elo`],['pelo',[[1,'var(--ce)'],[2,'var(--mx)']],[500,1800],100,0,0,r=>`CE ${{f(r[1],1)}}, R-mxrv ${{f(r[2],1)}} pElo`],['nll',[[3,'var(--ce)'],[4,'var(--mx)']],[1.4,2.6],.2,2,0,r=>`CE ${{f(r[3],3)}}, R-mxrv ${{f(r[4],3)}} NLL`]];
for(const [id,S,[lo,hi],tick,dec,dots,say] of C){{
 const svg=$('c-'+id),out=$('r-'+id),rest=out.textContent,L=S.map(s=>[...s,avg(s[0])]);let X;
 const draw=()=>{{const w=svg.clientWidth,h=320,l=46,r=14,t=10,b=28;X=i=>l+(w-l-r)*(i+1)/1000;const Y=v=>t+(h-t-b)*(hi-v)/(hi-lo);let o=`<clipPath id="k-${{id}}"><rect x="${{l}}" y="${{t}}" width="${{w-l-r}}" height="${{h-t-b}}"/></clipPath>`;
  for(let v=Math.ceil(lo/tick)*tick;v<=hi+1e-9;v+=tick)o+=`<line x1="${{l}}" x2="${{w-r}}" y1="${{Y(v)}}" y2="${{Y(v)}}" stroke="var(--grid)"/><text x="${{l-8}}" y="${{Y(v)+4}}" text-anchor="end">${{f(v,dec?1:0)}}</text>`;
  for(let s=0;s<=1000;s+=w<560?500:200)o+=`<text x="${{X(s-1)}}" y="${{h-6}}" text-anchor="${{s==1000?'end':s?'middle':'start'}}">${{f(s*1000)}}</text>`;
  if(dots)o+=D.map((d,i)=>`<circle cx="${{X(i).toFixed(1)}}" cy="${{Y(d[0]).toFixed(1)}}" r="1.6" fill="var(--ce)" opacity=".35"/>`).join('');
  for(const [,c,a] of L)o+=`<polyline clip-path="url(#k-${{id}})" fill="none" stroke="${{c}}" stroke-width="2" stroke-linejoin="round" points="${{a.map((v,i)=>X(i).toFixed(1)+','+Y(v).toFixed(1)).join(' ')}}"/>`;
  svg.innerHTML=o+`<line class="x" y1="${{t}}" y2="${{h-b}}" stroke="var(--ink)" visibility="hidden"/>`}};
 const ro=new ResizeObserver(draw);ro.observe(svg);draw();
 svg.addEventListener('pointermove',e=>{{const q=svg.getBoundingClientRect(),i=Math.max(0,Math.min(999,Math.round((e.clientX-q.left-46)/(q.width-60)*1000)-1)),x=svg.querySelector('.x');x.setAttribute('x1',X(i));x.setAttribute('x2',X(i));x.setAttribute('visibility','visible');out.textContent=`Step ${{f((i+1)*1000)}}: ${{say(D[i])}}`}});
 svg.addEventListener('pointerleave',()=>{{svg.querySelector('.x').setAttribute('visibility','hidden');out.textContent=rest}});
}}
$('go').addEventListener('submit',e=>{{e.preventDefault();const n=+$('step').value.replace(/[^0-9]/g,''),s=Math.max(1000,Math.min(1e6,Math.round(n/1000)*1000)),row=$('step-'+s),box=row.closest('.all');document.querySelector('tr.at')?.classList.remove('at');row.classList.add('at');box.scrollTop=row.offsetTop-box.clientHeight/2;$('msg').textContent=`Showing step ${{f(s)}}`}});
}}</script></body></html>
"""
out = root / "documentation/artifacts/cross-entropy-vs-mxrv.html"
out.write_text(page)
print(out, len(page), "bytes,", page.count('<tr id="step-'), "checkpoint rows")
