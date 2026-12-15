#!/usr/bin/env python3
"""Summary of an R6 spatial map (phase 6): per site and method, the change in solved puzzles of every rank
(mover-relative, 1 = the side to move's back rank), every file, and the costliest squares, with the
side-to-move split of each rank (White / Black change in solve rate, from the stored side_to_move cells).
Every number is read from the map's units.jsonl / breakdowns.jsonl (AblationSummary's), never recomputed.
usage: summarize_r6.py <map folder> <out.json> [<out.md>]
"""
import json, os, sys

folder, out_json = sys.argv[1], sys.argv[2]
out_md = sys.argv[3] if len(sys.argv) > 3 else None
units = [json.loads(l) for l in open(os.path.join(folder, "units.jsonl")) if l.strip()]
breakdowns = {(b["unit"], b["method"]): b for b in (json.loads(l) for l in open(os.path.join(folder, "breakdowns.jsonl")) if l.strip())}
manifest = json.load(open(os.path.join(folder, "manifest.json")))
intact = {}
for site in manifest["sites"]:
    path = os.path.join(folder, "passes", f"intact.{site['id']}.json")
    if os.path.exists(path):
        intact[site["id"]] = json.load(open(path))


def side(u, key):
    for c in breakdowns[(u["unit"], u["method"])]["cells"]:
        if c["kind"] == "side_to_move" and c["key"] == key:
            return {"puzzles": c["puzzles"], "lost": c["lost"], "gained": c["gained"],
                    "delta_solve_rate": None if c["small"] else c["deltaSolveRate"]}
    return None


def row(u):
    s = u["spatial"]
    name = s["cut"] + (str(s["rank"]) if s["cut"] == "rank" else s["file"] if s["cut"] == "file" else s["file"] + str(s["rank"]))
    return {"unit": u["unit"], "cut": name, "channel": s.get("channel"), "delta_solved": u["deltaSolved"], "lost": u["lost"],
            "gained": u["gained"], "mcnemar_p": u["mcnemarP"], "delta_pelo": u.get("deltaPElo"),
            "mean_delta_nll": u["meanDeltaNLL"], "white": side(u, "white"), "black": side(u, "black")}


result = {"map": folder, "model_id": manifest["model_id"], "build": manifest["build"], "git": manifest["git"],
          "set": manifest["set"]["id"], "puzzles": manifest["set"]["puzzles"], "chunk_positions": manifest.get("chunk_positions"),
          "intact": {k: {"solved": v["intact_solved"], "solve_differences": v["solve_differences"]} for k, v in intact.items()},
          "sites": {}}
for u in units:
    if not u.get("spatial") or u["spatial"].get("channel") is not None:
        continue
    site = result["sites"].setdefault(u["site"], {}).setdefault(u["method"], {"ranks": [], "files": [], "squares": []})
    r = row(u)
    site[{"rank": "ranks", "file": "files", "square": "squares"}[u["spatial"]["cut"]]].append(r)
for site in result["sites"].values():
    for m in site.values():
        m["ranks"].sort(key=lambda r: r["cut"])
        m["files"].sort(key=lambda r: r["cut"])
        m["squares"].sort(key=lambda r: r["delta_solved"])
        m["square_total_delta_solved"] = sum(r["delta_solved"] for r in m["squares"])
json.dump(result, open(out_json, "w"), indent=1)

if out_md:
    lines = [f"Map `{os.path.basename(folder)}`: {result['model_id']} on {result['set']} ({result['puzzles']:,} puzzles), "
             f"build {result['build']} ({result['git']}), chunk {result['chunk_positions']}.", ""]
    for method in ["mean", "zero"]:
        lines += [f"### {method}", "", "Δ solved per mover-relative rank (1 = the side to move's back rank) and per file:", "",
                  "| site | intact | " + " | ".join(f"r{i}" for i in range(1, 9)) + " | " + " | ".join(f"f{c}" for c in "abcdefgh") + " | worst square |",
                  "|---|---:|" + "---:|" * 17 + "---|"]
        for sid in [s["id"] for s in manifest["sites"]]:
            m = result["sites"].get(sid, {}).get(method)
            if not m:
                continue
            ranks = {r["cut"]: r["delta_solved"] for r in m["ranks"]}
            files = {r["cut"]: r["delta_solved"] for r in m["files"]}
            worst = m["squares"][0] if m["squares"] else None
            lines.append(f"| {sid} | {result['intact'].get(sid, {}).get('solved', '')} | "
                         + " | ".join(f"{ranks.get(f'rank{i}', '')}" for i in range(1, 9)) + " | "
                         + " | ".join(f"{files.get('file' + c, '')}" for c in "abcdefgh") + " | "
                         + (f"{worst['cut'][6:]} {worst['delta_solved']:+}" if worst else "") + " |")
        lines.append("")
    open(out_md, "w").write("\n".join(lines) + "\n")
