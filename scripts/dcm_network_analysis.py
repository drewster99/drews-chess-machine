#!/usr/bin/env python3
"""Full network analysis of a run's checkpoints: the one tool for it (dcm-network-analysis skill).

    /usr/bin/python3 scripts/dcm_network_analysis.py --run <registry run> --steps 100000,484000,782000 \
        --build <frozen app binary> --out <folder> [--no-eval] [--no-sharpness]

It generalizes the R-elitecyc analyses that were hard-coded to one run (experiments/20261008-zlra-selfplay-lr/
analysis-elitecyc-plateau, analysis-elitecyc-793k: run.sh, analyze.py, loss_history.py, weight_norms.py; and
experiments/20261108-elitecyc-heldout: --eval-corpus held-out vs seen, --sharpness). Every measurement is the app's
own command; this script only runs them, keeps their raw output, and tabulates.

Per checkpoint (`<stem>-step<N>.safetensors`, stem from the run's registry `out_model`), into --out, each skipped when
its output already exists:
  <tag>.describe.json      --describe-model (architecture, lineage, test-set results)
  <tag>.probe.jsonl        --probe-model --probe-set both (200 and lichess-wide), with
  <tag>.positions.jsonl    per-puzzle records (entropy, top-1 prob, illegal mass, value W/D/L, rank, NLL)
  <tag>.large.jsonl        --probe-model on the large puzzle set (OpsScripts/lichess_probes_large.json)
  <tag>.numerics.stdout    --analyze-network (the Debug menu's whole-network weight and value-head analyzers, then
                           the numerics audit: fp32/bf16/fp16 fitness, head offsets, ties, layer health), JSON files
                           in json-<tag>/; with a build older than 2905 (no --analyze-network) --analyze-numerics only.
                           --network-build names a newer build for this step when the run's own build is older.
Once for all checkpoints:
  eval_heldout.jsonl       --eval-corpus on the held-out elite games (October 2026, never trained on), 20,000 games
  eval_seen.jsonl          --eval-corpus on the run's training corpus, its last 20,000 games
  sharpness.jsonl          --sharpness (top Hessian eigenvalue; fp32, 16 batches of 256 from the training corpus)
Then analysis.md: checkpoint table, held-out vs seen loss, sharpness, batch-norm sites, pass-through, weight and
velocity norms per layer group, lichess-wide themes, rating buckets, puzzles gained / lost between checkpoints, and
the run's step-line means per 50,000 trainer steps from its registry logs.
"""
import argparse
import collections
import json
import os
import re
import statistics as st
import struct
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPPORT = os.path.expanduser("~/Library/Application Support/DrewsChessMachine")
MODELS = os.path.join(SUPPORT, "Models")
LOGDIR = os.path.expanduser("~/Library/Logs/DrewsChessMachine")
LARGE_SET = os.path.join(SUPPORT, "OpsScripts", "lichess_probes_large.json")
HELDOUT_CORPUS = "20261108-100629-lahw9i"   # Lichess elite games, October 2026 (experiments/20261108-elitecyc-heldout)
EVAL_GAMES = 20000


def sh(cmd, out_path, label):
    """Run an app command with its stdout to `out_path` (stderr beside it); skip when the output exists."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return
    print(f"  {label}", flush=True)
    with open(out_path + ".tmp", "w") as out, open(out_path + ".stderr", "w") as err:
        code = subprocess.run(cmd, stdout=out, stderr=err).returncode
    if code != 0:
        raise SystemExit(f"{label} failed (exit {code}); see {out_path}.stderr")
    os.replace(out_path + ".tmp", out_path)


def app_out(cmd, out_path, label):
    """Run an app command that writes its own --*-out file; skip when it exists."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return
    print(f"  {label}", flush=True)
    with open(out_path + ".stdout", "w") as out:
        code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise SystemExit(f"{label} failed (exit {code}); see {out_path}.stdout")


def app_out_models(make_cmd, paths, out_path, label):
    """Run a multi-checkpoint command (--eval-corpus, --sharpness) for only the checkpoints `out_path` lacks, then
    append their records to it. A checkpoint added to an existing analysis is measured; one already there is not."""
    have = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            have = {json.loads(line)["model"] for line in f if line.strip()}
    missing = [p for p in paths if p not in have]
    if not missing:
        return
    part = f"{out_path}.part-{len(have)}.jsonl"
    if os.path.exists(part):
        raise SystemExit(f"{label}: leftover {part} from an interrupted run; inspect it, then move it aside")
    print(f"  {label} ({len(missing)} checkpoint(s))", flush=True)
    with open(part + ".stdout", "w") as out:
        code = subprocess.run(make_cmd(missing, part), stdout=out, stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise SystemExit(f"{label} failed (exit {code}); see {part}.stdout")
    with open(part) as src, open(out_path, "a") as dst:
        dst.write(src.read())
    os.replace(part, part + ".appended")


def supports(binary, flag):
    """Whether this build's --help lists `flag` (older frozen builds lack newer commands)."""
    out = subprocess.run([binary, "--help"], capture_output=True, text=True)
    return flag in out.stdout + out.stderr


def collect(a, tags):
    B = a.build
    for tag, path in tags:
        print(f"{tag}: {os.path.basename(path)}", flush=True)
        base = os.path.join(a.out, tag)
        sh([B, "--describe-model", path], base + ".describe.json", "describe")
        app_out([B, "--probe-model", path, "--probe-set", "both", "--probe-out", base + ".probe.jsonl",
                 "--probe-positions-out", base + ".positions.jsonl"], base + ".probe.jsonl", "probe 200 + wide")
        app_out([B, "--probe-model", path, "--probe-set-file", LARGE_SET, "--probe-out", base + ".large.jsonl"],
                base + ".large.jsonl", "probe large set")
        nb = a.network_build or B
        command = "--analyze-network" if supports(nb, "--analyze-network") else "--analyze-numerics"
        sh([nb, command, path, "--numerics-out", os.path.join(a.out, f"json-{tag}")],
           base + ".numerics.stdout", command.removeprefix("--"))
    paths = [p for _, p in tags]
    if a.eval:
        app_out_models(lambda ms, out: [B, "--eval-corpus", HELDOUT_CORPUS, "--eval-games", str(EVAL_GAMES),
                                        *[x for m in ms for x in ("--eval-model", m)], "--eval-out", out],
                       paths, os.path.join(a.out, "eval_heldout.jsonl"), "held-out loss")
        app_out_models(lambda ms, out: [B, "--eval-corpus", a.corpus, "--eval-games", str(EVAL_GAMES), "--eval-from-end",
                                        *[x for m in ms for x in ("--eval-model", m)], "--eval-out", out],
                       paths, os.path.join(a.out, "eval_seen.jsonl"), "seen loss")
    if a.sharpness:
        app_out_models(lambda ms, out: [B, "--sharpness", *[x for m in ms for x in ("--sharpness-model", m)],
                                        "--sharpness-corpus", a.corpus, "--sharpness-batch-size", "256",
                                        "--sharpness-batches", "16", "--sharpness-max-footprint-gb", "7",
                                        "--sharpness-out", out],
                       paths, os.path.join(a.out, "sharpness.jsonl"), "sharpness")

# ---------- report ----------
def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip().startswith("{")] if os.path.exists(path) else []


def tensors(path):
    """name -> float64 array for every tensor of a safetensors file (F32 / BF16 / F16)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for k, m in hdr.items():
            a0, a1 = m["data_offsets"]
            f.seek(base + a0)
            raw = f.read(a1 - a0)
            if m["dtype"] == "F32":
                arr = np.frombuffer(raw, np.float32)
            elif m["dtype"] == "BF16":
                arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif m["dtype"] == "F16":
                arr = np.frombuffer(raw, np.float16)
            else:
                continue
            out[k] = arr.astype(np.float64)
    return out


GROUPS = {
    "stem conv": lambda k: k.startswith("stem.") and k.endswith("conv.weight"),
    "block conv1": lambda k: k.startswith("blocks.") and k.endswith("conv1.weight"),
    "block conv2": lambda k: k.startswith("blocks.") and k.endswith("conv2.weight"),
    "BN γ": lambda k: "bn" in k and k.endswith(".weight"),
    "BN β": lambda k: "bn" in k and k.endswith(".bias"),
    "layer-norm γ": lambda k: "_ln" in k and k.endswith(".weight"),
    "policy head": lambda k: k.startswith("policy.") and k.endswith("weight") and "bn" not in k,
    "value head": lambda k: k.startswith("value.") and k.endswith("weight") and "bn" not in k,
    "Engram": lambda k: k.startswith("engram"),
}


def report(a, tags):
    T = [t for t, _ in tags]
    probe = {t: {d["set"]: d for d in jsonl(os.path.join(a.out, t + ".probe.jsonl"))} for t in T}
    large = {t: (jsonl(os.path.join(a.out, t + ".large.jsonl")) or [None])[-1] for t in T}
    pos = {t: {(d["set"], d["puzzleId"]): d for d in jsonl(os.path.join(a.out, t + ".positions.jsonl"))} for t in T}
    # The audit's JSON line is on stdout, its text summary on stderr (sh keeps them apart).
    txt = {t: (open(os.path.join(a.out, t + ".numerics.stdout")).read()
               + (open(os.path.join(a.out, t + ".numerics.stdout.stderr")).read()
                  if os.path.exists(os.path.join(a.out, t + ".numerics.stdout.stderr")) else "")).splitlines()
           for t in T}
    num = {t: json.loads([l for l in txt[t] if l.startswith('{"event":"numerics"')][-1]) for t in T}
    out = []
    p = out.append
    row = lambda n, v: p(f"| {n} | " + " | ".join(v) + " |")

    def hdr(first):
        p(f"| {first} | " + " | ".join(T) + " |")
        p("|---|" + "---:|" * len(T))

    def grab(t, pat):
        for l in txt[t]:
            m = re.search(pat, l)
            if m:
                return m.group(1)
        return ""

    W = lambda t: [d for (s, _), d in pos[t].items() if s == "wide"]
    p(f"# {a.run}: network analysis ({', '.join(T)})\n")
    p(f"Build `{os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(a.build))))}`; generated by "
      f"`scripts/dcm_network_analysis.py`. Raw outputs beside this file.\n")
    p("## Checkpoints\n")
    hdr("metric")
    row("large-set pElo / NLL", [f'{large[t]["pElo"]:.1f} / {large[t]["nll"]:.4f}' if large[t] else "" for t in T])
    for s in ("wide", "200"):
        row(f"{s} pElo", [f'{probe[t][s]["pElo"]:.1f}' for t in T])
        row(f"{s} NLL", [f'{probe[t][s]["nll"]:.4f}' for t in T])
        row(f"{s} top-1 / top-5", [f'{probe[t][s]["argmaxCorrect"]} / {probe[t][s]["top5Correct"]}' for t in T])
    row("wide avg prob of right move", [f'{probe[t]["wide"]["avgProb"]:.4f}' for t in T])
    row("wide mean policy entropy (nats)", [f'{st.mean(d["entropyNats"] for d in W(t)):.3f}' for t in T])
    row("wide mean top-1 prob", [f'{st.mean(d["top1Prob"] for d in W(t)):.4f}' for t in T])
    row("wide mean illegal mass", [f'{st.mean(d["illegalMass"] for d in W(t)):.1e}' for t in T])
    row("policy logit abs max (peak)", [f'{probe[t]["wide"]["policy_logit_abs_max"]:.1f} ({probe[t]["wide"]["policy_logit_abs_max_peak"]:.1f})' for t in T])
    row("puzzle value W/D/L (side to move)", [f'{st.mean(d["valueWin"] for d in W(t)):.3f}/{st.mean(d["valueDraw"] for d in W(t)):.3f}/{st.mean(d["valueLoss"] for d in W(t)):.3f}' for t in T])
    row("numerics overall", [num[t]["overall"] for t in T])
    row("degraded findings", [grab(t, r"findings: \d+ BAD, (\d+) degraded") for t in T])
    row("policy offset × init", [f'{num[t]["policy_offset_ratio_to_init"]:.3f}' for t in T])
    row("value offset × init", [f'{num[t]["value_offset_ratio_to_init"]:.4f}' for t in T])
    row("bf16 policy KL vs fp32", [f'{num[t]["policy_kl_bf16_fp32_from_pre_bn"]:.1e}' for t in T])
    row("bf16 value CE delta", [f'{num[t]["value_ce_delta_bf16_fp32_from_pre_bn"]:+.1e}' for t in T])
    row("bf16 policy top-2 ties", [str(num[t]["policy_top2_ties_bf16_fp32_from_pre_bn"]) for t in T])
    row("rv max/median (site)", [f'{num[t]["layer_health_running_variance_max_over_median"]:.1f} ({num[t]["layer_health_running_variance_worst_site"]})' for t in T])
    row("rv ≥ 10× median channels", [grab(t, r"rvOver10xMedian=(\d+)") for t in T])
    row("worst BN |mean|/std", [grab(t, r"worst \|mean\|/std ([\d.]+ at \w+)") for t in T])
    row("value fc1 zero / low velocity units", [grab(t, r"value.fc1.weight .*zero (\d+)") + " / " + grab(t, r"value.fc1.weight .*low (\d+)") for t in T])
    row("value fc1 median unit velocity", [grab(t, r"median unit norm ([\d.e-]+)") for t in T])
    row("value fp32 CE (audit positions)", [grab(t, r"^value fp32: .*CE ([\d.]+)") for t in T])
    row("start position W/D/L", [grab(t, r"^value fp32: .*start W/D/L ([\d./]+)") for t in T])
    row("policy legal spread median", [grab(t, r"^policy fp32: .*legal spread median ([\d.]+)") for t in T])
    row("non-finite values", [str(num[t]["layer_health_non_finite_values"]) for t in T])

    ev = {k: {os.path.basename(d["model"]): d for d in jsonl(os.path.join(a.out, f"eval_{k}.jsonl"))} for k in ("heldout", "seen")}
    if ev["heldout"] and ev["seen"]:
        p("\n## Held-out vs seen loss (`--eval-corpus`, 20,000 games each)\n")
        p("Held-out: Lichess elite games of October 2026, never trained on. Seen: the training corpus's last 20,000 games.\n")
        p("| checkpoint | NLL seen | NLL held-out | gap | top-1 seen | top-1 held-out | value CE seen | value CE held-out |")
        p("|---|---:|---:|---:|---:|---:|---:|---:|")
        for t, path in tags:
            s, h = ev["seen"].get(os.path.basename(path)), ev["heldout"].get(os.path.basename(path))
            if s and h:
                p(f"| {t} | {s['policy_nll']:.4f} | {h['policy_nll']:.4f} | {h['policy_nll'] - s['policy_nll']:+.4f} | "
                  f"{s['top1']:.3f} | {h['top1']:.3f} | {s['value_ce']:.4f} | {h['value_ce']:.4f} |")

    sharp = {os.path.basename(d["model"]): d for d in jsonl(os.path.join(a.out, "sharpness.jsonl")) if d.get("scope") in (None, "all")}
    if sharp:
        p("\n## Sharpness (`--sharpness`, fp32, 16 fixed batches of 256, 30 iterations)\n")
        p("Batches of 256, not the run's 4096: values compare across checkpoints, not with the run's own curvature.\n")
        p("| checkpoint | λmax | converged | λmax / stability bound 2(1+μ)/LR | mean gradient norm |")
        p("|---|---:|---|---:|---:|")
        for t, path in tags:
            d = sharp.get(os.path.basename(path))
            if d:
                g = d.get("gradient") or {}
                gn = g.get("mean_gradient_norm", g.get("mean_norm", "")) if isinstance(g, dict) else ""
                p(f"| {t} | {d['lambda_max']:.2f} | {d['converged']} | {d.get('lambda_over_stability_threshold', float('nan')):.3f} | {gn if isinstance(gn, str) else f'{gn:.3f}'} |")

    sites = []
    for l in txt[T[-1]]:
        m = re.match(r"\s+(\S+)\s+\S+\s+\d+\s+(n/a|\d+)\s+(n/a|\d+)\s+(n/a|\d+)\s+\d+\s+\d+\s+-?[\d.]+ \[", l)
        if m and m.group(1) not in sites:
            sites.append(m.group(1))
    p("\n## Batch-norm sites: running-variance max/median [channel] (channels ≥ 10×)\n")
    hdr("site")
    for s in sites:
        cells = []
        for t in T:
            l = [x for x in txt[t] if x.strip().startswith(s + " ") and "[" in x]
            m = re.findall(r"([\d.]+) \[(\d+)\]\s+(\d+)\s*$", l[0]) if l else []
            cells.append(f"{m[0][0]} [{m[0][1]}] ({m[0][2]})" if m else "")
        row(s, cells)
    p("\n## Batch-norm sites: pass-through P, min / median (parked < 0.00135 of range)\n")
    hdr("site")
    for s in sites:
        cells = []
        for t in T:
            l = [x for x in txt[t] if x.strip().startswith(s + " ") and "[" not in x and re.search(r"\d\.\d{6}", x)]
            cells.append(" / ".join(l[0].split()[-2:]) if l else "")
        if any(cells):
            row(s, cells)

    netw = {}
    for t in T:
        files = sorted(f for f in os.listdir(os.path.join(a.out, f"json-{t}")) if f.startswith("network_weights_")) \
            if os.path.isdir(os.path.join(a.out, f"json-{t}")) else []
        if files:
            netw[t] = json.load(open(os.path.join(a.out, f"json-{t}", files[-1])))
    if netw:
        p("\n## Section L2 norm / ratio to its own init (`--analyze-network`, whole-network weight analyzer)\n")
        p("~ = the init includes same-distribution draws (the model's init seed is not recorded), not its exact start.\n")
        hdr("section")
        names = [sec["sectionName"] for sec in netw[max(netw)]["sections"]] if netw else []
        for name in names:
            cells = []
            for t in T:
                sec = next((x for x in netw.get(t, {}).get("sections", []) if x["sectionName"] == name), None)
                cells.append(f'{sec["totalL2Norm"]:.2f} / {sec["totalL2RatioToInit"]:.3f}{"" if sec.get("initExact") else "~"}'
                             if sec and sec.get("totalL2RatioToInit") is not None else "")
            row(name, cells)

    p("\n## Weight and velocity norms per layer group (‖W‖, ‖v‖ momentum buffer)\n")
    hdr("group")
    norms = {}
    for t, path in tags:
        ts = tensors(path)
        norms[t] = {}
        for g, fn in GROUPS.items():
            ks = [k for k in ts if not k.startswith("opt.") and fn(k)]
            if not ks:
                continue
            w = float(np.sqrt(sum((ts[k] ** 2).sum() for k in ks)))
            vk = [f"opt.{k}.velocity" for k in ks if f"opt.{k}.velocity" in ts]
            v = float(np.sqrt(sum((ts[k] ** 2).sum() for k in vk))) if vk else None
            norms[t][g] = (w, v)
    for g in GROUPS:
        if any(g in norms[t] for t in T):
            row(g, [f"{norms[t][g][0]:.2f} / {norms[t][g][1]:.3g}" if g in norms[t] and norms[t][g][1] is not None
                    else (f"{norms[t][g][0]:.2f}" if g in norms[t] else "") for t in T])

    themes = sorted(probe[T[-1]]["wide"].get("themes", {}))
    if themes:
        p("\n## Lichess-wide themes (correct / total)\n")
        hdr("theme")
        for th in themes:
            row(th.replace("lichess", ""), [probe[t]["wide"]["themes"].get(th, "") for t in T])
    ids = [d["puzzleId"] for d in W(T[-1])]
    b = lambda r: (r // 400) * 400
    bk = collections.defaultdict(list)
    for i in ids:
        bk[b(pos[T[-1]][("wide", i)]["rating"])].append(i)
    p("\n## Lichess-wide rating buckets: top-1 % / NLL\n")
    hdr("rating")
    for k in sorted(bk):
        row(f"{k}–{k + 399} (n={len(bk[k])})", [f'{sum(pos[t][("wide", i)]["expectedRank"] == 1 for i in bk[k]) / len(bk[k]) * 100:.1f} / {st.mean(pos[t][("wide", i)]["nll"] for i in bk[k]):.3f}' for t in T])
    p("\n## Lichess-wide puzzles gained / lost between checkpoints\n")
    top1 = lambda t, i: pos[t][("wide", i)]["expectedRank"] == 1
    for x, y in list(zip(T, T[1:])) + ([(T[0], T[-1])] if len(T) > 2 else []):
        g = sum(top1(y, i) and not top1(x, i) for i in ids)
        l = sum(top1(x, i) and not top1(y, i) for i in ids)
        dn = [pos[y][("wide", i)]["nll"] - pos[x][("wide", i)]["nll"] for i in ids]
        p(f"- {x} → {y}: top-1 gained {g}, lost {l} (net {g - l:+d}); per-puzzle NLL change mean {st.mean(dn):+.4f}, mean |change| {st.mean(abs(v) for v in dn):.4f}")

    reg = json.load(open(os.path.join(REPO, "documentation", "dashboards", "registry.json")))["runs"][a.run]
    buckets = collections.defaultdict(list)
    for seg in reg["segments"]:
        lp = os.path.join(LOGDIR, seg["log"])
        if not os.path.exists(lp) or seg.get("cumstep_base") is None:
            continue
        for l in open(lp, errors="replace"):
            if "[REPLAY] step=" not in l or "pEnt=--" in l:
                continue
            d = dict(re.findall(r"(\w+)=([-\d.e]+)", l))
            if "pLoss" in d and "step" in d:
                buckets[(seg["cumstep_base"] + int(float(d["step"]))) // 50000].append(d)
    if buckets:
        p("\n## Training step lines per 50,000 trainer steps (registry logs)\n")
        p("| trainer steps | lines | pLoss | vLoss | pEnt | pD | gNorm |")
        p("|---|---:|---:|---:|---:|---:|---:|")
        for k in sorted(buckets):
            r = buckets[k]
            m = lambda f: st.mean(float(x[f]) for x in r if f in x)
            p(f"| {k * 50}k–{k * 50 + 50}k | {len(r)} | {m('pLoss'):.3f} | {m('vLoss'):.3f} | {m('pEnt'):.3f} | {m('pD'):.3f} | {m('gNorm'):.3f} |")
    with open(os.path.join(a.out, "analysis.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {os.path.join(a.out, 'analysis.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="registry.json run key")
    ap.add_argument("--steps", required=True, help="comma-separated trainer steps of enumerated checkpoints")
    ap.add_argument("--build", required=True, help="frozen app binary (must read the run's model format)")
    ap.add_argument("--out", required=True, help="output folder (created; existing outputs are reused)")
    ap.add_argument("--corpus", default="20260704-215145-op24Gp", help="the run's training corpus (seen loss, sharpness)")
    ap.add_argument("--no-eval", dest="eval", action="store_false")
    ap.add_argument("--no-sharpness", dest="sharpness", action="store_false")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--network-build", help="build for --analyze-network when --build predates it (2905+)")
    a = ap.parse_args()
    reg = json.load(open(os.path.join(REPO, "documentation", "dashboards", "registry.json")))["runs"]
    if a.run not in reg:
        sys.exit(f"unknown run {a.run}")
    stem = reg[a.run]["out_model"].removesuffix(".safetensors")
    tags = []
    for s in [int(x) for x in a.steps.split(",")]:
        path = os.path.join(MODELS, f"{stem}-step{s}.safetensors")
        if not os.path.exists(path):
            sys.exit(f"no checkpoint {path}")
        tags.append((f"{s // 1000}k" if s % 1000 == 0 else str(s), path))
    os.makedirs(a.out, exist_ok=True)
    if not a.report_only:
        collect(a, tags)
    report(a, tags)


if __name__ == "__main__":
    main()
