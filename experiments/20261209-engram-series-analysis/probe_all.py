#!/usr/bin/env python3
"""Probes every checkpoint of the Engram series (and the R-mxrv baseline) on the large Lichess puzzle set, intact and
ablated, and keeps one compact per-puzzle record per probe for paired comparisons.

Ablations (ablate.py, "tables" mode: whole tables zeroed, so a feature set is absent from both the value and the gate):
  off            every table zero: e = 0, v = 0, exactly the plain network (the analyzer's "memory off").
  drop-<set>     that feature set's tables zero, the others intact.
  only-<set>     every other feature set's tables zero.
  (file-every-block: the units are whole branches b0..b4, zeroed_tables "branches=<list>".)
Intact and off run at every checkpoint; drop/only at every multiple of 10,000 and at each run's last checkpoint.

Outputs:
  summaries/<run>.jsonl          one line per probe: run, step, variant, build, the probe's summary line.
  <repo experiment>/large_probe*.jsonl   intact summaries for checkpoints not yet probed, appended in the format the
                                 runs' table.py files read (each run's own build).
  $DCM_PROBE_POSITIONS/<run>/<step>-<variant>.bin   per puzzle, in puzzle-index order: rank (uint16, 1 = solved),
                                 nll (float32). Large, kept out of the repo.

Re-running skips every probe already summarized. Usage: probe_all.py [--workers N] [--dry-run]
"""
import argparse, array, concurrent.futures as cf, json, os, re, subprocess, sys, tempfile, threading

X = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(X)
SUPPORT = os.path.expanduser("~/Library/Application Support/DrewsChessMachine")
MODELS = os.path.join(SUPPORT, "Models")
LARGE = os.path.join(SUPPORT, "OpsScripts", "lichess_probes_large.json")
POSITIONS = os.environ.get("DCM_PROBE_POSITIONS", os.path.expanduser("~/Library/Application Support/DrewsChessMachine/ProbePositions"))
SCRATCH = os.environ.get("DCM_PROBE_SCRATCH", "/private/tmp/claude-501/s/382961172324/scratchpad/ablated")
bin_of = lambda b: os.path.join(SUPPORT, "FrozenBuilds", b + ".app", "Contents", "MacOS", "DrewsChessMachine")

RAY_SETS = [("rank", [0, 1, 2]), ("file", [3, 4, 5]), ("diagonal", [6, 7, 8]), ("antidiagonal", [9, 10, 11])]
POC3_SETS = [("square", [0, 1, 2]), ("pawn", [3, 4, 5]), ("knight", [6, 7, 8])]
# A run with one branch per residual block: its ablation units are whole branches (every table of engram<i>).
BLOCK_BRANCHES = [(f"b{i}", f"engram{i}") for i in range(5)]
# R-k15: two branches, engram0 after the stem and engram1 after its one block; ablated per branch like file-every-block.
K15_BRANCHES = [("stem", "engram0"), ("block1", "engram1")]
# A feature-set list whose units are whole branches (entries name a branch, not head indices).
is_branch_units = lambda sets: isinstance(sets, list) and isinstance(sets[0][1], str)
# The 2026-12-20 runs on networks other than R-mxrv's (R-mxrv's seed, parameters and batches; table LR 250x). Their
# files are format v15 with lineage schema 8, which builds before DCM-3215 cannot read, so they are probed with it.
OTHER_NET_BUILD = "DCM-3215-c2df6864"

# run, checkpoint stem, build, feature sets (None = one set, no per-set ablation), legacy intact jsonl (or None)
RUNS = [
    ("rmxrv", "20261201-mxrv-elite-unlik-latest", "DCM-2701-e5e79ab2", "baseline",
     os.path.join(EXP, "20261201-mxrv-5x3x3-elite", "large_probe.jsonl")),
    *[(f"poc-{a}", f"20261204-engram-poc-{a}-latest", b, POC3_SETS if a in "gh" else None,
       os.path.join(EXP, "20261204-engram-poc", f"large_probe-{a}.jsonl"))
      for a, b in [("b", "DCM-2826-4a5af699"), ("c", "DCM-2826-4a5af699"), ("d", "DCM-2848-93af3327"),
                   ("e", "DCM-2848-93af3327"), ("f", "DCM-2861-c700f54f"), ("g", "DCM-2870-82f210cb"),
                   ("h", "DCM-2870-82f210cb")]],
    # POC-A: a graft of R-mxrv's trainer state at 420,000 (a fork of R-mxrv's lineage): one checkpoint at 420,828, then
    # an exact resume (2026-12-19) to 430,000 with a checkpoint every 1,000 steps.
    ("poc-a", "20261204-engram-poc-a-latest", "DCM-2833-4af774d5", None,
     os.path.join(EXP, "20261204-engram-poc", "large_probe-a.jsonl")),
    ("rays", "20261207-mxrv-rays-step0-all-latest", "DCM-2896-036c2a81", RAY_SETS,
     os.path.join(EXP, "20261207-mxrv-rays", "large_probe.jsonl")),
    ("rays-tall", "20261208-mxrv-rays-tall-step0-all-latest", "DCM-2896-036c2a81", RAY_SETS,
     os.path.join(EXP, "20261208-mxrv-rays-tall", "large_probe.jsonl")),
    ("early-rays-tall", "20261209-mxrv-early-rays-tall-step0-all-latest", "DCM-2896-036c2a81", RAY_SETS,
     os.path.join(EXP, "20261209-mxrv-early-rays-tall", "large_probe.jsonl")),
    ("rays-file", "20261209-mxrv-rays-file-step0-latest", "DCM-2896-036c2a81", None,
     os.path.join(EXP, "20261209-mxrv-rays-file", "large_probe.jsonl")),
    # Five ray_file branches, one after each residual block; ablated per branch. Probed with the ray runs' build so
    # paired comparisons with R-mxrv's same-build records are the network's difference.
    ("file-every-block", "20261211-mxrv-file-every-block-step0-latest", "DCM-2896-036c2a81", BLOCK_BRANCHES,
     os.path.join(EXP, "20261211-mxrv-file-every-block", "large_probe.jsonl")),
    # Engram on other networks (not grafts of R-mxrv's model). No legacy record: their intact probes live in summaries/.
    ("iyct", "20261220-iyct-16x16-7x7-rayfile-step0-latest", OTHER_NET_BUILD, None, None),
    ("iyct3", "20261220-iyct3-16x16-3x3-rayfile-step0-latest", OTHER_NET_BUILD, None, None),
    ("k15", "20261220-k15-1x15x15-128-rayfile-step0-latest", OTHER_NET_BUILD, K15_BRANCHES, None),
    # Not an Engram run: R-mxrv at batch 1024, probed intact only, with its own build.
    ("rmxrv-b1024", "20261209-mxrv-b1024-latest", "DCM-2701-e5e79ab2", "plain",
     os.path.join(EXP, "20261209-mxrv-b1024", "large_probe.jsonl")),
]
# R-mxrv per-puzzle records at the steps the Engram runs are compared with it (same build as the ray runs, so a paired
# difference is the network's, not the build's).
BASELINE_PAIR_STEPS = list(range(10000, 100000, 10000))
BASELINE_PAIR_BUILD = "DCM-2896-036c2a81"
# POC-A grafted onto R-mxrv's trainer state at 420,000 and was probed with its own build (DCM-2833). R-mxrv's checkpoints
# over the steps POC-A trains (420,000 to 430,000) are probed with that same build, so POC-A's paired comparisons with
# R-mxrv are the networks' difference, not the builds'.
POC_A_PAIR_STEPS = list(range(420000, 431000, 1000))
POC_A_PAIR_BUILD = "DCM-2833-4af774d5"
# The build each Engram run's R-mxrv pairs come from (one entry per run probed with a build other than the ray runs').
# POC-A pairs at POC_A_PAIR_STEPS; every other run listed here pairs at each of its whole-thousand checkpoints.
PAIR_BUILD_FOR_RUN = {"poc-a": POC_A_PAIR_BUILD, "iyct": OTHER_NET_BUILD, "iyct3": OTHER_NET_BUILD, "k15": OTHER_NET_BUILD}

lock = threading.Lock()
# Tables at checkpoints, for sections 6.2, 7 and 8: --analyze-engram (row drift from the rebuilt initial rows, row
# sharing) with a frozen build that has it and reads the run's files. One run per checkpoint at every multiple of the
# run's interval, written once, never replaced. run: (checkpoint stem, build, step interval).
ANALYZER_BUILD = "DCM-3204-2a118779"
ANALYZER_RUNS = {"poc-a": ("20261204-engram-poc-a-latest", ANALYZER_BUILD, 1000),
                 "iyct3": ("20261220-iyct3-16x16-3x3-rayfile-step0-latest", OTHER_NET_BUILD, 1000),
                 "k15": ("20261220-k15-1x15x15-128-rayfile-step0-latest", OTHER_NET_BUILD, 10000)}


def analyze_engram_new():
    failures = 0
    for run, (stem, build, every) in ANALYZER_RUNS.items():
        for s, path in checkpoints(stem).items():
            out = os.path.join(X, "analyze-engram", f"ae-{run}-step{s}.txt")
            if s % every or os.path.exists(out):
                continue
            js = os.path.join(X, "analyze-engram", f"ae-{run}-step{s}.json")
            # --json-out writes only a new file: a JSON left by an earlier attempt whose text output failed is kept.
            with open(out + ".tmp", "w") as f:
                p = subprocess.run([bin_of(build), "--analyze-engram", path] + ([] if os.path.exists(js) else ["--json-out", js]),
                                   stdout=f, stderr=subprocess.PIPE, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
            if p.returncode == 0:
                os.replace(out + ".tmp", out)
                print(f"analyze-engram {run} {s}", flush=True)
            else:
                failures += 1
                print(f"analyze-engram {run} {s} FAILED exit {p.returncode}: {p.stderr[-300:]}", flush=True)
    return failures


def checkpoints(stem):
    out = {}
    for name in os.listdir(MODELS):
        m = re.fullmatch(re.escape(stem) + r"-step(\d+)\.safetensors", name)
        if m:
            out[int(m.group(1))] = os.path.join(MODELS, name)
    return dict(sorted(out.items()))


def done_keys():
    keys = set()
    d = os.path.join(X, "summaries")
    if os.path.isdir(d):
        for f in os.listdir(d):
            for line in open(os.path.join(d, f)):
                r = json.loads(line)
                keys.add((r["run"], r["step"], r["variant"], r["build"]))
    return keys


def legacy_steps(path):
    steps = set()
    if path and os.path.exists(path):
        for line in open(path):
            steps.add(int(re.search(r"step(\d+)\.safetensors", json.loads(line)["model"]).group(1)))
    return steps


def jobs():
    done = done_keys()
    out = []
    for run, stem, build, sets, legacy in RUNS:
        ck = checkpoints(stem)
        have = legacy_steps(legacy)
        if sets == "baseline":
            for s, path in ck.items():
                if s not in have:   # the baseline's own record continues with its own build
                    out.append((run, s, "intact", build, path, None, legacy))
            # Plus each Engram run's last whole-thousand step, where its final checkpoint is compared.
            finals = {max((s for s in checkpoints(r[1]) if s % 1000 == 0), default=None) for r in RUNS
                      if r[3] not in ("baseline", "plain") and r[0] not in PAIR_BUILD_FOR_RUN}
            for s in sorted(set(BASELINE_PAIR_STEPS) | (finals - {None})):
                if s in ck:
                    out.append((run, s, "intact", BASELINE_PAIR_BUILD, ck[s], None, None))
            for s in POC_A_PAIR_STEPS:
                if s in ck:
                    out.append((run, s, "intact", POC_A_PAIR_BUILD, ck[s], None, None))
            for r in RUNS:
                if r[0] in PAIR_BUILD_FOR_RUN and r[0] != "poc-a":
                    for s in checkpoints(r[1]):
                        if s % 1000 == 0 and s in ck:
                            out.append((run, s, "intact", PAIR_BUILD_FOR_RUN[r[0]], ck[s], None, None))
            continue
        if sets == "plain":
            for s, path in ck.items():
                out.append((run, s, "intact", build, path, None, legacy if s not in have else None))
            continue
        last = max(ck) if ck else None
        for s, path in ck.items():
            out.append((run, s, "intact", build, path, None, legacy if s not in have else None))
            if is_branch_units(sets):
                every = [b for _, b in sets]
                out.append((run, s, "off", build, path, "branches=" + ",".join(every), None))
                if s % 10000 == 0 or s == last:
                    for name, b in sets:
                        out.append((run, s, f"drop-{name}", build, path, "branches=" + b, None))
                        out.append((run, s, f"only-{name}", build, path, "branches=" + ",".join(x for x in every if x != b), None))
                continue
            out.append((run, s, "off", build, path, "all", None))
            if sets and (s % 10000 == 0 or s == last):
                names = [n for n, _ in sets]
                for name, heads in sets:
                    others = [h for n, hs in sets if n != name for h in hs]
                    out.append((run, s, f"drop-{name}", build, path, ",".join(map(str, heads)), None))
                    out.append((run, s, f"only-{name}", build, path, ",".join(map(str, others)), None))
    seen, uniq = set(), []
    for j in out:
        k = (j[0], j[1], j[2], j[3])
        if k not in done and k not in seen:
            seen.add(k)
            uniq.append(j)
    return uniq


def compact(positions_jsonl, dest):
    ranks, nlls, expected = array.array("H"), array.array("f"), 0
    for line in open(positions_jsonl):
        d = json.loads(line)
        assert d["index"] == expected, (d["index"], expected)
        expected += 1
        ranks.append(min(d["expectedRank"], 65535))
        nlls.append(d["nll"])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest + ".tmp", "wb") as f:
        f.write(ranks.tobytes())
        f.write(nlls.tobytes())
    os.replace(dest + ".tmp", dest)
    return expected


def run_job(job):
    run, step, variant, build, path, zero_heads, legacy = job
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        model = path
        if zero_heads is not None:
            model = os.path.join(tmp, os.path.basename(path))
            branches, spec = (zero_heads[len("branches="):], "all") if zero_heads.startswith("branches=") else ("engram0", zero_heads)
            subprocess.run([sys.executable, os.path.join(X, "ablate.py"), path, model, branches, "tables", spec],
                           check=True, capture_output=True)
        summary, positions = os.path.join(tmp, "summary.jsonl"), os.path.join(tmp, "positions.jsonl")
        p = subprocess.run([bin_of(build), "--probe-model", model, "--probe-set-file", LARGE, "--probe-out", summary,
                            "--probe-positions-out", positions], capture_output=True, text=True,
                           env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        line = open(summary).readline().strip() if os.path.exists(summary) else ""
        rec = json.loads(line) if line else {}
        if p.returncode != 0 or "pElo" not in rec:
            raise RuntimeError(f"{run} {step} {variant}: exit {p.returncode} {line[:300]} {p.stderr[-300:]}")
        n = compact(positions, os.path.join(POSITIONS, run, f"{step}-{variant}-{build}.bin"))
        assert n == rec["n"], (n, rec["n"])
        with lock:
            if legacy:
                if variant != "intact" or zero_heads is not None:
                    raise AssertionError("only intact probes go to a run's own record")
                rec_line = dict(rec, model=path)   # the run's record names the real checkpoint
                with open(legacy, "a") as f:
                    f.write(json.dumps(rec_line, separators=(",", ":"), sort_keys=True) + "\n")
            os.makedirs(os.path.join(X, "summaries"), exist_ok=True)
            with open(os.path.join(X, "summaries", f"{run}.jsonl"), "a") as f:
                f.write(json.dumps({"run": run, "step": step, "variant": variant, "build": build,
                                    "zeroed_tables": zero_heads, "probe": rec}, separators=(",", ":")) + "\n")
    return run, step, variant, rec["pElo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(SCRATCH, exist_ok=True)
    js = jobs()
    by = {}
    for j in js:
        by[(j[0], j[2].split("-")[0])] = by.get((j[0], j[2].split("-")[0]), 0) + 1
    print(f"{len(js)} probes:", json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())}), flush=True)
    if a.dry_run:
        print("analyzer pending:", [f"{r} {s}" for r, (st, _, every) in ANALYZER_RUNS.items() for s in checkpoints(st)
                                     if s % every == 0 and not os.path.exists(os.path.join(X, "analyze-engram", f"ae-{r}-step{s}.txt"))])
        return
    failures = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(run_job, j) for j in js]), 1):
            try:
                r = fut.result()
                print(f"[{i}/{len(js)}] {r[0]} {r[1]} {r[2]} pElo {r[3]:.1f}", flush=True)
            except Exception as e:
                failures += 1
                print(f"[{i}/{len(js)}] FAILED {e}", flush=True)
    # Analyzer failures are logged loudly but do not fail the probe pass: section 7's table drift is secondary to the
    # probes, and a failing analyzer must not stop the hourly pipeline from refreshing everything else.
    analyzer_failures = analyze_engram_new()
    print(f"done, {failures} failures, {analyzer_failures} analyzer failures", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
