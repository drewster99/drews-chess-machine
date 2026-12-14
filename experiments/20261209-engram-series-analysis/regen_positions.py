"""Rebuilds missing per-puzzle records ($DCM_PROBE_POSITIONS/<run>/<step>-<variant>-<build>.bin) for probes whose
summaries already exist, with the same build, checkpoint and table ablation the summary names. Nothing is appended
to the summaries; each rebuilt probe's top-1 count and pElo must equal its summary's, or the record is not kept.

Why: on 2026-12-14 a disk cleanup removed the records under the scratchpad (untouched for days) for rays, rays-tall
and part of early-rays-tall and rmxrv; analyze.py then had no paired comparisons and report.py failed.

Usage: python3 regen_positions.py [--workers N] [--runs rays,rays-tall,...]   (newest steps first)
"""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, tempfile

import probe_all as P


def missing(runs):
    by_stem = {r[0]: r[1] for r in P.RUNS}
    out = []
    for run in runs:
        ck = P.checkpoints(by_stem[run])
        for line in open(os.path.join(P.X, "summaries", f"{run}.jsonl")):
            r = json.loads(line)
            dest = os.path.join(P.POSITIONS, run, f"{r['step']}-{r['variant']}-{r['build']}.bin")
            if os.path.exists(dest) or r["step"] not in ck:
                continue
            out.append((run, r["step"], r["variant"], r["build"], ck[r["step"]], r.get("zeroed_tables"), r["probe"], dest))
    order = {run: i for i, run in enumerate(runs)}
    return sorted(out, key=lambda j: (order[j[0]], -j[1]))


def rebuild(job):
    run, step, variant, build, path, zero_heads, probe, dest = job
    with tempfile.TemporaryDirectory(dir=P.SCRATCH) as tmp:
        model = path
        if zero_heads is not None:
            model = os.path.join(tmp, os.path.basename(path))
            branches, spec = (zero_heads[len("branches="):], "all") if zero_heads.startswith("branches=") else ("engram0", zero_heads)
            subprocess.run([sys.executable, os.path.join(P.X, "ablate.py"), path, model, branches, "tables", spec],
                           check=True, capture_output=True)
        summary, positions = os.path.join(tmp, "summary.jsonl"), os.path.join(tmp, "positions.jsonl")
        p = subprocess.run([P.bin_of(build), "--probe-model", model, "--probe-set-file", P.LARGE, "--probe-out", summary,
                            "--probe-positions-out", positions], capture_output=True, text=True,
                           env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
        line = open(summary).readline().strip() if os.path.exists(summary) else ""
        rec = json.loads(line) if line else {}
        same = (p.returncode == 0 and rec.get("n") == probe.get("n")
                and rec.get("argmaxCorrect") == probe.get("argmaxCorrect") and rec.get("pElo") == probe.get("pElo"))
        if not same:
            return (f"REFUSED {run} {step} {variant}: exit {p.returncode}, top-1 {rec.get('argmaxCorrect')} pElo "
                    f"{rec.get('pElo')} vs summary {probe.get('argmaxCorrect')} {probe.get('pElo')}")
        n = P.compact(positions, dest)
        return f"ok {run} {step} {variant} ({n} puzzles, top-1 {rec['argmaxCorrect']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--runs", default="rays,rays-tall,early-rays-tall,rmxrv")
    a = ap.parse_args()
    todo = missing(a.runs.split(","))
    print(f"{len(todo)} records to rebuild", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(rebuild, todo):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
