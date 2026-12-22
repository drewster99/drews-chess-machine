#!/usr/bin/env python3
"""One pass over every live DCM data product, so none is left stale.

    /usr/bin/python3 scripts/dcm_refresh_all.py --build <frozen app binary>
    /usr/bin/python3 scripts/dcm_refresh_all.py --mark-published documentation/artifacts/<file>.html

Why this exists: the products are fed by different mechanisms (a cron tick, an hourly loop, scripts run by hand) and
the claude.ai artifacts can only be republished from a Claude session. Each one went stale at some point without
anything saying so: the dashboard registry missed R-mxrv's segment 6 for three days, the step tables read a copied log
list that stopped at 106,000, and the published Engram report lagged the repo by two days. This script does every
refresh step that can run from a shell and then reports, as a numbered ACTION list, everything that still needs a
person or a session: registry entries to add, watchers that are down, artifacts whose repo copy differs from what was
last published, generated files not committed. Exit status 1 when the list is not empty.

Steps, in order:
1. `replay.py derive-registry` (read-only): a NEW SEGMENT / NEW RUN line means a live run is not tracked.
2. `refresh_dashboard.py` (live corpus-replay runs): probe missing checkpoints, log-backfill, render, copy the master
   dashboard to documentation/artifacts/.
   Then `replay.py render` redraws the static dashboard (documentation/dashboards/dcm_dashboard.html).
3. The step tables (`experiments/20261008-zlra-selfplay-lr/tables/refresh.sh`), and that every run ordered to run has one.
4. Health of the two background feeders: the dashboard cron tick (`cron_tick.log`, every 5 min) and the Engram series
   loop (`hourly.sh` / `hourly.log`, every hour). Neither is started or restarted here.
4c. Numerics audit (`--analyze-numerics`) of each ordered run's newest checkpoint not yet audited, judged in the
   run's own compute format and policy tail (see `numerics_audit`).
5. Artifacts: each live artifact's repo copy is hashed and compared with the hash recorded when it was last published
   (`documentation/artifacts/published.json`). Record a publish with `--mark-published <file>` right after it.
6. Generated outputs with uncommitted changes.

--build names the app binary used to probe and describe files (`DCM_BIN` / `DCM_BINARY` of the dashboard tools).
It has no default: the build decides which file formats can be read and must be chosen, never guessed.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH = os.path.join(REPO, "documentation", "dashboards")
ARTIFACTS = os.path.join(REPO, "documentation", "artifacts")
PUBLISHED = os.path.join(ARTIFACTS, "published.json")
TABLES = os.path.join(REPO, "experiments", "20261008-zlra-selfplay-lr", "tables")
SERIES = os.path.join(REPO, "experiments", "20261209-engram-series-analysis")

# The artifacts whose data keeps changing while runs train. A finished experiment's page is not listed: its copy
# changes only when someone edits it, and that edit is published in the same step.
LIVE_ARTIFACTS = {
    "dcm-master-dashboard.html": "https://claude.ai/artifact/LfMS23HF3QEVo1r2N4GYaU",
    "dcm-training-step-tables.html": "https://claude.ai/artifact/JBDkj3xWshHd6RARZ1HwLe",
    "engram-series-report.html": "https://claude.ai/artifact/AaMq6FqoZbU9JHQgPE5hMX",
}
# The engram report's copy is not written by its generator; this step makes the copy so the hash check sees it.
COPIES = {"engram-series-report.html": os.path.join(SERIES, "report.html")}

GENERATED_OUTPUTS = [
    "documentation/dashboards/data",
    "documentation/dashboards/registry.json",
    "documentation/dashboards/dcm_master_hosted.html",
    "documentation/dashboards/dcm_dashboard.html",
    "documentation/artifacts",
    "dcm_master.html",
    "experiments/20261008-zlra-selfplay-lr/tables",
    "experiments/20261209-engram-series-analysis/summaries",
    "experiments/20261209-engram-series-analysis/analysis.json",
    "experiments/20261209-engram-series-analysis/telemetry.json",
    "experiments/20261209-engram-series-analysis/report.html",
]
CRON_TICK_MAX_AGE = datetime.timedelta(minutes=15)
# The numerics audit runs on this build, not on --build: --build is the one the dashboards describe files with, and
# the audit's checks were only made to cover every network feature (Engram branches, LayerNorm, attenuate-only SE) in
# build 2917 (documentation/plans-active/ANALYZER_COVERAGE_PLAN.md), and to tap every intermediate site and check
# training gradients in build 3201 (documentation/plans-active/NUMERICS_AUDIT_FULL_COVERAGE_PLAN.md), and to report
# small tensors' gradients element by element in build 3204 (CHANGELOG 2026-12-18). Build 3234 reads lineage schema 9
# (the move-credit runs' files), which 3204 refuses; its audit of R-k15 88,000 gave 3204's findings exactly.
# A missing binary is an ACTION, never a quiet fallback to --build.
NUMERICS_BUILD = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/FrozenBuilds/"
                                    "DCM-3234-1fde4239.app/Contents/MacOS/DrewsChessMachine")
MODELS = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/Models")
# Full audit JSON (about 320 KB each, one per audited checkpoint) is kept beside the models, not in the scratchpad
# (cleanup deleted the Engram records from there once) and not in the repo; the repo keeps one summary line per audit.
NUMERICS_DIR = os.path.expanduser("~/Library/Application Support/DrewsChessMachine/NumericsAudits")
NUMERICS_LOG = os.path.join(DASH, "data", "numerics_audits.jsonl")
# The audit's `computeDataType` (ComputeDataType raw value) -> its findings' `format` (NumericFormat raw value).
AUDIT_FORMAT = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}
SERIES_TICK_MAX_AGE = datetime.timedelta(minutes=75)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_published():
    if not os.path.exists(PUBLISHED):
        return {}
    with open(PUBLISHED) as f:
        return json.load(f)


def mark_published(path):
    name = os.path.basename(path)
    if name not in LIVE_ARTIFACTS:
        sys.exit(f"{name} is not a live artifact ({', '.join(LIVE_ARTIFACTS)})")
    full = os.path.join(ARTIFACTS, name)
    record = load_published()
    record[name] = {"url": LIVE_ARTIFACTS[name], "sha256": sha256(full),
                    "published_at": datetime.datetime.now().isoformat(timespec="seconds")}
    tmp = PUBLISHED + ".tmp"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, PUBLISHED)
    print(f"recorded publish of {name}")


def run(label, cmd, env=None, cwd=REPO):
    print(f"\n== {label}", flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    out = result.stdout + result.stderr
    print("\n".join(out.splitlines()[-15:]))
    return result.returncode, out


def last_header_time(log_path, pattern):
    """Time of the last line matching `pattern` (a regex whose group 1 is '%Y-%m-%d %H:%M:%S'), or None."""
    if not os.path.exists(log_path):
        return None, []
    with open(log_path, errors="replace") as f:
        lines = f.read().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = re.search(pattern, lines[i])
        if m:
            return datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), lines[i + 1:]
    return None, []


def applicable_findings(audit):
    """The audit's findings that apply to the network as the run builds it.

    The audit builds the same weights as fp32, bf16 and fp16, the reduced formats under both policy tails, so most of
    its findings describe networks the run never builds (on file-every-block 320,000 the one finding was fp16
    underflow in a bf16 run). A finding applies when it names no format, or names the run's format and either no tail
    or the run's own tail (`NumericsAudit.tailSuffix`). An unknown compute type raises: guessing which findings apply
    would hide some.
    """
    fmt = AUDIT_FORMAT.get(audit["computeDataType"])
    if fmt is None:
        raise ValueError(f"unknown computeDataType {audit['computeDataType']!r} (add it to AUDIT_FORMAT)")
    tail = audit["policyTailPrecision"]
    out = []
    for f in audit["findings"]:
        if f.get("format") not in (None, fmt):
            continue
        m = re.search(r" \(policy tail (\S+)\)$", f["subject"])
        if m and m.group(1) != tail:
            continue
        out.append(f)
    return out


def numerics_audit(actions):
    """Audit each ordered run's newest checkpoint once, and flag what applies to the run.

    Nothing else watches representability while a run trains: the health rules see NaN / Inf only after an overflow,
    and a value absorbed by a larger one (bf16 600 + 0.5 = 600) is never seen at all. The audit measures headroom,
    underflow, channel offset against spread and error against fp32 on real positions. One audit per hourly pass at
    most per run, of the newest checkpoint; a checkpoint already in NUMERICS_LOG is not audited again. The newest
    audit's applicable findings stay in the ACTION list until a newer audit is clean.
    """
    print("\n== numerics audit")
    if not os.access(NUMERICS_BUILD, os.X_OK):
        actions.append(f"numerics audit: build {NUMERICS_BUILD} is missing; no audit ran")
        return
    with open(os.path.join(DASH, "run_orders.json")) as f:
        ordered = [k for k, v in json.load(f)["runs"].items() if v.get("state") == "run"]
    with open(os.path.join(DASH, "registry.json")) as f:
        registry = json.load(f)["runs"]
    logged = []
    if os.path.exists(NUMERICS_LOG):
        with open(NUMERICS_LOG) as f:
            logged = [json.loads(line) for line in f if line.strip()]
    for key in ordered:
        if key not in registry:
            continue  # step 1 already reports an untracked run
        # Same checkpoint naming as the step tables (step_table.py registry_replay): <out-model stem>-step<N>.
        stem = registry[key]["out_model"].removesuffix(".safetensors")
        steps = {}
        for name in os.listdir(MODELS):
            m = re.fullmatch(re.escape(stem) + r"-step(\d+)\.safetensors", name)
            if m:
                steps[int(m.group(1))] = os.path.join(MODELS, name)
        if not steps:
            actions.append(f"numerics audit: run {key} has no checkpoint matching {stem}-step*.safetensors")
            continue
        newest = max(steps)
        mine = [e for e in logged if e["run"] == key]
        if not any(e["step"] == newest for e in mine):
            outdir = os.path.join(NUMERICS_DIR, key)
            os.makedirs(outdir, exist_ok=True)
            code, out = run(f"numerics audit {key} {newest:,}",
                            [NUMERICS_BUILD, "--analyze-numerics", steps[newest], "--numerics-out", outdir], cwd=outdir)
            line = next((json.loads(l) for l in out.splitlines() if l.startswith('{"event":"numerics"')), None)
            if code or line is None:
                actions.append(f"numerics audit: {key} {newest:,} exited {code} without a result (see output above)")
                continue
            with open(line["json"]) as f:
                audit = json.load(f)
            entry = {"run": key, "step": newest, "audited_at": datetime.datetime.now().isoformat(timespec="seconds"),
                     "build": os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(NUMERICS_BUILD)))),
                     "compute": audit["computeDataType"], "policy_tail": audit["policyTailPrecision"],
                     "overall_all_formats": audit["overallVerdict"], "json": line["json"],
                     "applicable_findings": applicable_findings(audit)}
            with open(NUMERICS_LOG, "a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
            mine.append(entry)
        latest = max(mine, key=lambda e: e["step"])
        found = latest["applicable_findings"]
        print(f"{key}: newest audit {latest['step']:,} ({latest['compute']}, tail {latest['policy_tail']}): "
              f"{len(found)} applicable finding(s)")
        for f in found:
            actions.append(f"numerics audit: {key} {latest['step']:,} {f['verdict']} {f['area']} {f['subject']} "
                           f"[{f.get('format') or 'any format'}]: {f['detail'][:200]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", help="frozen app binary for probing and describing model files")
    ap.add_argument("--mark-published", metavar="FILE", help="record that this artifact copy was just published")
    args = ap.parse_args()
    if args.mark_published:
        mark_published(args.mark_published)
        return 0
    if not args.build:
        ap.error("--build is required (the app binary used to probe and describe model files)")
    if not os.access(args.build, os.X_OK):
        ap.error(f"--build {args.build} is not an executable file")

    actions = []
    env = dict(os.environ, DCM_BIN=args.build, DCM_BINARY=args.build)

    # 1. Registry coverage.
    code, out = run("derive-registry (read-only)", ["/usr/bin/python3", os.path.join(DASH, "replay.py"),
                                                     "derive-registry"], env=env)
    for line in out.splitlines():
        if "NEW SEGMENT" in line or "NEW RUN" in line:
            actions.append("registry: " + line.strip()[:400])
    if code:
        actions.append(f"registry: derive-registry exited {code}")

    # 2. Master dashboard.
    code, out = run("master dashboard", ["/usr/bin/python3", os.path.join(DASH, "refresh_dashboard.py")], env=env)
    if code:
        actions.append(f"dashboard: refresh_dashboard.py exited {code} (see its output above)")

    # 2b. Static dashboard (the cron tick redraws it too; redrawn here so probes landed by step 2 show at once).
    code, _ = run("static dashboard", ["/usr/bin/python3", os.path.join(DASH, "replay.py"), "render"], env=env)
    if code:
        actions.append(f"static dashboard: replay.py render exited {code}")

    # 3. Step tables.
    code, _ = run("step tables", ["/bin/zsh", os.path.join(TABLES, "refresh.sh")])
    if code:
        actions.append(f"tables: refresh.sh exited {code}")
    # 3b. Step-table coverage: the tables' run list is hand-kept, and file-every-block trained 269,000 steps before
    # anyone noticed it was missing. Every run ordered to run must be wired to a table (step_table.py
    # `replay(*registry_run("<registry key>")…)`) and listed on the page (a tables_html.py `runs` entry).
    with open(os.path.join(REPO, "documentation", "dashboards", "run_orders.json")) as f:
        ordered = [k for k, v in json.load(f)["runs"].items() if v.get("state") == "run"]
    with open(os.path.join(TABLES, "step_table.py")) as f:
        wired = {reg: table for table, reg in
                 re.findall(r'if which=="(\w+)": replay\(\*registry_run\("(\w+)"\)', f.read())}
    with open(os.path.join(TABLES, "tables_html.py")) as f:
        listed = set(re.findall(r'^\s*\("(\w+)", "', f.read(), re.M))
    for key in ordered:
        if key not in wired:
            actions.append(f"tables: run {key} is ordered to run but has no step table "
                           f"(add `if which==\"{key}\": replay(*registry_run(\"{key}\"))` to {os.path.relpath(TABLES, REPO)}/step_table.py)")
        elif wired[key] not in listed:
            actions.append(f"tables: run {key}'s table `{wired[key]}` is not listed in tables_html.py `runs`")

    # 4. Background feeders.
    now = datetime.datetime.now()
    print("\n== feeders")
    tick, after = last_header_time(os.path.join(DASH, "cron_tick.log"), r"^=== (\S+ \S+) ===")
    if tick is None or now - tick > CRON_TICK_MAX_AGE:
        actions.append(f"cron tick: last tick {tick} (expected every 5 min; check `crontab -l`)")
    for line in after:
        # A tick that ran and failed still writes its header on time, so its freshness alone hides the failure:
        # from 2026-12-12 to 12-16 every tick's tick.py exited 1 (no app binary to describe files with) unflagged.
        if "not tracked" in line or "[ALARM]" in line or "exited with status" in line:
            actions.append("cron tick: " + line.strip()[:300])
    print(f"cron tick: last {tick}")
    series, series_after = last_header_time(os.path.join(SERIES, "hourly.log"), r"^=== (\S+ \S+) tick")
    # Same trap as the cron tick: from 2026-12-14 00:09 to 12-17 05:00 every hourly tick failed in report.py (missing
    # per-puzzle records) while analysis.json still advanced, so the coverage check below passed and the published
    # report went stale unflagged.
    if any("pipeline step failed" in line for line in series_after):
        errors = [line.strip() for line in series_after if re.match(r"^\w*(Error|Exception)\b", line.strip())]
        actions.append("engram series: last hourly tick failed (" + (errors[-1][:200] if errors else "see hourly.log") +
                       "); the published report is stale until it succeeds")
    alive = subprocess.run(["pgrep", "-f", "hourly.sh"], capture_output=True).returncode == 0
    if not alive:
        actions.append("engram series: hourly.sh is not running (restart: `nohup ./hourly.sh >> hourly.log 2>&1 &` "
                       "in experiments/20261209-engram-series-analysis)")
    if series is None or now - series > SERIES_TICK_MAX_AGE:
        actions.append(f"engram series: last tick {series} (expected hourly)")
    print(f"engram series loop: running={alive}, last tick {series}")

    # 4b. Engram report coverage: every Engram run in the registry is in the series pipeline (probe_all.py RUNS) and
    # its newest checkpoint is in analysis.json, which report.py draws.
    print("\n== engram report coverage")
    sys.path.insert(0, SERIES)
    import probe_all  # noqa: E402  (the series' one list of runs: stem and build)
    series_runs = {r[0]: r for r in probe_all.RUNS}
    with open(os.path.join(SERIES, "analysis.json")) as f:
        analysis = json.load(f)["runs"]
    with open(os.path.join(DASH, "registry.json")) as f:
        registry_runs = json.load(f)["runs"]
    for key, cfg in registry_runs.items():
        if "Engram" not in cfg.get("arch_blocks", ""):
            continue
        series_run = key.replace("_", "-")
        if series_run not in series_runs:
            actions.append(f"engram report: registry run {key} is not in probe_all.py RUNS (add it there and to report.py)")
            continue
        newest = max(probe_all.checkpoints(series_runs[series_run][1]), default=None)
        reported = analysis.get(series_run, {}).get("final_step")
        print(f"{series_run}: newest checkpoint {newest}, in the report to {reported}")
        if newest is not None and reported != newest:
            actions.append(f"engram report: {series_run} reported to {reported}, newest checkpoint {newest} "
                           "(the hourly loop catches up within the hour; if it stays behind, check hourly.log)")

    # 4c. Numerics audit.
    numerics_audit(actions)

    # 5. Artifacts.
    print("\n== artifacts")
    for name, source in COPIES.items():
        dest = os.path.join(ARTIFACTS, name)
        with open(source, "rb") as f:
            data = f.read()
        if not os.path.exists(dest) or sha256(dest) != hashlib.sha256(data).hexdigest():
            with open(dest + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dest + ".tmp", dest)
            print(f"copied {os.path.relpath(source, REPO)} -> documentation/artifacts/{name}")
    published = load_published()
    for name, url in LIVE_ARTIFACTS.items():
        current = sha256(os.path.join(ARTIFACTS, name))
        last = published.get(name, {}).get("sha256")
        state = "published" if current == last else "NEEDS REPUBLISH"
        print(f"{name}: {state}")
        if current != last:
            actions.append(f"republish documentation/artifacts/{name} to {url}, then "
                           f"`scripts/dcm_refresh_all.py --mark-published documentation/artifacts/{name}`")

    # 6. Uncommitted generated files.
    status = subprocess.run(["git", "status", "--porcelain", "--", *GENERATED_OUTPUTS], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    if status:
        actions.append("commit and push the generated files:\n      " + status.replace("\n", "\n      "))

    print("\n== ACTION" if actions else "\n== nothing left to do")
    for i, a in enumerate(actions, 1):
        print(f"{i}. {a}")
    return 1 if actions else 0


if __name__ == "__main__":
    sys.exit(main())
