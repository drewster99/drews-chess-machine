---
name: dcm-network-analysis
description: Full network analysis of a DCM run's checkpoints - puzzle strength on three sets, per-position policy and value, numerics audit and layer health, batch-norm sites, weight and velocity norms, held-out vs seen loss, sharpness, themes, rating buckets, puzzles gained and lost, training step-line history. Use whenever the owner asks for a network / model / checkpoint analysis, a health check of a model, or why a run plateaued.
---

# dcm-network-analysis

One tool runs the whole kit: `scripts/dcm_network_analysis.py`. It generalizes the analyses that were hard-coded to
R-elitecyc (`experiments/20261008-zlra-selfplay-lr/analysis-elitecyc-plateau`, `analysis-elitecyc-793k`:
`run.sh`, `analyze.py`, `loss_history.py`, `weight_norms.py`; `experiments/20261108-elitecyc-heldout`: held-out loss,
sharpness). Never run a subset and call it "full"; never write a one-off copy for a new run.

## Steps

1. Pick the checkpoints: the latest, the run's best (large-set pElo), any earlier analysis's checkpoints (for
   comparison), and evenly spaced ones across the run (about 8-10 in all). Enumerated files only
   (`<stem>-step<N>.safetensors`).
2. Pick the build: the run's own frozen build (it reads the run's format and matches its training numerics). If it
   predates build 2917, also pass `--network-build` with a 2917+ frozen build (DCM-2917-2deaf56e: the analyzers cover every network feature), so the per-checkpoint step runs
   `--analyze-network` (the Debug menu's whole-network weight and value-head analyzers plus the numerics audit) and
   not only `--analyze-numerics`.
3. Run in the background (minutes to an hour):
   ```
   /usr/bin/python3 scripts/dcm_network_analysis.py --run <registry run> --steps <N,N,...> \
       --build "<frozen app binary>" --out experiments/<run's experiment>/network-analysis-<YYYYMMDD>
   ```
   `--corpus` if the run did not train on the elite corpus; `--no-sharpness` only for a file without trainer state.
   Outputs already in `--out` are reused, so a rerun after a failure continues; `--report-only` re-tabulates.
4. Read `analysis.md` and every raw output it summarizes; for an Engram run add `--analyze-engram` on the same
   checkpoints (table drift, collisions, gate, memory-off test sets) and the Engram series report's on - off numbers.
5. Report to the owner: the tables (full rows), then findings: strength trend, held-out gap (memorization) and
   whether held-out loss still falls, sharpness against the stability bound, layer health (parked channels,
   running-variance outliers and their trend, zero-velocity units, non-finite), head offsets and bf16 fitness,
   where puzzles were gained or lost. Name what is unexplained.
6. Commit the output folder and push. Add a row to the run's README (results) linking it.

## Ablation map (part of the kit)

`--ablation-map` removes sites and units inside the graph one at a time and runs a puzzle set with each
(`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`). Wide set first (owner D7), large set after.

1. Pin a copy of a current build (`ditto` the app to the scratchpad): DerivedData changes on every rebuild.
2. `<app> --ablation-map <model> --ablation-list-units` to see the sites; then
   ```
   <app> --ablation-map <model> --ablation-out "~/Library/Application Support/DrewsChessMachine/Ablation/<run>" \
       --ablation-set wide --ablation-method both --ablation-reference-corpus <training corpus id> \
       --ablation-units "inputs,stem,blocks,heads,engram"
   ```
   in the background (R-mxrv wide: about 0.3 s per pass; 3,000+ units per method). Each selected site gets its own
   network and intact pass; a site whose mask moves more than 1 in 1,000 puzzles with every unit kept is skipped
   (exit 156) unless `--ablation-allow-intact-difference`.
3. `scripts/dcm_ablation_report.py <run folder> --out <folder>`; publish the page with its `data.json`; copy
   `manifest.json`, `units.jsonl` and `ablation.md` into the run's experiment folder; the page to
   `documentation/artifacts/` with a README row.
4. Read: whole branches, constant-offset units (zero catastrophic, mean neutral), the most costly units and what
   they break (exemplars), specialists; Window > Ablation Browser for the per-unit tables and boards.

## Notes

- Held-out corpus: `20261108-100629-lahw9i` (Lichess elite games, October 2026; never trained on). Seen: the
  training corpus's last 20,000 games.
- Sharpness uses batches of 256 (fp32 at 4096 needs ~30 GiB): compare across checkpoints, not with the run's own
  curvature.
- The numerics audit's "degraded" often means an fp16-only finding; say which precision a finding is about.
