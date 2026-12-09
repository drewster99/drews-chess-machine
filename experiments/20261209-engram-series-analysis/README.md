# Engram series analysis (E-0031)

Every checkpoint of the ten Engram runs grafted onto R-mxrv's step-0 model (POC-B to H, Rays, Rays-tall, Early
rays-tall) probed on the large Lichess puzzle set (90,378 puzzles), intact and ablated, with R-mxrv's own checkpoints
as the baseline. Report: `report.html`, published as https://claude.ai/artifact/AaMq6FqoZbU9JHQgPE5hMX (copy in
`documentation/artifacts/engram-series-report.html`); summary E-0031.

## Results (2026-12-09; Early rays-tall to step 32,000, still training)

- Every Engram run's `[BATCH-HASH]` lines equal R-mxrv's at the same step: identical batches, so equal-step
  comparisons isolate the branch.
- Ray memories are used: memory on minus off is +7.3 (Rays), +5.1 (Rays-tall), +4.2 (Early rays-tall) pElo over each
  run's last 10,000 steps; on beats off at 208 of 212 ray checkpoints.
- Nearly all of it is the file rays (drop file alone ≈ all memory off; file alone ≈ intact). Rank rays: nothing.
- The memory-off trunks run 11.4 / 4.2 / 5.3 pElo below R-mxrv, so no run ends stronger than R-mxrv
  (net −4.1 / +0.9 / −1.2 over the last 10k steps; trajectory drift between unchanged runs is about ±8 pElo SD).
- Patch memories: loud W_V (POC-B, C) hurts, quiet W_V (D, E) decays to nothing, F unused, G and H cost 1–2 pElo.
- Tables barely train: table-row norms change by less than 0.001 over every run.

## Method

- `ablate.py <model> <out> engram0 tables <heads|all>` writes a copy with whole tables zeroed (that feature set leaves
  both W_V·e and W_K·e) and the header's `content_sha256` rewritten. Validated: reproduces the 70k direction ablations
  in `../20261209-rays-70k-analysis/` exactly; "all" equals zeroing W_V (the analyzer's memory off).
- `probe_all.py [--workers N]` probes intact + off at every checkpoint, drop/only per feature set every 10,000 steps and
  at each run's last checkpoint, each run with its own frozen build. Intact summaries for new checkpoints are appended
  to each run's `large_probe*.jsonl`; all probe summaries go to `summaries/<run>.jsonl`. Per-puzzle records
  (rank, NLL) go to the scratch folder named by `DCM_PROBE_POSITIONS` (not committed; rerun to regenerate).
- `telemetry.py` reads `[REPLAY]`, `[ENGRAM]`, `[BATCH-HASH]` lines from each run's session logs → `telemetry.json`.
- `analyze.py` → `analysis.json` (paired McNemar, paired NLL, delta-method pElo standard error, theme/rating groups).
- `report.py` → `report.html`; `summary_page.py` wrote the E-0031 page.

## Reproduce

    python3 probe_all.py --workers 6   # ~50 min for ~1,200 probes; skips anything already in summaries/
    python3 telemetry.py && python3 analyze.py && python3 report.py
