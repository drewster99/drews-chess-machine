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

## Update (2026-12-10; Early rays-tall to 89,000, Rays-file to 58,000, both still training)

Large-set pElo and NLL, means over every 1,000-step checkpoint in the window (the same checkpoints in every column,
so on − off plus off − R-mxrv equals on − R-mxrv). NLL × 1000, positive = the first-named network is better.

| Run | Window | Checkpoints | Memory on | Memory off | R-mxrv | On − off | On − R-mxrv | Off − R-mxrv | NLL on vs off | NLL on vs R-mxrv | NLL off vs R-mxrv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Early rays-tall | 60–89k | 30 | 1334.7 | 1331.6 | 1334.0 | +3.1 | +0.7 | −2.4 | +6.5 | +0.9 | −5.6 |
| Rays-file | 30–58k | 29 | 1257.8 | 1255.7 | 1258.4 | +2.2 | −0.5 | −2.7 | +7.0 | −1.0 | −8.0 |
| Rays-tall (done) | 60–90k | 31 | 1337.3 | 1331.7 | 1336.3 | +5.6 | +1.0 | −4.7 | +10.0 | +0.3 | −9.7 |
| Rays (done) | 60–90k | 31 | 1334.9 | 1328.1 | 1336.3 | +6.8 | −1.4 | −8.2 | +14.3 | −2.6 | −16.9 |

The paired per-puzzle comparisons against R-mxrv (`intact_vs_mxrv` / `off_vs_mxrv` in `analysis.json`) exist only at
the steps where R-mxrv was re-probed with per-puzzle records (`BASELINE_PAIR_STEPS`), not at 31k, 33k, 34k or
61–65k; this table uses R-mxrv's own probe record at every step instead.

- The memory still pays for itself only by making up what the trunk loses; no ray run is ahead of R-mxrv beyond
  trajectory noise (±8).
- Rays-file (one set, file only, 3 × 2¹⁷ × 16) gets about half of Early rays-tall's memory pElo effect and 72% of its NLL
  effect at the same steps (30–58k: +2.2 vs +4.1 pElo, 7.0 vs 9.5 NLL) with a quarter of the sets; neither beats R-mxrv.
- Early rays-tall (inserted after block 2) uses the rays differently from the late-insertion runs: over 87–89k,
  dropping diagonal costs 2.4 NLL / 2.6 pElo, file 2.1 / 1.2, rank 0.5 / 0.9, antidiagonal −0.5 / −0.1. In Rays and
  Rays-tall the file rays carry nearly everything (drop file 7–8 NLL; diagonal 1.5–2.9).
- The 66k LR-cycle peak dip cut the memory effect to +1.0; it was back to +2.7 to +5.5 by 67–70k.
- `--analyze-engram` (`analyze-engram/`): median table-row drift from the rebuilt initial rows is 5e-6 to 1e-5
  (relative), at most 9%, and ≤ 0.02% of rows moved more than 1%. The tables are still their random init; the
  memory is fixed random features of each ray read through the learned W_V / W_K (effective ranks 80 of 96, 44 of 48).
  The tables' share of the squared gradient is about 4e-6 (telemetry).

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

## Update (2026-12-10, later): Engram table LR multiplier 250×

Early rays-tall (from 90,624) and Rays-file (from 59,663) were resumed exact at `engram_table_lr_multiplier` 250 (was 1). Large set (90,378 puzzles), scalar pElo, mean over the same checkpoints in every column. NLL columns: gain × 1000, positive = the first model is better.

| Run | Window | LR mult. | Ckpts | On | Off | R-mxrv | On−off | On−R-mxrv | Off−R-mxrv | NLL on vs off | NLL on vs R-mxrv | NLL off vs R-mxrv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Early rays-tall | 60–90k | 1× | 31 | 1337.0 | 1333.9 | 1336.3 | +3.1 | +0.7 | −2.4 | +6.4 | +1.0 | −5.4 |
| Early rays-tall | 91–100k | 250× | 10 | 1383.5 | 1381.2 | 1382.9 | +2.3 | +0.6 | −1.7 | +6.2 | +2.6 | −3.5 |
| Rays-file | 30–59k | 1× | 30 | 1259.8 | 1257.6 | 1260.3 | +2.2 | −0.5 | −2.6 | +6.9 | −1.0 | −7.9 |
| Rays-file | 60–70k | 250× | 11 | 1319.9 | 1317.8 | 1321.1 | +2.1 | −1.2 | −3.3 | +6.1 | −1.4 | −7.5 |

Table drift (`analyze-engram/ae-early-95k.txt`, `ae-file-64k.txt`): after ~4,400 steps at 250× the median row drift is 20–35× its 1× value over the whole earlier run, but rows are still ≈ their random init (median drift ≈ 0.02% of norm). No measurable pElo change yet.

## Update (2026-12-11): 250× table LR, more data

Same method as the 2026-12-10 table (R-mxrv = its own probes at the same steps).

| Run | Window | LR mult. | Ckpts | On | Off | R-mxrv | On−off | On−R-mxrv | Off−R-mxrv | NLL on vs off | NLL on vs R-mxrv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rays-file | 30–59k | 1× | 30 | 1259.8 | 1257.6 | 1260.3 | +2.2 | −0.5 | −2.6 | +6.9 | −1.0 |
| Rays-file | 60–69k | 250× | 10 | 1315.5 | 1313.7 | 1317.3 | +1.8 | −1.8 | −3.6 | +5.9 | −2.3 |
| Rays-file | 70–79k | 250× | 10 | 1332.5 | 1328.0 | 1332.5 | +4.5 | +0.0 | −4.5 | +9.0 | −0.9 |
| Rays-file | 80–89k | 250× | 10 | 1351.3 | 1344.4 | 1352.2 | +6.9 | −0.9 | −7.8 | +13.1 | +0.8 |
| Rays-file | 90–99k | 250× | 10 | 1383.9 | 1376.0 | 1383.1 | +7.9 | +0.8 | −7.1 | +15.7 | +3.3 |
| Rays-file | 100–111k | 250× | 12 | 1409.1 | 1399.6 | 1406.7 | +9.5 | +2.4 | −7.1 | +18.3 | +5.1 |
| Early rays-tall | 30–59k | 1× | 30 | 1259.2 | 1255.1 | 1260.3 | +4.1 | −1.1 | −5.2 | +9.6 | −0.1 |
| Early rays-tall | 60–90k | 1× | 31 | 1337.0 | 1333.9 | 1336.3 | +3.1 | +0.7 | −2.4 | +6.4 | +1.0 |
| Early rays-tall | 91–100k | 250× | 10 | 1383.5 | 1381.2 | 1382.9 | +2.3 | +0.6 | −1.7 | +6.2 | +2.6 |
| Early rays-tall | 101–110k | 250× | 10 | 1401.6 | 1397.4 | 1403.8 | +4.2 | −2.2 | −6.4 | +10.0 | −3.8 |
| Early rays-tall | 111–120k | 250× | 10 | 1427.0 | 1420.7 | 1423.5 | +6.3 | +3.5 | −2.8 | +12.1 | +6.6 |
| Early rays-tall | 121–135k | 250× | 15 | 1441.7 | 1433.8 | 1441.3 | +7.9 | +0.4 | −7.5 | +15.8 | +0.2 |
| Rays (control) | 60–90k | 1× | 31 | 1334.9 | 1328.1 | 1336.3 | +6.8 | −1.4 | −8.2 | +14.3 | −2.6 |
| Rays-tall (control) | 60–90k | 1× | 31 | 1337.3 | 1331.7 | 1336.3 | +5.6 | +1.0 | −4.7 | +10.0 | +0.3 |

Table drift (`analyze-engram/ae-file-latest.txt` at 113k, `ae-early-latest.txt` at 144k): median row drift 0.0015 (Rays-file) / 0.0019–0.0021 (Early), ~13× the early-250× reading, ≈0.1% of row norm; 1.3% (Rays-file) / 2.2–3.5% (Early) of rows moved >1%.

Reading: 250× steadily raised how much each model relies on its memory (on−off 2.2 → 9.5 and 3.1 → 7.9; flat or falling at 1×), but the trunk without memory fell behind R-mxrv by about as much, so the net gain over R-mxrv is small: Rays-file −0.5 → +2.4 pElo and NLL −1.0 → +5.1; Early rays-tall flat within noise (−2.2 … +3.5).

## Update (2026-12-19): report revision (controls everywhere, every series to its end, POC-A paired)

Pipeline changes (all still run by `hourly.sh`):

- `probe_all.py`: `POC_A_PAIR_BUILD` (DCM-2833-4af774d5) and `POC_A_PAIR_STEPS` (420,000–430,000): R-mxrv's checkpoints over
  POC-A's resumed segment are probed with POC-A's own build, so POC-A's paired comparisons with R-mxrv are same-build.
  `PAIR_BUILD_FOR_RUN` names the pair build of every run not paired under DCM-2896; such runs are left out of the
  "each Engram run's final step" R-mxrv probes under DCM-2896.
- `analyze.py`: pairs each run with R-mxrv's records from that run's pair build; adds `latest_breakdown` per run (theme and
  rating groups, memory on − off and the control R-mxrv − memory off, at the latest whole-thousand checkpoint with all
  three records), `rmxrv_pair` (R-mxrv pElo/NLL per pair build and step), and `engram_analyzer` (every
  `--analyze-engram` text output parsed: rows unchanged, rows moved >1% in norm, median drift, patterns, lookups in shared
  rows, W_V effective rank; POC-A's from `analyze-engram/ae-poc-a-step<N>.txt`).
- `report.py`: every drawn series runs to the run's last checkpoint; the R-mxrv control beside every result (zero line,
  dashed R-mxrv − memory off, or faint control bars); theme charts at the shared steps (90,000 / 113,000 / 515,000) and
  latest checkpoints with Lichess's theme descriptions; set and branch ablations at 90,000 and over training (incl.
  File every block's five branches); section 6 split into 6.1–6.7 with every telemetry series (contribution, gate, W_V
  norm, gradient share, policy and value loss) and the analyzer table; section 7 POC-A against R-mxrv, paired.
- `charts.js`: bar charts take `rowHeight`; a bar keeps its series' slot when another series has no bar in that group.
- `documentation/dashboards/registry.json`: POC-A segment 1 (session log `dcm_log_20261219-225421.txt`), values from
  `replay.py derive-registry`.
- `probe_all.py` also runs `--analyze-engram` (DCM-3204-2a118779) once on every new whole-thousand POC-A checkpoint →
  `analyze-engram/ae-poc-a-step<N>.txt` / `.json`; a failing analyzer run is logged and does not fail the probe pass.
  `hourly.sh` now commits `analyze-engram/` too (from its next restart; the running loop keeps its old list).
