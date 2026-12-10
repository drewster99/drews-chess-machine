# 2026-12-09 — R-mxrv-b1024: R-mxrv from step 0 at batch 1024

**Status:** stopped by the owner 2026-12-09 ~22:35 at trainer step 9,365 (SIGINT; stop save `20261209-mxrv-b1024-latest-step9365.safetensors`). Started 21:21 CST.

**Question:** how does R-mxrv's training change when the batch is 1024 positions instead of 4096, with every other setting the same?

- **Identical to R-mxrv** (`../20261201-mxrv-5x3x3-elite/`):
  - start model `20261201-041023-20261201-3-MxRV-manual.safetensors` (5 blocks 3×3, 128 channels, 1,788,975 parameters);
  - frozen build DCM-2701-e5e79ab2;
  - elite corpus `20260704-215145-op24Gp`, 7 epochs allowed, step limit 1,000,000;
  - run seed 7039237889981393104 (R-mxrv drew it; here it is passed with `--seed`).
- **Only difference:** `parameters.json` sets `training_batch_size` 1024; R-mxrv used 4096. Every other key matches R-mxrv's file exactly (checked by script).
- **What follows from that:**
  - The LR schedule is the same per trainer step (0.002 ↔ 0.02 cycle, 10k period; `sqrt_batch_scaling_lr` off). At equal steps this run has seen a quarter of the positions.
  - The replay ratio target (0.48) is the same, so the corpus is fed about 2,133 positions per step instead of about 8,533.
  - The batches differ from R-mxrv's, so batch hashes will not match.
- **Out-model stem:** `20261209-mxrv-b1024-latest`, a checkpoint every 1,000 steps. Run ID B0A5C8DA-7617-42C4-B720-C428EE4C209B, log `dcm_log_20261209-212120.txt`.
- **Probes:** the large puzzle set (90,378 puzzles), every checkpoint, through `../20261209-engram-series-analysis/probe_all.py` (run `rmxrv-b1024`), written to `large_probe.jsonl`.

| seg | start | end | how it ended | launcher | log | results |
|---:|---:|---:|---|---|---|---|
| 0 | 0 | 9,365 | owner stop (SIGINT, save at 9,365) | `launch.sh` | `dcm_log_20261209-212120.txt` | `results-seg0.json` |

## Result at the stop

Large set (90,378 puzzles) against R-mxrv at the same step: 1k−5k within ±26 pElo; 6k 898.1 vs 1001.6 (−104). Wide set (4,435): 6k 882.0 vs 975.2, 9k 1004.3 vs 1088.1. Per position fed it was far ahead (6k steps = R-mxrv's ~1.5k positions: 898 vs 583–663 at 765–1,000).
