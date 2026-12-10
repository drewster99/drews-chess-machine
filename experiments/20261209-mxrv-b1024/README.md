# 2026-12-09 — R-mxrv-b1024: R-mxrv from step 0 at batch 1024

**Status:** training, segment 0 (started 2026-12-09 21:21 CST, owner request; target trainer step 1,000,000).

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
| 0 | 0 | — | running | `launch.sh` | `dcm_log_20261209-212120.txt` | `results-seg0.json` |
