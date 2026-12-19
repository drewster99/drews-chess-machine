# File every block

R-mxrv's step-0 model grafted with five Engram branches of file-ray tables, one after each of the 5 residual blocks
(`engram0` after block 0 … `engram4` after block 4), each 1 set × 3 heads × 4,096 rows × 8, trained on R-mxrv's batches
(same corpus, seed `7039237889981393104`, parameters and LR cycle) with `engram_table_lr_multiplier` 250 from step 0,
target trainer step 1,000,000. Owner order 2026-12-11, after Rays-file and Early rays-tall were stopped. Analysis: E-0031,
`../20261209-engram-series-analysis/` (run `file-every-block`; ablations per branch: `off` = all five, `drop-b<i>` /
`only-b<i>`).

**Status:** segment 0 running since 2026-12-11 21:02.

| Segment | Start | End | Ended by | Build | Table LR multiplier | Launch | Log |
|---|---|---|---|---|---|---|---|
| 0 | 0 | running | | DCM-2898-4886bc9d | 250 (`parameters-lr250.json`) | `launch-step0.sh` | `dcm_log_20261211-210236-2.txt` |

- Architecture: `architecture.json` (format v15); 2,311,215 parameters, of which 491,520 in tables (5 × 3 × 4,096 × 8).
  Each branch: `ray_file`, `splitmix64_bit_slice` (hash seed derived per branch from the init seed), W_V 24 → 128 zero
  init (step 0 = R-mxrv's network), W_K standard, gate `key_value_dot`, tables normal(std 0.5), bf16 storage.
- Graft: `graft.log` (init seed 6460695182397697709, model `20261212-1087-eOrI`).
- Same batches as R-mxrv / Rays-file: `[BATCH-HASH] trainerStep=100 batchHash=1a4b858f03230ea7` matches Rays-file's.
- `parameters-lr250.json` = `../20261201-mxrv-5x3x3-elite/parameters.json` + `"engram_table_lr_multiplier": 250`.

## Results

| Date | What | Where |
|---|---|---|
| 2026-12-19 | Network analysis at 100k, 200k, 300k, 400k, 450k, 471k, 484k, 500k (puzzle sets, held-out vs seen loss, sharpness, layer health, numerics audit, weight analyzers), compared with R-mxrv's analysis at the same steps; Engram analyzer at 100k–500k (table drift, collisions, gates, memory-off test sets) | `network-analysis-20261219/` (`analysis.md`, `engram-pre500k.txt`, `engram-500k.txt`); R-mxrv: `../20261201-mxrv-5x3x3-elite/network-analysis-20261212/` |
