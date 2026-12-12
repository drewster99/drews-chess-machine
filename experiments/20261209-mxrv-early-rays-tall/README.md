# Early rays-tall

R-mxrv's step-0 model grafted with an Engram branch of rank, file, diagonal and antidiagonal ray tables (4 sets × 3 heads × 2¹⁶ rows × 8) after block 2 of 5, trained on R-mxrv's batches (same corpus,
seed `7039237889981393104`, parameters and LR cycle), target trainer step 1,000,000. Analysis: E-0031,
`../20261209-engram-series-analysis/`.

**Status:** stopped by owner 2026-12-11 20:58 at trainer step 144,117 (abort save `20261209-mxrv-early-rays-tall-step0-all-latest-step144117.safetensors`).

| Segment | Start | End | Ended by | Build | Table LR multiplier | Launch | Log |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 90,624 | owner stop 2026-12-10 09:38 (SIGINT, save at 90,624) | DCM-2896-036c2a81 | 1.0 | `launch-step0.sh` | `dcm_log_20261209-010813.txt` |
| 1 | 90,624 | 144,117 | owner stop 2026-12-11 20:58 (SIGINT, abort save at 144,117) | DCM-2898-4886bc9d | 250 (`parameters-lr250.json`) | `launch-seg1.sh` | `dcm_log_20261210-094009.txt` |

Segment 1 resumed EXACT (`[RESUME] build changed (2896 → 2898), behavior fingerprint matches`; `[RESUME-DIFF]
engram_table_lr_multiplier: parent=1.0 this_run=250.0`). Owner order 2026-12-10, after `--analyze-engram` showed the
tables still at their random init under multiplier 1 (median row drift ~1e-5). Build 2898 differs from 2896 only in
the multiplier's declared range (0…100 → 0…1000).
