# Rays-file

R-mxrv's step-0 model grafted with an Engram branch of file-ray tables only (1 set × 3 heads × 2¹⁷ rows × 16) after block 2 of 5, trained on R-mxrv's batches (same corpus,
seed `7039237889981393104`, parameters and LR cycle), target trainer step 1,000,000. Analysis: E-0031,
`../20261209-engram-series-analysis/`.

**Status:** stopped by owner 2026-12-11 20:58 at trainer step 113,721 (abort save `20261209-mxrv-rays-file-step0-latest-step113721.safetensors`).

| Segment | Start | End | Ended by | Build | Table LR multiplier | Launch | Log |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 59,663 | owner stop 2026-12-10 09:38 (SIGINT, save at 59,663) | DCM-2896-036c2a81 | 1.0 | `launch-step0.sh` | `dcm_log_20261209-093517.txt` |
| 1 | 59,663 | 113,721 | owner stop 2026-12-11 20:58 (SIGINT, abort save at 113,721) | DCM-2898-4886bc9d | 250 (`parameters-lr250.json`) | `launch-seg1.sh` | `dcm_log_20261210-093920.txt` |

Segment 1 resumed EXACT (`[RESUME] build changed (2896 → 2898), behavior fingerprint matches`; `[RESUME-DIFF]
engram_table_lr_multiplier: parent=1.0 this_run=250.0`). Owner order 2026-12-10, after `--analyze-engram` showed the
tables still at their random init under multiplier 1 (median row drift ~1e-5). Build 2898 differs from 2896 only in
the multiplier's declared range (0…100 → 0…1000).
