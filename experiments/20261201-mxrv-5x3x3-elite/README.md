# 2026-11-30 — R-mxrv: new 5×3×3 model on the elite corpus

**Status:** finished 2026-12-15 20:16 CST at the step limit, 1,000,000 (`termination_reason: step_limit_reached`). Write-up: E-0032 (`experiments/summaries/E-0032_2026-11-30_mxrv-5x3x3-elite.html`).

| seg | start | end | how it ended | launcher | log | results |
|---:|---:|---:|---|---|---|---|
| 0 | 0 | 765 | on battery 2026-11-30 22:23 (owner standing order) | `launch.sh` | `dcm_log_20261130-221309.txt` | `results-seg0.json` |
| 1 | 765 | 106,140 | on battery 2026-12-01 16:21 (owner standing order; SIGINT, abort save + `-step106140`) | `launch-seg1.sh` (via `wait_ac_then_launch.sh 1`) | `dcm_log_20261130-222312.txt` | `results-seg1.json` |
| 2 | 106,140 | 382,386 | owner stop 2026-12-03 23:06 for the value-baseline A/B test | `launch-seg2.sh` | `dcm_log_20261201-184016.txt` | `results-seg2.json` |
| 3 | 382,386 | 440,982 | owner stop 2026-12-04 for the Engram POC runs | `launch-seg3.sh` | `dcm_log_20261204-081726.txt` | `results-seg3.json` |
| 4 | 440,982 | 502,757 | owner stop 2026-12-05 for Engram POC-F/G | `launch-seg4.sh` | `dcm_log_20261205-002505.txt` | `results-seg4.json` |
| 5 | 502,757 | ~609,493 | GPU fault 2026-12-07 19:06 (macOS GPU reset, "innocent victim"; exit 36, no save after the fault); last save 609,000 at 19:00 | `launch-seg5.sh` | `dcm_log_20261206-110019.txt` | `results-seg5.json` |
| 6 | 609,000 | 1,000,000 | step limit 2026-12-15 20:16 (started 2026-12-09 22:32, owner: continue; `[RESUME] EXACT`) | `launch-seg6.sh` | `dcm_log_20261209-223228.txt` | `results-seg6.json` |

A 22:11:53 log (`dcm_log_20261130-221153.txt`, run 15E98255) is a launch that was cancelled during prefill: no step trained, no file written.

- **Start model:** owner-built `20261201-041023-20261201-3-MxRV-manual.safetensors` (model 20261201-3-MxRV, preset v5_mini_3x3; built in GUI build 2687): 5 blocks 3×3, 128 channels, basic25 input, SiLU pre-activation, `clean_add` skips, layer-norm block output, no SE / ReZero, stem 5×5, intermediate_conv policy head (128 pre-conv ch, fp32_from_pre_bn tail), W/D/L value head (24 conv ch, 128 hidden), He final inits, bf16; 1,788,975 parameters.
- **Corpus:** elite `20260704-215145-op24Gp`, 7 epochs allowed.
- **Parameters** (`parameters.json`): the unlikelihood fork's file with only its first keyframe kept — R-elitecyc's 0.002 ↔ 0.02 cosine cycle (10k period, momentum 0.9) held for the whole run, no decay to small LRs (owner: "our larger size LR schedule that doesn't go down to the very small sizes"); `negative_advantage_policy_loss` = unlikelihood (2).
- **Build:** frozen DCM-2701-e5e79ab2. Run ID 5D17A5D6-0557-4563-904B-F9E4FBF8CE11, seed 7039237889981393104 (drawn).
- **Out-model stem** `20261201-mxrv-elite-unlik-latest`, checkpoint every 1,000 steps. ~520 ms/step at start.

## Results (E-0032)

| step | large pElo | large NLL | top-1 % | top-5 % | wide pElo |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 1,404.9 | 2.0314 | 40.8 | 80.0 | 1,427.1 |
| 200,000 | 1,557.4 | 1.7973 | 48.1 | 85.2 | 1,570.9 |
| 300,000 | 1,600.0 | 1.7377 | 50.1 | 86.8 | 1,608.3 |
| 400,000 | 1,632.8 | 1.6901 | 51.7 | 87.6 | 1,652.5 |
| 500,000 | 1,671.0 | 1.6490 | 53.5 | 88.6 | 1,697.3 |
| 600,000 | 1,680.7 | 1.6178 | 53.9 | 89.4 | 1,707.6 |
| 700,000 | 1,705.2 | 1.6003 | 55.1 | 89.5 | 1,724.6 |
| 800,000 | 1,692.1 | 1.6063 | 54.5 | 89.3 | 1,703.4 |
| 900,000 | 1,705.2 | 1.5958 | 55.1 | 89.6 | 1,695.7 |
| 1,000,000 | 1,703.0 | 1.6051 | 55.0 | 89.5 | 1,725.6 (990,000) |

- Large-set pElo, mean of each 100,000-step window: 1,235.8 / 1,466.9 / 1,544.8 / 1,598.8 / 1,625.1 / 1,641.3 / 1,663.3 / 1,668.7 / 1,680.4 / 1,688.3. Still rising at 5–22 per window at the end.
- Single checkpoints swing about ±30 with the LR cycle; the highest, 1,755.5 at 913,000, is one checkpoint.
- Totals: 97,208,681 games fed (6 epochs), 254.7 h of training time (sleep-clamped), 274.5 h wall.
