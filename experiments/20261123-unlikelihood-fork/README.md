# 2026-11-23 — Unlikelihood negative-advantage loss: fork of R-elitecyc at 384,964

**Status:** stopped by owner at 875,146 (2026-11-30 22:01 CST); no restart scheduled. Next segment: copy `launch-seg5.sh` with the new start step.

Segments (all frozen build DCM-2701-e5e79ab2, every resume `[RESUME] EXACT`):

| seg | start | end | how it ended | launcher | log | results |
|---:|---:|---:|---|---|---|---|
| 0 | 384,964 | 504,514 | owner stop 2026-11-24 14:15 | `launch.sh` | `dcm_log_20261122-235822.txt` | `results-seg0.json` |
| 1 | 504,514 | 637,457 | owner stop 2026-11-26 14:42 (on battery) | `launch-seg1.sh` | `dcm_log_20261124-181200.txt` | `results-seg1.json` |
| 2 | 637,457 | 714,776 | owner stop 2026-11-27 ~17:10 | `launch-seg2.sh` | `dcm_log_20261126-155001.txt` | `results-seg2.json` |
| 3 | 714,776 | 870,020 | owner stop 2026-11-30 07:29 | `launch-seg3.sh` | `dcm_log_20261127-192648.txt` | `results-seg3.json` |
| 4 | 870,020 | 875,110 | on battery 2026-11-30 15:52 | `launch-seg4.sh` (started 14:00 by `start_seg4_at_1400.sh`) | `dcm_log_20261130-140213.txt` | `results-seg4.json` |
| 5 | 875,110 | 875,146 | owner stop 2026-11-30 22:01 (36 steps after AC start) | `launch-seg5.sh` (via `wait_ac_then_launch.sh 5`) | `dcm_log_20261130-220001.txt` | `results-seg5.json` |

Segment 2 was started on AC power by `wait_ac_then_launch.sh`. Ticks run through `wait_tick_ac.sh`, which waits for each 1,000-step checkpoint, stops waiting if the Mac goes onto battery, and runs `tick.sh`.

## Question

On negative-advantage positions the policy loss today (`complement_ce`) moves the played move's probability to a
target spread uniformly over the other legal moves, which also pushes strong alternatives down and blunders up. The
unlikelihood form, −log(1 − p_played) over the legal moves, pushes the played move down and raises the other legal
moves in proportion to their current probability (illegal moves pushed down). Does that train a stronger policy?

## Design

- **One change:** `negative_advantage_policy_loss` = `unlikelihood` (2) instead of `complement_ce` (1). Parameter added
  in commit 8087f714 (one live enum replacing the Bool `signed_advantage_complement_ce`; off / complement_ce /
  unlikelihood), fixed in e5e79ab2 (branch blend instead of `select`, which MPSGraph cannot differentiate; lock box for
  the live setting).
- **Start:** exact resume of R-elitecyc's `20261011-zlra-elitecyc-latest-step384964.safetensors` (model 20261025-1-qyUf),
  bf16, with the main line's decay schedule `../20261008-zlra-selfplay-lr/parameters-zlra-elitecyc-decay.json` plus the
  new key (`parameters-unlikelihood.json`). Accepted gaps: `schedule` (as for the main line's segment 14) — the loss
  change is logged `[RESUME-DIFF] negative_advantage_policy_loss: parent=1 this_run=2`. Behavior fingerprint matched
  across build 2523 → 2701.
- **Baseline, no control arm** (owner: GPU time is scarce): R-elitecyc's own record from 384,964 — lichess-wide every
  1,000 steps (`../20261008-zlra-selfplay-lr/tables/wide_pelo_record.json`, key `elitecyc`), lichess-large every 10k
  (`../20261108-elitecyc-heldout/large_probe.jsonl`). Batches must match R-elitecyc's at the same trainer steps
  (`[BATCH-HASH]`); a mismatch would break the pairing.
- **Build:** frozen DCM-2701-e5e79ab2. The always-built unlikelihood branch costs ~15 ms/step (+4%) on the small
  benchmark model (`../20261122-memory-footprint/train-steptype-bench-6x3x3-64-negadv.txt`).
- Out-model stem `20261123-zlra-elitecyc-unlik-latest`; launcher `launch.sh`.

## Results (to 504,514)

Paired with R-elitecyc (identical batches) from 384,964:

| step | Δ lichess-large pElo (unlik − R-elitecyc) |
|---:|---:|
| 390k | +10.8 |
| 400k | +19.3 |
| 410k | +20.3 |
| 420k | +10.1 |
| 430k | +21.7 |
| 440k | +17.9 |
| 450k | +15.5 |
| 460k | +18.3 |
| 470k | +16.6 |
| 480k | +22.4 |
| 490k | +13.6 |
| 500k | +25.5 |

- Ahead on lichess-large at all 12 checks (mean +17.7); fork best large 1820.7 at 504k.
- lichess-wide pElo: early dip (−41 at 385k, loss switched at LR 0.016), level by 387k, then mostly ahead (+20 mean over 495k–504k).
- lichess-wide NLL ~0.29 lower throughout; mostly calibration (complement CE's uniform target spreads mass onto junk moves), not ranking. Large-set top-1 at 440k: 54,111 vs 53,355 of 90,378 (+1.4%).
- Policy entropy ~2.2 nats vs ~2.8; gNorm steady ~0.75–0.85; no instability.
- No control arm: a single run against R-elitecyc's record.

Per-1000 table: `table.py`; large-set probes: `large_probe.jsonl`.

## Results (504,514 to 836,000)

Δ lichess-large pElo (unlik − R-elitecyc), paired on identical batches:

| step | Δ | step | Δ | step | Δ | step | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 510k | +22.5 | 600k | +22.2 | 690k | +20.9 | 780k | +20.7 |
| 520k | +20.7 | 610k | +24.3 | 700k | +24.0 | 790k | +19.1 |
| 530k | +17.6 | 620k | +23.3 | 710k | +27.8 | 800k | +26.2 |
| 540k | +22.6 | 630k | +25.1 | 720k | +22.5 | 810k | +21.5 |
| 550k | +19.6 | 640k | +19.6 | 730k | +22.1 | 820k | +20.2 |
| 560k | +22.5 | 650k | +22.8 | 740k | +23.9 | 830k | +24.4 |
| 570k | +26.8 | 660k | +25.3 | 750k | +23.1 | | |
| 580k | +25.5 | 670k | +24.6 | 760k | +26.5 | | |
| 590k | +23.5 | 680k | +27.5 | 770k | +24.0 | | |

- Ahead on lichess-large at all 45 checks from 390k to 830k (mean +21.7, range +10.1 to +27.8). Mean per segment: seg 0 +17.7, seg 1 (510k–630k) +22.8, seg 2 (640k–710k) +24.1, seg 3 (720k–830k) +22.9. The lead grew over the first ~120k steps, then held around +23 with no trend.
- Large-set detail at 830k: top-1 54,894 vs 53,863 of 90,378 (+1,031, +1.1%); top-5 82,762 vs 81,611; NLL 1.4756 vs 1.7803.
- Fork's best on lichess-large: pElo 1832.0 at 737k; NLL 1.4611 at 835k (lowest so far).
- lichess-wide is noisier: the lead swings tick to tick, from +4.1 (770k) to +31.6 (817k), and has narrowed for stretches (around 680k–690k, 698k–704k, 826k–833k) that recovered each time. The large set did not narrow at the same points.
- Within each LR cycle, pElo on both sets tends to dip near the cycle peak (fed LR 0.0008–0.001) and recover within one to three ticks.
- Training: policy entropy ~2.2 nats; gNorm 0.84–1.08 over segments 2–3 (up from ~0.75–0.85 in segment 0), far under the 15.0 clip; only alarm `policy_offset_drift` (warning, log-only, value ~8.58, present in every segment). pD follows the batches and matches R-elitecyc at the same steps, e.g. 0.713 at 716,000 in a draw-heavy stretch of the corpus for both runs.
- R-elitecyc's own large-set record ends at 800k. From 810k its 10k checkpoints are probed on the same set with the same build (DCM-2701), appended to `../20261108-elitecyc-heldout/large_probe.jsonl` by `wait_tick_ac.sh`. R-elitecyc's wide-set checkpoints were thinned to one per 10k over 720k–790k, so the wide comparison there exists only at 10k steps.
