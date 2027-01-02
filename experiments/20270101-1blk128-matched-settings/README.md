# 2027-01-01: one block of 128 channels again, with the two-block run's settings

**Status:** stopped by the owner on 2027-01-02 01:03 EST, just after its save at step 3,000. It never reached a step where the comparison means
anything, so the question below is still open. It had started 2027-01-01 23:07 EST beside `ce-from-init` on the same GPU.

## Question

[The July comparison](../20260711-qeu8-1blk128-width-depth/README.md) had two blocks of 64 channels (`qeu8`, 3.93M
parameters) beating one block of 128 (`qeu8b1128`, 7.75M) by 83 Elo at 120,000 steps. The two runs did not use the same
training settings. Does the two-block network still win when they do?

## What was different in July

| | 2 x 64 (`qeu8`) | 1 x 128 (`qeu8b1128`) | This run (1 x 128) |
|---|---|---|---|
| Momentum | 0.93 | 0.90 | **0.93** |
| Weight decay | 0.00025 | 0.0005 | **0.00025** |
| Restarts before step 120,000 | 2, at 41,407 and 108,915 (game data from the start again, velocity zeroed) | none | none |
| Value-head drift bug (fixed 2026-09-30) | degraded by 67,500 | gradient norm doubled from about 56,000 | fixed |
| Build | 2013 | 2080 | 3256 |

Everything else the logs record is equal: learning rate 0.01 (fixed, 500 warmup steps), batch 4096, gradient clip 30,
policy smoothing 0.1, value smoothing 0.013, complement cross-entropy on, replay ratio 0.48, buffer 1,000,000, corpus
`20260624-192615-w3aA5b` from game 0.

## Why this one was rerun

- It was the run hurt earlier by the value-head bug, so its old result is the less trustworthy of the two.
- The fixed build can only help the rerun. If 1 x 128 still loses, the result is firm. If it wins or ties, the bug fix and
  other changes since July could be part of the reason, and 2 x 64 needs the same rerun before concluding.

## How it is judged

- **Step 41,000 is the clean comparison.** Up to there `qeu8` is one unbroken run, before its restarts and before the bug
  showed. Step 20,000 is a second one.
- Step 120,000 is compared too, because the 83 Elo came from there, but `qeu8` had been restarted twice by then.
- Measures: head-to-head games, the large puzzle set, and the wide set from the dashboard. The old 1 x 128 run at the same
  steps shows what the settings and the newer build changed together.

## Limits

- One run each, so small differences (under about 25 Elo) prove nothing.
- It changes width and depth together, so it cannot say which of them matters.
- July drew batches without a per-game cap; today's setting stops at 400 per game, which the largest count seen (65 of
  4,096) never reaches.
- July's run seeds were not recorded, so the batches are not identical, only drawn the same way.

## Reproduce

`launch.sh` (build in `frozen-build.txt`, settings in `parameters.json`, seed 20270101). It starts from the same untrained
file as in July, `20260711-qeu8-1blk128-fresh.safetensors` (model `20260711-16-VRR4`). A 60-step check on 2027-01-01 logged
the intended settings with no alarm or refusal.
