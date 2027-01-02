# Depth vs width with 7×7 convs: 4 blocks @64 vs 1 block @128

**Status:** ordered by the owner (unlikelihood loss, elite corpus, 300,000 steps each unless told otherwise, 10,000 games at every 1,000 steps, both trained at the same time); running since 2027-01-02.

## Question

At equal size, is a small network better deep and narrow or shallow and wide?

The earlier pair, `qeu8` (2×64) vs `qeu8b1128` (1×128), could not answer it. 1×128 had twice the parameters, lower momentum (0.9 vs 0.93) and higher weight decay (0.0005 vs 0.00025), and the bf16 value-head drift had broken its value head by the 120,000-step match.

## The two networks

| | 4×64 | 1×128 |
|---|---:|---:|
| Stem, 3×3 | 14,656 | 29,312 |
| Block convs, 7×7 | 1,605,632 | 1,605,632 |
| Norms | 2,816 | 1,792 |
| Policy head, K = 128 | 18,508 | 26,700 |
| Value head, 16 → FC64, W/D/L | 66,883 | 67,907 |
| **Total** | **1,708,495** | **1,731,343** |
| Reach in squares (7 covers the board) | 25 | 7 |

Shared: basic25 input, pre-activation SiLU, no SE, no ReZero, plain-add skip, LayerNorm on the output, bf16 with the fp32 policy tail. The two architecture files differ only in label, block count and width.

## Training, the same for both

- `parameters.json` is R-mxrv's (`../20261201-mxrv-5x3x3-elite/parameters.json`) with `policy_move_credit` 0 stated, so a saved setting cannot change it: batch 4096, LR cycling 0.002–0.02 every 10,000 steps, momentum 0.9, weight decay 0.0003, `negative_advantage_policy_loss` 2 (unlikelihood).
- This loss weights each move by game result minus predicted value, so the value head affects policy training. Watch both value heads.
- Elite corpus `20260704-215145-op24Gp`, run seed 7039237889981393104, build 3234, to trainer step 300,000. Settings, seed and corpus match R-mxrv (`rmxrv`, 5×128, 3×3, 1.79M; build 2701), which serves as a reference.

## Steps

1. `./run_all.sh` trains both at the same time and plays each match as soon as both files for a step exist. Each arm stops if its minted parameter count is not the one above. Below 8 GB of free disk, `disk_guard.py` freezes both trainers until 12 GB are free.
2. Once it starts, add both runs to `registry.json` and `run_orders.json`.
3. Check that the runs trained on the same batches: `scripts/compare_batch_hashes.py` on the two session logs.
4. Results: `matches.jsonl`, one line per step (10,000 games: 5,000 held-out openings, both colors, first choice). Also compare puzzle results and value-head health.

## Reading the result (4×64 against 1×128 at 300,000)

| Result | Meaning |
|---|---|
| One side ahead by 25 Elo or more over the last LR cycle (290,000–300,000) | That shape wins at this size. Repeat with a second seed before building on it. |
| Anything else | Unproven: train both again with a second seed. |

The only measurement of noise between training runs is 11 Elo, from one pair, hence the 25. More games or checkpoints do not reduce that noise.

## Limits

- One seed each.
- Reach is close, not equal: 1×128 only just spans the board, 4×64 does so several times over.
- Equal steps are not equal time. The two runs share the GPU with each other and with the matches, so measure step time separately with `--train-variant-benchmark`, not from the run logs.
