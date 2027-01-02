# Depth vs width with 7×7 convs: 4 blocks @64 vs 1 block @128

**Status:** planned, not started.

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

- `parameters.json` is a copy of `../20261222-move-credit-signal/parameters-ce-from-init.json`: batch 4096, LR cycling 0.002–0.02 every 10,000 steps, momentum 0.9, weight decay 0.0003, policy loss plain cross-entropy (`policy_move_credit` 2).
- Plain cross-entropy does not use the value head to weight moves, so a value-head problem cannot distort the policy targets. It beat R-mxrv's loss by 170 Elo at 100,000 steps (E-0035).
- Elite corpus `20260704-215145-op24Gp`, run seed 7039237889981393104, build 3234, to trainer step 120,000. These match `mxrv_ce_from_init` (5×128, 3×3, 1.79M), which serves as a reference.

## Steps

1. Wait for `mxrv_ce_from_init` to reach 1,000,000; `run.sh` refuses to start beside another replay.
2. `./run.sh 4x64`, then `./run.sh 1x128`. Each stops if the minted model's parameter count is not the one above.
3. Check that the runs trained on the same batches: `scripts/compare_batch_hashes.py` on the two session logs.
4. `./match.sh`: 2,000 games at 20,000, 60,000 and 120,000 steps. Also compare puzzle results, value-head health and step time.

## Reading the result (4×64 against 1×128 at 120,000)

| Result | Meaning |
|---|---|
| One side ahead by 25 Elo or more, with the range clear of 0 | That shape wins at this size. Repeat with a second seed before building on it. |
| Anything else | Unproven: train both again with a second seed. |

The only measurement of noise between training runs is 11 Elo, from one pair, hence the 25.

## Limits

- One seed each.
- Reach is close, not equal: 1×128 only just spans the board, 4×64 does so several times over.
- Equal steps are not equal time. Report Elo at equal training hours as well if the step times differ.
