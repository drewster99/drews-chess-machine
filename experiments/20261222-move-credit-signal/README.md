# 2026-12-22 — Which signal says a move was good or bad?

**Status:** measurement done; no training was run. Plan: `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.

## Question

The policy loss pushes each played move up or down by `A = z − v`: the game's final result minus the value head's
estimate before the move. A good move in a lost game is pushed down. Does the change in the network's own value estimate
over the next few plies identify bad moves better than the final result does?

## Method

- **Moves:** 6,652 moves from the elite corpus `20260704-215145-op24Gp` (shards 8, 19, 30, 36), one random ply per game,
  games kept in proportion to their length as in the replay buffer.
- **Referee:** Stockfish dev-20260529-b1053e60, 20,000 nodes per search, one thread. A move's loss is the drop in win
  probability from the best move to the played one (`1 / (1 + exp(−0.00368208·cp))`). It measures; it never trains.
- **Signals:** for each network, `v = p_win − p_loss` for the position before the move and the next plies of the game.
- **Networks:** R-mxrv at 990,000 and at 500,000 (the planned fork point); R-k15 at 75,000 scored only on shards 30 and
  36, which it had not trained on.

## Result

| signal | R-mxrv 500,000 | R-mxrv 990,000 | R-k15 75,000, unseen games |
|---|---:|---:|---:|
| **Correlation with move quality** | | | |
| final result (now) | 0.095 | 0.094 | 0.098 |
| blend over 8 plies, λ 0.8 | 0.243 | 0.253 | 0.216 |
| **Push-down weight on real mistakes (loss ≥ 0.05)** | | | |
| final result (now) | 16.2% | 16.1% | 15.7% |
| blend over 8 plies, λ 0.8 | 27.6% | 29.5% | 28.4% |
| share of all moves that are mistakes | 11.8% | 11.8% | 10.8% |

All signals, intervals and weights: `results.md`.

## Limits

- It measures the signal, not whether training on it makes a stronger network.
- Elite-corpus games only: nothing here about self-play games or weaker players.
- About 70% of the push-down weight still lands on moves that lose less than 0.05.
- R-mxrv had already trained on these games; R-k15's column is the unseen check.
- A 20,000-node search is itself imperfect, so small losses are noisy.
- λ 0.5 to 0.9 are not separable from each other here (the intervals overlap).

## Reproduce

Needs Python with `chess` (python-chess), `~/bin/stockfish`, the corpus and the frozen build. About two minutes.

```bash
OUT=$(mktemp -d); M=~/Library/Application\ Support/DrewsChessMachine
python sample_and_referee.py --out $OUT          # 6652 moves, 54986 positions, loss>=.10: 348, >=.05: 783
"$M/FrozenBuilds/DCM-3215-c2df6864.app/Contents/MacOS/DrewsChessMachine" \
  --probe-model "$M/Models/20261201-mxrv-elite-unlik-latest-step500000.safetensors" \
  --probe-set-file $OUT/positions.json --probe-out $OUT/a.sum --probe-positions-out $OUT/a.jsonl
python3 score_signals.py --data $OUT --network "R-mxrv 500,000" $OUT/a.jsonl 8,19,30,36
```

Other networks: `20261201-mxrv-elite-unlik-latest-step990000`, and
`20261220-k15-1x15x15-128-rayfile-step0-latest-step75000` with shards `30,36`.
`moves.json.gz` holds the sampled moves with the referee's scores; `positions.json` is rebuilt by the first script.

## Training check and arms (phases 2 and 3)

The plan and the decision rule fixed in advance: `../../documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.
Every run here is an exact resume of R-mxrv's step-500,000 save, on R-mxrv's own batches, so R-mxrv's record is the control.

| run | credit | λ | policy loss weight | steps | result |
|---|---|---|---|---|---|
| `plumb` | value change | 1 | 1 | 500,000 → 501,000 | byte-identical to R-mxrv at 501,000 |
| `calib` | value change | 0.8 | 1 | 500,000 → 500,400 | mean weight per move 0.6749 (R-mxrv 0.8888) |
| `lambda08` | value change | 0.8 | 1.317 | 500,000 → 550,000 | running first |
| `uniform` | plain cross-entropy | – | 0.889 | 500,000 → 550,000 | after `lambda08` |

```bash
X=experiments/20261222-move-credit-signal             # build: frozen-build.txt
DCM_ACCEPT_INEXACT=params $X/launch.sh plumb 1000
python3 $X/check_against_rmxrv.py <its session log> <its step-501000 checkpoint>
DCM_ACCEPT_INEXACT=params,move_credit $X/launch.sh calib 400
$X/run_arms.sh lambda08 uniform                       # both arms, scored on the large set as they go
```

### Early reading at 509,000: better at puzzles, worse at ordinary moves (2026-12-22)

- **Puzzles:** `lambda08` leads R-mxrv at all nine checkpoints, by 111 pElo on average on the large set and 117 on the wide set.
- **Ordinary positions:** 2,000 positions from held-out October 2026 games (`20261108-100629-lahw9i`), each network's first
  choice graded by Stockfish at depth 14, averaged over 501,000, 505,000 and 509,000, 95% interval over positions:

| | R-mxrv | lambda08 | difference |
|---|---|---|---|
| mean loss against Stockfish's best | 67.8 cp | 77.3 cp | +9.5 (4.6 to 14.2) |
| chose Stockfish's best | 45.7% | 44.0% | -1.7 points (-2.8 to -0.6) |
| loses 300 cp or more | 5.4% | 6.6% | +1.2 points (0.7 to 1.7) |
| first choice is a capture (Stockfish's: 20.3%) | 23.5% | 25.1% | +1.6 points (0.9 to 2.3) |

- It finds slightly more of the best moves that are captures (69.9% against 68.5%) and fewer that are quiet (37.4% against 39.9%).
- So puzzle pElo alone cannot decide phase 3: puzzles always have a winning tactic, ordinary positions mostly do not.

```bash
<DCM-3234> --freeze-checkpoint-list <probe lines of the steps> --checkpoint-list-out <list.json>       # one list per network
<DCM-3234> --stockfish-loss --checkpoint-list <list.json> --loss-steps 501000,505000,509000 --stockfish ~/bin/stockfish \
  --stockfish-cache <Insight/stockfish-cache> --loss-out <folder> --loss-corpus 20261108-100629-lahw9i
python3 compare_stockfish_loss.py <R-mxrv folder> <arm folder>      # the rows are kept in stockfish-loss/*.jsonl.gz
```

### Games at every checkpoint: lambda08 loses to R-mxrv through 509,000 (2026-12-22)

- Each checkpoint played 1,000 games against R-mxrv's checkpoint at the same step: 500 openings from held-out elite games,
  each twice with the colors swapped, both networks playing their first choice.
- `lambda08` scored below 50% at all nine checkpoints, 44.8% in all: -36 Elo (95% range -42 to -30, over the openings).
- This agrees with the Stockfish check above and not with the puzzles, where it leads by 111 pElo.
- Both networks play without temperature here, so this says nothing about play with sampled moves.

| step | puzzles: R-mxrv | lambda08 | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 501,000 | 1677 | 1785 | +109 | 342 / 222 / 436 | 45.3% | -33 | -53 to -13 |
| 502,000 | 1659 | 1778 | +118 | 354 / 240 / 406 | 47.4% | -18 | -36 to -1 |
| 503,000 | 1661 | 1770 | +109 | 306 / 204 / 490 | 40.8% | -65 | -84 to -45 |
| 504,000 | 1595 | 1758 | +163 | 339 / 243 / 418 | 46.1% | -28 | -46 to -9 |
| 505,000 | 1653 | 1728 | +76 | 339 / 204 / 457 | 44.1% | -41 | -60 to -23 |
| 506,000 | 1615 | 1669 | +54 | 308 / 241 / 451 | 42.9% | -50 | -69 to -31 |
| 507,000 | 1611 | 1709 | +97 | 307 / 213 / 480 | 41.3% | -61 | -80 to -42 |
| 508,000 | 1603 | 1742 | +139 | 379 / 229 / 392 | 49.4% | -5 | -23 to +14 |
| 509,000 | 1629 | 1764 | +135 | 364 / 194 / 442 | 46.1% | -27 | -46 to -8 |
| all 9 | | | +111 | 3038 / 1990 / 3972 | 44.8% | -36 | -42 to -30 |

Checks of the match itself, on the same build and openings:

- R-mxrv 509,000 against itself: 50.0%, 497 of 500 opening pairs exactly even.
- R-mxrv 509,000 against its own 1,000-step checkpoint: won 971, drew 29, lost 0 (98.6%); with the two swapped, 1.5%.
- R-mxrv 100,000 against 500,000: 24.1% (-199 Elo).

```bash
python3 play_matches.py lambda08 uniform --follow      # build: match-build.txt; one line per match in matches-<run>.jsonl
python3 match_table.py lambda08 501000 509000          # the table above
```
