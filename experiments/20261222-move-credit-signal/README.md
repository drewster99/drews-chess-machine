# 2026-12-22 — Which signal says a move was good or bad?

**Status (2026-12-23):** the signal measurement is done; of the two training arms, `lambda08` has finished and `uniform`
is training. Plan: `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md`.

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
| `lambda08` | value change | 0.8 | 1.317 | 500,000 → 550,000 | **finished 2026-12-23 02:23:** +165 pElo on puzzles, −21 Elo in games against R-mxrv |
| `uniform` | plain cross-entropy | – | 0.889 | 500,000 → 550,000 | training since 2026-12-23 05:15 |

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

### lambda08 finished: far better at puzzles, slightly weaker in games (2026-12-23)

Over the 30 checkpoints that count (521,000 to 550,000), against R-mxrv at the same steps and on the same batches
(`[BATCH-HASH]` identical at every common line from 500,100 through 550,000):

| | R-mxrv | lambda08 | difference |
|---|---|---|---|
| large-set pElo, mean | 1628.9 | 1794.2 | **+165.4** (every checkpoint ahead, +103 to +212) |
| large-set first choice right | | | +7.8 points |
| 30,000 games | | 10,926 won / 6,335 drawn / 12,739 lost | **47.0%, −21 Elo** (95% range −25 to −17) |

- **The two measures disagree.** By the rule fixed in the plan, `lambda08` does not win: it leads on puzzles and loses in
  games, so the decision is the owner's, with `uniform`'s results beside it.
- **The gap in games did not close:** −30 Elo over 501,000–520,000, then −17, −18 and −28 over each following 10,000 steps.
  Its match score was below 50% at 47 of 50 checkpoints.
- **The puzzle lead does not predict the games:** across the 50 checkpoints the two correlate at 0.14.
- **Limits:** both networks play their first choice, from 500 openings of elite games, against one opponent. Nothing here
  about play with sampled moves, about other opponents, or about self-play training.

| step | puzzles: R-mxrv | lambda08 | difference | games: won / drawn / lost | score | Elo | 95% range |
|---|---|---|---|---|---|---|---|
| 521,000 | 1641 | 1829 | +189 | 345 / 248 / 407 | 46.9% | -22 | -40 to -3 |
| 522,000 | 1700 | 1835 | +135 | 387 / 194 / 419 | 48.4% | -11 | -31 to +9 |
| 523,000 | 1662 | 1822 | +160 | 363 / 210 / 427 | 46.8% | -22 | -41 to -3 |
| 524,000 | 1589 | 1758 | +170 | 385 / 181 / 434 | 47.5% | -17 | -37 to +3 |
| 525,000 | 1624 | 1773 | +149 | 350 / 242 / 408 | 47.1% | -20 | -38 to -2 |
| 526,000 | 1600 | 1719 | +120 | 353 / 217 / 430 | 46.2% | -27 | -45 to -8 |
| 527,000 | 1633 | 1757 | +124 | 411 / 165 / 424 | 49.4% | -5 | -24 to +15 |
| 528,000 | 1619 | 1765 | +145 | 372 / 217 / 411 | 48.0% | -14 | -32 to +5 |
| 529,000 | 1621 | 1779 | +158 | 367 / 198 / 435 | 46.6% | -24 | -42 to -5 |
| 530,000 | 1646 | 1816 | +170 | 377 / 224 / 399 | 48.9% | -8 | -27 to +12 |
| 531,000 | 1664 | 1840 | +176 | 393 / 220 / 387 | 50.3% | +2 | -17 to +21 |
| 532,000 | 1669 | 1839 | +170 | 355 / 212 / 433 | 46.1% | -27 | -46 to -8 |
| 533,000 | 1647 | 1823 | +176 | 391 / 231 / 378 | 50.6% | +5 | -15 to +24 |
| 534,000 | 1627 | 1838 | +212 | 387 / 179 / 434 | 47.6% | -16 | -36 to +3 |
| 535,000 | 1592 | 1748 | +157 | 325 / 220 / 455 | 43.5% | -45 | -65 to -26 |
| 536,000 | 1606 | 1767 | +161 | 354 / 236 / 410 | 47.2% | -19 | -38 to -1 |
| 537,000 | 1582 | 1685 | +103 | 379 / 178 / 443 | 46.8% | -22 | -42 to -2 |
| 538,000 | 1627 | 1829 | +202 | 325 / 242 / 433 | 44.6% | -38 | -57 to -18 |
| 539,000 | 1631 | 1796 | +165 | 394 / 200 / 406 | 49.4% | -4 | -23 to +15 |
| 540,000 | 1627 | 1818 | +192 | 382 / 202 / 416 | 48.3% | -12 | -31 to +7 |
| 541,000 | 1662 | 1835 | +174 | 382 / 220 / 398 | 49.2% | -6 | -25 to +14 |
| 542,000 | 1674 | 1846 | +172 | 379 / 200 / 421 | 47.9% | -15 | -33 to +4 |
| 543,000 | 1649 | 1804 | +155 | 398 / 197 / 405 | 49.6% | -2 | -21 to +17 |
| 544,000 | 1600 | 1809 | +209 | 355 / 221 / 424 | 46.6% | -24 | -43 to -5 |
| 545,000 | 1524 | 1736 | +212 | 348 / 193 / 459 | 44.5% | -39 | -58 to -20 |
| 546,000 | 1589 | 1726 | +136 | 320 / 232 / 448 | 43.6% | -45 | -64 to -26 |
| 547,000 | 1616 | 1779 | +163 | 381 / 188 / 431 | 47.5% | -17 | -37 to +2 |
| 548,000 | 1624 | 1824 | +200 | 296 / 196 / 508 | 39.4% | -75 | -94 to -56 |
| 549,000 | 1652 | 1810 | +158 | 343 / 241 / 416 | 46.4% | -25 | -44 to -6 |
| 550,000 | 1673 | 1821 | +149 | 329 / 231 / 440 | 44.5% | -39 | -58 to -19 |
| all 30 | | | +165 | 10926 / 6335 / 12739 | 47.0% | -21 | -25 to -17 |

**Why `uniform` started three hours late:** the battery pause of 2026-12-22 made zsh report status 145 for a trainer that
later finished cleanly, and `run_arms.sh` took it for a failure. It now reads the arm's own results instead.
