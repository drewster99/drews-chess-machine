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
