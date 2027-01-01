# Does the value-change signal work on self-play games? (2026-12-31)

Phase 5, step 1 of `documentation/plans-active/MOVE_CREDIT_SIGNAL_PLAN.md` (owner go-ahead 2026-12-31). No training, no app change.

## Question

Today each self-play move is judged by the final result minus the network's value estimate. On elite human games, the change in the network's own value over the next 8 plies (lambda 0.8) matched move quality better (`../20261222-move-credit-signal/`). Is that also true of games a network plays against itself?

## Method

- Each network played itself for 10,000 games through `--play-match`: 5,000 held-out human openings of 8 plies, each twice, both sides sampling at a self-play temperature. Hot is R-fixedlr's schedule (1.0 falling by 0.02 a ply to 0.3); cold is today's default (0.2 to 0.02).
- One random ply after the opening was taken per game, with games kept in proportion to length as in the replay buffer.
- Stockfish (20,000 nodes) judged each sampled move by the win probability it gave up. A mistake gives up 0.05 or more. Stockfish only measures.
- Signals, referee and scoring code are those of the human-game measurement. Ranges are 95% from 400 resamples of the moves.

## Result

| network | temperature (start, decay per ply, floor) | games | mean plies | draws | ended by |
|---|---|---:|---:|---:|---|
| R-fixedlr champion (self-play from scratch) | 1.0,0.02,0.3 | 10,000 | 132 | 80.7% | threefold_repetition 78%, checkmate 19%, stalemate_or_ply_cap 1%, insufficient_material 1%, fifty_move_rule 1% |
| CE 876,000 | 1.0,0.02,0.3 | 10,000 | 101 | 30.1% | checkmate 70%, threefold_repetition 20%, stalemate_or_ply_cap 7%, insufficient_material 3%, fifty_move_rule 0% |
| CE 876,000 | 0.2,0.02,0.02 | 10,000 | 99 | 40.8% | checkmate 59%, threefold_repetition 32%, stalemate_or_ply_cap 6%, insufficient_material 2%, fifty_move_rule 0% |
| relitecyc 760,000 | 1.0,0.02,0.3 | 10,000 | 74 | 7.7% | checkmate 92%, stalemate_or_ply_cap 4%, threefold_repetition 3%, insufficient_material 0%, fifty_move_rule 0% |

| network and games | moves from | moves | mistakes | correlation, final result | correlation, value change | difference [95%] | push-down on mistakes, final result | push-down, value change | difference, points [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R-fixedlr champion (self-play from scratch), hot self-play | all | 4,883 | 50.3% | 0.007 | 0.025 | +0.019 [-0.011, +0.046] | 52.9% | 61.6% | +8.7 [+6.5, +11.0] |
| R-fixedlr champion (self-play from scratch), hot self-play | decisive games | 579 | 54.6% | 0.001 | 0.009 | +0.008 [-0.068, +0.105] | 62.7% | 66.5% | +3.7 [-3.6, +10.8] |
| R-fixedlr champion (self-play from scratch), hot self-play | drawn games | 4,304 | 49.7% | 0.007 | 0.029 | +0.022 [-0.007, +0.048] | 51.2% | 60.8% | +9.6 [+7.7, +12.3] |
| CE 876,000, hot self-play | all | 3,970 | 13.8% | 0.084 | 0.244 | +0.160 [+0.113, +0.206] | 20.6% | 27.3% | +6.7 [+4.3, +9.3] |
| CE 876,000, hot self-play | decisive games | 2,633 | 14.0% | 0.083 | 0.244 | +0.161 [+0.102, +0.214] | 23.4% | 30.6% | +7.1 [+3.2, +10.5] |
| CE 876,000, hot self-play | drawn games | 1,337 | 13.3% | 0.093 | 0.250 | +0.157 [+0.089, +0.219] | 12.9% | 22.8% | +9.9 [+6.0, +13.8] |
| CE 876,000, cold self-play | all | 3,936 | 13.1% | 0.087 | 0.244 | +0.157 [+0.112, +0.206] | 18.5% | 29.5% | +11.1 [+8.0, +14.1] |
| CE 876,000, cold self-play | decisive games | 2,278 | 12.9% | 0.109 | 0.277 | +0.169 [+0.109, +0.223] | 20.8% | 33.9% | +13.1 [+9.2, +16.7] |
| CE 876,000, cold self-play | drawn games | 1,658 | 13.5% | 0.046 | 0.206 | +0.160 [+0.093, +0.229] | 13.3% | 25.8% | +12.5 [+8.8, +15.9] |
| relitecyc 760,000, hot self-play | all | 2,928 | 17.0% | 0.190 | 0.487 | +0.296 [+0.246, +0.351] | 34.3% | 56.8% | +22.5 [+19.3, +26.1] |
| relitecyc 760,000, hot self-play | decisive games | 2,591 | 17.1% | 0.207 | 0.491 | +0.284 [+0.222, +0.342] | 38.0% | 57.6% | +19.6 [+15.8, +23.3] |
| relitecyc 760,000, hot self-play | drawn games | 337 | 16.3% | 0.040 | 0.456 | +0.416 [+0.285, +0.558] | 11.9% | 51.1% | +39.2 [+29.6, +50.6] |
| CE 876,000, elite human games | all | 6,652 | 11.8% | 0.099 | 0.234 | +0.135 [+0.097, +0.169] | 15.9% | 23.8% | +7.8 [+6.2, +9.5] |
| CE 876,000, elite human games | decisive games | 5,417 | 13.0% | 0.097 | 0.228 | +0.131 [+0.091, +0.171] | 16.2% | 26.3% | +10.1 [+8.2, +12.0] |
| CE 876,000, elite human games | drawn games | 1,235 | 6.4% | 0.178 | 0.309 | +0.132 [+0.061, +0.192] | 12.0% | 14.0% | +2.0 [-0.7, +4.9] |
| relitecyc 760,000, elite human games | all | 6,652 | 11.8% | 0.095 | 0.277 | +0.182 [+0.141, +0.227] | 16.2% | 29.6% | +13.4 [+11.1, +15.8] |
| relitecyc 760,000, elite human games | decisive games | 5,417 | 13.0% | 0.092 | 0.260 | +0.168 [+0.123, +0.214] | 16.2% | 30.8% | +14.6 [+12.1, +16.9] |
| relitecyc 760,000, elite human games | drawn games | 1,235 | 6.4% | 0.191 | 0.412 | +0.221 [+0.137, +0.289] | 15.6% | 23.1% | +7.5 [+2.5, +12.0] |

## What it says

1. **For networks trained on human games the signal carries over.** CE: correlation 0.084 to 0.244 hot, 0.087 to 0.244 cold. relitecyc: 0.190 to 0.487. It holds in drawn games too.
2. **For the network trained by self-play from scratch neither signal works** (0.007 and 0.025; the difference's range includes 0). Half of its moves are mistakes and 78% of its games end by repetition. Its value estimate does not track move quality, so credit built from that estimate cannot either.
3. So value-change credit is a candidate for self-play that starts from a human-trained network, not a cure for self-play from an untrained one.

## Follow-up: can each network finish a won game? (`conversion.py`)

A game counts once, when one side has led by 5 or more pawns of material for 4 plies in a row.

| network and temperature | games | all games drawn | games with a 5-pawn lead | leader won | drawn | leader lost |
|---|---:|---:|---:|---:|---:|---:|
| R-fixedlr, 1.0 to 0.3 | 2,000 | 80% | 85% | 10% | 87% | 4% |
| R-fixedlr, 0.2 to 0.02 | 2,000 | 81% | 80% | 7% | 89% | 4% |
| R-fixedlr, first choice | 2,000 | 83% | 81% | 7% | 91% | 2% |
| CE 876,000, 1.0 to 0.3 | 2,000 | 30% | 68% | 76% | 20% | 4% |
| CE 876,000, 0.2 to 0.02 | 2,000 | 42% | 56% | 70% | 26% | 4% |
| relitecyc 760,000, 1.0 to 0.3 | 2,000 | 8% | 91% | 85% | 8% | 8% |

The network trained by self-play from scratch wins 7% to 10% of such games at every temperature, so random play is not the cause: it never learned to win. Winning positions are therefore labeled as draws, and the result says little about who stood better. Plan: `documentation/plans-active/FULL_SELF_PLAY_PLAN.md`.

## Limits

- It measures the signal, not whether training on it makes a stronger network. In corpus replay the same signal at lambda 0.8 gave +165 pElo on puzzles and lost 21 Elo in games (E-0033); lambda 0.95 gave +105 and +5 (E-0034).
- Even with the better signal, 43% to 73% of the push-down weight lands on moves that are not mistakes.
- Positions are scored from a FEN, without history, so the networks could not see repetitions.
- Games started from human openings and had no root noise; real self-play has neither feature. One checkpoint per network.
- The value network is the player itself, as it would be in training.

## Reproduce

Needs Python with `chess` (python-chess), `~/bin/stockfish` (dev-20260529-b1053e60), frozen build DCM-3256-900fd6fa and the models named in `measure.py`. About 18 minutes beside a trainer.

    python measure.py --out <work folder>

The sampled moves with the referee's scores are in `moves-*.json.gz`; the games are in `~/Library/Application Support/DrewsChessMachine/Matches/selfplay-signal-*`. Seeds are fixed.
