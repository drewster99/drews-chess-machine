# Engine ladder: every checkpoint against fixed Stockfish and lc0 opponents (2026-12-23)

Owner request: "what about playing everything against lc0 and stockfish" → "yes write and build then run all model
checkpoints against it but start with layers" (read as the lambdas: the move-credit family, uniform, lambda08, lambda09,
lambda095, with R-mxrv as reference).

## Why

Paired matches only rank networks against each other (R-mxrv as the yardstick). Fixed external opponents give each
checkpoint a rating on one absolute scale, comparable across runs and over time, and do not move when a run's peers move.

## Design

- **`--play-engines <model> --engines-file <specs> --engines-openings-corpus <id> --engines-out <new file.json>
  [--engines-games N] [--engines-opening-plies 8] [--engines-tau <start>,<decay>,<floor>]`**: one saved model plays N
  games against each opponent in the config. App/PlayEnginesCLI.swift.
- **Openings and pairing as `--play-match`:** held-out elite openings (`MatchOpenings`), each played twice with colors
  swapped; score, Elo and 95% range per opponent over opening pairs (`PairedMatchResult`). First choice by default
  (`PlayMatchCLI.firstChoice`); `--engines-tau` samples. Fixed seed; per-game stream `engines.<opponent>.game.<n>`.
- **Specs file:** one engine per line in `--train-vs-uci`'s spec format (`cmd=...;n=2;go=nodes 300;Threads=1`; the
  parser is now shared, `TrainVsUciOpponentSpec.parse`), labelled `<executable> <go limit>`.
- **Driver:** `Arena/EngineMatchDriver.swift`, a sibling of `TrainVsUciDriver` (that one feeds a replay buffer and runs
  forever; this one plays a fixed game list and records results). Same building blocks: one `UCIArbiter` process per
  slot, `ActiveGame` per slot, one batched `evaluateBatched` per tick over every slot where DCM is to move, engine moves
  on async tasks off the tick. Ply cap 1024 after the opening, scored a draw (as the arena).
- **Engine failures:** an engine that crashes, times out or returns an illegal move is relaunched and its game is
  replayed from the start (same game index, same stream), so pairs stay complete. More than 3 failures in a match
  fails the match (a measurement with a misbehaving opponent is not trusted).
- **GPU fault:** voids the match, as `--play-match`.
- **Output:** per opponent: engine identity (`id name`), command, options, go limit, W/D/L, score, Elo and range, as
  white/as black, mean plies, per-game records (moves in UCI, result, how it ended).
- **Runner:** `experiments/20261223-engine-ladder/run_ladder.py` plays a list of checkpoints, one match at a time and
  only when no other `--play-match`/`--play-engines` runs, checks the trainer log for `[GPU-ERR]`, keeps a ledger, writes
  a PGN of every game and rates everything with Ordo (`ordo`) on one scale.

## Ladder

First pass (Stockfish at 100 / 300 / 1,000 / 3,000 nodes, lc0 at 1 node) was far too strong: lambda08 at 550,000
scored 0-15% (smoke match, 20 games each). A probe (100 games each) found Stockfish at 1, 3, 10 and 30 nodes plays
exactly as at depth 1 (12.5-15.5%), while Skill Level grades it: at 1,000 nodes, Skill 2 37.5%, 4 25%, 6 14.5%, 8 12.5%;
Skill 0 at 100 nodes 73.5%. The ladder (`experiments/20261223-engine-ladder/ladder.txt`): Stockfish depth 1 at full
strength (anchor, rated 0, deterministic); Skill 0 at 100 nodes; Skill 0, 2, 4 at 1,000 nodes; lc0 at 1 node (a
policy-only reference). 1,000 games per opponent per checkpoint (about 5 minutes).

## Validation

1. Unit tests (EngineMatchTests): spec labels, defaults and refusals; CLI flags; the driver against Stockfish at
   depth 1 plays every opening once with each colour against every opponent, from its opening; an engine that dies
   once has its game replayed and pairs stay complete; an engine that keeps returning illegal moves fails the match.
2. A smoke match: one checkpoint, 20 games per opponent, Stockfish nodes 100 and lc0 nodes 1; pairs complete, JSON valid.
3. Timing on the full ladder; then the lambdas' final checkpoints and 510,000; then every 50,000 steps; then the rest.
