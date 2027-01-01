# Full self-play: learning chess from random weights with no human games

**Status: proposed (owner request 2026-12-31). Nothing here is implemented. App code starts only on the owner's go, phase by phase.**

## 1. Goal

A network that starts from random weights, learns only from games it plays itself, and keeps getting stronger.

Fixed rules:
- No human games in training, no outside engine in training, no search.
- Stockfish and human-trained networks may measure. They never supply moves, labels, positions or opponents for training.

## 2. What goes wrong today

R-fixedlr is our longest modern run of this kind: 8.27M parameters, 286,235 steps, stopped 2026-11-05. Its puzzle score peaked at 649 pElo and ended at 609.

**It cannot finish a won game.** Each network below played itself. A game counts once, when one side has led by 5 or more pawns of material for 4 plies in a row (`experiments/20261231-selfplay-signal/conversion.py`, 2,000 games each).

| Network | Temperature | All games drawn | Leader wins | Leader draws | Leader loses |
|---|---|---:|---:|---:|---:|
| R-fixedlr (self-play from scratch) | 1.0 to 0.3 (its training setting) | 80% | 10% | 87% | 4% |
| R-fixedlr | 0.2 to 0.02 | 81% | 7% | 89% | 4% |
| R-fixedlr | first choice | 83% | 7% | 91% | 2% |
| CE 876,000 (human games) | 1.0 to 0.3 | 30% | 76% | 20% | 4% |
| relitecyc 760,000 (human games) | 1.0 to 0.3 | 8% | 85% | 8% | 8% |

What follows from it:
- **Random play is not the cause.** Playing colder does not help, so the skill is missing.
- **The training signal is nearly empty.** Winning positions are labeled "draw" about nine times in ten, so the result barely depends on who stood better. Its correlation with move quality is 0.007 (E-0037).
- **The loop feeds itself.** It cannot mate, so games repeat; repeated games teach that being ahead is a draw; so nothing pushes it to learn to mate.
- **A better loss alone will not fix it.** Value-change credit needs a value head that knows something. R-fixedlr's correlates 0.42 with Stockfish's judgment of the position. Counting material alone gets 0.87.
- **Promotion also drifts.** Ejp0 run 2 passed 66 promotions and ended 91 Elo below its start. It started from a human-trained network, but the gate is the same.

The leading explanation is therefore the missing link between an advantage and a win. It is not proven until phase 2 tests it.

## 3. The idea: learn to finish first, then move the start backward

Start many games from simple positions that are a few moves from a decisive end. Once the network wins those, start from harder ones, until most games start from the normal opening position.

- At the start, almost every label is a real win or loss that came from play, so the value head can learn what winning looks like.
- Once it knows that, positions leading to those endings get meaningful labels too, one step at a time.
- Positions come from the rules of chess and from the network's own games, so this stays pure self-play.

Published support (none of it tests exactly our case):
- Starting near the goal and moving the start backward is an established method: [Backplay](https://arxiv.org/abs/1807.06919), and an [endgame-first curriculum](https://arxiv.org/abs/1903.12328) for Reversi and a Racing Kings variant, which reached the same level with less computing.
- [Braun, 2026](https://arxiv.org/abs/2609.37447) trained a 6.32M-parameter chess network from random weights in 2.5 days on eight GPUs. Half its games start from archived self-play positions and half after 0 to 8 random moves. It also met failing conversion, and restored endgame positions to its training data; several changes landed together, so their shares are unknown. **Its training uses search, ours cannot.** Its network scored 1,658 on its own benchmark when playing without search.
- [Miłosz et al., 2026](https://arxiv.org/abs/2608.27757) improve a searchless network by self-play using one-move value change. Without something holding the policy back, play collapsed onto a single opening line. They start from a strong network, not a random one.
- [Search-free Xiangqi](https://arxiv.org/abs/2410.04865) did better against its test engine with a pool of past opponents than with plain self-play (92.5% against 84.0% wins). It also starts from human games.

We found no published case of full chess learned from random weights with no search at all. This is research, and it may fail.

## 4. Design

### 4.1 Where games start

Each new self-play game draws its start from one of three sources:

| Source | What it is | Share at first | Share at the end |
|---|---|---:|---:|
| Generated endings | Random legal positions with few pieces and a clear material lead | 70% | 10% |
| Own games, rewound | A position from one of its own decisive games, N plies before the end | 0% until such games exist, then 20% | 30% |
| Normal start | The opening position | 10% (30% until rewinding starts) | 60% |

Generated endings come in levels:

| Level | Stronger side, beyond its king | Weaker side, beyond its king |
|---|---|---|
| 1 | Two queens, queen and rook, or two rooks | Nothing |
| 2 | One queen, or one rook | Nothing |
| 3 | A queen or rook, plus 1 to 3 pawns | 0 to 2 pawns |
| 4 | A lead of 5 or more with 2 to 4 pieces each | As drawn |
| 5 | A lead of 3 to 5 with most pieces on the board | As drawn |

- **Generation:** random placement, kept only if legal, not already finished, and the side not to move is not in check. Colors and side to move are random. No tablebase or engine is consulted.
- **Moving up:** a level opens when the stronger side wins 80% of its last 2,000 games on the level below (60% at levels 4 and 5). Every open level keeps at least 5% of games, so old skills are not lost.
- **Rewinding:** N starts at 10 plies and grows by 10 each time the side that won the source game wins 70% of the replays.
- **Ply cap by source:** 100 plies for levels 1 to 3, and the normal cap elsewhere. Today a capped game is dropped. For levels 1 to 3 that would hide exactly the failures we need it to learn from, so there a capped game is scored as a draw.
- **Rules are unchanged:** repetition and the 50-move rule still end games as draws.

### 4.2 Which weights play

Self-play uses the trainer's current weights, copied every 10 steps, with no promotion gate. This is the design in `SELF_PLAY_FROM_TRAINER_PLAN.md` and its six open decisions, at their recommended answers.

- It removes the gate that let Ejp0 drift, and new skill reaches the games at once.
- Strength is then watched from outside, against frozen opponents (section 5).
- If progress stalls or cycles, 20% of games are played against saved past versions of itself (phase 4).

### 4.3 Loss

- **First:** today's loss, judged by the game's result. With real results it may be enough, and changing one thing at a time shows what worked.
- **Then:** value-change credit at lambda 0.95, once the value head correlates at least 0.7 with Stockfish's judgment. It gives a move that throws away a won position its own blame, even when the game is drawn much later.
- **Not used:** plain cross-entropy, because copying its own moves teaches nothing, and a draw penalty, because it changes what the value head means.

### 4.4 Network and settings

- **R-mxrv's architecture:** 1.79M parameters, 5 blocks, 3×3, starting from its saved untrained file. It is small, so experiments are quick, and it has 1,000 human-game checkpoints to use as a measuring ladder.
- Self-play temperature 1.0 falling to 0.3 in games from the normal start, with today's root noise. 0.3 throughout for generated endings.
- Fixed learning rate 0.01, as in R-fixedlr, so the comparison is about the games.
- Replay buffer 1M positions. Target: each position trained on about once.

## 5. How we will know

Measured every 5,000 steps, always outside training:

| Measure | Why | R-fixedlr at its end |
|---|---|---:|
| Share of 5-pawn leads won, normal starts | The failure this plan targets | 7–10% |
| Share of games drawn, normal starts | Same | 80–83% |
| Value against Stockfish's judgment (correlation) | Whether the value head understands positions | 0.42 |
| Moves that are mistakes | Direct play quality | 50% |
| Games against frozen R-mxrv checkpoints at 1,000, 2,000, 5,000 and 10,000 steps | A fixed yardstick that cannot drift | not yet measured |
| Wide puzzle pElo | Comparable with every old run, but secondary | 609 (best 649; best ever from scratch 740) |

Every version also plays its own copy from 20,000 steps earlier. Losing that match twice in a row means it is going backward.

## 6. Phases

Each phase ends with a recheck, an independent review, a commit, and a report. GPU phases start after CE reaches 1,000,000.

### Phase 1: build the start positions (app code)
1. An ending generator: pure code with its own named random stream.
2. A start-source chooser in the self-play driver, with levels, rewinding and per-source ply caps. `ChessGameEngine` can already start from a given position.
3. New parameters, off by default, through the full parameter checklist. With them off, self-play must produce the same games as before.
4. `[SP-START]` log lines: games, win, draw and capped share per source and level.
5. Saves and resumes carry the open levels and rewind distance, or report them as not exact.

Tests:
- every generated position is legal, unfinished and has the promised material;
- the same seed gives the same starts at any number of parallel games;
- levels open and never close, and the 5% floor holds;
- a capped ending is stored as a draw, and a capped normal game is still dropped;
- positions from a game with a mid-board start are encoded correctly, with empty repetition history and correct colors;
- the "off" setting is unchanged.

### Phase 2: can it learn to win? (first GPU test, 50,000 steps)
One run with start positions on, using today's promotion gate, so that only the starts change.

- **Level check at 10,000 steps:** it must win at least 80% at level 1. If not, stop: the problem lies in learning itself, and no curriculum will fix it.
- **Pass at 50,000 steps:** it wins at least 40% of 5-pawn leads from normal starts, and draws fewer than 60% of those games.
- **Fail:** levels 1 to 3 are mastered but normal games have not changed. The skill is not spreading; go to rewinding-heavy starts before anything else.
- **Control:** R-fixedlr is the first comparison, though it is a larger network. If phase 2 passes, one 50,000-step control of the same small network without the starts is needed before we credit them.

### Phase 3: always play the newest weights (app code, then 50,000 steps)
Implement `SELF_PLAY_FROM_TRAINER_PLAN.md`. Continue phase 2's run in two forks, with and without the gate.
- **Keep it if** it wins the head-to-head at equal steps by more than 25 Elo, our rough noise level. Within 25 either way, still prefer it, because it is simpler and costs no arena time.

### Phase 4: better credit and past opponents (app code, two separate tests)
1. Value-change credit in self-play, only after the value-head condition in section 4.3.
2. 20% of games against saved past versions.

Each is a 50,000-step fork judged by 10,000-game matches. Keep only what wins by more than 25 Elo.

### Phase 5: the long run
The winning recipe from random weights, to 1,000,000 steps.
- **First goal:** beat every old from-scratch run (above 740 pElo) and beat R-mxrv's 5,000-step checkpoint.
- **Stop** if neither the frozen-opponent score nor the conversion share improves over 100,000 steps.
- A bigger network comes only after the small one is clearly still improving.

## 7. Risks

- **Skills may not spread.** Mating with a queen may not teach it to win a middlegame. Phase 2 exists to find out early, and levels 3 to 5 and rewinding are the bridge.
- **Odd positions.** Random placements look unlike real games, which is why their share shrinks.
- **The starts teach "material wins".** That is a human-shaped hint in the choice of positions, though the labels still come only from play. If you want it stricter, drop levels 3 to 5 and rely on rewinding.
- **Without search there is no built-in teacher.** The policy improves only from which of its own tries worked. Even a healthy loop may level off well below the human-game networks.
- **One seed per test.** Differences under about 25 Elo are not proof.

## 8. Owner decisions

1. **Generated endings:** are random legal positions acceptable as pure self-play? Recommended: yes. They use only the rules.
2. **Capped endings scored as draws** in levels 1 to 3, unlike today's dropping? Recommended: yes.
3. **Network:** the small R-mxrv design first? Recommended: yes.
4. **GPU:** start phase 2 when CE reaches 1,000,000, ahead of any other new run? Recommended: yes.
