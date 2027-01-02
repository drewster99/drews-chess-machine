# Move-credit signal: judge a move by what happened next, not by who won

**Status:** phases 1–4 approved by the owner on 2026-12-22 ("go ahead with changes and run alongside"); phases 1
to 3 are done. **Phase 3 result (2026-12-23):** against R-mxrv over 521,000 to 550,000, λ = 0.8 is +165 pElo on puzzles and
−21 Elo in games; plain cross-entropy is −21 pElo and +55 Elo, and beats λ by 83 Elo head to head. No arm leads on both, so
by section 6 the owner decides. Details: `experiments/20261222-move-credit-signal/README.md`. **Follow-up arm (owner, 2026-12-23):** `lambda09`,
λ = 0.9 with R-mxrv's own `policy_loss_weight` of 1 instead of the matched 1.317, 500,000 to 550,000, judged as the others
were, with 10,000 games per checkpoint. It changes two things from `lambda08`, so a difference between the two cannot be
assigned to either. The owner stopped it at 510,463 (2026-12-23 18:34) for `lambda095`: λ = 0.95, everything else as `lambda09`,
500,000 to 550,000, so the two differ only in λ (common checkpoints: 501,000 to 510,000). **`lambda095` finished 2026-12-24:**
+105 pElo and +5 Elo (+4 to +6) against R-mxrv, the only arm ahead on both; plain cross-entropy still beats it by 51 Elo head to
head at 550,000. **From step 0 (owner, 2026-12-24: "yes but start from mxrv's init"):** `ce-from-init`, plain
cross-entropy from R-mxrv's saved untrained model to 100,000, started 2026-12-24 07:43; R-mxrv's own first 100,000 steps are the
control. **At 100,000 (2026-12-25):** ahead of R-mxrv at every checkpoint, on average +96 pElo and +170 Elo (+168 to +172), so the
run from step 0 that section 7 asks for agrees with the fork in games. The owner extended it to 1,000,000 (exact resume, started
2026-12-25 00:17). **At 1,000,000 (2027-01-02):** it won the 10,000-game match at all 1,000 checkpoints, +93 Elo over the last
100,000 steps, with puzzle ratings level since about 600,000. The owner has not yet chosen the loss for corpus replay. Phase 5 (self-play) still needs its own go-ahead.

## 1. The idea

The policy loss weights each played move by an advantage `A`, normalized over the batch: positive pushes the move up,
negative pushes it down (`negative_advantage_policy_loss`).

- **Today:** `A = z − v`, the game's final result minus the value head's estimate before the move. All of a player's
  moves share one `z`, so 40 good moves before a blunder are blamed along with it.
- **Proposed:** `A = G − v`, where `G` is the λ-return, a blend of the network's own value estimates after the next
  plies and the final result. Most of the blame then falls near the move where the value dropped. This is Generalized
  Advantage Estimation (GAE), standard in reinforcement learning.

For the mover at ply `t` of a game with `T` plies (the sign flips because the next position is the opponent's):

```
G(T−1) = z                                            the mover's final result
G(t)   = −[ (1 − λ)·v(t+1) + λ·G(t+1) ]               λ = 1 gives z exactly: today's signal
```

- **No outside engine and no search.** `v` is DCM's own value head on positions that were actually played.
- **The value head's training does not change:** it still learns from the final result.

## 2. Evidence (`experiments/20261222-move-credit-signal/`)

6,652 elite-corpus moves, Stockfish as referee only. "Mistake" = loses ≥ 0.05 win probability (11.8% of the moves).

| R-mxrv at 500,000 | correlation with move quality | push-down weight on mistakes |
|---|---:|---:|
| final result (today) | 0.095 | 16.2% |
| λ-return, λ = 0.8, 8 plies | 0.243 | 27.6% |

The same gap appears at 990,000 and on games R-k15 had not trained on. Not shown: that training on the signal makes a
stronger network, or that it holds on self-play games.

## 3. Controls

The comparison is the same run with only the credit changed: same start file, batches, learning-rate schedule and seed.

| arm | credit | question it answers | GPU cost |
|---|---|---|---|
| **Control 1: current loss** | final result | Does the new signal beat what we do now? | none: R-mxrv's own record |
| **Control 2: plain cross-entropy** | every move weighted the same, none pushed down | Is the signal what helps, or just no longer punishing good moves? | one run |
| **Test** | λ-return, λ = 0.8 | | one run |
| **Plumbing check** | λ-return, λ = 1 | Does the new code reproduce Control 1? | 1,000 steps |

**Why R-mxrv from 500,000 can be Control 1**

- It ran from 500,000 to 1,000,000 with exact resumes in between, and every 1,000-step checkpoint is scored on the
  90,378-puzzle large set.
- `[BATCH-HASH]` lines every 100 steps let us prove that the new arms train on the same batches.
- An exact resume from `20261201-mxrv-elite-unlik-latest-step500000.safetensors` continues the same corpus position and
  random streams. The R-elitecyc unlikelihood fork used this design.

**How small a difference it can show**

| pair of runs | what differs | large-set pElo difference |
|---|---|---|
| lsmode B − A | smoothing form with no measured effect | +0.1; standard deviation 2.8 between 10,000-step averages |
| fp32fix − elitecyc | number format | 0.0; standard deviation 2.9 per checkpoint |
| file-every-block − R-mxrv | architecture | standard deviation 5.0 between 10,000-step averages |

Averaged over three learning-rate cycles, the standard error is therefore about 3 pElo or less. For scale, the
unlikelihood change was worth +21.8 and removing policy smoothing +16.3.

**Keeping the arms equally strong.** The credits differ in size as well as direction. At 500,000 the mean weight per move
is 0.87 for today's signal, 0.68 for λ = 0.8 (its RMS, 0.198, sits at the 0.2 floor) and 1.0 for plain cross-entropy.
Left alone, the arms would also differ in policy step size. `policy_loss_weight` evens this out: 1.0 for Control 1, about
0.87 for Control 2, about 1.28 for the test. Phase 2 measures the exact values once, and they are then frozen.

**Optional third control, not scheduled:** the test arm with its credits shuffled within each batch. It has the same
weights with no information. Worth running only if the test wins and the reason is disputed.

## 4. Phase 1: code (corpus replay only)

**Parameters** (full checklist in `CLAUDE.md`, "Adding / removing / renaming a parameter")

- `policy_move_credit`: `game_result` (default, today), `value_change` (λ-return), `uniform` (plain cross-entropy).
  Fixed for a run; `absentValue: .preFeature(game_result)`.
- `policy_move_credit_lambda`: 0…1, default 0.8; `absentValue: .preFeature(0.8)`, unused unless `value_change`.

**Where the values come from**

- **At feed time, not at sample time.** A step feeds about 8,530 positions (4,096 ÷ replay ratio 0.48) and samples 4,096.
  Computing 8 later values per sample would need about 32,800 evaluations. Feed time also allows the λ-return to run to
  the end of the game.
- **A separate inference-mode network,** its weights copied from the trainer every 25 steps (`--train-vs-uci` already
  does this with `evalNet`). The trainer's own network uses batch-norm statistics of the current batch, and a feed batch
  of about 100 whole games is not a typical batch.
- **Staleness:** the oldest position in the 1,000,000-position buffer was fed about 117 steps ago, plus up to 25.
- **Cost:** about 0.22 s of GPU time per step, measured with the GPU shared; not measured alone. R-mxrv's step is about
  0.52 s alone.

**Changes**

1. One pure function for the λ-return, called from `ActiveGame.flush`, so self-play can use it later.
2. `CorpusReplayFeeder`: collect a step's games, evaluate their positions in fixed 4,096-position chunks, then append them
   in today's order, so the buffer's contents and the sampled batches do not change.
3. `ReplayBuffer`: one `Float` per slot for the credit, explicitly "not computed" when it was not. Sampling such a slot in
   `value_change` mode is an error, never a default.
4. `ChessTrainer`: a credit input beside `z`. The advantage uses the credit; the value loss keeps using `z`. `uniform`
   sets every weight to 1.
5. **Refusals at launch:** GUI self-play and train-vs-UCI with anything but `game_result`; `value_change` with a non-zero
   `draw_penalty`.
6. **Exact resume:** a rebuilt buffer gets its credits from the resume point's weights, not the original ones, so a
   `value_change` run reports a new `move_credit` gap. The `game_result` and `uniform` arms stay exact.
7. **Lineage:** check how older builds treat a snapshot with the new keys. If they ignore them, raise the lineage schema
   so that they refuse the file.
8. **Logs and `results.json`:** credit mode, λ, the credit's mean and RMS, mean weight up and down, evaluation time.

**Tests**

- λ-return: hand-computed short games; λ = 1 equals `z` at every ply; λ = 0 equals the negated next value; draws; a
  one-ply game; games ending on either side's move.
- Feeder: with `value_change`, the buffer's boards, moves, results and order are identical to `game_result`.
- Buffer: credits stay with their slot across wraparound and eviction; an uncomputed slot is refused.
- Graph: credit = `z` gives bit-identical loss and gradients to the current graph; `uniform` matches a CPU-computed
  cross-entropy with no negative branch; the credit never reaches the value loss.
- Sampler: the same seed draws the same batches in all three modes.
- Resume, refusals and parameters: the gap is reported, each refusal fires, and the new keys round-trip.

**Done when:** the project builds with no new warnings, the new tests and the touched classes' tests pass, and the diff has
been rechecked and independently reviewed. The full suite runs only when the owner asks.

## 5. Phase 2: plumbing check and calibration

1. Run λ = 1 from step 500,000 for 1,000 steps in the new build.
   - **Pass:** the `[BATCH-HASH]` values equal R-mxrv's at 500,100 … 501,000, starting with `03416d58f210056a` at 500,100.
   - **Pass:** the step lines and the 501,000 checkpoint's scores agree with R-mxrv's to within GPU non-determinism. An
     unexplained gap stops the plan.
2. Read the mean weight per move for `value_change` and `uniform` at the start file, set each arm's
   `policy_loss_weight`, and commit the parameter files before launch.
3. Measure the added time per step and update the estimate below.

**Done 2026-12-22, build DCM-3234-1fde4239, beside R-k15:**

- **Plumbing: pass, bit for bit.** Ten batch hashes (500,100 … 501,000) equal R-mxrv's, pLoss and vLoss equal at every
  common step line, and all 142 tensors of the 501,000 checkpoint (weights, masters, velocity) are byte-identical to
  R-mxrv's. The new build scores that checkpoint on the large set exactly as the old one did (pElo 1,676.697).
- **Weights, frozen:** mean weight per move over 500,001 … 500,400 is 0.8888 today (8 batches, standard error 0.0008)
  and 0.6749 at λ = 0.8 (13 batches, standard error 0.0030); `uniform` is 1 by definition. So `policy_loss_weight` is
  **1.317** for λ = 0.8 and **0.889** for `uniform`; everything else in the two parameter files is R-mxrv's.
- **Time beside R-k15:** 1.4 s per step at λ = 0.8, of which about 0.36 s is the feed-time values. That is about 20 h
  for the λ arm and an estimated 15 h for `uniform`, one after the other (memory allows one arm beside R-k15).

## 6. Phase 3: the two arms

- Plain cross-entropy and λ = 0.8, each from 500,000 to 550,000: five learning-rate cycles.
- Everything else as R-mxrv, including label smoothing 0.1 and the unlikelihood branch (which plain cross-entropy never
  uses).
- **Time:** about 7 h for plain cross-entropy and 7–10 h for λ = 0.8 with the GPU to themselves; longer beside another run.
- Every 1,000-step checkpoint is scored on the large set. Batch hashes are compared with R-mxrv's throughout; a mismatch
  voids the pairing.

**Primary measure, fixed in advance:** mean large-set pElo difference at the same step, over 521,000 … 550,000 (30
checkpoints, three cycles). The first two cycles are reported but not judged, because the loss change needs time to settle.

| difference | reading |
|---|---|
| 10 or more | real |
| under 5 | no difference |
| 5 to 10 | unclear: extend both arms to 600,000 (Control 1 already exists there) |

**Also reported, not deciding:** large-set NLL, top-1 and top-5; win/draw/loss loss on held-out elite games
(`20261108-100629-lahw9i`); Stockfish-refereed loss of the network's own first choice on the 2,000 held-out positions
already used for R-mxrv; health alarms. Plain cross-entropy should win at predicting human moves, since that is what it
trains, so that number does not count for it.

**Games at every checkpoint (owner decision 2026-12-22, replacing one match at the end):** each 1,000-step checkpoint of
both arms plays 1,000 games against R-mxrv's checkpoint at the same step, recorded beside its puzzle score. The reason:
at 509,000 the λ arm was 111 pElo ahead on puzzles and lost more centipawns per move on ordinary positions.

- **The match (`--play-match`):** 500 openings, each played twice with the colors swapped, so an unbalanced opening
  favors neither side. An opening is the first 8 plies of a held-out elite game (`20261108-100629-lahw9i`, October 2026,
  never trained on): the first 500 games of the corpus that reach different positions. Every match uses the same 500.
- **Each network plays its first choice,** as in the puzzles; the openings are the only source of variety.
- **Error:** taken over opening pairs, because the two games of a pair are not independent. About 10 Elo per match.
- **One match decides nothing.** The mean over the 30 judged checkpoints has a much smaller error. The matches share
  their openings and neighboring checkpoints are alike, so the error is taken from the 500 openings' means, not from
  30,000 independent games.
- **Verdict:** both measures are reported. An arm wins only when it leads on puzzles (table above) and in games (its 95%
  range over the judged checkpoints lies above 0). When they disagree, the owner decides with both in hand.

## 7. Phase 4: what each result means

| result | next step |
|---|---|
| λ beats both controls | The signal helps. Use it for corpus replay and go to phase 5. |
| λ beats today's loss, ties plain cross-entropy | The gain is from not punishing good moves. Use plain cross-entropy for replay. The signal is unproven for replay; phase 5 step 1 decides whether to try it in self-play. |
| Plain cross-entropy beats λ | Use plain cross-entropy for replay. Same decision for self-play. |
| No arm beats today's loss | Keep today's loss. Revisit only with a different idea. |

A winner is one seed on one architecture from a trained start. Before it becomes the default, run it once from step 0,
where the value head knows little and the signal is weakest.

## 8. Phase 5: self-play (needs its own go-ahead)

Plain cross-entropy is not an option there: it would teach the network to copy itself. The control is today's loss.

1. **Measure first, about ten minutes of computing.** Record self-play games (`recordSelfPlayGames`) and repeat the
   section 2 measurement on them. Stop if the signal is no better than the final result.
   **Done 2026-12-31** (`experiments/20261231-selfplay-signal/`, E-0037; games from `--play-match` with sampling, so no app
   recording was needed): better for human-trained networks (correlation 0.08 to 0.24 for CE, 0.19 to 0.49 for relitecyc), no
   better for a network trained by self-play from scratch. Steps 2 to 4 still need the owner's go-ahead.
2. **Store at play time** the value the champion already computes for each move and now discards, plus the probability of
   the move it chose.
3. **Two forks of one saved session:** today's loss and λ-return, with the same seed and settings. The games diverge once
   the networks do, so judge by a head-to-head match and large-set pElo at equal trainer steps, with two seeds per arm.
4. **Then Proximal Policy Optimization (PPO)** as a third arm. It limits how far one update moves a move's probability,
   using the stored one. To settle first: games are played at temperature 0.2 falling to 0.02 with added noise, while
   training uses temperature 1, so the two probabilities are not directly comparable.

## 9. Risks

- **The value head grades its own policy.** Where it is wrong, the policy learns the error. λ keeps part of the final
  result in every credit, and the value head still trains on real results.
- **Most of the push-down is still wrong:** about 70% of it lands on moves that were not mistakes.
- **A side-to-move bias:** in R-k15 at 75,000 the one-ply signal pushes up 0.65 and down 0.08 on average, so `v` differs
  by whose turn it is. Longer blends reduce this; the logged credit mean shows whether it persists.
- **Large single credits:** the top 1% of moves carry about 8% of the weight (R-mxrv 990,000). The gradient cap stays on.

## 10. Owner decisions

Answered by the owner on 2026-12-22:

1. **Phase 1 code:** go.
2. **GPU time for phase 3:** beside the current R-k15 run.
3. **Stockfish:** always allowed to measure how DCM is doing, never to change training in any way.

Open: **which loss corpus replay uses from here** (phase 3's two measures disagree), and **phase 5 (self-play)**.
