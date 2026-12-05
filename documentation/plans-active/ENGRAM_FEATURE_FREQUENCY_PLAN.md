# Plan: Feature-Set Frequency Analysis

Nov 30, 2026 · @Andrew Benson

Measure how often each candidate Engram feature set's patterns recur, to decide which sets are worth a table and how big each table should be. Companion to [Engram-Style Memory for Drew's Chess Machine](https://claude.ai/artifact/Ero4ju6JbaRgokTU4Bn7hA).

## Goal

Produce, for each candidate feature set, a frequency profile that answers three questions:

1. **Keep or drop?** Do enough occurrences fall on patterns that recur often enough to train a row?
2. **Table size?** How many distinct patterns carry most of the mass, and so how many rows are needed?
3. **Collision risk?** At a chosen table size and head count, how often do frequent patterns share rows?

No model changes. Corpus reading already exists: the engine's PGN conversion and shard reader supply the positions. The new code is only the pattern encoders (one per feature set) plus counting and reporting.

## Feature sets and exact keys

Count on exact packed keys, not hashes, so the counts reflect real patterns with no collisions. Every set below fits in a UInt64. Square states: 0 empty, 1–12 pieces, 13 off-board.

| Feature set | Packed key | Bits | Keys per position |
| --- | --- | --- | --- |
| 3×3 patch | 9 slots, base 14 | \~35 | 64 |
| 3×3 + rank | Patch + rank (0–7) | \~38 | 64 |
| 3×3 + file | Patch + file (0–7) | \~38 | 64 |
| 3×3 + square | Patch + square (0–63) | \~41 | 64 |
| Pawn window 5×5 | 25 slots × 2 bits (empty, my pawn, their pawn, off-board) | 50 | 64 |
| Pawn files | Pawns on ranks 2–7 of own + adjacent files, 2 bits each, + file | 39 | 8 (one per file) |
| Rays | Up to 8 pieces × 4 bits, + piece count, + line type and line id | \~42 | 46 lines (8 ranks, 8 files, 30 diagonals) |
| King zone | 3×3 around king + king square + side bit | 42 | 2 |
| Material signature | Count per piece type per side, 4 bits each | 40 | 1 |
| Knight squares | Up to 8 jump squares, base 14 | \~31 | 64 |

Piece + king (HalfKP-style) is left out: at \~41k combinations it's indexed directly, so frequency doesn't decide its table size.

Rays are counted per line, not per square. Each square later looks up the four lines through it.

### Encoding details

**Conventions (all variants)**

- Square index sq = rank × 8 + file, in the side-to-move frame. Rank 0 is the mover's back rank and rank 7 is the opponent's; file 0–7 is files a–h.
- Square code (4 bits, values 0–13): 0 empty; 1–6 my P, N, B, R, Q, K; 7–12 their P, N, B, R, Q, K; 13 off-board.
- Pawn code (2 bits, values 0–3): 0 no pawn (empty or any non-pawn piece), 1 my pawn, 2 their pawn, 3 off-board.
- All keys use the engine's own perspective: board flipped so the side to move is at the bottom, pieces coded mine and theirs. There is no white or black anywhere. This matches the input planes, and it roughly halves the number of distinct patterns. Cost is near zero. Flipping ranks and swapping colors is an exact symmetry of chess, so no chess information is lost. The only thing given up is knowing which color you are, which matters slightly in the opening (white's tempo, asymmetric opening theory). Doubling the training data per pattern outweighs that. Lc0 uses the same convention.
- Slot 0 is the least significant digit or bit field. Each variant has its own count map, so keys need no variant tag.

**1. 3×3 patch** (64 keys, 35 bits)

For center (r, f), slot i = (dr + 1) × 3 + (df + 1), with dr and df in −1…+1, so slot 0 is the lower-left neighbor and slot 8 the upper-right. Key = Σ codeᵢ × 14ⁱ. Max 14⁹ − 1 ≈ 2.07 × 10¹⁰ < 2³⁵.

**2. 3×3 + rank** (64 keys, 38 bits): patch | (rank << 35).

**3. 3×3 + file** (64 keys, 38 bits): patch | (file << 35).

**4. 3×3 + square** (64 keys, 41 bits): patch | (sq << 35).

**5. Pawn window 5×5** (64 keys, 50 bits)

Slot i = (dr + 2) × 5 + (df + 2), with dr and df in −2…+2. Each slot holds a 2-bit pawn code at bits 2i to 2i + 1.

**6. Pawn files** (8 keys, 39 bits)

For file f, take columns j = 0, 1, 2 (files f − 1, f, f + 1) and ranks 2–7 (k = 0…5). Slot = j × 6 + k, 2-bit pawn code at bits 2 × slot. A missing edge file is all off-board (3). Key = slots | (f << 36).

**7. Rays** (46 keys, 42 bits)

| Line type (2 bits) | Line id (4 bits) | Walk order |
| --- | --- | --- |
| 0 rank | 0–7, the rank | a → h |
| 1 file | 0–7, the file | rank 0 → 7 |
| 2 diagonal (a1–h8 direction) | rank − file + 7, 0–14 | rank ascending |
| 3 anti-diagonal (h1–a8 direction) | rank + file, 0–14 | rank ascending |

Walk the line, skip empties, and write each piece's 4-bit code (1–12) into slot n at bits 4n. Then: piece count (0–8) at bits 32–35, line type at bits 36–37, line id at bits 38–41.

**8. King zone** (2 keys, 42 bits)

A 3×3 patch centered on the king (as in variant 1), then (kingSq << 35) and (side << 41), where side is 0 for my king and 1 for theirs.

**9. Material signature** (1 key, 40 bits)

Counts of P, N, B, R, Q, 4 bits each, mine then theirs, in 10 fields at bits 4i. Kings are omitted. Four bits covers promotions up to 15 of a piece.

**10. Knight squares** (64 keys, 31 bits)

The 8 jump squares in a fixed order of (dr, df): (+1, +2), (+2, +1), (+2, −1), (+1, −2), (−1, −2), (−2, −1), (−2, +1), (−1, +2). Key = Σ codeᵢ × 14ⁱ, with off-board as 13. Max 14⁸ − 1 < 2³¹. The center square's own contents are excluded.

**Piece + king (not counted; reference only)**

Direct index per non-king piece, one per king perspective: kingSq × 640 + pieceKind × 64 + sq, where pieceKind is 0–9 (5 types × mine or theirs). That's 40,960 rows, with no hashing. A relative-offset alternative uses (dr + 7) × 15 + (df + 7) in place of kingSq.

**Attack map (direct index; not counted; reference only)**

One lookup per square, in a 7,488-row table with no hashing:

- **Contents:** 0–12, using the square codes without off-board.
- **My lowest-value attacker:** 0 none, 1 pawn, 2 minor (knight or bishop), 3 rook, 4 queen, 5 king.
- **Their lowest-value attacker:** same scale.
- **My attacker count:** 0–3, capped at 3.
- **Their attacker count:** 0–3, capped at 3.

Index = (((contents × 6 + myLow) × 6 + theirLow) × 4 + myCount) × 4 + theirCount, which is 13 × 6 × 6 × 4 × 4 = 7,488 rows.

Count direct attacks only: no x-rays, and pins ignored. Compute on the CPU at batch time with the engine's existing attack generation. Like piece + king, it gets wider rows instead of multiple heads, since there are no collisions to resolve.

## Sampling

- **Source:** the Lichess elite corpus via the existing slice reader. Optionally a second pass over a self-play replay buffer dump, since its distribution differs.
- **Size:** run at 1M, 4M, and 16M positions. How distinct-pattern counts grow with sample size shows whether a set keeps finding new patterns (bad) or saturates (good).
- **Dedup:** report both raw counts and counts over unique positions (full-position Zobrist). Openings repeat heavily and inflate raw counts. Raw is what training sees; unique shows real diversity.
- **Selection:** sample slices with the seeded Philox RNG, so runs are reproducible.
- **Slices by phase:** tag each position opening, middlegame, or endgame (by ply or material) to see whether a set is useful only in one phase.

## Counting and metrics

One `[UInt64: UInt32]` count map per feature set. At 16M positions × 64 keys, a set could see up to \~1B occurrences and tens of millions of distinct keys, roughly 1–2 GB per map. Run sets one at a time, or in parallel per core with merged maps, if memory is tight.

Per feature set, report:

1. **Distinct patterns** and total occurrences.
2. **Singleton fraction:** share of distinct patterns seen once, and share of occurrences they account for.
3. **Coverage curve:** fraction of lookups that land on patterns seen ≥ k times, for k = 1, 2, 5, 10, 100, 1,000. Counted per lookup, not per position: 5M positions × 64 squares = 320M lookups.
4. **Top-N mass and its reverse:** occurrences covered by the top 10k, 100k, 1M, 10M patterns, and the number of patterns needed to reach 50%, 80%, 90%, 95% coverage. This is the table-sizing curve.
5. **Growth:** distinct patterns at 1M vs 4M vs 16M positions. Some growth is normal; the test is whether coverage at k = 100 holds steady.
6. **Simulated collisions:** apply the planned Zobrist hash at candidate table sizes (2^18 to 2^24 rows) and head counts (1, 2, 4). Report the fraction of occurrences whose pattern collides with a more frequent one in every head.
7. **Stability across chunks:** split the sample by corpus shard. Measure the overlap of each shard's top patterns (e.g. top 100k), and the coverage of shard B's lookups by patterns frequent in shard A. Low overlap means the table would memorize particular games rather than generalize.
8. **Outcome signal:** for patterns seen ≥ 100 times, compare the side to move's score (win 1, draw ½, loss 0) when the pattern is present against the overall baseline. Summarize per set as the occurrence-weighted mean absolute deviation from baseline. Sets whose frequent patterns all score near baseline are common but uninformative. Use the elite corpus, since results in weaker games are dominated by blunders; repeat on self-play data later.

## Outputs and decision rules

**Outputs:** one CSV per feature set (the metrics above at each sample size), a top-1,000 pattern dump decoded back to readable squares for sanity checks, and a one-page summary table across sets.

**Starting rules** (adjust once real numbers are in):

- **Keep** a set if at least \~50% of occurrences fall on patterns seen ≥ 100 times in the 16M sample.
- **Drop or simplify** if singletons carry more than \~30% of occurrences, or distinct counts still roughly scale with sample size.
- **Table rows** ≈ 2× the number of patterns seen ≥ 100 times, rounded up to a power of two.
- **Head count:** the smallest that keeps simulated all-head collisions under \~1% of occurrences.

## Implementation steps

- [ ] Define a `FeatureSet` protocol: name, keys-per-position, `keys(for board) -> [UInt64]`, and `decode(key)` for dumps
- [ ] Implement key packers for the 3×3 family first (plain, +rank, +file, +square)
- [ ] Unit-test packers: round-trip decode, edge and corner squares, off-board padding, perspective flip
- [ ] Hook the encoders onto the existing shard reader: take each decoded position, add seeded sampling, phase tagging, and dedup by full-position Zobrist
- [ ] Count maps, per-core with merge; metrics and CSV writer
- [ ] Run the 3×3 family at 1M, 4M, 16M; review before adding more sets
- [ ] Add pawn window, pawn files, rays, king zone, material, knight packers; rerun
- [ ] Add collision simulation with the planned Zobrist hash
- [ ] Summarize: keep/drop per set, table sizes, head counts

## Open questions

- ~~Confirm the key packers use exactly the same flip as the input-plane encoder (rank mirror only, files unchanged?), ideally by sharing that code.~~ Answered: see decision D1.
- ~~Count raw training frequency or unique positions as the primary signal for sizing?~~ D2.
- ~~Is 16M positions enough, or does the full corpus change the picture for sparse sets like 3×3 + square?~~ D3.
- ~~Should the self-play buffer be measured now, or only once the corpus results are in?~~ D4.

## Decisions (owner, 2026-11-30)

These override the sections above where they differ.

- **D1 Perspective flip.** The packers use the input encoder's convention. `BoardEncoder` (`Encoding/BoardEncoder.swift`) mirrors ranks only when black is to move (`sourceRow = 7 − row`); files are unchanged. Pieces are mine 0–5 / theirs 6–11 in `PieceType` order P, N, B, R, Q, K, so this plan's square code is 1 + that plane offset. The encoder's row 0 is the opponent's back rank (the mover sits at rows 6–7), while this plan's rank 0 is the mover's back rank, so plan rank = 7 − encoder row. The packers read the encoder's flipped board rather than re-deriving the flip.
- **D2 Raw frequency.** Count raw occurrences (what training sees); no unique-position counts.
- **D3 Sample sizes 1M, then 3M.** Run at 1M positions, then again at 3M, and compare the histograms to see how many new repeated patterns appear. Replaces the 1M / 4M / 16M schedule.
- **D4 No self-play measurement now.** Corpus only.
- **D5 Sample like training.** Draw positions through corpus replay's own sampler and feed rules (per-game ply caps, target sampled game length, draw cap per batch), seeded, not uniformly over all positions.
- **D6 Pawn files use chess ranks 2–7.** In this plan's 0-based ranks that is ranks 1–6 (pawns can't stand on the first or last rank). Slot k = 0…5 is rank k + 1.
- **D7 No dedup, no Zobrist for now.** Drop the full-position Zobrist dedup and the unique-position counts from the first pass.
- **D8 Collision simulation later.** When it is done: Zobrist-style XOR with a per-head nonce (or similar) applied to each key. The first pass measures only raw frequencies per encoding.
- **D9 App command.** The analysis is an app CLI command (for example `--engram-frequency`) using the real shard reader, encoder and seeded random streams; Python only reads its CSVs.
- **D10 Memory: not a constraint now.** Plenty of memory for the histograms; revisit only if a run needs it.
- **D11 Running beside training is fine.** R-mxrv (the small-model baseline for the later engram comparison) may slow while the analysis runs.
- **D12 Phases: TBD.** Phase tagging (opening / middlegame / endgame by ply or material) is deferred; leave it out of the first pass.

## First pass: build plan (2026-11-30, owner go)

Scope: the four 3×3 variants (patch, +rank, +file, +square), raw counts, positions drawn exactly as corpus-replay training draws them, checkpoints at 1M and 3M positions in one run. Fully reproducible from its output folder.

### App command `--engram-frequency`

```
DrewsChessMachine --engram-frequency <corpus id | folder> \
  --engram-parameters <parameters.json> --engram-model <model file> --engram-seed <n> \
  --engram-positions 1000000,3000000 --engram-out <new folder>
```

- **Every input explicit, no silent defaults.** The seed is required (no drawn seed). Parameters are the file's values over the declared defaults (`TrainingParametersSnapshot.declaredDefaults(overriding:)`, the reader `--sharpness` uses), never the GUI's stored settings; keys the file lacks are listed in the manifest. The model file only fixes the input encoding (the feeder needs a network of the right encoding; no forward pass runs).
- **Positions = training's batches.** The same pieces corpus replay uses for a fresh run from game 0: `GameCorpus.openReadOnly` (sealed shards in sequence order, `.open` shards skipped and named), `SealedShardGameStream`, `CorpusReplayFeeder` into a `ReplayBuffer` with the parameters' capacity and sampling constraints and the seed's `sampler` stream, prefill to `replay_buffer_min_positions_before_training`, then per step `CorpusFeedPhase.target` feeding and one `ReplayBuffer.sample` of `training_batch_size`, with the metadata outputs on the trainer's batch-stats steps (`ChessTrainer.isBatchStatsStep`), as the trainer calls it. The loop that drives these (game stream with epoch wrap, prefill, per-step feed) is a small fresh-start copy of `CorpusReplayRunner`'s; extracting it into one shared type is deferred (decision E1).
- **Equivalence check.** The command hashes every 100th batch with `BatchHashChain.batchHash` and writes the hashes to the manifest. Run with R-mxrv's parameters, seed and model, they must equal R-mxrv's `[BATCH-HASH]` lines (`dcm_log_20261130-221309.txt`; its draw penalty is 0, so its hashed outcomes are the sampled ones). Equal hashes prove the counted positions are the positions that run trained on.
- **Counting.** Square codes come from the sampled position's piece planes 0–11 (already in the side-to-move frame, D1); plan square = (7 − row) × 8 + col. One exact `[UInt64: UInt32]` map per variant. At each checkpoint the first N sampled positions exactly are counted (a checkpoint can fall inside a batch). Each later checkpoint is compared with the previous one, with the earlier counts kept in memory.
- **Output folder** (refused if it exists):
  - `manifest.json`: argv, build/git, corpus ID and path, every shard's file name, seal SHA-256, game and ply counts; seed; the full parameter snapshot and the keys taken from defaults; model file path, SHA-256 and encoding; batches, games and positions fed, last epoch and game index; batch hashes; per-checkpoint timings.
  - per checkpoint and variant: `<N>/<variant>-count-histogram.csv` (k, patterns seen exactly k times, their occurrences), `<N>/<variant>-coverage.csv` (share of lookups on patterns seen ≥ k, k = 1, 2, 5, 10, 100, 1,000), `<N>/<variant>-mass.csv` (top-N mass for N = 10k, 100k, 1M, 10M; patterns needed for 50 / 80 / 90 / 95 %), `<N>/<variant>-top1000.csv` (rank, key, count, decoded 3×3 board).
  - `<N>/summary.csv`: one row per variant: lookups, distinct, singleton share (patterns, occurrences), coverage at k = 100, patterns for 90 %.
  - `<N>/growth.csv` (later checkpoints): per variant and k = 2, 10, 100: patterns seen ≥ k now, how many had 0 at the previous checkpoint, how many had < k.
- Exit codes, `--help` text and a CLAUDE.md line like the other analysis commands.

### Report

`scripts/engram_frequency_report.py <output folder>` writes `report.html` into the folder from the CSVs and the manifest only: no clock, no randomness, inline SVG charts, sorted inputs, so the same folder always gives the same file byte for byte. Contents: provenance (seed, corpus, shards, parameters hash, build), the summary table per checkpoint, coverage and count-histogram (log–log) charts per variant, the 1M → 3M growth table, and the top patterns drawn as 3×3 boards.

### Tests

`EngramFeatureKeyTests` (pure, no GPU): square codes from encoded planes for white and black to move (the same position mirrored gives the same keys), corner and edge off-board slots, each variant's bit layout and maximum, decode round trip. Run that class only.

### Validation

1. Build; packer tests pass.
2. Equivalence: a short run (≥ 100 batches) with R-mxrv's inputs; its step-100 and step-200 batch hashes equal R-mxrv's log.
3. The 1M / 3M run with R-mxrv's inputs (parameters `experiments/20261201-mxrv-5x3x3-elite/parameters.json`, seed 7039237889981393104, model `20261201-041023-20261201-3-MxRV-manual.safetensors`); manifest totals consistent (lookups = 64 × N per variant; histogram occurrences sum to lookups).
4. Report generated twice; byte-identical.
5. Results, manifest and report committed under `experiments/20261201-engram-frequency/`.

### Decisions

- **E1** The fresh-start feed loop is copied from `CorpusReplayRunner` rather than extracted, so the live training path is not refactored for this; the batch-hash equivalence check guards the copy. Extracting a shared corpus feed type is noted for later.
- **E2** One run with checkpoints instead of separate 1M and 3M runs: with one seed the 3M run's first 1M positions are the 1M run's, so the result is identical and the growth comparison is exact.

## Second pass: relevance measures (owner go, 2026-12-01)

Raw frequency ranks empty squares and board edges first. Four measures of what a pattern tells you, all from the same seeded batches (each sampled position carries its outcome z ∈ {−1, 0, +1} for the mover and the played move's policy index). Same command; the output gains the files below. Threshold for every per-pattern measure: patterns seen ≥ 100 times (the keep rule's k).

1. **Non-trivial frequency.** The top-1,000 list again, restricted to windows holding ≥ 2 pieces: `<v>-top1000-nontrivial.csv`.
2. **Outcome signal** (metric 8 above, previously left out of the first pass). Per pattern: mean z, deviation d from the mean z over all sampled positions (reported in score units, d / 2, win 1 / draw ½ / loss 0), and d / (σ / √n) with σ the standard deviation of z over all positions. Per variant: occurrence-weighted mean |d| over patterns seen ≥ 100. `<v>-outcome.csv`: the 1,000 patterns with the largest |d / (σ / √n)|. Caveat: lookups within a game, and a position drawn twice, are correlated, so that ratio overstates significance; it ranks, it does not test.
3. **Move signal.** A second pass replays the same batches (same seed; its batch hashes must equal the first pass's, else the command fails) and, for patterns seen ≥ 100 times at the last checkpoint, records the played move relative to the window: from a window square to an offset from the centre (9 × 15 × 15 codes), or entering the window at a square (9 codes); a move that neither starts nor ends in the window is "not involved". Per pattern: involvement rate, the most common involved move and its share, and the entropy of the involved moves. Per variant: H(move) over all involved lookups, H(move | pattern) occurrence-weighted over patterns, and their difference (bits of move information the pattern carries). `<v>-move-predictable.csv` (top 1,000 by top-move share, ≥ 100 involved occurrences) and `<v>-move-involved.csv` (top 1,000 by involvement rate). Last checkpoint only. Caveat: plug-in entropy is biased low at small counts; the ≥ 100 threshold limits it.
4. **Co-occurrence lift** (+square variant only, where every slot is a fixed board square): count ÷ the count expected if the nine squares were independent, from each absolute square's code frequencies (off-board slots contribute 1). `patch3x3_square-lift.csv`: top 1,000 by lift among patterns seen ≥ 100.

Report: a section per measure (summary table per variant, boards for the top patterns with their numbers).

## Third pass: the other six feature sets (owner go, 2026-12-01)

Encoders for sets 5–10 exactly as specified above (pawn window 5×5, pawn files with D6's ranks, rays, king zone, material signature, knight squares), counted, tested and reported like the 3×3 family. Also (owner): the lift ranking keeps only windows holding ≥ 2 pieces.

- **One feature-set type.** `EngramFeatureSet` (10 cases: the four 3×3 variants and the six new sets) replaces the 3×3-only variant enum everywhere a set is named (counter, statistics, CSV names, manifest, report). Each set: name, key bits, keys per position, its keys for a position (each with a *region*: the board squares the key reads, for the move signal), a readable form for the dumps (rows separated by `/`, so the report draws any rectangular grid; material is text), and its piece count (for the non-trivial filter).
- **Move signal, generalised.** A lookup's region has an anchor square: the centre for windows, the king for the king zone, (rank 0, file f) for pawn files, a line's first square for rays. The move code is from-offset → to-offset relative to the anchor when the move starts in the region, `enters` + to-offset when it only ends there; not involved otherwise. For the 3×3 sets this is the same partition and the same readable form as before. Material has no region: no move signal.
- **Lift** stays for the 3×3 family (its expected count uses each square's piece frequencies); it is not defined for the new sets in this pass (their slots are pawn codes, line orders or counts). Decision T1.
- **`--engram-sets <set>[,<set>…]`** (required) chooses the sets a run counts; the manifest records it. Memory grows with the sets counted.
- **Tests** per new set: bit layout and maximum, decode / readable round trip on known positions, the colour-mirror invariance (same keys for a position and its mirror with the other side to move), edge padding, and the generalised move code.
- **Run** all ten sets on the same R-mxrv batches at 1M / 3M; report republished; README results.

### Impact and table sizing (owner, 2026-12-01)

The goal: which sets and patterns matter most, and how many rows each table needs.

- **Per-pattern impact** (patterns seen ≥ 100 times): the total bits of training signal the pattern carries over all its occurrences. Move bits = involved × KL(move | pattern ‖ move over the set's involved lookups); outcome bits = n × KL(W/D/L | pattern ‖ W/D/L over all positions); impact = their sum. Each is bias-corrected (Miller–Madow: minus (k − 1) / (2 ln 2) bits, k = outcomes the pattern shows) and floored at 0, since a plug-in KL on n samples is inflated by about that much even when the pattern says nothing. Lookups are correlated within a game, so these are estimates, not tests.
- **Per set:** total impact and impact per lookup (comparable across sets), and the **rows needed**: the fewest top-impact patterns holding 50 / 80 / 90 / 95 % of the set's total impact. Patterns below 100 sightings are left out (their corrected contribution is small, and their estimates are noise); the row counts are for exact rows before any hashing.
- Needs a per-pattern decisive count (z ≠ 0) beside the outcome sum, for the W/D/L split. Written at the last checkpoint, after the move pass: `<set>-impact.csv` (top 1,000 by impact, with move / outcome bits and the cumulative share) and `impact-summary.csv`.

### Next: 16M positions (owner, 2026-12-01)

Once every measure is proven and the report carries what is wanted, run all ten sets at 16M positions on the same seed and batches. Memory: measure the 3M all-set run's peak first; if 16M would not fit beside training on this 64 GB Mac, split it into `--engram-sets` groups (each set is counted independently, so the results are the same).

## Fourth pass: fair comparison across sets (owner go, 2026-12-01)

Three corrections before the 16M run, so the sets can be compared on what they actually teach.

1. **Region size.** Report, per set, the involved lookups, the involvement rate and move bits *per involved lookup* beside bits per lookup. A key that reads more squares is involved more often and collects more bits without saying more per move.
2. **Legality.** A third pass over the same batches (hashes checked as for pass 2) rebuilds each sampled position (`BoardEncoder.decodeSynthetic`, mover as white, the encoder frame) and lists its legal moves (`MoveGenerator.legalMoves`). For each lookup the move touches, L = the legal moves touching the region, coded like the played move. **Choice bits** = Σ over involved lookups of log₂ p_L(played) + log₂ |L|, where p_L is the pattern's move distribution (pass 2) restricted to L and renormalised: how much better the pattern predicts the move than a uniform pick among the legal moves it allows. **Legality bits** = move bits − choice bits (what the pattern's legal-move limits explain). Miller–Madow corrected like move bits. Per pattern and per set; impact is reported both ways (move + outcome, and choice + outcome), and the boards rank by choice + outcome.
3. **Overlap with the 3×3 patch.** What a set adds once the 3×3 patch at the same square is known, for the move inside that 3×3 window: `+rank` / `+file` / `+square` contain the patch, so added bits = their move bits − the patch's (same windows); for the pawn window and knight squares (one key per square, like the patch) a joint key (patch, set key) is counted in pass 1 and its move distribution in pass 2, and added bits = joint move bits − patch move bits over the 3×3 window. Rays, pawn files, king zone and material are not keyed per square, so their overlap is not measured in this pass (decision T2). Output `overlap.csv`.

## Fifth pass: held-out scoring and matched overlap (owner go, 2026-12-01)

The fourth pass's choice bits score each pattern's move distribution on the lookups it was fitted on, and its overlap subtracts the patch's bits over **all** of the patch's involved lookups from a finer key's bits over only **its** eligible lookups (the common positions). Both inflate what finer keys add: at 16M the joint pawn-window key showed +0.405 choice bits over the patch while the pawn window alone carried 0.018.

1. **Held-out choice bits.** Two more passes over the same batches (hashes checked as for passes 2–3), after pass 3's counters are freed. Split by the sampled position's index in the stream: even = fit, odd = score. Pass 4 builds each eligible pattern's move distribution (same eligibility: ≥ 100 occurrences in pass 1) from fit positions only. Pass 5 scores each involved lookup of a scored position: log₂ p(played) + log₂ |L|, with p = (count(played) + α) / (Σ_{c∈L} count(c) + α·|L|), α = 0.5 (Krichevsky–Trofimov), over the legal codes L touching the region (pass 3's L). No small-sample correction: held-out scoring needs none. A pattern with no fit lookup scores 0 (uniform over L).
2. **Matched overlap.** In pass 5, for each set keyed per 3×3 window square (+rank, +file, +square, the joint pawn-window and knight keys), the patch's held-out bits are summed over exactly the lookups where that set's key is eligible and involved, so added bits compare the same lookups. Also reported: the patch's bits over all its involved lookups, to show the selection effect.
3. **Outputs.** `held-out.csv` (per stream: scored involved lookups, held-out choice bits per involved lookup) and `held-out-overlap.csv` (per comparison: matched lookups, set bits, patch bits on the matched lookups, added bits, patch bits over all). Manifest schema 5 adds `relevance.held_out` (split rule, α, fit and scored positions, played-not-legal count, hash check). The report shows both tables beside the in-sample ones.
4. **Validation.** Unit tests: the held-out formula (no data → 0 bits; unseen played move takes α's share), and the matched overlap counting only lookups where the comparison key is eligible. Rerun the 16M configuration: in-sample files must equal `run-16m/`'s byte for byte (same inputs), held-out numbers are the new result.

Decisions (made while implementing, noted for the owner): α = 0.5; split by position-index parity (both halves sample the whole stream's span, so neither half is earlier in the corpus); one fold, not two (two folds would double passes 4–5; each half is 8M positions).

## Sixth pass: table width and hashed-row capacity for 3×3 + square (owner go, 2026-12-02)

The held-out run ranks 3×3 + square first per lookup (0.473 held-out choice bits, 91 % of the patch's involved lookups). The minimal training test (step 3 below) puts one hashed table for that key into R-mxrv's model. Two offline checks size it first, on the CPU, inside the existing held-out passes 4–5 (no extra pass over the corpus). They run whenever `patch3x3_square` is among the counted sets.

### Check 1: width (rank)

- **Model.** For each eligible pattern k (≥ 100 occurrences in pass 1, as before) and move code m: logit = u_k · v_m + b_m, u_k and v_m of width d, b_m per code. v and b are shared by all patterns, as a table row read through a shared projection would be. Codes are pattern-relative (`EngramMoveCode`), so one vocabulary covers every square: the codes seen in the fit half, plus one "other" code for codes never seen there.
- **Fit.** Pass 4's fit-half move counts per eligible pattern; loss Σ_k Σ_m c_k(m) · −log softmax(logits_k)(m) over all codes (weighted by count, so each pattern weighs as its lookups do). Full-batch Adam (learning rate 0.02, β 0.9 / 0.999), 400 iterations, U and V initialised uniform ±0.05 from a seeded generator (the run seed), b from the log of the smoothed global code frequency. Rows are processed in chunks, in parallel, with partial gradients summed in chunk order (deterministic up to Accelerate's BLAS). Widths 4, 8, 16, 32, 64.
- **Score (pass 5).** For each involved lookup of an eligible pattern: q = the model's softmax restricted to the legal codes L and renormalised; p(played) = (n_L · q(played) + α) / (n_L + α·|L|), with n_L the pattern's fit count on L and α = 0.5. This is the exact table's held-out formula with its counts replaced by n_L · q, so as the width grows the score tends to the exact table's (0.473 at 16M); a pattern with no fit count scores 0 as before. Choice bits = log₂ p(played) + log₂ |L|.
- **Output** `capacity-width.csv`: width, parameters (patterns × d + codes × (d + 1)), final fit loss (bits per fit involved lookup), relative loss change over the last 50 iterations (a convergence flag), scored lookups, held-out choice bits per involved lookup; plus a row `exact` (the fifth pass's number).
- **Decision rule.** The smallest width whose held-out bits are within 0.01 of the exact table's.

### Check 2: hashed rows

- **Hash.** One 64-bit mix of the exact key (splitmix64's finalizer, a bijection on 64 bits, so no collisions before slicing). Head h of a table with 2^b rows uses bits [h·b, (h+1)·b) of the mix; at most 3 heads and (h+1)·b ≤ 64 (3 × 21 = 63).
- **Fit-half counts for every pattern.** Pass 4 records every involved lookup of the 3×3 + square key, eligible or not, as one packed value (key << 16 | move code; keys use 41 bits, codes < 2^16), then sorts them into per-pattern move counts. Each (b, h) folds those into per-row move counts (all patterns hashed to a row share its counts), b = 17…21, h = 0…2.
- **Score (pass 5)**, every involved lookup of the key (eligible or not):
  - exact: the pattern's own fit counts with the fifth pass's formula (eligible lookups must reproduce the fifth pass's number exactly; the run fails if not, as a bug);
  - hashed, 1 / 2 / 3 heads at each b: each head's row counts with the same formula give p_h over L; heads combined two ways — geometric (p ∝ Π p_h^{1/H} over L, the analogue of summing the heads' embeddings into one set of logits) and arithmetic (mean of p_h);
  - reported over eligible lookups and over all involved lookups.
- **Collisions** (fit-half involved lookups, every pattern): per (b, H) the share of lookups whose pattern holds ≥ 90 % of the lookups of at least one of its rows (a clean row), the share holding < 50 % in every row, and the share of rows occupied.
- **Outputs** `capacity-hash.csv` (b, heads, combine, population, lookups, hashed bits, exact bits on the same lookups, gap) and `capacity-collisions.csv`. Manifest schema 6 adds `relevance.capacity`. The report gets three tables.
- **Decision rule.** The smallest b and H whose geometric-combined gap to exact is ≤ 0.005 bits on eligible lookups and ≤ 0.01 on all involved lookups.

### Training scale

Training sees far more positions than the sample (R-mxrv: ~530M positions sampled by step 130,000; 16M here), so more patterns become frequent enough to matter. Rather than model that, run the checks at two sample sizes, 16M and 64M positions (`--engram-sets patch3x3_square`, otherwise the 16M command), and read the trend of the chosen width and b; if 64M moves either choice, consider 128M. Eligibility stays ≥ 100 occurrences in pass 1, so at 64M more patterns are eligible and the exact baseline itself moves; the trend is read gap to exact, not raw bits.

Cost: the packed fit lookups are ~10.6 per fit position (8 B each: ~0.7 GB at 16M, ~2.7 GB at 64M), freed once sorted; the row tables (one per b and head, codes and counts per row, built by bucketing on the row) are at most the number of distinct (pattern, code) pairs each. The width fit is ~400 full-batch iterations of three matrix products per width over ~421k patterns × ~600 codes at 16M (minutes, all cores). Passes 4–5 stay single-threaded otherwise; the 64M run is roughly four times the per-pass time of the 16M one.

### Validation

- Unit tests:
  - the hash: bit slices for each head, the (h + 1)·b ≤ 64 limit, determinism;
  - packing and sorting into per-pattern counts;
  - folding patterns into rows (two patterns in one row add up);
  - the hashed score equals the exact score when every row holds one pattern;
  - geometric and arithmetic combination with one head equal the single head;
  - the low-rank fit on a toy problem recovers a rank-1 distribution and scores within 0.01 of exact.
- Run checks: batch hashes equal across passes; 16M's exact-eligible bits equal `run-16m-heldout/`'s `patch3x3_square` held-out number exactly.

### Step 3 (after the checks; needs its own owner go)

R-mxrv's architecture plus one hashed 3×3 + square table (heads, rows and width from checks 1–2), read per square, gated by the trunk's features, projected 1×1 to 128 channels (zero-initialised) and added after the stem; same corpus, seed, schedule and loss, from scratch to 40,000 steps, batch hashes matching R-mxrv's; baseline R-mxrv's own rows; a win is ≥ +30 large-set pElo sustained over the four learning-rate cycles. Only if it wins: the king zone, then the 3×3 + pawn-window joint key, each ablated; knight squares last.

Decisions (made while planning, noted for the owner): both checks ride on passes 4–5 rather than new passes; width scored through the exact formula with counts n_L·q so width and exact are on one scale; Adam 400 iterations with a convergence column rather than a tuned optimiser; geometric combination as the primary hashed score; training scale read from a 16M/64M trend, not extrapolated by a model.

## Seventh pass: separate tables vs joint key (owner go, 2026-12-05)

At 16M the joint keys scored 0.728 (3×3 + pawn window) and 0.750 (3×3 + knight squares) held-out choice bits per involved lookup, against 0.351 for the patch alone, −0.026 for the pawn window alone and 0.224 for the knight squares alone. Question: does the gain need a joint key, or would two separate tables (the patch's, the other set's) whose outputs are combined capture it? A joint key costs one row per distinct pair (668k eligible pairs vs 254k + 358k for the two sets at 16M); separate tables cost one row per pattern of each.

1. **The other set's key over the patch's window.** For each pairable set (pawn window, knight squares) counted with the patch, a held-out stream `<set>@patch3x3_window`: at each square the set's own key (the one it counts per square), with the patch's 3×3 window as its region, so its move codes, legal codes L and played code are the patch's at that square. Eligible patterns are the set's own (≥ 100 occurrences in pass 1, same key). Pass 4 fits its move distributions over the 3×3 window from the fit half; pass 5 scores it like any stream (a row in `held-out.csv`). The set's own row keeps its own region (5×5 window, knight squares), so the two rows differ only in which moves are scored. Held-out passes only: passes 2–3 do not track it.
2. **Combination (pass 5).** On each scored lookup where the joint key is eligible and involved (the patch key and the set's key then are too — each pair occurrence is an occurrence of each key in pass 1 — and the region is the same 3×3 window; checked by precondition), p1 = the patch's held-out distribution over L and p2 = the window-restricted set's, both from the fifth pass's formula (α = 0.5, one function yields the probability vector and the score). Each combination is normalised over L and scored log₂ q(played) + log₂ |L|:
   - arithmetic mean q ∝ (p1 + p2) / 2;
   - geometric mean q ∝ √(p1·p2) (log-linear a = b = 0.5);
   - product q ∝ p1·p2 (log-linear a = b = 1, what summing two tables' logits would give);
   - log-linear q ∝ p1^a · p2^b over a, b ∈ {0, 0.25, …, 2} (81 pairs), bits summed for every pair; the best pair is reported. It is chosen on the scored half: 2 parameters over tens of millions of lookups, so the selection's optimism is negligible; the CSV's `best_loglinear_selection` column and the manifest say so.
   On the same lookups the patch alone, the window-restricted set alone and the joint key are reported (patch and joint taken from the matched overlap's sums, which cover exactly these lookups).
3. **Outputs.** `held-out-separate.csv` (one row per pairable set: matched lookups; per involved lookup the patch, the set over the window, arithmetic, geometric, product, best log-linear a, b and bits, joint). Manifest schema 7 adds `relevance.held_out.separate` (the comparisons and their streams, the combinations, the grid, the selection note). The report shows the table after the matched overlap.
4. **Reading it.** If the best combination comes within a few hundredths of the joint key, separate tables suffice; if it stays near the patch alone, the pawn window's (or knight squares') value is in the interaction and only a joint key captures it.
5. **Validation.** Unit tests: the window stream yields the set's key with the patch's region at every square; the combinations on a hand-computed toy (p2 uniform: product equals the patch alone, geometric equals p1^0.5 normalised; p1 = p2: arithmetic and geometric equal the patch alone; grid (1, 0) = patch alone, (0, 1) = set alone, (0, 0) = 0); the scorer combines exactly the joint's matched lookups; existing held-out tests unchanged (the formula refactor is bit-identical). Run: `--engram-positions 16000000 --engram-sets patch3x3,pawn_window5x5,knight_squares`; held-out rows and matched overlap for the three sets and two joints must equal `run-16m-heldout/` exactly.

Decisions (made while implementing, noted for the owner): window streams are held-out only (passes 2–3 would only add time and memory); the window streams are not matched comparisons in `held-out-overlap.csv` (a set key's eligibility does not imply the patch key's at that square); the design's "p2 uniform ⇒ geometric equals the patch alone" does not hold (√p1 renormalised is flatter than p1), so the test pins geometric = p1^0.5 instead; the log-linear grid is computed from per-code powers p^a (no exponentials of sums), exact at a or b ∈ {0, 1}; the sixth pass's hashed-row and low-rank scores, which had inline copies of the formula, now call the same function (same arithmetic, so their numbers are unchanged); the manifest's `scored_involved_lookups` stays the fifth pass's streams only (the window streams' counts are in the `separate` block); a comparison with no matched lookups writes empty scores.
