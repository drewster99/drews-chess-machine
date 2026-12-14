Findings below, most important first. Line numbers refer to `documentation/plans-active/NETWORK_INSIGHT_PLAN.md`. I modified, built and committed nothing.

## Critical: designs that are wrong or would mislead

1. **A1 samples at the same point of the learning-rate (LR) cycle every time (§A1/A2 L156).** R-mxrv runs a 10k-step cosine cycle (`experiments/20261201-mxrv-5x3x3-elite/README.md:19`). Sampling "every 20k steps" lands at the same cycle phase every time, so "flapping with the LR cycle, phase-folded" cannot be measured.
   - All 866 checkpoints (every 1k steps) exist, and all were already probed on the large set (`large_probe.jsonl`, 866 lines, about 1.8 s of GPU each).
   - So use the large set at every 1k steps: about 30–45 min of GPU. That costs almost nothing extra and is not aliased.

2. **R8 cannot be computed the way §R8 (L137–139) says.** "Mean |Δ activation|" and "relative L2 change" need the intact activation of the *same position* inside the ablated pass. A batch sum of the ablated tensor (`batchSum`, `AblationSites.swift:272`) only gives Σ ablated − Σ intact.
   - Two ways to get the pairing: run an intact and a masked copy in one graph (about 2× the cost per pass), or store the intact activations per puzzle (about 1.6 GB per site on the large set).
   - The cost estimate ("one extra readback") is therefore wrong. Also, "~15 sites" is really 26 in R-mxrv (map-4 manifest).

3. **F3's size estimate is about 4× too low (§F3 L57).** R-mxrv has 23 sites shaped 128×8×8, plus value conv, fc1 and input. That is about 190k values, or about 380 KB per position in fp16.
   - 10k positions ≈ 3.7 GB; 20k ≈ 7.4 GB, not 1–2 GB.
   - `preact` is a per-channel function of the previous `state` (batch norm (BN) then activation), so dumping both is redundant.
   - The readback has to be chunked, or 8,192 positions × all sites is about 3 GB of unified memory per chunk, next to two trainers.
   - Store the site's own dtype (bf16), not fp16: fp16 overflows above 65,504, and that is exactly where the constant-offset channels R7 wants to find would sit.

4. **R2's correlations will be dominated by overall damage (§R2 L78–81).**
   - Per-puzzle ΔNLL shares a large common component (any damage raises NLL on the same fragile puzzles), so nearly every pair of units comes out positively correlated, ranked by how big its effect is.
   - Heavy NLL tails (from the floor and near-mates) let a few puzzles drive Pearson's r.
   - Fixes: remove the first principal component (or regress out the intact NLL), use rank correlation or clipped ΔNLL, and show a baseline from shuffled unit pairs.
   - The validation "r with itself = 1" cannot fail.
   - "Blocked equals single-block bit for bit" can fail for no real reason: `cblas_sgemm` picks kernels by size, so the summation order changes. Use a tolerance.

5. **A10's interaction measure is confounded by the solve threshold (L202).** "Joint Δ − sum of single Δ" on solve bits is non-additive by construction: a puzzle can only be lost once, and near-threshold puzzles flip together.
   - Measure interaction on the right-move logit margin or on NLL. Add randomly drawn pairs as the null, since pairs chosen from R2 or by cost are selected.
   - A10's validation (L268: "joint with one unit kept = single pass") only checks the masks.
   - Joint units aren't supported at all today: base-plan Q2 put pairs out of scope. Unit naming, records, manifest union and resume for multi-unit passes are unspecified.

6. **A3 leaks positions from the opening, and its probes are under-specified (§A3 L168).**
   - "Split by game" doesn't stop the same position from appearing in many games (openings). Deduplicate by PositionKey across train and test, or exclude the early plies.
   - The positions come from the corpus R-mxrv trained on. Say so, or draw from a held-out corpus.
   - Not defined: what a probe reads (the 128-vector at one square, or the flattened 8,192 values, which overfits on 20k positions), regularization choice, the metric (pins and hanging pieces are rare, so use balanced accuracy or AUROC against the base rate, not accuracy), and a control-task selectivity check.
   - F1 labels must be in the encoder's mover-relative, vertically flipped frame to match the activations.

7. **A7 builds its own agreement through the mate rule (§A7 L189–191; validation L265).**
   - Scoring terminal children by the game rule makes "value prefers the right move" automatic on mate puzzles. Report mates separately, or score only non-terminal children with the network.
   - "Held-out game results": R-mxrv was trained on the elite corpus, so a held-out set has to be a different corpus. A different corpus (for example the 2026-05 Lichess corpus, mean around 1640) changes the rating distribution, which confounds calibration.

8. **R11's statistical family moves with the view (L93–94).** "BY q across the units shown" means a unit's q changes when sites are hidden.
   - It also contradicts the base plan's declared family (one unit's breakdown table) and "specialist" as a contrast.
   - The validation at L239 ("filtered numbers equal the `breakdowns.jsonl` cell") can hold for p, but not for q.
   - Fix the family (all units of the run, per filter), label free-form filters as exploratory (many possible filter choices), and use one specificity definition. §R1 uses a Welch contrast with q < 0.05, while §R1's lookup and R11 use "filtered Δ − overall Δ" with q < 0.01: two definitions of one idea.

## Places where something the app already has would be described a second time

9. **F2 would be a third per-puzzle format.** Two already exist: `AblationPassRecord` (`AblationMapCLI.swift:1054`) and the GUI's Lichess probe JSON export v4 (`LichessProbeExporter`, `LichessProbeHistory.latestPerPuzzleResults`).
   - Better: extend `AblationPassRecord`'s schema with the played move, its probability and the top 5, and write a checkpoint probe as an intact-only record.
   - A1 also overlaps `LichessProbeComparison` (learned and forgotten puzzles between two snapshots).
   - At about 55 B per puzzle × 90k puzzles × 866 checkpoints, F2 is about 4 GB; the plan gives no size.

10. **R5's glossary should come from the site registry, not `ArchitectureDescription` (L109).** `ArchitectureDescription` describes sections (stem, block groups), not activation sites. `AblationSiteID` already holds per-kind meaning (`meanRefusal`, `AblationSites.swift:138`). Put "what this site is and what zero/mean means" on `AblationSiteID`, the one builder-filled registry. Otherwise the placement table in the base plan becomes a third copy.

11. **R10: plane names already live in three tables** in `Views/Board/InputEncoding+ChannelNames.swift` (names, short names, analyzer labels). "One table in `InputEncoding`" must replace these, not add a fourth.

12. **F4 should reuse `AnalysisTapRecorder` for its readback.** "Readback of every site in one pass" also needs a site list and a chunk size, or it reads back gigabytes (see item 3).

## Cost and feasibility beside the two live trainers

13. **No GPU budget anywhere.** Measured: a large pass takes about 3 s, and map 4 (6,227 records) took about 5 h with 10 GB of records.
   - R6: about 80 units × 23 sites × 2 methods ≈ 3,700 passes ≈ 3 h. The channel × rank option is about 47k passes ≈ 40 h.
   - R8 doubles the cost of every pass.
   - Each data phase needs a per-phase estimate, and the "pilot beside trainers" step the base plan had.

14. **R11's numbers are off (L95–96).**
    - 90,378 bits is 11.3 KB per pass, not 1.4 KB (≈ 70 MB in total; still fast, but not "a few ms").
    - "Memory-mapped records" won't work: the solved byte sits in 19-byte rows across 10 GB of `passes/`, so the first load reads all 10 GB. Build a cached bitset file per run (records keyed by their checksum).

15. **R9: SceneKit is soft-deprecated; prefer RealityKit.** The instance count is off too (26 sites, not 15).

## Phase order and foundations

16. **Phase 0 builds things long before they're needed.** F3 and F4 are first used in phases 5 and 6–8. Phase 2 (R1/R4/R11/R12) needs nothing from phase 0; it reads the existing pass records, even though the table at L53 says F2 feeds R11/R12.
    - The table says F4 is used by R6, but R6 only needs a new keep shape (`[1,C,8,8]` instead of `[1,C,1,1]`, `AblationSites.swift:258`). R7 needs the means pass, not F3.
    - Better: phase 1 → 2 → F1 + F2 → 3 → F3 → 5/7 → F4 → 6/8.
    - Phase 2 can then ship without waiting on the board labels or the dump.

17. **A4 is simpler inside the graph.** Logit lens per puzzle on the large set needs puzzle activations, which F3 doesn't hold (90k positions × 5 states ≈ 7 GB).
    - Instead, add graph branches that apply the tower-end BN, activation and policy head to each `state`, scored like the ablation pass.
    - The lens must include the tower-end BN and activation (the final norm), and R-mxrv's `out:layer_norm` sits between blocks.
    - The validation "last block equals the network's policy" (L262) passes by construction if the lens *is* the remaining network. It only tests something if the lens is defined on `state4` and the tower BN is checked separately.

## Validations that cannot fail, or test the wrong claim

18. Several cannot fail or don't test the claim:
    - CKA with itself = 1 (L266).
    - Correlation with itself = 1 (L242).
    - Raster totals equal solved counts (L259; this only catches bookkeeping).
    - R5/R10 "has a description" (L244): this doesn't catch wrong text. Also, `Presets/` doesn't cover SE, Engram, feature skip or the scalar head; iterate the `AblationSitesTests` architecture fixtures instead.
    - A2 "clusters stable on a second sample" needs a metric (e.g. adjusted Rand index (ARI)) and a threshold.
    - A8 "well above random-network baseline": linear CKA is biased high for random convolutional networks at small n and high dimension. Use debiased CKA, and define how a tensor is flattened (positions·64 × C, or positions × C·64).

19. **A9 / F4 self-patch "bit for bit":** base plan decision (e) showed that a `select` on fused bf16 work moved 41 puzzles. Inject through the same path the ablation uses and validate within the intact tolerance, not bit-exact.
    - Patching a single square at block k+ will recover little, because each 3×3 layer widens the area that feeds it; patch that whole area.
    - Mining pairs where the decision flips selects fragile positions; state it.

20. **A6:** gradient × input is zero on empty squares, because the input planes are binary. It can't credit a missing blocker; say so, or rely on occlusion. Occlusion also needs a legality rule: never remove a king, and skip positions where the side not to move is in check. Reword L264: the map must *differ* between the trained and random network.

## Owner items left under-specified

21. **R6:** "reported both ways" (L124) isn't possible for one pass. Ranks are mover-relative (encoder rank 2 is White's rank 2 and Black's rank 7); files don't change. Report mover-relative ranks, and say so.
    - Zeroing a rank at a convolutional site adds an artificial edge; mean ablation is the cleaner default.

22. **R7:** the statistics come from corpus reference positions, while ablation effects come from puzzles. Label the source, or also compute them on the puzzle set. Max and fraction > 0 need in-graph reductions, not just the sum `batchSum` already gives; specify them.

23. **R2 "channels like ch015 across blocks":** channel numbers line up only on `state`, `branch`, `stem` and `tower`, through the identity skip. `mid` and `preact` channels are unrelated coordinates.

[X7 SYSTEM ACTIVE]
