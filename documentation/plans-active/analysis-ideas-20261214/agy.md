Ranked list of **25 analyses, slicings, and tools** beyond what already exists (`--ablation-map`, `--analyze-network`/`--analyze-numerics`/`--analyze-engram`, `--eval-corpus`, `--sharpness`) and what is already planned in [ABLATION_BROWSER_V2_PLAN.md](file:///Users/andrew/cursor/drews-chess-machine/documentation/plans-active/ABLATION_BROWSER_V2_PLAN.md) (R1–R12).

Timing assumes an **Apple M5 Max** with live training on the GPU (baseline reference: 1 large-set 90,378-puzzle pass ≈ 2–3 s GPU; 1 wide-set 4,435-puzzle pass ≈ 0.15 s GPU; CPU-only work has zero GPU contention).

---

### Tier 1 — Immediate, Zero-GPU or <30 s GPU (Mostly Existing Data)

1. **Geometric & Tactical Failure Decomposition of the 90k Puzzles** — **High**
   - **Reveals:** Whether the 5-block 3×3 CNN's effective receptive field fails systematically by **Chebyshev move distance (1–7)**, **ray direction** (file/rank/diag/antidiag/knight), **move kind** (quiet/capture/check/promo/castle), board-edge proximity, or greedy-capture traps.
   - **Data/Compute:** Existing `puzzles.json` + `passes/intact.*.bin` + `python-chess` (CPU). Add 1 `--probe-model --probe-positions-out` pass if you also want the top-1 *wrong* move's geometry across all 90k.
   - **Cost:** ~20 s CPU (0 GPU; +3 s GPU for top-1 wrong moves).

2. **Paired Geometry & Trunk-Cannibalization Diff: Engram vs Batch-Matched R-mxrv** — **High**
   - **Reveals:** Explains the open mystery in [20261209-engram-series-analysis/README.md](file:///Users/andrew/cursor/drews-chess-machine/experiments/20261209-engram-series-analysis/README.md) (why `Rays-file`/`file-every-block` rely heavily on file rays yet barely beat R-mxrv overall): because `[BATCH-HASH]` is bit-identical, pairing `(Engram − R-mxrv)` and `(Engram_off − R-mxrv)` by move direction/distance shows whether Engram wins on long-file tactics while its trunk degrades on rank/diagonal/knight moves.
   - **Data/Compute:** Existing per-puzzle probe records (`DCM_PROBE_POSITIONS`) or one paired probe pass on matching steps. Pure CPU slicing.
   - **Cost:** ~15 s CPU (0 GPU if cached; ~5 s GPU per checkpoint pair).

3. **Checkpoint Soup (SWA / Trough Averaging) & LR-Cycle Basin Connectivity** — **High**
   - **Reveals:** R-mxrv's LR cycles `0.002 ↔ 0.02` forever without decaying. Averaging the last 5–10 LR-trough checkpoints (e.g., 740k–780k) and evaluating linear interpolations `α·W_a + (1−α)·W_b` (with 1 brief BN-stats recalibration pass) tests whether free pElo is sitting in the basin and reveals loss barriers across cycles or between R-mxrv and Engram trunks.
   - **Data/Compute:** Existing 1k `.safetensors` checkpoints + small Python averaging script + existing `--probe-model`/`--eval-corpus` (needs 1 tiny BN-recal pass on ~2k corpus positions).
   - **Cost:** ~10 s CPU, ~10 s GPU.

4. **Harmful-Unit, Constant-Offset & Running-Variance-Outlier Forensics** — **High**
   - **Reveals:** Why zeroing `block1.branch.ch011` *gained* +4,686 puzzles and `block0.mid.ch113` *gained* +4,264 in [ablation-map4-782k-large/ablation.md](file:///Users/andrew/cursor/drews-chess-machine/experiments/20261201-mxrv-5x3x3-elite/ablation-map4-782k-large/ablation.md), and what the 48×-median variance outliers (`blocks.1..3.bn1` ch090, `blocks.4.bn1` ch013 in [network-analysis-20261212/analysis.md](file:///Users/andrew/cursor/drews-chess-machine/experiments/20261201-mxrv-5x3x3-elite/network-analysis-20261212/analysis.md)) actually do. Cross-check their `value` delta (are "harmful" policy channels actually carrying the value head?) and test top-20 gaining units on held-out game NLL (`20261108-100629-lahw9i`).
   - **Data/Compute:** Cross-ref uses 100% existing `units.jsonl` + `json-782k/`; held-out verification uses ~20 masked `--eval-corpus` passes.
   - **Cost:** <10 s CPU; ~30–60 s GPU for held-out check.

5. **Horizontal Mirror & Spatial-Translation Invariance Audit** — **High**
   - **Reveals:** On non-castling positions, chess is strictly a↔h mirror-invariant. Measuring mirror move-agreement, `KL(p(x) ‖ mirror(p(mirror(x))))`, value error `|v(x) − v(mirror(x))|`, and kingside-vs-queenside accuracy gap tests whether the 1.8M-param CNN memorized sided templates (and whether horizontal-flip augmentation is free strength). Shifting sparse endgames by ±1 rank/file also reveals how `input.plane024` (board edge, −40,757 puzzles) anchors coordinates.
   - **Data/Compute:** Existing puzzles/held-out games + small mirror/shift transform feeding existing inference.
   - **Cost:** ~3 s GPU (all 90k mirrored puzzles), ~10 s CPU.

6. **Training Dynamics Phase Portraits & LR-Cycle Phase-Folding** — **High**
   - **Reveals:** Depth × step heatmaps of `[DYNAMICS]` `cos(g, v_old)` (directional coherence vs SGD churn), `‖Δw‖/‖w‖` per layer (which layers are under/over-stepped), and all ~86 10k-step cycles folded onto `phase ∈ [0, 1]` alongside `advRMS`, `pEnt`, `vLoss`, and `[LAYER-HEALTH]` `rvMaxOverMedian`. Shows whether late training (600k–860k) is still making coherent updates or oscillating in noise.
   - **Data/Compute:** 100% existing session logs (`train-seg*.stdout`, `~/Library/Logs/DrewsChessMachine/`). Pure Python.
   - **Cost:** ~5–10 s CPU (0 GPU).

7. **Policy-vs-Value Disagreement & 1-Ply Value-Rerank Diagnostic** — **High**
   - **Reveals:** Separates "trunk doesn't understand the resulting position" from "policy head can't express the move." Maps puzzles where value sees a decisive advantage (`v > +0.6`) yet policy misses the only winning move (and vice versa). As a *pure offline diagnostic* (not for play), scoring the top-5 policy moves' child positions with the value head quantifies how much latent strength the value head holds over the policy head.
   - **Data/Compute:** Disagreement map = 100% existing `passes/intact.*.bin` + `puzzles.json`; 1-ply diagnostic = existing inference on wide set (~22k child boards).
   - **Cost:** <5 s CPU; ~2–3 s GPU for wide-set 1-ply diagnostic.

8. **Illegal-Move Mass Anatomy & 76-Plane Policy Decomposition** — **High**
   - **Reveals:** `wide mean illegal mass` dropped to `1.4e-3` at 782k — classifying *which* illegal moves still get logit mass (moving a pinned piece, sliding through a blocker, moving from an empty square, illegal castle) exposes which chess rules remain leaky inside the trunk. Pair with per-plane weight/logit norms across the 76 policy planes (56 ray, 8 knight, 9 underpromo, 3 Q-promo).
   - **Data/Compute:** Small CLI option to dump top-5 *unmasked* logits on 4,435 wide puzzles + `python-chess` rule classifier.
   - **Cost:** ~1 s GPU, ~5 s CPU.

9. **Per-Puzzle Acquisition, Forgetting & LR-Cycle "Flapping" Trajectories (0 → 860k)** — **High**
   - **Reveals:** Which puzzles are learned once and locked in, which chronically flap on/off with the 10k LR peak (like step 484k/66k), and which themes plateau early vs keep climbing past 500k.
   - **Data/Compute:** Existing 1k checkpoints (~80–100 selected: every 10k + every 1k across two full LR cycles) + existing `--probe-model --probe-set wide --probe-positions-out`.
   - **Cost:** ~20–40 s GPU total, ~15 s CPU.

10. **Policy/Value Calibration & Stockfish Centipawn-Loss Blunder Curves** — **High**
    - **Reveals:** For a searchless engine playing at `τ = 0.02–0.2`, overconfident blunders dominate Elo. Computes policy ECE, optimal held-out temperature by phase/legal-move count, W/D/L calibration curves vs actual outcomes & Stockfish WDL, and **centipawn-loss blunder rate** (`>150 cp`, `>300 cp`) binned by policy entropy and top-1 probability.
    - **Data/Compute:** 1 inference pass on 5k held-out positions (`20261108-100629-lahw9i`) + `~/bin/stockfish` on CPU (reusing the pattern in [20261004-value-head-vs-stockfish/README.md](file:///Users/andrew/cursor/drews-chess-machine/experiments/20261004-value-head-vs-stockfish/README.md)).
    - **Cost:** ~1–2 s GPU, ~3 min CPU.

11. **Negative-Advantage Signal Audit on Corpus Replay** — **High**
    - **Reveals:** In corpus replay, every move by the eventual loser gets `A < 0` and feeds the unlikelihood loss — including sound opening book moves and optimal middlegame moves. Evaluating a 5k training-corpus sample with Stockfish (CPU) quantifies what fraction of negative-advantage updates actively penalize objectively best moves, sizing the ceiling of outcome-weighted imitation vs engine distillation.
    - **Data/Compute:** 5k corpus positions + `~/bin/stockfish` (CPU) + 1 inference pass for `V(s)` baseline.
    - **Cost:** ~1 s GPU, ~3 min CPU.

---

### Tier 2 — High Value, Light New Instrumentation (`AnalysisTapRecorder` / Small CLI)

12. **Logit Lens & Tuned Lens Across Blocks 0 → 4** — **High**
    - **Reveals:** Where tactical decisions form and flip across depth (`stem`, `block0..4.state`): applying the frozen policy/value heads (raw Logit Lens) and a fitted 1×1 affine projection (Tuned Lens) at each block shows whether NLL is still dropping steeply from block 3→4 (meaning the 5-block tower is depth-starved) and which themes crystallize early (hanging pieces, mate-in-1) vs late (deflection, zugzwang).
    - **Data/Compute:** New small tap-export path reusing [AnalysisTapRecorder.swift](file:///Users/andrew/cursor/drews-chess-machine/DrewsChessMachine/DrewsChessMachine/Network/AnalysisTapRecorder.swift) on 10k puzzles/held-out positions + CPU ridge fit for Tuned Lens.
    - **Cost:** ~5–15 s GPU, ~30 s CPU.

13. **Spatial & Global Linear Probes for Explicit Chess Concepts** — **High**
    - **Reveals:** Which chess concepts are linearly readable at each block (`stem`, `block0..4.state`, `tower`) and which are *missing*:
      - **8×8 spatial probes:** attacked by STM/opponent, attacker−defender balance, pinned piece, hanging piece, x-ray/skewer line, king-zone danger, promotion path.
      - **Global probes:** material balance, passed pawns, rook on open/7th file, pawn shield, Stockfish cp eval.
      Pinpointing concepts with poor block-4 probe accuracy directly guides architecture and Engram feature design.
    - **Data/Compute:** 1 tapped forward pass on 10k–20k held-out positions (~1 GB fp16 scratch dump via `AnalysisTapRecorder`) + `python-chess` labels + CPU ridge/logistic probes.
    - **Cost:** ~3–5 s GPU, ~3–5 min CPU.

14. **Channel "Feature Cards" (Top-Activating Positions + 8×8 Spatial Heatmaps)** — **High**
    - **Reveals:** Turns opaque IDs (`block2.state.ch011` promotion, `block0.state.ch035` zugzwang) into human-readable visual cards: top-10 max/min activating boards with 8×8 activation overlays plus piece-centered average maps (e.g., mean activation relative to opponent king or target square).
    - **Data/Compute:** Reuses the tapped forward pass from #13 with a streaming top-K heap per channel.
    - **Cost:** ~3–5 s GPU (shared with #13), ~30 s CPU; ~50 MB artifact.

15. **Counterfactual Piece-Removal & Input-Gradient Saliency on the 8×8 Board** — **High**
    - **Reveals:** For any specific tactical blunder, *which pieces on the board* drove the network's decision:
      - **Discrete counterfactuals (zero graph changes):** remove each non-king piece or unblock a ray one at a time (≤30 variants/position) and measure `Δ(logit_right − logit_blunder)`.
      - **Input-plane Integrated Gradients:** `∂(logit_right − logit_blunder)/∂input` over `25×8×8` collapsed to 8×8 + per-plane bars (MPSGraph already builds backward graphs).
    - **Data/Compute:** Counterfactuals = existing `evaluateBatched`; IG = small new inference-grad CLI.
    - **Cost:** ~1–2 s GPU for 500 puzzles (counterfactuals); ~5 s GPU (IG); <10 ms interactively for 1 board.

16. **Engram Ray-String & Hash-Collision Semantic Decoding** — **High**
    - **Reveals:** Extends `--analyze-engram` from coarse piece/phase buckets to exact **ray strings** (e.g., `"R..p..k."` on file `e`): lists the top-100 highest-α, lowest-α, and highest-`‖W_V·e‖` rays per branch/head, plus collision-bucket purity (whether colliding rays have conflicting chess meanings). Directly explains why `engram0` hurt (+24 puzzles ablated) while `engram4` helped (−63) in [ablation-map3-80k-wide/ablation.md](file:///Users/andrew/cursor/drews-chess-machine/experiments/20261211-mxrv-file-every-block/ablation-map3-80k-wide/ablation.md).
    - **Data/Compute:** Small extension to `EngramSnapshotAnalyzer` reusing `EngramIndexer` + gate/value taps on 20k positions.
    - **Cost:** ~3–5 s GPU, ~15 s CPU.

17. **Multi-Ply Puzzle Rollout & Tactical Horizon Decay** — **High**
    - **Reveals:** Current probes score only ply 1. Stepping through the full multi-move Lichess puzzle line (applying the opponent's scripted replies) measures `P(ply 3 correct | ply 1 correct)` and `P(full puzzle solved)`, exposing "hollow tactics" where the net guesses a flashy ply-1 sacrifice heuristically without seeing the ply-3 follow-up.
    - **Data/Compute:** Full move lines from `lichess_db_puzzle.csv.zst` for the 4,435 wide puzzles (~10k plies total) + existing inference.
    - **Cost:** ~1–2 s GPU, ~10 s CPU.

18. **Cross-Checkpoint Representation Similarity (CKA) & Channel-Identity Tracking** — **High**
    - **Reveals:** Linear CKA and Hungarian-matched channel correlation across checkpoints (`10k → 782k`) and across architectures (`R-mxrv` vs `file-every-block`) per block. Shows when early layers freeze vs late layers drift, validates whether `ch015` means the same thing across checkpoints before comparing ablations over time, and shows which exact block Engram reshapes most.
    - **Data/Compute:** Tap-dump 2,048 fixed held-out positions × ~12 checkpoints (~300 MB fp16) + CPU CKA/Procrustes.
    - **Cost:** ~5–10 s GPU total, ~30 s CPU.

19. **Practical Tooling: "Position Microscope" Drawer & HTML "Failure/Dynamics Atlas"** — **High**
    - **Reveals:** Makes interpretability usable during daily research rather than trapped in scripts:
      - **In-app "Position Microscope"** inside Ablation Browser (reusing [ChessBoardView.swift](file:///Users/andrew/cursor/drews-chess-machine/DrewsChessMachine/DrewsChessMachine/Views/Board/ChessBoardView.swift) and [ChannelBoardView.swift](file:///Users/andrew/cursor/drews-chess-machine/DrewsChessMachine/DrewsChessMachine/Views/Board/ChannelBoardView.swift)): click any exemplar puzzle to see (a) 8×8 counterfactual piece saliency, (b) block 0→4 Logit Lens move/WDL strip, (c) selected channel's 8×8 activation heatmap + Feature Card, and (d) hovered square's Engram ray strings & gate α.
      - **Self-contained HTML Atlas** (same pattern as [dcm_ablation_report.py](file:///Users/andrew/cursor/drews-chess-machine/scripts/dcm_ablation_report.py)): interactive tabs for 90k geometry failure matrix (#1), Engram paired diff (#2), phase-folded `[DYNAMICS]` (#6), and CKA matrix (#18).
    - **Data/Compute:** SwiftUI views + Python HTML generator; interactive board queries run in <10 ms GPU.
    - **Cost:** Engineering time; negligible runtime cost.

---

### Tier 3 — Medium Value (Deeper Structural & Causal Probes)

20. **Weight-Space Spectral Rank, 3×3 Directional Anisotropy & Trajectory Curvature** — **Medium**
    - **Reveals:** Extending `--analyze-engram`'s SVD rank to every conv/FC tensor across checkpoints (`[C_out, C_in·k²]`) checks whether 128ch blocks are full-rank (width-limited) or low-rank (redundant). Projecting 3×3 kernels onto file/rank/diagonal/center bases tests whether conv kernels already have directional bias (comparing R-mxrv vs `file-every-block`). Cosine of consecutive `ΔW_10k` displacements measures whether late SGD is progressing or orbiting.
    - **Data/Compute:** 100% existing `.safetensors` checkpoints (reusing the loader in [dcm_network_analysis.py](file:///Users/andrew/cursor/drews-chess-machine/scripts/dcm_network_analysis.py)). Pure CPU.
    - **Cost:** ~15–30 s CPU for 20 checkpoints (0 GPU).

21. **Residual-Stream Effective Dimensionality (PCA / Participation Ratio) & Collinear Twins** — **Medium**
    - **Reveals:** Per-site eigenvalue spectrum and participation ratio `(Σλ)² / Σλ²` of activations over positions×squares show how many of the 128 channels carry independent signal, expose high-mean/tiny-variance constant-offset spikes (`ch015/021/042`), and find collinear "twin" channels that mask each other during single-unit ablation.
    - **Data/Compute:** Reuses the activation dump from #13 + CPU eigendecomposition.
    - **Cost:** 0 extra GPU (shared with #13), ~10 s CPU.

22. **Targeted Pairwise & Cumulative Top-K Ablations (Backup Circuits & Cancellation Pairs)** — **Medium**
    - **Reveals:** Single-unit ablation misses redundant backup pairs (neither hurts alone; both hurt together) and cancellation pairs (potential mechanism behind `+4,686` gaining units). Guided by R2 similarity + #21 twins, test the top ~100 correlated/anti-correlated pairs plus cumulative top-k removal curves (`k = 1, 2, 4, 8, 16, 32, 64` least-costly channels/site) to measure real pruning headroom.
    - **Data/Compute:** Existing multi-unit mask support in [AblationSites.swift](file:///Users/andrew/cursor/drews-chess-machine/DrewsChessMachine/DrewsChessMachine/Network/AblationSites.swift) on wide set.
    - **Cost:** ~30–60 s GPU for ~200 targeted passes.

23. **Causal Activation Patching on Minimal Chess Pairs** — **Medium**
    - **Reveals:** Stronger causal test than zero/mean ablation (revisiting Q1 in [NETWORK_ABLATION_MAP_PLAN.md](file:///Users/andrew/cursor/drews-chess-machine/documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md)): given a clean/corrupted pair differing by 1 piece (e.g., adding luft to prevent back-rank mate, or adding a defender on a file), patch `block<i>.state[ch, sq]` from clean→corrupted to trace the exact `(depth, channel, square)` circuit that carries a tactic from source pieces to the destination move square.
    - **Data/Compute:** Small extension to `AblationSites` feeding a paired position's tapped activation as `fill`, run on 50–200 curated/auto-mutated pairs.
    - **Cost:** ~2–5 s GPU for 100 pairs; <0.5 s for one interactive pair.

24. **Low-Rating Blunder Clustering in Activation Space** — **Medium**
    - **Reveals:** Filters the ~40k misses in Map 4 to *low-rating (<1800) misses* and *high-confidence blunders* (wrong move prob >0.7, right move rank >10), then clusters them by `tower`/`policy.pre` embeddings + theme co-occurrence to surface concrete blind-spot archetypes (underpromotions, stalemate avoidance, quiet defensive retreats, en passant).
    - **Data/Compute:** Existing `intact.*.bin` + `puzzles.json` (+ #13 embeddings). Pure CPU clustering.
    - **Cost:** ~20 s CPU.

---

### Tier 4 — Low Value (Worth Skipping)

25. **Continuous Gradient-Ascent Input Optimization ("DeepDream" on `25×8×8` Planes)** — **Low**
    - **Reveals:** Synthetic continuous inputs maximizing a channel's activation — in practice, fractional piece planes ("0.3 white knight + 0.6 black pawn on e4") are out-of-distribution non-chess boards (the same reason `NETWORK_ABLATION_MAP_PLAN.md` forbids mean-ablated input planes). **Feature Cards (#14)** and **discrete counterfactual edits (#15)** answer the same question on legal chess positions at lower cost.
    - **Data/Compute:** New input-optimization loop over MPSGraph gradients.
    - **Cost:** ~1–2 min GPU per site for poor interpretability payoff.

---

### Suggested First Weekend Sequence (Highest Signal per Minute, Zero GPU Disruption)
1. Run CPU-only **#1 (90k geometry failure matrix)**, **#2 (Engram vs batch-matched R-mxrv geometry diff)**, **#4 (Map 4 harmful-unit/variance cross-ref)**, and **#6 (`[DYNAMICS]` phase-folded portraits)** — ~1 minute total CPU, zero GPU contention.
2. Spend ~30 s total GPU on **#3 (checkpoint soup test)**, **#5 (horizontal mirror invariance)**, and **#8 (illegal-mass anatomy)** — three immediate, actionable signals on free Elo / augmentation / rule leaks.
3. Build **one shared `AnalysisTapRecorder` dump CLI** (10k held-out positions, ~5 s GPU) that simultaneously unlocks **#12 (Logit/Tuned Lens)**, **#13 (chess-concept probes)**, **#14 (Feature Cards)**, **#18 (CKA)**, and **#21 (PCA dimensionality)**.
