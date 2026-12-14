# Analysis and visualization ideas (own list, written before reading Codex's)

Ranked by value for cost. "Exists" = data or code already on disk.

1. **Channel birth across checkpoints** (high). Re-run a cheap channel map (wide set, zero + mean, state sites only)
   on R-mxrv checkpoints every ~50k steps; plot each channel's cost over training. Shows when the mate detector
   (block0.state ch018), promotion channel (block2.state ch011) and the constant-offset channels form, and whether
   they form before or after pElo jumps. Exists: map CLI, checkpoints. Cost: ~5 min per checkpoint (wide).
2. **Linear probes for chess concepts** (high). Train ridge/logistic probes from each site's activations
   (per square and pooled) to targets computed on the CPU from the board: material balance, side in check, squares
   attacked by each side, pinned pieces, passed pawns, king-zone attackers, hanging pieces, mobility, legal move
   count. Probe accuracy by site = where in the tower each concept becomes linearly available. Exists: analysis
   taps, board code, corpus positions. Cost: minutes per site on 50k positions.
3. **Probe-to-ablation agreement** (high). For the channels that carry a theme (ablation), check which concept
   probe weights they carry; for channels a probe uses, check their ablation themes. Two independent lenses
   agreeing = a real feature.
4. **Saliency on the board** (high). For a puzzle: occlusion (blank each square / piece, re-run, Δ log p(right
   move)) — 64 forward passes per puzzle, exact and cheap; plus gradient × input from the training graph. Shown as a
   board overlay in the exemplar view: "which squares the network looked at". Aggregate per theme (average
   occlusion map aligned to the moving piece).
5. **Activation patching between puzzle pairs** (high, research-grade). Pair a solved and an unsolved puzzle of
   the same motif; patch one site's activations from the solved into the unsolved and see if it flips. Finds the
   layer where the failure happens. Exists: masks with additive fill are almost this; needs a per-position fill.
6. **Failure atlas** (high). Puzzles the net misses across all recent checkpoints vs ones it learned late vs ones it
   forgets and relearns (per-puzzle solve history from the probe loop's existing per-checkpoint results). Cluster
   misses by theme × phase × rating × piece type of the right move × move type (capture, quiet, check, promotion,
   underpromotion, castling). Exists: probe JSONLs per checkpoint.
7. **Policy vs value disagreement** (medium-high). Positions where the value head says winning but the policy's top
   move loses (or the reverse); value calibration curve (predicted W/D/L vs actual game result on held-out corpus
   games); value error by phase and material.
8. **Representation similarity across checkpoints, runs and architectures (CKA)** (medium-high). Linear CKA
   between sites of R-mxrv at different steps, between R-mxrv and file-every-block, between bf16 and fp32 runs.
   Shows which layers settle early, and whether Engram changes the tower's representation or just adds to it.
   Cost: activations on ~8k positions per site, cheap.
9. **Channel identity drift** (medium). Does channel 15 at 300k still do what channel 15 does at 782k? Match
   channels across checkpoints by activation correlation (Hungarian matching); flag channels that change role.
   Needed before trusting item 1's per-channel curves.
10. **Feature visualization by dataset examples** (medium). For each channel: the corpus positions (and squares)
    that activate it most and least, shown as boards with the square highlighted — the classic "what does this
    neuron respond to". Exists: corpus, taps. Cost: one pass over ~100k positions per checkpoint, top-k kept.
11. **Pairwise ablation / interaction** (medium). Ablate pairs among the top ~50 units; interaction = joint cost −
    sum of single costs. Redundant pairs (backups) vs synergistic pairs (circuits). 1,225 passes on the wide set ≈
    6 min.
12. **Residual-stream logit lens** (medium). Apply the policy head (or a fitted linear readout) to the residual stream
    after each block: how early the right move becomes top-1, per theme. Shows mates found in block 1 vs quiet moves
    only at the end.
13. **Move-type confusion** (medium). For missed puzzles: what the net played instead, classified (wrong piece, right
    piece wrong square, missed capture, played a check instead, missed underpromotion). A confusion table, per theme.
14. **Weight-space views** (medium). Per-channel spectra of conv kernels (which spatial frequencies / directions each
    3×3 filter responds to), SVD of each layer, effective rank over training, dead/always-on over training (layer
    health exists per checkpoint).
15. **Gradient attribution of training data** (medium-low, expensive). Which training positions push a given channel
    most (gradient norm contribution per batch from [DYNAMICS]-style per-sample sums). Ties features to data.
16. **Engram memory usage maps** (medium for the Engram line). Which table rows are hit by which motifs; gate α by
    square and phase (gate taps exist); ablate the memory per theme — does it help specific motifs even with no net
    gain? Exists: Engram analyzer, gate taps.
17. **Opening/phase heat** (low-medium). Ablation and probe results split by game phase and material signature
    (pawn endgame, rook endgame, opposite bishops) beyond Lichess tags, computed from the FEN.
18. **Counterfactual board edits** (low-medium, great for intuition). An interactive board in the browser: edit a
    position (move a piece), see policy/value change live, with per-channel activations and the saliency overlay.
19. **Uncertainty and temperature** (low). Policy entropy and top-1 margin vs correctness; whether low-margin
    misses are "almost solved" (rank 2) vs far off — guides whether search-free strength is capped by calibration.
20. **Training-telemetry joins** (low-medium). Join [DYNAMICS] per-layer update ratios and [LAYER-HEALTH] with the
    channel-birth curves (item 1): do channels form when their layer's update ratio peaks?

UI that ties it together: one "unit card" (ablation themes, probes it carries, top-activating boards, weight
spectrum, birth curve, neighbours) reachable from every view; one "puzzle card" (board, saliency, per-site logit
lens, which units broke it, history across checkpoints).
