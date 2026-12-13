# Review of `NETWORK_ABLATION_MAP_PLAN.md`

**Verdict:** the plan is sound in outline, but it shouldn't start as written. Several masks don't remove what the table says they remove. The intact pass is unlikely to be bit-identical to the plain network in bf16. The statistics plan can't produce per-cell pElo intervals. The cost estimate leaves out most of the work done outside the GPU.

## 1. Correctness problems

1. **Stem site placement can leave the stem's information in the network.**
   - `stemOutputTensor` is captured at `ChessNetwork.swift:882`. It feeds the final-block skip concat (`:988`) and both feature-skip concats (`:1077`, `:1102`).
   - An after-stem Engram branch is added after the capture (`:888`).
   - If the mask is applied after line 882, ablating a stem channel removes it from the trunk only. The feature skip still carries it, so the measured cost is too low on every architecture that has a feature skip.
   - The plan must say the mask goes before the capture and before the after-stem Engram branch. "The trunk's first state" doesn't say which.

2. **The "mid" site means different things in pre- and post-activation blocks.**
   - Post-activation: mid is after `bn1 → act1`, before conv2 (`:3565ff`).
   - Pre-activation: `bn1 → act1` normalizes the block input (inC channels), and that output also feeds the skip projection on a width change (`skipProjInput = h`, `:3550`). The real mid point is after `bn2 → act2`, before conv2.
   - Define mid as "the input to conv2" for both styles. Name the pre-activation input normalization as its own optional site.

3. **"Branch output, before the skip add" depends on SE and ReZero.**
   - The site must come after SE and the ReZero scale (`:3650`). Otherwise a scale-and-bias SE adds its β back after the mask (`:3788`), and the channel isn't removed.
   - The SE squeeze reads every channel of `z`. A mask after SE removes one channel's output but leaves its influence on the other channels' gates. Hand-zeroing conv2's weights for that channel would also change every other channel's SE gate. These are two different ablations, and the plan conflates them.

4. **Phase 1's hand-zeroed equivalence test is specified wrongly.**
   - In inference, BN computes `γ(x−μ)/σ+β`. With conv weights and β zeroed, the output is `−γμ/σ`, not 0.
   - The equivalent edit is γ = 0 and β = 0. Every activation has f(0) = 0 (`NetworkArchitecture.swift:290`), so the activation then gives 0.
   - At the branch output this works only when there is no SE, or with attenuate-only SE. Scale-and-bias SE needs its fc2 bias for that channel zeroed, and even then the other channels' gates move (item 3).
   - The validation case "block-4 BN1 channel-13 result reproduces" depends on exactly which tensors the 2026-12-05 copy zeroed. Check that before using it as an oracle.

5. **Input-plane ablation never reaches Engram.** Engram indices are computed on the CPU from the unablated planes (CLAUDE.md: `EngramIndexer`, "callers never supply `engram_indices`"). An input-plane mask inside the graph therefore leaves every Engram key intact, so on Engram models input-plane maps are partial. Mean-ablated (fractional) planes couldn't be hashed anyway. Either refuse input-plane units on Engram models or report them as "trunk-only".

6. **Mean-ablation is degenerate or ill-defined in several places.**
   - **Constant planes:** basic25 plane 24 is all ones, so its mean-ablation is the identity. The basic30 planes that can never be 1 (issue #10) make zero-ablation the identity. Dead BN channels make zero-ablation the identity too.
   - Detect units whose ablation is provably the identity (activation constant over the reference sample and the puzzle set). Skip them and report them as such instead of spending passes on them.
   - **LayerNorm output norm:** the norm is taken over channels at each square (`:3151`). Ablating one branch-output channel renormalizes all channels at that square, so the measured cost isn't one channel's. That's fine, but the report must say so.
   - **Engram feature set:** zeroing a set's rows changes both W_V·e and the gate through W_K·e (the `ablate.py` docstring says so). The plan should state that a set's unit removes it from the value and the gate. Mean-ablating the rows is per-square and per-head.

7. **Reference corpus:** "the model's training corpus" exists only in the lineage of corpus-replay runs. Self-play, vs-UCI and derived models have none, and the corpus may not be on this Mac. Require `--ablation-reference-corpus` when none is recorded, with no fallback.

8. **"Intact = bit-identical" is probably not achievable in bf16.**
   - `x·1 + 0` is exact in IEEE (except −0 → +0).
   - However, inserting multiply and add nodes changes MPSGraph's fusion. For example, a conv2 epilogue that adds the skip at fp32 accumulation would now materialize a bf16 branch tensor first, changing the rounding of nearby ops.
   - **Make the ablation graph's own intact pass the pairing baseline, always.** Test equality with production as a measured tolerance, and have the plan say what happens if exact equality fails. The validation line "intact pass equals `--probe-model`" needs the same tolerance.
   - Use `select(keep, x, fill)`, not `keep⊙x + fill`: if x is Inf, `0·Inf` gives NaN.
   - Feed `keep` and `fill` in each site's own dtype. Under `fp32_from_pre_bn` the policy pre-act site is fp32, while other sites are bf16.

9. **The "zero every block = stem-and-heads-only network" validation is undefined.** With width changes the 1×1 skip projections still run (`:3675`). Activation-gated merges still apply an activation (`:3685`). LayerNorm and the tower-end BN remain. Give the reference as explicit weight edits instead.

## 2. Unit kinds and features the plan misses

- **Residual-stream channels after each block** (trunk at depth i). Only the tower output is covered, and this is the most informative unit for "where a feature lives".
- **SE as a module:** fix the gate to its reference mean. SE FC1 hidden units are another possible unit.
- **Skip projection** on width changes, as a whole.
- **Feature skip:** the stem→heads path as a whole, the compress node's channels (one node feeding both heads, so "value units never change the move" fails there), and the final-block skip concat.
- **Engram:**
  - per head (hash table) and per branch;
  - the gate itself (fix α to its mean, or to 1);
  - after-stem insertion;
  - several branches.
- **Policy head styles:** `simpleConv` has no intermediate channels (`:3853`). `fcBottleneck` has pre-conv channels. The unit list must come from the builder, not from the R-mxrv table.
- **Value head `scalarTanh`:** W/D/L measures don't apply to it.
- **Unit enumeration source:** `weightTensorPlan()` lists weights, not activation sites. To keep one source of truth, enumerate units from the sites the builder actually records (the `AblationSites` object filled during `init`), never from a parallel derivation that can drift.

## 3. Measurement and statistics

- **Per-cell Δ pElo is not workable.**
  - The probe's pElo is a maximum-likelihood fit. In small cells it is unstable or unbounded: all-correct gives a `pelo_bound`, and the `equality` tag has only 10 puzzles.
  - Within a rating bucket the rating is barely identified.
  - Paired bootstrap intervals for about 1,846 units × 2 methods × 91 breakdowns ≈ 336k cells are impractical.
  - Use Δ pElo for the overall row only, with a paired bootstrap or a Fisher-information interval. Use Δ solve rate with exact McNemar (binomial on the discordant pairs) per cell; z only when the discordant count is large.
- **Multiple comparisons:** "BH at 5% across that table" needs the table defined: per unit × breakdown, per site, or per method.
  - The tags overlap heavily. BH holds under positive dependence; otherwise use Benjamini–Yekutieli.
  - With 90k paired puzzles, trivial effects pass overall. Flag by q **and** a minimum effect.
  - "Free units" need an equivalence bound, not just "not significant".
- **The large set is a stratified sample, not a natural distribution.** Its categories are disjoint sampling strata: mate-weighted, with flat density per 100 rating points. Overall Δ values reflect that design, and the report should say so.
- **Value accuracy:** "side to move is winning" is false for `equality` puzzles. Define accuracy explicitly (argmax W, or v > 0).
  - Value units need paired per-puzzle Δv statistics (e.g. Wilcoxon), not just Δ mean W/D/L.
  - Puzzles hold almost no drawn positions, so the value map can't see draw knowledge. State that limit.
- **Pairing:** fix the chunk composition, identical across every pass. Kernel choice depends on batch size, and `forwardChunkPositions = 8192` (`ProbeModelCLI.swift:79`) leaves a 270-position remainder executable.

## 4. Cost estimate

The plan's 2.3 s is the low end of the GPU time alone. Measured large-set `gpuMs` in `experiments/20261209-engram-series-analysis` is **2.3–3.4 s**, and it already includes copying back the full policy (`Array(policy)`, `SessionController+TacticalProbe.swift:437`).

What the plan leaves out:
- **Policy readback:** 90,378 × 4,864 × 4 B ≈ 1.6 GB per pass, about 6 TB over 3,693 passes.
- **CPU fold every pass:** `foldBatch` (`:493`) regenerates legal moves, softmaxes and sorts top moves for 90k positions. It runs serially per chunk, and the GPU sits idle meanwhile because chunks don't overlap.
- **The means pass:** taps read back full per-position activations. At 16,384 × 128 × 64 × 4 B ≈ 512 MB per site, about 5 GB in total, unless reduced inside the graph.
- **Record writing**, the statistics step, and contention with trainers (it slows them, and GPU is scarce).

A realistic figure is about 4–6 h per model. Phase 7 (four large maps, a wide-set run and an Engram run) is about a day of shared GPU.

**Fix:**
- Precompute each position's legal-move mask once as a resident buffer.
- Compute inside the graph the right move's logit, the masked logsumexp (NLL), the rank as a count of legal logits above the right move's, and W/D/L. That's about 5 floats per position back.
- Overlap chunks.

That makes CPU and readback negligible and makes 2.3 s per pass plausible.

## 5. CLI, grammar, resume, output, browser and project rules

- **Selection grammar:**
  - `block3` names both the whole-block unit and the prefix of `block3.mid`, so `-block0` is ambiguous. Use `block3.branch` for the whole block.
  - Zero-padding (`ch042`) must follow each site's width (more than 999 channels on wide groups).
  - Ranges must stay within one site.
- **Output format is unspecified.** Per-puzzle records are about 20 B × 90k ≈ 1.8 MB per pass, about 6.7 GB per model in binary and around 10× that as JSON. Specify binary (safetensors or columnar) and keep it out of git; the "artifacts in repo" rule shouldn't sweep it in.
- **Resume:**
  - Write each pass's record through `FileSafety` staging plus rename, so a partial file can't count as finished.
  - Check identity on resume: model SHA, build, set fingerprint, selection, means hash. Refuse on any mismatch.
  - Define resume with a different `--ablation-units`: refuse or extend.
  - Reload `means.safetensors`; never re-measure.
  - Assign exit codes.
- **ForwardGraphOps:** the mask ops are forward ops, so they must go through `ops`. Refuse only `Purpose.inferenceExport` (`ForwardGraphOps.swift:352`), not `.audit` (`:359`); refusing every recorder loses the graph audit.
- **One source of truth:**
  - Measure means at the exact mask sites, pre-mask, from the same `AblationSites`. The existing taps sit elsewhere: BN inputs (`:2970`), `policy_pre_act`, `value_fc1_act`.
  - Do the batch reduction inside the graph.
  - Channel clustering is planned in both the browser and the Python report. Two implementations will order channels differently. Compute the order once in `AblationSummary` and write it out.
- **Browser live forward pass:** needs the model file present (path plus SHA in the manifest) and should warn when the build differs from the one that wrote the folder.
- **No stubs, and tests:** the Phase 3 test "intact pass equals `--probe-model`" needs the tolerance from §1.8.

## 6. Cut or simplify

- **Order the run:** blocks, inputs and heads first (about 200 units). Run all channels at both mid and out sites only after the first map shows it's worth it. Skip identity units automatically.
- **Mean-ablation for input planes:** it adds little and is out-of-distribution by construction. Zero-ablation is enough there.
- **Browser:** within the owner's decision D6 (both an in-app browser and an HTML report), ship Map + Unit detail + Puzzles first. Defer Compare across folders, PNG export and clustering.
- **Drop per-cell pElo** (§3).
- **Resample-ablation (Q1):** keep it out of scope, as the plan already does.

