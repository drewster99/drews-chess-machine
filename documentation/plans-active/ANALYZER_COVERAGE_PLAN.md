# Weight analyzers: cover every network feature

Owner request 2026-12-13: `--analyze-network` (the whole-network weight analyzer and the value-head analyzer, also
the GUI's Debug ▸ Analyze Network Weights / Value Head Weights / Run All Analyses) must understand every network
feature the app builds. Status: **done (G1-G11, coverage test), frozen as DCM-2917-2deaf56e; fix 13 (row-count memory) left alone (owner 2026-12-13); fix 12 (Load as Float32) implemented with lineage schema 8 (2026-12-13, build and test pending); tests written; full suite runs after 17:00 2026-12-13 (owner)**. Validation: R-mxrv 782,000 per-tensor L2 and percentiles identical to build 2905, 57 of 57 trainables exact (41 before), BN 14 + LayerNorm 5 rows (19 BN rows before); minted file drift 0 everywhere (rebuilt start = file); POC-G 44,432 analyzes in 1.48 GB peak, every tensor in its section. Decisions while building: the
section owner map is `NetworkArchitecture.weightTensorSections()`, read from the tensor plan by position (the plan's
names cannot collide; graph names can); the numerics audit's static checks stay name-based (their tests feed
hand-made tensors with no plan), and its ReZero lookup reads `block<i>_res_scale`, which no Engram name can end in;
conv detail shapes come from the plan; the export metadata schema is v7. G11 (`WeightsInitialization`): the walk
follows only branch departures; any derivation in the weights' history (precision derive, graft) leaves the start
unresolved and, then, no tensor marked exact (independent review: a precision derive rounds the draw, a graft copies
another model's biases); `--analyze-network` therefore gives a grafted model's tables no drift, which
`--analyze-engram` still resolves per table.

## Why

`NetworkWeightAnalyzer.swift`, `ValueHeadAnalyzer.swift` and `AnalysisExportMetadata.swift` last changed on
2026-10-07 (format v12). Since then: formats v13–v15, Engram branches, several feature sets per branch, directional
rays (21 commits to `NetworkArchitecture.swift`, `ChessNetwork.swift`, `EngramConfiguration.swift`,
`ArchitectureFormat.swift`). `LayerHealth.swift` is current (Engram-aware, activation-aware). The analyzers file
tensors by graph-variable **name prefix**.

## Audit (2026-12-13; file:line in `DrewsChessMachine/DrewsChessMachine/`)

Handled correctly today: stem conv/BN and per-plane labels for all six input encodings; block groups (each block's
own spec, `NetworkWeightAnalyzer.swift:94–111`); width-change skip projections; final-block and compress feature
skips; routed head inputs; tower-end BN; ReZero α (stats); policy `simple_conv` / `intermediate_conv`; W/D/L value
head with its draw-prior init from the init reference; init-neutral head options; dropout (no variables).

| # | Gap | Where | Effect |
|---|---|---|---|
| G1 | A live Engram trainer with table momentum off / `touched_rows` updates has no velocity for its tables; `exportAnalysisState` requires one velocity per trainable | `Training/ChessTrainer.swift:5792` | GUI Run All / weight analysis / numerics audit **throw** on such a trainer (the CLI path is fine: `LayerHealth` accepts both layouts) |
| G2 | SE `attenuate_only`: the gate is taken as the first half of the fc2 bias, as for `scale_and_bias` | `NetworkWeightAnalyzer.swift:702` | wrong numbers: gates for only C/2 channels |
| G3 | Sections come from name prefixes; Engram tensors (`<branch>_table<h>`, `<branch>_value_weights`, `<branch>_key_weights`) fall into "other", all branches mixed; a valid branch name such as `value_mem`, `policy_x` or `block3` would be filed into that head or block (and the value-head analyzer would include its tables) | `NetworkWeightAnalyzer.swift:72–87`, `ValueHeadAnalyzer.swift:163`; names allowed by `Engram/EngramConfiguration.swift:712, 854` | mis-sectioned output; possible misattribution |
| G4 | Engram tables: whole-table L2 / drift dominated by never-touched rows; a full `Double` sort per tensor for percentiles; value/key projections have no conv detail (missing from `convShape`) | `NetworkWeightAnalyzer.swift:518, 561–591`; `NumericsAudit.swift:417` | uninformative numbers; GB-scale memory and slow on 3 × 2²⁰ × 32 tables |
| G5 | `res_ln` LayerNorm γ/β reported in the BN dead-channel summary (any `_gamma`) | `NetworkWeightAnalyzer.swift:365–381` | mislabelled rows |
| G6 | BN "dead" = \|γ\| < 0.1 regardless of activation (`does_not_apply`, post-activation `bn2` feeding no activation) and of init (`branch_output_init: zero_last_bn_gamma` starts at γ = 0) | `NetworkWeightAnalyzer.swift:118, 680` | false "dead" channels |
| G7 | Export metadata `Architecture` is lossy (no encoding, compute dtype, policy tail, policy style/K, per-group fields, feature skip, init options, Engram, format version); `--analyze-network` / `--analyze-numerics` JSON carry no export metadata at all | `App/AnalysisExportMetadata.swift`; `App/NumericsAuditCLI.swift` | files cannot be read back to the network they describe |
| G8 | `scalar_tanh` value head: fc2 details silently nil (3-output assumption); no per-hidden-unit value fc1 read | `ValueHeadAnalyzer.swift:172–175, 283` | silent gap |
| G9 | Stem detail: planes that can never fire (basic30's repetition planes, issue #10; the 10-plane tail) and the constant edge plane are not marked, so a low weight ratio reads as "ignored by the network"; label words mix `mover_*` / `my_*` | `Views/Board/InputEncoding+ChannelNames.swift:38–79` | misleading reading |
| G10 | `fc_bottleneck` policy: no per-output-channel detail (not a conv) | `NetworkWeightAnalyzer.swift:561–591` | missing detail |
| G11 | The init reference reads only the run's own `rng.initialization`. A run branched from a minted model (R-mxrv: a fresh corpus-replay lineage from the GUI-built `20261201-3-MxRV`, whose file records init seed 17026497628901686051, scheme dcm-init-1) has none, because the run did not draw its weights; the seed is in the record's `ancestry.runs[].initialization`. Same in the Engram analyzer's `EngramInitialValues.resolve` | `App/NumericsAuditCLI.swift` (`file.safetensorsProvenance?.lineage.record?.rng.initialization`), `App/SessionController+AnalysisSnapshot.swift`, `Engram/EngramSnapshotAnalysis.swift:114` | every "init" figure falls back to same-distribution draws ("~") although the exact start is recorded |

## Fixes

1. **G1:** `exportAnalysisState` and `AnalysisOptimizerState` take the trainer's velocity layout
   (`TrainerVelocityLayout`, the one `LayerHealth` already reads) instead of requiring one velocity per trainable.
   Test: an Engram trainer with table momentum off analyzes without throwing, and its tables report "no velocity".
2. **G2:** the SE gate slice comes from the block's `seStyle` (scale-and-bias: first C of 2C; attenuate-only: all C).
   Test: both styles report C gates with the right values.
3. **G3:** sections come from the architecture, not name prefixes: one owner map from every graph variable to its
   section (`stem`, `block_<i>`, `tower_final`, `feature_skip`, `policy`, `value`, `engram:<branch>`), built from the
   architecture in build order, shared by both analyzers. "other" remains only for a variable the map does not know,
   and its presence fails a test. Test: an architecture with Engram branches named `value_mem` and `block3` sections
   every tensor correctly.
4. **G4:** an `engram:<branch>` section with the value/key projection shapes in `convShape` (width = the joined head
   widths across feature sets), and table rows summarized by the Engram analyzer's own code
   (`Engram/EngramSnapshotAnalysis.swift`, `--analyze-engram`: touched rows, row-norm distribution, drift of touched
   rows), never a second implementation. Percentiles through a bounded-memory method (histogram / selection) in both
   the weight analyzer and `NumericsAudit`, never a full sort of a table. Test: a 3 × 2²⁰ × 32 table analyzes within
   a stated memory bound, and its row figures equal `--analyze-engram`'s.
5. **G5, G6:** LayerNorm γ/β get their own rows; BN dead / mostly-off classification comes from
   `LayerHealth.batchNormSites` (activation-aware, `does_not_apply`, β/|γ|) instead of a |γ| threshold, and a γ that
   starts at 0 is judged against its init. Test: `zero_last_bn_gamma` at init reports no dead channels; a
   post-activation `bn2` is not classified.
6. **G7:** export metadata embeds the canonical `NetworkArchitecture` JSON and its format version; the CLI's
   weight, value-head and numerics files are stamped with it (and with the file's model ID, step and SHA-256). Test:
   the embedded architecture decodes back to the analyzed one.
7. **G8:** a `scalar_tanh` branch in the value-head analyzer (fc2 weight norm and bias; W/D/L fields explicitly
   "not applicable: scalar head"), and a per-hidden-unit L2 vs init for value fc1 in both head styles.
8. **G9:** the stem detail marks each plane's support from `InputEncoding` (can fire / never fires / constant), and
   the labels use one vocabulary.
9. **G10:** per-policy-channel L2 of `policy_fc_weights` for `fc_bottleneck` (input-major `[K·64, 4864]`).
10. **G11:** one function, "the initialization the weights started from": the run's own `rng.initialization`, else,
    when the run began by branching (no draw of its own), the initialization of the run it branched from, followed
    through `ancestry` to the oldest run (unrecorded when `history_before_oldest_run` is not `none`); used by the
    init reference (both analyzers, the numerics audit, GUI and CLI) and by `EngramInitialValues`. Test: R-mxrv's
    782,000 file resolves to seed 17026497628901686051, and the rebuilt initial weights equal the minted file
    `20261201-041023-20261201-3-MxRV-manual.safetensors` bit for bit. **Grafts too** (review of phases 1-2): a
    tensor a graft added was drawn under the graft's seed, not the run's; the init reference takes each tensor's
    origin from the derivation history the way `EngramInitialValues` does for tables (one function for both), so a
    graft analyzed at once reports zero drift. Test: a fresh trainer-state graft's tables report every row unmoved.
11. **Coverage test:** one test builds a small model of every architecture feature combination the presets and the
    format allow (both block styles, both SE styles, ReZero, both output norms, feature skips, three policy styles,
    both value styles, every input encoding, Engram with several feature sets and both gate modes) and asserts that
    both analyzers and the numerics audit run, section every variable without "other", and report no wrong-style
    figures. This test is what keeps the analyzers from going stale again.
12. **Load as Float32** (recheck 2026-12-13; implemented 2026-12-13 with lineage schema 8, build and tests pending): a bf16 file loaded into the GUI with Load as Float32 keeps its
    bf16-rounded values, but the init reference is built in fp32 and marks the seed's tensors exact, so an untrained
    champion shows drift. Older than G11 (a file's own seed had it too); G11 adds branched files. The fix needs the
    dtype the champion's file stored, which the champion origin does not carry (`LineageTracker.ParentFile` has no
    architecture); to be planned with the start-facts proposal (`LINEAGE_START_FACTS_PLAN.md`).
    **Done as:** the mint records its precision (`ModelInitRecord.computeDataType`, lineage schema 8, carried into
    ancestry) and the init reference is built in that precision whatever precision the weights are analyzed in
    (`AnalysisInitReference.buildArchitecture`); the reference keeps the analyzed architecture for the audit. With the
    precision unrecorded (records before schema 8) the reference is the fp32 build and only tensors no rounding to
    fp32 / bf16 / fp16 changes are exact. BN running statistics get init figures from the recorded start (`unit`
    exact, `calibrated_warmup` replayed and flagged). Tests: `LineageStartFactsTests`.
13. **Row-count memory** (review of phases 1-2): `EngramTableAnalysis` holds three `Double`s per row and
    `EngramDistribution` sorts a copy (384 MB for a 2²⁴ × 1 table); its quantiles move to the bounded selection
    (`FloatPercentiles`, extended to `Double` input or fed `Float` norms) in both analyzers. Test: the memory bound of
    fix 4 holds for a 2²⁴ × 1 table.

## Phases

One phase per fix group, each built, rechecked, independently reviewed, committed and pushed: (1) G1 + G2; (2) G3 +
G4 (owner map, Engram section, bounded percentiles); (3) G5 + G6; (4) G7; (5) G8 + G9 + G10 + G11 (with grafts); (6) the coverage test and fix 13,
then rerun `--analyze-network` on R-mxrv's checkpoints and on one Engram run, and freeze a build.

## Validation

- Every fix's test passes; the coverage test passes for every feature combination.
- R-mxrv's `--analyze-network` output is unchanged except where a fix changes it on purpose (LayerNorm rows,
  metadata), shown as a diff.
- An Engram model (POC-G, 3 × 2²⁰ tables, 3 feature sets) analyzes within the memory bound, with every tensor in its
  `engram:<branch>` section.
