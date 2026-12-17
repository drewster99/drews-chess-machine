# Numerics audit: every activation and the training gradient

Owner request 2026-12-17 (approved): the numerics audit (`--analyze-numerics`, the GUI's numerics-audit step;
`Network/NumericsAudit*.swift`, `App/NumericsAuditCLI.swift`) must cover every network shape the app can build —
every intermediate activation, and the backward pass. **Hard constraint:** everything lives inside the explicit
analyzer run. Nothing may add work, graph nodes or cost to training graphs, production inference, self-play, arena,
UCI or the Lichess bot.

Status (2026-12-17): **both phases done** — `d8bcee19` (A), `14818b61` (B), frozen as `DCM-3201-14818b61`
(`f07354c6`). First run on R-mxrv file-every-block 321,000 (bf16, tail `fp32_from_pre_bn`): 99 taps (56 before);
gradients on 4096 Lichess positions: bf16 under its own tail 7 BAD / 10 degraded of 82 tensors, all by relative error
(stem BN β 0.56, residual LayerNorm β 0.25–0.56, γ 0.13–0.29; median over tensors 0.026; no underflow, flush or
headroom problem), fp16 71 BAD (underflow of small gradients; no loss scaling); total loss within 2.1e-4 of fp32.
145 s, peak footprint 16.9 GB. Open question for the owner: whether the relative-error thresholds (now the taps'
0.05 / 0.2) should be looser for BatchNorm / LayerNorm β and γ, whose gradients are batch sums that largely cancel.

## Phase A: activation taps everywhere

Before: 56 taps on R-mxrv file-every-block (stem output, block outputs, tower output, every BatchNorm / LayerNorm
input, the Engram trunk / value / key / gate / contribution, `policy_pre_act`, `value_fc1_act` and the head outputs).

Every builder in `ChessNetwork.swift` was audited for intermediate tensors with no tap. Added (`<p>` = `block<i>`):

| Builder | New taps | Present when |
| --- | --- | --- |
| every BatchNorm | `<site>_output` (the normalized values before any activation, which could hide an overflow, e.g. ReLU of −∞) | every BatchNorm (a LayerNorm's output is its block's output) |
| residual block | `<p>_act1` (BN1 → activation; the pre-activation block's skip-projection input too) | every block |
| residual block | `<p>_act2` (BN2 → activation, conv2's input) | pre-activation blocks |
| residual block | `<p>_branch_before_se` (the SE input: conv2 output pre-act, BN2 output post-act) | SE blocks |
| SE | `<p>_se_squeeze` (global mean, `[B, C]`), `<p>_se_fc1_pre_act`, `<p>_se_fc1_act`, `<p>_se_fc2` (pre-sigmoid, both halves under `scale_and_bias`), `<p>_se_gate` (sigmoid) | SE blocks |
| residual block | `<p>_branch` (the residual branch's output before ReZero and the add) | every block |
| residual block | `<p>_branch_scaled` (after the bounded ReZero scale, what the add receives) | ReZero blocks |
| residual block | `<p>_skip_proj` (1×1 width-change projection output) | width transitions |
| residual block | `<p>_skip_sum` (the sum before the gating activation) | `activation_gated` merge |
| feature skip | `feature_skip_output` (compress node after its activation) | `compress_conv_bn_relu` |
| policy head | `policy_final_projection` (final conv / FC output before the bias; the compute-dtype product under `mixed_final_projection`) | every policy style |
| value head | `value_conv_act`, `value_fc1_pre_act`, `value_output` (the scalar the move selection and baseline read) | always |
| Engram | `<branch>_rows` (gathered rows as both projections read them), `<branch>_output` (trunk + contribution), `<branch>_gate_logit` (before the sigmoid) | `_rows` every branch; `_output` only after the stem (after a block, that block's output tap is the same tensor); `_gate_logit` for `key_value_dot` gates |

Left untapped on purpose (each one's values reach a tap a few ops later, so an overflow or non-finite value there
still shows): conv outputs feeding a normalization (its `_input` tap); matrix products before their bias add (the
biased sum is tapped); the activation functions' internals (SiLU's sigmoid, GELU's terms); the bounded ReZero scale
(a scalar, reported by the static ReZero check); the Engram gate's RMSNorm squares, mean squares and dot (the logit
is tapped); an fp32 Engram table's rows before narrowing to the compute dtype (`_rows` is after); the
`scale_and_bias` SE's scaled branch before its additive half (`_branch` is after). The `fc_bottleneck` policy head's
hidden layer is `policy_pre_act`; concat feature skips only concatenate tapped tensors; dropout runs only in
training graphs; the logit lens is its own analysis network with no taps.

**Aliases.** Tap names are unique (two taps of one name refuse the build: `ChessNetworkError.analysisTapNameCollision`,
e.g. an after-stem Engram branch named `tower`), but some taps read the same tensor under two names, each read back
once per audit: an after-stem Engram trunk is `stem_output`, and its `_output` is a pre-activation block 0's
`bn1_input`; an ungated branch's value is its contribution; a post-activation block's `bn2_output` is its SE input or
`_branch`; a post-activation tower's last block output is `tower_output`. They cost only audit readbacks.

**Zero cost outside the audit.** A tap is a bare `taps?.record(name, tensor)` of a tensor the forward pass already
builds; production passes a nil recorder. An audit network's forward graph is production's; its only extra nodes
are the fp32 readback casts, built only on an audit network (`--analyze-numerics`, the GUI audit, and the other
analyzers that build one: checkpoint averaging's calibration and `--analyze-engram`, which read back only the taps
they name).

**Guard test** (`AnalysisTapCoverageTests`): over `AnalyzerCoverageTests.coverageArchitectures()` plus the
activation-gated merge (pre and post) and each policy style under both reduced-precision tails:

- the built taps equal exactly the set derived from the architecture's tensor plan (each plan tensor names the taps
  observing its component; a plan tensor with no rule fails), plus the parameter-free sites;
- every tap name is unique and read back in fp32; a colliding Engram branch name refuses the build;
- an audit network records exactly the forward operations of a production network of the same architecture
  (`InferenceGraphRecorder(purpose: .audit)`, inference and training mode; Engram architectures have no recorded
  form and are covered by the bare-`record` rule). An op added unconditionally to both would pass this check; the
  diff review is that guard (every Phase A change is a `record` call, a comment, or a non-graph predicate).

## Phase B: training-loss gradients, analyzer-only

`Network/NumericsAudit+Gradients.swift`, `ChessTrainer.lossGradients`.

**One loss definition.** For each audit build (fp32, then bf16 and fp16 under each reduced-precision policy tail) the
audit builds its own `ChessTrainer` at that build's architecture (`AuditBuild.architecture(from:)`), loads the audited
weights (`loadBaseWeightsResetVelocity`), and runs the training graph's own gradient tensors — the ones the update
consumes (`trainableGradientTensors`, kept from `buildTrainingOps`; already in the graph, so storing them adds no
node or work to training) — fed exactly as a training step feeds them: `buildFeeds`, the step's value baseline
(`computeValueBaselineGPU`, verified after the pass as a step verifies it), the draw penalty, the legal mask, the
label-smoothing and loss-weight scalars. Training-mode BatchNorm (batch statistics), as in a step.

**Nothing changes.** No assign runs (weights, masters, velocity, BatchNorm running statistics); dropout is bound to its
zero rate and the RNG state is never advanced; the step clock, gradient-norm history and telemetry are untouched
(`NumericsAuditGradientTests.testReadingGradientsChangesNoTrainerState`). The trainers are the audit's own, built from
the training parameters' **declared defaults** (no live setting is read), one at a time, and dropped after; no live
trainer, optimizer, replay buffer or stream is read (probe isolation). Engram tables use dense table updates, so each
table's gradient is whole.

**Positions and batches.** The positions with a played move and a game result (the corpus sample and the Lichess
bot's finished games; `AuditPosition.playedPolicyIndex` is new), z from the side to move (+1 / 0 / −1, the replay
buffer's convention). Batches of the planned training batch (4096) — the batch size sets the per-position scale of the
mean loss's gradient, which decides underflow in a narrow format — or every eligible position when there are fewer;
positions past the last whole batch are left out and counted.

**Per trainable, per build** (`GradientFormatReport`), against the fp32 build:

| Field | Meaning |
| --- | --- |
| `gradientFormat` | the dtype the build computes this gradient in (a table stored fp32 in a bf16 model has an fp32 gradient) |
| `maxAbs`, `nonFiniteFraction` | this build's largest finite \|g\| and its non-finite share |
| `headroomToFormatMax` | `gradientFormat` max over the larger of this build's and fp32's largest \|g\| |
| `underflowFraction` | fp32's finite nonzero values below `gradientFormat`'s normal range |
| `zeroedFraction` | fp32's finite nonzero values this build makes exactly 0, any cause (underflow, cancellation, a flipped ReLU gate) |
| `flushToZeroFraction` | the zeroed ones whose fp32 value is below the normal range: zeroed by underflow |
| `nonzeroWhereFP32IsZero` | values this build has nonzero where fp32 has 0 |
| `relativeErrorVsFP32` | ‖g − g₃₂‖ / ‖g₃₂‖ over the batches |

Verdicts (`NumericsAudit.Threshold`): **BAD** — any non-finite value, headroom < 1, flush-to-zero ≥ 1%
(`flushToZeroFractionBad`), relative error ≥ 0.2 (`gradientRelativeErrorBad`); **degraded** — headroom < 16,
underflow ≥ 1%, zeroed ≥ 1% (`gradientZeroedFractionDegraded`), relative error ≥ 0.05
(`gradientRelativeErrorDegraded`), or a nonzero gradient where fp32's is all zero. The relative-error thresholds start
at the activation taps' values; adjust as evidence grows. Per build also the mean total / policy / value loss and the
total's change against fp32 (a non-finite loss is BAD).

**Output.** `dynamicChecks.lossGradients` in the JSON (`lossGradientsNote` when no position qualifies,
`lossGradientsError` when the check failed — memory, a build error — without losing the forward checks); findings
with area `gradients`, subject `<tensor> (policy tail <tail>)`; one summary line per build in the stderr / `[NUMERICS]`
block; CLI line keys `gradient_positions`, `gradient_max_relative_error_<format>_<tail>`,
`gradient_bad_tensors_<…>`, `gradient_degraded_tensors_<…>`, `gradient_note` / `gradient_error`.

**Why the policy term can't be checked by finite differences.** The value baseline is computed from the current
weights and fed as a constant (MPSGraph has no stop-gradient; the placeholder is the boundary), so the loss as a
function of the weights has a baseline term the training gradient deliberately leaves out. The finite-difference test
therefore weights the policy term 0; with it, a central difference matches ε·‖g‖² (measured ratio 0.59 with the
policy term in, which is that term).

## Validation

- Phase A: `AnalysisTapCoverageTests`, `AnalyzerCoverageTests`, `NumericsAuditStaticTests` pass; the app builds with
  no new warnings.
- Phase B: `NumericsAuditGradientTests` (finite-difference check of the gradient, no trainer state changed, malformed
  batch refused, every build compared with fp32, hand-made verdicts, dense Engram table gradients, the no-position
  note) pass; `NumericsAuditStaticTests`, `AnalysisTapCoverageTests`, `DropoutRNGStateTests` pass; the app builds with no
  new warnings.
