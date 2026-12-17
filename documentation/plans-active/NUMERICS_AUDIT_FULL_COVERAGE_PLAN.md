# Numerics audit: every activation and the training gradient

Owner request 2026-12-17 (approved): the numerics audit (`--analyze-numerics`, the GUI's numerics-audit step;
`Network/NumericsAudit*.swift`, `App/NumericsAuditCLI.swift`) must cover every network shape the app can build —
every intermediate activation, and the backward pass. **Hard constraint:** everything lives inside the explicit
analyzer run. Nothing may add work, graph nodes or cost to training graphs, production inference, self-play, arena,
UCI or the Lichess bot.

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

See the "Gradients" section below (added with Phase B).

## Validation

- Phase A: `AnalysisTapCoverageTests`, `AnalyzerCoverageTests`, `NumericsAuditStaticTests` pass; the app builds with
  no new warnings.
