import Foundation

// MARK: - Layer health
//
// An early warning for the layer-level failure modes measured on 2026-10-01
// (documentation/research/policy-head-2026-10-01/REPORT.md and
// experiments/20260929-se-style-ab/TENSOR-STATS.md):
//
//  (a) Dead ReLU units. A unit whose pre-activation is negative for every
//      input outputs 0 and gets exactly zero gradient, so it can never
//      recover. Measured in the SE excitation FC1 bottlenecks, where a large
//      share of some blocks' units had died. Two complementary signals catch
//      it: for a BN-fed ReLU channel, β/|γ| far below zero; for an FC hidden
//      unit (no BN in front of it), the unit's momentum velocity reaching
//      exactly zero — momentum decays geometrically while the gradient is
//      zero and lands on exact fp32 zero only after a long run of
//      consecutive zero-gradient steps, so an exact zero is strong evidence.
//  (b) Always-on units. A BN-fed ReLU channel whose β/|γ| is far above zero
//      is never zeroed: ReLU does nothing to it, so it is a linear
//      pass-through riding on a large constant, and the next layer turns that
//      constant into a hidden bias. In the policy pre-block these channels
//      carried a large part of the bf16 shared policy offset that softmax
//      cannot see.
//  (c) Runaway BN running variance. One channel's running variance far out
//      of scale with its layer's median says the conv feeding it grew one
//      row out of scale with its siblings (BN normalizes it away in the
//      forward, so nothing else shows it).
//  (d) ReZero α saturating at its tanh cap. The effective branch scale is
//      `C·tanh(α/C)`; reported as a fraction of C.
//  (e) NaN / Inf anywhere in the examined tensors.
//  (f) Head shared offsets are NOT recomputed here: the live monitors are
//      `pLogitMean` / `vLogitMean` on `[STATS]` / `[REPLAY]` / `[VS-UCI]`, and
//      the weight-level measure is `NumericsAudit`'s shared-offset report.
//
// WHY β/|γ|: after BatchNorm, channel k is modelled as normal with mean β[k]
// and spread |γ[k]|, so β/|γ| is how many spreads its typical value sits
// above zero, and the share of values ReLU zeroes is Φ(−β/|γ|). The
// thresholds below are the report's labels (dead, mostly off, always on).
// The model holds exactly only while the running statistics track the batch
// statistics, but it needs nothing beyond γ and β, which is what makes the
// live tier cheap. The β/|γ| classification is only meaningful where the
// activation has a hard zero/linear split — `relu` and `leaky_relu` (for
// which "dead" means "always on the small negative-slope side"). SiLU and
// GELU have no such split, so their sites report it as explicitly not
// applicable rather than as zero counts that would read as "healthy". Every
// activated site — SiLU and GELU included — also gets the activation-aware
// parked / mostly-off counts (`BatchNormPassThrough`: excess pass-through
// below Φ(−3) / Φ(−2)), which equal dead / mostly off exactly for relu and
// leaky_relu; those are what the `dead_channels` training-health rule reads.
//
// SITE ENUMERATION is derived from the architecture alone and mirrors the
// graph builder (`ChessNetwork`): every BatchNorm in build order, each tagged
// with the activation that consumes its output directly (or none). The names
// are `weightTensorPlan()` module paths, so the BN tensors resolve against the
// same single source of truth the builder, the safetensors writer and the
// loader use. `LayerHealthTests` cross-checks the enumeration against
// `weightTensorPlan()` and against the built graph's op wiring.
//
// Two tiers consume this module:
//  - live (`Scope.batchNormStateOnly`): the BN γ/β/running stats plus the
//    ReZero α scalars only — a few KB read on the trainer's own serial queue
//    between steps (`ChessTrainer.readLayerHealthLiveState`).
//  - checkpoint (`Scope.allTensors`): every tensor of an already-exported
//    trainer state, including optimizer velocity when present, so the
//    velocity-based dead-unit checks and the full NaN sweep run with no extra
//    GPU reads.

/// Pure layer-health analysis: site enumeration, thresholds, and the
/// summary computation. No GPU, no files, no logging.
enum LayerHealth {

    // MARK: - Thresholds

    /// β/|γ| below which a ReLU-family BN channel counts as dead: ReLU zeroes
    /// all but a sliver of its values, so it is essentially never on.
    static let deadBetaOverAbsGamma: Double = -3

    /// β/|γ| below which a ReLU-family BN channel that is not dead counts as
    /// mostly off: ReLU zeroes the large majority of its values. Disjoint
    /// from dead — a channel is counted in exactly one of dead / mostly off.
    static let mostlyOffBetaOverAbsGamma: Double = -2

    /// β/|γ| above which a ReLU-family BN channel counts as always on: ReLU
    /// almost never zeroes it, so the channel is a linear pass-through
    /// carrying a constant.
    static let alwaysOnBetaOverAbsGamma: Double = 3

    /// An FC hidden unit whose weight-velocity column norm is nonzero but
    /// below this fraction of its layer's reference unit norm counts as a
    /// low-velocity unit — on its way to the exact-zero velocity of a dead
    /// unit, or barely trained (e.g. a leaky-ReLU unit living on the 1%
    /// negative-slope trickle).
    static let lowVelocityFractionOfReferenceUnitNorm: Double = 0.05

    /// The percentile of a layer's unit velocity norms used as the
    /// reference for "low". Not the median: in a bimodal layer where more
    /// than half the units are weak (the SE bottlenecks measured on
    /// 2026-10-02), the median unit is itself a weak one and nothing looks
    /// low against it. The 90th percentile tracks the active units.
    static let lowVelocityReferencePercentile: Double = 90

    /// A ReZero block whose |effective α| is at least this fraction of its
    /// tanh cap counts as saturated.
    static let reZeroSaturatedFractionOfCap: Double = 0.99

    /// How many tensors the largest-|value| list reports.
    static let largestMagnitudeTensorReportCount = 5

    /// How many non-finite tensor names a summary keeps.
    static let nonFiniteTensorNameReportCount = 5

    /// How many zero-velocity unit indexes a summary keeps per layer.
    static let zeroVelocityUnitIndexReportCount = 16

    /// Why the live tier carries no velocity checks.
    static let liveVelocityNotReadReason =
        "the live readback reads batch-norm state and ReZero α only"

    // MARK: - Site descriptions

    /// One BatchNorm layer, named by its `weightTensorPlan()` module path.
    struct BatchNormSite: Sendable, Equatable {
        /// Plan module path, e.g. `blocks.2.bn1` or `policy.pre_bn`.
        let name: String
        let channels: Int
        /// The activation that consumes this BN's output directly, or nil
        /// when the output feeds something else first (a pre-activation
        /// stem's BN feeds block 0's BN; a post-activation block's BN2 feeds
        /// the SE / skip merge).
        let activation: ActivationFunction?

        var gammaTensorName: String { "\(name).weight" }
        var betaTensorName: String { "\(name).bias" }
        var runningMeanTensorName: String { "\(name).running_mean" }
        var runningVarianceTensorName: String { "\(name).running_var" }
        var tensorNames: [String] {
            [gammaTensorName, betaTensorName, runningMeanTensorName, runningVarianceTensorName]
        }
    }

    /// A fully-connected hidden layer followed by an activation, whose
    /// weight (and velocity) is stored in the graph's native `[inputs,
    /// units]` row-major layout: unit `j`'s weights are column `j`, element
    /// `i * unitCount + j`.
    struct HiddenUnitLayer: Sendable, Equatable {
        let weightTensorName: String
        /// The residual block this layer belongs to; nil for a head layer.
        let blockIndex: Int?
        let inputCount: Int
        let unitCount: Int
        let activation: ActivationFunction
    }

    /// One block's ReZero scalar.
    struct ReZeroSite: Sendable, Equatable {
        let blockIndex: Int
        let alphaTensorName: String
        /// The forward's soft-bound asymptote `C` in `C·tanh(α/C)`.
        let cap: Double
    }

    /// Every BatchNorm in graph build order, mirroring `ChessNetwork`:
    /// stem BN (activated only when the first block is post-activation) →
    /// per block (pre: BN1→act, BN2→act; post: BN1→act, BN2 unactivated) →
    /// tower-end BN→act (pre-activation tail only) → feature-skip compress
    /// BN→act (compress fusion with a routed head only) → policy pre-block
    /// BN→act (`intermediate_conv` / `fc_bottleneck`) → value BN→act. Block
    /// sites use the block's own activation; every architecture-level site
    /// is tagged with its own field (`stemActivation`, `towerEndActivation`,
    /// `featureSkipActivation`, `policyHeadActivation`,
    /// `valueHeadConvActivation`), read only where the site exists — so
    /// `does_not_apply`, the value an absent site holds, never becomes a tag
    /// (an absent stem activation is `nil`: its BN feeds no activation).
    static func batchNormSites(for arch: NetworkArchitecture) -> [BatchNormSite] {
        var sites: [BatchNormSite] = []
        sites.append(BatchNormSite(
            name: "stem.bn",
            channels: arch.stemOutputChannels,
            activation: arch.hasStemActivation ? arch.stemActivation : nil))

        // Thread the incoming width exactly as `weightTensorPlan` does: a
        // pre-activation BN1 normalizes the block's INPUT (including any
        // final-block feature-skip concat), a post-activation BN1 the conv1
        // output.
        var incomingChannels = arch.stemOutputChannels
        for (blockIndex, spec) in arch.expandedBlocks.enumerated() {
            let blockInputChannels = incomingChannels + arch.blockSkipExtraInputChannels(blockIndex: blockIndex)
            let prefix = "blocks.\(blockIndex)"
            switch spec.activationStyle {
            case .pre:
                sites.append(BatchNormSite(
                    name: "\(prefix).bn1", channels: blockInputChannels, activation: spec.activationFunction))
                sites.append(BatchNormSite(
                    name: "\(prefix).bn2", channels: spec.channels, activation: spec.activationFunction))
            case .post:
                sites.append(BatchNormSite(
                    name: "\(prefix).bn1", channels: spec.channels, activation: spec.activationFunction))
                // BN2 feeds the SE and the skip merge; an `activation_gated`
                // merge activates the SUM, never this BN's output alone.
                sites.append(BatchNormSite(
                    name: "\(prefix).bn2", channels: spec.channels, activation: nil))
            }
            incomingChannels = spec.channels
        }

        if arch.hasTowerEndBN {
            sites.append(BatchNormSite(
                name: "tower_final_bn", channels: arch.towerOutputChannels, activation: arch.towerEndActivation))
        }
        if arch.featureSkipUsesCompressNode {
            sites.append(BatchNormSite(
                name: "feature_skip.bn", channels: arch.towerOutputChannels, activation: arch.featureSkipActivation))
        }
        switch arch.policyHeadStyle {
        case .simpleConv:
            break
        case .intermediateConv, .fcBottleneck:
            sites.append(BatchNormSite(
                name: "policy.pre_bn", channels: arch.policyPreConvChannels, activation: arch.policyHeadActivation))
        }
        sites.append(BatchNormSite(
            name: "value.bn", channels: arch.valueHeadConvChannels, activation: arch.valueHeadConvActivation))
        return sites
    }

    /// Every SE excitation FC1 (`C → C/r`, activated by the group's
    /// `seActivation`), one per block that has one (`BlockGroup.hasSEFC1`).
    static func squeezeExcitationFC1Layers(for arch: NetworkArchitecture) -> [HiddenUnitLayer] {
        var layers: [HiddenUnitLayer] = []
        for (blockIndex, spec) in arch.expandedBlocks.enumerated() where spec.hasSEFC1 {
            let module: String
            switch spec.seStyle {
            case .none:
                preconditionFailure("LayerHealth: block \(blockIndex) has se_style '\(spec.seStyle.rawValue)' "
                    + "but SEStyle.hasFC1 reports an SE FC1; the two disagree, which is a defect")
            case .attenuateOnly:
                module = "se_attenuate"
            case .scaleAndBias:
                module = "se_scalebias"
            }
            layers.append(HiddenUnitLayer(
                weightTensorName: "blocks.\(blockIndex).\(module).fc1.weight",
                blockIndex: blockIndex,
                inputCount: spec.channels,
                unitCount: spec.channels / spec.seReductionRatio,
                activation: spec.seActivation))
        }
        return layers
    }

    /// The value head's FC1 (`flatten(conv channels × 64) → hidden`),
    /// activated by the model's `valueHeadFC1HiddenActivation` (a site every
    /// model has). The activation only labels the velocity row: zero-velocity
    /// counting measures the weight velocity whatever the function.
    static func valueFC1Layer(for arch: NetworkArchitecture) -> HiddenUnitLayer {
        HiddenUnitLayer(
            weightTensorName: "value.fc1.weight",
            blockIndex: nil,
            inputCount: arch.boardSize * arch.boardSize * arch.valueHeadConvChannels,
            unitCount: arch.valueHeadHiddenUnits,
            activation: arch.valueHeadFC1HiddenActivation)
    }

    /// Every block with ReZero, in block order.
    static func reZeroSites(for arch: NetworkArchitecture) -> [ReZeroSite] {
        var sites: [ReZeroSite] = []
        for (blockIndex, spec) in arch.expandedBlocks.enumerated() where spec.useRezero {
            sites.append(ReZeroSite(
                blockIndex: blockIndex,
                alphaTensorName: "blocks.\(blockIndex).rezero_alpha",
                cap: spec.rezeroTanhCeiling))
        }
        return sites
    }

    /// The plan tensor names the live tier reads: each BN site's γ, β,
    /// running mean and running variance, then each ReZero α.
    static func liveStateTensorNames(for arch: NetworkArchitecture) -> [String] {
        batchNormSites(for: arch).flatMap(\.tensorNames) + reZeroSites(for: arch).map(\.alphaTensorName)
    }

    /// The BN classification that applies to a site's activation. An
    /// exhaustive switch, so a new activation function must decide here.
    /// `does_not_apply` is unreachable: every site reads its activation
    /// field only where the site exists (`batchNormSites`), and `validate()`
    /// refuses `does_not_apply` at every existing site.
    static func classification(for activation: ActivationFunction?) -> LayerHealthSummary.ActivationClassification {
        guard let activation else { return .notApplicableNoActivation }
        switch activation {
        case .relu, .leakyRelu:
            return .classified
        case .silu, .gelu:
            return .notApplicableSmoothActivation
        case .doesNotApply:
            preconditionFailure("LayerHealth: 'does_not_apply' tags a batch-norm site that exists. "
                + "validate() refuses it at every existing site, so this is a defect.")
        }
    }

    // MARK: - Velocity input

    /// Where a summary's optimizer velocity comes from.
    enum VelocitySource: Sendable {
        /// The velocity tensors of a trainer-state export
        /// (`ChessTrainer.exportTrainerWeights`) in trainable order, in either
        /// `TrainerVelocityLayout`; the count says which.
        case trainerVelocity([[Float]])
        /// No velocity; the reason is recorded in the summary.
        case unavailable(reason: String)
    }

    // MARK: - Entry points

    /// Summarize a full trainer-state export: the plan's tensors followed by
    /// one velocity tensor per trainable (`TrainerResumeSnapshot.trainerWeights`).
    static func summarizeTrainerState(
        arch: NetworkArchitecture,
        trainerWeights: [[Float]]
    ) throws -> LayerHealthSummary {
        let planCount = arch.weightTensorPlan().count
        let trainableCount = arch.trainableTensorPlan().count
        // Either velocity layout (`TrainerVelocityLayout`: a touched-rows
        // trainer keeps none for the Engram tables).
        let layout: TrainerVelocityLayout?
        do {
            layout = try TrainerVelocityLayout(trainerTensorCount: trainerWeights.count, architecture: arch)
        } catch {
            layout = nil
        }
        guard layout != nil else {
            throw LayerHealthError.tensorCountMismatch(
                what: "trainer state (plan tensors + one velocity per trainable)",
                expected: planCount + trainableCount,
                got: trainerWeights.count)
        }
        return try summarizePlanAligned(
            arch: arch,
            baseWeights: Array(trainerWeights.prefix(planCount)),
            velocity: .trainerVelocity(Array(trainerWeights.dropFirst(planCount))))
    }

    /// Summarize plan-aligned base weights (the layout `exportWeights()`
    /// produces) over every tensor.
    static func summarizePlanAligned(
        arch: NetworkArchitecture,
        baseWeights: [[Float]],
        velocity: VelocitySource
    ) throws -> LayerHealthSummary {
        let plan = arch.weightTensorPlan()
        guard baseWeights.count == plan.count else {
            throw LayerHealthError.tensorCountMismatch(
                what: "plan-aligned weights", expected: plan.count, got: baseWeights.count)
        }
        var tensors: [String: [Float]] = [:]
        tensors.reserveCapacity(plan.count)
        for (spec, values) in zip(plan, baseWeights) {
            tensors[spec.name] = values
        }
        return try summarize(arch: arch, tensors: tensors, velocity: velocity, scope: .allTensors)
    }

    /// Summarize the live tier's readback (`liveStateTensorNames`).
    static func summarizeLiveState(
        arch: NetworkArchitecture,
        tensors: [String: [Float]]
    ) throws -> LayerHealthSummary {
        try readLiveState(arch: arch, tensors: tensors).summary
    }

    /// What one live readback yields: the summary every path logs, and the
    /// per-channel running-variance ratios the change alarm
    /// (`bn_running_variance_jump`) compares read to read. Both come from one
    /// pass over the same tensors, so the profile's outlier count and the
    /// summary's can never disagree.
    struct LiveStateReading: Sendable {
        let summary: LayerHealthSummary
        let runningVarianceProfile: BatchNormRunningVarianceProfile
    }

    /// The live tier's summary and running-variance profile.
    static func readLiveState(
        arch: NetworkArchitecture,
        tensors: [String: [Float]]
    ) throws -> LiveStateReading {
        let result = try summarizeWithProfile(
            arch: arch,
            tensors: tensors,
            velocity: .unavailable(reason: liveVelocityNotReadReason),
            scope: .batchNormStateOnly)
        return LiveStateReading(summary: result.summary, runningVarianceProfile: result.profile)
    }

    /// The core computation. `tensors` maps plan names to values and must
    /// hold at least every BN site's four tensors and every ReZero α; with
    /// `.allTensors` scope it must hold the whole plan. Throws on a missing
    /// tensor, a wrongly-sized one, or a name the plan does not know.
    static func summarize(
        arch: NetworkArchitecture,
        tensors: [String: [Float]],
        velocity: VelocitySource,
        scope: LayerHealthSummary.Scope
    ) throws -> LayerHealthSummary {
        try summarizeWithProfile(arch: arch, tensors: tensors, velocity: velocity, scope: scope).summary
    }

    /// `summarize`, also returning every BN site's running-variance ratios.
    /// The profile is a few KB per read; the checkpoint tier drops it (the
    /// change alarm reads the live tier only, plan BVJ-8).
    private static func summarizeWithProfile(
        arch: NetworkArchitecture,
        tensors: [String: [Float]],
        velocity: VelocitySource,
        scope: LayerHealthSummary.Scope
    ) throws -> (summary: LayerHealthSummary, profile: BatchNormRunningVarianceProfile) {
        let plan = arch.weightTensorPlan()
        let planNames = plan.map(\.name)
        let knownNames = Set(planNames)
        if let unknown = tensors.keys.sorted().first(where: { !knownNames.contains($0) }) {
            throw LayerHealthError.unknownTensor(unknown)
        }
        if scope == .allTensors, let missing = planNames.first(where: { tensors[$0] == nil }) {
            throw LayerHealthError.missingTensor(missing)
        }
        let expectedCountByName = Dictionary(uniqueKeysWithValues: plan.map { ($0.name, $0.elementCount) })
        for (name, values) in tensors {
            guard let expected = expectedCountByName[name] else {
                throw LayerHealthError.unknownTensor(name)
            }
            guard values.count == expected else {
                throw LayerHealthError.tensorSizeMismatch(name: name, expected: expected, got: values.count)
            }
        }

        // Velocity by the trainable's plan name; reported under its
        // persisted `opt.<name>.velocity` name.
        let trainables = arch.trainableTensorPlan()
        let velocityByWeightName: [String: [Float]]?
        let velocityNotIncludedReason: String?
        switch velocity {
        case .trainerVelocity(let values):
            // One per trainable, or one per trainable except the Engram
            // tables (a touched-rows trainer's layout, `TrainerVelocityLayout`).
            let layout: TrainerVelocityLayout
            if values.count == trainables.count {
                layout = .everyTrainable
            } else if TrainerVelocityLayout.hasEngramTables(arch),
                      values.count == TrainerVelocityLayout.everyTrainableExceptEngramTables
                        .velocityTrainableIndices(arch).count {
                layout = .everyTrainableExceptEngramTables
            } else {
                throw LayerHealthError.tensorCountMismatch(
                    what: "velocity tensors (one per trainable)", expected: trainables.count, got: values.count)
            }
            let velocitySpecs = layout.velocityTrainableIndices(arch).map { trainables[$0] }
            var byName: [String: [Float]] = [:]
            byName.reserveCapacity(velocitySpecs.count)
            for (spec, v) in zip(velocitySpecs, values) {
                guard v.count == spec.elementCount else {
                    throw LayerHealthError.tensorSizeMismatch(
                        name: SafetensorsModelIO.velocityTensorName(forTrainable: spec.name),
                        expected: spec.elementCount, got: v.count)
                }
                byName[spec.name] = v
            }
            velocityByWeightName = byName
            velocityNotIncludedReason = nil
        case .unavailable(let reason):
            velocityByWeightName = nil
            velocityNotIncludedReason = reason
        }

        func require(_ name: String) throws -> [Float] {
            guard let values = tensors[name] else { throw LayerHealthError.missingTensor(name) }
            return values
        }

        var batchNormHealth: [LayerHealthSummary.BatchNormSiteHealth] = []
        var profileSites: [BatchNormRunningVarianceProfile.Site] = []
        for site in batchNormSites(for: arch) {
            let gamma = try require(site.gammaTensorName)
            let beta = try require(site.betaTensorName)
            let runningVariance = try require(site.runningVarianceTensorName)
            // The plan sizes were checked above; this pins the site
            // enumeration's own channel count to them too.
            for (name, values) in [(site.gammaTensorName, gamma), (site.betaTensorName, beta),
                                   (site.runningVarianceTensorName, runningVariance)]
            where values.count != site.channels {
                throw LayerHealthError.tensorSizeMismatch(name: name, expected: site.channels, got: values.count)
            }
            let ratios = runningVarianceRatios(runningVariance)
            batchNormHealth.append(batchNormSiteHealth(
                site: site, gamma: gamma, beta: beta, runningVariance: runningVariance, ratios: ratios))
            profileSites.append(BatchNormRunningVarianceProfile.Site(
                site: site.name, channelCount: site.channels, ratios: ratios.ratios))
        }

        var reZeroHealth: [LayerHealthSummary.ReZeroHealth] = []
        for site in reZeroSites(for: arch) {
            let values = try require(site.alphaTensorName)
            guard let alpha = values.first, values.count == 1 else {
                throw LayerHealthError.tensorSizeMismatch(name: site.alphaTensorName, expected: 1, got: values.count)
            }
            reZeroHealth.append(reZeroHealthEntry(site: site, alpha: alpha))
        }

        var squeezeExcitation: [LayerHealthSummary.HiddenUnitVelocityHealth]?
        var valueFC1: LayerHealthSummary.HiddenUnitVelocityHealth?
        if let velocityByWeightName {
            var seHealth: [LayerHealthSummary.HiddenUnitVelocityHealth] = []
            for layer in squeezeExcitationFC1Layers(for: arch) {
                guard let v = velocityByWeightName[layer.weightTensorName] else {
                    throw LayerHealthError.missingTensor(
                        SafetensorsModelIO.velocityTensorName(forTrainable: layer.weightTensorName))
                }
                let layerHealth = try hiddenUnitVelocityHealth(layer: layer, velocity: v)
                seHealth.append(layerHealth)
            }
            squeezeExcitation = seHealth
            let valueLayer = valueFC1Layer(for: arch)
            guard let v = velocityByWeightName[valueLayer.weightTensorName] else {
                throw LayerHealthError.missingTensor(
                    SafetensorsModelIO.velocityTensorName(forTrainable: valueLayer.weightTensorName))
            }
            valueFC1 = try hiddenUnitVelocityHealth(layer: valueLayer, velocity: v)
        }

        // NaN / Inf sweep and per-tensor max |value|, in plan order then
        // velocity in trainable order, so reported names are deterministic.
        var examinedTensorCount = 0
        var examinedValueCount = 0
        var nonFiniteValueCount = 0
        var nonFiniteTensorCount = 0
        var nonFiniteTensorNames: [String] = []
        var magnitudes: [LayerHealthSummary.TensorMagnitude] = []
        func sweep(_ name: String, _ values: [Float], recordMagnitude: Bool) {
            let scan = scanFiniteness(values)
            examinedTensorCount += 1
            examinedValueCount += values.count
            if scan.nonFiniteCount > 0 {
                nonFiniteValueCount += scan.nonFiniteCount
                nonFiniteTensorCount += 1
                if nonFiniteTensorNames.count < nonFiniteTensorNameReportCount {
                    nonFiniteTensorNames.append(name)
                }
            }
            if recordMagnitude, let maxAbs = scan.maxAbsFinite {
                magnitudes.append(LayerHealthSummary.TensorMagnitude(name: name, maxAbs: maxAbs))
            }
        }
        for name in planNames {
            guard let values = tensors[name] else { continue }
            sweep(name, values, recordMagnitude: scope == .allTensors)
        }
        if let velocityByWeightName {
            for spec in trainables {
                guard let values = velocityByWeightName[spec.name] else { continue }
                sweep(SafetensorsModelIO.velocityTensorName(forTrainable: spec.name), values, recordMagnitude: false)
            }
        }
        let largest: [LayerHealthSummary.TensorMagnitude]? = scope == .allTensors
            ? Array(magnitudes.sorted { $0.maxAbs > $1.maxAbs }.prefix(largestMagnitudeTensorReportCount))
            : nil

        let summary = LayerHealthSummary(
            scope: scope,
            batchNormSites: batchNormHealth,
            squeezeExcitationFC1: squeezeExcitation,
            valueFC1: valueFC1,
            velocityNotIncludedReason: velocityNotIncludedReason,
            reZero: reZeroHealth,
            examinedTensorCount: examinedTensorCount,
            examinedValueCount: examinedValueCount,
            nonFiniteValueCount: nonFiniteValueCount,
            nonFiniteTensorCount: nonFiniteTensorCount,
            nonFiniteTensorNames: nonFiniteTensorNames,
            largestMagnitudeTensors: largest)
        return (summary, BatchNormRunningVarianceProfile(sites: profileSites))
    }

    // MARK: - Running-variance ratio

    /// Ratio at or above which a BN channel's running variance counts as an
    /// outlier of its site: `rvOver10xMedian=` on `[LAYER-HEALTH]`, the
    /// table's `rv≥10x` column, and the level both arms of
    /// `bn_running_variance_jump` judge (plan BVJ-6;
    /// `TrainingHealthThresholds.batchNormRunningVarianceJumpOutlierRatio` is
    /// this constant, not a second literal).
    static let runningVarianceOutlierRatio: Double = 10

    /// The one definition of a channel's running variance relative to its
    /// site: each channel's running variance divided by the median of the
    /// site's finite running variances (the 50th percentile with linear
    /// interpolation, numpy's median). `median` is nil when no value is
    /// finite. `ratios` is nil when the median is not positive (a ratio
    /// against it means nothing); otherwise one element per channel, nil for
    /// a non-finite variance (rule 1 reports it). Used by the per-site
    /// max/median, the outlier counts and the change alarm's profile, so
    /// "ratio" has one meaning everywhere.
    static func runningVarianceRatios(_ runningVariance: [Float]) -> (median: Double?, ratios: [Double?]?) {
        let sortedFinite = runningVariance.filter(\.isFinite).map { Double($0) }.sorted()
        guard !sortedFinite.isEmpty else { return (nil, nil) }
        let median = NetworkWeightAnalyzer.percentile(p: 50, sortedAscending: sortedFinite)
        guard median > 0 else { return (median, nil) }
        return (median, runningVariance.map { $0.isFinite ? Double($0) / median : nil })
    }

    /// Channels whose ratio is at least `runningVarianceOutlierRatio`.
    static func runningVarianceOutlierCount(_ ratios: [Double?]?) -> Int {
        guard let ratios else { return 0 }
        return ratios.reduce(0) { count, ratio in
            guard let ratio, ratio >= runningVarianceOutlierRatio else { return count }
            return count + 1
        }
    }

    // MARK: - Per-site computations

    /// β/|γ| classification and running-variance spread for one BN site.
    ///
    /// A channel with a non-finite γ or β is counted in
    /// `nonFiniteChannelCount` and left out of everything else. A channel
    /// with γ = 0 outputs the constant β, so (for a classified site) it is
    /// always on when β > 0 and dead otherwise; it is counted in
    /// `zeroGammaChannelCount` and left out of the β/|γ| extremes, which
    /// would be infinite. Running variance: max and median over its finite
    /// values; max/median is nil when the median is not positive. The
    /// activation-aware parked / mostly-off counts and pass-through extremes
    /// (`passThroughHealth`) cover every site an activation consumes,
    /// whatever the function; a SiLU or GELU site costs a numerical integral
    /// per channel, so callers on the cooperative pool hop to a GCD queue
    /// (`LayerHealthLog`).
    static func batchNormSiteHealth(
        site: BatchNormSite,
        gamma: [Float],
        beta: [Float],
        runningVariance: [Float]
    ) -> LayerHealthSummary.BatchNormSiteHealth {
        batchNormSiteHealth(
            site: site, gamma: gamma, beta: beta, runningVariance: runningVariance,
            ratios: runningVarianceRatios(runningVariance))
    }

    /// `batchNormSiteHealth` with the site's running-variance ratios already
    /// computed (`runningVarianceRatios(runningVariance)`), so the summary
    /// and the change alarm's profile share one computation.
    private static func batchNormSiteHealth(
        site: BatchNormSite,
        gamma: [Float],
        beta: [Float],
        runningVariance: [Float],
        ratios: (median: Double?, ratios: [Double?]?)
    ) -> LayerHealthSummary.BatchNormSiteHealth {
        let siteClassification = Self.classification(for: site.activation)
        let classifies = siteClassification == .classified
        var dead = 0
        var mostlyOff = 0
        var alwaysOn = 0
        var zeroGamma = 0
        var nonFiniteChannels = 0
        var minRatio: (value: Double, channel: Int)?
        var maxRatio: (value: Double, channel: Int)?
        for channel in 0..<site.channels {
            let g = gamma[channel]
            let b = beta[channel]
            guard g.isFinite, b.isFinite else {
                nonFiniteChannels += 1
                continue
            }
            if g == 0 {
                zeroGamma += 1
                if classifies {
                    if b > 0 { alwaysOn += 1 } else { dead += 1 }
                }
                continue
            }
            let ratio = Double(b) / abs(Double(g))
            if minRatio.map({ ratio < $0.value }) ?? true { minRatio = (ratio, channel) }
            if maxRatio.map({ ratio > $0.value }) ?? true { maxRatio = (ratio, channel) }
            guard classifies else { continue }
            if ratio < deadBetaOverAbsGamma {
                dead += 1
            } else if ratio < mostlyOffBetaOverAbsGamma {
                mostlyOff += 1
            } else if ratio > alwaysOnBetaOverAbsGamma {
                alwaysOn += 1
            }
        }

        var finiteVariances: [(value: Double, channel: Int)] = []
        finiteVariances.reserveCapacity(site.channels)
        var nonFiniteVariances = 0
        for channel in 0..<site.channels {
            let v = runningVariance[channel]
            if v.isFinite {
                finiteVariances.append((Double(v), channel))
            } else {
                nonFiniteVariances += 1
            }
        }
        let varianceMax = finiteVariances.max { $0.value < $1.value }
        let varianceMedian = ratios.median
        // The largest channel's ratio, from the one ratio definition: the
        // same division as max / median, so the value is unchanged.
        let maxOverMedian: Double? = varianceMax.flatMap { ratios.ratios?[$0.channel] }
        let passThrough: (parked: Int, mostlyOff: Int, minimum: Double?, median: Double?)?
        do {
            passThrough = try passThroughHealth(activation: site.activation, gamma: gamma, beta: beta)
        } catch {
            // The one production caller (`summary`) refuses tensors whose
            // sizes differ from the site's channel count before calling here,
            // so unequal γ / β lengths are a code bug, never data to hide.
            preconditionFailure("\(site.name): \(error.localizedDescription)")
        }

        return LayerHealthSummary.BatchNormSiteHealth(
            site: site.name,
            activation: site.activation,
            channelCount: site.channels,
            classification: siteClassification,
            deadChannelCount: classifies ? dead : nil,
            mostlyOffChannelCount: classifies ? mostlyOff : nil,
            alwaysOnChannelCount: classifies ? alwaysOn : nil,
            zeroGammaChannelCount: zeroGamma,
            nonFiniteChannelCount: nonFiniteChannels,
            minBetaOverAbsGamma: minRatio?.value,
            minBetaOverAbsGammaChannel: minRatio?.channel,
            maxBetaOverAbsGamma: maxRatio?.value,
            maxBetaOverAbsGammaChannel: maxRatio?.channel,
            runningVarianceMax: varianceMax?.value,
            runningVarianceMaxChannel: varianceMax?.channel,
            runningVarianceMedian: varianceMedian,
            runningVarianceMaxOverMedian: maxOverMedian,
            nonFiniteRunningVarianceCount: nonFiniteVariances,
            runningVarianceOutlierCount: runningVarianceOutlierCount(ratios.ratios),
            parkedChannelCount: passThrough?.parked,
            parkedMostlyOffChannelCount: passThrough?.mostlyOff,
            minPassThrough: passThrough?.minimum,
            medianPassThrough: passThrough?.median)
    }

    /// The activation-aware parked / mostly-off counts and the pass-through
    /// extremes of one site (`BatchNormPassThrough`), over its finite
    /// channels; nil when no activation consumes the site's output. Throws
    /// when γ and β differ in length: one value of each per channel, so a
    /// mismatch is a bug, not a smaller channel count.
    static func passThroughHealth(
        activation: ActivationFunction?,
        gamma: [Float],
        beta: [Float]
    ) throws -> (parked: Int, mostlyOff: Int, minimum: Double?, median: Double?)? {
        guard gamma.count == beta.count else {
            throw LayerHealthError.tensorSizeMismatch(name: "β (per-channel, beside γ)", expected: gamma.count,
                                                      got: beta.count)
        }
        guard let activation, BatchNormPassThrough.isModeled(activation) else { return nil }
        var parked = 0
        var mostlyOff = 0
        var passThroughs: [Double] = []
        passThroughs.reserveCapacity(gamma.count)
        for channel in gamma.indices {
            let g = Double(gamma[channel])
            let b = Double(beta[channel])
            guard g.isFinite, b.isFinite else { continue }
            switch BatchNormPassThrough.band(activation: activation, gamma: g, beta: b) {
            case .parked: parked += 1
            case .mostlyOff: mostlyOff += 1
            case .passing: break
            }
            passThroughs.append(BatchNormPassThrough.passThrough(activation: activation, gamma: g, beta: b))
        }
        let sorted = passThroughs.sorted()
        let median: Double? = sorted.isEmpty
            ? nil
            : NetworkWeightAnalyzer.percentile(p: 50, sortedAscending: sorted)
        return (parked, mostlyOff, sorted.first, median)
    }

    /// Zero- and low-velocity units of one FC hidden layer. `velocity` is in
    /// the weight's native `[inputs, units]` layout, so unit `j` is column
    /// `j`. A unit with any non-finite velocity entry is counted in
    /// `nonFiniteUnitCount` and left out of the norms. The median and the
    /// reference percentile cover every finite unit, zero ones included;
    /// "low" counts nonzero units below
    /// `lowVelocityFractionOfReferenceUnitNorm` × the reference
    /// (`lowVelocityReferencePercentile`) norm.
    static func hiddenUnitVelocityHealth(
        layer: HiddenUnitLayer,
        velocity: [Float]
    ) throws -> LayerHealthSummary.HiddenUnitVelocityHealth {
        let units = layer.unitCount
        let inputs = layer.inputCount
        guard velocity.count == inputs * units else {
            throw LayerHealthError.tensorSizeMismatch(
                name: SafetensorsModelIO.velocityTensorName(forTrainable: layer.weightTensorName),
                expected: inputs * units, got: velocity.count)
        }
        // Row-major accumulation: one pass over contiguous memory.
        var sumOfSquares = [Double](repeating: 0, count: units)
        var hasNonzero = [Bool](repeating: false, count: units)
        var hasNonFinite = [Bool](repeating: false, count: units)
        velocity.withUnsafeBufferPointer { buffer in
            for row in 0..<inputs {
                let rowStart = row * units
                for unit in 0..<units {
                    let v = buffer[rowStart + unit]
                    guard v.isFinite else {
                        hasNonFinite[unit] = true
                        continue
                    }
                    if v != 0 {
                        hasNonzero[unit] = true
                        let d = Double(v)
                        sumOfSquares[unit] += d * d
                    }
                }
            }
        }

        var zeroUnits: [Int] = []
        var nonFiniteUnits = 0
        var finiteNorms: [Double] = []
        finiteNorms.reserveCapacity(units)
        for unit in 0..<units {
            if hasNonFinite[unit] {
                nonFiniteUnits += 1
                continue
            }
            finiteNorms.append(sumOfSquares[unit].squareRoot())
            if !hasNonzero[unit] { zeroUnits.append(unit) }
        }
        let sortedNorms = finiteNorms.sorted()
        let median: Double? = sortedNorms.isEmpty
            ? nil
            : NetworkWeightAnalyzer.percentile(p: 50, sortedAscending: sortedNorms)
        let reference: Double? = sortedNorms.isEmpty
            ? nil
            : NetworkWeightAnalyzer.percentile(p: lowVelocityReferencePercentile, sortedAscending: sortedNorms)
        let threshold = reference.map { $0 * lowVelocityFractionOfReferenceUnitNorm }
        var lowUnits = 0
        if let threshold {
            for unit in 0..<units
            where !hasNonFinite[unit] && hasNonzero[unit] && sumOfSquares[unit].squareRoot() < threshold {
                lowUnits += 1
            }
        }

        return LayerHealthSummary.HiddenUnitVelocityHealth(
            layer: layer.weightTensorName,
            blockIndex: layer.blockIndex,
            activation: layer.activation,
            inputCount: inputs,
            unitCount: units,
            zeroVelocityUnitCount: zeroUnits.count,
            zeroVelocityUnits: Array(zeroUnits.prefix(zeroVelocityUnitIndexReportCount)),
            lowVelocityUnitCount: lowUnits,
            nonFiniteUnitCount: nonFiniteUnits,
            medianUnitVelocityNorm: median,
            referenceUnitVelocityNorm: reference,
            lowVelocityThreshold: threshold)
    }

    /// One block's ReZero α against its cap. A non-finite α leaves every
    /// derived value nil (it is also counted by the NaN sweep).
    static func reZeroHealthEntry(site: ReZeroSite, alpha: Float) -> LayerHealthSummary.ReZeroHealth {
        guard alpha.isFinite, site.cap > 0 else {
            return LayerHealthSummary.ReZeroHealth(
                blockIndex: site.blockIndex, alpha: nil, cap: site.cap,
                effectiveAlpha: nil, fractionOfCap: nil, saturated: nil)
        }
        let rawAlpha = Double(alpha)
        let fraction = tanh(rawAlpha / site.cap)
        return LayerHealthSummary.ReZeroHealth(
            blockIndex: site.blockIndex,
            alpha: rawAlpha,
            cap: site.cap,
            effectiveAlpha: site.cap * fraction,
            fractionOfCap: fraction,
            saturated: abs(fraction) >= reZeroSaturatedFractionOfCap)
    }

    /// Count of non-finite values and the largest finite |value|.
    static func scanFiniteness(_ values: [Float]) -> (nonFiniteCount: Int, maxAbsFinite: Double?) {
        var nonFinite = 0
        var maxAbs: Float = 0
        var sawFinite = false
        values.withUnsafeBufferPointer { buffer in
            for v in buffer {
                if v.isFinite {
                    sawFinite = true
                    let a = abs(v)
                    if a > maxAbs { maxAbs = a }
                } else {
                    nonFinite += 1
                }
            }
        }
        return (nonFinite, sawFinite ? Double(maxAbs) : nil)
    }
}

// MARK: - Summary

/// The result of one layer-health pass. Every `Double` is finite by
/// construction (non-finite inputs are counted, never propagated), so the
/// summary always JSON-encodes.
struct LayerHealthSummary: Codable, Sendable, Equatable {

    /// Which tensors the summary saw.
    enum Scope: String, Codable, Sendable {
        /// BN γ/β/running stats and ReZero α only (the live tier). No
        /// velocity checks and no largest-|value| list.
        case batchNormStateOnly = "batch_norm_state_only"
        /// Every model tensor, plus optimizer velocity when available.
        case allTensors = "all_tensors"
    }

    /// Whether the dead / mostly-off / always-on classification applies.
    enum ActivationClassification: String, Codable, Sendable {
        /// ReLU or leaky ReLU consumes the BN output: classified.
        case classified
        /// SiLU or GELU: no hard on/off split, so not classified.
        case notApplicableSmoothActivation = "not_applicable_smooth_activation"
        /// No activation consumes the BN output directly.
        case notApplicableNoActivation = "not_applicable_no_activation"
    }

    struct BatchNormSiteHealth: Codable, Sendable, Equatable {
        let site: String
        let activation: ActivationFunction?
        let channelCount: Int
        let classification: ActivationClassification
        /// nil when `classification` is not `.classified`.
        let deadChannelCount: Int?
        let mostlyOffChannelCount: Int?
        let alwaysOnChannelCount: Int?
        let zeroGammaChannelCount: Int
        let nonFiniteChannelCount: Int
        /// Extremes of β/|γ| over finite channels with γ ≠ 0; nil when there
        /// are none.
        let minBetaOverAbsGamma: Double?
        let minBetaOverAbsGammaChannel: Int?
        let maxBetaOverAbsGamma: Double?
        let maxBetaOverAbsGammaChannel: Int?
        let runningVarianceMax: Double?
        let runningVarianceMaxChannel: Int?
        let runningVarianceMedian: Double?
        /// nil when the median running variance is not positive.
        let runningVarianceMaxOverMedian: Double?
        let nonFiniteRunningVarianceCount: Int
        /// Channels whose running variance is at least
        /// `LayerHealth.runningVarianceOutlierRatio` times the site's median
        /// (`LayerHealth.runningVarianceRatios`); 0 when the median is not
        /// positive.
        let runningVarianceOutlierCount: Int
        /// Activation-aware counts (`BatchNormPassThrough`), over finite
        /// channels: parked (excess pass-through < Φ(−3)) and mostly off
        /// (< Φ(−2)). nil only when no activation consumes the site's output.
        /// For relu / leaky_relu they equal `deadChannelCount` /
        /// `mostlyOffChannelCount` exactly; for silu / gelu they are the only
        /// classification.
        let parkedChannelCount: Int?
        let parkedMostlyOffChannelCount: Int?
        /// Smallest and median pass-through E|f'(γz + β)| over finite
        /// channels; nil when no activation consumes the output or no channel
        /// is finite.
        let minPassThrough: Double?
        let medianPassThrough: Double?

        /// Dead + mostly off + always on; nil when not classified.
        var unhealthyChannelCount: Int? {
            guard let dead = deadChannelCount, let off = mostlyOffChannelCount, let on = alwaysOnChannelCount else {
                return nil
            }
            return dead + off + on
        }

        enum CodingKeys: String, CodingKey {
            case site
            case activation
            case channelCount = "channel_count"
            case classification
            case deadChannelCount = "dead_channel_count"
            case mostlyOffChannelCount = "mostly_off_channel_count"
            case alwaysOnChannelCount = "always_on_channel_count"
            case zeroGammaChannelCount = "zero_gamma_channel_count"
            case nonFiniteChannelCount = "non_finite_channel_count"
            case minBetaOverAbsGamma = "min_beta_over_abs_gamma"
            case minBetaOverAbsGammaChannel = "min_beta_over_abs_gamma_channel"
            case maxBetaOverAbsGamma = "max_beta_over_abs_gamma"
            case maxBetaOverAbsGammaChannel = "max_beta_over_abs_gamma_channel"
            case runningVarianceMax = "running_variance_max"
            case runningVarianceMaxChannel = "running_variance_max_channel"
            case runningVarianceMedian = "running_variance_median"
            case runningVarianceMaxOverMedian = "running_variance_max_over_median"
            case nonFiniteRunningVarianceCount = "non_finite_running_variance_count"
            case runningVarianceOutlierCount = "running_variance_outlier_count"
            case parkedChannelCount = "parked_channel_count"
            case parkedMostlyOffChannelCount = "parked_mostly_off_channel_count"
            case minPassThrough = "min_pass_through"
            case medianPassThrough = "median_pass_through"
        }
    }

    struct HiddenUnitVelocityHealth: Codable, Sendable, Equatable {
        /// The layer's weight tensor (plan name).
        let layer: String
        let blockIndex: Int?
        let activation: ActivationFunction
        let inputCount: Int
        let unitCount: Int
        /// Units whose every weight-velocity entry is exactly zero.
        let zeroVelocityUnitCount: Int
        /// The first `LayerHealth.zeroVelocityUnitIndexReportCount` of them.
        let zeroVelocityUnits: [Int]
        /// Nonzero units below the low-velocity threshold.
        let lowVelocityUnitCount: Int
        let nonFiniteUnitCount: Int
        /// Median weight-velocity column norm over finite units; nil when
        /// every unit is non-finite.
        let medianUnitVelocityNorm: Double?
        /// The `LayerHealth.lowVelocityReferencePercentile` unit norm the
        /// low-velocity threshold is a fraction of; nil when every unit is
        /// non-finite.
        let referenceUnitVelocityNorm: Double?
        let lowVelocityThreshold: Double?

        enum CodingKeys: String, CodingKey {
            case layer
            case blockIndex = "block_index"
            case activation
            case inputCount = "input_count"
            case unitCount = "unit_count"
            case zeroVelocityUnitCount = "zero_velocity_unit_count"
            case zeroVelocityUnits = "zero_velocity_units"
            case lowVelocityUnitCount = "low_velocity_unit_count"
            case nonFiniteUnitCount = "non_finite_unit_count"
            case medianUnitVelocityNorm = "median_unit_velocity_norm"
            case referenceUnitVelocityNorm = "reference_unit_velocity_norm"
            case lowVelocityThreshold = "low_velocity_threshold"
        }
    }

    struct ReZeroHealth: Codable, Sendable, Equatable {
        let blockIndex: Int
        /// The stored α; nil when non-finite (as are the derived values).
        let alpha: Double?
        let cap: Double
        /// `cap · tanh(α / cap)` — the scale the forward applies.
        let effectiveAlpha: Double?
        /// `tanh(α / cap)` = effective α as a signed fraction of the cap.
        let fractionOfCap: Double?
        let saturated: Bool?

        enum CodingKeys: String, CodingKey {
            case blockIndex = "block_index"
            case alpha
            case cap
            case effectiveAlpha = "effective_alpha"
            case fractionOfCap = "fraction_of_cap"
            case saturated
        }
    }

    struct TensorMagnitude: Codable, Sendable, Equatable {
        let name: String
        let maxAbs: Double

        enum CodingKeys: String, CodingKey {
            case name
            case maxAbs = "max_abs"
        }
    }

    let scope: Scope
    let batchNormSites: [BatchNormSiteHealth]
    /// nil when velocity was not included (see `velocityNotIncludedReason`).
    let squeezeExcitationFC1: [HiddenUnitVelocityHealth]?
    let valueFC1: HiddenUnitVelocityHealth?
    let velocityNotIncludedReason: String?
    let reZero: [ReZeroHealth]
    let examinedTensorCount: Int
    let examinedValueCount: Int
    let nonFiniteValueCount: Int
    let nonFiniteTensorCount: Int
    /// The first `LayerHealth.nonFiniteTensorNameReportCount` tensors with
    /// a non-finite value.
    let nonFiniteTensorNames: [String]
    /// The tensors with the largest finite |value|, largest first; nil for
    /// `.batchNormStateOnly`.
    let largestMagnitudeTensors: [TensorMagnitude]?
    /// Channels at or above `LayerHealth.runningVarianceOutlierRatio` times
    /// their site's median running variance, over every BN site: the sum of
    /// the sites' counts (`rvOver10xMedian=`). Stored so results.json's
    /// `layer_health` records carry it; always derived from
    /// `batchNormSites` by the initializer, never passed in.
    let runningVarianceOutlierCount: Int

    init(
        scope: Scope,
        batchNormSites: [BatchNormSiteHealth],
        squeezeExcitationFC1: [HiddenUnitVelocityHealth]?,
        valueFC1: HiddenUnitVelocityHealth?,
        velocityNotIncludedReason: String?,
        reZero: [ReZeroHealth],
        examinedTensorCount: Int,
        examinedValueCount: Int,
        nonFiniteValueCount: Int,
        nonFiniteTensorCount: Int,
        nonFiniteTensorNames: [String],
        largestMagnitudeTensors: [TensorMagnitude]?
    ) {
        self.scope = scope
        self.batchNormSites = batchNormSites
        self.squeezeExcitationFC1 = squeezeExcitationFC1
        self.valueFC1 = valueFC1
        self.velocityNotIncludedReason = velocityNotIncludedReason
        self.reZero = reZero
        self.examinedTensorCount = examinedTensorCount
        self.examinedValueCount = examinedValueCount
        self.nonFiniteValueCount = nonFiniteValueCount
        self.nonFiniteTensorCount = nonFiniteTensorCount
        self.nonFiniteTensorNames = nonFiniteTensorNames
        self.largestMagnitudeTensors = largestMagnitudeTensors
        self.runningVarianceOutlierCount = batchNormSites.reduce(0) { $0 + $1.runningVarianceOutlierCount }
    }

    enum CodingKeys: String, CodingKey {
        case scope
        case batchNormSites = "batch_norm_sites"
        case squeezeExcitationFC1 = "squeeze_excitation_fc1"
        case valueFC1 = "value_fc1"
        case velocityNotIncludedReason = "velocity_not_included_reason"
        case reZero = "rezero"
        case examinedTensorCount = "examined_tensor_count"
        case examinedValueCount = "examined_value_count"
        case nonFiniteValueCount = "non_finite_value_count"
        case nonFiniteTensorCount = "non_finite_tensor_count"
        case nonFiniteTensorNames = "non_finite_tensor_names"
        case largestMagnitudeTensors = "largest_magnitude_tensors"
        case runningVarianceOutlierCount = "running_variance_outlier_count"
    }

    // MARK: Rollups (derived, never stored)

    /// Sites the dead / mostly-off / always-on classification applies to.
    var classifiedSites: [BatchNormSiteHealth] {
        batchNormSites.filter { $0.classification == .classified }
    }
    var classifiedChannelCount: Int { classifiedSites.reduce(0) { $0 + $1.channelCount } }
    var deadChannelCount: Int { classifiedSites.reduce(0) { $0 + ($1.deadChannelCount ?? 0) } }
    var mostlyOffChannelCount: Int { classifiedSites.reduce(0) { $0 + ($1.mostlyOffChannelCount ?? 0) } }
    var alwaysOnChannelCount: Int { classifiedSites.reduce(0) { $0 + ($1.alwaysOnChannelCount ?? 0) } }

    /// The classified site with the most dead + mostly-off + always-on
    /// channels (earliest wins a tie); nil when every classified site is
    /// clean or there is none.
    var worstClassifiedSite: BatchNormSiteHealth? {
        var worst: BatchNormSiteHealth?
        for site in classifiedSites {
            guard let count = site.unhealthyChannelCount, count > 0 else { continue }
            if worst.flatMap(\.unhealthyChannelCount).map({ count > $0 }) ?? true {
                worst = site
            }
        }
        return worst
    }

    /// Sites with an activation-aware parked count (every site an activation
    /// consumes, whatever the function).
    var passThroughSites: [BatchNormSiteHealth] {
        batchNormSites.filter { $0.parkedChannelCount != nil }
    }
    var passThroughChannelCount: Int { passThroughSites.reduce(0) { $0 + $1.channelCount } }
    var parkedChannelCount: Int { passThroughSites.reduce(0) { $0 + ($1.parkedChannelCount ?? 0) } }
    var parkedMostlyOffChannelCount: Int {
        passThroughSites.reduce(0) { $0 + ($1.parkedMostlyOffChannelCount ?? 0) }
    }
    /// Every site with at least one parked channel, in graph order.
    var sitesWithParkedChannels: [BatchNormSiteHealth] {
        passThroughSites.filter { ($0.parkedChannelCount ?? 0) > 0 }
    }

    /// Largest β/|γ| over classified sites.
    var maxBetaOverAbsGammaSite: BatchNormSiteHealth? {
        classifiedSites
            .filter { $0.maxBetaOverAbsGamma != nil }
            .max { ($0.maxBetaOverAbsGamma ?? 0) < ($1.maxBetaOverAbsGamma ?? 0) }
    }

    /// Smallest β/|γ| over classified sites.
    var minBetaOverAbsGammaSite: BatchNormSiteHealth? {
        classifiedSites
            .filter { $0.minBetaOverAbsGamma != nil }
            .min { ($0.minBetaOverAbsGamma ?? 0) < ($1.minBetaOverAbsGamma ?? 0) }
    }

    /// Largest running-variance max/median over every BN site.
    var worstRunningVarianceSite: BatchNormSiteHealth? {
        batchNormSites
            .filter { $0.runningVarianceMaxOverMedian != nil }
            .max { ($0.runningVarianceMaxOverMedian ?? 0) < ($1.runningVarianceMaxOverMedian ?? 0) }
    }

    /// The ReZero block with the largest |fraction of cap|.
    var mostSaturatedReZero: ReZeroHealth? {
        reZero
            .filter { $0.fractionOfCap != nil }
            .max { abs($0.fractionOfCap ?? 0) < abs($1.fractionOfCap ?? 0) }
    }
    var saturatedReZeroCount: Int { reZero.filter { $0.saturated == true }.count }
}

// MARK: - Running-variance profile

/// Every BN site's per-channel running-variance ratios
/// (`LayerHealth.runningVarianceRatios`) from one live read: the input of
/// `bn_running_variance_jump`, which compares each channel with its own
/// earlier reads. Not `Codable` on purpose (plan BVJ-13): it is a vector per
/// read, kept in memory for one lookback and never written to results.json;
/// only the per-site and total outlier counts are recorded.
///
/// Ratios are `Double`, the type every threshold is judged in, so the
/// profile's outlier count is the summary's to the last channel (a `Float`
/// copy could round a ratio just under 10 up to 10).
struct BatchNormRunningVarianceProfile: Sendable, Equatable {
    struct Site: Sendable, Equatable {
        let site: String
        let channelCount: Int
        /// nil when the site's median running variance is not positive; an
        /// element is nil for a non-finite variance.
        let ratios: [Double?]?
    }

    /// In `LayerHealth.batchNormSites(for:)` order.
    let sites: [Site]

    /// Channels at or above `LayerHealth.runningVarianceOutlierRatio` over
    /// every site; equal to the summary's `runningVarianceOutlierCount`.
    var outlierCount: Int {
        sites.reduce(0) { $0 + LayerHealth.runningVarianceOutlierCount($1.ratios) }
    }

    /// Whether `other` has the same sites, in the same order, with the same
    /// channel counts: what one monitor's reads must share for a channel to be
    /// compared with its own earlier values.
    func hasSameLayout(as other: BatchNormRunningVarianceProfile) -> Bool {
        sites.count == other.sites.count
            && zip(sites, other.sites).allSatisfy { $0.site == $1.site && $0.channelCount == $1.channelCount }
    }
}

// MARK: - Rendering

extension LayerHealthSummary {

    /// The compact one-line rendering (no tag): `scope`, `reluSites`
    /// (classified / all BN sites), `ch`, `dead`, `off`, `alwaysOn`, `worst`
    /// (the classified site with the most of those), `maxBetaOverGamma` /
    /// `minBetaOverGamma` (`value@site[channel]`), `rvMaxOverMedian`,
    /// `rezeroCapFrac` + `saturated`, `nonFinite`; with velocity also
    /// `seZeroVel`, `seLowVel`, `worstSE`, `valueFC1ZeroVel`; for
    /// `.allTensors` also `maxAbs` (`value@tensor`).
    func compactLine() -> String {
        var fields: [String] = ["scope=\(scope.rawValue)"]
        let classified = classifiedSites
        fields.append("reluSites=\(classified.count)/\(batchNormSites.count)")
        if classified.isEmpty {
            fields.append("dead=n/a off=n/a alwaysOn=n/a (no relu/leaky_relu BN sites)")
        } else {
            fields.append("ch=\(classifiedChannelCount)")
            fields.append("dead=\(deadChannelCount)")
            fields.append("off=\(mostlyOffChannelCount)")
            fields.append("alwaysOn=\(alwaysOnChannelCount)")
            if let worst = worstClassifiedSite {
                fields.append("worst=\(worst.site)(dead \(worst.deadChannelCount ?? 0) off \(worst.mostlyOffChannelCount ?? 0) on \(worst.alwaysOnChannelCount ?? 0))")
            } else {
                fields.append("worst=none")
            }
            if let site = maxBetaOverAbsGammaSite, let value = site.maxBetaOverAbsGamma,
               let channel = site.maxBetaOverAbsGammaChannel {
                fields.append("maxBetaOverGamma=\(Self.signed(value))@\(site.site)[\(channel)]")
            }
            if let site = minBetaOverAbsGammaSite, let value = site.minBetaOverAbsGamma,
               let channel = site.minBetaOverAbsGammaChannel {
                fields.append("minBetaOverGamma=\(Self.signed(value))@\(site.site)[\(channel)]")
            }
        }
        if let site = worstRunningVarianceSite, let ratio = site.runningVarianceMaxOverMedian,
           let channel = site.runningVarianceMaxChannel {
            fields.append("rvMaxOverMedian=\(String(format: "%.1f", ratio))@\(site.site)[\(channel)]")
        } else {
            fields.append("rvMaxOverMedian=n/a")
        }
        // Every BN site's channels at ≥ 10× their site median: the count the
        // offline replay reads for `bn_running_variance_jump`'s outlier arm.
        fields.append("rvOver10xMedian=\(runningVarianceOutlierCount)")
        if reZero.isEmpty {
            fields.append("rezero=none")
        } else if let most = mostSaturatedReZero, let fraction = most.fractionOfCap {
            fields.append("rezeroCapFrac=\(String(format: "%.3f", abs(fraction)))@blocks.\(most.blockIndex)")
            fields.append("saturated=\(saturatedReZeroCount)/\(reZero.count)")
        } else {
            fields.append("rezeroCapFrac=n/a")
        }
        fields.append("nonFinite=\(nonFiniteValueCount)")
        fields.append(contentsOf: parkedFields())
        if let se = squeezeExcitationFC1 {
            if se.isEmpty {
                fields.append("seZeroVel=none")
            } else {
                let zero = se.reduce(0) { $0 + $1.zeroVelocityUnitCount }
                let low = se.reduce(0) { $0 + $1.lowVelocityUnitCount }
                let units = se.reduce(0) { $0 + $1.unitCount }
                fields.append("seZeroVel=\(zero)/\(units)")
                fields.append("seLowVel=\(low)")
                if let worst = se.max(by: { $0.zeroVelocityUnitCount < $1.zeroVelocityUnitCount }),
                   worst.zeroVelocityUnitCount > 0, let block = worst.blockIndex {
                    fields.append("worstSE=blocks.\(block)(\(worst.zeroVelocityUnitCount)/\(worst.unitCount))")
                }
            }
        }
        if let value = valueFC1 {
            fields.append("valueFC1ZeroVel=\(value.zeroVelocityUnitCount)/\(value.unitCount)")
        }
        if squeezeExcitationFC1 == nil, valueFC1 == nil, scope == .allTensors {
            fields.append("velocity=n/a")
        }
        if let largest = largestMagnitudeTensors?.first {
            fields.append("maxAbs=\(Self.general(largest.maxAbs))@\(largest.name)")
        }
        return fields.joined(separator: " ")
    }

    /// The activation-aware fields of the compact line, after `nonFinite=`:
    /// `parkedSites` (sites with a pass-through model / all BN sites),
    /// `parkedCh`, `parked`, `parkedOff`, and `parkedBy` naming every site
    /// with a parked channel as `site:parked/channels` (`none` when there is
    /// none). `parked=n/a` alone when no BN site feeds an activation. The
    /// existing relu / leaky_relu fields (`dead`, `off`, …) keep their
    /// meaning; for those sites parked equals dead.
    func parkedFields() -> [String] {
        let sites = passThroughSites
        guard !sites.isEmpty else { return ["parked=n/a"] }
        let affected = sitesWithParkedChannels
        let by = affected.isEmpty
            ? "none"
            : affected.map { "\($0.site):\($0.parkedChannelCount ?? 0)/\($0.channelCount)" }.joined(separator: ",")
        return [
            "parkedSites=\(sites.count)/\(batchNormSites.count)",
            "parkedCh=\(passThroughChannelCount)",
            "parked=\(parkedChannelCount)",
            "parkedOff=\(parkedMostlyOffChannelCount)",
            "parkedBy=\(by)",
        ]
    }

    /// The detailed multi-line rendering (no tag, no headline): a BN site
    /// table, the velocity checks, ReZero, the NaN sweep and the largest
    /// |value| tensors.
    func detailedLines() -> [String] {
        var lines: [String] = []
        let deadThreshold = Self.signed(LayerHealth.deadBetaOverAbsGamma)
        let mostlyOffThreshold = Self.signed(LayerHealth.mostlyOffBetaOverAbsGamma)
        let alwaysOnThreshold = Self.signed(LayerHealth.alwaysOnBetaOverAbsGamma)
        lines.append("batch-norm sites — β/|γ|: dead < \(deadThreshold), mostly off < \(mostlyOffThreshold), always on > \(alwaysOnThreshold); classified for relu/leaky_relu only")
        let nameWidth = max(4, batchNormSites.map(\.site.count).max() ?? 0)
        lines.append("  \(Self.batchNormHeader(nameWidth: nameWidth))")
        for site in batchNormSites {
            lines.append("  \(Self.batchNormRow(site, nameWidth: nameWidth))")
        }

        let passThrough = passThroughSites
        if !passThrough.isEmpty {
            let parked = String(format: "%.5f", BatchNormPassThrough.parkedBelow)
            let mostlyOff = String(format: "%.5f", BatchNormPassThrough.mostlyOffBelow)
            lines.append("parked channels — every activation: pass-through P = E|f'(γz+β)|, z ~ N(0,1); parked when P above its floor < \(parked) of the range (Φ(-3)), mostly off < \(mostlyOff) (Φ(-2)); equals dead / off for relu/leaky_relu")
            lines.append("  \(Self.passThroughHeader(nameWidth: nameWidth))")
            for site in passThrough {
                lines.append("  \(Self.passThroughRow(site, nameWidth: nameWidth))")
            }
        }

        if let reason = velocityNotIncludedReason {
            lines.append("velocity checks: not included (\(reason))")
        } else {
            let fraction = Int((LayerHealth.lowVelocityFractionOfReferenceUnitNorm * 100).rounded())
            let percentile = Int(LayerHealth.lowVelocityReferencePercentile.rounded())
            lines.append("FC hidden-unit velocity — zero: every weight-velocity entry exactly 0; low: nonzero but < \(fraction)% of the layer's p\(percentile) unit norm")
            for layer in (squeezeExcitationFC1 ?? []) + [valueFC1].compactMap({ $0 }) {
                lines.append("  \(Self.velocityRow(layer))")
            }
            if squeezeExcitationFC1?.isEmpty == true {
                lines.append("  (no SE blocks)")
            }
        }

        if reZero.isEmpty {
            lines.append("ReZero: none")
        } else {
            lines.append("ReZero — effective α = cap·tanh(α/cap); saturated at |fraction| ≥ \(String(format: "%.2f", LayerHealth.reZeroSaturatedFractionOfCap))")
            for entry in reZero {
                lines.append("  \(Self.reZeroRow(entry))")
            }
        }

        var nonFiniteLine = "non-finite: \(nonFiniteValueCount) values in \(nonFiniteTensorCount) of \(examinedTensorCount) tensors (\(examinedValueCount) values examined)"
        if !nonFiniteTensorNames.isEmpty {
            nonFiniteLine += "; first: \(nonFiniteTensorNames.joined(separator: ", "))"
        }
        lines.append(nonFiniteLine)

        if let largest = largestMagnitudeTensors, !largest.isEmpty {
            let list = largest.map { "\($0.name) \(Self.general($0.maxAbs))" }.joined(separator: ", ")
            lines.append("largest |value|: \(list)")
        }
        return lines
    }

    /// Column widths of the BN site table, shared by the header and every
    /// row so the columns stay aligned.
    private enum BatchNormColumn {
        static let activation = 10
        static let count = 6
        static let extreme = 17
        static let varianceRatio = 9
        /// The whole `rv max/median [ch]` cell (ratio and channel), so the
        /// `rv≥10x` column after it stays aligned.
        static let varianceRatioCell = 18
        static let passThrough = 10
    }

    private static func batchNormHeader(nameWidth: Int) -> String {
        let counts = ["ch", "dead", "off", "on", "zeroγ", "nonfin"]
            .map { leftPad($0, BatchNormColumn.count) }
            .joined(separator: " ")
        let extremes = rightPad("min β/|γ| [ch]", BatchNormColumn.extreme) + "  " + rightPad("max β/|γ| [ch]", BatchNormColumn.extreme)
        let variance = rightPad("rv max/median [ch]", BatchNormColumn.varianceRatioCell)
        return "\(rightPad("site", nameWidth))  \(rightPad("act", BatchNormColumn.activation)) \(counts)  \(extremes)  \(variance)  \(leftPad("rv≥10x", BatchNormColumn.count))"
    }

    private static func batchNormRow(_ site: BatchNormSiteHealth, nameWidth: Int) -> String {
        let countValues: [Int?] = [
            site.channelCount, site.deadChannelCount, site.mostlyOffChannelCount,
            site.alwaysOnChannelCount, site.zeroGammaChannelCount, site.nonFiniteChannelCount,
        ]
        let counts = countValues
            .map { leftPad($0.map(String.init) ?? "n/a", BatchNormColumn.count) }
            .joined(separator: " ")
        let extremeMin = rightPad(extreme(site.minBetaOverAbsGamma, site.minBetaOverAbsGammaChannel), BatchNormColumn.extreme)
        let extremeMax = rightPad(extreme(site.maxBetaOverAbsGamma, site.maxBetaOverAbsGammaChannel), BatchNormColumn.extreme)
        let varianceRatio: String
        if let ratio = site.runningVarianceMaxOverMedian, let channel = site.runningVarianceMaxChannel {
            varianceRatio = "\(leftPad(String(format: "%.1f", ratio), BatchNormColumn.varianceRatio)) [\(channel)]"
        } else {
            varianceRatio = leftPad("n/a", BatchNormColumn.varianceRatio)
        }
        let activation = rightPad(site.activation?.rawValue ?? "-", BatchNormColumn.activation)
        let outliers = leftPad(String(site.runningVarianceOutlierCount), BatchNormColumn.count)
        var row = "\(rightPad(site.site, nameWidth))  \(activation) \(counts)  \(extremeMin)  \(extremeMax)  \(rightPad(varianceRatio, BatchNormColumn.varianceRatioCell))  \(outliers)"
        if site.nonFiniteRunningVarianceCount > 0 {
            row += "  (\(site.nonFiniteRunningVarianceCount) non-finite running var)"
        }
        return row
    }

    private static func passThroughHeader(nameWidth: Int) -> String {
        let counts = ["ch", "parked", "off"].map { leftPad($0, BatchNormColumn.count) }.joined(separator: " ")
        let passes = ["min P", "median P"].map { leftPad($0, BatchNormColumn.passThrough) }.joined(separator: " ")
        return "\(rightPad("site", nameWidth))  \(rightPad("act", BatchNormColumn.activation)) \(counts)  \(passes)"
    }

    private static func passThroughRow(_ site: BatchNormSiteHealth, nameWidth: Int) -> String {
        let countValues: [Int?] = [site.channelCount, site.parkedChannelCount, site.parkedMostlyOffChannelCount]
        let counts = countValues
            .map { leftPad($0.map(String.init) ?? "n/a", BatchNormColumn.count) }
            .joined(separator: " ")
        let passes = [site.minPassThrough, site.medianPassThrough]
            .map { leftPad($0.map { String(format: "%.6f", $0) } ?? "n/a", BatchNormColumn.passThrough) }
            .joined(separator: " ")
        let activation = rightPad(site.activation?.rawValue ?? "-", BatchNormColumn.activation)
        return "\(rightPad(site.site, nameWidth))  \(activation) \(counts)  \(passes)"
    }

    private static func extreme(_ value: Double?, _ channel: Int?) -> String {
        guard let value, let channel else { return "n/a" }
        return "\(String(format: "%+8.2f", value)) [\(channel)]"
    }

    private static func velocityRow(_ layer: HiddenUnitVelocityHealth) -> String {
        var row = "\(layer.layer)  \(layer.activation.rawValue)  units \(layer.unitCount)  zero \(layer.zeroVelocityUnitCount)"
        if !layer.zeroVelocityUnits.isEmpty {
            let shown = layer.zeroVelocityUnits.map(String.init).joined(separator: ",")
            let more = layer.zeroVelocityUnitCount > layer.zeroVelocityUnits.count ? ",…" : ""
            row += " [\(shown)\(more)]"
        }
        row += "  low \(layer.lowVelocityUnitCount)"
        if layer.nonFiniteUnitCount > 0 {
            row += "  non-finite \(layer.nonFiniteUnitCount)"
        }
        if let median = layer.medianUnitVelocityNorm {
            row += "  median unit norm \(general(median))"
        }
        return row
    }

    private static func reZeroRow(_ entry: ReZeroHealth) -> String {
        let block = "blocks.\(entry.blockIndex)"
        guard let alpha = entry.alpha, let effective = entry.effectiveAlpha, let fraction = entry.fractionOfCap else {
            return "\(block)  α non-finite  cap \(String(format: "%.4f", entry.cap))"
        }
        let saturated = entry.saturated == true ? "  SATURATED" : ""
        return "\(block)  α \(String(format: "%+.4f", alpha))  cap \(String(format: "%.4f", entry.cap))  effective \(String(format: "%+.4f", effective))  = \(String(format: "%+.3f", fraction)) of cap\(saturated)"
    }

    static func signed(_ value: Double) -> String { String(format: "%+.2f", value) }

    static func general(_ value: Double) -> String {
        let magnitude = abs(value)
        if magnitude != 0, magnitude >= 1e4 || magnitude < 1e-3 {
            return String(format: "%.3e", value)
        }
        return String(format: "%.4g", value)
    }

    private static func leftPad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : String(repeating: " ", count: width - text.count) + text
    }

    private static func rightPad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }
}

// MARK: - Errors

enum LayerHealthError: LocalizedError, Equatable {
    case missingTensor(String)
    case unknownTensor(String)
    case tensorSizeMismatch(name: String, expected: Int, got: Int)
    case tensorCountMismatch(what: String, expected: Int, got: Int)

    var errorDescription: String? {
        switch self {
        case .missingTensor(let name):
            return "layer health: tensor \(name) is missing"
        case .unknownTensor(let name):
            return "layer health: tensor \(name) is not in the architecture's weight plan"
        case .tensorSizeMismatch(let name, let expected, let got):
            return "layer health: tensor \(name) has \(got) values, expected \(expected)"
        case .tensorCountMismatch(let what, let expected, let got):
            return "layer health: \(got) \(what), expected \(expected)"
        }
    }
}
