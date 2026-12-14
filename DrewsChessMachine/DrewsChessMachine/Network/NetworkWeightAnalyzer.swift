import Foundation

// MARK: - Whole-Network Weight Analyzer
//
// Snapshot-time diagnostic for the entire network's weight tensors.
// Answers: "is everything doing work, is any layer collapsed, is the
// stem looking at the planes it should be, is the policy head's
// output capacity spread across the 76 channels or concentrated in a
// few, are BN channels alive, are SE modules doing real attention?"
//
// Per-variable stats: count, L1/L2 norm, mean|w|, min/max, mean,
// stdev, p10/p50/p90 percentiles, the tensor's initial L2 norm and the
// ratio to it, and drift from init where the initial values are known
// exactly. BN running statistics get init figures only when the model
// records how its build started them (lineage schema 8,
// `AnalysisInitReference.RunningStatistics`).
//
// Every "init" figure comes from the snapshot's init reference
// (`AnalysisInitReference`): the architecture built by the network builder
// itself, under the model's own init seed when it is recorded. So a model
// built with another final init, draw prior, branch or skip init, or SE bias
// init is compared with its own starting point, and no init rule is copied
// here. A figure that includes a same-distribution draw rather than the
// model's own initial values is flagged (`initExact` false; "~" in the text
// summary).
//
// Per-section aggregates: stem / tower blocks / policy / value
// each get totalElementCount (every element, BN running statistics
// included), and totalL2Norm and totalInitL2Norm over their trainable
// tensors only (BN running statistics, which are not weights, are reported
// apart as runningStatsL2Norm), and totalL2RatioToInit. Lets you
// eyeball "block 5 is unusually quiet compared to its neighbors" at a
// glance.
//
// Per-conv per-output-channel L2 for every conv weight tensor, each
// channel against its own initial L2. Surfaces dead output channels
// mid-tower.
//
// Per-BN dead-channel summary for every BN layer with >1 channel.
// Counts channels with |gamma| < threshold (channels effectively
// zeroed out by BN, since output ≈ beta when gamma ≈ 0).
//
// Per-SE-module baseline attention gate distribution. The scale-and-bias
// SE module's bias-only gate is `sigmoid(gammas_bias)` — the gammas
// (scale) half of the 2·channels-wide FC2 bias, a 128-element vector in
// [0, 1]. Distribution + counts of channels suppressed (<0.1) /
// pass-through (>0.9) tell whether SE is doing real attention vs.
// degenerate. (The betas bias half is a linear offset, not a gate.)
//
// Pure analysis over an `AnalyzedNetworkSnapshot` (one export, shared with
// the other analyses of the same request) + CPU stat-crunching; works for
// the champion and the trainer alike.

enum NetworkWeightAnalyzer {

    // MARK: - Section + fanIn helpers


    /// Thresholds for SE baseline-gate channel classification.
    /// A channel whose `sigmoid(SE_FC2_bias[c])` is below
    /// `seSuppressedGateThreshold` is approximately zeroed at the
    /// network's "no-input" baseline. Above `sePassThroughGateThreshold`,
    /// it's essentially un-attenuated. Between → SE is contributing
    /// real attention to that channel.
    static let seSuppressedGateThreshold: Double = 0.1
    static let sePassThroughGateThreshold: Double = 0.9

    /// Underused / overused thresholds for per-output-channel ratios
    /// inside conv-detail summaries. A channel with `currentL2 /
    /// initL2 < 0.25` is "weak" — gradients haven't been pushing on
    /// it. `< 0.05` is "dead." `> 2.0` is "overactive."
    static let convDeadRatio: Double = 0.05
    static let convWeakRatio: Double = 0.25

    // MARK: - Result struct

    struct Result: Codable, Sendable {

        struct WeightStats: Codable, Sendable {
            let name: String
            let elementCount: Int
            let l1Norm: Double
            let l2Norm: Double
            let meanAbs: Double
            let min: Double
            let max: Double
            let mean: Double
            let stdev: Double
            let percentiles: [Double]
            /// A BN running statistic, which has init figures only when the
            /// model records how its build started them
            /// (`AnalysisInitReference.RunningStatistics`).
            let isRunningStatistic: Bool
            /// The tensor's L2 norm at init, from the init reference: exact
            /// when `initExact`, else a draw of the same distribution (or, for
            /// a calibrated running statistic, a replay of the calibration);
            /// nil for a BN running statistic whose start is not known.
            let initL2Norm: Double?
            /// `l2Norm / initL2Norm`; nil when the tensor started at zero or
            /// has no init figure.
            let l2NormRatioToInit: Double?
            /// Whether the initial values are known exactly (the model's own
            /// init seed in its recorded precision, or a tensor the build does
            /// not draw from the seed and no rounding changes; a running
            /// statistic started at mean 0 / variance 1); false for a running
            /// statistic whose start is calibrated or unknown.
            let initExact: Bool
            /// L2 norm of `current - initial` when `initExact`; nil
            /// otherwise. Directly answers "has this parameter moved from
            /// where the architecture put it?".
            let driftFromInit: Double?
        }

        struct SectionSummary: Codable, Sendable {
            let sectionName: String
            /// Every element of the section, BN running statistics included
            /// (the project's `parameterCount` counts them too).
            let totalElementCount: Int
            /// Over the section's trainable tensors only.
            let totalL2Norm: Double
            /// Over the section's BN running statistics, which are not
            /// weights; nil for a section with none.
            let runningStatsL2Norm: Double?
            /// The trainable tensors' L2 norm at init (init reference).
            let totalInitL2Norm: Double
            /// `totalL2Norm / totalInitL2Norm`; nil when everything started
            /// at zero.
            let totalL2RatioToInit: Double?
            /// Whether every trainable's initial values are known exactly;
            /// false means `totalInitL2Norm` and its ratio include
            /// same-distribution draws.
            let initExact: Bool
            let variables: [WeightStats]
        }

        struct StemInputChannelDetail: Codable, Sendable {
            let perInputChannelL2: [Double]
            let planeLabels: [String]
            /// Each plane's support (`InputEncoding.planeSupport`): a
            /// never-firing plane's ratio to init says nothing about use.
            let planeSupport: [InputEncoding.PlaneSupport]
            /// Each input plane's L2 at init (init reference).
            let initPerInputChannelL2: [Double]
            /// Whether `initPerInputChannelL2` is the model's own start (else
            /// a draw of the same distribution).
            let initExact: Bool
        }

        /// Per-output-channel L2 norm for one conv weight tensor.
        /// Computed for every conv variable in the network so dead
        /// output channels can be spotted regardless of which layer
        /// they're in.
        struct ConvOutputChannelDetail: Codable, Sendable {
            let variableName: String
            /// Length = outC. Indexed by output channel.
            let perOutputChannelL2: [Double]
            /// Each output channel's L2 at init (init reference): about √2
            /// for a He-normal conv, 0 for a zero-initialized head, 1 or 0
            /// per channel for an identity-like skip projection.
            let initPerOutputChannelL2: [Double]
            /// Whether `initPerOutputChannelL2` is the model's own start
            /// (else a draw of the same distribution).
            let initExact: Bool
        }

        /// Dead-channel summary for one BN layer. Genuinely single-channel
        /// BN layers are skipped (a one-element "distribution" has no
        /// shape); every multi-channel BN — including the widened
        /// `value_bn` — is summarized.
        /// One BatchNorm site (`LayerHealth.batchNormSites`), with the
        /// layer-health classification the training alarms use: by the
        /// activation that consumes the BN output (β/|γ| for relu /
        /// leaky_relu, pass-through for every activation), so a BN feeding no
        /// activation — a post-activation block's bn2, which
        /// `zero_last_bn_gamma` starts at γ = 0 — is never called dead.
        struct BNLayerDetail: Codable, Sendable {
            /// The site's plan module path, e.g. `blocks.2.bn1`.
            let layerName: String
            let gammaVariableName: String
            let betaVariableName: String
            let channelCount: Int
            /// The activation consuming the output; nil when none does.
            let activation: ActivationFunction?
            let classification: LayerHealthSummary.ActivationClassification
            /// β/|γ| counts; nil when `classification` is not classified.
            let deadChannelCount: Int?
            let mostlyOffChannelCount: Int?
            let alwaysOnChannelCount: Int?
            /// Activation-aware counts; nil when no activation consumes the output.
            let parkedChannelCount: Int?
            let parkedMostlyOffChannelCount: Int?
            let zeroGammaChannelCount: Int
            /// Percentiles of `|gamma|` across the layer's channels.
            let gammaPercentilesAbs: [Double]
            /// Percentiles of raw `beta` values across the layer's
            /// channels. Useful for spotting BN layers whose beta has
            /// drifted significantly.
            let betaPercentiles: [Double]
        }

        /// SE baseline-attention gate distribution for one residual
        /// block. The gate at "zero input" is `sigmoid(gammas_bias)` —
        /// the scale half of the scale-and-bias FC2 bias — a
        /// 128-element vector in `[0, 1]`. This struct summarizes
        /// its distribution.
        struct SEAttentionDetail: Codable, Sendable {
            let blockName: String
            let seBiasVariableName: String
            /// The block's SE style, which decides which FC2 bias entries
            /// feed the sigmoid gate.
            let seStyle: SEStyle
            let channelCount: Int
            let baselineGateMin: Double
            let baselineGateMean: Double
            let baselineGateMax: Double
            let baselineGatePercentiles: [Double]
            /// Channels whose baseline gate is below
            /// `seSuppressedGateThreshold` — essentially silenced at
            /// the network's "no-input" baseline.
            let channelsSuppressedCount: Int
            let suppressedThreshold: Double
            /// Channels whose baseline gate is above
            /// `sePassThroughGateThreshold` — essentially un-attenuated.
            let channelsPassThroughCount: Int
            let passThroughThreshold: Double
        }

        let producedAtISO8601: String
        let modelLabel: String

        /// Whose weights these are and from when (`analyzedWeights`), plus
        /// the session's context. Stamped on by `SessionController` at
        /// export time; nil (key omitted) for analyzer-only callers.
        var exportMetadata: AnalysisExportMetadata? = nil
        /// Every element, BN running statistics included (the project's
        /// `parameterCount` definition).
        let totalParamCount: Int
        let sections: [SectionSummary]
        let stemInputChannelDetail: StemInputChannelDetail?
        /// Per-output-channel L2 detail for every conv weight tensor
        /// in the network (stem, block_X_conv1, block_X_conv2,
        /// policy_pre_conv, policy_conv, value_conv). Ordered as they
        /// appear in graph build order.
        let convOutputChannelDetails: [ConvOutputChannelDetail]
        /// One entry per multi-channel normalization layer with a γ/β pair
        /// (every `*_gamma` variable): the BN layers and the residual
        /// LayerNorms (`res_ln`). Only genuinely single-channel layers are
        /// excluded.
        let bnLayerDetails: [BNLayerDetail]
        /// The residual LayerNorms (`output_norm: res_ln`): γ/β spread only;
        /// a LayerNorm has no running statistics and no BN classification.
        let layerNormDetails: [LayerNormDetail]

        struct LayerNormDetail: Codable, Sendable {
            /// The plan module path, e.g. `blocks.2.res_ln`.
            let layerName: String
            let gammaVariableName: String
            let betaVariableName: String
            let channelCount: Int
            /// Percentiles of raw γ (it multiplies, so its sign matters).
            let gammaPercentiles: [Double]
            let betaPercentiles: [Double]
        }
        /// One entry per residual block's SE module — `numBlocks`
        /// entries (block_0 .. block_<numBlocks-1>) in build order.
        let seAttentionDetails: [SEAttentionDetail]
        /// One entry per Engram head's table, in build order: row norms and,
        /// where the initial table is known exactly, row drift — the Engram
        /// analyzer's own figures (`EngramTableAnalysis`, `--analyze-engram`),
        /// because a whole-table L2 or drift is dominated by the rows no key
        /// ever reaches.
        let engramTableDetails: [EngramTableDetail]
        /// The `fc_bottleneck` policy head's FC (`[K·64, 4864]`, input-major;
        /// not a convolution, so it has no per-output-channel conv detail):
        /// L2 per pre-conv channel (rows `k·64 ..< (k+1)·64`, the NCHW
        /// flatten) and per policy channel (columns `c·64 ..< (c+1)·64`,
        /// `PolicyEncoding`'s index), each against its own at init. nil for
        /// the other policy styles.
        let policyFCDetail: PolicyFCDetail?

        struct PolicyFCDetail: Codable, Sendable {
            let variableName: String
            let perPreConvChannelL2: [Double]
            let initPerPreConvChannelL2: [Double]
            let perPolicyChannelL2: [Double]
            let initPerPolicyChannelL2: [Double]
            let initExact: Bool
        }

        struct EngramTableDetail: Codable, Sendable {
            let variableName: String
            let branch: String
            let head: Int
            let rows: Int
            let width: Int
            let rowNorms: Distribution
            /// Nil when the initial table is not known exactly.
            let drift: Drift?

            /// `EngramDistribution`'s figures.
            struct Distribution: Codable, Sendable {
                let count: Int
                let nonFinite: Int
                let mean: Double?
                let p10: Double?
                let p50: Double?
                let p90: Double?
                let p99: Double?
                let max: Double?

                init(_ distribution: EngramDistribution) {
                    count = distribution.count
                    nonFinite = distribution.nonFinite
                    mean = distribution.mean
                    p10 = distribution.p10
                    p50 = distribution.p50
                    p90 = distribution.p90
                    p99 = distribution.p99
                    max = distribution.max
                }
            }

            /// `EngramTableAnalysis.Drift`'s figures.
            struct Drift: Codable, Sendable {
                /// Rows bit-identical to their initial values (no update
                /// reached them).
                let neverMovedRows: Int
                let movedNormRows: Int
                /// Over every row.
                let distance: Distribution
                /// Over the rows that moved at all.
                let movedRowsDistance: Distribution
            }
        }
    }

    // MARK: - Entry point

    /// `run(snapshot:modelLabel:)` on a GCD queue: it scans and sorts every
    /// weight, long synchronous work that must not hold a cooperative thread.
    static func runOffPool(snapshot: AnalyzedNetworkSnapshot, modelLabel: String) async throws -> Result {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(with: Swift.Result(catching: { try run(snapshot: snapshot, modelLabel: modelLabel) }))
            }
        }
    }

    /// Run the analyzer on `snapshot`. `modelLabel` is opaque metadata the
    /// caller chooses and is round-tripped into the result header.
    static func run(snapshot: AnalyzedNetworkSnapshot, modelLabel: String) throws -> Result {
        let arch = snapshot.architecture

        // Each variable's plan entry (shape, kind) and section, by position:
        // the snapshot's variables are the graph's trainables then its BN
        // running statistics, the plan's order (`AnalyzedNetworkSnapshot`).
        let plan = try snapshot.matchingWeightTensorPlan()
        let planSections = try arch.weightTensorSections()

        // Pair (name, values, start) in build order for downstream lookups;
        // sections in the order the plan first reaches them (build order).
        var sectionOrder: [WeightTensorSection] = []
        var perSection: [WeightTensorSection: [VariableValues]] = [:]
        var allByName: [String: [Float]] = [:]
        var trainableStartByName: [String: (initial: [Float], exact: Bool)] = [:]
        for (i, name) in snapshot.names.enumerated() {
            let start = try snapshot.start(ofVariableAt: i)
            if case .trainable(let initial, let exact) = start {
                trainableStartByName[name] = (initial, exact)
            }
            let section = planSections[i]
            if perSection[section] == nil { sectionOrder.append(section) }
            perSection[section, default: []].append(
                VariableValues(name: name, values: snapshot.weights[i], start: start))
            allByName[name] = snapshot.weights[i]
        }

        // Per-section summaries.
        var sections: [Result.SectionSummary] = []
        for section in sectionOrder {
            guard let vars = perSection[section] else { continue }
            sections.append(makeSectionSummary(sectionName: section.description, variables: vars))
        }

        // Stem per-input-channel detail.
        let stemInputDetail: Result.StemInputChannelDetail? = {
            guard let values = allByName["stem_conv_weights"],
                  let start = trainableStartByName["stem_conv_weights"] else { return nil }
            return makeStemInputChannelDetail(stemConvValues: values, initialValues: start.initial,
                                              initExact: start.exact, arch: arch)
        }()

        // Per-output-channel L2 for every conv weight tensor — stem,
        // block convs, skip projections, feature skip, policy, value, the
        // Engram value / key projections — with the plan's OIHW shape. Walk
        // in export order so the output list matches graph build order.
        var convDetails: [Result.ConvOutputChannelDetail] = []
        for (i, name) in snapshot.names.enumerated() where plan[i].kind == .conv {
            guard let start = trainableStartByName[name] else { continue }
            let shape = plan[i].shape
            guard shape.count == 4 else {
                throw NetworkWeightAnalyzerError.convShapeNotOIHW(variableName: name, shape: shape)
            }
            if let detail = makeConvOutputChannelDetail(
                variableName: name,
                values: snapshot.weights[i],
                initialValues: start.initial,
                initExact: start.exact,
                outC: shape[0],
                inC: shape[1],
                kH: shape[2],
                kW: shape[3]
            ) {
                convDetails.append(detail)
            }
        }

        // BN sites from the architecture (`LayerHealth.batchNormSites`, in
        // build order) and LayerNorms from the plan; tensors found by their
        // plan names.
        var indexOfPlanName: [String: Int] = [:]
        for (i, spec) in plan.enumerated() { indexOfPlanName[spec.name] = i }
        func variable(_ planName: String) throws -> (name: String, values: [Float]) {
            guard let i = indexOfPlanName[planName] else {
                throw NetworkWeightAnalyzerError.planTensorMissing(planName: planName)
            }
            return (snapshot.names[i], snapshot.weights[i])
        }
        var bnDetails: [Result.BNLayerDetail] = []
        for site in LayerHealth.batchNormSites(for: arch) {
            let gamma = try variable(site.gammaTensorName)
            let beta = try variable(site.betaTensorName)
            let runningVariance = try variable(site.runningVarianceTensorName)
            let health = LayerHealth.batchNormSiteHealth(
                site: site, gamma: gamma.values, beta: beta.values, runningVariance: runningVariance.values)
            bnDetails.append(Result.BNLayerDetail(
                layerName: site.name,
                gammaVariableName: gamma.name,
                betaVariableName: beta.name,
                channelCount: site.channels,
                activation: site.activation,
                classification: health.classification,
                deadChannelCount: health.deadChannelCount,
                mostlyOffChannelCount: health.mostlyOffChannelCount,
                alwaysOnChannelCount: health.alwaysOnChannelCount,
                parkedChannelCount: health.parkedChannelCount,
                parkedMostlyOffChannelCount: health.parkedMostlyOffChannelCount,
                zeroGammaChannelCount: health.zeroGammaChannelCount,
                gammaPercentilesAbs: FloatPercentiles.percentiles(
                    of: gamma.values, percentileLabels.map(Double.init), transform: .absoluteValue),
                betaPercentiles: FloatPercentiles.percentiles(of: beta.values, percentileLabels.map(Double.init))
            ))
        }
        var layerNormDetails: [Result.LayerNormDetail] = []
        for spec in plan where spec.name.hasSuffix(".res_ln.weight") {
            let module = String(spec.name.dropLast(".weight".count))
            let gamma = try variable(spec.name)
            let beta = try variable("\(module).bias")
            layerNormDetails.append(Result.LayerNormDetail(
                layerName: module, gammaVariableName: gamma.name, betaVariableName: beta.name,
                channelCount: gamma.values.count,
                gammaPercentiles: FloatPercentiles.percentiles(of: gamma.values, percentileLabels.map(Double.init)),
                betaPercentiles: FloatPercentiles.percentiles(of: beta.values, percentileLabels.map(Double.init))))
        }

        // SE attention detail — one per block, walking blocks in order
        // (matching ChessNetwork's `for i in 0..<arch.numBlocks`
        // loop). The SE FC2 bias for a block is named "blockN_se_fc2_bias".
        var seDetails: [Result.SEAttentionDetail] = []
        for (blockIndex, block) in arch.expandedBlocks.enumerated() where block.seStyle != .none {
            let seBiasName = "block\(blockIndex)_se_fc2_bias"
            guard let seBiasValues = allByName[seBiasName] else {
                throw NetworkWeightAnalyzerError.missingSEBias(variableName: seBiasName)
            }
            seDetails.append(try makeSEAttentionDetail(
                blockName: "block_\(blockIndex)",
                seBiasVariableName: seBiasName,
                seBiasValues: seBiasValues,
                seStyle: block.seStyle,
                channels: block.channels
            ))
        }

        // Engram tables, by plan kind and section.
        var engramDetails: [Result.EngramTableDetail] = []
        var headOfTable: [String: Int] = [:]
        for branch in arch.engram?.branches ?? [] {
            for head in branch.heads.indices { headOfTable[branch.tableTensorName(head: head)] = head }
        }
        for (i, name) in snapshot.names.enumerated() where plan[i].kind == .embeddingTable {
            guard case .engram(let branch) = planSections[i], let head = headOfTable[plan[i].name],
                  plan[i].shape.count == 2 else {
                throw NetworkWeightAnalyzerError.engramTableNotPlaced(variableName: name)
            }
            let initial: [Float]?
            if case .trainable(let values, true) = try snapshot.start(ofVariableAt: i) { initial = values } else { initial = nil }
            let analysis = EngramTableAnalysis.analyze(
                values: snapshot.weights[i], rows: plan[i].shape[0], width: plan[i].shape[1], initial: initial, topRows: 0)
            engramDetails.append(Result.EngramTableDetail(
                variableName: name, branch: branch, head: head,
                rows: analysis.rows, width: analysis.width,
                rowNorms: .init(analysis.norms),
                drift: analysis.drift.map {
                    .init(neverMovedRows: $0.neverMovedRows, movedNormRows: $0.movedNormRows, distance: .init($0.distance),
                          movedRowsDistance: .init($0.movedRowsDistance))
                }))
        }

        var policyFCDetail: Result.PolicyFCDetail?
        if let i = indexOfPlanName["policy.fc.weight"] {
            let shape = plan[i].shape
            let squares = ChessNetwork.boardSize * ChessNetwork.boardSize
            guard shape.count == 2, shape[0] % squares == 0, shape[1] % squares == 0,
                  case .trainable(let initial, let exact) = try snapshot.start(ofVariableAt: i) else {
                throw NetworkWeightAnalyzerError.planTensorMissing(planName: "policy.fc.weight [K·64, 4864]")
            }
            func blockL2(_ values: [Float], rowGroups: Bool) -> [Double] {
                let rows = shape[0], columns = shape[1]
                var sums = [Double](repeating: 0, count: (rowGroups ? rows : columns) / squares)
                values.withUnsafeBufferPointer { v in
                    for r in 0..<rows {
                        for c in 0..<columns {
                            let x = Double(v[r * columns + c])
                            sums[(rowGroups ? r : c) / squares] += x * x
                        }
                    }
                }
                return sums.map { $0.squareRoot() }
            }
            policyFCDetail = Result.PolicyFCDetail(
                variableName: snapshot.names[i],
                perPreConvChannelL2: blockL2(snapshot.weights[i], rowGroups: true),
                initPerPreConvChannelL2: blockL2(initial, rowGroups: true),
                perPolicyChannelL2: blockL2(snapshot.weights[i], rowGroups: false),
                initPerPolicyChannelL2: blockL2(initial, rowGroups: false),
                initExact: exact)
        }

        let totalParamCount = sections.reduce(0) { $0 + $1.totalElementCount }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        return Result(
            producedAtISO8601: iso.string(from: Date()),
            modelLabel: modelLabel,
            totalParamCount: totalParamCount,
            sections: sections,
            stemInputChannelDetail: stemInputDetail,
            convOutputChannelDetails: convDetails,
            bnLayerDetails: bnDetails,
            layerNormDetails: layerNormDetails,
            seAttentionDetails: seDetails,
            engramTableDetails: engramDetails,
            policyFCDetail: policyFCDetail
        )
    }

    // MARK: - Section assembly

    static let percentileLabels: [Int] = [10, 50, 90]

    /// One variable's current values and where it started.
    private struct VariableValues {
        let name: String
        let values: [Float]
        let start: AnalysisInitReference.Start
    }

    private static func sumOfSquares(_ values: [Float]) -> Double {
        values.reduce(0.0) { $0 + Double($1) * Double($1) }
    }

    private static func makeSectionSummary(
        sectionName: String,
        variables: [VariableValues]
    ) -> Result.SectionSummary {
        var perVarStats: [Result.WeightStats] = []
        perVarStats.reserveCapacity(variables.count)
        var totalElements = 0
        var trainableSumSq: Double = 0
        var trainableInitSumSq: Double = 0
        var runningSumSq: Double = 0
        var anyRunningStatistic = false
        var allTrainablesExact = true

        for variable in variables {
            let stats = makeWeightStats(variable)
            perVarStats.append(stats)
            totalElements += stats.elementCount
            switch variable.start {
            case .runningStatistic:
                // Not a weight: kept out of the section's trainable totals
                // whatever its init figure.
                anyRunningStatistic = true
                runningSumSq += stats.l2Norm * stats.l2Norm
            case .trainable(let initial, let exact):
                trainableSumSq += stats.l2Norm * stats.l2Norm
                trainableInitSumSq += sumOfSquares(initial)
                allTrainablesExact = allTrainablesExact && exact
            }
        }

        let totalL2 = sqrt(trainableSumSq)
        let totalInitL2 = sqrt(trainableInitSumSq)
        return Result.SectionSummary(
            sectionName: sectionName,
            totalElementCount: totalElements,
            totalL2Norm: totalL2,
            runningStatsL2Norm: anyRunningStatistic ? sqrt(runningSumSq) : nil,
            totalInitL2Norm: totalInitL2,
            totalL2RatioToInit: totalInitL2 > 0 ? totalL2 / totalInitL2 : nil,
            initExact: allTrainablesExact,
            variables: perVarStats
        )
    }

    // MARK: - Per-variable stats

    private static func makeWeightStats(_ variable: VariableValues) -> Result.WeightStats {
        let name = variable.name
        let values = variable.values
        let n = values.count
        let initial: [Float]?
        let initExact: Bool
        let isRunningStatistic: Bool
        switch variable.start {
        case .trainable(let startValues, let exact):
            initial = startValues
            initExact = exact
            isRunningStatistic = false
        case .runningStatistic(let startValues, let exact):
            initial = startValues
            initExact = exact
            isRunningStatistic = true
        }
        let initL2: Double? = initial.map { sqrt(sumOfSquares($0)) }
        guard n > 0 else {
            return Result.WeightStats(
                name: name, elementCount: 0,
                l1Norm: 0, l2Norm: 0, meanAbs: 0,
                min: 0, max: 0, mean: 0, stdev: 0,
                percentiles: Array(repeating: 0, count: percentileLabels.count),
                isRunningStatistic: isRunningStatistic, initL2Norm: initL2, l2NormRatioToInit: nil,
                initExact: initExact, driftFromInit: initExact ? 0 : nil
            )
        }

        var sum: Double = 0
        var sumAbs: Double = 0
        var sumSq: Double = 0
        var vMin: Double = Double.infinity
        var vMax: Double = -Double.infinity
        for v in values {
            let d = Double(v)
            sum += d
            sumAbs += abs(d)
            sumSq += d * d
            if d < vMin { vMin = d }
            if d > vMax { vMax = d }
        }
        let dN = Double(n)
        let mean = sum / dN
        let variance = max(0.0, (sumSq / dN) - (mean * mean))
        let stdev = sqrt(variance)
        let l2 = sqrt(sumSq)
        let meanAbs = sumAbs / dN

        // Bounded memory: no sorted copy of a large tensor (an Engram table).
        let percentiles = FloatPercentiles.percentiles(of: values, percentileLabels.map(Double.init))

        let ratio: Double? = initL2.flatMap { $0 > 0 ? l2 / $0 : nil }

        // Drift from init — only where the initial values are known exactly.
        let drift: Double? = {
            guard initExact, let initial else { return nil }
            var driftSq: Double = 0
            for i in 0..<n {
                let d = Double(values[i]) - Double(initial[i])
                driftSq += d * d
            }
            return sqrt(driftSq)
        }()

        return Result.WeightStats(
            name: name,
            elementCount: n,
            l1Norm: sumAbs,
            l2Norm: l2,
            meanAbs: meanAbs,
            min: vMin,
            max: vMax,
            mean: mean,
            stdev: stdev,
            percentiles: percentiles,
            isRunningStatistic: isRunningStatistic,
            initL2Norm: initL2,
            l2NormRatioToInit: ratio,
            initExact: initExact,
            driftFromInit: drift
        )
    }

    // MARK: - Detail builders

    private static func makeStemInputChannelDetail(
        stemConvValues: [Float],
        initialValues: [Float],
        initExact: Bool,
        arch: NetworkArchitecture
    ) -> Result.StemInputChannelDetail? {
        let outC = arch.stemOutputChannels, inC = arch.inputPlanes
        let kH = arch.stemConvKernelSize, kW = arch.stemConvKernelSize
        let expected = outC * inC * kH * kW
        guard stemConvValues.count == expected, initialValues.count == expected else { return nil }
        return Result.StemInputChannelDetail(
            perInputChannelL2: perInputPlaneL2(stemConvValues, outC: outC, inC: inC, kH: kH, kW: kW),
            planeLabels: Array(arch.inputEncoding.analyzerPlaneLabels.prefix(inC)),
            planeSupport: Array(arch.inputEncoding.planeSupport.prefix(inC)),
            initPerInputChannelL2: perInputPlaneL2(initialValues, outC: outC, inC: inC, kH: kH, kW: kW),
            initExact: initExact
        )
    }

    /// Each input plane's L2 norm over an OIHW conv tensor.
    private static func perInputPlaneL2(_ values: [Float], outC: Int, inC: Int, kH: Int, kW: Int) -> [Double] {
        var perInputSumSq = [Double](repeating: 0, count: inC)
        let strideO = inC * kH * kW
        let strideI = kH * kW
        for o in 0..<outC {
            for i in 0..<inC {
                let base = o * strideO + i * strideI
                for hw in 0..<(kH * kW) {
                    let v = Double(values[base + hw])
                    perInputSumSq[i] += v * v
                }
            }
        }
        return perInputSumSq.map { sqrt($0) }
    }

    private static func makeConvOutputChannelDetail(
        variableName: String,
        values: [Float],
        initialValues: [Float],
        initExact: Bool,
        outC: Int,
        inC: Int,
        kH: Int,
        kW: Int
    ) -> Result.ConvOutputChannelDetail? {
        let expected = outC * inC * kH * kW
        guard values.count == expected, initialValues.count == expected else { return nil }
        return Result.ConvOutputChannelDetail(
            variableName: variableName,
            perOutputChannelL2: perOutputChannelL2(values, outC: outC, perOutSize: inC * kH * kW),
            initPerOutputChannelL2: perOutputChannelL2(initialValues, outC: outC, perOutSize: inC * kH * kW),
            initExact: initExact
        )
    }

    /// Each output channel's L2 norm over an OIHW conv tensor:
    /// `data[o * perOutSize + k]`.
    private static func perOutputChannelL2(_ values: [Float], outC: Int, perOutSize: Int) -> [Double] {
        var perOutputSumSq = [Double](repeating: 0, count: outC)
        for o in 0..<outC {
            let base = o * perOutSize
            for k in 0..<perOutSize {
                let v = Double(values[base + k])
                perOutputSumSq[o] += v * v
            }
        }
        return perOutputSumSq.map { sqrt($0) }
    }

    /// The FC2 bias entries that feed the SE sigmoid gate, per style, as
    /// `ChessNetwork`'s SE builder slices FC2's output: scale-and-bias emits
    /// `2·channels` (the first `channels` are the gate's `gammas`, the rest
    /// the linear `betas`); attenuate-only emits `channels`, all of them the
    /// gate. A bias of any other width is refused, never sliced by guess.
    static func seGateBias(
        _ seBiasValues: [Float], seStyle: SEStyle, channels: Int, variableName: String
    ) throws -> [Float] {
        let expectedWidth: Int
        switch seStyle {
        case .none:
            throw NetworkWeightAnalyzerError.seBiasOnBlockWithoutSE(variableName: variableName)
        case .attenuateOnly:
            expectedWidth = channels
        case .scaleAndBias:
            expectedWidth = 2 * channels
        }
        guard seBiasValues.count == expectedWidth else {
            throw NetworkWeightAnalyzerError.seBiasWidthMismatch(
                variableName: variableName, seStyle: seStyle, expected: expectedWidth, got: seBiasValues.count)
        }
        return Array(seBiasValues.prefix(channels))
    }

    private static func makeSEAttentionDetail(
        blockName: String,
        seBiasVariableName: String,
        seBiasValues: [Float],
        seStyle: SEStyle,
        channels: Int
    ) throws -> Result.SEAttentionDetail {
        // The baseline gate is sigmoid(gate bias): the gate at a zero FC1
        // input, the network's "no-input" excitation.
        let gammaBias = try seGateBias(
            seBiasValues, seStyle: seStyle, channels: channels, variableName: seBiasVariableName)
        // sigmoid(x) = 1 / (1 + exp(-x))
        let gates: [Double] = gammaBias.map { v in
            let d = Double(v)
            return 1.0 / (1.0 + exp(-d))
        }
        let n = gates.count
        let sum = gates.reduce(0, +)
        let mean = n > 0 ? sum / Double(n) : 0
        let gMin = gates.min() ?? 0
        let gMax = gates.max() ?? 0
        let sortedGates = gates.sorted()
        let pct = percentileLabels.map {
            percentile(p: Double($0), sortedAscending: sortedGates)
        }
        var suppressed = 0
        var passThrough = 0
        for g in gates {
            if g < seSuppressedGateThreshold { suppressed += 1 }
            if g > sePassThroughGateThreshold { passThrough += 1 }
        }
        return Result.SEAttentionDetail(
            blockName: blockName,
            seBiasVariableName: seBiasVariableName,
            seStyle: seStyle,
            channelCount: n,
            baselineGateMin: gMin,
            baselineGateMean: mean,
            baselineGateMax: gMax,
            baselineGatePercentiles: pct,
            channelsSuppressedCount: suppressed,
            suppressedThreshold: seSuppressedGateThreshold,
            channelsPassThroughCount: passThrough,
            passThroughThreshold: sePassThroughGateThreshold
        )
    }

    // MARK: - Numeric helpers

    /// Linear-interpolation percentile over ascending-sorted input.
    static func percentile(p: Double, sortedAscending: [Double]) -> Double {
        guard !sortedAscending.isEmpty else { return 0 }
        if sortedAscending.count == 1 { return sortedAscending[0] }
        let pos = (p / 100.0) * Double(sortedAscending.count - 1)
        let lo = Int(floor(pos))
        let hi = Int(ceil(pos))
        if lo == hi { return sortedAscending[lo] }
        let w = pos - Double(lo)
        return sortedAscending[lo] * (1.0 - w) + sortedAscending[hi] * w
    }
}

// MARK: - Text summary

extension NetworkWeightAnalyzer.Result {

    /// Multi-line digest of the result. JSON has the full data; this
    /// is the glanceable form for the session log and the NSAlert.
    func textSummary() -> String {
        var out = ""

        out += "Network weight analysis (model: \(modelLabel))\n"
        out += "  produced:   \(producedAtISO8601)\n"
        out += "  total params: \(formatInt(totalParamCount))\n\n"

        // Section-level summary table.
        out += "Per-section summary (L2 over trainable tensors; running stats apart):\n"
        out += "  (~ = init figure includes draws of the same distribution, not the model's own initial values; "
            + "-- = none: started at zero, or a BN running statistic, whose start depends on how the model was built)\n"
        out += "  section         params      L2          init_L2     ratio\n"
        for s in sections {
            let initStr = String(format: "%9.3f", s.totalInitL2Norm) + (s.initExact ? "" : "~")
            let ratioStr = s.totalL2RatioToInit.map { String(format: "%6.3f", $0) } ?? "  --  "
            out += String(
                format: "  %@  %@  %@  %@  %@\n",
                s.sectionName.padded(14),
                formatInt(s.totalElementCount).leftPadded(toLength: 10),
                String(format: "%9.3f", s.totalL2Norm).leftPadded(toLength: 10),
                initStr.leftPadded(toLength: 10),
                ratioStr.leftPadded(toLength: 7)
            )
        }
        out += "\n"

        // Per-variable detail per section.
        for s in sections {
            out += "Section: \(s.sectionName) (\(formatInt(s.totalElementCount)) params)\n"
            out += "  variable                              count      L2       init_L2  ratio   drift   mean|w|   min       max\n"
            for v in s.variables {
                let initStr = v.initL2Norm.map { String(format: "%7.3f", $0) + (v.initExact ? "" : "~") } ?? "  --  "
                let ratioStr = v.l2NormRatioToInit.map { String(format: "%6.3f", $0) } ?? "  --  "
                let driftStr = v.driftFromInit.map { String(format: "%6.3f", $0) } ?? "  --  "
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    v.name.padded(38),
                    formatInt(v.elementCount).leftPadded(toLength: 7),
                    String(format: "%8.3f", v.l2Norm).leftPadded(toLength: 8),
                    initStr.leftPadded(toLength: 8),
                    ratioStr.leftPadded(toLength: 7),
                    driftStr.leftPadded(toLength: 7),
                    String(format: "%7.4f", v.meanAbs).leftPadded(toLength: 8),
                    String(format: "%+7.3f", v.min).leftPadded(toLength: 9),
                    String(format: "%+7.3f", v.max).leftPadded(toLength: 9)
                )
            }
            out += "\n"
        }

        // Stem per-input-channel detail.
        if let stem = stemInputChannelDetail {
            out += "Stem per-input-channel L2 (each plane against its own L2 at init):\n"
            for (i, l2) in stem.perInputChannelL2.enumerated() {
                let label = i < stem.planeLabels.count ? stem.planeLabels[i] : "plane_\(i)"
                let initL2 = i < stem.initPerInputChannelL2.count ? stem.initPerInputChannelL2[i] : 0
                let ratioStr = initL2 > 0 ? String(format: "%6.3f", l2 / initL2) : "  --  "
                let support: String
                switch i < stem.planeSupport.count ? stem.planeSupport[i] : .canFire {
                case .canFire: support = ""
                case .neverFires: support = "   (never fires: no input, no gradient)"
                case .constant: support = "   (constant 1: a per-square bias)"
                }
                out += String(
                    format: "  %@ %@   L2=%6.3f   init=%@   ratio=%@%@\n",
                    String(format: "%2d", i),
                    label.padded(26),
                    l2,
                    String(format: "%6.3f", initL2) + (stem.initExact ? "" : "~"),
                    ratioStr,
                    support
                )
            }
            out += "\n"
        }

        // Per-conv per-output-channel summary: dead/weak channel
        // counts per conv tensor instead of dumping every channel's
        // L2 (which would be 24+ × 128 = 3000+ rows for the tower).
        // JSON has the full per-channel arrays.
        if !convOutputChannelDetails.isEmpty {
            out += "Per-conv output-channel health (dead/weak counts vs each channel's L2 at init; channels that started at zero are left out):\n"
            out += "  variable                              channels  dead(<\(String(format: "%.2f", NetworkWeightAnalyzer.convDeadRatio)))  weak(<\(String(format: "%.2f", NetworkWeightAnalyzer.convWeakRatio)))  p10ratio  p50ratio  p90ratio  initL2\n"
            for c in convOutputChannelDetails {
                let ratios = zip(c.perOutputChannelL2, c.initPerOutputChannelL2).compactMap { current, initial in
                    initial > 0 ? current / initial : nil
                }
                let initialMean = c.initPerOutputChannelL2.isEmpty ? 0
                    : c.initPerOutputChannelL2.reduce(0, +) / Double(c.initPerOutputChannelL2.count)
                let dead = ratios.filter { $0 < NetworkWeightAnalyzer.convDeadRatio }.count
                let weak = ratios.filter { $0 < NetworkWeightAnalyzer.convWeakRatio }.count
                let sortedRatios = ratios.sorted()
                let p10 = NetworkWeightAnalyzer.percentile(p: 10, sortedAscending: sortedRatios)
                let p50 = NetworkWeightAnalyzer.percentile(p: 50, sortedAscending: sortedRatios)
                let p90 = NetworkWeightAnalyzer.percentile(p: 90, sortedAscending: sortedRatios)
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    c.variableName.padded(38),
                    formatInt(c.perOutputChannelL2.count).leftPadded(toLength: 8),
                    formatInt(dead).leftPadded(toLength: 7),
                    formatInt(weak).leftPadded(toLength: 7),
                    String(format: "%6.3f", p10).leftPadded(toLength: 8),
                    String(format: "%6.3f", p50).leftPadded(toLength: 8),
                    String(format: "%6.3f", p90).leftPadded(toLength: 8),
                    (String(format: "%6.3f", initialMean) + (c.initExact ? "" : "~")).leftPadded(toLength: 8)
                )
            }
            out += "\n"
        }

        // BN sites: the layer-health classification (activation-aware).
        if !bnLayerDetails.isEmpty {
            out += "BN sites (dead / off / on: beta/|gamma| for relu and leaky_relu; parked: activation-aware pass-through; -- = not classified: no activation, or a smooth one):\n"
            out += "  layer                  ch   act         dead   off    on     parked  |gamma|p10  |gamma|p50  |gamma|p90  beta p10    beta p50    beta p90\n"
            func count(_ value: Int?) -> String { value.map { formatInt($0) } ?? "--" }
            for b in bnLayerDetails {
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    b.layerName.padded(20),
                    formatInt(b.channelCount).leftPadded(toLength: 4),
                    (b.activation?.rawValue ?? "none").padded(10),
                    count(b.deadChannelCount).leftPadded(toLength: 5),
                    count(b.mostlyOffChannelCount).leftPadded(toLength: 5),
                    count(b.alwaysOnChannelCount).leftPadded(toLength: 5),
                    count(b.parkedChannelCount).leftPadded(toLength: 6),
                    String(format: "%6.3f", b.gammaPercentilesAbs[safe: 0] ?? 0).leftPadded(toLength: 10),
                    String(format: "%6.3f", b.gammaPercentilesAbs[safe: 1] ?? 0).leftPadded(toLength: 10),
                    String(format: "%6.3f", b.gammaPercentilesAbs[safe: 2] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", b.betaPercentiles[safe: 0] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", b.betaPercentiles[safe: 1] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", b.betaPercentiles[safe: 2] ?? 0).leftPadded(toLength: 10)
                )
            }
            out += "\n"
        }

        // Residual LayerNorms: spread only.
        if !layerNormDetails.isEmpty {
            out += "Residual LayerNorms (gamma / beta spread; no running statistics, not classified):\n"
            out += "  layer                  ch   gamma p10   gamma p50   gamma p90   beta p10    beta p50    beta p90\n"
            for l in layerNormDetails {
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    l.layerName.padded(20),
                    formatInt(l.channelCount).leftPadded(toLength: 4),
                    String(format: "%+6.3f", l.gammaPercentiles[safe: 0] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", l.gammaPercentiles[safe: 1] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", l.gammaPercentiles[safe: 2] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", l.betaPercentiles[safe: 0] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", l.betaPercentiles[safe: 1] ?? 0).leftPadded(toLength: 10),
                    String(format: "%+6.3f", l.betaPercentiles[safe: 2] ?? 0).leftPadded(toLength: 10)
                )
            }
            out += "\n"
        }

        // SE attention baseline gate distribution per block.
        if !seAttentionDetails.isEmpty {
            let supT = seAttentionDetails.first?.suppressedThreshold ?? 0
            let passT = seAttentionDetails.first?.passThroughThreshold ?? 0
            out += "SE attention baseline gates (sigmoid of SE_FC2 bias, channelwise):\n"
            out += "  block      ch    gate_min  gate_mean  gate_max  gate_p10  gate_p50  gate_p90  suppr(<\(String(format: "%.2f", supT)))  pass(>\(String(format: "%.2f", passT)))\n"
            for s in seAttentionDetails {
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    s.blockName.padded(8),
                    formatInt(s.channelCount).leftPadded(toLength: 4),
                    String(format: "%6.3f", s.baselineGateMin).leftPadded(toLength: 8),
                    String(format: "%6.3f", s.baselineGateMean).leftPadded(toLength: 9),
                    String(format: "%6.3f", s.baselineGateMax).leftPadded(toLength: 8),
                    String(format: "%6.3f", s.baselineGatePercentiles[safe: 0] ?? 0).leftPadded(toLength: 8),
                    String(format: "%6.3f", s.baselineGatePercentiles[safe: 1] ?? 0).leftPadded(toLength: 8),
                    String(format: "%6.3f", s.baselineGatePercentiles[safe: 2] ?? 0).leftPadded(toLength: 8),
                    formatInt(s.channelsSuppressedCount).leftPadded(toLength: 7),
                    formatInt(s.channelsPassThroughCount).leftPadded(toLength: 6)
                )
            }
            out += "\n"
        }

        if let fc = policyFCDetail {
            func ratios(_ current: [Double], _ initial: [Double]) -> String {
                let r = zip(current, initial).compactMap { $1 > 0 ? $0 / $1 : nil }.sorted()
                guard !r.isEmpty else { return "-- (every channel started at zero)" }
                return String(format: "p10=%.3f p50=%.3f p90=%.3f",
                              NetworkWeightAnalyzer.percentile(p: 10, sortedAscending: r),
                              NetworkWeightAnalyzer.percentile(p: 50, sortedAscending: r),
                              NetworkWeightAnalyzer.percentile(p: 90, sortedAscending: r))
            }
            let mark = fc.initExact ? "" : " (~ init from a same-distribution draw)"
            out += "Policy FC (\(fc.variableName)) L2 / init L2\(mark):\n"
            out += "  per pre-conv channel (\(fc.perPreConvChannelL2.count)): \(ratios(fc.perPreConvChannelL2, fc.initPerPreConvChannelL2))\n"
            out += "  per policy channel (\(fc.perPolicyChannelL2.count)): \(ratios(fc.perPolicyChannelL2, fc.initPerPolicyChannelL2))\n\n"
        }

        // Engram tables: per head, row norms and row drift (the Engram
        // analyzer's figures; whole-table L2 is dominated by unreached rows).
        if !engramTableDetails.isEmpty {
            out += "Engram tables (row norms; drift = ||row - initial row|| over the rows that moved; -- when no row moved, or the initial table is not known exactly):\n"
            out += "  table                         rows       width  norm_p50  norm_p99  norm_max  never_moved  moved_norm  drift_p50  drift_p99\n"
            func number(_ value: Double?) -> String { value.map { String(format: "%7.4f", $0) } ?? "   --  " }
            for t in engramTableDetails {
                out += String(
                    format: "  %@  %@  %@  %@  %@  %@  %@  %@  %@  %@\n",
                    t.variableName.padded(28),
                    formatInt(t.rows).leftPadded(toLength: 9),
                    formatInt(t.width).leftPadded(toLength: 5),
                    number(t.rowNorms.p50).leftPadded(toLength: 8),
                    number(t.rowNorms.p99).leftPadded(toLength: 8),
                    number(t.rowNorms.max).leftPadded(toLength: 8),
                    (t.drift.map { formatInt($0.neverMovedRows) } ?? "--").leftPadded(toLength: 11),
                    (t.drift.map { formatInt($0.movedNormRows) } ?? "--").leftPadded(toLength: 10),
                    number(t.drift?.movedRowsDistance.p50).leftPadded(toLength: 9),
                    number(t.drift?.movedRowsDistance.p99).leftPadded(toLength: 9)
                )
            }
        }

        return out
    }

    private func formatInt(_ n: Int) -> String {
        let f = NumberFormatter()
        f.numberStyle = .decimal
        f.usesGroupingSeparator = true
        return f.string(from: NSNumber(value: n)) ?? "\(n)"
    }
}

// MARK: - String padding helpers

private extension String {
    func padded(_ length: Int) -> String {
        if count >= length { return self }
        return self + String(repeating: " ", count: length - count)
    }
    func leftPadded(toLength length: Int) -> String {
        if count >= length { return self }
        return String(repeating: " ", count: length - count) + self
    }
}

private extension Array {
    /// Safe subscript that returns `nil` for out-of-range indices.
    /// Used in the text-summary formatter to defensively pull
    /// percentile values without crashing if the array length is
    /// somehow off (shouldn't happen, but the formatter is best-effort
    /// and shouldn't take down the analyzer's log output).
    subscript(safe index: Int) -> Element? {
        return (0..<count).contains(index) ? self[index] : nil
    }
}

/// Why the whole-network weight analyzer refused a snapshot.
enum NetworkWeightAnalyzerError: Error, CustomStringConvertible, LocalizedError, Equatable {
    /// A block whose architecture has SE carries no SE FC2 bias.
    case missingSEBias(variableName: String)
    /// An SE FC2 bias on a block whose architecture has no SE.
    case seBiasOnBlockWithoutSE(variableName: String)
    /// An SE FC2 bias whose width is not its style's.
    case seBiasWidthMismatch(variableName: String, seStyle: SEStyle, expected: Int, got: Int)
    /// A tensor an architecture-derived site names is not in the plan.
    case planTensorMissing(planName: String)
    /// An Engram table the plan does not place in a branch.
    case engramTableNotPlaced(variableName: String)
    /// A plan entry of kind conv whose shape is not OIHW.
    case convShapeNotOIHW(variableName: String, shape: [Int])

    var description: String {
        switch self {
        case .missingSEBias(let name):
            return "the architecture has SE on this block but the weights hold no \(name)"
        case .seBiasOnBlockWithoutSE(let name):
            return "\(name) belongs to a block the architecture builds without SE"
        case .seBiasWidthMismatch(let name, let style, let expected, let got):
            return "\(name) holds \(got) values; a \(style.rawValue) SE FC2 bias holds \(expected)"
        case .planTensorMissing(let name):
            return "the architecture names \(name) but its tensor plan has no such tensor"
        case .engramTableNotPlaced(let name):
            return "\(name) is planned as an Engram table but belongs to no branch head"
        case .convShapeNotOIHW(let name, let shape):
            return "\(name) is planned as a convolution of shape \(shape), not [out, in, kH, kW]"
        }
    }

    var errorDescription: String? { description }
}
