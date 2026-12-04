import Foundation

/// The `[ENGRAM]` log lines, the `[RUN]` line's `engram=` field and
/// results.json's `engram` block (Engram plan, "Logging"). Pure: renders
/// strings and values, never writes them. Fixed key=value formats, pinned by
/// `EngramLoggingTests`:
///
/// - `[ENGRAM] config (<event>) branch=…` — one line per branch at every
///   network build that has Engram and at every training run start: what
///   the architecture leaves derived (trunk channels, the resolved hash bit
///   fields, table sizes on disk and in the graph) beside what it states,
///   and at a run start the tables' training treatment. A branch whose tables
///   train in fp32 says that its steps are not bit-repeatable (recheck R1).
/// - `[ENGRAM] step trainerStep=N branch=…` — one line per branch on the
///   shared step-line cadence (`EngramStepObservation`).
enum EngramLog {

    static let tag = "[ENGRAM]"
    /// A value not measured; never 0.
    static let notMeasured = "--"

    // MARK: Config

    /// Why a config line is written.
    enum ConfigEvent: Sendable, Equatable {
        /// A network with Engram was built (`bnMode` training or inference).
        case networkBuild(bnMode: String)
        /// A training run started on path `path`, training the tables with
        /// `training`.
        case runStart(path: String, training: EngramTableTraining)

        var label: String {
            switch self {
            case .networkBuild(let bnMode): return "network build \(bnMode)"
            case .runStart(let path, _): return "run start \(path)"
            }
        }
    }

    /// One `[ENGRAM] config` line per branch of `architecture` (none without
    /// Engram).
    static func configLines(architecture arch: NetworkArchitecture, event: ConfigEvent) throws -> [String] {
        guard let engram = arch.engram else { return [] }
        return try engram.branches.enumerated().map { index, branch in
            let layout = try branch.hash.layout()
            let trunkChannels = try arch.engramTrunkChannels(at: branch.insertion, branch: index, name: branch.name)
            let heads = zip(branch.hash.heads, layout.heads).map { head, field in
                "\(head.rows)x\(head.width)@w\(field.word):\(field.bitOffset)+\(field.bitCount)"
            }.joined(separator: ",")
            let quantity = "an Engram table size"
            let elements = try NetworkArchitecture.checkedSum(
                try branch.hash.heads.map { try NetworkArchitecture.checkedProduct([$0.rows, $0.width], quantity: quantity) },
                quantity: quantity)
            let graphDataType = branch.storage.tableDataType(modelComputeDataType: arch.computeDataType)
            let diskBytes = try NetworkArchitecture.checkedProduct([elements, MemoryLayout<Float>.size], quantity: quantity)
            let graphBytes = try NetworkArchitecture.checkedProduct(
                [elements, branch.storage.bytesPerTableElement(modelComputeDataType: arch.computeDataType)],
                quantity: quantity)
            var fields = [
                "\(tag) config (\(event.label)) branch=\(branch.name)",
                "feature_set=\(branch.featureSet.rawValue)",
                "insertion=\(insertionToken(branch.insertion))",
                "placement=\(branch.placement.rawValue)",
                "trunk_channels=\(trunkChannels)",
                "hash=\(branch.hash.algorithm.rawValue)",
                "seed=\(branch.hash.seed)",
                "words=\(layout.wordCount)",
                "heads=\(heads)",
                "table_elements=\(elements)",
                "disk=\(megabytes(diskBytes))(\(diskBytes)B)",
                "graph_dtype=\(graphDataType.rawValue)",
                "graph=\(megabytes(graphBytes))(\(graphBytes)B)",
                "storage=\(branch.storage.rawValue)",
                "table_init=\(tableInitToken(branch.tableInit))",
                "value_init=\(branch.valueInit.rawValue)",
                "key_init=\(branch.gate.hasKeyProjection ? branch.keyInit.rawValue : "none")",
                "gate=\(branch.gate.rawValue)",
                "rms_norm_epsilon=\(String(format: "%g", Double(ChessNetwork.engramGateRMSNormEpsilon)))",
                "contribution_epsilon=\(String(format: "%g", Double(ChessTrainer.engramContributionRatioEpsilon)))",
            ]
            if case .runStart(_, let training) = event {
                fields.append("lr_multiplier=\(String(format: "%g", training.lrMultiplier))")
                fields.append("table_weight_decay=\(training.tableWeightDecay ? "on" : "off")")
            }
            fields.append("table_gradients=\(repeatability(of: graphDataType))")
            return fields.joined(separator: " ")
        }
    }

    /// Whether the tables' training steps repeat bit for bit, from what
    /// recheck R1 measured (macOS 27.2, M5 Max): bf16 tables repeated in 20
    /// of 20 runs, fp32 tables differed in 19 of 19 (MPSGraph's fp32 gather
    /// gradient accumulates duplicate rows in no fixed order); fp16 was not
    /// measured.
    static func repeatability(of tableDataType: ComputeDataType) -> String {
        switch tableDataType {
        case .float32:
            return "not_bit_repeatable (fp32 tables: MPSGraph's fp32 gather gradient differs run to run, "
                + "so training steps with these tables are not bit-repeatable; plan R1)"
        case .bFloat16:
            return "bit_repeatable (bf16 tables repeated in plan R1's test)"
        case .float16:
            return "unmeasured (fp16 tables were not measured in plan R1)"
        }
    }

    static func insertionToken(_ insertion: EngramInsertion) -> String {
        switch insertion {
        case .afterStem: return EngramInsertion.Point.afterStem.rawValue
        case .afterBlock(let index): return "\(EngramInsertion.Point.afterBlock.rawValue):\(index)"
        }
    }

    static func tableInitToken(_ tableInit: EngramTableInit) -> String {
        switch tableInit {
        case .normal(let std): return "normal(std=\(String(format: "%g", Double(std))))"
        case .zero: return "zero"
        }
    }

    /// Base-2 megabytes with one decimal, no space (one log token).
    static func megabytes(_ bytes: Int) -> String {
        String(format: "%.1fMB", Double(bytes) / Double(1 << 20))
    }

    // MARK: Step

    /// One `[ENGRAM] step` line per branch.
    static func stepLines(_ observation: EngramStepObservation) -> [String] {
        observation.branches.map { branch in
            let window = branch.window
            var fields = [
                "\(tag) step trainerStep=\(observation.trainerStep) branch=\(window.branch)",
                "lookups=\(window.heads.first.map { String($0.windowLookups) } ?? notMeasured)",
                "gate=\(gateField(window.gate))",
                "contrib=\(window.gate.map { number($0.contributionRatio) } ?? notMeasured)",
                "value_norm=\(branch.tables.map { number($0.valueWeightNorm) } ?? notMeasured)",
                "key_norm=\(branch.tables.map { $0.keyWeightNorm.map(number) ?? "none" } ?? notMeasured)",
                "grad_share=\(shareField(window.gradientShare))",
            ]
            for (head, usage) in window.heads.enumerated() {
                let norms = branch.tables.map { normField($0.heads[head]) } ?? notMeasured
                fields.append("head\(head)=used:\(fraction(usage.windowFraction))/\(fraction(usage.runFraction))"
                    + ",distinct:\(usage.windowDistinctRows),rows:\(usage.rows),oob:\(usage.windowOutOfRangeLookups)"
                    + ",norm:\(norms)")
            }
            return fields.joined(separator: " ")
        }
    }

    private static func gateField(_ gate: EngramBranchWindowReading.Gate?) -> String {
        guard let gate else { return notMeasured }
        return "mean:\(number(gate.mean)),std:\(number(gate.standardDeviation))"
            + ",lt\(String(format: "%g", Double(EngramBranchStepStatistics.gateClosedBelow))):\(fraction(gate.fractionBelow))"
            + ",gt\(String(format: "%g", Double(EngramBranchStepStatistics.gateOpenAbove))):\(fraction(gate.fractionAbove))"
            + ",steps:\(gate.steps)"
    }

    private static func shareField(_ share: EngramBranchWindowReading.GradientShare?) -> String {
        guard let share else { return notMeasured }
        return "mean:\(fraction(share.mean)),max:\(fraction(share.max)),steps:\(share.steps)"
    }

    private static func normField(_ summary: EngramRowNormSummary) -> String {
        "p50:\(summary.p50.map(number) ?? notMeasured)/p99:\(summary.p99.map(number) ?? notMeasured)"
            + "/max:\(summary.max.map(number) ?? notMeasured),nonfinite:\(summary.nonFiniteRows)"
    }

    static func number(_ value: Double) -> String { String(format: "%.4g", value) }
    static func fraction(_ value: Double) -> String { String(format: "%.4f", value) }

    // MARK: [RUN] field

    /// The `[RUN]` line's `engram=` field: `off`, or the branch count and
    /// each branch's heads, e.g. `engram=1[engram0:3x1048576x32]`.
    static func provenanceField(_ engram: EngramConfiguration?) -> String {
        guard let engram else { return "engram=off" }
        let branches = engram.branches.map {
            "\($0.name):\(NetworkArchitecture.engramHeadsDescription($0.hash.heads))"
        }.joined(separator: ";")
        return "engram=\(engram.branches.count)[\(branches)]"
    }
}

/// How the trainer trains the Engram tables (the `engram_table_*`
/// parameters as the trainer holds them).
struct EngramTableTraining: Sendable, Equatable, Encodable {
    let lrMultiplier: Double
    let tableWeightDecay: Bool

    enum CodingKeys: String, CodingKey {
        case lrMultiplier = "lr_multiplier"
        case tableWeightDecay = "table_weight_decay"
    }
}

/// results.json's `engram` block: whether the run's model has Engram, its
/// configuration and table training, and the latest step line's reading
/// (the run's final row-usage fractions and gate statistics).
struct EngramResults: Encodable, Sendable, Equatable {
    let enabled: Bool
    let configuration: EngramConfiguration?
    let tableTraining: EngramTableTraining?
    /// nil until the first step line.
    let latest: Latest?

    static let off = EngramResults(enabled: false, configuration: nil, tableTraining: nil, latest: nil)

    struct Latest: Encodable, Sendable, Equatable {
        let trainerStep: Int
        let branches: [Branch]

        enum CodingKeys: String, CodingKey {
            case trainerStep = "trainer_step"
            case branches
        }
    }

    struct Branch: Encodable, Sendable, Equatable {
        let branch: String
        let gateMean: Double?
        let gateStandardDeviation: Double?
        let gateFractionBelow: Double?
        let gateFractionAbove: Double?
        let contributionRatioMean: Double?
        let tableGradientShareMean: Double?
        let valueWeightNorm: Double?
        let keyWeightNorm: Double?
        let heads: [Head]

        enum CodingKeys: String, CodingKey {
            case branch
            case gateMean = "gate_mean"
            case gateStandardDeviation = "gate_std"
            case gateFractionBelow = "gate_fraction_below_0_05"
            case gateFractionAbove = "gate_fraction_above_0_95"
            case contributionRatioMean = "contribution_ratio_mean"
            case tableGradientShareMean = "table_gradient_share_mean"
            case valueWeightNorm = "value_weight_norm"
            case keyWeightNorm = "key_weight_norm"
            case heads
        }

        /// Writes every key, `null` for a value not measured, so a reader
        /// can tell "not measured" from a missing key.
        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(branch, forKey: .branch)
            try c.encode(gateMean, forKey: .gateMean)
            try c.encode(gateStandardDeviation, forKey: .gateStandardDeviation)
            try c.encode(gateFractionBelow, forKey: .gateFractionBelow)
            try c.encode(gateFractionAbove, forKey: .gateFractionAbove)
            try c.encode(contributionRatioMean, forKey: .contributionRatioMean)
            try c.encode(tableGradientShareMean, forKey: .tableGradientShareMean)
            try c.encode(valueWeightNorm, forKey: .valueWeightNorm)
            try c.encode(keyWeightNorm, forKey: .keyWeightNorm)
            try c.encode(heads, forKey: .heads)
        }
    }

    struct Head: Encodable, Sendable, Equatable {
        let rows: Int
        let windowRowsUsedFraction: Double
        let runRowsUsedFraction: Double
        let rowNormP50: Double?
        let rowNormP99: Double?
        let rowNormMax: Double?
        let nonFiniteRows: Int?

        enum CodingKeys: String, CodingKey {
            case rows
            case windowRowsUsedFraction = "window_rows_used_fraction"
            case runRowsUsedFraction = "run_rows_used_fraction"
            case rowNormP50 = "row_norm_p50"
            case rowNormP99 = "row_norm_p99"
            case rowNormMax = "row_norm_max"
            case nonFiniteRows = "non_finite_rows"
        }

        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(rows, forKey: .rows)
            try c.encode(windowRowsUsedFraction, forKey: .windowRowsUsedFraction)
            try c.encode(runRowsUsedFraction, forKey: .runRowsUsedFraction)
            try c.encode(rowNormP50, forKey: .rowNormP50)
            try c.encode(rowNormP99, forKey: .rowNormP99)
            try c.encode(rowNormMax, forKey: .rowNormMax)
            try c.encode(nonFiniteRows, forKey: .nonFiniteRows)
        }
    }

    enum CodingKeys: String, CodingKey {
        case enabled
        case configuration
        case tableTraining = "table_training"
        case latest
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(enabled, forKey: .enabled)
        try c.encode(configuration, forKey: .configuration)
        try c.encode(tableTraining, forKey: .tableTraining)
        try c.encode(latest, forKey: .latest)
    }

    /// The block of a run on an Engram model, before its first step line.
    static func configured(_ configuration: EngramConfiguration, tableTraining: EngramTableTraining) -> EngramResults {
        EngramResults(enabled: true, configuration: configuration, tableTraining: tableTraining, latest: nil)
    }

    /// This block with `observation` as its latest reading.
    func withLatest(_ observation: EngramStepObservation) -> EngramResults {
        EngramResults(
            enabled: enabled, configuration: configuration, tableTraining: tableTraining,
            latest: Latest(trainerStep: observation.trainerStep, branches: observation.branches.map { branch in
                let gate = branch.window.gate
                return Branch(
                    branch: branch.window.branch,
                    gateMean: gate?.mean,
                    gateStandardDeviation: gate?.standardDeviation,
                    gateFractionBelow: gate?.fractionBelow,
                    gateFractionAbove: gate?.fractionAbove,
                    contributionRatioMean: gate?.contributionRatio,
                    tableGradientShareMean: branch.window.gradientShare?.mean,
                    valueWeightNorm: branch.tables?.valueWeightNorm,
                    keyWeightNorm: branch.tables?.keyWeightNorm,
                    heads: branch.window.heads.enumerated().map { index, usage in
                        let norms = branch.tables?.heads[index]
                        return Head(
                            rows: usage.rows,
                            windowRowsUsedFraction: usage.windowFraction,
                            runRowsUsedFraction: usage.runFraction,
                            rowNormP50: norms?.p50, rowNormP99: norms?.p99, rowNormMax: norms?.max,
                            nonFiniteRows: norms?.nonFiniteRows)
                    })
            }))
    }
}
