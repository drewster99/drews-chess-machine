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
///   and at a run start the tables' and projections' training treatment. A branch whose tables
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
            let layouts = try branch.featureSets.map { try $0.hash.layout() }
            let trunkChannels = try arch.engramTrunkChannels(at: branch.insertion, branch: index, name: branch.name)
            // Each head's word and bit offset are within its own feature
            // set's hash words (`set_heads=` says which heads are whose).
            let heads = zip(branch.featureSets, layouts).flatMap { entry, layout in
                zip(entry.hash.heads, layout.heads).map { head, field in
                    "\(head.rows)x\(head.width)@w\(field.word):\(field.bitOffset)+\(field.bitCount)"
                }
            }.joined(separator: ",")
            let quantity = "an Engram table size"
            let elements = try NetworkArchitecture.checkedSum(
                try branch.heads.map { try NetworkArchitecture.checkedProduct([$0.rows, $0.width], quantity: quantity) },
                quantity: quantity)
            let graphDataType = branch.storage.tableDataType(modelComputeDataType: arch.computeDataType)
            let diskBytes = try NetworkArchitecture.checkedProduct([elements, MemoryLayout<Float>.size], quantity: quantity)
            let graphBytes = try NetworkArchitecture.checkedProduct(
                [elements, branch.storage.bytesPerTableElement(modelComputeDataType: arch.computeDataType)],
                quantity: quantity)
            // One feature set: the line of format v13, field for field.
            // Several: `feature_set=`, `hash=`, `seed=` and `words=` list each
            // set's value joined by `+`, and `set_heads=` gives each set's
            // head count (absent: every head is the one set's).
            func perSet(_ value: (EngramFeatureSetHash, EngramHashLayout) -> String) -> String {
                zip(branch.featureSets, layouts).map { value($0.0, $0.1) }.joined(separator: setSeparator)
            }
            var fields = [
                "\(tag) config (\(event.label)) branch=\(branch.name)",
                "feature_set=\(perSet { entry, _ in entry.featureSet.rawValue })",
                "insertion=\(insertionToken(branch.insertion))",
                "placement=\(branch.placement.rawValue)",
                "trunk_channels=\(trunkChannels)",
                "hash=\(perSet { entry, _ in entry.hash.algorithm.rawValue })",
                "seed=\(perSet { entry, _ in entry.hash.seed.description })",
                "words=\(perSet { _, layout in String(layout.wordCount) })",
                "heads=\(heads)",
            ]
            if branch.featureSets.count > 1 {
                fields.append("set_heads=\(perSet { entry, _ in String(entry.hash.heads.count) })")
            }
            fields += [
                "table_elements=\(elements)",
                "disk=\(megabytes(diskBytes))(\(diskBytes)B)",
                "graph_dtype=\(graphDataType.rawValue)",
                "graph=\(megabytes(graphBytes))(\(graphBytes)B)",
                "storage=\(branch.storage.rawValue)",
                "table_init=\(tableInitToken(branch.tableInit))",
                "value_init=\(branch.valueInit.logToken)",
                "key_init=\(branch.gate.hasKeyProjection ? branch.keyInit.rawValue : "none")",
                "gate=\(branch.gate.rawValue)",
                "rms_norm_epsilon=\(String(format: "%g", Double(ChessNetwork.engramGateRMSNormEpsilon)))",
                "contribution_epsilon=\(String(format: "%g", Double(ChessTrainer.engramContributionRatioEpsilon)))",
            ]
            if case .runStart(_, let training) = event {
                fields.append("lr_multiplier=\(String(format: "%g", training.lrMultiplier))")
                fields.append("table_weight_decay=\(training.tableWeightDecay ? "on" : "off")")
                fields.append("table_update=\(training.tableUpdate.logToken)")
                fields.append("table_momentum=\(training.tableMomentum ? "on" : "off")")
                fields.append("value_projection_weight_decay=\(training.valueProjectionWeightDecay ? "on" : "off")")
                // Stated for a branch without a key projection too (the
                // setting then has no effect there), so the line always has
                // the field.
                fields.append("key_projection_weight_decay=\(training.keyProjectionWeightDecay ? "on" : "off")")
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

    /// Joins a multi-set branch's per-set values on its config line
    /// (`feature_set=a+b`, `seed=…+…`, `set_heads=3+3`). No set name, seed or
    /// count contains it.
    static let setSeparator = "+"

    static func insertionToken(_ insertion: EngramInsertion) -> String {
        switch insertion {
        case .afterStem: return EngramInsertion.Point.afterStem.rawValue
        case .afterBlock(let index): return "\(EngramInsertion.Point.afterBlock.rawValue):\(index)"
        }
    }

    /// The std is printed at round-trip `Float` precision (Swift's shortest
    /// text that reads back as the same `Float`), not `%g`'s six digits:
    /// `--replay-health-log` rebuilds rule 17's starting scale (std·√width)
    /// from this text, and a rounded std moves that scale enough to flip a
    /// threshold-adjacent `engram_table_runaway` judgment.
    static func tableInitToken(_ tableInit: EngramTableInit) -> String {
        switch tableInit {
        case .normal(let std): return "normal(std=\(std))"
        case .zero: return "zero"
        }
    }

    /// Base-2 megabytes with one decimal, no space (one log token).
    static func megabytes(_ bytes: Int) -> String {
        String(format: "%.1fMB", Double(bytes) / Double(1 << 20))
    }

    // MARK: Step

    /// One `[ENGRAM] step` line per branch.
    ///
    /// Every number a rule reads is printed so `--replay-health-log` reads
    /// back exactly what the live rules judged: counts as integers (distinct
    /// rows in the window and since the run started in this process, lookups, out-of-table lookups,
    /// distinct positions), measured values at round-trip precision
    /// (`number`). The `used:` fractions are for the reader only (derived from
    /// the counts beside them, four decimals).
    static func stepLines(_ observation: EngramStepObservation) -> [String] {
        observation.branches.map { branch in
            let window = branch.window
            var fields = [
                "\(tag) step trainerStep=\(observation.trainerStep) branch=\(window.branch)",
                "lookups=\(window.heads.first.map { String($0.windowLookups) } ?? notMeasured)",
                "positions=\(positionsField(window.distinctPositions))",
                "gate=\(gateField(window.gate))",
                "contrib=\(window.gate.map { number($0.contributionRatio) } ?? notMeasured)",
                "value_norm=\(branch.tables.map { number($0.valueWeightNorm) } ?? notMeasured)",
                "key_norm=\(branch.tables.map { $0.keyWeightNorm.map(number) ?? "none" } ?? notMeasured)",
                "grad_share=\(shareField(window.gradientShare))",
            ]
            for (head, usage) in window.heads.enumerated() {
                let norms = branch.tables.map { normField($0.heads[head]) } ?? notMeasured
                fields.append("head\(head)=used:\(fraction(usage.windowFraction))/\(fraction(usage.runFraction))"
                    + ",distinct:\(usage.windowDistinctRows),\(sinceStartKey):\(usage.runDistinctRows),rows:\(usage.rows)"
                    + ",oob:\(usage.windowOutOfRangeLookups),norm:\(norms)")
            }
            return fields.joined(separator: " ")
        }
    }

    /// `<count>`, or `<count>+` when the count stopped at its cap.
    static func positionsField(_ positions: EngramDistinctPositions) -> String {
        "\(positions.count)\(positions.reachedCap ? positionsCapMarker : "")"
    }

    static let positionsCapMarker = "+"

    private static func gateField(_ gate: EngramBranchWindowReading.Gate?) -> String {
        guard let gate else { return notMeasured }
        return "mean:\(number(gate.mean)),std:\(number(gate.standardDeviation))"
            + ",\(gateClosedKey):\(number(gate.fractionBelow))"
            + ",\(gateOpenKey):\(number(gate.fractionAbove))"
            + ",steps:\(gate.steps)"
    }

    /// The gate field's keys for the fractions below the closed level and
    /// above the open level (`lt0.05`, `gt0.95`); the writer and
    /// `parseStepLine` both name them through these.
    static var gateClosedKey: String { "lt\(String(format: "%g", Double(EngramBranchStepStatistics.gateClosedBelow)))" }
    static var gateOpenKey: String { "gt\(String(format: "%g", Double(EngramBranchStepStatistics.gateOpenAbove)))" }

    /// `share:<x>,step:<trainer step>`: one sampled step's share and the
    /// step it was measured at (owner decision 2026-12-04). Logs written
    /// before it carry `mean:…,max:…,steps:…` over the window, which
    /// `parseStepLine` still reads.
    private static func shareField(_ share: EngramBranchWindowReading.GradientShare?) -> String {
        guard let share else { return notMeasured }
        // A live share always names its step; only a share read back from a
        // pre-sampling log has none (`--`).
        return "share:\(number(share.share)),step:\(share.trainerStep.map(String.init) ?? notMeasured)"
    }

    /// The head field's key for the distinct rows since this process's run
    /// started. Logs written before 2026-12-04 call it `run:`, with the same
    /// meaning (it never survived a resume); `parseStepLine` reads both.
    static let sinceStartKey = "since_start"
    static let legacySinceStartKey = "run"

    private static func normField(_ summary: EngramRowNormSummary) -> String {
        "p50:\(summary.p50.map(number) ?? notMeasured)/p99:\(summary.p99.map(number) ?? notMeasured)"
            + "/max:\(summary.max.map(number) ?? notMeasured),nonfinite:\(summary.nonFiniteRows)"
    }

    /// The shortest text that reads back as exactly `value` (Swift's
    /// `Double.description`: `0.5`, `1.00004`, `1e-05`, `nan`, `inf`), so a
    /// value within any rounding of a threshold judges the same offline.
    static func number(_ value: Double) -> String { value.description }
    /// A display fraction to four decimals (the `used:` fields only).
    static func fraction(_ value: Double) -> String { String(format: "%.4f", value) }

    // MARK: [RUN] field

    /// The `[RUN]` line's `engram=` field: `off`, or the branch count and
    /// each branch's heads, e.g. `engram=1[engram0:3x1048576x32]`.
    static func provenanceField(_ engram: EngramConfiguration?) -> String {
        guard let engram else { return "engram=off" }
        let branches = engram.branches.map {
            "\($0.name):\(NetworkArchitecture.engramBranchHeadsDescription($0))"
        }.joined(separator: ";")
        return "engram=\(engram.branches.count)[\(branches)]"
    }
}

/// How the trainer trains the Engram tables and projections (the
/// `engram_table_*` and `engram_*_projection_weight_decay` parameters as the
/// trainer holds them).
struct EngramTableTraining: Sendable, Equatable, Encodable {
    let lrMultiplier: Double
    let tableWeightDecay: Bool
    /// Which rows a step updates (`engram_table_update`): the mode the
    /// trainer's graph is built for.
    let tableUpdate: EngramTableUpdate
    /// Whether the tables keep momentum (`engram_table_momentum`).
    let tableMomentum: Bool
    /// Whether the value projections decay (`engram_value_projection_weight_decay`).
    let valueProjectionWeightDecay: Bool
    /// Whether the key projections decay (`engram_key_projection_weight_decay`;
    /// no effect on a branch with gate `none`).
    let keyProjectionWeightDecay: Bool

    enum CodingKeys: String, CodingKey {
        case lrMultiplier = "lr_multiplier"
        case tableWeightDecay = "table_weight_decay"
        case tableUpdate = "table_update"
        case tableMomentum = "table_momentum"
        case valueProjectionWeightDecay = "value_projection_weight_decay"
        case keyProjectionWeightDecay = "key_projection_weight_decay"
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(lrMultiplier, forKey: .lrMultiplier)
        try container.encode(tableWeightDecay, forKey: .tableWeightDecay)
        try container.encode(tableUpdate.logToken, forKey: .tableUpdate)
        try container.encode(tableMomentum, forKey: .tableMomentum)
        try container.encode(valueProjectionWeightDecay, forKey: .valueProjectionWeightDecay)
        try container.encode(keyProjectionWeightDecay, forKey: .keyProjectionWeightDecay)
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
        /// The newest sampled step's share (`EngramBranchWindowReading.GradientShare`).
        let tableGradientShare: Double?
        /// The trainer step that share was measured at.
        let tableGradientShareTrainerStep: Int?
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
            case tableGradientShare = "table_gradient_share"
            case tableGradientShareTrainerStep = "table_gradient_share_trainer_step"
            case valueWeightNorm = "value_weight_norm"
            case keyWeightNorm = "key_weight_norm"
            case heads
            case nonFinite = "non_finite"
        }

        /// Writes every key, `null` for a value not measured, so a reader
        /// can tell "not measured" from a missing key. A non-finite value
        /// (a NaN projection norm, an infinite gate mean) is written `null`
        /// too and its key listed in `non_finite`: JSON has no NaN, and
        /// `JSONEncoder` would otherwise throw and lose the whole results
        /// file — alarms and termination reason with it — over one reading.
        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            var nonFinite: [String] = []
            try c.encode(branch, forKey: .branch)
            for (value, key) in [(gateMean, CodingKeys.gateMean), (gateStandardDeviation, .gateStandardDeviation),
                                 (gateFractionBelow, .gateFractionBelow), (gateFractionAbove, .gateFractionAbove),
                                 (contributionRatioMean, .contributionRatioMean),
                                 (tableGradientShare, .tableGradientShare),
                                 (valueWeightNorm, .valueWeightNorm), (keyWeightNorm, .keyWeightNorm)] {
                try EngramResults.encodeFinite(value, forKey: key, in: &c, nonFinite: &nonFinite)
            }
            try c.encode(tableGradientShareTrainerStep, forKey: .tableGradientShareTrainerStep)
            try c.encode(heads, forKey: .heads)
            try c.encode(nonFinite, forKey: .nonFinite)
        }
    }

    struct Head: Encodable, Sendable, Equatable {
        let rows: Int
        let windowRowsUsedFraction: Double
        /// Since this process's run started (`since_start` on the log line).
        let sinceStartRowsUsedFraction: Double
        let rowNormP50: Double?
        let rowNormP99: Double?
        let rowNormMax: Double?
        let nonFiniteRows: Int?

        enum CodingKeys: String, CodingKey {
            case rows
            case windowRowsUsedFraction = "window_rows_used_fraction"
            case sinceStartRowsUsedFraction = "since_start_rows_used_fraction"
            case rowNormP50 = "row_norm_p50"
            case rowNormP99 = "row_norm_p99"
            case rowNormMax = "row_norm_max"
            case nonFiniteRows = "non_finite_rows"
            case nonFinite = "non_finite"
        }

        /// As `Branch`'s: a non-finite value is `null` and listed in
        /// `non_finite`.
        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            var nonFinite: [String] = []
            try c.encode(rows, forKey: .rows)
            for (value, key) in [(windowRowsUsedFraction as Double?, CodingKeys.windowRowsUsedFraction),
                                 (sinceStartRowsUsedFraction, .sinceStartRowsUsedFraction), (rowNormP50, .rowNormP50),
                                 (rowNormP99, .rowNormP99), (rowNormMax, .rowNormMax)] {
                try EngramResults.encodeFinite(value, forKey: key, in: &c, nonFinite: &nonFinite)
            }
            try c.encode(nonFiniteRows, forKey: .nonFiniteRows)
            try c.encode(nonFinite, forKey: .nonFinite)
        }
    }

    /// Encodes `value` under `key`, or `null` when it is nil or not finite;
    /// a non-finite value's key is appended to `nonFinite`.
    fileprivate static func encodeFinite<Key: CodingKey>(
        _ value: Double?, forKey key: Key, in container: inout KeyedEncodingContainer<Key>, nonFinite: inout [String]
    ) throws {
        if let value, !value.isFinite {
            nonFinite.append(key.stringValue)
            try container.encodeNil(forKey: key)
        } else {
            try container.encode(value, forKey: key)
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
                    tableGradientShare: branch.window.gradientShare?.share,
                    tableGradientShareTrainerStep: branch.window.gradientShare?.trainerStep,
                    valueWeightNorm: branch.tables?.valueWeightNorm,
                    keyWeightNorm: branch.tables?.keyWeightNorm,
                    heads: branch.window.heads.enumerated().map { index, usage in
                        let norms = branch.tables?.heads[index]
                        return Head(
                            rows: usage.rows,
                            windowRowsUsedFraction: usage.windowFraction,
                            sinceStartRowsUsedFraction: usage.runFraction,
                            rowNormP50: norms?.p50, rowNormP99: norms?.p99, rowNormMax: norms?.max,
                            nonFiniteRows: norms?.nonFiniteRows)
                    })
            }))
    }
}
