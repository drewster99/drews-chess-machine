import Foundation

// Rules 15–19 (`engram_*`): the Engram memory branches' warning signs
// (Engram plan, "Warning signs (health rules)"). Each reads only the step
// line's `EngramStepObservation`, which only a model with Engram produces, so
// on every other model each rule has no data and never fires. Thresholds are
// `TrainingHealthThresholds.engram*`, provisional until the smoke run
// measures normal values. Like every rule, an assessment is a pure function
// of the observation (and, for rule 15, the config's learning gate); the
// evaluator's transition adds sustain and hysteresis.
extension TrainingHealthEvaluator {

    /// Rule 15 (`engram_memory_ignored`): past the learning gate (warmup +
    /// `training_health_learning_grace_steps`, the grace rule 4 uses), a
    /// branch whose window gate mean is below the raise level, or whose value
    /// projection norm still is, never engaged its memory. Warning only.
    /// Clears when every branch is at or above both clear levels.
    func assessEngramMemoryIgnored(_ observation: TrainingHealthObservation,
                                   config: TrainingHealthConfig) -> Assessment {
        guard let engram = observation.engram else { return .noData }
        guard observation.trainerStep >= config.learningGateTrainerStep else {
            return .hold(value: "gate=\(config.learningGateTrainerStep)", detail: "")
        }
        var readings: [String] = []
        var ignored: [String] = []
        var everyBranchClear = true
        for branch in engram.branches {
            let gateMean = branch.window.gate?.mean
            let valueNorm = branch.tables?.valueWeightNorm
            guard gateMean != nil || valueNorm != nil else {
                everyBranchClear = false
                continue
            }
            readings.append("\(branch.window.branch):gate=\(gateMean.map { Self.fixed($0, 4) } ?? TrainingHealthLog.notMeasured)"
                + ",valueNorm=\(valueNorm.map(Self.significant) ?? TrainingHealthLog.notMeasured)")
            let gateLow = gateMean.map { $0 < TrainingHealthThresholds.engramMemoryIgnoredGateMean } ?? false
            let valueLow = valueNorm.map { $0 < TrainingHealthThresholds.engramMemoryIgnoredValueNorm } ?? false
            if gateLow || valueLow { ignored.append(branch.window.branch) }
            let gateClear = gateMean.map { $0 >= TrainingHealthThresholds.engramMemoryIgnoredClearGateMean } ?? false
            let valueClear = valueNorm.map { $0 >= TrainingHealthThresholds.engramMemoryIgnoredClearValueNorm } ?? false
            if !(gateClear && valueClear) { everyBranchClear = false }
        }
        guard !readings.isEmpty else { return .noData }
        let value = readings.joined(separator: ";")
        if !ignored.isEmpty {
            return .raise(
                severity: .warning, value: value,
                threshold: "gate<\(Self.plain(TrainingHealthThresholds.engramMemoryIgnoredGateMean))"
                    + "|valueNorm<\(Self.plain(TrainingHealthThresholds.engramMemoryIgnoredValueNorm))",
                detail: "branches=\(ignored.joined(separator: ","))", count: ignored.count)
        }
        return everyBranchClear ? .clear(value: value, detail: "") : .hold(value: value, detail: "")
    }

    /// Rule 16 (`engram_memory_dominant`): the largest branch window mean of
    /// ‖α·v‖ / ‖h‖ above the raise level — the memory louder than the trunk
    /// it is added to — sustained (`engramSustainedRaise`). Warning only.
    func assessEngramMemoryDominant(_ engram: EngramStepObservation?) -> Assessment {
        guard let engram else { return .noData }
        let ratios = engram.branches.compactMap { branch in
            branch.window.gate.map { (branch: branch.window.branch, ratio: $0.contributionRatio) }
        }
        guard let loudest = ratios.max(by: { $0.ratio < $1.ratio }) else { return .noData }
        let value = "contrib=\(Self.fixed(loudest.ratio, 4))"
        let detail = "branch=\(loudest.branch)"
        if loudest.ratio > TrainingHealthThresholds.engramMemoryDominantRaise {
            return .raise(
                severity: .warning, value: value,
                threshold: "contrib>\(Self.plain(TrainingHealthThresholds.engramMemoryDominantRaise))",
                detail: detail, count: nil)
        }
        if loudest.ratio < TrainingHealthThresholds.engramMemoryDominantClear {
            return .clear(value: value, detail: detail)
        }
        return .hold(value: value, detail: detail)
    }

    /// Rule 17 (`engram_table_runaway`): any non-finite row norm (a table
    /// holding an infinity or NaN) is critical; a table whose largest row
    /// norm is at or above `engramTableRunawayRatio` × its starting scale
    /// (std·√width) is a warning. A zero-initialized table has no starting
    /// scale, so only the non-finite arm judges it. Clears with every value
    /// finite and every ratio below the clear ratio.
    func assessEngramTableRunaway(_ engram: EngramStepObservation?) -> Assessment {
        guard let engram else { return .noData }
        var nonFiniteRows = 0
        var largest: (table: String, ratio: Double)?
        var anyTable = false
        for branch in engram.branches {
            guard let tables = branch.tables else { continue }
            anyTable = true
            for (head, summary) in tables.heads.enumerated() {
                nonFiniteRows += summary.nonFiniteRows
                guard let maximum = summary.max, let scale = branch.initialRowNormScales[head], scale > 0 else {
                    continue
                }
                let ratio = maximum / scale
                if largest.map({ ratio > $0.ratio }) ?? true {
                    largest = ("\(branch.window.branch).table\(head)", ratio)
                }
            }
        }
        guard anyTable else { return .noData }
        let value = "maxRatio=\(largest.map { Self.fixed($0.ratio, 2) } ?? TrainingHealthLog.notMeasured)"
            + " nonFiniteRows=\(nonFiniteRows)"
        let detail = largest.map { "table=\($0.table)" } ?? ""
        if nonFiniteRows > 0 {
            return .raise(severity: .critical, value: value, threshold: "nonFiniteRows>0", detail: detail,
                          count: nonFiniteRows)
        }
        if let largest, largest.ratio >= TrainingHealthThresholds.engramTableRunawayRatio {
            return .raise(
                severity: .warning, value: value,
                threshold: "maxRowNorm>=\(Self.plain(TrainingHealthThresholds.engramTableRunawayRatio))xinit",
                detail: detail, count: nil)
        }
        if (largest?.ratio ?? 0) < TrainingHealthThresholds.engramTableRunawayClearRatio {
            return .clear(value: value, detail: detail)
        }
        return .hold(value: value, detail: detail)
    }

    /// Rule 18 (`engram_gradient_dominance`): the tables' share of the
    /// squared global gradient norm (window means, every branch's tables
    /// together) above the raise level, sustained (`engramSustainedRaise`):
    /// the global clip, which the tables are part of (owner decision E7),
    /// then scales the trunk's gradient down for them. Warning only.
    func assessEngramGradientDominance(_ engram: EngramStepObservation?) -> Assessment {
        guard let engram else { return .noData }
        let shares = engram.branches.compactMap { $0.window.gradientShare?.mean }
        guard !shares.isEmpty else { return .noData }
        let total = shares.reduce(0, +)
        let value = "tableGradSqShare=\(Self.fixed(total, 4))"
        if total > TrainingHealthThresholds.engramGradientDominanceRaise {
            return .raise(
                severity: .warning, value: value,
                threshold: "share>\(Self.plain(TrainingHealthThresholds.engramGradientDominanceRaise))",
                detail: "", count: nil)
        }
        if total < TrainingHealthThresholds.engramGradientDominanceClear {
            return .clear(value: value, detail: "")
        }
        return .hold(value: value, detail: "")
    }

    /// Rule 19 (`engram_index_anomaly`), per head over the window's lookups:
    /// - critical when any lookup fell outside the table, or when the
    ///   distinct rows touched are below `engramIndexAnomalyKeyFloorFraction`
    ///   × min(the feature set's distinct keys per position, rows) — every
    ///   position alone gives a head that many distinct keys, so no correct
    ///   hash lands them on so few rows;
    /// - warning when they are below `engramIndexAnomalyDistinctFraction` ×
    ///   min(lookups, rows) — indices confined to a small part of the table.
    /// Clears when no head meets either. The value names the head with the
    /// lowest distinct-to-possible ratio.
    func assessEngramIndexAnomaly(_ engram: EngramStepObservation?) -> Assessment {
        guard let engram else { return .noData }
        struct HeadReading {
            let table: String
            let usage: EngramBranchWindowReading.HeadUsage
            let keyFloor: Double
            let fractionFloor: Double
            var possible: Int { min(usage.windowLookups, usage.rows) }
        }
        var heads: [HeadReading] = []
        for branch in engram.branches {
            for (head, usage) in branch.window.heads.enumerated() where usage.windowLookups > 0 {
                heads.append(HeadReading(
                    table: "\(branch.window.branch).table\(head)", usage: usage,
                    keyFloor: TrainingHealthThresholds.engramIndexAnomalyKeyFloorFraction
                        * Double(min(branch.distinctKeysPerPosition, usage.rows)),
                    fractionFloor: TrainingHealthThresholds.engramIndexAnomalyDistinctFraction
                        * Double(min(usage.windowLookups, usage.rows))))
            }
        }
        guard let worst = heads.min(by: {
            Double($0.usage.windowDistinctRows) / Double($0.possible)
                < Double($1.usage.windowDistinctRows) / Double($1.possible)
        }) else { return .noData }
        let outOfRange = heads.reduce(0) { $0 + $1.usage.windowOutOfRangeLookups }
        let value = "distinct=\(worst.usage.windowDistinctRows) lookups=\(worst.usage.windowLookups)"
            + " rows=\(worst.usage.rows) oob=\(outOfRange)"
        let detail = "table=\(worst.table)"
        let critical = heads.filter { Double($0.usage.windowDistinctRows) < $0.keyFloor }
        if outOfRange > 0 || !critical.isEmpty {
            let named = critical.first ?? worst
            return .raise(
                severity: .critical,
                value: "distinct=\(named.usage.windowDistinctRows) lookups=\(named.usage.windowLookups)"
                    + " rows=\(named.usage.rows) oob=\(outOfRange)",
                threshold: "oob>0|distinct<\(Self.plain(TrainingHealthThresholds.engramIndexAnomalyKeyFloorFraction))"
                    + "xmin(keysPerPosition,rows)",
                detail: "table=\(named.table)", count: nil)
        }
        if let narrow = heads.first(where: { Double($0.usage.windowDistinctRows) < $0.fractionFloor }) {
            return .raise(
                severity: .warning,
                value: "distinct=\(narrow.usage.windowDistinctRows) lookups=\(narrow.usage.windowLookups)"
                    + " rows=\(narrow.usage.rows) oob=0",
                threshold: "distinct<\(Self.plain(TrainingHealthThresholds.engramIndexAnomalyDistinctFraction))"
                    + "xmin(lookups,rows)",
                detail: "table=\(narrow.table)", count: nil)
        }
        return .clear(value: value, detail: detail)
    }
}
