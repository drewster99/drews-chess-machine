import Accelerate
import Foundation
import os

// MARK: - Engram live telemetry
//
// The live half of the Engram plan's telemetry (`documentation/plans-active/
// ENGRAM_MEMORY_PLAN.md`, "Telemetry: live lines and a snapshot analyzer"):
// what the trainer accumulates between two step lines, and what the step
// line reads from the tables themselves. Everything here is an observer: it
// reads indices the trainer already computed, the per-tensor gradient sums
// the optimizer already reports, the gate statistics the training graph
// already reduces, and — on step lines only — one reduction over the table
// variables. It draws nothing, and changes no trainer, optimizer, buffer or
// RNG state (probe isolation).
//
// Cost per training step (real-data steps): one bit test-and-set per index
// the batch looked up (batch × 64 × heads, on the trainer queue in phase 1,
// ≈ 1 ms at batch 4096 and three heads), and one pass over the per-tensor
// gradient sums (a few hundred floats). Everything else waits for the step
// line.

// MARK: Row usage

/// Which rows of each Engram hash head the training batches looked up: one
/// bit per row, a window bitset (since the previous step line) and a run
/// bitset (since the run began), with their population counts kept as bits
/// are set. 2²⁰ rows are 128 KiB per bitset.
///
/// Why bitsets: the question is "which rows", not "how often", and the
/// tables are too big for counters (a 4-byte counter per row would be 4 MiB
/// per head at 2²⁰ rows and say little more on a step line).
struct EngramRowUsage: Sendable, Equatable {

    enum RecordError: Error, Equatable, CustomStringConvertible {
        /// The index array is not `positions × heads × 64` long — a layout
        /// mismatch between the indexer and this tracker (a code bug).
        case wrongIndexCount(expected: Int, got: Int)

        var description: String {
            switch self {
            case .wrongIndexCount(let expected, let got):
                return "Engram row usage: expected \(expected) indices, got \(got)"
            }
        }
    }

    struct Head: Sendable, Equatable {
        let rows: Int
        fileprivate(set) var windowBits: [UInt64]
        fileprivate(set) var runBits: [UInt64]
        /// Distinct rows looked up since the previous step line.
        fileprivate(set) var windowDistinctRows = 0
        /// Distinct rows looked up since the run began.
        fileprivate(set) var runDistinctRows = 0
        /// Lookups (positions × 64) since the previous step line.
        fileprivate(set) var windowLookups = 0
        /// Lookups since the previous step line whose index was outside
        /// `0 ..< rows` — impossible for a correct indexer; counted so the
        /// index-anomaly rule can name it, never stored as a row.
        fileprivate(set) var windowOutOfRangeLookups = 0

        init(rows: Int) {
            precondition(rows > 0, "an Engram head has at least one row")
            self.rows = rows
            let words = (rows + 63) / 64
            windowBits = [UInt64](repeating: 0, count: words)
            runBits = [UInt64](repeating: 0, count: words)
        }
    }

    /// One per index plane: every branch's heads, branch then head order
    /// (`EngramIndexer`'s output layout).
    private(set) var heads: [Head]

    init(rowCounts: [Int]) {
        heads = rowCounts.map(Head.init(rows:))
    }

    /// Marks the rows `positions` positions looked up. `indices` is the
    /// indexer's `[positions, heads, 8, 8]` Int32 layout.
    mutating func record(indices: UnsafeBufferPointer<Int32>, positions: Int) throws {
        let planes = heads.count
        let squares = ChessNetwork.boardSize * ChessNetwork.boardSize
        let expected = positions * planes * squares
        guard indices.count == expected else {
            throw RecordError.wrongIndexCount(expected: expected, got: indices.count)
        }
        for plane in 0..<planes {
            heads[plane].mark(indices: indices, plane: plane, planes: planes, positions: positions, squares: squares)
        }
    }

    /// Starts a new step-line window; the run's bits stay.
    mutating func resetWindow() {
        for plane in heads.indices {
            heads[plane].resetWindow()
        }
    }

    /// Starts a new run: both windows empty.
    mutating func resetRun() {
        heads = heads.map { Head(rows: $0.rows) }
    }
}

private extension EngramRowUsage.Head {
    mutating func mark(indices: UnsafeBufferPointer<Int32>, plane: Int, planes: Int, positions: Int, squares: Int) {
        let rows = self.rows
        var windowDistinct = windowDistinctRows
        var runDistinct = runDistinctRows
        var outOfRange = 0
        windowBits.withUnsafeMutableBufferPointer { window in
            runBits.withUnsafeMutableBufferPointer { run in
                for position in 0..<positions {
                    let base = (position * planes + plane) * squares
                    for square in 0..<squares {
                        let index = Int(indices[base + square])
                        guard index >= 0, index < rows else {
                            outOfRange += 1
                            continue
                        }
                        let word = index >> 6
                        let bit = UInt64(1) << UInt64(index & 63)
                        if window[word] & bit == 0 {
                            window[word] |= bit
                            windowDistinct += 1
                        }
                        if run[word] & bit == 0 {
                            run[word] |= bit
                            runDistinct += 1
                        }
                    }
                }
            }
        }
        windowDistinctRows = windowDistinct
        runDistinctRows = runDistinct
        windowLookups += positions * squares
        windowOutOfRangeLookups += outOfRange
    }

    mutating func resetWindow() {
        for word in windowBits.indices { windowBits[word] = 0 }
        windowDistinctRows = 0
        windowLookups = 0
        windowOutOfRangeLookups = 0
    }
}

// MARK: Window readings

/// One branch's accumulation over one step-line window.
struct EngramBranchWindowReading: Sendable, Equatable {

    struct HeadUsage: Sendable, Equatable {
        let rows: Int
        let windowDistinctRows: Int
        let runDistinctRows: Int
        let windowLookups: Int
        let windowOutOfRangeLookups: Int

        /// Fraction of the head's rows looked up in the window.
        var windowFraction: Double { Double(windowDistinctRows) / Double(rows) }
        /// Fraction of the head's rows looked up since the run began.
        var runFraction: Double { Double(runDistinctRows) / Double(rows) }
    }

    /// Means of the gate statistics over the window's diagnostics steps.
    struct Gate: Sendable, Equatable {
        let steps: Int
        let mean: Double
        let standardDeviation: Double
        let fractionBelow: Double
        let fractionAbove: Double
        let contributionRatio: Double
    }

    /// The branch's tables' share of the squared global gradient norm
    /// (Σ over its tables of ‖g‖² ÷ Σ over every trainable of ‖g‖²) over the
    /// window's optimizer steps: mean and largest.
    struct GradientShare: Sendable, Equatable {
        let steps: Int
        let mean: Double
        let max: Double
    }

    let branch: String
    let heads: [HeadUsage]
    /// nil when the window held no diagnostics step.
    let gate: Gate?
    /// nil when the window held no step with a finite, non-zero gradient.
    let gradientShare: GradientShare?
}

/// The trainer's Engram accumulation between two step lines: pure, no
/// locking (`EngramTelemetryLog` owns one under a lock). Every rule is
/// pinned by `EngramLoggingTests`.
struct EngramTelemetryWindow: Sendable {

    enum RecordError: Error, Equatable, CustomStringConvertible {
        /// The per-tensor gradient sums are not `tensorCount × components`.
        case wrongGradientSumCount(expected: Int, got: Int)
        /// The step's gate statistics do not name the configured branches in
        /// order.
        case gateStatisticsBranchMismatch(expected: [String], got: [String])
        /// A table tensor of a branch is not among the trainables.
        case tableTensorNotTrainable(String)

        var description: String {
            switch self {
            case .wrongGradientSumCount(let expected, let got):
                return "Engram telemetry: expected \(expected) gradient sums, got \(got)"
            case .gateStatisticsBranchMismatch(let expected, let got):
                return "Engram telemetry: gate statistics for \(got), expected \(expected)"
            case .tableTensorNotTrainable(let name):
                return "Engram telemetry: table tensor \(name) is not a trainable"
            }
        }
    }

    /// Where one branch's parts live in the trainer's flat layouts.
    struct BranchLayout: Sendable, Equatable {
        let name: String
        /// Its index planes (`EngramRowUsage.heads` positions).
        let headPlanes: Range<Int>
        /// Its table tensors' positions among the trainables (the order of
        /// the per-tensor gradient sums).
        let tableTrainableIndices: [Int]
    }

    private struct GateTotals: Sendable {
        var steps = 0
        var mean = 0.0
        var standardDeviation = 0.0
        var fractionBelow = 0.0
        var fractionAbove = 0.0
        var contributionRatio = 0.0
    }

    private struct ShareTotals: Sendable {
        var steps = 0
        var sum = 0.0
        var max = 0.0
    }

    let branches: [BranchLayout]
    let trainableCount: Int
    private(set) var usage: EngramRowUsage
    private var gates: [GateTotals]
    private var shares: [ShareTotals]

    /// The layout of `configuration`'s branches among `trainableTensorNames`
    /// (the trainables in graph order).
    init(configuration: EngramConfiguration, trainableTensorNames: [String]) throws {
        var indexByName: [String: Int] = [:]
        for (index, name) in trainableTensorNames.enumerated() { indexByName[name] = index }
        var layouts: [BranchLayout] = []
        var rowCounts: [Int] = []
        for branch in configuration.branches {
            let first = rowCounts.count
            rowCounts.append(contentsOf: branch.hash.heads.map(\.rows))
            let tables = try branch.hash.heads.indices.map { head -> Int in
                let name = branch.tableTensorName(head: head)
                guard let index = indexByName[name] else { throw RecordError.tableTensorNotTrainable(name) }
                return index
            }
            layouts.append(BranchLayout(name: branch.name, headPlanes: first..<rowCounts.count,
                                        tableTrainableIndices: tables))
        }
        branches = layouts
        trainableCount = trainableTensorNames.count
        usage = EngramRowUsage(rowCounts: rowCounts)
        gates = Array(repeating: GateTotals(), count: layouts.count)
        shares = Array(repeating: ShareTotals(), count: layouts.count)
    }

    mutating func recordLookups(indices: UnsafeBufferPointer<Int32>, positions: Int) throws {
        try usage.record(indices: indices, positions: positions)
    }

    /// One optimizer step's per-tensor sums (`TrainingDynamicsSums` order).
    /// A step whose squared norms are not finite, or whose total is 0, adds
    /// nothing (the share is undefined); `[DYNAMICS]` reports such steps.
    mutating func recordGradientSums(_ sums: [Float]) throws {
        let components = TrainingDynamicsSums.componentCount
        let expected = trainableCount * components
        guard sums.count == expected else {
            throw RecordError.wrongGradientSumCount(expected: expected, got: sums.count)
        }
        var total = 0.0
        for tensor in 0..<trainableCount {
            total += Double(sums[tensor * components + TrainingDynamicsSums.gradientSquared])
        }
        guard total.isFinite, total > 0 else { return }
        for (branch, layout) in branches.enumerated() {
            var tables = 0.0
            for tensor in layout.tableTrainableIndices {
                tables += Double(sums[tensor * components + TrainingDynamicsSums.gradientSquared])
            }
            guard tables.isFinite else { continue }
            let share = tables / total
            shares[branch].steps += 1
            shares[branch].sum += share
            shares[branch].max = Swift.max(shares[branch].max, share)
        }
    }

    /// One diagnostics step's gate statistics, one per branch in order.
    mutating func recordGateStatistics(_ statistics: [EngramBranchStepStatistics]) throws {
        guard statistics.map(\.branch) == branches.map(\.name) else {
            throw RecordError.gateStatisticsBranchMismatch(
                expected: branches.map(\.name), got: statistics.map(\.branch))
        }
        for (branch, s) in statistics.enumerated() {
            gates[branch].steps += 1
            gates[branch].mean += s.gateMean
            gates[branch].standardDeviation += s.gateStandardDeviation
            gates[branch].fractionBelow += s.gateFractionBelow
            gates[branch].fractionAbove += s.gateFractionAbove
            gates[branch].contributionRatio += s.contributionRatioMean
        }
    }

    /// The window's reading per branch; the window is then empty (the run's
    /// row bits stay).
    mutating func drain() -> [EngramBranchWindowReading] {
        let readings = branches.enumerated().map { branch, layout -> EngramBranchWindowReading in
            let g = gates[branch]
            let s = shares[branch]
            let count = Double(g.steps)
            return EngramBranchWindowReading(
                branch: layout.name,
                heads: layout.headPlanes.map { plane in
                    let head = usage.heads[plane]
                    return EngramBranchWindowReading.HeadUsage(
                        rows: head.rows, windowDistinctRows: head.windowDistinctRows,
                        runDistinctRows: head.runDistinctRows, windowLookups: head.windowLookups,
                        windowOutOfRangeLookups: head.windowOutOfRangeLookups)
                },
                gate: g.steps > 0
                    ? EngramBranchWindowReading.Gate(
                        steps: g.steps, mean: g.mean / count, standardDeviation: g.standardDeviation / count,
                        fractionBelow: g.fractionBelow / count, fractionAbove: g.fractionAbove / count,
                        contributionRatio: g.contributionRatio / count)
                    : nil,
                gradientShare: s.steps > 0
                    ? EngramBranchWindowReading.GradientShare(steps: s.steps, mean: s.sum / Double(s.steps), max: s.max)
                    : nil)
        }
        usage.resetWindow()
        gates = Array(repeating: GateTotals(), count: branches.count)
        shares = Array(repeating: ShareTotals(), count: branches.count)
        return readings
    }

    /// A new run: the window and the run's row bits start empty.
    mutating func beginRun() {
        usage.resetRun()
        gates = Array(repeating: GateTotals(), count: branches.count)
        shares = Array(repeating: ShareTotals(), count: branches.count)
    }
}

/// The trainer's window under a lock: the trainer records on its execution
/// queue (lookups in a step's phase 1, gradient sums and gate statistics
/// after the step); each path's step-line code drains it. One per trainer
/// of an Engram network, so GUI, corpus replay and train-vs-UCI read the
/// same accumulation.
final class EngramTelemetryLog: @unchecked Sendable {
    private let lock: OSAllocatedUnfairLock<EngramTelemetryWindow>

    init(window: EngramTelemetryWindow) {
        lock = OSAllocatedUnfairLock(initialState: window)
    }

    /// `withLockUnchecked`: the buffer is only read, inside the lock, while
    /// the caller's array is alive (the caller holds it across the call).
    func recordLookups(indices: UnsafeBufferPointer<Int32>, positions: Int) throws {
        try lock.withLockUnchecked { try $0.recordLookups(indices: indices, positions: positions) }
    }

    func recordGradientSums(_ sums: [Float]) throws {
        try lock.withLock { try $0.recordGradientSums(sums) }
    }

    func recordGateStatistics(_ statistics: [EngramBranchStepStatistics]) throws {
        try lock.withLock { try $0.recordGateStatistics(statistics) }
    }

    func drain() -> [EngramBranchWindowReading] {
        lock.withLock { $0.drain() }
    }

    func beginRun() {
        lock.withLock { $0.beginRun() }
    }
}

// MARK: Table state (step lines only)

/// The distribution of one table's row norms ‖row‖₂: nearest-rank p50 and
/// p99 and the largest, over the finite norms; non-finite norms (a row
/// holding an infinity or NaN, or one whose squares overflow fp32) are
/// counted apart.
struct EngramRowNormSummary: Sendable, Equatable {
    let rows: Int
    let nonFiniteRows: Int
    /// nil when no row norm is finite.
    let p50: Double?
    let p99: Double?
    let max: Double?

    /// One sort of the finite norms (vDSP; ≈ 20 ms for 2²⁰ rows, on the
    /// trainer's queue at step lines only).
    static func summarize(_ norms: [Float]) -> EngramRowNormSummary {
        var finite = norms.filter(\.isFinite)
        let nonFinite = norms.count - finite.count
        guard !finite.isEmpty else {
            return EngramRowNormSummary(rows: norms.count, nonFiniteRows: nonFinite, p50: nil, p99: nil, max: nil)
        }
        vDSP.sort(&finite, sortOrder: .ascending)
        return EngramRowNormSummary(
            rows: norms.count, nonFiniteRows: nonFinite,
            p50: nearestRank(sorted: finite, quantile: 0.5),
            p99: nearestRank(sorted: finite, quantile: 0.99),
            max: finite.last.map(Double.init))
    }

    /// The smallest value with at least `quantile` of the values at or
    /// below it (nearest-rank definition). `sorted` is ascending, non-empty.
    static func nearestRank(sorted: [Float], quantile: Double) -> Double {
        let rank = Int((quantile * Double(sorted.count)).rounded(.up))
        return Double(sorted[Swift.min(sorted.count, Swift.max(1, rank)) - 1])
    }
}

/// One branch's tables and projections as the step line reads them.
struct EngramBranchTableState: Sendable, Equatable {
    let branch: String
    /// One per head, in head order.
    let heads: [EngramRowNormSummary]
    /// ‖W_V‖ (Frobenius) of the value projection.
    let valueWeightNorm: Double
    /// ‖W_K‖ of the key projection; nil for gate `none` (no key).
    let keyWeightNorm: Double?
}

// MARK: Step observation

/// One step line's view of every Engram branch: the window's accumulation,
/// the tables' state, and what the configuration says to judge them by. The
/// `[ENGRAM] step` lines, the five Engram health rules and results.json's
/// `engram.latest` all read it.
struct EngramStepObservation: Sendable, Equatable {

    struct Branch: Sendable, Equatable {
        let window: EngramBranchWindowReading
        /// nil when the table read failed (logged); the rules that need it
        /// then have no data.
        let tables: EngramBranchTableState?
        /// The row norm a row starts at, per head (`table_init` normal:
        /// std·√width, the expected norm of `width` normal draws); nil per
        /// head for a zero-initialized table, which has no starting scale.
        let initialRowNormScales: [Double?]
        /// Distinct keys every position contributes to a head
        /// (`EngramBranchFeatureSet.distinctKeysPerPosition`).
        let distinctKeysPerPosition: Int
    }

    let trainerStep: Int
    let branches: [Branch]

    /// Pairs each branch's window reading with its table state and the
    /// configuration's scales. `tables` is nil when the read failed.
    init(trainerStep: Int, configuration: EngramConfiguration,
         windows: [EngramBranchWindowReading], tables: [EngramBranchTableState]?) {
        precondition(windows.map(\.branch) == configuration.branches.map(\.name),
                     "Engram window readings must name the configured branches in order")
        if let tables {
            precondition(tables.map(\.branch) == configuration.branches.map(\.name),
                         "Engram table states must name the configured branches in order")
        }
        self.trainerStep = trainerStep
        self.branches = configuration.branches.enumerated().map { index, branch in
            Branch(
                window: windows[index],
                tables: tables?[index],
                initialRowNormScales: branch.hash.heads.map { head in
                    switch branch.tableInit {
                    case .normal(let std): return Double(std) * Double(head.width).squareRoot()
                    case .zero: return nil
                    }
                },
                distinctKeysPerPosition: branch.featureSet.distinctKeysPerPosition)
        }
    }

    init(trainerStep: Int, branches: [Branch]) {
        self.trainerStep = trainerStep
        self.branches = branches
    }
}
