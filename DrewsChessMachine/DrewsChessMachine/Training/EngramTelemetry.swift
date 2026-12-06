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
// the batch looked up (batch × 64 × heads, ≈ 1 ms at batch 4096 and three
// heads), done when the step's update lands; a piece-placement fingerprint
// per position (12 bitboards, one mix each) only until the window has seen
// enough distinct positions (`EngramTelemetryWindow.distinctPositionCap`,
// usually its first few steps). The tables' gradient share is read at the
// step line from the `[DYNAMICS]` sample that line drains (no per-step
// work). Everything else waits for the step line.
//
// One step line is one consistent cut: a batch's lookups are staged in its
// phase 1 and committed together with its gradient sums when its update
// lands (phase 3), and the step line drains the window and reads the tables
// in one turn of the trainer's queue (`ChessTrainer.readEngramStepLineCut`).
// A drain that falls between a step's phase 1 and its landing therefore
// never counts that step's lookups without its update, and the tables it
// reads hold exactly the updates the window counted.

// MARK: Row usage

/// Which rows of each Engram hash head the training batches looked up: one
/// bit per row, a window bitset (since the previous step line) and a start
/// bitset (since this process's training run started, `beginRun`: every
/// path's run start, an exact resume included — the bits are not saved),
/// with their population counts kept as bits are set. 2²⁰ rows are 128 KiB
/// per bitset.
///
/// Why "since the start" rather than since the lineage began: carrying the
/// bits across a resume would put one bitset per head (128 KiB at 2²⁰ rows)
/// into every trainer file, a format change for a reading the window and the
/// snapshot analyzer already give; the log names the field `since_start`
/// so a resumed run's restart at 0 reads as what it is.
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
        /// Distinct rows looked up since this process's run started
        /// (`beginRun`; logged as `since_start`).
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
        /// Fraction of the head's rows looked up since this process's run
        /// started (`since_start`; restarts with every run start, an exact
        /// resume included).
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
    /// (Σ over its tables of ‖g‖² ÷ Σ over every trainable of ‖g‖²) at one
    /// sampled step — the newest step since the previous line that computed
    /// the `[DYNAMICS]` sums (the line's own step on the command-line paths).
    struct GradientShare: Sendable, Equatable {
        let share: Double
        /// The trainer step it was measured at; nil only when read back from
        /// a log written before sampling (owner decision 2026-12-04), whose
        /// `grad_share=` was a window mean over unnamed steps.
        let trainerStep: Int?
    }

    let branch: String
    let heads: [HeadUsage]
    /// The distinct positions the window's lookups came from.
    let distinctPositions: EngramDistinctPositions
    /// nil when the window held no diagnostics step.
    let gate: Gate?
    /// nil when no step since the previous line sampled the sums, or the
    /// newest sample's squared norms were not finite or summed to 0.
    let gradientShare: GradientShare?
}

/// How many distinct positions a window's lookups came from, by piece
/// placement (planes 0–11, all an Engram key reads: `EngramSquareCodes`),
/// counted up to `EngramTelemetryWindow.distinctPositionCap`.
///
/// Why: `engram_index_anomaly`'s coverage floor compares the distinct rows a
/// head touched with the distinct keys that could have reached it. A
/// position gives at most 64 keys (one per square), so a window of P
/// distinct positions offers at most 64·P distinct keys however many
/// lookups it made — a batch of one board repeated looks up thousands of
/// times but can touch only ~64 rows, which is not a defect.
struct EngramDistinctPositions: Sendable, Equatable {
    let count: Int
    /// The count stopped at the cap: the window saw at least `count`.
    let reachedCap: Bool

    /// The most distinct keys these positions can give one head (one per
    /// square). At the cap this is at least every head's row count.
    ///
    /// Saturates at `Int.max` instead of trapping: the value only ever
    /// bounds a `min(rows, lookups, keyBound)`, where "more than `Int` can
    /// hold" and `Int.max` mean the same. Live counts stop at the window's
    /// cap and the log reader refuses `positions` above `lookups / 64`, so
    /// neither reaches it; the saturation keeps a future caller from turning
    /// a bad count into a crash.
    var keyBound: Int {
        let (product, overflow) = count.multipliedReportingOverflow(by: EngramIndexer.squareCount)
        return overflow ? Int.max : product
    }
}

/// The trainer's Engram accumulation between two step lines: pure, no
/// locking (`EngramTelemetryLog` owns one under a lock). Every rule is
/// pinned by `EngramLoggingTests`.
struct EngramTelemetryWindow: Sendable {

    enum RecordError: Error, Equatable, CustomStringConvertible {
        /// The step's gate statistics do not name the configured branches in
        /// order.
        case gateStatisticsBranchMismatch(expected: [String], got: [String])
        /// A table tensor of a branch is not among the trainables.
        case tableTensorNotTrainable(String)
        /// The staged lookups' index array is not `positions × heads × 64`.
        case wrongStagedIndexCount(positions: Int, perPosition: Int, got: Int)
        /// Not one placement fingerprint per staged position.
        case wrongPlacementCount(positions: Int, got: Int)

        var description: String {
            switch self {
            case .gateStatisticsBranchMismatch(let expected, let got):
                return "Engram telemetry: gate statistics for \(got), expected \(expected)"
            case .tableTensorNotTrainable(let name):
                return "Engram telemetry: table tensor \(name) is not a trainable"
            case .wrongStagedIndexCount(let positions, let perPosition, let got):
                return "Engram telemetry: staged \(got) indices, expected \(positions) positions × \(perPosition)"
            case .wrongPlacementCount(let positions, let got):
                return "Engram telemetry: \(got) placement fingerprints for \(positions) positions"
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


    /// One batch's lookups between its phase 1 and the landing of its
    /// update: committed by `recordLandedStep`, replaced (never counted) by
    /// the next stage when its step never landed.
    ///
    /// The placements always travel with the batch. They used to be skipped
    /// when the window being filled had reached its cap at staging time; but
    /// a step line can drain that window between this batch's phase 1 and
    /// its landing, and the batch then lands in a fresh window with lookups
    /// and no positions — the window's distinct positions undercount, and the
    /// index-anomaly coverage floor (bounded by 64 × positions) can hide a
    /// real narrow-coverage warning. They now cost nothing extra to carry:
    /// the indexer writes them while it computes the indices.
    private struct StagedLookups: Sendable {
        let indices: [Int32]
        let positions: Int
        let placements: [UInt64]
    }

    let branches: [BranchLayout]
    let trainableCount: Int
    /// The distinct-position count stops here: ⌈largest head's rows / 64⌉,
    /// where 64 keys per position already reach every head's row count, so
    /// a larger count changes no coverage floor. Bounds the set (2²⁰ rows:
    /// 16,384 fingerprints, 128 KiB).
    let distinctPositionCap: Int
    private(set) var usage: EngramRowUsage
    private var gates: [GateTotals]
    private var staged: StagedLookups?
    private var windowPlacements: Set<UInt64> = []
    /// Training steps whose update landed since the previous drain.
    private(set) var landedSteps = 0

    /// The layout of `configuration`'s branches among `trainableTensorNames`
    /// (the trainables in graph order).
    init(configuration: EngramConfiguration, trainableTensorNames: [String]) throws {
        var indexByName: [String: Int] = [:]
        for (index, name) in trainableTensorNames.enumerated() { indexByName[name] = index }
        var layouts: [BranchLayout] = []
        var rowCounts: [Int] = []
        for branch in configuration.branches {
            let first = rowCounts.count
            rowCounts.append(contentsOf: branch.heads.map(\.rows))
            let tables = try branch.heads.indices.map { head -> Int in
                let name = branch.tableTensorName(head: head)
                guard let index = indexByName[name] else { throw RecordError.tableTensorNotTrainable(name) }
                return index
            }
            layouts.append(BranchLayout(name: branch.name, headPlanes: first..<rowCounts.count,
                                        tableTrainableIndices: tables))
        }
        branches = layouts
        trainableCount = trainableTensorNames.count
        let largestRows = rowCounts.max() ?? 0
        distinctPositionCap = Swift.max(1, (largestRows + EngramIndexer.squareCount - 1) / EngramIndexer.squareCount)
        usage = EngramRowUsage(rowCounts: rowCounts)
        gates = Array(repeating: GateTotals(), count: layouts.count)
    }

    /// Stages one batch's lookups (`[positions, heads, 64]`, the indexer's
    /// layout) and its placement fingerprints, one per position (the
    /// indexer's `placements`). Nothing counts until `recordLandedStep`; a
    /// batch staged before it replaces this one.
    mutating func stageLookups(indices: [Int32], positions: Int, placements: [UInt64]) throws {
        // Compared by division, so no count can overflow the check: the
        // per-position size is the configuration's (heads × 64), small.
        let perPosition = usage.heads.count * EngramIndexer.squareCount
        guard positions >= 0, indices.count % perPosition == 0, indices.count / perPosition == positions else {
            throw RecordError.wrongStagedIndexCount(positions: positions, perPosition: perPosition, got: indices.count)
        }
        guard placements.count == positions else {
            throw RecordError.wrongPlacementCount(positions: positions, got: placements.count)
        }
        staged = StagedLookups(indices: indices, positions: positions, placements: placements)
    }

    /// Drops a staged batch whose step will never land (a step of another
    /// kind runs instead: the random-data benchmark step).
    mutating func discardStagedLookups() {
        staged = nil
    }

    /// One step's update landed: its staged lookups (if any) count.
    mutating func recordLandedStep() throws {
        if let batch = staged {
            staged = nil
            try batch.indices.withUnsafeBufferPointer { try usage.record(indices: $0, positions: batch.positions) }
            for fingerprint in batch.placements where windowPlacements.count < distinctPositionCap {
                windowPlacements.insert(fingerprint)
            }
        }
        landedSteps += 1
    }

    /// Each branch's share of the squared global gradient norm at `sample`'s
    /// step — the `[DYNAMICS]` sample the same step line drained, so the two
    /// lines never describe different steps (owner decision 2026-12-04). nil
    /// per branch without a sample, when the sample's squared norms are not
    /// finite or sum to 0 (undefined; `[DYNAMICS]` reports such steps), or
    /// when the sample's tensors are not this layout's (a code bug).
    func gradientShares(_ sample: TrainingDynamicsSample?) -> [EngramBranchWindowReading.GradientShare?] {
        guard let sample, sample.tensorGradientSquared.count == trainableCount else {
            return Array(repeating: nil, count: branches.count)
        }
        let squared = sample.tensorGradientSquared
        let total = squared.reduce(0.0) { $0 + Double($1) }
        guard total.isFinite, total > 0 else { return Array(repeating: nil, count: branches.count) }
        return branches.map { layout in
            let tables = layout.tableTrainableIndices.reduce(0.0) { $0 + Double(squared[$1]) }
            return tables.isFinite
                ? EngramBranchWindowReading.GradientShare(share: tables / total, trainerStep: sample.trainerStep)
                : nil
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

    /// The window's reading per branch, with the tables' gradient share from
    /// `gradientSample` (the step line's drained `[DYNAMICS]` sample); the
    /// window is then empty (the run's row bits stay).
    mutating func drain(gradientSample: TrainingDynamicsSample?) -> [EngramBranchWindowReading] {
        let shares = gradientShares(gradientSample)
        let distinctPositions = EngramDistinctPositions(
            count: windowPlacements.count, reachedCap: windowPlacements.count >= distinctPositionCap)
        let readings = branches.enumerated().map { branch, layout -> EngramBranchWindowReading in
            let g = gates[branch]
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
                distinctPositions: distinctPositions,
                gate: g.steps > 0
                    ? EngramBranchWindowReading.Gate(
                        steps: g.steps, mean: g.mean / count, standardDeviation: g.standardDeviation / count,
                        fractionBelow: g.fractionBelow / count, fractionAbove: g.fractionAbove / count,
                        contributionRatio: g.contributionRatio / count)
                    : nil,
                gradientShare: shares[branch])
        }
        usage.resetWindow()
        gates = Array(repeating: GateTotals(), count: branches.count)
        windowPlacements.removeAll(keepingCapacity: true)
        landedSteps = 0
        return readings
    }

    /// A new run: the window and the run's row bits start empty.
    mutating func beginRun() {
        usage.resetRun()
        gates = Array(repeating: GateTotals(), count: branches.count)
        staged = nil
        windowPlacements.removeAll(keepingCapacity: true)
        landedSteps = 0
    }
}

/// The trainer's window under a lock: the trainer stages each real batch's
/// lookups in its phase 1 and records the step's landing (lookups and
/// gradient sums) and gate statistics after the update, all on its execution
/// queue; the step line drains it in a turn of that queue
/// (`ChessTrainer.readEngramStepLineCut`). One per trainer of an Engram
/// network, so GUI, corpus replay and train-vs-UCI read the same
/// accumulation.
final class EngramTelemetryLog: @unchecked Sendable {
    private let lock: OSAllocatedUnfairLock<EngramTelemetryWindow>

    init(window: EngramTelemetryWindow) {
        lock = OSAllocatedUnfairLock(initialState: window)
    }

    /// Stages a batch's lookups and placement fingerprints (both from the
    /// indexer's one pass over the batch).
    func stageLookups(indices: [Int32], positions: Int, placements: [UInt64]) throws {
        try lock.withLock { try $0.stageLookups(indices: indices, positions: positions, placements: placements) }
    }

    func discardStagedLookups() {
        lock.withLock { $0.discardStagedLookups() }
    }

    func recordLandedStep() throws {
        try lock.withLock { try $0.recordLandedStep() }
    }

    func recordGateStatistics(_ statistics: [EngramBranchStepStatistics]) throws {
        try lock.withLock { try $0.recordGateStatistics(statistics) }
    }

    func drain(gradientSample: TrainingDynamicsSample?) -> [EngramBranchWindowReading] {
        lock.withLock { $0.drain(gradientSample: gradientSample) }
    }

    /// Steps landed since the previous drain.
    var landedStepsSinceDrain: Int {
        lock.withLock { $0.landedSteps }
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
    /// trainer's queue at step lines only), in the caller's array: the
    /// readback hands its array over (`consuming`), so a table's 4 MiB of
    /// norms is sorted where it was read instead of being copied first, and
    /// the non-finite norms (normally none) are removed in place.
    static func summarize(_ norms: consuming [Float]) -> EngramRowNormSummary {
        let rows = norms.count
        var finite = consume norms
        finite.removeAll { !$0.isFinite }
        let nonFinite = rows - finite.count
        guard !finite.isEmpty else {
            return EngramRowNormSummary(rows: rows, nonFiniteRows: nonFinite, p50: nil, p99: nil, max: nil)
        }
        vDSP.sort(&finite, sortOrder: .ascending)
        return EngramRowNormSummary(
            rows: rows, nonFiniteRows: nonFinite,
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
        /// Distinct keys every position contributes to each head, in head
        /// order: its feature set's `EngramBranchFeatureSet.distinctKeysPerPosition`.
        let distinctKeysPerPositionByHead: [Int]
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
                initialRowNormScales: Self.initialRowNormScales(tableInit: branch.tableInit, heads: branch.heads),
                distinctKeysPerPositionByHead: Self.distinctKeysPerPositionByHead(branch.featureSets.map {
                    (featureSet: $0.featureSet, heads: $0.hash.heads.count)
                }))
        }
    }

    init(trainerStep: Int, branches: [Branch]) {
        self.trainerStep = trainerStep
        self.branches = branches
    }

    /// Each head's `distinctKeysPerPosition`, in branch head order, from its
    /// feature sets in order with their head counts. The one expansion the
    /// live step line and the offline log replay both use.
    static func distinctKeysPerPositionByHead(
        _ sets: [(featureSet: EngramBranchFeatureSet, heads: Int)]
    ) -> [Int] {
        sets.flatMap { Array(repeating: $0.featureSet.distinctKeysPerPosition, count: $0.heads) }
    }

    /// The row norm each head's rows start at under `tableInit`: std·√width
    /// (the expected norm of `width` normal draws) for `normal`, nil for a
    /// zero table, which has no starting scale. The one definition the live
    /// step line and the offline log replay both use.
    static func initialRowNormScales(tableInit: EngramTableInit, heads: [EngramHead]) -> [Double?] {
        heads.map { head in
            switch tableInit {
            case .normal(let std): return Double(std) * Double(head.width).squareRoot()
            case .zero: return nil
            }
        }
    }
}

extension EngramStepObservation.Branch {
    /// A branch whose every head has the same per-position key floor (a
    /// one-feature-set branch): `distinctKeysPerPosition` for each of the
    /// window's heads.
    init(window: EngramBranchWindowReading, tables: EngramBranchTableState?, initialRowNormScales: [Double?],
         distinctKeysPerPosition: Int) {
        self.init(window: window, tables: tables, initialRowNormScales: initialRowNormScales,
                  distinctKeysPerPositionByHead: Array(repeating: distinctKeysPerPosition, count: window.heads.count))
    }
}
