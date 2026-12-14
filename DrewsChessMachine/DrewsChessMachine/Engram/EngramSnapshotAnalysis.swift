//
//  EngramSnapshotAnalysis.swift
//  DrewsChessMachine
//
//  The CPU arithmetic of `--analyze-engram` (Engram plan, "Telemetry: live
//  lines and a snapshot analyzer"): row-norm distributions and drift from the
//  initial values, the collision picture of a position sample, the singular
//  values of the projections, and the gate statistics. Pure: values in,
//  numbers out. `EngramSnapshotAnalyzer` loads the file, runs the network and
//  calls these; every function here is long synchronous work for big tables,
//  so callers run it on a dispatch queue, never in a Swift task.
//

import Foundation

// MARK: - Distributions

/// Mean and nearest-rank quantiles of a set of values (finite values only;
/// the non-finite ones are counted).
struct EngramDistribution: Sendable, Equatable {
    let count: Int
    let nonFinite: Int
    let mean: Double?
    let p10: Double?
    let p50: Double?
    let p90: Double?
    let p99: Double?
    let max: Double?

    init(_ values: [Double]) {
        var finite = values.filter(\.isFinite)
        nonFinite = values.count - finite.count
        count = values.count
        guard !finite.isEmpty else {
            mean = nil; p10 = nil; p50 = nil; p90 = nil; p99 = nil; max = nil
            return
        }
        finite.sort()
        mean = finite.reduce(0, +) / Double(finite.count)
        p10 = Self.nearestRank(finite, 0.10)
        p50 = Self.nearestRank(finite, 0.50)
        p90 = Self.nearestRank(finite, 0.90)
        p99 = Self.nearestRank(finite, 0.99)
        max = finite.last
    }

    /// Same rule as `EngramRowNormSummary.nearestRank` (the live step line's
    /// quantiles), so a snapshot's p50 / p99 read like the live ones.
    static func nearestRank(_ sorted: [Double], _ quantile: Double) -> Double {
        let rank = Int((quantile * Double(sorted.count)).rounded(.up))
        return sorted[Swift.min(sorted.count, Swift.max(1, rank)) - 1]
    }

    var jsonObject: [String: Any] {
        ["count": count, "non_finite": nonFinite, "mean": json(mean), "p10": json(p10), "p50": json(p50),
         "p90": json(p90), "p99": json(p99), "max": json(max)]
    }
}

/// A JSON value for an optional number: the number, or `null` (never a
/// missing key, so a reader tells "not measured" from "not written").
func json(_ value: Double?) -> Any { value.map { $0 as Any } ?? NSNull() }
func json(_ value: Int?) -> Any { value.map { $0 as Any } ?? NSNull() }
func json(_ value: String?) -> Any { value.map { $0 as Any } ?? NSNull() }

// MARK: - Initial values

/// Whether a file's tables can be rebuilt exactly as they started.
///
/// A table's initial values are `WeightInitScheme.engramTableStoredValues`
/// of an init seed and the table's name, narrowed to the table's graph dtype
/// (what the variable held, and what the trainer's fp32 masters were seeded
/// from) — the one draw function the network builder, `--new-model` and a
/// graft's fresh target (`GraftFreshTarget`, a seeded network build) all use.
/// The seed is found in one of two records:
///
/// - a minted run's lineage `rng.init_seed`, set on a run that started from
///   fresh weights and carried by every later record of that run: every
///   table (`rebuildable`);
/// - a grafted lineage's newest graft operation in `derivation_history`
///   (carried verbatim by every later save): its `init_seed` for the tables
///   it drew fresh (`per_tensor_init`), table by table (`graft`). A table
///   the graft copied from its source started as the source lineage's, which
///   this file does not describe (the source's table init and name may
///   differ), so it is unrecorded with that explanation.
/// - a graft of a trainer-state file (owner decision 2026-12-04: its
///   derivation record carries `trainer_state`) keeps the run's record, so
///   it happened after the run's `rng.init_seed` and wins over it for the
///   tables it drew. Its copied tables are the run's own (every tensor keeps
///   its name and the source's branches are unchanged), so their start is
///   what the record says without that graft: the same rules over the
///   history before it, with the run's init seed.
///
/// Anything else — no record, no init seed and no graft (a branch, derive or
/// copy), or a scheme this build does not draw — is `unrecorded`, and
/// nothing is guessed.
enum EngramInitialValues: Sendable, Equatable {
    /// `drawnUnder`: the model compute dtype the run's tables were drawn
    /// (and narrowed) under — the mint's recorded precision (lineage schema
    /// 8, `ModelInitRecord.computeDataType`), else the source architecture of
    /// the first derive that carried the run's trainer state (a later
    /// precision derive changes the file's dtype, not the tables' drawn
    /// values). nil = neither records it: the file's own, which
    /// `EngramTableInitialOrigin.judged(storage:fileComputeDataType:)` trusts
    /// only where no widening can have hidden a narrow draw.
    case rebuildable(initSeed: UInt64, drawnUnder: ComputeDataType? = nil)
    indirect case graft(EngramGraftedTables)
    case unrecorded(reason: String)

    static func resolve(_ provenance: ModelCheckpointFile.SafetensorsProvenance?) -> EngramInitialValues {
        guard let provenance else {
            return .unrecorded(reason: "a legacy .dcmmodel file carries no lineage record")
        }
        guard let record = provenance.lineage.record else {
            return .unrecorded(reason: "the file has no lineage record (written before lineage existed)")
        }
        // The run seed through branches (`WeightsInitialization`): a run that
        // branched from a minted model records its draw only in ancestry.
        // Only without a derivation history: after a graft, the tables'
        // origins are the graft's (copied or drawn under its seed), which the
        // graft rules below resolve from the history; an ancestor's seed
        // would rebuild copied tables from the wrong seed.
        let runInitialization = record.derivationHistory.isEmpty
            ? WeightsInitialization.runInitialization(
                ownInitialization: record.rng.initialization, ancestry: record.ancestry).record
            : record.rng.initialization
        return resolve(runInitialization: runInitialization, history: record.derivationHistory)
    }

    /// The rules above over a run's init record and a derivation history
    /// (oldest first). A graft that carried the run's trainer state is
    /// newer than the run's initialization, so it is judged first.
    static func resolve(runInitialization: ModelInitRecord?,
                        history: [ModelDerivation.DerivationRecord]) -> EngramInitialValues {
        // The run's tables were drawn under the architecture the first
        // trainer-state-carrying derive started from (every later one keeps
        // the run's record, so the whole history is after the draw); a
        // precision derive since then changed what a `model_compute_dtype`
        // table is stored as, but not its values, which stay the narrowed
        // draw. nil when no such derive exists: the file's own dtype.
        let drawnUnder: ComputeDataType?
        if let first = history.first(where: { $0.trainerState != nil }), let state = first.trainerState {
            do {
                drawnUnder = try state.decodedSourceArchitecture().computeDataType
            } catch {
                return .unrecorded(reason: "derive \(first.modelID)'s recorded source architecture is unreadable "
                    + "(\(error)), so the precision the run's tables were drawn under is unknown")
            }
        } else {
            drawnUnder = nil
        }
        return resolve(runInitialization: runInitialization, history: history, drawnUnder: drawnUnder)
    }

    private static func resolve(runInitialization: ModelInitRecord?, history: [ModelDerivation.DerivationRecord],
                                drawnUnder: ComputeDataType?) -> EngramInitialValues {
        if let newest = EngramGraftedTables.newestGraft(in: history), history[newest.record].trainerState != nil {
            let before = resolve(runInitialization: runInitialization, history: Array(history[..<newest.record]),
                                 drawnUnder: drawnUnder)
            return EngramGraftedTables.resolve(history: history, carriedRunStart: before)
        }
        if let initialization = runInitialization {
            guard initialization.scheme == WeightInitScheme.current else {
                return .unrecorded(reason: "init scheme \(initialization.scheme) is not one this build draws "
                    + "(\(WeightInitScheme.current))")
            }
            // The mint's recorded precision is the one the tables were drawn
            // and narrowed under, whatever a later file or derive states.
            return .rebuildable(initSeed: initialization.initSeed,
                                drawnUnder: initialization.computeDataType.value ?? drawnUnder)
        }
        return EngramGraftedTables.resolve(history: history)
    }

    /// Where table `tensorName`'s initial values come from; `storage` is its
    /// branch's table storage policy (whether a tower precision change moved
    /// the table's precision).
    func origin(ofTable tensorName: String, storage: EngramStorage) -> EngramTableInitialOrigin {
        switch self {
        case .rebuildable(let initSeed, let drawnUnder): return .drawn(initSeed: initSeed, drawnUnder: drawnUnder)
        case .graft(let grafted): return grafted.origin(ofTable: tensorName, storage: storage)
        case .unrecorded(let reason): return .unrecorded(reason: reason)
        }
    }

    /// The initial values of table `spec` of `branch` in a model of
    /// `modelComputeDataType`, as the variable held them (fp32 numbers).
    static func tableValues(initSeed: UInt64, spec: WeightTensorSpec, branch: EngramBranch,
                            modelComputeDataType: ComputeDataType) throws -> [Float] {
        let drawn = try WeightInitScheme.engramTableStoredValues(initSeed: initSeed, spec: spec, tableInit: branch.tableInit)
        let dataType = ChessNetwork.mpsDataType(
            for: branch.storage.tableDataType(modelComputeDataType: modelComputeDataType))
        return ChessNetwork.decodeWeightData(ChessNetwork.makeWeightData(drawn, dataType: dataType), dataType: dataType)
    }
}

/// One table's initial values: drawn under a known init seed (rebuilt
/// exactly), or unrecorded with the reason.
enum EngramTableInitialOrigin: Sendable, Equatable {
    /// `drawnUnder`: the model compute dtype the table was drawn and
    /// narrowed under when the record states it; nil = the file's own
    /// (`EngramInitialValues.rebuildable`).
    case drawn(initSeed: UInt64, drawnUnder: ComputeDataType? = nil)
    case unrecorded(reason: String)

    /// This origin for a table of `storage` in a file computing in
    /// `fileComputeDataType`, with the one case its own record cannot settle
    /// made unrecorded: a draw whose precision nothing records (`drawnUnder`
    /// nil), in a table stored at the model's compute dtype, in an fp32 file.
    /// Such a file may hold a bf16 / fp16 mint loaded as fp32 (Load as
    /// Float32 widens and records no derive), whose tables hold the narrowed
    /// draw; rebuilding the fp32 draw would show every untouched row as
    /// moved. A narrow file cannot hide a wider mint (only a derive narrows,
    /// and the record states one), and an `fp32`-stored table is fp32 under
    /// every tower precision, so both rebuild as before.
    func judged(storage: EngramStorage, fileComputeDataType: ComputeDataType) -> EngramTableInitialOrigin {
        guard case .drawn(_, nil) = self, storage == .modelComputeDtype, fileComputeDataType == .float32 else {
            return self
        }
        return .unrecorded(reason: "the precision the table was drawn in is not recorded (a record before lineage schema "
            + "\(LineageRecord.initStartFactsRequiredFromSchema)), and an fp32 file may hold a narrower mint's "
            + "rounded draw (Load as Float32)")
    }
}

/// A grafted lineage's tables, judged table by table from the newest graft
/// operation in the record's `derivation_history` and the operations after
/// it (`ModelDerivation.OperationRecord`; history is oldest first).
struct EngramGraftedTables: Sendable, Equatable {
    /// The model the graft made, and the source it grafted from.
    let graftModelID: String
    let sourceModelID: String
    /// The graft's init seed; nil when its record states none that parses
    /// (no table can then be rebuilt, and each says why).
    let initSeed: UInt64?
    let initRuleVersion: String?
    /// Target tensor → how the graft initialized it (`per_tensor_init`).
    let perTensorInit: [String: String]
    /// Target tensor → the source tensor it was copied from.
    let copiedFrom: [String: String]
    /// Later operations that rewrote a tensor or changed what a table's
    /// stored values are (its dtype, the branch): tensor or `*` → reason.
    let laterChanges: [Later]
    /// For a graft that carried its source's trainer state (the run's
    /// record continues through it): how the run's tables started without
    /// this graft, which its copied tables keep. nil for every other graft,
    /// whose copied tables started in a source lineage this file does not
    /// describe.
    var carriedRunStart: EngramInitialValues? = nil

    struct Later: Sendable, Equatable {
        let modelID: String
        let operation: String
        let rewrittenTensors: [String]
        /// The changed architecture fields that bear on a table's stored
        /// values: the compute dtype (a `model_compute_dtype` table's
        /// storage), the Engram configuration, or every field (`*`).
        let tableRelevantFields: [String]
    }

    /// The architecture fields whose change makes a graft-time draw no
    /// longer the table's starting values as this file holds them.
    static let tableRelevantFields: Set<String> = [
        "*", NetworkArchitecture.CodingKeys.computeDataType.rawValue, NetworkArchitecture.CodingKeys.engram.rawValue,
    ]

    /// The newest graft operation in `history` (oldest first), as indices
    /// of its derivation record and of the operation in it.
    static func newestGraft(in history: [ModelDerivation.DerivationRecord]) -> (record: Int, operation: Int)? {
        var graftIndex: (record: Int, operation: Int)?
        for (r, record) in history.enumerated() {
            for (o, operation) in record.operations.enumerated() where operation.operation == ModelDerivation.graftOperationName {
                graftIndex = (r, o)
            }
        }
        return graftIndex
    }

    /// The tables of `history`'s newest graft, for a record with no run
    /// init seed of its own.
    static func resolve(history: [ModelDerivation.DerivationRecord]) -> EngramInitialValues {
        resolve(history: history, carriedRunStart: nil)
    }

    /// `carriedRunStart`: see the property; nil unless the newest graft
    /// carried trainer state.
    static func resolve(history: [ModelDerivation.DerivationRecord],
                        carriedRunStart: EngramInitialValues?) -> EngramInitialValues {
        guard let graftIndex = newestGraft(in: history) else {
            return .unrecorded(reason: "the lineage record has no init seed and no graft (the run started from another "
                + "file's weights: a branch, derive or copy)")
        }
        let record = history[graftIndex.record]
        let graft = record.operations[graftIndex.operation]
        var copiedFrom: [String: String] = [:]
        for entry in graft.copiedTensors ?? [] {
            // `target`, or `source -> target` when renamed.
            let parts = entry.components(separatedBy: " -> ")
            if parts.count == 2 { copiedFrom[parts[1]] = parts[0] } else { copiedFrom[entry] = entry }
        }
        var later: [Later] = []
        for (r, laterRecord) in history.enumerated() where r >= graftIndex.record {
            for (o, operation) in laterRecord.operations.enumerated()
            where r > graftIndex.record || o > graftIndex.operation {
                later.append(Later(
                    modelID: laterRecord.modelID, operation: operation.operation,
                    rewrittenTensors: operation.rewrittenTensors,
                    tableRelevantFields: operation.changedArchitectureFields.filter { tableRelevantFields.contains($0) }))
            }
        }
        return .graft(EngramGraftedTables(
            graftModelID: record.modelID, sourceModelID: record.parentModelID,
            initSeed: graft.initSeed.flatMap { UInt64($0) }, initRuleVersion: graft.initRuleVersion,
            perTensorInit: graft.perTensorInit ?? [:], copiedFrom: copiedFrom, laterChanges: later,
            carriedRunStart: carriedRunStart))
    }

    /// `storage`: the branch's table storage policy. A later change of the
    /// compute dtype alone leaves an `fp32`-stored table's draw precision
    /// as it was (fp32 either way; the derive copies the bytes), so it
    /// invalidates only tables stored at the model's compute dtype.
    func origin(ofTable tensorName: String, storage: EngramStorage) -> EngramTableInitialOrigin {
        for change in laterChanges {
            if change.rewrittenTensors.contains(tensorName) {
                return .unrecorded(reason: "\(change.operation) (\(change.modelID)) rewrote this table after the graft")
            }
            let fields = storage == .fp32
                ? change.tableRelevantFields.filter { $0 != NetworkArchitecture.CodingKeys.computeDataType.rawValue }
                : change.tableRelevantFields
            if !fields.isEmpty {
                return .unrecorded(reason: "\(change.operation) (\(change.modelID)) changed "
                    + "\(fields.joined(separator: ", ")) after the graft, so the graft-time "
                    + "draw is not this table's stored start")
            }
        }
        if let source = copiedFrom[tensorName], let carriedRunStart {
            // A trainer-state graft copies every tensor under its own name
            // from the run's previous save, so the table started as that
            // save's did.
            return carriedRunStart.origin(ofTable: source, storage: storage)
        }
        if let source = copiedFrom[tensorName] {
            return .unrecorded(reason: "the graft (\(graftModelID)) copied this table from \(source) of model "
                + "\(sourceModelID); its initial values are that source lineage's — analyze the source's files")
        }
        guard perTensorInit[tensorName] != nil else {
            return .unrecorded(reason: "the graft (\(graftModelID)) records neither copying nor initializing this table")
        }
        guard let initRuleVersion, initRuleVersion == WeightInitScheme.current else {
            return .unrecorded(reason: "the graft (\(graftModelID)) drew this table under init scheme "
                + "\(initRuleVersion ?? "unrecorded"), not one this build draws (\(WeightInitScheme.current))")
        }
        guard let initSeed else {
            return .unrecorded(reason: "the graft (\(graftModelID)) drew this table but its record has no readable init seed")
        }
        return .drawn(initSeed: initSeed)
    }
}

// MARK: - One table

/// One head's table: its row norms and, when the initial values are known,
/// how far each row moved from them.
struct EngramTableAnalysis: Sendable, Equatable {
    /// How much a row's norm must change, relative to its initial norm, to
    /// count as moved in norm.
    static let movedNormFraction = 0.01

    struct ChangedRow: Sendable, Equatable {
        let row: Int
        /// ‖row − initial row‖.
        let drift: Double
        let initialNorm: Double
        let norm: Double
    }

    struct Drift: Sendable, Equatable {
        /// Rows bit-identical to their initial values.
        let neverMovedRows: Int
        /// Rows whose norm changed by more than `movedNormFraction` of their
        /// initial norm (a zero initial row: any non-zero norm).
        let movedNormRows: Int
        /// ‖row − initial row‖ over every row.
        let distance: EngramDistribution
        /// ‖row − initial row‖ over the rows that moved at all (not
        /// bit-identical to their initial values): over every row, a few
        /// thousand updated rows of a million leave every quantile at zero.
        let movedRowsDistance: EngramDistribution
        /// The rows that moved farthest, farthest first.
        let mostChanged: [ChangedRow]
    }

    let rows: Int
    let width: Int
    let norms: EngramDistribution
    let drift: Drift?

    /// `values`: `rows × width`, row-major (a table's native and on-disk
    /// layout). `initial`: the same shape, or nil when unrecorded.
    static func analyze(values: [Float], rows: Int, width: Int, initial: [Float]?, topRows: Int) -> EngramTableAnalysis {
        precondition(values.count == rows * width, "a table of \(rows)×\(width) holds \(rows * width) values, got \(values.count)")
        var norms = [Double](repeating: 0, count: rows)
        values.withUnsafeBufferPointer { v in
            for row in 0..<rows {
                var sum = 0.0
                for i in (row * width)..<((row + 1) * width) { sum += Double(v[i]) * Double(v[i]) }
                norms[row] = sum.squareRoot()
            }
        }
        guard let initial else {
            return EngramTableAnalysis(rows: rows, width: width, norms: EngramDistribution(norms), drift: nil)
        }
        precondition(initial.count == values.count, "initial values have another shape")
        var distances = [Double](repeating: 0, count: rows)
        var initialNorms = [Double](repeating: 0, count: rows)
        var never = 0
        var movedNorm = 0
        var movedDistances: [Double] = []
        values.withUnsafeBufferPointer { v in
            initial.withUnsafeBufferPointer { s in
                for row in 0..<rows {
                    var identical = true
                    var distance = 0.0
                    var start = 0.0
                    for i in (row * width)..<((row + 1) * width) {
                        if v[i].bitPattern != s[i].bitPattern { identical = false }
                        let d = Double(v[i]) - Double(s[i])
                        distance += d * d
                        start += Double(s[i]) * Double(s[i])
                    }
                    if identical { never += 1 } else { movedDistances.append(distance.squareRoot()) }
                    let startNorm = start.squareRoot()
                    initialNorms[row] = startNorm
                    distances[row] = distance.squareRoot()
                    let change = abs(norms[row] - startNorm)
                    if startNorm > 0 ? change > movedNormFraction * startNorm : norms[row] > 0 { movedNorm += 1 }
                }
            }
        }
        let farthest = largest(distances, count: topRows).map {
            ChangedRow(row: $0, drift: distances[$0], initialNorm: initialNorms[$0], norm: norms[$0])
        }
        return EngramTableAnalysis(
            rows: rows, width: width, norms: EngramDistribution(norms),
            drift: Drift(neverMovedRows: never, movedNormRows: movedNorm, distance: EngramDistribution(distances),
                         movedRowsDistance: EngramDistribution(movedDistances),
                         mostChanged: farthest))
    }

    /// Indices of the `count` largest finite values, largest first (ties: the
    /// lower index first). Rows that did not move at all are left out.
    static func largest(_ values: [Double], count: Int) -> [Int] {
        var best: [Int] = []
        for (index, value) in values.enumerated() where value.isFinite && value > 0 {
            if best.count == count, let last = best.last, values[last] >= value { continue }
            let position = best.firstIndex { values[$0] < value } ?? best.count
            best.insert(index, at: position)
            if best.count > count { best.removeLast() }
        }
        return best
    }
}

// MARK: - Patterns

/// A `patch3x3_square` key in readable form: the centre square in the
/// side-to-move frame, named as if the mover were White (`e2` is the
/// mover's king-pawn square), and the 3×3 window from the top row down,
/// `/`-separated, mine uppercase `PNBRQK`, theirs lowercase, `.` empty, `#`
/// off the board (`EngramFeatureVariant.readable`'s symbols).
struct EngramPatternText: Sendable, Equatable {
    let centre: String
    let window: String

    init(key: UInt64) {
        let decoded = EngramFeatureVariant.patch3x3Square.decode(key)
        let square = decoded.square ?? 0
        centre = Self.squareName(planSquare: square)
        // `readable` is `<window> sq=<n>`; the window is its first token.
        window = String(EngramFeatureVariant.patch3x3Square.readable(key).split(separator: " ")[0])
    }

    /// A key of `featureSet` in readable form: a `patch3x3_square` key as
    /// `init(key:)`; a joint key (`EngramJointKeys.trainingKey`, a fold that
    /// cannot be undone) has no centre (`--`) and shows as `joint:<16 hex>`.
    init(key: UInt64, featureSet: EngramBranchFeatureSet) {
        switch featureSet {
        case .patch3x3Square:
            self.init(key: key)
        case .rayRank, .rayFile, .rayDiagonal, .rayAntidiagonal:
            self.init(centre: "--", window: EngramFeatureSet.rays.readable(key))
        case .patch3x3PawnWindow5x5, .patch3x3KnightSquares:
            let hex = String(key, radix: 16)
            self.init(centre: "--", window: "joint:" + String(repeating: "0", count: max(0, 16 - hex.count)) + hex)
        }
    }

    private init(centre: String, window: String) {
        self.centre = centre
        self.window = window
    }

    /// `a1`…`h8` of plan square `rank × 8 + file` (rank 0 the mover's back rank).
    static func squareName(planSquare: Int) -> String {
        let files = Array("abcdefgh")
        return "\(files[planSquare % 8])\(planSquare / 8 + 1)"
    }

    var text: String { "\(centre) \(window)" }
}

// MARK: - Collisions

/// Which patterns of a position sample share a row of one head.
///
/// Every lookup of the sample (position × square) gives one key and, per
/// head, one row; a key always lands in the same row, so a row's distinct
/// keys are the patterns that collide in it. Counted exactly by sorting the
/// sample's (row, key) pairs.
struct EngramCollisionPicture: Sendable, Equatable {
    struct Pattern: Sendable, Equatable {
        let key: UInt64
        let count: Int
        /// The pattern as text, read as a key of `featureSet` (the head's).
        func text(featureSet: EngramBranchFeatureSet) -> EngramPatternText {
            EngramPatternText(key: key, featureSet: featureSet)
        }
    }

    struct RowPatterns: Sendable, Equatable {
        let row: Int
        let lookups: Int
        let distinctPatterns: Int
        /// The most frequent patterns, most frequent first (ties: lower key).
        let topPatterns: [Pattern]
    }

    let lookups: Int
    let rowsTouched: Int
    let distinctPatterns: Int
    /// Rows holding two or more of the sample's patterns.
    let collidingRows: Int
    /// Lookups that landed in a row shared with another pattern.
    let lookupsInCollidingRows: Int
    /// Rows with the most distinct patterns, most first (ties: more lookups,
    /// then lower row).
    let mostShared: [RowPatterns]
    /// The rows asked for (`rowsOfInterest`), in the order given; a row the
    /// sample never reached has 0 lookups.
    let requested: [RowPatterns]

    /// `rows[i]` and `keys[i]` are lookup i's row and key.
    static func build(rows: [Int32], keys: [UInt64], topRows: Int, patternsPerRow: Int,
                      rowsOfInterest: [Int]) -> EngramCollisionPicture {
        precondition(rows.count == keys.count, "one key per lookup")
        var order = Array(0..<rows.count)
        order.sort { rows[$0] != rows[$1] ? rows[$0] < rows[$1] : keys[$0] < keys[$1] }

        var perRow: [Int: RowPatterns] = [:]
        var summaries: [(row: Int, lookups: Int, distinct: Int)] = []
        var distinctPatterns = 0
        var collidingRows = 0
        var lookupsInColliding = 0
        let wanted = Set(rowsOfInterest)
        var start = 0
        while start < order.count {
            let row = rows[order[start]]
            var end = start
            var patterns: [Pattern] = []
            while end < order.count, rows[order[end]] == row {
                let key = keys[order[end]]
                var runEnd = end
                while runEnd < order.count, rows[order[runEnd]] == row, keys[order[runEnd]] == key { runEnd += 1 }
                patterns.append(Pattern(key: key, count: runEnd - end))
                end = runEnd
            }
            let lookups = end - start
            distinctPatterns += patterns.count
            if patterns.count > 1 {
                collidingRows += 1
                lookupsInColliding += lookups
            }
            summaries.append((Int(row), lookups, patterns.count))
            if wanted.contains(Int(row)) {
                perRow[Int(row)] = rowPatterns(row: Int(row), lookups: lookups, patterns: patterns, limit: patternsPerRow)
            }
            start = end
        }
        summaries.sort { a, b in
            a.distinct != b.distinct ? a.distinct > b.distinct : (a.lookups != b.lookups ? a.lookups > b.lookups : a.row < b.row)
        }
        // Patterns of the most-shared rows: a second pass over just those rows.
        let shared = summaries.prefix(topRows).map(\.row)
        var sharedPatterns: [Int: [Pattern]] = [:]
        let sharedSet = Set(shared)
        start = 0
        while start < order.count {
            let row = Int(rows[order[start]])
            var end = start
            while end < order.count, rows[order[end]] == rows[order[start]] { end += 1 }
            if sharedSet.contains(row) {
                var patterns: [Pattern] = []
                var i = start
                while i < end {
                    var j = i
                    while j < end, keys[order[j]] == keys[order[i]] { j += 1 }
                    patterns.append(Pattern(key: keys[order[i]], count: j - i))
                    i = j
                }
                sharedPatterns[row] = patterns
            }
            start = end
        }
        let mostShared = summaries.prefix(topRows).map { summary in
            rowPatterns(row: summary.row, lookups: summary.lookups, patterns: sharedPatterns[summary.row] ?? [],
                        limit: patternsPerRow)
        }
        return EngramCollisionPicture(
            lookups: rows.count, rowsTouched: summaries.count, distinctPatterns: distinctPatterns,
            collidingRows: collidingRows, lookupsInCollidingRows: lookupsInColliding,
            mostShared: mostShared,
            requested: rowsOfInterest.map {
                perRow[$0] ?? RowPatterns(row: $0, lookups: 0, distinctPatterns: 0, topPatterns: [])
            })
    }

    private static func rowPatterns(row: Int, lookups: Int, patterns: [Pattern], limit: Int) -> RowPatterns {
        let top = patterns.sorted { $0.count != $1.count ? $0.count > $1.count : $0.key < $1.key }.prefix(limit)
        return RowPatterns(row: row, lookups: lookups, distinctPatterns: patterns.count, topPatterns: Array(top))
    }
}

// MARK: - Spectrum

/// Singular values of a projection and how many directions they span.
///
/// Computed by one-sided Jacobi (Hestenes) in Double: column pairs are
/// rotated until every pair is orthogonal; the column norms are then the
/// singular values, to high relative accuracy. Not LAPACK: Accelerate's
/// `sgesdd_` is reachable from Swift only through the CLAPACK interface,
/// deprecated (a build warning on every call) unless the target is compiled
/// with `ACCELERATE_NEW_LAPACK`, a project-wide setting; the projections are
/// at most a few hundred numbers on a side, where Jacobi costs milliseconds.
struct EngramSpectrum: Sendable, Equatable {
    /// A singular value counts toward `rankAboveOnePercent` above this
    /// fraction of the largest.
    static let rankFraction = 0.01
    static let maximumSweeps = 60

    enum SpectrumError: Error, Equatable, CustomStringConvertible {
        case shape(rows: Int, columns: Int, values: Int)
        case nonFinite
        case notConverged(sweeps: Int)

        var description: String {
            switch self {
            case .shape(let rows, let columns, let values):
                return "a \(rows)×\(columns) matrix needs \(rows * columns) values, got \(values)"
            case .nonFinite:
                return "the matrix holds a non-finite value"
            case .notConverged(let sweeps):
                return "one-sided Jacobi did not converge in \(sweeps) sweeps"
            }
        }
    }

    let rows: Int
    let columns: Int
    /// Largest first; min(rows, columns) of them.
    let singularValues: [Double]

    /// exp(entropy of σᵢ / Σσ) (Roy & Vetterli's effective rank): 1 for one
    /// direction, n for n equal ones; 0 for a zero matrix.
    var entropyEffectiveRank: Double {
        let total = singularValues.reduce(0, +)
        guard total > 0 else { return 0 }
        var entropy = 0.0
        for sigma in singularValues where sigma > 0 {
            let p = sigma / total
            entropy -= p * log(p)
        }
        return exp(entropy)
    }

    /// Singular values above `rankFraction` × the largest.
    var rankAboveOnePercent: Int {
        guard let top = singularValues.first, top > 0 else { return 0 }
        return singularValues.filter { $0 > Self.rankFraction * top }.count
    }

    /// `values`: `rows × columns`, row-major.
    init(rows: Int, columns: Int, values: [Float]) throws {
        guard rows > 0, columns > 0, values.count == rows * columns else {
            throw SpectrumError.shape(rows: rows, columns: columns, values: values.count)
        }
        guard values.allSatisfy(\.isFinite) else { throw SpectrumError.nonFinite }
        // Orthogonalize the shorter side's vectors: n vectors of length m.
        let transpose = columns > rows
        let n = transpose ? rows : columns
        let m = transpose ? columns : rows
        var vectors = [[Double]](repeating: [Double](repeating: 0, count: m), count: n)
        var sumOfSquares = 0.0
        for r in 0..<rows {
            for c in 0..<columns {
                let v = Double(values[r * columns + c])
                sumOfSquares += v * v
                if transpose { vectors[r][c] = v } else { vectors[c][r] = v }
            }
        }
        // A column whose norm is at most max(m, n)·ε·‖A‖_F is rounding noise
        // left by rotating out a direction the matrix does not have (a
        // rank-deficient projection: a zero-init or collapsed W_V). Such a
        // column's singular value is numerically zero; rotating two of them
        // against each other only chases noise, and — before this was
        // deflated — could produce a ζ whose square overflowed and a "rotation"
        // that changed nothing while still counting as one, so the sweep
        // never converged.
        let negligibleNorm = Double(max(m, n)) * Double.ulpOfOne * sumOfSquares.squareRoot()
        let negligibleSquared = negligibleNorm * negligibleNorm
        let tolerance = 1e-15
        var converged = n < 2
        var sweep = 0
        while !converged {
            guard sweep < Self.maximumSweeps else { throw SpectrumError.notConverged(sweeps: Self.maximumSweeps) }
            sweep += 1
            var rotated = false
            for p in 0..<(n - 1) {
                for q in (p + 1)..<n {
                    var alpha = 0.0, beta = 0.0, gamma = 0.0
                    for i in 0..<m {
                        alpha += vectors[p][i] * vectors[p][i]
                        beta += vectors[q][i] * vectors[q][i]
                        gamma += vectors[p][i] * vectors[q][i]
                    }
                    guard alpha > negligibleSquared, beta > negligibleSquared else { continue }
                    // √α·√β, not √(αβ): the product of two large squared
                    // norms can overflow where each root cannot.
                    guard abs(gamma) > tolerance * alpha.squareRoot() * beta.squareRoot() else { continue }
                    // tan θ of the rotation that zeroes γ, the smaller root;
                    // `hypot` keeps 1 + ζ² from overflowing for a large ζ.
                    let zeta = (beta - alpha) / (2 * gamma)
                    let t = (zeta >= 0 ? 1.0 : -1.0) / (abs(zeta) + hypot(1, zeta))
                    let c = 1 / hypot(1, t)
                    let s = c * t
                    // A rotation below Double's resolution changes nothing;
                    // counting it would keep a converged sweep going.
                    guard s != 0 else { continue }
                    rotated = true
                    for i in 0..<m {
                        let a = vectors[p][i]
                        let b = vectors[q][i]
                        vectors[p][i] = c * a - s * b
                        vectors[q][i] = s * a + c * b
                    }
                }
            }
            converged = !rotated
        }
        self.rows = rows
        self.columns = columns
        singularValues = vectors.map { $0.reduce(0) { $0 + $1 * $1 }.squareRoot() }.sorted(by: >)
    }

    var jsonObject: [String: Any] {
        ["rows": rows, "columns": columns, "singular_values": singularValues,
         "largest": json(singularValues.first), "entropy_effective_rank": entropyEffectiveRank,
         "rank_above_1pct_of_largest": rankAboveOnePercent]
    }
}

// MARK: - Gate

/// The gate α of a position sample: overall, by the centre square's content,
/// by game phase and by square.
///
/// Phase is the material bucket of the replay buffer's statistics
/// (`ReplayBufferAnalyzer.materialBuckets`: non-pawn pieces on the board,
/// kings included, 0–4 … 23–30), read from the planes, so it needs no game
/// history and means the same for corpus and test-set positions.
struct EngramGateStatistics: Sendable, Equatable {
    /// Centre-square content names, by square code (0 empty, 1–6 mine, 7–12
    /// theirs; `EngramSquareCodes`).
    static let contentNames = ["empty", "my_pawn", "my_knight", "my_bishop", "my_rook", "my_queen", "my_king",
                               "their_pawn", "their_knight", "their_bishop", "their_rook", "their_queen", "their_king"]

    struct Group: Sendable, Equatable {
        let label: String
        let distribution: EngramDistribution
    }

    let overall: EngramDistribution
    /// Over the finite α values; nil when none is finite.
    let fractionBelow: Double?
    let fractionAbove: Double?
    let byContent: [Group]
    let byPhase: [Group]
    /// Mean of the finite α per square, plan frame (index rank × 8 + file,
    /// mover's view); nil for a square with no finite value.
    let bySquare: [Double?]

    /// The 64 square codes (encoder square order: `plane × 64 + square`'s
    /// `square`) and material bucket of one encoded position — everything
    /// the gate statistics read of its planes, so a caller keeps these
    /// (65 numbers) instead of the position's planes.
    static func positionContext(planes: UnsafeBufferPointer<Float>) -> (squareCodes: [UInt8], phase: Int) {
        var codes = [UInt8](repeating: 0, count: 64)
        var nonPawnPieces = 0
        for plane in 0..<EngramSquareCodes.piecePlaneCount {
            for square in 0..<64 where planes[plane * 64 + square] == 1 {
                codes[square] = UInt8(plane + 1)
                if plane % 6 != 0 { nonPawnPieces += 1 }
            }
        }
        return (codes, ReplayBufferAnalyzer.materialBucketIndex(for: nonPawnPieces))
    }

    /// `gates`: `positions × 64` α values in encoder square order (the gate
    /// tap `[B, 1, 8, 8]`); `squareCodes` (`positions × 64`) and `phases`
    /// (`positions`): the same positions' `positionContext`.
    ///
    /// A non-finite α is counted (each distribution's `nonFinite`) and left
    /// out of every mean and fraction: one NaN would otherwise make the
    /// square's mean NaN, which JSON cannot carry.
    static func build(gates: [Float], squareCodes: [UInt8], phases: [Int]) -> EngramGateStatistics {
        let positions = phases.count
        precondition(gates.count == positions * 64 && squareCodes.count == positions * 64, "gate / position shapes")
        var all: [Double] = []
        all.reserveCapacity(gates.count)
        var byContent = [[Double]](repeating: [], count: contentNames.count)
        var byPhase = [[Double]](repeating: [], count: ReplayBufferAnalyzer.materialBuckets.count)
        var squareSums = [Double](repeating: 0, count: 64)
        var squareCounts = [Int](repeating: 0, count: 64)
        var finite = 0
        var below = 0
        var above = 0
        for position in 0..<positions {
            let phase = phases[position]
            for square in 0..<64 {
                let alpha = Double(gates[position * 64 + square])
                all.append(alpha)
                byContent[Int(squareCodes[position * 64 + square])].append(alpha)
                byPhase[phase].append(alpha)
                guard alpha.isFinite else { continue }
                finite += 1
                let planSquare = (7 - square / 8) * 8 + square % 8
                squareSums[planSquare] += alpha
                squareCounts[planSquare] += 1
                if alpha < Double(EngramBranchStepStatistics.gateClosedBelow) { below += 1 }
                if alpha > Double(EngramBranchStepStatistics.gateOpenAbove) { above += 1 }
            }
        }
        return EngramGateStatistics(
            overall: EngramDistribution(all),
            fractionBelow: finite > 0 ? Double(below) / Double(finite) : nil,
            fractionAbove: finite > 0 ? Double(above) / Double(finite) : nil,
            byContent: zip(contentNames, byContent).map { Group(label: $0, distribution: EngramDistribution($1)) },
            byPhase: zip(ReplayBufferAnalyzer.materialBuckets, byPhase).map {
                Group(label: "material_\($0.label)", distribution: EngramDistribution($1))
            },
            bySquare: (0..<64).map { squareCounts[$0] > 0 ? squareSums[$0] / Double(squareCounts[$0]) : nil })
    }

    var jsonObject: [String: Any] {
        func groups(_ list: [Group]) -> [[String: Any]] {
            list.map { ["label": $0.label, "alpha": $0.distribution.jsonObject] }
        }
        var squares: [String: Any] = [:]
        for (index, mean) in bySquare.enumerated() { squares[EngramPatternText.squareName(planSquare: index)] = json(mean) }
        return ["alpha": overall.jsonObject,
                "fraction_below_\(EngramLog.gateClosedKey.dropFirst(2))": json(fractionBelow),
                "fraction_above_\(EngramLog.gateOpenKey.dropFirst(2))": json(fractionAbove),
                "by_centre_content": groups(byContent), "by_phase": groups(byPhase), "by_square_mean": squares]
    }
}
