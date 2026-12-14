import Foundation

/// The initialization the weights a lineage record describes started from:
/// the one answer every "init" figure is measured against (the analyzers'
/// init reference, GUI and CLI) and the run seed the Engram analyzer's
/// table origins start from (`EngramInitialValues`).
///
/// **Why ancestry.** A run that began by branching from a file did not draw
/// its weights, so its own `rng.initialization` is null; the draw belongs to
/// the run it branched from, recorded in `ancestry.runs[].initialization`.
/// R-mxrv is the case that exposed it: a fresh corpus-replay lineage branched
/// from the GUI-built `20261201-3-MxRV`, whose mint recorded its seed, and
/// every analyzer read only the run's own null and fell back to
/// same-distribution draws.
///
/// **What stops the walk.** Only a branch carries weights unchanged from one
/// run to the next. A derive (`left_by: derive`) may change them — narrowed
/// to another precision, re-initialized options, new tensors — so the walk
/// stops there rather than claim the seed still describes them; an ancestor
/// whose start is unrecorded stops it too. Any derivation in the weights'
/// history (a precision change that rounded the draw, a graft whose new
/// tensors were drawn under its own seed or whose copied tensors came from
/// another model) means a single run seed no longer describes them, so the
/// weights' initialization is unresolved — and then not even the tensors the
/// builder does not draw (biases, the draw prior, BN γ/β) can be taken from
/// a fresh build (`undrawnTensorsKnown`). The Engram analyzer resolves
/// grafted tables per table itself, from `runInitialization`.
enum WeightsInitialization: Sendable, Equatable {
    /// Every trainable started at `record`'s draw; `drawnBy` names the run
    /// that drew it (this run's own record, or an ancestor's lineage run ID).
    case drawn(ModelInitRecord, drawnBy: DrawingRun)
    /// `undrawnTensorsKnown`: whether the tensors the builder does not draw
    /// from the seed still hold the builder's values (true when only the
    /// seed is missing; false once a derive may have changed any tensor).
    case unresolved(reason: String, undrawnTensorsKnown: Bool)

    enum DrawingRun: Sendable, Equatable {
        case thisRun
        case ancestor(lineageRunID: String)
    }

    /// The init record when the weights' start is resolved.
    var record: ModelInitRecord? {
        switch self {
        case .drawn(let record, _): return record
        case .unresolved: return nil
        }
    }

    /// The weights' initialization from a run's own record, its ancestry
    /// and its derivation history (oldest first).
    static func resolve(ownInitialization: ModelInitRecord?, ancestry: LineageRecord.Ancestry,
                        derivationHistory: [ModelDerivation.DerivationRecord]) -> WeightsInitialization {
        if let derive = derivationHistory.last {
            return .unresolved(reason: "the weights passed through a derive (\(derive.modelID): "
                + "\(derive.operations.map(\.operation).joined(separator: ", "))), which may have changed them after their draw",
                undrawnTensorsKnown: false)
        }
        return runInitialization(ownInitialization: ownInitialization, ancestry: ancestry)
    }

    /// The run seed the weights descend from through branches, ignoring
    /// grafts: the run's own draw, else the newest ancestor's that every
    /// departure since was a branch from.
    static func runInitialization(ownInitialization: ModelInitRecord?,
                                  ancestry: LineageRecord.Ancestry) -> WeightsInitialization {
        if let ownInitialization { return .drawn(ownInitialization, drawnBy: .thisRun) }
        for run in ancestry.runs.reversed() {
            guard run.leftBy == .branch else {
                return .unresolved(reason: "the weights passed through a derive of run \(run.lineageRunID), "
                    + "which may have changed them after their draw", undrawnTensorsKnown: false)
            }
            switch run.initialization {
            case .recorded(.some(let initialization)):
                // The drawing run's whole init record as the ancestry keeps it
                // (schema 8); a copy written before schema 8 states seed and
                // scheme only, the rest unrecorded.
                return .drawn(initialization.modelInitRecord, drawnBy: .ancestor(lineageRunID: run.lineageRunID))
            case .recorded(.none):
                continue
            case .unrecorded:
                return .unresolved(reason: "ancestor run \(run.lineageRunID) continued weights whose start is unrecorded",
                                   undrawnTensorsKnown: false)
            }
        }
        switch ancestry.historyBeforeOldestRun {
        case .none:
            return .unresolved(reason: ancestry.runs.isEmpty
                ? "the run records no initialization and no ancestry"
                : "no run in the ancestry records an initialization", undrawnTensorsKnown: true)
        case .unrecorded:
            return .unresolved(reason: "the oldest run began from weights no record in the chain describes",
                               undrawnTensorsKnown: false)
        }
    }
}

extension WeightsInitialization {
    /// A file's weights' initialization from its lineage presence and its
    /// derivation history (`LineageTracker.ParentFile.derivationHistory`,
    /// which a pre-lineage file states in metadata): the record's resolution
    /// when it has one; without one, unresolved, and with no tensor known
    /// exactly when the file states any derivation (a pre-lineage
    /// `--derive-model` output may have rounded or copied any tensor).
    static func of(lineage: LineageRecord.Presence,
                   derivationHistory: [ModelDerivation.DerivationRecord]) -> WeightsInitialization {
        if let record = lineage.record { return record.weightsInitialization }
        return .unresolved(reason: "the file has no lineage record", undrawnTensorsKnown: derivationHistory.isEmpty)
    }
}

extension LineageRecord {
    /// `WeightsInitialization.resolve` over this record.
    var weightsInitialization: WeightsInitialization {
        WeightsInitialization.resolve(ownInitialization: rng.initialization, ancestry: ancestry,
                                      derivationHistory: derivationHistory)
    }
}

/// The totals behind the weights a lineage record describes (hyperparameter
/// recording plan B4, owner decision O-15): the record's own `cum_*` totals —
/// this run's, which already include whatever a derive carried from its
/// source — plus, for every ancestor run the next run left by a branch, that
/// ancestor's `totals_at_departure`.
///
/// **Why only branches add.** A branch restarts the new run's totals at zero,
/// so the weights' history is the branched-from run's totals plus the new
/// run's. A derive continues its source's totals, so adding an ancestor left
/// by a derive would count it twice.
///
/// **Never a partial sum.** When any part of the history is unrecorded — a
/// schema-2 record (it kept no ancestry), an ancestry whose oldest run began
/// from weights no record describes, or a total the sum needs that a
/// predecessor never recorded (JSON null) — there are no totals, and the
/// reason says which part is missing. A modeled number in a measured column
/// still looks plottable.
///
/// The same rule as `scripts/dcm_lineage.py` `weights_totals` (the dashboards'
/// reader): the two must agree field for field, including the summing order
/// of the time totals (own, then each branched-from ancestor oldest first).
enum WeightsTotals: Sendable, Equatable {
    case recorded(Totals)
    case unrecorded(reason: String)

    struct Totals: Sendable, Equatable {
        let cumTrainerStep: Int
        let cumGames: Int
        let cumPositions: Int
        let cumTrainStepSec: Double
        let cumWallSec: Double
    }

    private typealias Key = LineageRecord.AncestorRun.TotalsAtDeparture.CodingKeys

    /// The totals behind `record`'s weights.
    static func of(_ record: LineageRecord) -> WeightsTotals {
        // A schema-2 record kept no ancestry: the decoder's ancestry for it is
        // reconstructed from how the run began, not read, so it cannot vouch
        // for the runs before.
        guard record.schema >= 3 else {
            return .unrecorded(reason: "a schema-\(record.schema) record keeps no ancestry")
        }
        guard record.ancestry.historyBeforeOldestRun == .none else {
            return .unrecorded(reason: "the oldest run in the ancestry began from weights no record describes")
        }
        let own = LineageRecord.AncestorRun.TotalsAtDeparture(of: record)
        guard var step = own.cumTrainerStep, var games = own.cumGames, var positions = own.cumPositions,
              var trainStepSec = own.cumTrainStepSec, var wallSec = own.cumWallSec else {
            return .unrecorded(reason: "run \(record.run.lineageRunID) does not record every total (\(Self.missing(own)))")
        }
        for ancestor in record.ancestry.runs where ancestor.leftBy == .branch {
            let departure = ancestor.totalsAtDeparture
            guard let ancestorStep = departure.cumTrainerStep, let ancestorGames = departure.cumGames,
                  let ancestorPositions = departure.cumPositions, let ancestorTrainStepSec = departure.cumTrainStepSec,
                  let ancestorWallSec = departure.cumWallSec else {
                return .unrecorded(reason: "ancestor run \(ancestor.lineageRunID) does not record every total at departure "
                    + "(\(Self.missing(departure)))")
            }
            // Checked: a record's totals are read from a file, so a sum past
            // Int.max is a malformed record to report, never a trap.
            let (stepSum, stepOverflow) = step.addingReportingOverflow(ancestorStep)
            let (gamesSum, gamesOverflow) = games.addingReportingOverflow(ancestorGames)
            let (positionsSum, positionsOverflow) = positions.addingReportingOverflow(ancestorPositions)
            let overflowed = [(stepOverflow, Key.cumTrainerStep), (gamesOverflow, Key.cumGames),
                              (positionsOverflow, Key.cumPositions)].filter { $0.0 }.map { $0.1.stringValue }
            guard overflowed.isEmpty else {
                return .unrecorded(reason: "adding ancestor run \(ancestor.lineageRunID)'s totals overflows "
                    + overflowed.joined(separator: ", "))
            }
            step = stepSum
            games = gamesSum
            positions = positionsSum
            trainStepSec += ancestorTrainStepSec
            wallSec += ancestorWallSec
        }
        // A finite sum of finite seconds can still overflow to infinity,
        // which is no measured total (and no JSON number).
        guard trainStepSec.isFinite, wallSec.isFinite else {
            return .unrecorded(reason: "the summed time totals are not finite")
        }
        return .recorded(Totals(cumTrainerStep: step, cumGames: games, cumPositions: positions,
                                cumTrainStepSec: trainStepSec, cumWallSec: wallSec))
    }

    /// The JSON names of the totals `totals` holds as null.
    private static func missing(_ totals: LineageRecord.AncestorRun.TotalsAtDeparture) -> String {
        var names: [String] = []
        if totals.cumTrainerStep == nil { names.append(Key.cumTrainerStep.stringValue) }
        if totals.cumGames == nil { names.append(Key.cumGames.stringValue) }
        if totals.cumPositions == nil { names.append(Key.cumPositions.stringValue) }
        if totals.cumTrainStepSec == nil { names.append(Key.cumTrainStepSec.stringValue) }
        if totals.cumWallSec == nil { names.append(Key.cumWallSec.stringValue) }
        return "null: " + names.joined(separator: ", ")
    }

    /// The `--describe-model` form: `{"status":"recorded","totals":{…}}`
    /// (keyed as `totals_at_departure`) or `{"status":"unrecorded","reason":…}`.
    var jsonObject: [String: Any] {
        switch self {
        case .recorded(let totals):
            return ["status": "recorded",
                    "totals": [Key.cumTrainerStep.stringValue: totals.cumTrainerStep,
                               Key.cumGames.stringValue: totals.cumGames,
                               Key.cumPositions.stringValue: totals.cumPositions,
                               Key.cumTrainStepSec.stringValue: totals.cumTrainStepSec,
                               Key.cumWallSec.stringValue: totals.cumWallSec] as [String: Any]]
        case .unrecorded(let reason):
            return ["status": "unrecorded", "reason": reason]
        }
    }
}

extension LineageRecord {
    /// `WeightsTotals.of` this record.
    var weightsTotals: WeightsTotals { WeightsTotals.of(self) }
}
