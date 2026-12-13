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
                return .drawn(ModelInitRecord(initSeed: initialization.initSeed, scheme: initialization.initScheme,
                                              seedSource: .unrecorded),
                              drawnBy: .ancestor(lineageRunID: run.lineageRunID))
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
