import Foundation

/// Which Engram table rows a training step updates (`engram_table_update`;
/// `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md`).
///
/// `dense` is the original treatment: a table is a weight like every other,
/// so every row steps every step — momentum keeps moving a row for many steps
/// after its last lookup, and table decay (when on) shrinks every row every
/// step. Its training graph is op for op the graph built before this option
/// existed, so a dense run trains bit for bit as before.
///
/// `touchedRows` (owner decision S2, 2026-12-04) updates only the rows the
/// step's batch looks up, and with no momentum: a looked-up row r steps
/// `w_r ← w_r − η·m·clip·g_r − η·m·d·w_r` (the decay term only with table
/// decay on), exactly the dense update at μ = 0; every other row is untouched
/// bit for bit. With no momentum nothing is stored for a row between
/// lookups, so the tables carry no velocity variable at all in this mode
/// (`TrainerVelocityLayout.everyTrainableExceptEngramTables`), and a rare
/// row receives no delayed burst when it is next seen. Every other trainable
/// keeps its momentum.
///
/// The mode decides which training graph a trainer builds, so it is not live
/// (plan S8): a trainer is built for one mode, and the GUI rebuilds its
/// trainer at a Play-and-Train start whose setting differs. On a model
/// without Engram tables the two modes build the same graph.
///
/// The raw integer is confined to the persistence boundary
/// (`engram_table_update` in `parameters.json`, `UserDefaults` and session
/// files); logs and `results.json` carry `logToken`. `parameterRawValueRange`
/// is pinned to the parameter's declared range by `EngramSparseUpdateTests`.
public enum EngramTableUpdate: Int, CaseIterable, Sendable, Identifiable {
    case dense = 0
    case touchedRows = 1

    public var id: Int { rawValue }

    /// Label for the settings picker.
    public var displayName: String {
        switch self {
        case .dense: return "Dense"
        case .touchedRows: return "Touched rows"
        }
    }

    /// Short, stable token for logs and `results.json` — deliberately not
    /// `displayName`, which is free to change for readability.
    public var logToken: String {
        switch self {
        case .dense: return "dense"
        case .touchedRows: return "touched_rows"
        }
    }

    /// Closed range of raw values this enum covers, for pinning against the
    /// `engram_table_update` parameter definition.
    public static var parameterRawValueRange: ClosedRange<Int> {
        let raws = allCases.map(\.rawValue)
        guard let low = raws.min(), let high = raws.max() else {
            preconditionFailure("EngramTableUpdate must have at least one case")
        }
        return low...high
    }

    /// Converts a persisted raw value.
    ///
    /// Every path that can reach this receives a valid raw value (the
    /// parameter's declared range is checked first and pinned to
    /// `parameterRawValueRange` by test), so an unrepresentable value is a
    /// programmer error and traps rather than training under a mode the user
    /// did not choose.
    public init(persistedRawValue raw: Int) {
        guard let mode = EngramTableUpdate(rawValue: raw) else {
            preconditionFailure(
                "engram_table_update raw value \(raw) has no EngramTableUpdate case; "
                + "the parameter's declared range and \(EngramTableUpdate.self) have drifted apart"
            )
        }
        self = mode
    }

    /// The mode whose `logToken` is `token`, or nil for a token no case
    /// spells (log parsing).
    public init?(logToken token: String) {
        guard let mode = EngramTableUpdate.allCases.first(where: { $0.logToken == token }) else {
            return nil
        }
        self = mode
    }
}

/// How the optimizer treats the Engram tables, as one value a trainer is
/// built for: which rows a step updates (`engram_table_update`) and whether
/// the tables keep momentum (`engram_table_momentum`, owner request
/// 2026-12-05). Both decide the training graph (a table without momentum has
/// no velocity variable), so neither is live.
///
/// `touched_rows` has no table momentum by definition (owner decision S2), so
/// `touched_rows` with `engram_table_momentum` on is refused — never silently
/// trained without the momentum the setting asks for. `dense` without
/// momentum steps every table row every step at μ = 0 for the tables (the
/// touched-rows update applied to every row: a row not looked up has a zero
/// gradient and moves only by decay, when decay is on); every other tensor
/// keeps its momentum in every combination.
struct EngramTableOptimizer: Sendable, Equatable {
    let update: EngramTableUpdate
    let momentum: Bool

    enum ConfigurationError: Error, CustomStringConvertible, LocalizedError, Equatable {
        case touchedRowsWithMomentum

        var description: String {
            switch self {
            case .touchedRowsWithMomentum:
                return "engram_table_update touched_rows trains the Engram tables without momentum, but "
                    + "engram_table_momentum is on; set engram_table_momentum off (false) to use touched_rows, "
                    + "or use engram_table_update dense"
            }
        }

        var errorDescription: String? { description }
    }

    init(update: EngramTableUpdate, momentum: Bool) throws {
        if update == .touchedRows && momentum {
            throw ConfigurationError.touchedRowsWithMomentum
        }
        self.update = update
        self.momentum = momentum
    }

    private init(validUpdate update: EngramTableUpdate, momentum: Bool) {
        self.update = update
        self.momentum = momentum
    }

    /// The parameters' declared defaults (dense, with momentum): the optimizer
    /// every trainer used before either option existed.
    static let denseWithMomentum = EngramTableOptimizer(validUpdate: .dense, momentum: true)

    /// `update=<token> momentum=<on|off>` for log lines.
    var logFields: String {
        "update=\(update.logToken) momentum=\(momentum ? "on" : "off")"
    }
}

/// Which trainables a trainer's optimizer state carries a velocity tensor
/// for — the layout of a trainer-state export (`ChessTrainer.exportTrainerWeights`:
/// the plan's tensors, then one velocity per listed trainable, in trainable
/// order) and of a trainer file's `opt.<name>.velocity` tensors.
///
/// Two layouts exist. A trainer built `dense` (and every trainer of a model
/// without Engram tables) keeps a velocity for every trainable; a trainer
/// built without table momentum (`EngramTableOptimizer`: `touched_rows`, or
/// `engram_table_momentum` off) on a model with tables keeps none for them. Because a model
/// with tables has at least one, the two layouts always differ in tensor
/// count, so a state's count identifies its layout exactly
/// (`init(trainerTensorCount:architecture:)`); any other count is refused,
/// never read as either.
enum TrainerVelocityLayout: Sendable, Equatable {
    case everyTrainable
    case everyTrainableExceptEngramTables

    enum LayoutError: Error, CustomStringConvertible, LocalizedError, Equatable {
        /// A trainer-state tensor count that is neither layout's.
        case unrecognizedTensorCount(got: Int, everyTrainable: Int, exceptEngramTables: Int?)
        /// A file's velocity tensor names are neither layout's set.
        case unrecognizedVelocityTensors(detail: String)

        var description: String {
            switch self {
            case .unrecognizedTensorCount(let got, let every, let except):
                return "trainer state holds \(got) tensors; a trainer state of this architecture holds \(every) "
                    + "(a velocity for every trainable)"
                    + (except.map { " or \($0) (no velocity for the Engram tables: no table momentum)" } ?? "")
            case .unrecognizedVelocityTensors(let detail):
                return "optimizer velocity tensors match no trainer layout: \(detail)"
            }
        }

        var errorDescription: String? { description }
    }

    /// The layout a trainer built for `tableOptimizer` keeps: no table
    /// velocity when the tables train without momentum (which `touched_rows`
    /// always does). A model without Engram tables keeps a velocity for every
    /// trainable whatever the settings.
    init(tableOptimizer: EngramTableOptimizer, architecture: NetworkArchitecture) {
        self = !tableOptimizer.momentum && Self.hasEngramTables(architecture)
            ? .everyTrainableExceptEngramTables : .everyTrainable
    }

    /// The layout of a trainer-state tensor list of `count` tensors (plan
    /// tensors + velocities), or nil for a plain model's state (the plan's
    /// tensors alone). Throws for any other count.
    init?(trainerTensorCount count: Int, architecture: NetworkArchitecture) throws {
        let planCount = architecture.weightTensorPlan().count
        if count == planCount { return nil }
        let every = planCount + Self.everyTrainable.velocityTrainableIndices(architecture).count
        let except: Int? = Self.hasEngramTables(architecture)
            ? planCount + Self.everyTrainableExceptEngramTables.velocityTrainableIndices(architecture).count
            : nil
        if count == every {
            self = .everyTrainable
        } else if let except, count == except {
            self = .everyTrainableExceptEngramTables
        } else {
            throw LayoutError.unrecognizedTensorCount(got: count, everyTrainable: every, exceptEngramTables: except)
        }
    }

    /// The layout whose velocity tensor names are exactly `names` (a file's
    /// `opt.*.velocity` set). Throws when the set is neither layout's.
    init(velocityTensorNames names: Set<String>, architecture: NetworkArchitecture) throws {
        let every = Set(Self.everyTrainable.velocityTensorNames(architecture))
        if names == every {
            self = .everyTrainable
            return
        }
        if Self.hasEngramTables(architecture),
           names == Set(Self.everyTrainableExceptEngramTables.velocityTensorNames(architecture)) {
            self = .everyTrainableExceptEngramTables
            return
        }
        let missing = every.subtracting(names).sorted()
        let unknown = names.subtracting(every).sorted()
        throw LayoutError.unrecognizedVelocityTensors(
            detail: "missing [\(missing.prefix(5).joined(separator: ", "))\(missing.count > 5 ? ", …" : "")]"
                + " unknown [\(unknown.prefix(5).joined(separator: ", "))\(unknown.count > 5 ? ", …" : "")]")
    }

    /// Indices into `architecture.trainableTensorPlan()` of the trainables
    /// this layout keeps a velocity for, ascending.
    func velocityTrainableIndices(_ architecture: NetworkArchitecture) -> [Int] {
        let plan = architecture.trainableTensorPlan()
        switch self {
        case .everyTrainable:
            return Array(plan.indices)
        case .everyTrainableExceptEngramTables:
            return plan.indices.filter { plan[$0].kind != .embeddingTable }
        }
    }

    /// The persisted velocity tensor names, in layout order.
    func velocityTensorNames(_ architecture: NetworkArchitecture) -> [String] {
        let plan = architecture.trainableTensorPlan()
        return velocityTrainableIndices(architecture).map {
            SafetensorsModelIO.velocityTensorName(forTrainable: plan[$0].name)
        }
    }

    /// Short token for log lines.
    var logToken: String {
        switch self {
        case .everyTrainable: return "every_trainable"
        case .everyTrainableExceptEngramTables: return "no_engram_tables"
        }
    }

    static func hasEngramTables(_ architecture: NetworkArchitecture) -> Bool {
        architecture.trainableTensorPlan().contains { $0.kind == .embeddingTable }
    }

    /// `velocity` (one tensor per trainable of `self`, layout order)
    /// converted to `target`'s layout. Dropping the tables' velocity (a state
    /// with table momentum into a trainer without it) is what a trainer
    /// without table momentum does anyway: it carries none. Starting table
    /// velocity at zero (a state without table momentum into a trainer with
    /// it) is the with-momentum form of the same optimizer state: a step
    /// without table momentum is the step at zero table velocity, so zero is
    /// what that run's table momentum was. Neither
    /// invents or loses state the other mode has, which is why a mode change
    /// across a resume is a parameter change, not a resume gap
    /// (`documentation/engram.md`).
    func converted(_ velocity: [[Float]], to target: TrainerVelocityLayout,
                   architecture: NetworkArchitecture) throws -> [[Float]] {
        let sourceIndices = velocityTrainableIndices(architecture)
        guard velocity.count == sourceIndices.count else {
            throw LayoutError.unrecognizedTensorCount(
                got: velocity.count, everyTrainable: Self.everyTrainable.velocityTrainableIndices(architecture).count,
                exceptEngramTables: Self.everyTrainableExceptEngramTables.velocityTrainableIndices(architecture).count)
        }
        if self == target { return velocity }
        var byTrainable: [Int: [Float]] = [:]
        for (position, trainable) in sourceIndices.enumerated() {
            byTrainable[trainable] = velocity[position]
        }
        let plan = architecture.trainableTensorPlan()
        return target.velocityTrainableIndices(architecture).map { trainable in
            byTrainable[trainable] ?? [Float](repeating: 0, count: plan[trainable].elementCount)
        }
    }
}
