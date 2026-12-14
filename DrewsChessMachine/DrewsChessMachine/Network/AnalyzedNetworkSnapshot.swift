import Foundation

/// One network's weights as the analyzers see them: exported once and shared
/// by every analysis of the same request, with the facts that say whose
/// weights they are and from when.
///
/// **Why one export.** The analyzers used to export the network separately,
/// each at its own moment, while SGD kept running on the trainer — so the
/// weight analysis and the numerics audit of one button press described
/// different weights, and the step they recorded (read from two counters at
/// the press) described neither. A trainer snapshot here comes from
/// `ChessTrainer.exportAnalysisState()`, which reads the weights, the number
/// of SGD steps in them, the fp32 masters and the velocity in one turn of the
/// trainer's queue.
struct AnalyzedNetworkSnapshot: Sendable {
    enum Role: String, Codable, Sendable {
        case champion
        case trainer
        /// A saved model file analyzed headless (`--analyze-network`): the
        /// weights the file holds, not a live network.
        case modelFile = "model_file"
    }

    let role: Role
    let modelID: String?
    /// Carries the policy tail precision the weights are built under.
    let architecture: NetworkArchitecture
    /// Graph variable names, in `exportWeights()` order: the trainables, then
    /// the BN running statistics.
    let names: [String]
    let weights: [[Float]]
    /// How many leading entries of `names` / `weights` are trainables; the
    /// rest are BN running statistics, which are not weights.
    let trainableCount: Int
    /// The trainer step these weights were taken at, nil when not known.
    let trainingStep: Int?
    /// Where `trainingStep` comes from, or why it is unknown.
    let trainingStepSource: String
    let takenAt: Date
    /// The architecture's initial trainable values (`AnalysisInitReference`),
    /// checked against `names` / `trainableCount` when the snapshot is taken.
    let initReference: AnalysisInitReference

    /// "champion:<model ID>" / "trainer:<model ID>": the label analyses
    /// carry and their file names embed.
    var modelLabel: String { Self.modelLabel(role: role, modelID: modelID) }

    static func modelLabel(role: Role, modelID: String?) -> String {
        "\(role.rawValue):\(modelID ?? "<no-id>")"
    }

    /// The values of `name`, or nil when the network has no such variable.
    func values(named name: String) -> [Float]? {
        names.firstIndex(of: name).map { weights[$0] }
    }

    /// The architecture's tensor plan, checked to describe these variables
    /// one for one: the same count, the trainables first (the plan puts the
    /// running statistics last, as the export does), each the size of its
    /// entry. Entry `i` is then variable `i`'s shape, kind and — through
    /// `weightTensorSections()` — section, which is how the analyzers place
    /// a variable instead of reading its graph name.
    func matchingWeightTensorPlan() throws -> [WeightTensorSpec] {
        let plan = architecture.weightTensorPlan()
        let planTrainables = plan.filter { $0.kind != .bnRunningStat }.count
        guard plan.count == names.count, planTrainables == trainableCount, weights.count == names.count else {
            throw AnalysisInitReferenceError.planDiffers(plan: plan.count, variables: names.count)
        }
        for (i, spec) in plan.enumerated() {
            guard (spec.kind == .bnRunningStat) == isRunningStatistic(at: i) else {
                throw AnalysisInitReferenceError.planEntryDiffers(
                    variable: names[i], planEntry: spec.name, detail: "trainable / running statistic order")
            }
            guard weights[i].count == spec.elementCount else {
                throw AnalysisInitReferenceError.planEntryDiffers(
                    variable: names[i], planEntry: spec.name,
                    detail: "\(weights[i].count) values where the plan has \(spec.elementCount)")
            }
        }
        return plan
    }

    func isRunningStatistic(at index: Int) -> Bool {
        index >= trainableCount
    }

    /// Where variable `index` started, from the init reference: the one
    /// lookup every analyzer uses.
    func start(ofVariableAt index: Int) throws -> AnalysisInitReference.Start {
        let name = names[index]
        if isRunningStatistic(at: index) {
            // Known only when the reference knows how the model started
            // them; a calibrated start is a GPU result, never exact.
            guard let initial = initReference.runningStatisticValues[name] else {
                return .runningStatistic(initial: nil, exact: false)
            }
            guard initial.count == weights[index].count else {
                throw AnalysisInitReferenceError.noInitialValues(name)
            }
            return .runningStatistic(initial: initial, exact: initReference.runningStatistics == .unit)
        }
        guard let initial = initReference.initialValues[name], initial.count == weights[index].count else {
            throw AnalysisInitReferenceError.noInitialValues(name)
        }
        return .trainable(initial: initial, exact: initReference.exactNames.contains(name))
    }
}

/// The optimizer state a numerics audit compares a snapshot's working weights
/// with, taken in the same cut as those weights.
enum AnalysisOptimizerState: Sendable {
    /// An inference network (the champion): no masters, no velocity.
    case inferenceNetwork
    /// The trainer's fp32 masters (nil when it computes in fp32 and keeps
    /// none), parallel to the snapshot's names, and its velocity in the
    /// trainer's layout (one tensor per trainable, or per trainable but the
    /// Engram tables when they train without momentum —
    /// `TrainerVelocityLayout`) — read in the same trainer-queue turn as the
    /// weights.
    case trainer(masters: [[Float]]?, velocity: [[Float]])
}

/// The initial values of an architecture's tensors, made by the network
/// builder itself — a `ChessNetwork` built under an init seed, the build every
/// fresh model's trainables come from (`ChessMPSNetwork(.randomWeights)`, a
/// fresh `ChessTrainer`, `--new-model`) — never by a second copy of its rules.
/// Every "init" figure an analyzer reports (initial L2 norms, ratios to init,
/// drift, the starting value-head bias, the audit's head-bias init mean) is
/// read from here, so a model built with another final init, draw prior,
/// branch or skip init, or SE bias init is compared with its own starting
/// point.
///
/// **Precision (lineage schema 8, analyzer coverage plan fix 12).** A bf16 or
/// fp16 build rounds its fp32 draw — and its constant inits (the draw prior,
/// ReZero α) — into its working variables, and the trainer seeds its fp32
/// masters from those rounded values, so the rounded values are the model's
/// real start. The reference is therefore built in the precision the model
/// was minted in (`ModelInitRecord.computeDataType`), not the precision it is
/// analyzed in: a bf16 model loaded with Load as Float32 still started from
/// bf16 values, and a reference built in fp32 would show drift on an
/// untrained model. When the mint's precision is unrecorded (a record before
/// schema 8, or no record), the reference is the fp32 build — the draw every
/// precision rounds from — and a tensor is exact only when its storage
/// ignores the compute dtype (an Engram table stored `fp32`) or every value is
/// unchanged by rounding to every format this app computes in
/// (`NumericFormat`): any other tensor may have been rounded at the mint, so
/// its start is not known exactly.
///
/// **BN running statistics** start the way the model's build started them
/// (`ModelInitRecord.runningStatisticsStart`): `unit` (mean 0, variance 1, a
/// fresh trainer) is exact; `calibrated_warmup` (GUI Build Network,
/// `--new-model`) is replayed — the warmup game drawn from the model's init
/// seed, the batch statistics of one GPU forward pass — and flagged inexact,
/// because that pass is not bit-reproducible across chips, OS builds or policy
/// tail precisions. A start that is unrecorded, a calibration this build does
/// not run, or a calibration under an unknown seed gives no init figure.
///
/// **Exactness of trainables.** With the model's recorded seed under the
/// current scheme (`ModelInitRecord`, `WeightInitScheme.current`) and its
/// recorded precision, every trainable's initial values are exact. Without the
/// seed the reference is built under `fallbackSeed`: a tensor the builder did
/// not draw from the seed (biases, BN γ/β, ReZero α, the draw prior, a
/// zero-initialized head, an identity-like projection —
/// `RandomTensorRole.isDrawnFromInitSeed`) is still exact, as the current
/// builder makes it for the model's architecture (format versions resolve
/// older files to the init they were built with); a drawn tensor gets a draw
/// of the same distribution, flagged inexact, and no drift. An unrecorded
/// precision narrows either set as described above.
struct AnalysisInitReference: Sendable {
    /// Why a reference was built without the model's own seed.
    enum FallbackReason: Sendable, Hashable, CustomStringConvertible {
        case seedNotRecorded
        case otherScheme(String)
        /// `WeightsInitialization.unresolved`'s reason, with whether the
        /// tensors the builder does not draw still hold its values.
        case unresolved(String, undrawnTensorsKnown: Bool)

        var description: String {
            switch self {
            case .seedNotRecorded: return "the model's init seed is not recorded"
            case .otherScheme(let scheme): return "the model's init scheme \(scheme) is not \(WeightInitScheme.current)"
            case .unresolved(let reason, let undrawnKnown):
                return "the weights' initialization is unresolved: \(reason)"
                    + (undrawnKnown ? "" : " (no tensor's start is known exactly)")
            }
        }
    }

    enum Basis: Sendable, Hashable {
        /// Built under the model's own init seed: every trainable exact.
        case modelInitSeed(UInt64)
        /// The model's seed is unknown: built under `fallbackSeed`, exact
        /// only for tensors not drawn from the seed.
        case fallbackSeed(FallbackReason)
    }

    /// The precision the model's weights were minted in, as far as its
    /// record says.
    enum MintPrecision: Sendable, Hashable {
        case recorded(ComputeDataType)
        /// Not recorded: the reference is the fp32 draw and only tensors no
        /// rounding changes are exact.
        case unrecorded
    }

    /// What the reference knows about where the BN running statistics
    /// started.
    enum RunningStatistics: Sendable, Hashable {
        /// Mean 0, variance 1: exact.
        case unit
        /// Replayed from the recorded calibration under the model's seed:
        /// flagged inexact.
        case calibratedWarmup
        /// No init figure, and why.
        case notKnown(reason: String)
    }

    /// Everything a reference is built from: the seed basis, the mint's
    /// precision and the running statistics' start. One value per model
    /// record, so every analyzer of a request reads the same answer.
    struct Recipe: Sendable, Hashable {
        let basis: Basis
        let mintPrecision: MintPrecision
        let runningStatistics: RunningStatistics

        /// The recipe for weights whose start `weights` describes.
        static func of(_ weights: WeightsInitialization) -> Recipe {
            switch weights {
            case .drawn(let record, _):
                return of(record)
            case .unresolved(let reason, let undrawnKnown):
                return Recipe(basis: .fallbackSeed(.unresolved(reason, undrawnTensorsKnown: undrawnKnown)),
                              mintPrecision: .unrecorded,
                              runningStatistics: .notKnown(reason: "the weights' initialization is unresolved"))
            }
        }

        /// The recipe for a model whose init record is `initialization` (nil
        /// when it has none).
        static func of(_ initialization: ModelInitRecord?) -> Recipe {
            let basis = AnalysisInitReference.basis(for: initialization)
            guard let initialization else {
                return Recipe(basis: basis, mintPrecision: .unrecorded,
                              runningStatistics: .notKnown(reason: "the model records no initialization"))
            }
            let precision: MintPrecision
            switch initialization.computeDataType {
            case .recorded(let dataType): precision = .recorded(dataType)
            case .unrecorded: precision = .unrecorded
            }
            let runningStatistics: RunningStatistics
            switch initialization.runningStatisticsStart {
            case .unrecorded:
                runningStatistics = .notKnown(
                    reason: "how they started is not recorded (a record before lineage schema \(LineageRecord.initStartFactsRequiredFromSchema))")
            case .recorded(.unit):
                runningStatistics = .unit
            case .recorded(let calibration):
                if calibration != .calibratedWarmupOfThisBuild {
                    runningStatistics = .notKnown(reason: "their recorded calibration is not the one this build replays")
                } else if case .modelInitSeed = basis {
                    runningStatistics = .calibratedWarmup
                } else {
                    runningStatistics = .notKnown(
                        reason: "their calibration's warmup game derives from the init seed, which the reference cannot use")
                }
            }
            return Recipe(basis: basis, mintPrecision: precision, runningStatistics: runningStatistics)
        }
    }

    /// Where a variable started, as the analyzers see it.
    enum Start: Sendable {
        case trainable(initial: [Float], exact: Bool)
        /// A BN running statistic: its initial values when the reference
        /// knows how the model started them (`RunningStatistics`), nil
        /// otherwise; `exact` only for a `unit` start.
        case runningStatistic(initial: [Float]?, exact: Bool)
    }

    /// One seeded build of an architecture: what `AnalysisInitReferenceCache`
    /// shares between analyses of the same request.
    struct Build: Sendable {
        /// The architecture as built: the analyzed one at the mint's
        /// precision (`buildArchitecture(analyzed:mintPrecision:)`).
        let architecture: NetworkArchitecture
        let seed: UInt64
        /// Whether the running statistics were calibrated on the warmup game
        /// (`ChessMPSNetwork(.randomWeights)`) rather than left at mean 0 /
        /// variance 1. The trainables are the same either way.
        let calibratedRunningStatistics: Bool
        /// Every graph variable name in `exportWeights()` order: trainables,
        /// then BN running statistics. Unique (checked).
        let variableNames: [String]
        let trainableCount: Int
        /// Each trainable's initial values, by graph variable name.
        let initialValues: [String: [Float]]
        /// Each BN running statistic's initial values, by graph variable name.
        let runningStatisticValues: [String: [Float]]
        /// The trainables the builder drew from the seed.
        let drawnNames: Set<String>
        /// The trainables stored fp32 under every compute dtype (an Engram
        /// table with `storage: fp32`): no mint precision rounds them.
        let fixedFloat32Names: Set<String>
    }

    /// The seed a reference is built under when the model's is unknown.
    static let fallbackSeed: UInt64 = 1

    /// The analyzed network's architecture (the precision it is analyzed in,
    /// which may differ from the build's).
    let architecture: NetworkArchitecture
    let basis: Basis
    let mintPrecision: MintPrecision
    let runningStatistics: RunningStatistics
    let variableNames: [String]
    let trainableCount: Int
    let initialValues: [String: [Float]]
    /// Trainables whose initial values are known exactly.
    let exactNames: Set<String>
    /// BN running statistics' initial values; empty when
    /// `runningStatistics` is `notKnown`.
    let runningStatisticValues: [String: [Float]]

    init(build: Build, recipe: Recipe, analyzedArchitecture: NetworkArchitecture) {
        architecture = analyzedArchitecture
        basis = recipe.basis
        mintPrecision = recipe.mintPrecision
        runningStatistics = recipe.runningStatistics
        variableNames = build.variableNames
        trainableCount = build.trainableCount
        initialValues = build.initialValues
        let byBasis: Set<String>
        switch recipe.basis {
        case .modelInitSeed: byBasis = Set(build.initialValues.keys)
        case .fallbackSeed(.unresolved(_, undrawnTensorsKnown: false)): byBasis = []
        case .fallbackSeed: byBasis = Set(build.initialValues.keys).subtracting(build.drawnNames)
        }
        switch recipe.mintPrecision {
        case .recorded:
            exactNames = byBasis
        case .unrecorded:
            exactNames = byBasis.filter { name in
                build.fixedFloat32Names.contains(name)
                    || (build.initialValues[name].map(Self.isUnchangedByEveryRounding) ?? false)
            }
        }
        switch recipe.runningStatistics {
        case .unit, .calibratedWarmup: runningStatisticValues = build.runningStatisticValues
        case .notKnown: runningStatisticValues = [:]
        }
    }

    /// Whether no format this app computes in changes any of `values`: then
    /// the mint's precision, whatever it was, left them as the fp32 build
    /// holds them.
    static func isUnchangedByEveryRounding(_ values: [Float]) -> Bool {
        values.allSatisfy { value in NumericFormat.allCases.allSatisfy { $0.round(value) == value } }
    }

    /// The basis for weights whose start `weights` describes.
    static func basis(for weights: WeightsInitialization) -> Basis {
        Recipe.of(weights).basis
    }

    static func basis(for initialization: ModelInitRecord?) -> Basis {
        guard let initialization else { return .fallbackSeed(.seedNotRecorded) }
        guard initialization.scheme == WeightInitScheme.current else {
            return .fallbackSeed(.otherScheme(initialization.scheme))
        }
        return .modelInitSeed(initialization.initSeed)
    }

    static func buildSeed(for basis: Basis) -> UInt64 {
        switch basis {
        case .modelInitSeed(let seed): return seed
        case .fallbackSeed: return fallbackSeed
        }
    }

    /// The architecture the reference is built as: `analyzed` at the mint's
    /// precision, or at fp32 when that is unrecorded (the unrounded draw).
    /// A narrow build needs a policy tail: the analyzed one when it fits,
    /// else the historical default. The tail changes no variable's initial
    /// value (every head variable is stored in the compute dtype, the tail
    /// only widens arithmetic); it changes only a calibration's last bits,
    /// which are flagged inexact anyway.
    static func buildArchitecture(analyzed: NetworkArchitecture, mintPrecision: MintPrecision) throws -> NetworkArchitecture {
        let target: ComputeDataType
        switch mintPrecision {
        case .recorded(let dataType): target = dataType
        case .unrecorded: target = .float32
        }
        guard analyzed.computeDataType != target else { return analyzed }
        let tail: PolicyTailPrecisionSetting?
        if target == .float32 {
            tail = nil
        } else if analyzed.policyTailPrecision.isConsistent(with: target) {
            tail = analyzed.policyTailPrecision
        } else {
            tail = .historical(for: target)
        }
        return try analyzed.withComputeDataType(target, tail: tail)
    }

    /// A description for the exports.
    var basisDescription: String {
        let precision: String
        switch mintPrecision {
        case .recorded(let dataType):
            precision = "built in the precision the model was minted in (\(dataType.rawValue))"
        case .unrecorded:
            precision = "the mint's precision is not recorded: built in float32, and a tensor is exact only when no "
                + "rounding to \(NumericFormat.allCases.map(\.rawValue).joined(separator: "/")) changes it"
        }
        let runningStatisticsText: String
        switch runningStatistics {
        case .unit:
            runningStatisticsText = "BN running statistics started at mean 0 / variance 1 (exact)"
        case .calibratedWarmup:
            runningStatisticsText = "BN running statistics replayed from the recorded warmup calibration (flagged inexact: "
                + "a GPU result, not bit-reproducible)"
        case .notKnown(let reason):
            runningStatisticsText = "BN running statistics have no init figures (\(reason))"
        }
        let trainables: String
        switch basis {
        case .modelInitSeed(let seed):
            trainables = "the model's own init seed \(seed) (\(WeightInitScheme.current)): initial values for every trainable"
        case .fallbackSeed(.unresolved(let reason, undrawnTensorsKnown: false)):
            trainables = "the weights' initialization is unresolved: \(reason); every trainable's init figure is from a build of the same architecture, none exact (no drift)"
        case .fallbackSeed(let reason):
            trainables = "\(reason); trainables not drawn from the seed known, drawn ones from a draw of the same distribution (no drift)"
        }
        return "\(trainables); \(precision); \(runningStatisticsText)"
    }

    /// Throws unless `names` / `trainableCount` (an analyzed network's, in
    /// export order) are this architecture's.
    func requireMatches(variableNames names: [String], trainableCount count: Int) throws {
        guard names == variableNames, count == trainableCount else {
            throw AnalysisInitReferenceError.variablesDiffer(
                analyzed: names.count, reference: variableNames.count,
                analyzedTrainables: count, referenceTrainables: trainableCount)
        }
    }

    /// The mean of trainable `name`'s initial values and whether they are
    /// the model's own (else the builder's values for an unresolved start).
    func initialMean(of name: String) throws -> (mean: Double, exact: Bool) {
        guard let values = initialValues[name], !values.isEmpty else {
            throw AnalysisInitReferenceError.noInitialValues(name)
        }
        return (values.reduce(0.0) { $0 + Double($1) } / Double(values.count), exactNames.contains(name))
    }

    /// The mean of trainable `name`'s initial values, which must be exact:
    /// the audit's head-bias yardstick.
    func exactInitialMean(of name: String) throws -> Double {
        guard let values = initialValues[name], !values.isEmpty else {
            throw AnalysisInitReferenceError.noInitialValues(name)
        }
        guard exactNames.contains(name) else { throw AnalysisInitReferenceError.initialValuesNotExact(name) }
        return values.reduce(0.0) { $0 + Double($1) } / Double(values.count)
    }

    /// One seeded build of `architecture`, its running statistics calibrated
    /// on the warmup game when `calibratedRunningStatistics` (the same
    /// `ChessMPSNetwork(.randomWeights)` a GUI build runs), else left at the
    /// builder's mean 0 / variance 1. Graph construction (and the
    /// calibration, which blocks on the GPU) is long synchronous work, so it
    /// runs on a GCD queue; the export runs on the network's own queue.
    static func makeBuild(architecture: NetworkArchitecture, seed: UInt64,
                          calibratedRunningStatistics: Bool) async throws -> Build {
        let network: ChessNetwork = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(with: Swift.Result(catching: { () throws -> ChessNetwork in
                    if calibratedRunningStatistics {
                        return try ChessMPSNetwork(.randomWeights(initSeed: seed), arch: architecture).network
                    }
                    return try ChessNetwork(arch: architecture, initialization: .seeded(initSeed: seed))
                }))
            }
        }
        let trainableNames = network.trainableVariables.map { $0.operation.name }
        let runningStatisticNames = network.bnRunningStatsVariables.map { $0.operation.name }
        let variableNames = trainableNames + runningStatisticNames
        var seen = Set<String>()
        for name in variableNames where !seen.insert(name).inserted {
            throw AnalysisInitReferenceError.duplicateVariableName(name)
        }
        // Plan entries pair with variables by position (`validateAgainstPlan`
        // checked it at build); `randomTensorRoles` is keyed by plan name.
        let plan = network.arch.weightTensorPlan()
        guard plan.count == variableNames.count else {
            throw AnalysisInitReferenceError.planDiffers(plan: plan.count, variables: variableNames.count)
        }
        var drawnNames = Set<String>()
        for (index, name) in trainableNames.enumerated()
        where network.randomTensorRoles[plan[index].name]?.isDrawnFromInitSeed == true {
            drawnNames.insert(name)
        }
        // Tables whose storage ignores the tower's compute dtype, by plan
        // name: their stored values are the fp32 draw whatever the mint's
        // precision was.
        var fixedFloat32PlanNames = Set<String>()
        for branch in network.arch.engram?.branches ?? [] where branch.storage == .fp32 {
            for head in branch.heads.indices { fixedFloat32PlanNames.insert(branch.tableTensorName(head: head)) }
        }
        var fixedFloat32Names = Set<String>()
        for (index, name) in trainableNames.enumerated() where fixedFloat32PlanNames.contains(plan[index].name) {
            fixedFloat32Names.insert(name)
        }
        let weights = try await network.exportWeights()
        guard weights.count == variableNames.count else {
            throw AnalysisInitReferenceError.exportCount(expected: variableNames.count, got: weights.count)
        }
        var initialValues: [String: [Float]] = [:]
        initialValues.reserveCapacity(trainableNames.count)
        for (name, values) in zip(trainableNames, weights) { initialValues[name] = values }
        var runningStatisticValues: [String: [Float]] = [:]
        runningStatisticValues.reserveCapacity(runningStatisticNames.count)
        for (name, values) in zip(runningStatisticNames, weights.dropFirst(trainableNames.count)) {
            runningStatisticValues[name] = values
        }
        return Build(architecture: architecture, seed: seed, calibratedRunningStatistics: calibratedRunningStatistics,
                     variableNames: variableNames, trainableCount: trainableNames.count,
                     initialValues: initialValues, runningStatisticValues: runningStatisticValues,
                     drawnNames: drawnNames, fixedFloat32Names: fixedFloat32Names)
    }
}

/// Init-reference builds shared by every analysis of one request (Run All's
/// champion and trainer, a CLI folder of files from one run): one build per
/// (build architecture, seed, running-statistics calibration), in flight or
/// finished. Make one per request; it holds every build it made until it is
/// released.
final class AnalysisInitReferenceCache: Sendable {
    private struct Key: Hashable, Sendable {
        let architecture: NetworkArchitecture
        let seed: UInt64
        let calibratedRunningStatistics: Bool
    }

    private let builds = SyncBox<[Key: Task<AnalysisInitReference.Build, Error>]>([:])

    func reference(architecture: NetworkArchitecture, initialization: ModelInitRecord?) async throws -> AnalysisInitReference {
        try await reference(architecture: architecture, recipe: .of(initialization))
    }

    func reference(architecture: NetworkArchitecture, weightsInitialization: WeightsInitialization) async throws -> AnalysisInitReference {
        try await reference(architecture: architecture, recipe: .of(weightsInitialization))
    }

    private func reference(architecture: NetworkArchitecture,
                           recipe: AnalysisInitReference.Recipe) async throws -> AnalysisInitReference {
        let key = Key(
            architecture: try AnalysisInitReference.buildArchitecture(analyzed: architecture,
                                                                      mintPrecision: recipe.mintPrecision),
            seed: AnalysisInitReference.buildSeed(for: recipe.basis),
            calibratedRunningStatistics: recipe.runningStatistics == .calibratedWarmup)
        // Creating the Task only schedules it; nothing in the locked section
        // suspends, and the Task body never touches the box.
        let build = builds.mutate { builds in
            if let existing = builds[key] { return existing }
            let started = Task {
                try await AnalysisInitReference.makeBuild(architecture: key.architecture, seed: key.seed,
                                                          calibratedRunningStatistics: key.calibratedRunningStatistics)
            }
            builds[key] = started
            return started
        }
        return AnalysisInitReference(build: try await build.value, recipe: recipe, analyzedArchitecture: architecture)
    }
}

enum AnalysisInitReferenceError: LocalizedError {
    case variablesDiffer(analyzed: Int, reference: Int, analyzedTrainables: Int, referenceTrainables: Int)
    case duplicateVariableName(String)
    case planDiffers(plan: Int, variables: Int)
    case planEntryDiffers(variable: String, planEntry: String, detail: String)
    case exportCount(expected: Int, got: Int)
    case noInitialValues(String)
    case initialValuesNotExact(String)

    var errorDescription: String? {
        switch self {
        case .variablesDiffer(let analyzed, let reference, let analyzedTrainables, let referenceTrainables):
            return "The init reference built from the architecture has \(reference) variables (\(referenceTrainables) trainable) where the analyzed network has \(analyzed) (\(analyzedTrainables) trainable), or their names differ"
        case .duplicateVariableName(let name):
            return "The architecture's build has two variables named \(name)"
        case .planDiffers(let plan, let variables):
            return "The architecture's tensor plan has \(plan) entries for \(variables) graph variables"
        case .planEntryDiffers(let variable, let planEntry, let detail):
            return "Graph variable \(variable) does not match its tensor plan entry \(planEntry): \(detail)"
        case .exportCount(let expected, let got):
            return "The init reference's export returned \(got) tensors for \(expected) variables"
        case .noInitialValues(let name):
            return "The init reference has no initial values of the analyzed size for \(name)"
        case .initialValuesNotExact(let name):
            return "The init reference does not know \(name)'s initial values exactly"
        }
    }
}
