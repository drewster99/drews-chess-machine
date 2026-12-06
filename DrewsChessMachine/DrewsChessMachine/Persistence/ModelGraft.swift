//
//  ModelGraft.swift
//  DrewsChessMachine
//
//  `--derive-model --graft-to`: the one derive that may change the tensor
//  layout. It makes a model of a TARGET architecture from a source model:
//  every target tensor whose name (after `--graft-map` renames) and on-disk
//  shape match a source tensor is copied bit-exact; every other target
//  tensor gets the value a fresh mint of the target would give it under the
//  graft's init seed. The motivating case is warm-starting a larger tower
//  from a trained smaller one — five trained blocks plus a sixth new one —
//  without a retrain, while the result still says exactly which tensors are
//  learned and which are new.
//
//  Why the target's fresh values come from a network build rather than a
//  CPU formula: the graph builder is the only definition of every tensor's
//  initial value (the drawn conv / FC weights, AND the constants — BN γ/β,
//  running statistics, biases, ReZero α, the W/D/L prior). `GraftFreshTarget`
//  builds the target with `.seeded(initSeed)` and reads those values back,
//  so an initialized tensor is bit-identical to the same tensor of a fresh
//  `--new-model` mint with that seed (minus `--new-model`'s BN warm-up, which
//  a graft does not run: a new BN layer keeps the builder's identity running
//  statistics, mean 0 / variance 1, and the record says so). The build reads
//  variables only — no forward pass, no training.
//
//  Trained sources. The in-place derive operations refuse a trained source
//  because their output keeps the source's `training_step` and lineage while
//  some of its weights were reset. A graft's output keeps NO `training_step`
//  and lists every tensor it initialized, so it claims nothing its weights do
//  not have; a trained source is therefore allowed — it is the point. The
//  source's step is recorded in the derivation record
//  (`source_training_step`), and the lineage continues the source's totals
//  (the copied weights carry that history) as a new derived run. That record
//  and lineage are also what keep a graft of a trained source trained in a
//  later derive's eyes: the in-place operations refuse a source whose
//  lineage or derivation history shows training, not only one whose
//  `training_step` does (`ModelDerivation.requireUntrainedSource`).
//
//  Trainer-state sources (owner decision 2026-12-04, which replaced "a
//  graft refuses a trainer-state file"). A graft whose target is the
//  source's architecture plus added Engram branches — nothing else changed,
//  no `--graft-map` — may take a trainer-state file and continue it: every
//  copied tensor keeps its fp32 master (the file's base tensor), BN
//  statistics and `opt.<name>.velocity` bit-exact; the new branch tensors
//  are drawn as any graft draws them (the file stores what the seeded
//  build's variables hold, which is what a fresh trainer seeds its masters
//  from) with zero velocity; and the trainer clock, schedule, gradient-norm
//  history and the source's lineage record (run, segment, corpus position,
//  random streams, dropout state) are carried as a precision derive of a
//  trainer-state file carries them. `--resume-exact` then continues the run
//  as its next segment and reports the added branches as the `graft` gap
//  (`TrainerStateCapture`). Any other target change refuses such a source:
//  velocity accumulated for one function means nothing for another.
//
//  Guardrails: the source must be a plain model file that the full loader
//  accepts; the target must validate; a `--graft-map` entry must name a real
//  source tensor and a real target tensor of the same on-disk shape; a
//  target tensor that a source tensor would fill by name but with a
//  different shape is refused rather than silently re-initialized (drop it
//  explicitly with `name=`); the output must load back as the target, and
//  every copied tensor is verified bit-identical in the written file.
//

import CryptoKit
import Foundation

// MARK: - Fresh target

/// The target architecture's tensors as a fresh mint under `initSeed` would
/// hold them, read from a seeded network build. Only `build` makes one, so
/// the values, the seed and the architecture cannot disagree.
struct GraftFreshTarget: Sendable {
    /// The target as built: every Engram hash seed stated (a left-out one
    /// derived from `initSeed`). The graft may still give a left-out seed the
    /// source's instead (`ModelDerivation.targetHashSeeds`); no tensor value
    /// depends on a hash seed, so the fresh tensors stay valid.
    let architecture: NetworkArchitecture
    /// The target as its architecture file states it: a left-out hash seed
    /// still `derivedFromModelInitSeed`.
    let statedArchitecture: NetworkArchitecture
    let initSeed: UInt64
    /// On-disk (PyTorch state_dict layout) tensors, in plan order.
    let tensors: [SafetensorsTensor]
    /// The distribution each drawn tensor came from, by plan name.
    let randomTensorRoles: [String: RandomTensorRole]

    private init(architecture: NetworkArchitecture, statedArchitecture: NetworkArchitecture, initSeed: UInt64,
                 tensors: [SafetensorsTensor], randomTensorRoles: [String: RandomTensorRole]) {
        self.architecture = architecture
        self.statedArchitecture = statedArchitecture
        self.initSeed = initSeed
        self.tensors = tensors
        self.randomTensorRoles = randomTensorRoles
    }

    /// Build `architecture` with `.seeded(initSeed)` (inference BN mode, no
    /// BN warm-up) and read its tensors back. Blocks the calling thread for
    /// the build and one variable read; call it from a CLI thread or a
    /// dispatch queue, never from the Swift concurrency pool.
    ///
    /// An Engram branch the target's architecture file left without a hash
    /// seed gets `EngramBranchHasher.branchSeed(initSeed:branchName:)` here,
    /// so `architecture` states every seed; a stated seed, 0 included, wins
    /// over the init seed. The graft itself then gives a left-out seed of a
    /// branch whose tables it copies the source branch's seed instead
    /// (`ModelDerivation.targetHashSeeds`).
    static func build(architecture statedArchitecture: NetworkArchitecture, initSeed: UInt64) throws -> GraftFreshTarget {
        let architecture = statedArchitecture.resolvingEngramHashSeeds(initSeed: initSeed)
        let network = try ChessNetwork(arch: architecture, bnMode: .inference,
                                       initialization: .seeded(initSeed: initSeed))
        let weights = try network.exportWeightsBlocking()
        let plan = architecture.weightTensorPlan()
        guard weights.count == plan.count else {
            throw ModelDerivation.GraftError.freshTargetIncomplete(exported: weights.count, plan: plan.count)
        }
        var tensors: [SafetensorsTensor] = []
        tensors.reserveCapacity(plan.count)
        for (spec, native) in zip(plan, weights) {
            let (shape, data) = SafetensorsModelIO.toTorchLayout(kind: spec.kind, nativeShape: spec.shape, data: native)
            tensors.append(SafetensorsTensor(name: spec.name, shape: shape, data: data))
        }
        return GraftFreshTarget(architecture: architecture, statedArchitecture: statedArchitecture, initSeed: initSeed,
                                tensors: tensors,
                                randomTensorRoles: network.randomTensorRoles)
    }
}

// MARK: - Graft map

/// `--graft-map` parsed: how source tensor names move into the target.
///
/// Syntax: comma-separated `old=new` pairs.
/// - `old=new` renames one source tensor (exact names).
/// - `old.=new.` — both sides ending in `.` — renames every source tensor
///   whose name starts with `old.` (e.g. `blocks.2.=blocks.3.` moves a
///   whole block when one is inserted before it).
/// - `old=` (empty right side) drops that source tensor, so a target tensor
///   of the same name but a different shape is initialized instead of
///   refused.
/// A source tensor matched by more than one entry is refused, never
/// resolved by precedence.
struct GraftMap: Sendable, Equatable {
    struct Entry: Sendable, Equatable {
        let old: String
        /// nil = drop.
        let new: String?
        var isPrefix: Bool { old.hasSuffix(".") }
    }
    let entries: [Entry]

    static let empty = GraftMap(entries: [])

    /// The text as recorded (`old=new,…`, in the given order).
    var recordedText: String {
        entries.map { "\($0.old)=\($0.new ?? "")" }.joined(separator: ",")
    }

    static func parse(_ text: String) throws -> GraftMap {
        var entries: [Entry] = []
        for raw in text.split(separator: ",", omittingEmptySubsequences: false) {
            let pair = raw.trimmingCharacters(in: .whitespaces)
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2, !parts[0].isEmpty else {
                throw ModelDerivation.GraftError.badGraftMap(detail: "'\(pair)' is not old=new (or old= to drop)")
            }
            let old = String(parts[0])
            let new = parts[1].isEmpty ? nil : String(parts[1])
            if let new, old.hasSuffix(".") != new.hasSuffix(".") {
                throw ModelDerivation.GraftError.badGraftMap(
                    detail: "'\(pair)': a prefix rename needs both sides to end in '.'")
            }
            guard !entries.contains(where: { $0.old == old }) else {
                throw ModelDerivation.GraftError.badGraftMap(detail: "'\(old)' appears twice")
            }
            entries.append(Entry(old: old, new: new))
        }
        return GraftMap(entries: entries)
    }

    /// Where `sourceName` goes: `.unchanged`, `.renamed(to:)` or `.dropped`.
    enum Destination: Equatable { case unchanged, renamed(String), dropped }

    func destination(of sourceName: String) throws -> Destination {
        let matches = entries.filter { $0.isPrefix ? sourceName.hasPrefix($0.old) : sourceName == $0.old }
        guard matches.count <= 1 else {
            throw ModelDerivation.GraftError.badGraftMap(
                detail: "source tensor '\(sourceName)' is matched by \(matches.map(\.old).joined(separator: " and "))")
        }
        guard let entry = matches.first else { return .unchanged }
        guard let new = entry.new else { return .dropped }
        if entry.isPrefix {
            return .renamed(new + sourceName.dropFirst(entry.old.count))
        }
        return .renamed(new)
    }
}

// MARK: - Engine

extension ModelDerivation {

    /// The derivation-record operation name of a graft.
    static let graftOperationName = "graft"
    /// The graft record's argument stating the source file's
    /// `training_step` — the output carries none of its own, so this is
    /// where a later derive learns the grafted weights were trained.
    static let graftSourceTrainingStepArgument = "source_training_step"

    /// The graft's target architecture with its Engram hash seeds settled.
    /// A target branch whose table(s) come from a source branch's table(s)
    /// (by name or `--graft-map`) must index them as the source did, or the
    /// trained rows would be read by other positions: the copied head's bit
    /// field (word, offset, width) must equal the source head's, under the
    /// same feature set and algorithm, and the seed — per feature set, each
    /// set having its own — is the source set's: taken when the target's
    /// architecture file left it out, refused when it states another. A branch
    /// with no copied table keeps the fresh target's seed (stated, or derived
    /// from the init seed). `copiedFrom` maps a target tensor to the source
    /// tensor it was copied from.
    static func targetHashSeeds(fresh: GraftFreshTarget, sourceArchitecture: NetworkArchitecture,
                                copiedFrom: [String: String]) throws -> NetworkArchitecture {
        guard var configuration = fresh.statedArchitecture.engram else {
            return fresh.architecture
        }
        guard let freshBranches = fresh.architecture.engram?.branches,
              freshBranches.count == configuration.branches.count else {
            throw GraftError.freshTargetMismatch(detail: "the built target's Engram branches differ from the stated target's")
        }
        // Source table tensor name -> (branch, feature set entry, head within it).
        var sourceTables: [String: (branch: EngramBranch, entry: EngramFeatureSetHash, head: Int)] = [:]
        for branch in sourceArchitecture.engram?.branches ?? [] {
            for (globalHead, location) in branch.headLocations.enumerated() {
                sourceTables[branch.tableTensorName(head: globalHead)] =
                    (branch, branch.featureSets[location.featureSet], location.head)
            }
        }
        for index in configuration.branches.indices {
            let branch = configuration.branches[index]
            let firstHeads = branch.firstHeadOfFeatureSet
            // Each feature set has its own hash words and seed, so each is
            // settled from its own copied heads.
            for (setIndex, entry) in branch.featureSets.enumerated() {
                var sources: [(branch: EngramBranch, seed: UInt64)] = []
                for head in entry.hash.heads.indices {
                    let globalHead = firstHeads[setIndex] + head
                    guard let sourceName = copiedFrom[branch.tableTensorName(head: globalHead)] else { continue }
                    guard let source = sourceTables[sourceName] else {
                        throw GraftError.copiedTableIndexedDifferently(
                            branch: branch.name,
                            detail: "table \(globalHead) is copied from '\(sourceName)', not a source Engram table")
                    }
                    // The row a key selects is the head's bit field of its
                    // set's hash word: the copy reads the table as trained
                    // only when the field (word, offset, width) is the same —
                    // a target that appends heads keeps the earlier heads'
                    // fields — under the same keys (feature set) and
                    // algorithm (the seed is settled below).
                    let targetField = try entry.hash.layout().heads[head]
                    let sourceField = try source.entry.hash.layout().heads[source.head]
                    guard targetField.word == sourceField.word, targetField.bitOffset == sourceField.bitOffset,
                          targetField.bitCount == sourceField.bitCount else {
                        throw GraftError.copiedTableIndexedDifferently(
                            branch: branch.name,
                            detail: "table \(globalHead) takes bits \(targetField.bitOffset)+\(targetField.bitCount) of "
                                + "hash word \(targetField.word), but source '\(sourceName)' was trained on bits "
                                + "\(sourceField.bitOffset)+\(sourceField.bitCount) of word \(sourceField.word)")
                    }
                    guard source.entry.featureSet == entry.featureSet,
                          source.entry.hash.algorithm == entry.hash.algorithm else {
                        throw GraftError.copiedTableIndexedDifferently(
                            branch: branch.name,
                            detail: "table \(globalHead) (feature set \(entry.featureSet.rawValue)) is copied from "
                                + "'\(sourceName)' of feature set \(source.entry.featureSet.rawValue) of source branch "
                                + "'\(source.branch.name)'; its feature set or hash algorithm differs")
                    }
                    guard case .stated(let sourceSeed) = source.entry.hash.seed else {
                        throw GraftError.freshTargetMismatch(detail: "source branch '\(source.branch.name)' states no hash seed")
                    }
                    sources.append((source.branch, sourceSeed))
                }
                guard let first = sources.first else {
                    configuration.branches[index].featureSets[setIndex].hash.seed =
                        freshBranches[index].featureSets[setIndex].hash.seed
                    continue
                }
                let seeds = Set(sources.map(\.seed))
                guard seeds.count == 1 else {
                    throw GraftError.copiedTablesFromDifferentHashSeeds(branch: branch.name, sourceSeeds: seeds.sorted())
                }
                switch entry.hash.seed {
                case .derivedFromModelInitSeed:
                    configuration.branches[index].featureSets[setIndex].hash.seed = .stated(first.seed)
                case .stated(let targetSeed):
                    guard targetSeed == first.seed else {
                        throw GraftError.copiedTableHashSeedDiffers(branch: branch.name, targetSeed: targetSeed,
                                                                    sourceBranch: first.branch.name, sourceSeed: first.seed)
                    }
                }
            }
        }
        var target = fresh.statedArchitecture
        target.engram = configuration
        try target.requireEngramHashSeedsStated()
        return target
    }

    /// How the graft's init seed was chosen, as its derivation record's
    /// arguments: `init_seed_origin` = `entered` (`--init-seed`) or `run_seed`,
    /// and for a run seed the seed (`run_master_seed`, decimal), how it was
    /// chosen (`run_seed_origin`: configured / command_line / drawn) and the
    /// stream derivation it was named under — the seed `--seed` reproduces the
    /// graft with. (Grafts before phase 6a recorded `entered` or `drawn`.)
    static func initSeedOriginArguments(_ source: ModelInitSeedSource) -> [String: String] {
        switch source {
        case .entered:
            return ["init_seed_origin": "entered"]
        case let .runSeed(masterSeed, seedOrigin, streamDerivation):
            return ["init_seed_origin": "run_seed",
                    "run_master_seed": String(masterSeed),
                    "run_seed_origin": seedOrigin.rawValue,
                    "run_seed_stream_derivation": streamDerivation]
        }
    }
    /// The Engram branches `target` adds to `source` when that is the only
    /// difference: `target` with those branches removed equals `source`
    /// (every other field, and every branch the source has, unchanged and in
    /// order), and at least one is added. nil otherwise. The one rule for
    /// which architecture change a trainer state survives besides precision:
    /// the added branches' tensors are new trainables, and every other
    /// tensor keeps its name, shape and role, so its velocity still belongs
    /// to it. Used by the graft of a trainer-state file and by the resume
    /// that continues one (`TrainerStateCapture`).
    static func engramBranchesAdded(to source: NetworkArchitecture, in target: NetworkArchitecture) -> [String]? {
        let sourceNames = Set((source.engram?.branches ?? []).map(\.name))
        let targetBranches = target.engram?.branches ?? []
        let added = targetBranches.filter { !sourceNames.contains($0.name) }
        guard !added.isEmpty else { return nil }
        let kept = targetBranches.filter { sourceNames.contains($0.name) }
        var withoutAdded = target
        withoutAdded.engram = kept.isEmpty ? nil : EngramConfiguration(branches: kept)
        guard withoutAdded == source else { return nil }
        return added.map(\.name)
    }

    /// `per_tensor_init` value of an initialized tensor the builder sets to
    /// a fixed value (biases, BN, ReZero α, priors) rather than drawing.
    static let builderConstantInit = "builder_constant"

    enum GraftError: Error, CustomStringConvertible, Equatable {
        case freshTargetIncomplete(exported: Int, plan: Int)
        case freshTargetMismatch(detail: String)
        case badGraftMap(detail: String)
        case mapNamesUnknownSourceTensor(entry: String)
        case mapNamesUnknownTargetTensor(source: String, target: String)
        case mapShapeMismatch(source: String, sourceShape: [Int], target: String, targetShape: [Int])
        case sameNameShapeMismatch(name: String, sourceShape: [Int], targetShape: [Int])
        case twoSourcesForOneTarget(target: String, sources: [String])
        case copiedTensorChangedInOutput(name: String)
        /// A target branch states a hash seed other than the source branch's
        /// whose table it copies: the copied rows would be read by other keys.
        case copiedTableHashSeedDiffers(branch: String, targetSeed: UInt64, sourceBranch: String, sourceSeed: UInt64)
        /// A target branch's tables come from source branches with different
        /// hash seeds; no one seed reads them all as they were trained.
        case copiedTablesFromDifferentHashSeeds(branch: String, sourceSeeds: [UInt64])
        /// A copied table would be indexed differently in the target (another
        /// head, feature set, algorithm or head layout).
        case copiedTableIndexedDifferently(branch: String, detail: String)

        var description: String {
            switch self {
            case let .freshTargetIncomplete(exported, plan):
                return "the target build exported \(exported) tensors but its plan names \(plan)"
            case let .freshTargetMismatch(detail):
                return "internal error: the fresh target does not match the graft target (\(detail))"
            case let .badGraftMap(detail):
                return "--graft-map: \(detail)"
            case let .mapNamesUnknownSourceTensor(entry):
                return "--graft-map entry '\(entry)' matches no tensor of the source model"
            case let .mapNamesUnknownTargetTensor(source, target):
                return "--graft-map moves '\(source)' to '\(target)', which the target architecture does not have"
            case let .mapShapeMismatch(source, sourceShape, target, targetShape):
                return "--graft-map moves '\(source)' \(sourceShape) to '\(target)' \(targetShape): shapes differ"
            case let .sameNameShapeMismatch(name, sourceShape, targetShape):
                return "'\(name)' is \(sourceShape) in the source but \(targetShape) in the target; refusing to "
                    + "re-initialize a source tensor silently — add '\(name)=' to --graft-map to drop it and "
                    + "initialize the target's"
            case let .twoSourcesForOneTarget(target, sources):
                return "target tensor '\(target)' would be filled by \(sources.joined(separator: " and "))"
            case let .copiedTensorChangedInOutput(name):
                return "the written file's '\(name)' differs from the source tensor it was copied from"
            case let .copiedTableHashSeedDiffers(branch, targetSeed, sourceBranch, sourceSeed):
                return "Engram branch '\(branch)' copies its table(s) from source branch '\(sourceBranch)' (hash seed "
                    + "\(sourceSeed)) but states hash seed \(targetSeed): positions would read other rows of the trained "
                    + "table. State \(sourceSeed), leave the seed out (it then takes the source's), or drop the tables "
                    + "with --graft-map"
            case let .copiedTablesFromDifferentHashSeeds(branch, sourceSeeds):
                return "Engram branch '\(branch)' copies tables trained under different hash seeds "
                    + "(\(sourceSeeds.map(String.init).joined(separator: ", "))); no one seed reads them all as trained"
            case let .copiedTableIndexedDifferently(branch, detail):
                return "Engram branch '\(branch)': \(detail); the copied table would be read by other keys"
            }
        }
    }

    /// What `graft` produced.
    struct GraftResult: Sendable {
        let data: Data
        let sourceArchitecture: NetworkArchitecture
        let targetArchitecture: NetworkArchitecture
        let record: DerivationRecord
        let lineage: LineageRecord
        let copied: [String]
        let initialized: [String]
        let dropped: [String]
        let sourceArchitectureFormat: ArchitectureFormat.DecodeFormat
        /// A trainer-state source's carried trainer state: the velocity
        /// tensors copied and those started at zero. nil for a plain source.
        let trainerState: GraftedTrainerState?
    }

    /// The optimizer state a graft of a trainer-state file wrote.
    struct GraftedTrainerState: Sendable, Equatable {
        /// The Engram branches the target added.
        let addedEngramBranches: [String]
        /// `opt.<name>.velocity` tensors copied bit-exact from the source.
        let copiedVelocity: [String]
        /// `opt.<name>.velocity` tensors of the new trainables, all zero.
        let zeroVelocity: [String]
        /// The trainer clock carried.
        let trainerCompletedSteps: Int
    }

    /// The graft-record argument naming the Engram branches a graft of a
    /// trainer-state file added (comma-separated).
    static let graftAddedEngramBranchesArgument = "added_engram_branches"
    /// The argument stating how a graft of a trainer-state file set the
    /// optimizer velocity.
    static let graftVelocityArgument = "velocity"

    /// Graft the model in `sourceData` onto `fresh.architecture`. Pure: no
    /// file, log or GPU work of its own (`fresh` was built beforehand; the
    /// grafted weights' test-set results come from `testSetEvaluation`). `targetPreset`
    /// is the target's preset name, nil for a target given as an
    /// architecture file; `newName` renames the output
    /// (`ModelNaming.ofGraft`).
    static func graft(
        sourceData: Data,
        sourceName: String,
        fresh: GraftFreshTarget,
        targetLabel: String,
        targetPreset: String?,
        map: GraftMap,
        initSeedOrigin: ModelInitSeedSource,
        newModelID: String,
        createdAtUnix: Int64,
        build: String,
        invocationArguments: [String],
        renamedTo newName: String?,
        testSetEvaluation: ModelTestSetEvaluation
    ) throws -> GraftResult {
        let (allSourceTensors, sourceMetadata) = try SafetensorsFile.decode(sourceData)
        let parentModelID = try requireModelID(metadata: sourceMetadata, sourceName: sourceName)
        // A trainer-state source is taken only for a target that adds Engram
        // branches and changes nothing else (checked once the target's hash
        // seeds are settled, below).
        let sourceTrainerStateEvidence = trainerStateEvidence(tensors: allSourceTensors, metadata: sourceMetadata)
        if let sourceTrainerStateEvidence, !map.entries.isEmpty {
            throw DeriveError.sourceHasOptimizerState(
                source: sourceName,
                detail: "\(sourceTrainerStateEvidence); a graft of a trainer-state file takes no --graft-map: every "
                    + "tensor keeps its name, so its velocity still belongs to it")
        }
        // The full loader must accept the source (plan, dims, value-head
        // marker, trainer schedule and history).
        let sourceDecoded = try SafetensorsModelIO.decode(sourceData, valueHead: .asStored, source: sourceName)
        let sourceLineage = try SafetensorsModelIO.lineage(
            fromMetadata: sourceMetadata, formatVersion: sourceDecoded.architectureFormat.formatVersion)
        // The velocity tensors of a trainer-state source travel by trainable
        // name, not through the routing below.
        let sourceVelocityNames = sourceTrainerStateEvidence == nil ? Set<String>() : Set(
            sourceDecoded.architecture.trainableTensorPlan().map { SafetensorsModelIO.velocityTensorName(forTrainable: $0.name) })
        let sourceTensors = allSourceTensors.filter { !sourceVelocityNames.contains($0.name) }
        var sourceVelocity: [String: SafetensorsTensor] = [:]
        for tensor in allSourceTensors where sourceVelocityNames.contains(tensor.name) {
            sourceVelocity[tensor.name] = tensor
        }
        // A source trained without table momentum (`engram_table_momentum`
        // off, which `touched_rows` requires) carries no velocity for its
        // Engram tables (`TrainerVelocityLayout`). The output keeps that
        // layout — no velocity for any table, copied or new — so a graft
        // never writes table velocity back into a file whose run has none.
        let sourceHasNoTableVelocity = sourceTrainerStateEvidence != nil
            && TrainerVelocityLayout.hasEngramTables(sourceDecoded.architecture)
            && Set(sourceVelocity.keys) == Set(TrainerVelocityLayout.everyTrainableExceptEngramTables
                .velocityTensorNames(sourceDecoded.architecture))

        let freshTarget = fresh.architecture
        do {
            try freshTarget.validate()
        } catch {
            throw DeriveError.invalidTargetArchitecture(detail: String(describing: error))
        }
        let plan = freshTarget.weightTensorPlan()
        guard fresh.tensors.count == plan.count else {
            throw GraftError.freshTargetMismatch(detail: "\(fresh.tensors.count) tensors for a \(plan.count)-tensor plan")
        }
        for (spec, tensor) in zip(plan, fresh.tensors)
        where tensor.name != spec.name || tensor.shape != SafetensorsModelIO.torchShape(for: spec) {
            throw GraftError.freshTargetMismatch(detail: "'\(tensor.name)' \(tensor.shape) vs plan '\(spec.name)'")
        }
        var targetIndexByName: [String: Int] = [:]
        for (index, tensor) in fresh.tensors.enumerated() { targetIndexByName[tensor.name] = index }

        // Every map entry must match something in the source.
        for entry in map.entries {
            let matches = sourceTensors.contains { entry.isPrefix ? $0.name.hasPrefix(entry.old) : $0.name == entry.old }
            guard matches else { throw GraftError.mapNamesUnknownSourceTensor(entry: entry.old) }
        }

        // Route each source tensor to its target slot (or drop it).
        var sourceForTarget: [String: [SafetensorsTensor]] = [:]
        var renamedFrom: [String: String] = [:]
        var dropped: [String] = []
        for tensor in sourceTensors {
            switch try map.destination(of: tensor.name) {
            case .dropped:
                dropped.append(tensor.name)
            case .unchanged:
                if let index = targetIndexByName[tensor.name] {
                    let targetShape = fresh.tensors[index].shape
                    guard targetShape == tensor.shape else {
                        throw GraftError.sameNameShapeMismatch(
                            name: tensor.name, sourceShape: tensor.shape, targetShape: targetShape)
                    }
                    sourceForTarget[tensor.name, default: []].append(tensor)
                } else {
                    dropped.append(tensor.name)
                }
            case .renamed(let targetName):
                guard let index = targetIndexByName[targetName] else {
                    throw GraftError.mapNamesUnknownTargetTensor(source: tensor.name, target: targetName)
                }
                let targetShape = fresh.tensors[index].shape
                guard targetShape == tensor.shape else {
                    throw GraftError.mapShapeMismatch(
                        source: tensor.name, sourceShape: tensor.shape, target: targetName, targetShape: targetShape)
                }
                sourceForTarget[targetName, default: []].append(tensor)
                renamedFrom[targetName] = tensor.name
            }
        }
        for (targetName, sources) in sourceForTarget where sources.count > 1 {
            throw GraftError.twoSourcesForOneTarget(target: targetName, sources: sources.map(\.name).sorted())
        }
        // The architecture the file states: a copied Engram table keeps the
        // hash its rows were trained under.
        let target = try targetHashSeeds(
            fresh: fresh, sourceArchitecture: sourceDecoded.architecture,
            copiedFrom: sourceForTarget.compactMapValues { $0.first?.name })

        // A trainer-state source: the target must be the source plus Engram
        // branches, so every source tensor lands on itself, and the source
        // must be resumable (schedule and lineage record).
        let carried: CarriedSourceTrainerState?
        let addedEngramBranches: [String]
        if let sourceTrainerStateEvidence {
            guard let added = engramBranchesAdded(to: sourceDecoded.architecture, in: target) else {
                throw DeriveError.sourceHasOptimizerState(
                    source: sourceName,
                    detail: "\(sourceTrainerStateEvidence); a graft takes a trainer-state file only when the target "
                        + "architecture is the source's plus added Engram branches and nothing else changes — any other "
                        + "change alters what the saved velocity was accumulated for")
            }
            guard dropped.isEmpty else {
                throw DeriveError.sourceHasOptimizerState(
                    source: sourceName,
                    detail: "\(sourceTrainerStateEvidence); the graft would drop \(dropped.joined(separator: ", "))")
            }
            carried = try CarriedSourceTrainerState(of: sourceDecoded, lineage: sourceLineage, sourceName: sourceName)
            addedEngramBranches = added
        } else {
            carried = nil
            addedEngramBranches = []
        }

        // Assemble the output in plan order.
        var outputTensors: [SafetensorsTensor] = []
        outputTensors.reserveCapacity(plan.count)
        var copied: [String] = []
        var copiedRecord: [String] = []
        var initialized: [String] = []
        var perTensorInit: [String: String] = [:]
        for (spec, freshTensor) in zip(plan, fresh.tensors) {
            if let source = sourceForTarget[freshTensor.name]?.first {
                outputTensors.append(SafetensorsTensor(name: freshTensor.name, shape: freshTensor.shape, data: source.data))
                copied.append(freshTensor.name)
                if let from = renamedFrom[freshTensor.name] {
                    copiedRecord.append("\(from) -> \(freshTensor.name)")
                } else {
                    copiedRecord.append(freshTensor.name)
                }
            } else {
                outputTensors.append(freshTensor)
                initialized.append(freshTensor.name)
                switch spec.kind {
                case .conv, .linear, .embeddingTable:
                    // Every conv / FC weight and Engram table is initialized
                    // by a recorded role (a draw or a configured constant);
                    // one without a recorded role is a build defect.
                    guard let role = fresh.randomTensorRoles[freshTensor.name] else {
                        throw GraftError.freshTargetMismatch(detail: "no recorded draw for '\(freshTensor.name)'")
                    }
                    perTensorInit[freshTensor.name] = role.rawValue
                case .bias, .bnAffine, .bnRunningStat, .scalar:
                    perTensorInit[freshTensor.name] = builderConstantInit
                }
            }
        }

        // A trainer-state source's velocity, in the target's trainable order:
        // each copied trainable's from the source bit-exact, each new one's
        // zero (a fresh trainer's velocity). Every source velocity tensor
        // must find its trainable in the target, unchanged in size.
        var velocityTensors: [SafetensorsTensor] = []
        var copiedVelocity: [String] = []
        var zeroVelocity: [String] = []
        if carried != nil {
            let initializedNames = Set(initialized)
            for spec in freshTarget.trainableTensorPlan() where !(sourceHasNoTableVelocity && spec.kind == .embeddingTable) {
                let name = SafetensorsModelIO.velocityTensorName(forTrainable: spec.name)
                if let source = sourceVelocity[name] {
                    guard source.data.count == spec.elementCount else {
                        throw DeriveError.trainerStateLayoutChanged(
                            detail: "'\(name)' holds \(source.data.count) values; the target trainable has \(spec.elementCount)")
                    }
                    velocityTensors.append(SafetensorsTensor(name: name, shape: [spec.elementCount], data: source.data))
                    copiedVelocity.append(name)
                } else {
                    // Only a tensor the graft drew starts with no momentum; a
                    // copied tensor without velocity would lose the saved
                    // run's optimizer state silently.
                    guard initializedNames.contains(spec.name) else {
                        throw DeriveError.trainerStateLayoutChanged(
                            detail: "the source has no '\(name)' for '\(spec.name)', which the graft copied")
                    }
                    velocityTensors.append(SafetensorsTensor(
                        name: name, shape: [spec.elementCount], data: [Float](repeating: 0, count: spec.elementCount)))
                    zeroVelocity.append(name)
                }
            }
            let unplaced = Set(sourceVelocity.keys).subtracting(copiedVelocity)
            guard unplaced.isEmpty else {
                throw DeriveError.trainerStateLayoutChanged(
                    detail: "the target has no trainable for \(unplaced.sorted().joined(separator: ", "))")
            }
        }

        // The record. The source's training step is stated here because a
        // graft of a plain source does not carry it (see the file header).
        var arguments: [String: String] = [
            "target": targetLabel,

            "bn_running_stats": "copied BN layers keep the source's; new BN layers start at the builder's "
                + "identity statistics (mean 0, variance 1), not recalibrated",
        ]
        for (key, value) in initSeedOriginArguments(initSeedOrigin) {
            arguments[key] = value
        }
        if !map.entries.isEmpty { arguments["graft_map"] = map.recordedText }
        if let step = sourceMetadata[SafetensorsModelIO.Key.trainingStep] {
            arguments[graftSourceTrainingStepArgument] = step
        }
        if carried != nil {
            arguments[graftAddedEngramBranchesArgument] = addedEngramBranches.joined(separator: ",")
            arguments[graftVelocityArgument] = "copied for every copied trainable; zero for the "
                + "\(zeroVelocity.count) new trainable(s)"
        }
        var operation = OperationRecord(
            operation: graftOperationName, arguments: arguments,
            changedArchitectureFields: ["*"], rewrittenTensors: initialized)
        operation.copiedTensors = copiedRecord
        operation.droppedTensors = dropped
        operation.initSeed = String(fresh.initSeed)
        operation.initRuleVersion = WeightInitScheme.current
        operation.perTensorInit = perTensorInit
        let record = DerivationRecord(
            modelID: newModelID,
            parentModelID: parentModelID,
            sourceFile: sourceName,
            sourceSHA256: SHA256.hash(data: sourceData).map { String(format: "%02x", $0) }.joined(),
            sourceFormatVersion: sourceDecoded.architectureFormat.formatVersion,
            createdAtUnix: createdAtUnix,
            build: build,
            operations: [operation],
            trainerState: try carried.map { carried in
                CarriedTrainerState(
                    segmentID: carried.record.run.segmentID,
                    trainerCompletedSteps: carried.schedule.completedTrainSteps,
                    sourceArchitecture: String(decoding: try JSONEncoder().encode(sourceDecoded.architecture), as: UTF8.self),
                    sourceArchitectureFormatVersion: ArchitectureFormat.currentVersion)
            })

        // Lineage: for a plain source, a new derived run continuing the
        // source's totals; for a trainer-state source, the source's record
        // (below). The
        // source's step is its step reading, under its own format and
        // writer (the record's `source_training_step` above stays the value
        // as the source stated it; the decode above already put a pre-v11
        // source's legacy entry on its format's log).
        let sourceStepReading = sourceDecoded.file.trainingStepReading
        let lineage: LineageRecord
        if let carried {
            // The output holds the source's trainer state, so it carries the
            // source's record — run, segment, clock, corpus position,
            // streams, build, device and fingerprint — and `--resume-exact`
            // continues that run as its next segment, the added branches
            // reported as the `graft` gap. Only the derivation history and
            // the naming change (as for a precision derive of a trainer file).
            lineage = try carried.record.carryingTrainerState(
                through: record,
                naming: try ModelNaming.ofGraft(of: carried.record.modelNaming, targetPreset: targetPreset,
                                                renamedTo: newName))
        } else {
            let sourceParent = LineageTracker.ParentFile(
                modelID: parentModelID,
                contentSHA256: sourceMetadata[SafetensorsFile.contentHashKey],
                trainerCompletedSteps: sourceStepReading.trainerStepOrStatedStep,
                lineage: sourceLineage,
                derivationHistory: try LineageTracker.ParentFile.derivationHistory(lineage: sourceLineage, metadata: sourceMetadata))
            lineage = try LineageTracker.untrainedCopyRecord(
                source: sourceParent, derivation: record,
                sourceArchitecture: try LineageRecord.AncestorRun.ArchitectureAtDeparture.ifChanged(
                    from: sourceDecoded.architecture, to: target, sourceMetadata: sourceMetadata,
                    sourceFormatVersion: sourceDecoded.architectureFormat.formatVersion, sourceName: sourceName),
                naming: try ModelNaming.ofGraft(of: sourceLineage.record?.modelNaming ?? .unrecorded,
                                                targetPreset: targetPreset, renamedTo: newName),
                pathKind: .derive, argv: invocationArguments,
                at: Date(timeIntervalSince1970: TimeInterval(createdAtUnix)))
        }

        // Metadata is built, not copied: a graft's file states only what is
        // true of the grafted weights. The value-head marker travels with the
        // source's own state (as for every derive), so an unmarked source's
        // copied head is recentered on load exactly as the source's would be.
        var metadata: [String: String] = [
            SafetensorsModelIO.Key.formatVersion: SafetensorsModelIO.formatVersion,
            SafetensorsModelIO.Key.modelID: newModelID,
            SafetensorsModelIO.Key.createdAt: String(createdAtUnix),
            SafetensorsModelIO.Key.creator: creator,
            SafetensorsModelIO.Key.parentModelID: parentModelID,
            SafetensorsModelIO.Key.notes: graftNotes(record: record, targetLabel: targetLabel, copied: copied.count,
                                                     initialized: initialized.count, dropped: dropped.count)
                + (record.trainerState.map {
                    "; trainer state carried (lineage segment \($0.segmentID), trainer step \($0.trainerCompletedSteps))"
                } ?? ""),
            SafetensorsModelIO.Key.architecture: String(decoding: try JSONEncoder().encode(target), as: UTF8.self),
        ]
        if let marker = sourceMetadata[ValueHeadRecentering.metadataKey] {
            metadata[ValueHeadRecentering.metadataKey] = marker
        }
        for (key, value) in try lineage.metadataEntries() { metadata[key] = value }
        if let carried {
            // The trainer clock is the file's `training_step` (format v11),
            // checked with the schedule and history by the one check every
            // trainer-file writer runs.
            let clock = carried.schedule.completedTrainSteps
            metadata[SafetensorsModelIO.Key.trainingStep] = String(clock)
            for (key, value) in try SafetensorsModelIO.trainerStateMetadataEntries(
                schedule: carried.schedule, gradNormHistory: carried.gradNormHistory,
                trainingStep: clock, lineage: lineage) {
                metadata[key] = value
            }
        }
        let writtenTensors = outputTensors + velocityTensors
        metadata = try ModelTestSetResultsField.metadata(metadata, addingResultsFor: writtenTensors, evaluation: testSetEvaluation)

        let data = try SafetensorsFile.encode(tensors: writtenTensors, metadata: metadata)

        // The output must load back as the target, and every copied tensor
        // must be bit-identical in the written file.
        do {
            let reloaded = try SafetensorsModelIO.decode(data, valueHead: .asStored, source: "grafted output")
            guard reloaded.architecture == target else {
                throw DeriveError.outputFailedVerification(detail: "embedded architecture differs from the target")
            }
            guard reloaded.hasVelocity == (carried != nil),
                  reloaded.file.metadata.trainerSchedule == carried?.schedule else {
                throw DeriveError.outputFailedVerification(detail: "the trainer state did not load back as written")
            }
            // The output's velocity set is exactly the layout the source's
            // run keeps (no table velocity when the source has none).
            if carried != nil {
                let expectedLayout: TrainerVelocityLayout = sourceHasNoTableVelocity
                    ? .everyTrainableExceptEngramTables : .everyTrainable
                let written = Set(velocityTensors.map(\.name))
                guard written == Set(expectedLayout.velocityTensorNames(target)),
                      reloaded.file.weights.count
                        == SafetensorsModelIO.tensorNames(for: target, velocityLayout: expectedLayout).count else {
                    throw DeriveError.outputFailedVerification(
                        detail: "the velocity tensors are not the \(expectedLayout.logToken) layout")
                }
            }
        } catch let error as DeriveError {
            throw error
        } catch {
            throw DeriveError.outputFailedVerification(detail: String(describing: error))
        }
        let (reread, _) = try SafetensorsFile.decode(data)
        var writtenByName: [String: SafetensorsTensor] = [:]
        for tensor in reread { writtenByName[tensor.name] = tensor }
        var copiedSources: [(name: String, source: SafetensorsTensor?)] = copied.map { ($0, sourceForTarget[$0]?.first) }
        copiedSources += copiedVelocity.map { ($0, sourceVelocity[$0]) }
        for (name, source) in copiedSources {
            guard let written = writtenByName[name], let source,
                  written.shape == source.shape, written.data.count == source.data.count,
                  zip(written.data, source.data).allSatisfy({ $0.bitPattern == $1.bitPattern }) else {
                throw GraftError.copiedTensorChangedInOutput(name: name)
            }
        }

        return GraftResult(
            data: data,
            sourceArchitecture: sourceDecoded.architecture,
            targetArchitecture: target,
            record: record,
            lineage: lineage,
            copied: copied,
            initialized: initialized,
            dropped: dropped,
            sourceArchitectureFormat: sourceDecoded.architectureFormat,
            trainerState: carried.map {
                GraftedTrainerState(addedEngramBranches: addedEngramBranches, copiedVelocity: copiedVelocity,
                                    zeroVelocity: zeroVelocity, trainerCompletedSteps: $0.schedule.completedTrainSteps)
            })
    }

    /// The `notes` line of a grafted file.
    static func graftNotes(record: DerivationRecord, targetLabel: String, copied: Int, initialized: Int,
                           dropped: Int) -> String {
        "grafted from \(record.parentModelID) (\(record.sourceFile), sha256 \(record.sourceSHA256)) onto "
            + "\(targetLabel): \(copied) tensors copied, \(initialized) initialized, \(dropped) dropped"
    }
}
