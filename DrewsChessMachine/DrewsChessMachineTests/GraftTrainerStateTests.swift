//
//  GraftTrainerStateTests.swift
//  DrewsChessMachineTests
//
//  `--derive-model --graft-to` of a trainer-state file (owner decision
//  2026-12-04, which replaced "a graft refuses a trainer-state file"): a
//  target that is the source's architecture plus added Engram branches
//  takes one, and the output continues the source's run with
//  `--resume-exact --accept-inexact graft`. Builds the target network once
//  per graft (GPU), no training.
//
//  What each test protects:
//  - every copied tensor's stored master, BN statistics and velocity survive
//    bit for bit, the new trainables start with the drawn values and zero
//    velocity, and the clock, schedule, history and lineage record (run,
//    corpus position, streams, dropout state, fingerprint) are the source's
//    — a lost piece would make the continuation a different run;
//  - the resume's capture rule finds the pre-graft architecture and raises
//    exactly the `graft` gap, so the behavior fingerprint keeps describing
//    what the saved build computed;
//  - any other architecture change, a `--graft-map`, or a source that
//    cannot be resumed is refused, never written;
//  - the Engram analyzer rebuilds the grafted tables from the graft's init
//    seed even when the run's record carries an init seed of its own.
//

import XCTest
import Metal
@testable import DrewsChessMachine

final class GraftTrainerStateTests: XCTestCase {

    static let branchName = "engram0"
    private static let initSeed: UInt64 = 0x5EED_6A47

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// The trainer-state fixture's architecture (bf16, fp32 tail).
    private static func source() throws -> NetworkArchitecture {
        try DeriveTrainerStateTests.bf16Architecture()
    }

    /// `arch` plus one small Engram branch after block 0, hash seed left out
    /// (as an architecture file may), value projection zero.
    static func withEngram(_ arch: NetworkArchitecture, name: String = branchName,
                           insertion: EngramInsertion = .afterBlock(index: 0)) throws -> NetworkArchitecture {
        var target = arch
        let branch = EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: .derivedFromModelInitSeed,
                             heads: [EngramHead(rows: 1 << 10, width: 4), EngramHead(rows: 1 << 9, width: 4)]),
            tableInit: .normal(std: 0.5), valueInit: .zero, keyInit: .standard, gate: .keyValueDot,
            storage: .modelComputeDtype)
        target.engram = EngramConfiguration(branches: (arch.engram?.branches ?? []) + [branch])
        try target.validate()
        return target
    }

    /// `work` on a GCD queue: the target build is long synchronous GPU work.
    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try work() })
            }
        }
    }

    private static func graft(_ source: Data, onto target: NetworkArchitecture,
                              map: GraftMap = .empty) async throws -> ModelDerivation.GraftResult {
        try await offThePool {
            let fresh = try GraftFreshTarget.build(architecture: target, initSeed: initSeed)
            return try ModelDerivation.graft(
                sourceData: source, sourceName: "trainer.safetensors", fresh: fresh, targetLabel: "engram target",
                targetPreset: nil, map: map, initSeedOrigin: .entered, newModelID: "20261204-5-GRTS",
                createdAtUnix: 1_790_002_000, build: "test", invocationArguments: ["test"], renamedTo: nil)
        }
    }

    private static func byName(_ data: Data) throws -> [String: SafetensorsTensor] {
        let (tensors, _) = try SafetensorsFile.decode(data)
        return Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0) })
    }

    // MARK: - What is carried

    func testAGraftAddingEngramCarriesTheTrainerStateBitExact() async throws {
        try requireMetal()
        let sourceArch = try Self.source()
        let sourceData = try DeriveTrainerStateTests.trainerFile(sourceArch)
        let sourceFile = try SafetensorsModelIO.decode(sourceData, valueHead: .asStored).file
        let sourceRecord = try XCTUnwrap(sourceFile.lineageParent.lineage.record)
        let result = try await Self.graft(sourceData, onto: try Self.withEngram(sourceArch))

        // Tensors: every source tensor (base and velocity) bit for bit.
        let source = try Self.byName(sourceData)
        let written = try Self.byName(result.data)
        for (name, tensor) in source {
            let copy = try XCTUnwrap(written[name], "\(name) is in the output")
            XCTAssertEqual(copy.shape, tensor.shape, name)
            XCTAssertEqual(copy.data.map(\.bitPattern), tensor.data.map(\.bitPattern), "\(name) bit for bit")
        }
        // New trainables: drawn values (the fresh target's), zero velocity.
        let target = result.targetArchitecture
        let fresh = try await Self.offThePool { try GraftFreshTarget.build(architecture: target, initSeed: Self.initSeed) }
        let freshByName = Dictionary(uniqueKeysWithValues: fresh.tensors.map { ($0.name, $0) })
        let newNames = Set(target.weightTensorPlan().map(\.name)).subtracting(sourceArch.weightTensorPlan().map(\.name))
        XCTAssertFalse(newNames.isEmpty)
        XCTAssertEqual(Set(result.initialized), newNames, "exactly the branch tensors are initialized")
        for name in newNames {
            XCTAssertEqual(try XCTUnwrap(written[name]).data.map(\.bitPattern),
                           try XCTUnwrap(freshByName[name]).data.map(\.bitPattern), "\(name) as the seeded build holds it")
        }
        let newTrainables = target.trainableTensorPlan().filter { newNames.contains($0.name) }
        XCTAssertEqual(Set(try XCTUnwrap(result.trainerState).zeroVelocity),
                       Set(newTrainables.map { SafetensorsModelIO.velocityTensorName(forTrainable: $0.name) }))
        for spec in newTrainables {
            let velocity = try XCTUnwrap(written[SafetensorsModelIO.velocityTensorName(forTrainable: spec.name)])
            XCTAssertEqual(velocity.data.count, spec.elementCount)
            XCTAssertTrue(velocity.data.allSatisfy { $0.bitPattern == 0 }, "\(spec.name): velocity starts at +0")
        }

        // Trainer state and identity.
        let decoded = try SafetensorsModelIO.decode(result.data, valueHead: .asStored)
        XCTAssertTrue(decoded.hasVelocity)
        XCTAssertEqual(decoded.file.metadata.trainerSchedule, sourceFile.metadata.trainerSchedule)
        XCTAssertEqual(decoded.file.metadata.trainerGradNormHistory, sourceFile.metadata.trainerGradNormHistory)
        XCTAssertEqual(decoded.file.metadata.trainingStep, sourceFile.metadata.trainerSchedule?.completedTrainSteps)
        XCTAssertEqual(decoded.file.metadata.parentModelID, sourceFile.modelID)
        XCTAssertTrue(decoded.file.metadata.notes.contains("trainer state carried"), decoded.file.metadata.notes)
        XCTAssertNoThrow(try TrainerResumeSnapshot(checkpoint: decoded.file, fileName: "grafted"))

        // Lineage: the source's record with one more derivation (no new run).
        let record = result.lineage
        XCTAssertEqual(record.run, sourceRecord.run)
        XCTAssertEqual(record.steps, sourceRecord.steps)
        XCTAssertEqual(record.fed, sourceRecord.fed)
        XCTAssertEqual(record.rng, sourceRecord.rng)
        XCTAssertEqual(record.build, sourceRecord.build)
        XCTAssertEqual(record.derivationHistory.dropLast(), sourceRecord.derivationHistory[...])
        let entry = try XCTUnwrap(record.derivationHistory.last)
        XCTAssertEqual(entry.operations.map(\.operation), [ModelDerivation.graftOperationName])
        XCTAssertEqual(entry.operations.first?.arguments[ModelDerivation.graftAddedEngramBranchesArgument], Self.branchName)
        XCTAssertEqual(entry.operations.first?.initSeed, String(Self.initSeed))
        let carried = try XCTUnwrap(entry.trainerState)
        XCTAssertEqual(carried.segmentID, sourceRecord.run.segmentID)
        XCTAssertEqual(try carried.decodedSourceArchitecture(), sourceArch)

        // The resume's view: captured under the source, one `graft` gap.
        let capture = try TrainerStateCapture(fileArchitecture: decoded.architecture, record: record)
        XCTAssertEqual(capture.architecture, sourceArch)
        XCTAssertEqual(capture.graftedEngramBranches, [Self.branchName])
        XCTAssertEqual(ResumeGap.precisionGaps(capture: capture, runningArchitecture: decoded.architecture).gaps, [])
        let graftGaps = ResumeGap.graftGaps(capture: capture)
        XCTAssertEqual(graftGaps.gaps, [.graft])
        XCTAssertEqual(graftGaps.logLines.count, 1)
        XCTAssertTrue(graftGaps.logLines[0].contains("20261204-5-GRTS"), graftGaps.logLines[0])

        // The analyzer rebuilds the drawn tables from the graft's seed.
        let initial = EngramInitialValues.resolve(decoded.file.safetensorsProvenance)
        let tableName = try XCTUnwrap(decoded.architecture.engram?.branches.first).tableTensorName(head: 0)
        XCTAssertEqual(initial.origin(ofTable: tableName, storage: .modelComputeDtype), .drawn(initSeed: Self.initSeed))
    }

    /// A precision derive after the graft still finds the pre-graft capture
    /// and reports both changes.
    func testAPrecisionDeriveAfterTheGraftReportsBothGaps() async throws {
        try requireMetal()
        let sourceArch = try Self.source()
        let grafted = try await Self.graft(try DeriveTrainerStateTests.trainerFile(sourceArch),
                                           onto: try Self.withEngram(sourceArch))
        let fp32 = try ModelDerivation.derive(
            sourceData: grafted.data, sourceName: "grafted.safetensors",
            operations: [SetComputeDataTypeDeriveOperation(value: .float32)], newModelID: "20261204-6-FP32",
            createdAtUnix: 1_790_003_000, build: "test", invocationArguments: ["test"], renamedTo: nil)
        let capture = try TrainerStateCapture(fileArchitecture: fp32.targetArchitecture, record: fp32.lineage)
        XCTAssertEqual(capture.architecture, sourceArch)
        XCTAssertEqual(capture.graftedEngramBranches, [Self.branchName])
        XCTAssertEqual(ResumeGap.precisionGaps(capture: capture, runningArchitecture: fp32.targetArchitecture).gaps,
                       [.computeDataType, .policyTailPrecision])
        XCTAssertEqual(ResumeGap.graftGaps(capture: capture).gaps, [.graft])
    }

    // MARK: - Refusals

    func testAGraftOfATrainerStateFileRefusesEveryOtherArchitectureChange() async throws {
        try requireMetal()
        let sourceArch = try Self.source()
        let sourceData = try DeriveTrainerStateTests.trainerFile(sourceArch)
        var wider = sourceArch
        wider.policyPreConvChannels = 32
        var deeper = sourceArch
        deeper.blockGroups[0].count = 2
        // Engram added AND another field changed is still another change.
        var engramAndCap = try Self.withEngram(sourceArch)
        engramAndCap.blockGroups[0].rezeroAlphaCap = 9
        for target in [sourceArch, deeper, engramAndCap] {
            do {
                _ = try await Self.graft(sourceData, onto: target)
                XCTFail("a trainer-state graft onto a non-Engram change was accepted")
            } catch {
                guard case .sourceHasOptimizerState(_, let detail)? = error as? ModelDerivation.DeriveError else {
                    return XCTFail("expected sourceHasOptimizerState, got \(error)")
                }
                XCTAssertTrue(detail.contains("Engram"), detail)
            }
        }
        // A shape change is refused before the rule is reached, as for any graft.
        do {
            _ = try await Self.graft(sourceData, onto: wider)
            XCTFail("a shape-changing graft was accepted")
        } catch {
            XCTAssertNotNil(error as? ModelDerivation.GraftError, "\(error)")
        }
    }

    func testAGraftOfATrainerStateFileRefusesAGraftMap() async throws {
        try requireMetal()
        let sourceArch = try Self.source()
        do {
            _ = try await Self.graft(try DeriveTrainerStateTests.trainerFile(sourceArch),
                                     onto: try Self.withEngram(sourceArch), map: try GraftMap.parse("stem.conv.weight="))
            XCTFail("a --graft-map was accepted with a trainer-state source")
        } catch {
            guard case .sourceHasOptimizerState(_, let detail)? = error as? ModelDerivation.DeriveError else {
                return XCTFail("expected sourceHasOptimizerState, got \(error)")
            }
            XCTAssertTrue(detail.contains("--graft-map"), detail)
        }
    }

    /// Velocity without a schedule cannot be continued; refused, not written.
    func testAGraftOfVelocityWithoutAScheduleIsRefused() async throws {
        try requireMetal()
        let arch = try Self.source()
        let weights = (arch.weightTensorPlan() + arch.trainableTensorPlan()).map {
            [Float](repeating: 0.25, count: $0.elementCount)
        }
        let data = try SafetensorsModelIO.encode(
            modelID: "20261204-1-NOSC", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: 12, parentModelID: "", notes: ""),
            weights: weights, architecture: arch, includesVelocity: true,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        do {
            _ = try await Self.graft(data, onto: try Self.withEngram(arch))
            XCTFail("velocity without a schedule was grafted")
        } catch {
            guard case .sourceHasOptimizerState? = error as? ModelDerivation.DeriveError else {
                return XCTFail("expected sourceHasOptimizerState, got \(error)")
            }
        }
    }

    // MARK: - Rule and analyzer (pure)

    func testEngramBranchesAddedIsTheOnlyAcceptedDifference() throws {
        let source = try Self.source()
        let one = try Self.withEngram(source)
        XCTAssertEqual(ModelDerivation.engramBranchesAdded(to: source, in: one), [Self.branchName])
        XCTAssertNil(ModelDerivation.engramBranchesAdded(to: source, in: source), "nothing added")
        XCTAssertNil(ModelDerivation.engramBranchesAdded(to: one, in: source), "a removed branch is not an addition")
        let two = try Self.withEngram(one, name: "engram1", insertion: .afterStem)
        XCTAssertEqual(ModelDerivation.engramBranchesAdded(to: one, in: two), ["engram1"], "appending to an Engram model")
        var changed = two
        changed.blockGroups[0].rezeroAlphaCap = 9
        XCTAssertNil(ModelDerivation.engramBranchesAdded(to: one, in: changed))
    }

    /// A carried graft is newer than the run's initialization: its drawn
    /// tables come from its seed, its copied tables from the run's, rebuilt
    /// at the precision the run drew them under even when a precision derive
    /// came between (the copied bytes keep the narrowed draw).
    func testACarriedGraftWinsOverTheRunsInitSeedForTheTablesItDrew() throws {
        let bf16 = String(decoding: try JSONEncoder().encode(try Self.source()), as: UTF8.self)
        let fp32 = String(decoding: try JSONEncoder().encode(try Self.source().withComputeDataType(.float32, tail: nil)),
                          as: UTF8.self)
        func carried(_ sourceArchitecture: String) -> ModelDerivation.CarriedTrainerState {
            ModelDerivation.CarriedTrainerState(
                segmentID: "seg", trainerCompletedSteps: 5, sourceArchitecture: sourceArchitecture,
                sourceArchitectureFormatVersion: ArchitectureFormat.currentVersion)
        }
        func graft(_ id: String, source: String?) -> ModelDerivation.DerivationRecord {
            var operation = ModelDerivation.OperationRecord(
                operation: ModelDerivation.graftOperationName, arguments: [:], changedArchitectureFields: ["*"],
                rewrittenTensors: ["b.table0.weight"])
            operation.copiedTensors = ["a.table0.weight"]
            operation.initSeed = "77"
            operation.initRuleVersion = WeightInitScheme.current
            operation.perTensorInit = ["b.table0.weight": "normal"]
            return ModelDerivation.DerivationRecord(
                modelID: id, parentModelID: "src", sourceFile: "s", sourceSHA256: "a", sourceFormatVersion: 13,
                createdAtUnix: 1, build: "test", operations: [operation], trainerState: source.map(carried))
        }
        let toFP32 = ModelDerivation.DerivationRecord(
            modelID: "d1", parentModelID: "src", sourceFile: "s", sourceSHA256: "a", sourceFormatVersion: 13,
            createdAtUnix: 1, build: "test",
            operations: [ModelDerivation.OperationRecord(
                operation: "set-compute-dtype", arguments: ["value": "float32"],
                changedArchitectureFields: [NetworkArchitecture.CodingKeys.computeDataType.rawValue], rewrittenTensors: [])],
            trainerState: carried(bf16))
        let initialization = ModelInitRecord(initSeed: 11, scheme: WeightInitScheme.current, seedSource: .unrecorded)

        let resolved = EngramInitialValues.resolve(runInitialization: initialization, history: [graft("g1", source: bf16)])
        XCTAssertEqual(resolved.origin(ofTable: "b.table0.weight", storage: .modelComputeDtype), .drawn(initSeed: 77))
        XCTAssertEqual(resolved.origin(ofTable: "a.table0.weight", storage: .modelComputeDtype),
                       .drawn(initSeed: 11, drawnUnder: .bFloat16))

        // bf16 run → fp32 derive → graft: the copied table was drawn at bf16.
        let afterPrecision = EngramInitialValues.resolve(
            runInitialization: initialization, history: [toFP32, graft("g2", source: fp32)])
        XCTAssertEqual(afterPrecision.origin(ofTable: "a.table0.weight", storage: .modelComputeDtype),
                       .drawn(initSeed: 11, drawnUnder: .bFloat16))
        XCTAssertEqual(afterPrecision.origin(ofTable: "b.table0.weight", storage: .modelComputeDtype), .drawn(initSeed: 77))

        // A minted run continued through a precision derive alone: also the draw's precision.
        XCTAssertEqual(EngramInitialValues.resolve(runInitialization: initialization, history: [toFP32]),
                       .rebuildable(initSeed: 11, drawnUnder: .bFloat16))

        // A graft that did not carry trainer state starts a run with no init
        // seed of its own, so with no initialization its copied table is
        // unrecorded, as before.
        let plain = EngramInitialValues.resolve(runInitialization: nil, history: [graft("g0", source: nil)])
        guard case .unrecorded = plain.origin(ofTable: "a.table0.weight", storage: .modelComputeDtype) else {
            return XCTFail("a plain graft's copied table must stay unrecorded")
        }
    }

    /// The resume's capture walks every carrying derive: a graft entry must
    /// lead from its recorded source to the next architecture by adding
    /// exactly the branches it declares.
    func testAnInconsistentGraftEntryIsRefusedNotReadAsNoGap() async throws {
        try requireMetal()
        let sourceArch = try Self.source()
        let sourceData = try DeriveTrainerStateTests.trainerFile(sourceArch)
        let sourceRecord = try XCTUnwrap(
            try SafetensorsModelIO.decode(sourceData, valueHead: .asStored).file.lineageParent.lineage.record)
        let result = try await Self.graft(sourceData, onto: try Self.withEngram(sourceArch))
        let entry = try XCTUnwrap(result.lineage.derivationHistory.last)
        let state = try XCTUnwrap(entry.trainerState)
        func record(_ edited: ModelDerivation.DerivationRecord) throws -> LineageRecord {
            try sourceRecord.carryingTrainerState(through: edited, naming: result.lineage.modelNaming)
        }
        func assertInconsistent(_ fileArchitecture: NetworkArchitecture, _ edited: ModelDerivation.DerivationRecord,
                                _ why: String, line: UInt = #line) throws {
            XCTAssertThrowsError(try TrainerStateCapture(fileArchitecture: fileArchitecture, record: try record(edited)),
                                 why, line: line) { error in
                guard case .graftTransitionInconsistent? = error as? TrainerStateCapture.CaptureError else {
                    return XCTFail("\(why): expected graftTransitionInconsistent, got \(error)", line: line)
                }
            }
        }
        // The recorded source already holds the branch: no addition, so no
        // empty `graft` gap.
        var holdsBranch = entry
        holdsBranch.trainerState = ModelDerivation.CarriedTrainerState(
            segmentID: state.segmentID, trainerCompletedSteps: state.trainerCompletedSteps,
            sourceArchitecture: String(decoding: try JSONEncoder().encode(result.targetArchitecture), as: UTF8.self),
            sourceArchitectureFormatVersion: state.sourceArchitectureFormatVersion)
        try assertInconsistent(result.targetArchitecture, holdsBranch, "source already has the branch")
        // A branch the graft never declared.
        let undeclared = try Self.withEngram(result.targetArchitecture, name: "engram1", insertion: .afterStem)
        try assertInconsistent(undeclared, entry, "an undeclared second branch")
        // A graft entry that declares nothing.
        let declared = entry.operations[0]
        var arguments = declared.arguments
        arguments[ModelDerivation.graftAddedEngramBranchesArgument] = nil
        let operation = ModelDerivation.OperationRecord(
            operation: declared.operation, arguments: arguments,
            changedArchitectureFields: declared.changedArchitectureFields, rewrittenTensors: declared.rewrittenTensors)
        let silent = ModelDerivation.DerivationRecord(
            modelID: entry.modelID, parentModelID: entry.parentModelID, sourceFile: entry.sourceFile,
            sourceSHA256: entry.sourceSHA256, sourceFormatVersion: entry.sourceFormatVersion,
            createdAtUnix: entry.createdAtUnix, build: entry.build, operations: [operation], trainerState: state)
        try assertInconsistent(result.targetArchitecture, silent, "no declared branches")
        // The consistent entry still captures, with the one branch.
        let capture = try TrainerStateCapture(fileArchitecture: result.targetArchitecture, record: try record(entry))
        XCTAssertEqual(capture.graftedEngramBranches, [Self.branchName])
    }

    func testTheGraftTokenParsesAndOrdersLast() throws {
        XCTAssertEqual(try ResumeGap.parseAcceptList("graft"), [.graft])
        XCTAssertEqual(ResumeExactness(gaps: [.graft, .computeDataType, .build]).tokens,
                       ["build", "compute_data_type", "graft"])
        XCTAssertTrue(CommandLineHelp.usageText.contains("graft"))
    }
}
