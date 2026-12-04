import XCTest
import Metal
@testable import DrewsChessMachine

/// The Engram plan's live telemetry (phase 6 part 1): the `[ENGRAM] config`
/// and `[ENGRAM] step` lines, the arithmetic behind them (row-usage bitsets,
/// row-norm percentiles, the tables' gradient share, gate statistics), the
/// `[RUN]` line's `engram=` field, results.json's `engram` block, and the
/// whole step-line read on a real small Engram trainer.
final class EngramLoggingTests: XCTestCase {

    // MARK: - Fixtures

    /// The current preset cut to 3 blocks of 32 channels with one branch of
    /// two heads after block 0.
    private static func architecture(
        dataType: ComputeDataType = .float32, storage: EngramStorage = .modelComputeDtype,
        valueInit: EngramValueInit = .zero
    ) throws -> NetworkArchitecture {
        var arch = try plainArchitecture(dataType: dataType)
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7,
                             heads: [EngramHead(rows: 1 << 16, width: 8), EngramHead(rows: 1 << 15, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: valueInit, keyInit: .standard,
            gate: .keyValueDot, storage: storage)])
        try arch.validate()
        return arch
    }

    private static func plainArchitecture(dataType: ComputeDataType = .float32) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if dataType != arch.computeDataType {
            arch = try arch.withComputeDataType(dataType, tail: dataType == .float32 ? nil : .mixedFinalProjection)
        }
        try arch.validate()
        return arch
    }

    /// `[positions, heads, 64]` Int32 indices: `rows(position, head, square)`.
    private static func indices(positions: Int, heads: Int, _ row: (Int, Int, Int) -> Int32) -> [Int32] {
        var out: [Int32] = []
        for position in 0..<positions {
            for head in 0..<heads {
                for square in 0..<64 { out.append(row(position, head, square)) }
            }
        }
        return out
    }

    // MARK: - [ENGRAM] config

    /// Protects: the config line names everything the architecture states
    /// and everything it leaves derived — trunk channels, each head's bit
    /// field, table sizes on disk (fp32) and in the graph — plus, at a run
    /// start, the table training; and that fp32 tables say their steps are
    /// not bit-repeatable (recheck R1) while bf16 tables say they are.
    /// Fails if: a field, its order, a size or the repeatability note changes.
    func testConfigLineNamesTheResolvedLayoutAndRepeatability() throws {
        let fp32Tables = try Self.architecture(dataType: .bFloat16, storage: .fp32)
        let lines = try EngramLog.configLines(
            architecture: fp32Tables,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 2.5, tableWeightDecay: true)))
        XCTAssertEqual(lines, [
            "[ENGRAM] config (run start replay) branch=engram0 feature_set=patch3x3_square insertion=after_block:0"
                + " placement=after_output_norm trunk_channels=32 hash=splitmix64_bit_slice seed=7 words=1"
                + " heads=65536x8@w0:0+16,32768x8@w0:16+15 table_elements=786432 disk=3.0MB(3145728B)"
                + " graph_dtype=float32 graph=3.0MB(3145728B) storage=fp32 table_init=normal(std=0.35)"
                + " value_init=zero key_init=standard gate=key_value_dot rms_norm_epsilon=1e-06"
                + " contribution_epsilon=1e-06 lr_multiplier=2.5 table_weight_decay=on"
                + " table_gradients=not_bit_repeatable (fp32 tables: MPSGraph's fp32 gather gradient differs run to run,"
                + " so training steps with these tables are not bit-repeatable; plan R1)",
        ])

        let bf16Tables = try Self.architecture(dataType: .bFloat16)
        let build = try XCTUnwrap(EngramLog.configLines(
            architecture: bf16Tables, event: .networkBuild(bnMode: "inference")).first)
        XCTAssertTrue(build.hasPrefix("[ENGRAM] config (network build inference) branch=engram0 "), build)
        XCTAssertTrue(build.contains(" graph_dtype=bfloat16 graph=1.5MB(1572864B) storage=model_compute_dtype "), build)
        XCTAssertTrue(build.hasSuffix(" table_gradients=bit_repeatable (bf16 tables repeated in plan R1's test)"), build)
        XCTAssertFalse(build.contains("lr_multiplier"), "a network build states no training treatment: \(build)")

        // An fp32 model's tables are fp32 too: not repeatable.
        let fp32Model = try XCTUnwrap(EngramLog.configLines(
            architecture: try Self.architecture(), event: .networkBuild(bnMode: "training")).first)
        XCTAssertTrue(fp32Model.contains("table_gradients=not_bit_repeatable"), fp32Model)

        XCTAssertEqual(try EngramLog.configLines(architecture: try Self.plainArchitecture(),
                                                 event: .networkBuild(bnMode: "training")), [])
    }

    // MARK: - Row usage

    /// Protects: the bitsets count each distinct row once per window and per
    /// run, a window reset keeps the run's rows, an index outside the table
    /// is counted apart and never marks a row, and a wrongly sized index
    /// array is refused.
    /// Fails if: a duplicate counts twice, heads share bits, the reset clears
    /// the run, or an out-of-range index lands in a bitset.
    func testRowUsageCountsDistinctRowsPerWindowAndRun() throws {
        var usage = EngramRowUsage(rowCounts: [8, 128])
        // Head 0: squares cycle through rows 0…3 (4 distinct); head 1: row =
        // square + 64·position (64 distinct per position).
        let first = Self.indices(positions: 2, heads: 2) { position, head, square in
            head == 0 ? Int32(square % 4) : Int32(square + 64 * position)
        }
        try first.withUnsafeBufferPointer { try usage.record(indices: $0, positions: 2) }
        XCTAssertEqual(usage.heads.map(\.windowDistinctRows), [4, 128])
        XCTAssertEqual(usage.heads.map(\.runDistinctRows), [4, 128])
        XCTAssertEqual(usage.heads.map(\.windowLookups), [128, 128])

        usage.resetWindow()
        XCTAssertEqual(usage.heads.map(\.windowDistinctRows), [0, 0])
        XCTAssertEqual(usage.heads.map(\.runDistinctRows), [4, 128])

        // Head 0 now reads rows 2…7 (6 distinct, 4 new to the run) and one
        // out-of-range index; head 1 rereads row 0 only.
        let second = Self.indices(positions: 1, heads: 2) { _, head, square in
            if head == 1 { return 0 }
            return square == 63 ? 8 : Int32(2 + square % 6)
        }
        try second.withUnsafeBufferPointer { try usage.record(indices: $0, positions: 1) }
        XCTAssertEqual(usage.heads.map(\.windowDistinctRows), [6, 1])
        XCTAssertEqual(usage.heads.map(\.runDistinctRows), [8, 128])
        XCTAssertEqual(usage.heads.map(\.windowOutOfRangeLookups), [1, 0])

        usage.resetRun()
        XCTAssertEqual(usage.heads.map(\.runDistinctRows), [0, 0])
        XCTAssertThrowsError(try [Int32](repeating: 0, count: 64).withUnsafeBufferPointer {
            try usage.record(indices: $0, positions: 1)
        }) { error in
            XCTAssertEqual(error as? EngramRowUsage.RecordError, .wrongIndexCount(expected: 128, got: 64))
        }
    }

    // MARK: - Row norms

    /// Protects: nearest-rank p50 / p99 / max over the finite row norms, and
    /// non-finite norms counted apart (all non-finite: no percentiles).
    /// Fails if: the percentile definition, the sort or the non-finite split
    /// changes.
    func testRowNormPercentilesFromAKnownTable() {
        let norms = (1...100).reversed().map(Float.init)
        let summary = EngramRowNormSummary.summarize(norms)
        XCTAssertEqual(summary, EngramRowNormSummary(rows: 100, nonFiniteRows: 0, p50: 50, p99: 99, max: 100))

        let withBad = EngramRowNormSummary.summarize([3, .nan, 1, .infinity, 2])
        XCTAssertEqual(withBad, EngramRowNormSummary(rows: 5, nonFiniteRows: 2, p50: 2, p99: 3, max: 3))

        XCTAssertEqual(EngramRowNormSummary.summarize([.nan]),
                       EngramRowNormSummary(rows: 1, nonFiniteRows: 1, p50: nil, p99: nil, max: nil))
        XCTAssertEqual(EngramRowNormSummary.nearestRank(sorted: [7], quantile: 0.5), 7)
    }

    // MARK: - Gradient share and gate statistics

    /// Protects: a branch's share is Σ over its tables of ‖g‖² over Σ of
    /// every trainable's ‖g‖², averaged (and maximized) over the window's
    /// steps; steps with a zero or non-finite total add nothing; the gate
    /// statistics average over diagnostics steps; a drain empties the window.
    /// Fails if: another component is read, the tables are mislocated, or an
    /// undefined step pollutes the mean.
    func testGradientShareAndGateWindowMath() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let names = ["stem.conv.weight", "engram0.table0.weight", "engram0.table1.weight", "policy.fc.weight"]
        var window = try EngramTelemetryWindow(configuration: engram, trainableTensorNames: names)
        XCTAssertEqual(window.branches.first?.tableTrainableIndices, [1, 2])

        func sums(_ gradientSquared: [Float]) -> [Float] {
            gradientSquared.flatMap { g -> [Float] in
                var row = [Float](repeating: 7, count: TrainingDynamicsSums.componentCount)
                row[TrainingDynamicsSums.gradientSquared] = g
                return row
            }
        }
        try window.recordGradientSums(sums([1, 2, 1, 0]))          // 3 / 4
        try window.recordGradientSums(sums([3, 0.5, 0.5, 0]))      // 1 / 4
        try window.recordGradientSums(sums([0, 0, 0, 0]))          // undefined
        try window.recordGradientSums(sums([.nan, 1, 1, 1]))       // undefined
        XCTAssertThrowsError(try window.recordGradientSums([1, 2, 3]))

        try window.recordGateStatistics([EngramBranchStepStatistics(
            branch: "engram0", graphComponents: [0.5, 0.26, 0.1, 0.0, 0.2][...])])
        try window.recordGateStatistics([EngramBranchStepStatistics(
            branch: "engram0", graphComponents: [0.7, 0.53, 0.0, 0.3, 0.4][...])])
        XCTAssertThrowsError(try window.recordGateStatistics([]))

        let reading = try XCTUnwrap(window.drain().first)
        let share = try XCTUnwrap(reading.gradientShare)
        XCTAssertEqual(share.steps, 2)
        XCTAssertEqual(share.mean, 0.5, accuracy: 1e-12)
        XCTAssertEqual(share.max, 0.75, accuracy: 1e-12)
        let gate = try XCTUnwrap(reading.gate)
        XCTAssertEqual(gate.steps, 2)
        XCTAssertEqual(gate.mean, 0.6, accuracy: 1e-6)
        // std: √(0.26 − 0.25) = 0.1 and √(0.53 − 0.49) = 0.2.
        XCTAssertEqual(gate.standardDeviation, 0.15, accuracy: 1e-6)
        XCTAssertEqual(gate.fractionBelow, 0.05, accuracy: 1e-6)
        XCTAssertEqual(gate.fractionAbove, 0.15, accuracy: 1e-6)
        XCTAssertEqual(gate.contributionRatio, 0.3, accuracy: 1e-6)

        let empty = try XCTUnwrap(window.drain().first)
        XCTAssertNil(empty.gate)
        XCTAssertNil(empty.gradientShare)

        XCTAssertThrowsError(try EngramTelemetryWindow(configuration: engram, trainableTensorNames: ["stem.conv.weight"]))
    }

    // MARK: - [ENGRAM] step

    /// Protects: the step line's exact format, including `--` for what was
    /// not measured.
    /// Fails if: a field, its order or its formatting changes.
    func testStepLineFormat() throws {
        let window = EngramBranchWindowReading(
            branch: "engram0",
            heads: [EngramBranchWindowReading.HeadUsage(
                rows: 1024, windowDistinctRows: 256, runDistinctRows: 512, windowLookups: 4096,
                windowOutOfRangeLookups: 0)],
            gate: EngramBranchWindowReading.Gate(steps: 5, mean: 0.5, standardDeviation: 0.125, fractionBelow: 0.01,
                                                 fractionAbove: 0.02, contributionRatio: 0.0625),
            gradientShare: EngramBranchWindowReading.GradientShare(steps: 50, mean: 0.1, max: 0.25))
        let tables = EngramBranchTableState(
            branch: "engram0",
            heads: [EngramRowNormSummary(rows: 1024, nonFiniteRows: 0, p50: 1, p99: 1.5, max: 2)],
            valueWeightNorm: 0.25, keyWeightNorm: 3)
        let observed = EngramStepObservation(trainerStep: 1000, branches: [EngramStepObservation.Branch(
            window: window, tables: tables, initialRowNormScales: [1], distinctKeysPerPosition: 64)])
        XCTAssertEqual(EngramLog.stepLines(observed), [
            "[ENGRAM] step trainerStep=1000 branch=engram0 lookups=4096"
                + " gate=mean:0.5,std:0.125,lt0.05:0.0100,gt0.95:0.0200,steps:5 contrib=0.0625"
                + " value_norm=0.25 key_norm=3 grad_share=mean:0.1000,max:0.2500,steps:50"
                + " head0=used:0.2500/0.5000,distinct:256,rows:1024,oob:0,norm:p50:1/p99:1.5/max:2,nonfinite:0",
        ])
        let unread = EngramStepObservation(trainerStep: 1000, branches: [EngramStepObservation.Branch(
            window: EngramBranchWindowReading(branch: "engram0", heads: window.heads, gate: nil, gradientShare: nil),
            tables: nil, initialRowNormScales: [1], distinctKeysPerPosition: 64)])
        XCTAssertEqual(EngramLog.stepLines(unread), [
            "[ENGRAM] step trainerStep=1000 branch=engram0 lookups=4096 gate=-- contrib=-- value_norm=-- key_norm=--"
                + " grad_share=-- head0=used:0.2500/0.5000,distinct:256,rows:1024,oob:0,norm:--",
        ])
    }

    // MARK: - [RUN] and results.json

    /// Protects: the `[RUN]` line says `engram=off` for a model without
    /// Engram and the branch count with each branch's heads for one with it.
    /// Fails if: the field is dropped or reads `off` for an Engram model.
    func testRunLineEngramField() throws {
        let start = Date(timeIntervalSince1970: 1_790_002_000)
        let parent = LineageTracker.ParentFile(modelID: "20260901-1-OLDP", contentSHA256: nil, trainerCompletedSteps: 10,
                                               lineage: .unrecorded(formatVersion: 6), derivationHistory: [])
        let tracker = try LineageTracker(start: .resume(parent: parent, gaps: [], legacyTotals: nil),
                                         pathKind: .replay, argv: ["dcm"], startedAt: start, segmentStartTrainerStep: 10)
        let record = try tracker.startRecord(at: start, trainerCompletedSteps: 10, parameters: nil,
                                             inputs: tracker.testInputs)
        let off = RunProvenanceLine.line(record: record, seed: nil, engram: nil)
        XCTAssertTrue(off.contains(" engram=off "), off)
        let on = RunProvenanceLine.line(record: record, seed: nil, engram: try Self.architecture().engram)
        XCTAssertTrue(on.contains(" engram=1[engram0:1x65536x8+1x32768x8] "), on)
    }

    /// Protects: results.json's `engram` block — `enabled`, the
    /// configuration in its architecture JSON form, the table training, and
    /// the latest step line's per-head usage and gate statistics, `null`
    /// where not measured; `enabled: false` for a model without Engram.
    /// Fails if: a key is renamed or dropped, or a reading is recorded
    /// without its configuration.
    func testResultsBlockShape() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let recorder = CliTrainingRecorder()
        recorder.setEngram(.configured(engram, tableTraining: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false)))
        let usage = (0..<2).map { _ in
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 256, runDistinctRows: 512,
                                                windowLookups: 4096, windowOutOfRangeLookups: 0)
        }
        recorder.recordEngramStep(EngramStepObservation(
            trainerStep: 50, configuration: engram,
            windows: [EngramBranchWindowReading(
                branch: "engram0", heads: usage,
                gate: EngramBranchWindowReading.Gate(steps: 5, mean: 0.5, standardDeviation: 0.1, fractionBelow: 0,
                                                     fractionAbove: 0, contributionRatio: 0.2),
                gradientShare: nil)],
            tables: nil))
        let json = try JSONSerialization.jsonObject(with: try recorder.encodedJSONData(totalTrainingSeconds: 1))
        let block = try XCTUnwrap((json as? [String: Any])?["engram"] as? [String: Any])
        XCTAssertEqual(block["enabled"] as? Bool, true)
        let configuration = try XCTUnwrap(block["configuration"] as? [String: Any])
        XCTAssertEqual((configuration["branches"] as? [[String: Any]])?.first?["name"] as? String, "engram0")
        XCTAssertEqual(block["table_training"] as? [String: AnyHashable],
                       ["lr_multiplier": 1.0, "table_weight_decay": false])
        let latest = try XCTUnwrap(block["latest"] as? [String: Any])
        XCTAssertEqual(latest["trainer_step"] as? Int, 50)
        let branch = try XCTUnwrap((latest["branches"] as? [[String: Any]])?.first)
        XCTAssertEqual(Set(branch.keys), ["branch", "gate_mean", "gate_std", "gate_fraction_below_0_05",
                                          "gate_fraction_above_0_95", "contribution_ratio_mean",
                                          "table_gradient_share_mean", "value_weight_norm", "key_weight_norm", "heads"])
        XCTAssertEqual(branch["gate_mean"] as? Double, 0.5)
        XCTAssertTrue(branch["table_gradient_share_mean"] is NSNull)
        let head = try XCTUnwrap((branch["heads"] as? [[String: Any]])?.first)
        XCTAssertEqual(head["window_rows_used_fraction"] as? Double, 0.25)
        XCTAssertEqual(head["run_rows_used_fraction"] as? Double, 0.5)
        XCTAssertTrue(head["row_norm_max"] is NSNull)

        let plain = CliTrainingRecorder()
        plain.setEngram(.off)
        let plainJSON = try JSONSerialization.jsonObject(with: try plain.encodedJSONData(totalTrainingSeconds: 1))
        let plainBlock = try XCTUnwrap((plainJSON as? [String: Any])?["engram"] as? [String: Any])
        XCTAssertEqual(plainBlock["enabled"] as? Bool, false)
        XCTAssertTrue(plainBlock["latest"] is NSNull)
    }

    // MARK: - A real trainer

    /// Protects: the whole step-line path on a real small Engram trainer —
    /// the trainer records every real step's lookups, gradient sums and gate
    /// statistics, the table read returns finite norms, the line's numbers
    /// are plausible (α in (0, 1), usage in (0, 1], run usage ≥ window usage,
    /// a gradient share in [0, 1], a moved value projection), the health
    /// rules judge it without a raise, and a plain trainer has none of it.
    /// Fails if: a recording point is missed, the read targets the wrong
    /// tensors, or a healthy fresh branch trips a rule.
    func testStepLineFromARealEngramTrainerIsFiniteAndPlausible() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        let arch = try Self.architecture()
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
            momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch,
            initialization: .seeded(initSeed: 3))
        trainer.batchStatsInterval = 1
        let recorder = CliTrainingRecorder()
        let configLines = try EngramRunTelemetry.beginRun(trainer: trainer, path: "test", recorder: recorder)
        XCTAssertEqual(configLines.count, 1)
        XCTAssertTrue(configLines[0].hasPrefix("[ENGRAM] config (run start test) branch=engram0 "), configLines[0])

        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for _ in 0..<3 {
            let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
            XCTAssertNotNil(timing)
        }
        let monitor = TrainingHealthMonitor(valueFC1Applicability: .applies)
        let config = try TrainingHealthTestSupport.config(learningGraceSteps: 0, lrWarmupSteps: 0)
        var lines: [String] = []
        let evaluation = await EngramRunTelemetry.stepLine(
            trainer: trainer, health: (monitor, config), recorder: recorder,
            log: { lines.append($0) }, healthLog: { _ in })
        XCTAssertEqual(lines.count, 1)
        XCTAssertTrue(lines[0].hasPrefix("[ENGRAM] step trainerStep=3 branch=engram0 lookups=6144 "), lines[0])
        let result = try XCTUnwrap(evaluation)
        XCTAssertEqual(result.events, [], "a fresh healthy branch raises nothing: \(result.events)")

        let block = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try recorder.encodedJSONData(totalTrainingSeconds: 1)) as? [String: Any])["engram"] as? [String: Any]
        let branch = try XCTUnwrap(((block?["latest"] as? [String: Any])?["branches"] as? [[String: Any]])?.first)
        let gateMean = try XCTUnwrap(branch["gate_mean"] as? Double)
        XCTAssertGreaterThan(gateMean, 0)
        XCTAssertLessThan(gateMean, 1)
        let gateStd = try XCTUnwrap(branch["gate_std"] as? Double)
        XCTAssertTrue(gateStd.isFinite && gateStd >= 0)
        let share = try XCTUnwrap(branch["table_gradient_share_mean"] as? Double)
        XCTAssertTrue(share >= 0 && share <= 1, "\(share)")
        XCTAssertGreaterThan(try XCTUnwrap(branch["value_weight_norm"] as? Double), 0, "W_V moves from step 1 (R3)")
        XCTAssertGreaterThan(try XCTUnwrap(branch["key_weight_norm"] as? Double), 0)
        let heads = try XCTUnwrap(branch["heads"] as? [[String: Any]])
        XCTAssertEqual(heads.count, 2)
        for head in heads {
            let window = try XCTUnwrap(head["window_rows_used_fraction"] as? Double)
            let run = try XCTUnwrap(head["run_rows_used_fraction"] as? Double)
            XCTAssertTrue(window > 0 && window <= 1, "\(window)")
            XCTAssertGreaterThanOrEqual(run, window)
            XCTAssertLessThanOrEqual(run, 1)
            let p50 = try XCTUnwrap(head["row_norm_p50"] as? Double)
            let maximum = try XCTUnwrap(head["row_norm_max"] as? Double)
            // Rows start at about std·√width = 0.35·√8 ≈ 0.99.
            XCTAssertTrue(p50 > 0.3 && p50 < 3, "\(p50)")
            XCTAssertGreaterThanOrEqual(maximum, p50)
            XCTAssertEqual(head["non_finite_rows"] as? Int, 0)
        }
        // The window was drained: an immediate second line has no gate steps
        // and no lookups, while the run's usage stays.
        var second: [String] = []
        _ = await EngramRunTelemetry.stepLine(trainer: trainer, health: nil, recorder: nil,
                                              log: { second.append($0) }, healthLog: { _ in })
        XCTAssertTrue(second.first?.contains(" lookups=0 gate=-- ") ?? false, "\(second)")

        let plain = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
            momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: try Self.plainArchitecture(),
            initialization: .seeded(initSeed: 3))
        XCTAssertNil(plain.engramTelemetry)
        let plainStates = try await plain.readEngramTableState().states
        XCTAssertEqual(plainStates, [])
        XCTAssertEqual(try EngramRunTelemetry.beginRun(trainer: plain, path: "test", recorder: nil), [])
        let none = await EngramRunTelemetry.stepLine(trainer: plain, health: (monitor, config), recorder: nil,
                                                     log: { _ in XCTFail("no Engram line for a plain model") },
                                                     healthLog: { _ in })
        XCTAssertNil(none)
    }
}
