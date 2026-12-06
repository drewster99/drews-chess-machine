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

    /// CPU reference of a branch's 1×1 projection of its gathered rows,
    /// `[positions, channels, 8, 8]`: for each position and square, the
    /// heads' rows at `indices` (`[positions, heads, 64]`) joined head by head,
    /// times `projection` (`[channels, joinedWidth]`).
    private static func projectedRows(indices: [Int32], positions: Int, tables: [[Float]], heads: [EngramHead],
                                      projection: [Float], channels: Int) -> [Double] {
        let joinedWidth = heads.reduce(0) { $0 + $1.width }
        var out = [Double](repeating: 0, count: positions * channels * 64)
        for position in 0..<positions {
            for square in 0..<64 {
                var joined: [Double] = []
                for (h, head) in heads.enumerated() {
                    let row = Int(indices[(position * heads.count + h) * 64 + square])
                    joined += (0..<head.width).map { Double(tables[h][row * head.width + $0]) }
                }
                for channel in 0..<channels {
                    var sum = 0.0
                    for w in 0..<joinedWidth { sum += Double(projection[channel * joinedWidth + w]) * joined[w] }
                    out[(position * channels + channel) * 64 + square] = sum
                }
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
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 2.5, tableWeightDecay: true, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        XCTAssertEqual(lines, [
            "[ENGRAM] config (run start replay) branch=engram0 feature_set=patch3x3_square insertion=after_block:0"
                + " placement=after_output_norm trunk_channels=32 hash=splitmix64_bit_slice seed=7 words=1"
                + " heads=65536x8@w0:0+16,32768x8@w0:16+15 table_elements=786432 disk=3.0MB(3145728B)"
                + " graph_dtype=float32 graph=3.0MB(3145728B) storage=fp32 table_init=normal(std=0.35)"
                + " value_init=zero key_init=standard gate=key_value_dot rms_norm_epsilon=1e-06"
                + " contribution_epsilon=1e-06 lr_multiplier=2.5 table_weight_decay=on table_update=dense table_momentum=on"
                + " value_projection_weight_decay=on key_projection_weight_decay=on"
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
    /// every trainable's ‖g‖² of the `[DYNAMICS]` sample the step line
    /// drained (owner decision 2026-12-04), named by that sample's step, so
    /// the two lines describe one step; no sample, a zero or a non-finite
    /// total, or a sample of another layout leaves no share; the gate
    /// statistics average over diagnostics steps; a drain empties the window.
    /// Fails if: another component is read, the tables are mislocated, the
    /// share comes from anything but the given sample, or an undefined
    /// sample shows a share.
    func testGradientShareAndGateWindowMath() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let names = ["stem.conv.weight", "engram0.table0.weight", "engram0.table1.weight", "policy.fc.weight"]
        var window = try EngramTelemetryWindow(configuration: engram, trainableTensorNames: names)
        XCTAssertEqual(window.branches.first?.tableTrainableIndices, [1, 2])

        func sample(_ step: Int, _ gradientSquared: [Float], names: [String] = names) throws -> TrainingDynamicsSample {
            let sums = gradientSquared.flatMap { g -> [Float] in
                var row = [Float](repeating: 7, count: TrainingDynamicsSums.componentCount)
                row[TrainingDynamicsSums.gradientSquared] = g
                return row
            }
            return try TrainingDynamicsSample(trainerStep: step, layout: TrainingDynamicsLayout(tensorNames: names), stepSums: sums)
        }

        try window.recordGateStatistics([EngramBranchStepStatistics(
            branch: "engram0", graphComponents: [0.5, 0.26, 0.1, 0.0, 0.2][...])])
        try window.recordGateStatistics([EngramBranchStepStatistics(
            branch: "engram0", graphComponents: [0.7, 0.53, 0.0, 0.3, 0.4][...])])
        XCTAssertThrowsError(try window.recordGateStatistics([]))

        let reading = try XCTUnwrap(window.drain(gradientSample: try sample(100, [3, 0.5, 0.5, 0])).first)
        XCTAssertEqual(reading.gradientShare, EngramBranchWindowReading.GradientShare(share: 0.25, trainerStep: 100))
        let gate = try XCTUnwrap(reading.gate)
        XCTAssertEqual(gate.steps, 2)
        XCTAssertEqual(gate.mean, 0.6, accuracy: 1e-6)
        // std: √(0.26 − 0.25) = 0.1 and √(0.53 − 0.49) = 0.2.
        XCTAssertEqual(gate.standardDeviation, 0.15, accuracy: 1e-6)
        XCTAssertEqual(gate.fractionBelow, 0.05, accuracy: 1e-6)
        XCTAssertEqual(gate.fractionAbove, 0.15, accuracy: 1e-6)
        XCTAssertEqual(gate.contributionRatio, 0.3, accuracy: 1e-6)

        let empty = try XCTUnwrap(window.drain(gradientSample: nil).first)
        XCTAssertNil(empty.gate)
        XCTAssertNil(empty.gradientShare)

        // Undefined: a zero or non-finite total, or another layout's sample.
        XCTAssertNil(try XCTUnwrap(window.drain(gradientSample: try sample(200, [0, 0, 0, 0])).first).gradientShare)
        XCTAssertNil(try XCTUnwrap(window.drain(gradientSample: try sample(300, [.nan, 1, 1, 1])).first).gradientShare)
        XCTAssertNil(try XCTUnwrap(window.drain(gradientSample: try sample(400, [1, 2], names: ["a.weight", "b.weight"]))
            .first).gradientShare)
        XCTAssertEqual(try XCTUnwrap(window.drain(gradientSample: try sample(350, [1, 2, 1, 0])).first).gradientShare,
                       EngramBranchWindowReading.GradientShare(share: 0.75, trainerStep: 350))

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
            distinctPositions: EngramDistinctPositions(count: 64, reachedCap: false),
            gate: EngramBranchWindowReading.Gate(steps: 5, mean: 0.5, standardDeviation: 0.125, fractionBelow: 0.01,
                                                 fractionAbove: 0.02, contributionRatio: 0.0625),
            gradientShare: EngramBranchWindowReading.GradientShare(share: 0.1, trainerStep: 1000))
        let tables = EngramBranchTableState(
            branch: "engram0",
            heads: [EngramRowNormSummary(rows: 1024, nonFiniteRows: 0, p50: 1, p99: 1.5, max: 2)],
            valueWeightNorm: 0.25, keyWeightNorm: 3)
        let observed = EngramStepObservation(trainerStep: 1000, branches: [EngramStepObservation.Branch(
            window: window, tables: tables, initialRowNormScales: [1], distinctKeysPerPosition: 64)])
        XCTAssertEqual(EngramLog.stepLines(observed), [
            "[ENGRAM] step trainerStep=1000 branch=engram0 lookups=4096 positions=64"
                + " gate=mean:0.5,std:0.125,lt0.05:0.01,gt0.95:0.02,steps:5 contrib=0.0625"
                + " value_norm=0.25 key_norm=3.0 grad_share=share:0.1,step:1000"
                + " head0=used:0.2500/0.5000,distinct:256,since_start:512,rows:1024,oob:0,norm:p50:1.0/p99:1.5/max:2.0,nonfinite:0",
        ])
        let unread = EngramStepObservation(trainerStep: 1000, branches: [EngramStepObservation.Branch(
            window: EngramBranchWindowReading(branch: "engram0", heads: window.heads,
                                              distinctPositions: EngramDistinctPositions(count: 16384, reachedCap: true),
                                              gate: nil, gradientShare: nil),
            tables: nil, initialRowNormScales: [1], distinctKeysPerPosition: 64)])
        XCTAssertEqual(EngramLog.stepLines(unread), [
            "[ENGRAM] step trainerStep=1000 branch=engram0 lookups=4096 positions=16384+ gate=-- contrib=-- value_norm=--"
                + " key_norm=-- grad_share=-- head0=used:0.2500/0.5000,distinct:256,since_start:512,rows:1024,oob:0,norm:--",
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
        recorder.setEngram(.configured(engram, tableTraining: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        let usage = (0..<2).map { _ in
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 256, runDistinctRows: 512,
                                                windowLookups: 4096, windowOutOfRangeLookups: 0)
        }
        recorder.recordEngramStep(EngramStepObservation(
            trainerStep: 50, configuration: engram,
            windows: [EngramBranchWindowReading(
                branch: "engram0", heads: usage,
                distinctPositions: EngramDistinctPositions(count: 64, reachedCap: false),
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
                       ["lr_multiplier": 1.0, "table_weight_decay": false, "table_update": "dense", "table_momentum": true,
                        "value_projection_weight_decay": true, "key_projection_weight_decay": true])
        let latest = try XCTUnwrap(block["latest"] as? [String: Any])
        XCTAssertEqual(latest["trainer_step"] as? Int, 50)
        let branch = try XCTUnwrap((latest["branches"] as? [[String: Any]])?.first)
        XCTAssertEqual(Set(branch.keys), ["branch", "gate_mean", "gate_std", "gate_fraction_below_0_05",
                                          "gate_fraction_above_0_95", "contribution_ratio_mean",
                                          "table_gradient_share", "table_gradient_share_trainer_step",
                                          "value_weight_norm", "key_weight_norm", "heads", "non_finite"])
        XCTAssertEqual(branch["gate_mean"] as? Double, 0.5)
        XCTAssertTrue(branch["table_gradient_share"] is NSNull)
        XCTAssertTrue(branch["table_gradient_share_trainer_step"] is NSNull)
        let head = try XCTUnwrap((branch["heads"] as? [[String: Any]])?.first)
        XCTAssertEqual(head["window_rows_used_fraction"] as? Double, 0.25)
        XCTAssertEqual(head["since_start_rows_used_fraction"] as? Double, 0.5)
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
        let trainer = try await runOffTheCooperativePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
                momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch,
                initialization: .seeded(initSeed: 3))
        }
        trainer.batchStatsInterval = 1
        let recorder = CliTrainingRecorder()
        let configLines = try EngramRunTelemetry.beginRun(trainer: trainer, path: "test", recorder: recorder)
        XCTAssertEqual(configLines.count, 1)
        XCTAssertTrue(configLines[0].hasPrefix("[ENGRAM] config (run start test) branch=engram0 "), configLines[0])

        // Distinguishable projections: W_V a small sentinel ramp, W_K the
        // drawn key projection scaled ×4, so a swapped or misnamed read
        // cannot match both CPU norms below.
        let plan = arch.weightTensorPlan()
        let branchSpec = try XCTUnwrap(arch.engram?.branches.first)
        let valueIndex = try XCTUnwrap(plan.firstIndex { $0.name == branchSpec.valueTensorName })
        let keyIndex = try XCTUnwrap(plan.firstIndex { $0.name == branchSpec.keyTensorName })
        var start = try await trainer.network.exportWeights()
        start[valueIndex] = start[valueIndex].indices.map { Float($0 % 7 + 1) * 0.001 }
        start[keyIndex] = start[keyIndex].map { $0 * 4 }
        try await trainer.loadBaseWeightsResetVelocity(start)

        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for step in 1...3 {
            // The step line falls on step 3: its writer asks that step for
            // the `[DYNAMICS]` sums the gradient share is read from.
            if step == 3 { trainer.requestDynamicsSample() }
            let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
            XCTAssertNotNil(timing)
        }
        let monitor = TrainingHealthMonitor(valueFC1Applicability: .applies)
        let config = try TrainingHealthTestSupport.config(learningGraceSteps: 0, lrWarmupSteps: 0)
        var lines: [String] = []
        let evaluation = await EngramRunTelemetry.stepLine(
            trainer: trainer, dynamicsSample: trainer.dynamicsLog.drain()?.sample, health: (monitor, config), recorder: recorder,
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
        let share = try XCTUnwrap(branch["table_gradient_share"] as? Double)
        XCTAssertTrue(share >= 0 && share <= 1, "\(share)")
        XCTAssertEqual(branch["table_gradient_share_trainer_step"] as? Int, 3)
        // The logged norms are the named tensors' Frobenius norms (CPU, over
        // the weights the step line read: no step ran since).
        let trained = try await trainer.network.exportWeights()
        func cpuNorm(_ values: [Float]) -> Double { values.reduce(0) { $0 + Double($1) * Double($1) }.squareRoot() }
        let valueNorm = cpuNorm(trained[valueIndex])
        let keyNorm = cpuNorm(trained[keyIndex])
        XCTAssertGreaterThan(abs(valueNorm - keyNorm), 1e-3 * max(valueNorm, keyNorm), "the sentinels are distinguishable")
        XCTAssertEqual(try XCTUnwrap(branch["value_weight_norm"] as? Double), valueNorm, accuracy: 1e-5 * valueNorm)
        XCTAssertEqual(try XCTUnwrap(branch["key_weight_norm"] as? Double), keyNorm, accuracy: 1e-5 * keyNorm)
        // The forward pass's taps read the same named tensors: the value tap
        // is the gathered rows through the tensor named value, the key tap
        // through the one named key (a swap of the taps or of the graph's
        // projections fails one of the two).
        let tapped = try await runOffTheCooperativePool {
            try ChessNetwork(arch: arch, initialization: .overwrittenByLoad, analysisTaps: true)
        }
        try await tapped.loadWeights(trained)
        let count = 3
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) { boards += BoardEncoder.encode(probe.state, encoding: arch.inputEncoding) }
        let taps = Dictionary(uniqueKeysWithValues: try await tapped.evaluateAnalysisTaps(boards: boards, count: count)
            .map { ($0.name, $0.values) })
        let tables = try branchSpec.hash.heads.indices.map { head in
            trained[try XCTUnwrap(plan.firstIndex { $0.name == branchSpec.tableTensorName(head: head) })]
        }
        let indexer = try EngramIndexer(inputEncoding: arch.inputEncoding, configuration: try XCTUnwrap(arch.engram))
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }
        for (tapName, projection) in [("engram0_value", trained[valueIndex]), ("engram0_key", trained[keyIndex])] {
            let tap = try XCTUnwrap(taps[tapName], tapName)
            let expected = Self.projectedRows(indices: indices, positions: count, tables: tables,
                                              heads: branchSpec.hash.heads, projection: projection, channels: 32)
            XCTAssertEqual(tap.count, expected.count, tapName)
            let scale = expected.map { abs($0) }.max() ?? 0
            let worst = zip(tap, expected).map { abs(Double($0) - $1) }.max() ?? .infinity
            XCTAssertGreaterThan(scale, 1e-3, "\(tapName) is non-trivial")
            XCTAssertLessThan(worst, 1e-5 * max(1, scale), "\(tapName) vs CPU rows · its named projection")
        }
        let heads = try XCTUnwrap(branch["heads"] as? [[String: Any]])
        XCTAssertEqual(heads.count, 2)
        for head in heads {
            let window = try XCTUnwrap(head["window_rows_used_fraction"] as? Double)
            let run = try XCTUnwrap(head["since_start_rows_used_fraction"] as? Double)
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
        _ = await EngramRunTelemetry.stepLine(trainer: trainer, dynamicsSample: nil, health: nil, recorder: nil,
                                              log: { second.append($0) }, healthLog: { _ in })
        XCTAssertTrue(second.first?.contains(" lookups=0 positions=0 gate=-- ") ?? false, "\(second)")

        let plain = try await runOffTheCooperativePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
                momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: try Self.plainArchitecture(),
                initialization: .seeded(initSeed: 3))
        }
        XCTAssertNil(plain.engramTelemetry)
        let plainStates = try await plain.readEngramTableState().states
        XCTAssertEqual(plainStates, [])
        XCTAssertEqual(try EngramRunTelemetry.beginRun(trainer: plain, path: "test", recorder: nil), [])
        let none = await EngramRunTelemetry.stepLine(trainer: plain, dynamicsSample: nil, health: (monitor, config), recorder: nil,
                                                     log: { _ in XCTFail("no Engram line for a plain model") },
                                                     healthLog: { _ in })
        XCTAssertNil(none)
    }

    // MARK: - Review fixes (phase 6)

    /// Protects: a non-finite Engram reading (a NaN projection norm, an
    /// infinite contribution) never costs results.json: the value is `null`,
    /// its key is listed in `non_finite`, and the alarms and termination
    /// reason recorded beside it are written.
    /// Fails if: `JSONEncoder` meets the NaN (it throws and the whole file is
    /// lost) or the non-finite value is written as a number.
    func testANonFiniteEngramReadingKeepsResultsJSONWithAlarmsAndTermination() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let recorder = CliTrainingRecorder()
        recorder.setEngram(.configured(engram, tableTraining: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        let usage = (0..<2).map { _ in
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 256, runDistinctRows: 512,
                                                windowLookups: 4096, windowOutOfRangeLookups: 0)
        }
        let observation = EngramStepObservation(
            trainerStep: 70, configuration: engram,
            windows: [EngramBranchWindowReading(
                branch: "engram0", heads: usage, distinctPositions: EngramDistinctPositions(count: 64, reachedCap: false),
                gate: EngramBranchWindowReading.Gate(steps: 5, mean: 0.5, standardDeviation: 0.1, fractionBelow: 0,
                                                     fractionAbove: 0, contributionRatio: .infinity),
                gradientShare: nil)],
            tables: [EngramBranchTableState(
                branch: "engram0",
                heads: [EngramRowNormSummary(rows: 1024, nonFiniteRows: 3, p50: 1, p99: 2, max: 3),
                        EngramRowNormSummary(rows: 512, nonFiniteRows: 0, p50: 1, p99: 2, max: 3)],
                valueWeightNorm: .nan, keyWeightNorm: 2)])
        recorder.recordEngramStep(observation)
        var evaluator = TrainingHealthEvaluator(valueFC1Applicability: .applies)
        let evaluation = evaluator.evaluate(TrainingHealthObservation(
            trainerStep: 70, window: nil, layerHealth: nil, engram: observation, stamp: TrainingHealthTestSupport.stamp(),
            effectiveLearningRate: nil, effectiveMomentum: nil), config: try TrainingHealthTestSupport.config(
                learningGraceSteps: 0, lrWarmupSteps: 0))
        XCTAssertFalse(evaluation.events.isEmpty, "the non-finite rows raise engram_table_runaway")
        recorder.appendAlarmEvents(evaluation.events)
        recorder.setTerminationReason(.trainingHealthAlarm)

        let json = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try recorder.encodedJSONData(totalTrainingSeconds: 1)) as? [String: Any])
        XCTAssertEqual((json["alarms"] as? [Any])?.count, evaluation.events.count)
        XCTAssertNotNil(json["termination_reason"] as? String)
        let branch = try XCTUnwrap((((json["engram"] as? [String: Any])?["latest"] as? [String: Any])?["branches"]
            as? [[String: Any]])?.first)
        XCTAssertTrue(branch["value_weight_norm"] is NSNull)
        XCTAssertTrue(branch["contribution_ratio_mean"] is NSNull)
        XCTAssertEqual(branch["key_weight_norm"] as? Double, 2)
        XCTAssertEqual(branch["non_finite"] as? [String], ["contribution_ratio_mean", "value_weight_norm"])
        let head = try XCTUnwrap((branch["heads"] as? [[String: Any]])?.first)
        XCTAssertEqual(head["non_finite"] as? [String], [])
    }

    /// Protects: a window of one valid board repeated, indexed by the real
    /// indexer and recorded through the trainer's stage-and-land path, does
    /// not raise `engram_index_anomaly`: the coverage floor is bounded by the
    /// distinct keys the window offered (64 per distinct position), not by
    /// its raw lookups.
    /// Fails if: the floor goes back to min(lookups, rows) (4096 lookups of
    /// one board would then need 41 distinct rows of a 2¹⁶-row head) or the
    /// distinct positions are miscounted.
    func testRepeatedValidBoardsThroughTheRealIndexerDoNotRaiseTheIndexAnomaly() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let positions = 4096
        let one = BoardEncoder.encode(.starting, encoding: arch.inputEncoding)
        let planes = [[Float]](repeating: one, count: positions).flatMap { $0 }
        let indexer = try EngramIndexer(inputEncoding: arch.inputEncoding, configuration: engram)
        var indices = [Int32](repeating: 0, count: try indexer.outputCount(positions: positions))
        var placements = [UInt64](repeating: 0, count: positions)
        try planes.withUnsafeBufferPointer { input in
            try indices.withUnsafeMutableBufferPointer { out in
                try placements.withUnsafeMutableBufferPointer {
                    try indexer.computeIndices(positions: positions, planes: input, into: out, placements: $0)
                }
            }
        }
        let names = arch.trainableTensorPlan().map(\.name)
        let log = EngramTelemetryLog(window: try EngramTelemetryWindow(configuration: engram, trainableTensorNames: names))
        try log.stageLookups(indices: indices, positions: positions, placements: placements)
        try log.recordLandedStep()
        let window = try XCTUnwrap(log.drain(gradientSample: nil).first)
        XCTAssertEqual(window.distinctPositions, EngramDistinctPositions(count: 1, reachedCap: false))
        XCTAssertEqual(window.heads.map(\.windowLookups), [positions * 64, positions * 64])
        for head in window.heads { XCTAssertLessThanOrEqual(head.windowDistinctRows, 64) }

        var evaluator = TrainingHealthEvaluator(valueFC1Applicability: .applies)
        let observation = EngramStepObservation(trainerStep: 100, configuration: engram, windows: [window], tables: nil)
        let result = evaluator.evaluate(TrainingHealthObservation(
            trainerStep: 100, window: nil, layerHealth: nil, engram: observation, stamp: TrainingHealthTestSupport.stamp(),
            effectiveLearningRate: nil, effectiveMomentum: nil), config: try TrainingHealthTestSupport.config(
                learningGraceSteps: 0, lrWarmupSteps: 0))
        XCTAssertEqual(result.events.filter { $0.rule == .engramIndexAnomaly }, [], "\(result.events)")
    }

    /// Protects: a batch's lookups count only when its update lands — a drain
    /// between staging and landing sees none of them, a landing counts them
    /// once, and a staged batch whose step never landed is replaced by the
    /// next stage (never counted); the distinct-position count stops at its
    /// cap.
    /// Fails if: lookups are counted at phase 1 again (a step line then
    /// reports lookups of a step whose update its table read cannot see), or
    /// a dropped batch leaks into the window.
    func testLookupsCountOnlyWhenTheirStepLands() throws {
        let arch = try Self.architecture()
        let engram = try XCTUnwrap(arch.engram)
        let names = arch.trainableTensorPlan().map(\.name)
        var window = try EngramTelemetryWindow(configuration: engram, trainableTensorNames: names)
        XCTAssertEqual(window.distinctPositionCap, 1024, "2^16 rows / 64 keys per position")
        let first = Self.indices(positions: 2, heads: 2) { _, _, square in Int32(square) }
        let second = Self.indices(positions: 1, heads: 2) { _, _, square in Int32(square % 8) }

        try window.stageLookups(indices: first, positions: 2, placements: [1, 2])
        let beforeLanding = try XCTUnwrap(window.drain(gradientSample: nil).first)
        XCTAssertEqual(beforeLanding.heads.map(\.windowLookups), [0, 0])
        XCTAssertEqual(beforeLanding.distinctPositions.count, 0)

        try window.recordLandedStep()
        XCTAssertEqual(window.landedSteps, 1)
        let landed = try XCTUnwrap(window.drain(gradientSample: nil).first)
        XCTAssertEqual(landed.heads.map(\.windowLookups), [128, 128])
        XCTAssertEqual(landed.heads.map(\.windowDistinctRows), [64, 64])
        XCTAssertEqual(landed.distinctPositions, EngramDistinctPositions(count: 2, reachedCap: false))
        XCTAssertEqual(window.landedSteps, 0)

        // A stage whose step never lands is replaced, not counted.
        try window.stageLookups(indices: first, positions: 2, placements: [3, 4])
        try window.stageLookups(indices: second, positions: 1, placements: [5])
        try window.recordLandedStep()
        let replaced = try XCTUnwrap(window.drain(gradientSample: nil).first)
        XCTAssertEqual(replaced.heads.map(\.windowLookups), [64, 64])
        XCTAssertEqual(replaced.heads.map(\.windowDistinctRows), [8, 8])
        XCTAssertEqual(replaced.distinctPositions.count, 1)

        // A discarded stage never counts; a landing without one counts no lookups.
        try window.stageLookups(indices: first, positions: 2, placements: [6, 7])
        window.discardStagedLookups()
        try window.recordLandedStep()
        XCTAssertEqual(try XCTUnwrap(window.drain(gradientSample: nil).first).heads.map(\.windowLookups), [0, 0])

        // The cap.
        let many = (0..<1100).map { UInt64($0) }
        try window.stageLookups(indices: Self.indices(positions: 1100, heads: 2) { _, _, _ in 0 }, positions: 1100,
                                placements: many)
        try window.recordLandedStep()
        XCTAssertEqual(try XCTUnwrap(window.drain(gradientSample: nil).first).distinctPositions,
                       EngramDistinctPositions(count: 1024, reachedCap: true))

        XCTAssertThrowsError(try window.stageLookups(indices: first, positions: 2, placements: [1]))
        XCTAssertThrowsError(try window.stageLookups(indices: second, positions: 2, placements: [1, 2]))
    }

    /// Protects (F9): a batch staged while the window it was staged into
    /// had reached its distinct-position cap, then landed after a step line
    /// drained that window, brings its placements into the fresh window:
    /// cap → stage → drain → land counts the batch's positions.
    /// Fails if: staging skips the fingerprints when the window is capped
    /// (the fresh window then has lookups but no positions, and the
    /// index-anomaly floor bounded by 64 × positions misjudges it).
    func testABatchStagedAtTheCapKeepsItsPlacementsAcrossADrain() throws {
        let arch = try Self.architecture()
        let names = arch.trainableTensorPlan().map(\.name)
        var window = try EngramTelemetryWindow(configuration: try XCTUnwrap(arch.engram), trainableTensorNames: names)
        let cap = window.distinctPositionCap
        try window.stageLookups(indices: Self.indices(positions: cap, heads: 2) { _, _, _ in 0 }, positions: cap,
                                placements: (0..<cap).map { UInt64($0) })
        try window.recordLandedStep()
        // The window is at its cap; the next batch is staged now ...
        try window.stageLookups(indices: Self.indices(positions: 3, heads: 2) { p, _, s in Int32(p * 64 + s) },
                                positions: 3, placements: [70_001, 70_002, 70_003])
        // ... a step line drains the capped window before that batch lands ...
        XCTAssertEqual(try XCTUnwrap(window.drain(gradientSample: nil).first).distinctPositions,
                       EngramDistinctPositions(count: cap, reachedCap: true))
        // ... and the batch lands in the fresh window with its positions.
        try window.recordLandedStep()
        let fresh = try XCTUnwrap(window.drain(gradientSample: nil).first)
        XCTAssertEqual(fresh.heads.map(\.windowLookups), [3 * 64, 3 * 64])
        XCTAssertEqual(fresh.distinctPositions, EngramDistinctPositions(count: 3, reachedCap: false))
    }

    /// Protects: the placement fingerprints `computeIndices` writes beside
    /// the indices — equal for positions whose pieces stand on the same
    /// squares (whatever else the planes hold), different when any piece
    /// moves or changes — leave the indices exactly as without them, and a
    /// fingerprint buffer of the wrong size is refused.
    /// Fails if: the fingerprint reads another part of the board than the
    /// decoded placement, ignores a square, or the second pass changes the
    /// indices.
    func testPlacementFingerprints() throws {
        let indexer = try EngramIndexer(inputEncoding: .basic25, configuration: try XCTUnwrap(try Self.architecture().engram))
        let start = BoardEncoder.encode(.starting, encoding: .basic25)
        var otherPlanes = start
        // A plane past the 12 piece planes (castling) changes; the placement does not.
        otherPlanes[12 * 64] = otherPlanes[12 * 64] == 0 ? 1 : 0
        var moved = start
        XCTAssertEqual(moved[36], 0)
        moved[36] = 1  // a pawn of the side to move on an empty middle square
        var swapped = start
        // A white knight (plane 1) where a white bishop (plane 2) stood: same
        // occupied squares, another piece.
        let bishopSquare = try XCTUnwrap((0..<64).first { start[2 * 64 + $0] == 1 })
        swapped[2 * 64 + bishopSquare] = 0
        swapped[1 * 64 + bishopSquare] = 1
        let planes = start + otherPlanes + moved + swapped + start
        let positions = 5
        var fingerprints = [UInt64](repeating: 0, count: positions)
        var withPlacements = [Int32](repeating: -1, count: try indexer.outputCount(positions: positions))
        try planes.withUnsafeBufferPointer { input in
            try withPlacements.withUnsafeMutableBufferPointer { out in
                try fingerprints.withUnsafeMutableBufferPointer {
                    try indexer.computeIndices(positions: positions, planes: input, into: out, placements: $0)
                }
            }
        }
        var withoutPlacements = [Int32](repeating: -1, count: try indexer.outputCount(positions: positions))
        try planes.withUnsafeBufferPointer { input in
            try withoutPlacements.withUnsafeMutableBufferPointer {
                try indexer.computeIndices(positions: positions, planes: input, into: $0)
            }
        }
        XCTAssertEqual(withPlacements, withoutPlacements)
        XCTAssertEqual(fingerprints[0], fingerprints[1], "only the piece placement counts")
        XCTAssertEqual(fingerprints[0], fingerprints[4])
        XCTAssertNotEqual(fingerprints[0], fingerprints[2], "a piece added")
        XCTAssertNotEqual(fingerprints[0], fingerprints[3], "a piece changed")

        var wrong = [UInt64](repeating: 0, count: positions - 1)
        XCTAssertThrowsError(try planes.withUnsafeBufferPointer { input in
            try withPlacements.withUnsafeMutableBufferPointer { out in
                try wrong.withUnsafeMutableBufferPointer {
                    try indexer.computeIndices(positions: positions, planes: input, into: out, placements: $0)
                }
            }
        }) { error in
            XCTAssertEqual(error as? EngramIndexerError, .placementCountMismatch(positions: positions, actual: positions - 1))
        }
    }

    /// Protects: a run's last partial window reaches the log and
    /// results.json at its normal end (`finalFlush`), and a final flush right
    /// after a step line that covered the last step writes nothing.
    /// Fails if: results.json keeps an earlier step line's reading (a run
    /// ending between lines reported the usage of trainer step 1), or the
    /// flush repeats a line.
    func testTheFinalFlushWritesOnlyAnUnreportedWindow() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        let arch = try Self.architecture()
        let trainer = try await runOffTheCooperativePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
                momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch,
                initialization: .seeded(initSeed: 3))
        }
        let recorder = CliTrainingRecorder()
        _ = try EngramRunTelemetry.beginRun(trainer: trainer, path: "test", recorder: recorder)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        _ = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
        var lines: [String] = []
        _ = await EngramRunTelemetry.stepLine(trainer: trainer, dynamicsSample: nil, health: nil, recorder: recorder,
                                              log: { lines.append($0) }, healthLog: { _ in })
        for _ in 0..<2 {
            _ = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
        }
        _ = await EngramRunTelemetry.stepLine(trainer: trainer, kind: .finalFlush, dynamicsSample: nil, health: nil, recorder: recorder,
                                              log: { lines.append($0) }, healthLog: { _ in })
        XCTAssertEqual(lines.count, 2, "\(lines)")
        XCTAssertTrue(lines[1].hasPrefix("[ENGRAM] step trainerStep=3 branch=engram0 lookups=4096 "), lines[1])
        let latest = try XCTUnwrap((JSONSerialization.jsonObject(
            with: try recorder.encodedJSONData(totalTrainingSeconds: 1)) as? [String: Any])?["engram"] as? [String: Any])
        XCTAssertEqual((latest["latest"] as? [String: Any])?["trainer_step"] as? Int, 3)

        _ = await EngramRunTelemetry.stepLine(trainer: trainer, kind: .finalFlush, dynamicsSample: nil, health: nil, recorder: recorder,
                                              log: { lines.append($0) }, healthLog: { _ in })
        XCTAssertEqual(lines.count, 2, "nothing landed since the last line: \(lines)")
    }
}
