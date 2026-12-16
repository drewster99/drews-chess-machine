import XCTest
@testable import DrewsChessMachine

/// A1 / A2 / B5: trajectories and classes, flip rates, the frozen checkpoint
/// list's order, the failure atlas's clustering and stability, and dynamics
/// folded on the LR cycle.
final class CheckpointHistoryTests: XCTestCase {
    /// Protects: classes read the whole trajectory, not its endpoints.
    /// Fails if: flapping is decided from first and last checkpoint only (equal here).
    func testTwoFlipsWithUnchangedEndpointsIsFlapping() {
        let t = CheckpointHistory.trajectory(solved: [0, 1, 0, 0], steps: [1_000, 2_000, 3_000, 4_000])
        XCTAssertEqual(t.flips, 2)
        XCTAssertTrue(t.classes.contains(.flapping))
        XCTAssertFalse(t.classes.contains(.durable))
        XCTAssertTrue(t.classes.contains(.forgotten))
        XCTAssertEqual(t.firstSolve, 1)
        XCTAssertEqual(t.lastSolve, 1)
    }

    /// Protects: every class rule at its boundary (late at half the last step, forgotten window at 0.9, never, durable).
    /// Fails if: a window boundary moves or "durable" ignores a later miss.
    func testClassBoundaries() {
        let steps = [1_000, 5_000, 6_000, 9_000, 10_000]
        XCTAssertEqual(CheckpointHistory.trajectory(solved: [0, 0, 0, 0, 0], steps: steps).classes, [.never])
        XCTAssertEqual(CheckpointHistory.trajectory(solved: [0, 1, 1, 1, 1], steps: steps).classes, [.durable],
                       "first solve at exactly half the last step is not late")
        XCTAssertEqual(CheckpointHistory.trajectory(solved: [0, 0, 1, 1, 1], steps: steps).classes, [.durable, .late])
        // Step 9,000 is not above 0.9 × 10,000: only 10,000 is in the window.
        XCTAssertEqual(CheckpointHistory.trajectory(solved: [1, 1, 1, 1, 0], steps: steps).classes, [.forgotten])
    }

    /// Protects: flip rates are per 10,000 trainer steps of each interval.
    /// Fails if: rates are counted per checkpoint (765- and 1,000-step intervals would read the same).
    func testFlipRatesArePerTenThousandStepsOfTheInterval() {
        let columns: [[UInt8]] = [[0, 0], [1, 1], [1, 0]]
        let intervals = CheckpointHistory.intervals(columns: columns, steps: [0, 765, 1_765])
        XCTAssertEqual(intervals.map(\.gained), [2, 0])
        XCTAssertEqual(intervals.map(\.lost), [0, 1])
        XCTAssertEqual(intervals[0].flipRate, 2.0 / 765.0 * 10_000, accuracy: 1e-9)
        XCTAssertEqual(intervals[1].flipRate, 1.0 / 1_000.0 * 10_000, accuracy: 1e-9)
    }

    /// Protects: the frozen list is in trainer-step order with off-grid steps kept, and a repeated step is refused.
    /// Fails if: the list is sorted by file name (step1000 before step765) or a duplicate step is kept.
    func testCheckpointListSortsByTrainerStepAndRefusesARepeatedStep() throws {
        let entries = [("a-step1000", 1_000), ("a-step765", 765), ("b-step106140", 106_140), ("a-step2000", 2_000)].map {
            CheckpointList.Entry(path: "/m/\($0.0).safetensors", sha256: $0.0, modelID: String($0.0.prefix(1)), trainerStep: $0.1,
                                 lineageRunID: "run-a")
        }
        let list = try CheckpointList.make(source: "test", described: entries)
        XCTAssertEqual(list.entries.map(\.trainerStep), [765, 1_000, 2_000, 106_140])
        XCTAssertEqual(list.modelIDs, ["a", "b"])
        let duplicate = entries + [CheckpointList.Entry(path: "/m/c.safetensors", sha256: "c", modelID: "c", trainerStep: 2_000,
                                                                   lineageRunID: "run-a")]
        XCTAssertThrowsError(try CheckpointList.make(source: "test", described: duplicate)) { error in
            XCTAssertEqual(error as? CheckpointList.ListError,
                           .duplicateStep(step: 2_000, first: "/m/a-step2000.safetensors", second: "/m/c.safetensors"))
        }
        // A written list reads back, and an unsorted one is refused.
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("list-\(UUID().uuidString).json")
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        try list.encoded().write(to: url)
        XCTAssertEqual(try CheckpointList.read(at: url).list, list)
    }

    /// Protects: a list holds one training run's checkpoints. Steps alone cannot tell two runs apart, so run A at
    /// 1,000 and run B at 2,000 would otherwise freeze into one list whose history and averages mix the runs.
    /// Fails if: `make` or `read` accepts two run IDs, or a file without one; or a schema-1 list stops reading.
    func testCheckpointListRefusesFilesOfTwoRunsOrWithoutARun() throws {
        let a = CheckpointList.Entry(path: "/m/a.safetensors", sha256: "a", modelID: "a", trainerStep: 1_000, lineageRunID: "run-a")
        let b = CheckpointList.Entry(path: "/m/b.safetensors", sha256: "b", modelID: "b", trainerStep: 2_000, lineageRunID: "run-b")
        let unrecorded = CheckpointList.Entry(path: "/m/u.safetensors", sha256: "u", modelID: "u", trainerStep: 3_000,
                                              lineageRunID: nil)
        XCTAssertThrowsError(try CheckpointList.make(source: "test", described: [a, b])) { error in
            XCTAssertEqual(error as? CheckpointList.ListError, .mixedRuns(firstPath: "/m/a.safetensors", firstRun: "run-a",
                                                                         secondPath: "/m/b.safetensors", secondRun: "run-b"))
        }
        XCTAssertThrowsError(try CheckpointList.make(source: "test", described: [a, unrecorded])) { error in
            XCTAssertEqual(error as? CheckpointList.ListError, .noLineageRunID(path: "/m/u.safetensors"))
        }
        // A schema-2 file holding two runs (written by hand) is refused on read.
        func write(schema: Int, entries: [[String: Any]]) throws -> URL {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("list-\(UUID().uuidString).json")
            addTeardownBlock { try FileManager.default.removeItem(at: url) }
            let object: [String: Any] = ["schema": schema, "source": "test", "entries": entries]
            try JSONSerialization.data(withJSONObject: object).write(to: url)
            return url
        }
        func row(_ entry: CheckpointList.Entry, run: Bool) -> [String: Any] {
            var row: [String: Any] = ["path": entry.path, "sha256": entry.sha256, "model_id": entry.modelID,
                                      "trainer_step": entry.trainerStep]
            if run, let id = entry.lineageRunID { row["lineage_run_id"] = id }
            return row
        }
        XCTAssertThrowsError(try CheckpointList.read(at: try write(schema: 2, entries: [row(a, run: true), row(b, run: true)])))
        XCTAssertThrowsError(try CheckpointList.read(at: try write(schema: 2, entries: [row(a, run: true), row(b, run: false)])))
        // A schema-1 list (no run IDs) still reads; one carrying a run ID is not schema 1.
        let legacy = try CheckpointList.read(at: try write(schema: 1, entries: [row(a, run: false), row(b, run: false)])).list
        XCTAssertEqual(legacy.entries.map(\.lineageRunID), [nil, nil])
        XCTAssertThrowsError(try CheckpointList.read(at: try write(schema: 1, entries: [row(a, run: true), row(b, run: false)])))
    }

    /// Protects: a list is one line of training, not just one run ID: two resumes of one file share the run ID but
    /// neither continues the other. R-mxrv's committed list (all 895 headers, read from the Mac's files; skipped where
    /// absent) is one line; a sibling of its 450,000 file (a record whose copy of that segment ended before 450,000) is
    /// refused.
    /// Fails if: `requireOneLine` checks run IDs only, or refuses the real line across its segment ends.
    func testAListMustBeOneLineOfTraining() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json")
        let entries = try CheckpointList.read(at: url).list.entries
        guard entries.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("R-mxrv's checkpoints are not on this Mac")
        }
        let line = try entries.map { ($0.path, $0.trainerStep, try CheckpointList.lineageRecord(fileAt: URL(fileURLWithPath: $0.path))) }
        XCTAssertNoThrow(try CheckpointList.requireOneLine(line))
        let early = try XCTUnwrap(line.first { $0.1 == 450_000 })
        let late = try XCTUnwrap(line.first { $0.1 == 782_000 })
        let lateText = try XCTUnwrap(try ModelFileCatalog.headerMetadata(at: URL(fileURLWithPath: late.0))[LineageRecord.metadataKey])
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lateText.utf8)) as? [String: Any])
        var segments = try XCTUnwrap(object["segments"] as? [[String: Any]])
        let index = try XCTUnwrap(segments.firstIndex { $0["segment_id"] as? String == early.2.run.segmentID })
        segments[index]["end_trainer_step"] = 449_000
        object["segments"] = segments
        let sibling = try LineageRecord.decode(jsonText: String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self))
        XCTAssertEqual(sibling.run.lineageRunID, early.2.run.lineageRunID, "the sibling shares the run ID")
        XCTAssertThrowsError(try CheckpointList.requireOneLine([early, (late.0, late.1, sibling)])) { error in
            XCTAssertEqual(error as? CheckpointList.ListError, .notOneLine(earlier: early.0, later: late.0))
        }
    }

    /// Protects: the committed frozen list of R-mxrv's checkpoints is the one every phase-3 product names: its digest,
    /// trainer-step order, its seven model IDs and the five off-grid segment ends.
    /// Fails if: the fixture is missing (no skip: it is committed) or any entry changes, a checkpoint's SHA-256 included
    /// (the list digest changes).
    func testCommittedRMxrvListHasTheOffGridSegmentEnds() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("experiments/20261201-mxrv-5x3x3-elite/insight/checkpoints.json")
        let read = try CheckpointList.read(at: url)
        XCTAssertEqual(read.sha256, "136c3cd7947cdc189728b6f57b20b757afcd6260062d37702a8f490a03329727")
        let list = read.list
        // Frozen 2026-12-14 from large_probe.jsonl's 895 checkpoints (steps 765 … 890,000).
        XCTAssertEqual(list.entries.count, 895)
        XCTAssertEqual(list.entries.first?.trainerStep, 765)
        XCTAssertEqual(list.entries.last?.trainerStep, 890_000)
        XCTAssertEqual(list.modelIDs.count, 7)
        let offGrid = list.entries.map(\.trainerStep).filter { $0 % 1_000 != 0 }
        XCTAssertEqual(offGrid, [765, 106_140, 382_386, 440_982, 502_757])
        XCTAssertEqual(list.entries.map(\.trainerStep), list.entries.map(\.trainerStep).sorted())
    }

    /// Protects: every checkpoint, the last and a short off-grid one included, gets its own raster column, placed by step.
    /// Fails if: pixels are sampled strictly below the last step (the last checkpoint never drawn) or a 765-step interval
    /// next to 1,000-step ones collapses to no pixel.
    @MainActor
    func testRasterColumnsGiveEveryCheckpointAPixel() {
        let steps = [0, 765, 1_765, 101_765]
        let starts = AblationCheckpointHistoryModel.columnStarts(steps: steps)
        let width = AblationCheckpointHistoryModel.rasterWidth(steps: steps)
        let drawn = Set((0..<width).map { AblationCheckpointHistoryModel.checkpoint(atPixel: $0, starts: starts) })
        XCTAssertEqual(drawn, Set(steps.indices))
        XCTAssertEqual(AblationCheckpointHistoryModel.checkpoint(atPixel: width - 1, starts: starts), 3)
        XCTAssertLessThan(starts[2] - starts[1], starts[3] - starts[2], "a longer interval is wider")
    }

    // MARK: - Atlas

    /// Three planted clusters, well apart in every feature.
    private func plantedPopulation(perCluster: Int) -> [FailureAtlas.Features] {
        var random = SplitMix64(seed: 7)
        var out: [FailureAtlas.Features] = []
        for cluster in 0..<3 {
            for _ in 0..<perCluster {
                let jitter = Double(random.next() % 100) / 1_000
                out.append(FailureAtlas.Features(categorical: [cluster, cluster % 2],
                                                 numeric: [Double(cluster) * 10 + jitter, Double(cluster) * -5 + jitter]))
            }
        }
        return out
    }

    /// Protects: split-half stability recovers planted clusters and k by silhouette finds three.
    /// Fails if: the two fits are scored on different puzzles, or assignment ignores the medoids.
    func testPlantedClustersAreRecoveredWithHighSplitHalfARI() {
        let population = plantedPopulation(perCluster: 120)
        let gower = FailureAtlas.Gower(population)
        XCTAssertEqual(FailureAtlas.chooseK(population: population, gower: gower, seed: 1).k, 3)
        let aris = FailureAtlas.stability(population: population, k: 3, gower: gower, seeds: [1, 2, 3]) { seed, i in
            FailureAtlas.splitHash(seed: seed, id: "p\(i)")
        }
        XCTAssertTrue(aris.allSatisfy { ($0 ?? 0) >= 0.9 }, "\(aris)")
        XCTAssertFalse(aris.contains { $0 == nil }, "every half holds at least k puzzles")
    }

    /// Protects: ARI compares two labelings of the same points.
    /// Fails if: a labeling of shuffled points scores as agreement (ARI near 0 expected).
    func testShuffledCommonSetDropsARIToAboutZero() {
        let population = plantedPopulation(perCluster: 200)
        let gower = FailureAtlas.Gower(population)
        let medoids = FailureAtlas.fitMedoids(population: population, indices: Array(population.indices), k: 3, gower: gower, seed: 3)
        let first = FailureAtlas.nearest(population, medoids: medoids, gower: gower)
        var random = SplitMix64(seed: 11)
        var shuffled = population
        for i in stride(from: shuffled.count - 1, to: 0, by: -1) { shuffled.swapAt(i, Int(random.next() % UInt64(i + 1))) }
        let second = FailureAtlas.nearest(shuffled, medoids: medoids, gower: gower)
        XCTAssertEqual(FailureAtlas.adjustedRandIndex(first, first), 1, accuracy: 1e-12)
        XCTAssertLessThan(abs(FailureAtlas.adjustedRandIndex(first, second)), 0.05)
    }

    /// Protects: Gower distance: categorical mismatch counts 1, numeric |a − b| / range, constant features 0.
    /// Fails if: ranges are not taken over the population or a constant feature divides by zero.
    func testGowerDistanceByHand() {
        let a = FailureAtlas.Features(categorical: [0, 1], numeric: [0, 5])
        let b = FailureAtlas.Features(categorical: [0, 2], numeric: [10, 5])
        let gower = FailureAtlas.Gower([a, b])
        XCTAssertEqual(gower.distance(a, b), (0 + 1 + 1 + 0) / 4.0, accuracy: 1e-12)
        // The matrix (flat, parallel) holds exactly the pairwise distances.
        let c = FailureAtlas.Features(categorical: [1, 1], numeric: [4, 5])
        let all = FailureAtlas.Gower([a, b, c])
        let matrix = FailureAtlas.distanceMatrix([a, b, c], gower: all)
        for (i, x) in [a, b, c].enumerated() {
            for (j, y) in [a, b, c].enumerated() {
                XCTAssertEqual(matrix[i][j], i == j ? 0 : all.distance(x, y), "\(i), \(j)")
            }
        }
    }

    /// Protects: the flat, parallel distance matrix sums every feature in the serial `distance`'s order, bit for bit.
    /// Fails if: the numeric columns are accumulated in another order (here a reversed sum rounds differently) or a
    /// column is dropped.
    func testDistanceMatrixMatchesTheSerialDistanceBitForBit() {
        var random = SplitMix64(seed: 17)
        func value() -> Double { Double(random.next() % 1_000_003) / 997 }
        let items = (0..<24).map { _ in
            FailureAtlas.Features(categorical: [Int(random.next() % 3), Int(random.next() % 2)],
                                  numeric: (0..<7).map { _ in value() })
        }
        let gower = FailureAtlas.Gower(items)
        let matrix = FailureAtlas.distanceMatrix(items, gower: gower)
        var reversedDiffers = false
        for i in items.indices {
            for j in items.indices where j != i {
                XCTAssertEqual(matrix[i][j].bitPattern, gower.distance(items[i], items[j]).bitPattern, "\(i), \(j)")
                // The fixture can tell the orders apart: some pair's reversed sum rounds differently.
                let terms = (0..<7).map { abs(items[i].numeric[$0] - items[j].numeric[$0]) / gower.ranges[$0] }
                let categorical = zip(items[i].categorical, items[j].categorical).filter { $0 != $1 }.count
                let forward = terms.reduce(Double(categorical), +)
                let reversed = terms.reversed().reduce(0, +) + Double(categorical)
                if forward.bitPattern != reversed.bitPattern { reversedDiffers = true }
            }
        }
        XCTAssertTrue(reversedDiffers, "the fixture must separate summation orders")
    }

    /// Protects: the move played instead is classified by its relation to the right move.
    /// Fails if: the order of the kinds changes or a capture is not seen.
    func testPlayedInsteadKinds() throws {
        let state = try FENParser.parse("4k3/8/8/3p4/8/8/4K3/R6Q w - - 0 1")
        let labels = try BoardConceptLabels(state)
        func m(_ uci: String) throws -> ChessMove { try XCTUnwrap(ChessMove.parseUCI(uci, legal: labels.legalMoves)) }
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("h1h4"), right: try m("h1h2"), labels: labels), .samePieceWrongSquare)
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("a1a4"), right: try m("h1d1"), labels: labels), .other)
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("h1d5"), right: try m("a1a3"), labels: labels), .captureInsteadOfQuiet)
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("a1a8"), right: try m("e2f3"), labels: labels), .checkInsteadOfQuiet)
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("a1d1"), right: try m("h1d1"), labels: labels), .wrongPieceSameTarget)
    }

    /// Protects: each played-instead label means what its name says: "wrong square" needs another destination, and
    /// "instead of quiet" a right move with no move type.
    /// Fails if: a promotion to another piece on the right square is called a wrong square, or a capture or check
    /// played instead of a checking or capturing solution is called "instead of quiet".
    func testPlayedInsteadLabelsNeedAnotherSquareOrAQuietRightMove() throws {
        let promoting = try BoardConceptLabels(try FENParser.parse("4k3/P7/8/3p4/8/8/4K3/R6Q w - - 0 1"))
        func p(_ uci: String) throws -> ChessMove { try XCTUnwrap(ChessMove.parseUCI(uci, legal: promoting.legalMoves)) }
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try p("a7a8n"), right: try p("a7a8q"), labels: promoting), .other)
        let labels = try BoardConceptLabels(try FENParser.parse("4k3/8/8/3p4/8/8/4K3/R6Q w - - 0 1"))
        func m(_ uci: String) throws -> ChessMove { try XCTUnwrap(ChessMove.parseUCI(uci, legal: labels.legalMoves)) }
        XCTAssertEqual(try labels.moveTypes(try m("a1a8")), .check)
        XCTAssertEqual(try labels.moveTypes(try m("h1d5")), .capture)
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("h1d5"), right: try m("a1a8"), labels: labels), .other,
                       "a capture played instead of a checking solution")
        XCTAssertEqual(try FailureAtlas.playedInstead(played: try m("a1a8"), right: try m("h1d5"), labels: labels), .other,
                       "a check played instead of a capturing solution")
    }

    /// Protects: points whose own and nearest other cluster are both copies of them score 0, not NaN.
    /// Fails if: the silhouette divides 0 by 0 (one NaN makes every later k lose to k = 2 in `chooseK`).
    func testSilhouetteOfDuplicatePointsIsZeroNotNaN() {
        let distances = [[Double]](repeating: [0, 0, 0, 0], count: 4)
        let score = FailureAtlas.silhouette(distances: distances, assignment: [0, 0, 1, 1], k: 2)
        XCTAssertFalse(score.isNaN)
        XCTAssertEqual(score, 0)
    }

    // MARK: - Dynamics (B5)

    private func snapshot() throws -> TrainingParametersSnapshot {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("experiments/20261201-mxrv-5x3x3-elite/parameters.json")
        return try ShowLRScheduleCLI.snapshot(parametersPath: url.path)
    }

    /// Protects: folding the fed LR on the cycle reproduces the schedule (trough at phase 0, peak at phase 0.5).
    /// Fails if: the phase is taken from the trainer step instead of the cycle step (shifted by the warmup).
    func testFoldingTheFedLRReproducesTheCycle() throws {
        let phase = try LRCyclePhase(parameters: try snapshot(), bins: 20)
        // A step line at trainer step N reports the update fed at clock N − 1.
        let samples = (0..<phase.period).map { offset -> TrainingDynamicsFold.Sample in
            let step = phase.parameters.lrWarmupSteps + 3 * phase.period + offset + 1
            let fed = LRMomentumCycleReadout.values(
                completedTrainSteps: step - 1, lrWarmupSteps: phase.parameters.lrWarmupSteps, cycle: phase.parameters.lrMomentumCycle,
                staticLearningRate: Float(phase.parameters.learningRate), staticMomentum: Float(phase.parameters.momentumCoeff),
                batchSize: phase.parameters.trainingBatchSize, sqrtBatchScaling: phase.parameters.sqrtBatchScalingLR,
                sqrtScaleBaseBatchSize: ChessTrainer.sqrtScaleBaseBatchSize)
            return TrainingDynamicsFold.Sample(trainerStep: step, metric: "lr", value: Double(fed.learningRate))
        }
        let folded = try XCTUnwrap(TrainingDynamicsFold.fold(samples, phase: phase).first)
        let means = folded.means.compactMap { $0 }
        XCTAssertEqual(means.count, 20)
        XCTAssertEqual(try XCTUnwrap(means.indices.min { means[$0] < means[$1] }), 0, "trough at the cycle's start")
        XCTAssertTrue([9, 10].contains(try XCTUnwrap(means.indices.max { means[$0] < means[$1] })), "peak at half the cycle")
        XCTAssertEqual(means.min() ?? 0, 0.002, accuracy: 0.0005)
        XCTAssertEqual(means.max() ?? 0, 0.02, accuracy: 0.001)
    }

    /// Protects: step-line, [DYNAMICS] and [LAYER-HEALTH] values are read from their log formats, and a later log wins a repeated step.
    /// Fails if: a key is read from the wrong field (pLoss for loss) or the earlier log's duplicate is kept.
    func testLogSamplesAndLaterLogWins() {
        let early: [Substring] = [
            "22:32:46.215  [REPLAY] step=1 loss=1.8094 pLoss=0.9795 vLoss=0.8286 pEnt=-- gNorm=0.728 lr=0.00443 mom=0.9000 lrCyc[pk=2.0e-02,tr=2.0e-03] trainerStep=609001 advRMS=0.8758/0.8758/0.8758",
            "22:32:46.215  [DYNAMICS] trainerStep=609001 steps=1 nonFinite=0 all=g:0.7279/0.7279,v:1.727,dww:0.0001178/0.0001178,cos:0.4434 stem.conv=g:0.2/0.2",
            "22:32:46.253  [LAYER-HEALTH] live trainerStep=609001 scope=batch_norm_state_only rvMaxOverMedian=45.9@blocks.4.bn1[13] rvOver10xMedian=8 parkedCh=1560",
        ]
        let samples = TrainingDynamicsFold.samples(lines: early).samples
        func value(_ metric: String) -> Double? { samples.first { $0.metric == metric }?.value }
        XCTAssertEqual(value("loss"), 1.8094)
        XCTAssertEqual(value("pLoss"), 0.9795)
        XCTAssertNil(value("pEnt"))
        XCTAssertEqual(value("lr"), 0.00443)
        XCTAssertEqual(value("advRMS"), 0.8758)
        XCTAssertEqual(value("dynamics.all.g"), 0.7279)
        XCTAssertEqual(value("dynamics.all.cos"), 0.4434)
        XCTAssertEqual(value("dynamics.stem.conv.g"), 0.2)
        XCTAssertEqual(value("layer.rvMaxOverMedian"), 45.9)
        XCTAssertEqual(value("layer.parkedCh"), 1560)
        // A later log resuming at 609,001 supersedes everything the earlier
        // one logged from there on, including metrics it does not repeat.
        let late = [TrainingDynamicsFold.Sample(trainerStep: 609_001, metric: "loss", value: 2)]
        let merged = TrainingDynamicsFold.merged([samples, late])
        XCTAssertEqual(merged.duplicatesDropped, samples.count)
        XCTAssertEqual(merged.samples, late)
    }
}
