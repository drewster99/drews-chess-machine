//
//  EngramSnapshotAnalyzer.swift
//  DrewsChessMachine
//
//  The snapshot half of the Engram telemetry (`--analyze-engram`; Engram plan,
//  "Telemetry: live lines and a snapshot analyzer"): one model file in, one
//  report out. It reads checkpoints a run already wrote and costs training
//  nothing. The arithmetic is `EngramSnapshotAnalysis.swift`; this file
//  gathers the inputs (the file's tables and projections, a position sample,
//  the gate taps of an inference network, the test sets) and renders the
//  report as text and JSON. `EngramAnalyzerCLI` is the command around it.
//

import Foundation

// MARK: - Positions

/// The positions the collision picture and the gate statistics read.
///
/// Two sources:
/// - the bundled test sets (`LichessProbeData.modelFileTestSets`, both sets
///   in order; the default): fixed, so every file and every run is read on
///   the same positions, but only as many as the sets hold (4,635), and
///   puzzle positions, not a training distribution;
/// - a corpus (`--corpus`): the sealed shards in order, one position per
///   game at a ply drawn from the named stream
///   `DCMStream.engramAnalyzerPositionSample` under the fixed master seed
///   `positionSampleSeed` (`DCMRandomStreams`, derivation
///   `DCMRandomStreams.derivationVersion`), until the requested count —
///   positions of the kind corpus replay trains on, the same ones on every
///   call, drawn from the corpus's first games, and reproducible from the
///   stream name and seed the report records.
///
/// Positions are kept as game states (with history) and encoded per file,
/// so files of different input encodings read the same positions.
struct EngramAnalysisPositions: Sendable {
    /// Fixed master seed of the corpus sample, so every call reads the same
    /// positions. The ply draws come from its `sampleStream`.
    static let positionSampleSeed: UInt64 = 0x454E_4752_414D_4131  // "ENGRAMA1"
    static let sampleStream = DCMStream.engramAnalyzerPositionSample

    enum Source: Sendable, Equatable {
        case testSets(ids: [String])
        case corpus(id: String, path: String)
    }

    struct Position: Sendable {
        let state: GameState
        let history: [GameState]
        /// The move the game played from this position (a corpus sample);
        /// nil for a test-set position, which has no game behind it.
        let nextMove: ChessMove?
    }

    let source: Source
    let requested: Int
    let positions: [Position]
    /// The master seed a corpus sample was drawn under (what its recipe
    /// records); the fixed seed unless a recorded recipe named another.
    var sampleSeed: UInt64 = Self.positionSampleSeed

    var count: Int { positions.count }

    /// Why fewer positions than requested, or nil.
    var shortfallNote: String? {
        guard positions.count < requested else { return nil }
        switch source {
        case .testSets:
            return "\(positions.count) of \(requested) requested: the bundled test sets hold \(positions.count)"
        case .corpus:
            return "\(positions.count) of \(requested) requested: the corpus's sealed shards hold no more games"
        }
    }

    static func testSets(_ sets: [ProbeTestSet], requested: Int) -> EngramAnalysisPositions {
        let probes = sets.flatMap(\.probes).prefix(requested)
        return EngramAnalysisPositions(
            source: .testSets(ids: sets.map(\.id)), requested: requested,
            positions: probes.map { Position(state: $0.state, history: [], nextMove: nil) })
    }

    /// Long synchronous work (reads and replays games): call off the
    /// cooperative pool.
    static func corpus(directory: URL, requested: Int) throws -> EngramAnalysisPositions {
        try corpus(directory: directory, requested: requested, sampleSeed: positionSampleSeed)
    }

    /// `corpus(directory:requested:)` under another master seed: what a
    /// recorded reference recipe names (`AblationRunFolder.ReferenceRecipe`),
    /// so a sample drawn by an earlier build is rebuilt from what it
    /// recorded, not from this build's constant.
    static func corpus(directory: URL, requested: Int, sampleSeed: UInt64) throws -> EngramAnalysisPositions {
        let corpus = try GameCorpus.openReadOnly(directory: directory)
        var random = DCMRandomStreams(masterSeed: sampleSeed).generator(sampleStream)
        // No reservation from `requested`: it is the caller's ceiling, not a
        // size (`--positions` may far exceed the corpus), so the array grows
        // with what the shards actually hold.
        var positions: [Position] = []
        shards: for url in corpus.sealedShardURLs {
            let shard = try GameCorpusShardIO.readSealed(at: url)
            for game in shard.games where !game.moves.isEmpty {
                guard positions.count < requested else { break shards }
                let ply = random.nextBounded(game.moves.count)
                let start = try game.startFEN.map { try FENParser.parse($0) } ?? .starting
                let engine = ChessGameEngine(state: start, adjudication: .serverAuthoritative)
                for move in game.moves.prefix(ply) {
                    try engine.applyMoveAndAdvance(move)
                }
                positions.append(Position(state: engine.state, history: engine.recentStates, nextMove: game.moves[ply]))
            }
        }
        return EngramAnalysisPositions(
            source: .corpus(id: corpus.corpusID, path: directory.path), requested: requested, positions: positions,
            sampleSeed: sampleSeed)
    }

    /// Positions `range` as `[range.count, planeCount, 8, 8]` input planes —
    /// one analysis batch; the analyzer encodes and consumes one batch at a
    /// time rather than holding the whole sample's planes (1 GiB at 20,000
    /// positions of 210 planes).
    func encoded(_ range: Range<Int>, _ encoding: InputEncoding) -> [Float] {
        var planes: [Float] = []
        planes.reserveCapacity(range.count * BoardEncoder.tensorLength(for: encoding))
        for position in positions[range] {
            planes += BoardEncoder.encode(position.state, history: position.history, encoding: encoding)
        }
        return planes
    }

    var jsonObject: [String: Any] {
        var object: [String: Any] = ["requested": requested, "used": count, "note": json(shortfallNote)]
        switch source {
        case .testSets(let ids):
            object["source"] = "test_sets"
            object["test_sets"] = ids
        case .corpus(let id, let path):
            object["source"] = "corpus"
            object["corpus_id"] = id
            object["corpus_path"] = path
            object["sample_seed"] = String(sampleSeed)
            object["sample_stream"] = Self.sampleStream.name
            object["rng_stream_derivation"] = DCMRandomStreams.derivationVersion
            object["positions_per_game"] = 1
        }
        return object
    }

    var description: String {
        switch source {
        case .testSets(let ids): return "\(count) test-set positions (\(ids.joined(separator: ", ")))"
        case .corpus(let id, _): return "\(count) corpus positions (\(id), one per game, seeded)"
        }
    }
}

// MARK: - Report

/// One model file's analysis.
struct EngramFileReport: Sendable {
    struct Head: Sendable {
        /// The branch-global head index (its table's `h`).
        let head: Int
        /// The feature set whose keys this head's table is read by.
        let featureSet: EngramBranchFeatureSet
        /// Where this table's initial values come from (drift is measured
        /// only when they were drawn under a known seed).
        let initialOrigin: EngramTableInitialOrigin
        let table: EngramTableAnalysis
        let collisions: EngramCollisionPicture
    }

    struct Branch: Sendable {
        let branch: EngramBranch
        let heads: [Head]
        let value: EngramSpectrum
        /// nil for gate `none` (no key projection).
        let key: EngramSpectrum?
        /// nil for gate `none` (α = 1 everywhere).
        let gate: EngramGateStatistics?
    }

    /// One branch switched off: the test sets with its value projection zero.
    struct Ablation: Sendable {
        let branch: String
        let memoryOff: ModelTestSetResultsField
    }

    let path: String
    let modelID: String
    let trainingStep: Int?
    let initialValues: EngramInitialValues
    let positions: EngramAnalysisPositions
    let branches: [Branch]
    let normal: ModelTestSetResultsField
    let ablations: [Ablation]
}

// MARK: - Analyzer

enum EngramSnapshotAnalyzer {
    /// Rows listed per head as most changed and most shared.
    static let topRows = 20
    /// Patterns listed per listed row.
    static let patternsPerRow = 5
    /// Positions per gate-tap forward pass.
    static let gateBatchPositions = 512

    enum AnalyzerError: Error, CustomStringConvertible {
        case notEngram(path: String)
        case tooFewTensors(path: String, have: Int, need: Int)
        case tensorNotInPlan(String)
        case missingGateTap(String)

        var description: String {
            switch self {
            case .notEngram(let path):
                return "\(path) is not an Engram model (its architecture has no Engram branch); "
                    + "--analyze-engram reads only Engram models"
            case .tooFewTensors(let path, let have, let need):
                return "\(path) holds \(have) tensors; its architecture's plan needs \(need)"
            case .tensorNotInPlan(let name):
                return "tensor \(name) is not in the weight plan"
            case .missingGateTap(let name):
                return "the analysis network returned no gate tap \(name)"
            }
        }
    }

    /// CPU work (table passes, init draws, hashing, sorting, Jacobi) runs
    /// here, never on the cooperative pool.
    private static let workQueue = DispatchQueue(label: "EngramSnapshotAnalyzer.work", qos: .userInitiated)

    private static func onWorkQueue<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            workQueue.async { continuation.resume(with: Result { try work() }) }
        }
    }

    /// Analyzes one decoded model file (`CheckpointManager.loadModelFile`).
    /// `testSets` are scored normally and with each branch's memory off.
    static func analyze(file: ModelCheckpointFile, path: String, positions: EngramAnalysisPositions,
                        testSets: [ProbeTestSet]) async throws -> EngramFileReport {
        let arch = file.architecture
        guard let engram = arch.engram else { throw AnalyzerError.notEngram(path: path) }
        let plan = arch.weightTensorPlan()
        guard file.weights.count >= plan.count else {
            throw AnalyzerError.tooFewTensors(path: path, have: file.weights.count, need: plan.count)
        }
        let weights = Array(file.weights.prefix(plan.count))
        let indexByName = Dictionary(uniqueKeysWithValues: plan.enumerated().map { ($1.name, $0) })
        @Sendable func index(_ name: String) throws -> Int {
            guard let index = indexByName[name] else { throw AnalyzerError.tensorNotInPlan(name) }
            return index
        }
        let initialValues = EngramInitialValues.resolve(file.safetensorsProvenance)
        let sample = try await readSample(arch: arch, configuration: engram, weights: weights, positions: positions)

        // Tables, projections and the collision picture (CPU).
        let staticParts: [(heads: [EngramFileReport.Head], value: EngramSpectrum, key: EngramSpectrum?)] =
            try await onWorkQueue {
                try engram.branches.enumerated().map { branchIndex, branch in
                    let firstHead = sample.branchFirstHeads[branchIndex]
                    let branchHeads = branch.heads
                    let locations = branch.headLocations
                    let heads = try branchHeads.enumerated().map { head, spec -> EngramFileReport.Head in
                        let featureSet = branch.featureSets[locations[head].featureSet].featureSet
                        guard let keys = sample.keys[featureSet] else {
                            preconditionFailure("the sample holds the keys of every feature set the indexer reads")
                        }
                        let tableIndex = try index(branch.tableTensorName(head: head))
                        let origin = initialValues.origin(ofTable: branch.tableTensorName(head: head), storage: branch.storage)
                            .judged(storage: branch.storage, fileComputeDataType: arch.computeDataType)
                        let initial: [Float]?
                        switch origin {
                        case .drawn(let initSeed, let drawnUnder):
                            initial = try EngramInitialValues.tableValues(
                                initSeed: initSeed, spec: plan[tableIndex], branch: branch,
                                modelComputeDataType: drawnUnder ?? arch.computeDataType)
                        case .unrecorded:
                            initial = nil
                        }
                        let table = EngramTableAnalysis.analyze(
                            values: weights[tableIndex], rows: spec.rows, width: spec.width, initial: initial,
                            topRows: topRows)
                        let plane = firstHead + head
                        var headRows = [Int32](repeating: 0, count: sample.positions * EngramIndexer.squareCount)
                        for position in 0..<sample.positions {
                            let source = (position * sample.totalHeads + plane) * EngramIndexer.squareCount
                            for square in 0..<EngramIndexer.squareCount {
                                headRows[position * EngramIndexer.squareCount + square] = sample.rows[source + square]
                            }
                        }
                        let collisions = EngramCollisionPicture.build(
                            rows: headRows, keys: keys, topRows: topRows, patternsPerRow: patternsPerRow,
                            rowsOfInterest: table.drift?.mostChanged.map(\.row) ?? [])
                        return EngramFileReport.Head(head: head, featureSet: featureSet, initialOrigin: origin,
                                                     table: table, collisions: collisions)
                    }
                    let joinedWidth = branchHeads.reduce(0) { $0 + $1.width }
                    let channels = plan[try index(branch.valueTensorName)].shape[0]
                    let value = try EngramSpectrum(rows: channels, columns: joinedWidth,
                                                   values: weights[try index(branch.valueTensorName)])
                    let key = branch.gate.hasKeyProjection
                        ? try EngramSpectrum(rows: channels, columns: joinedWidth,
                                             values: weights[try index(branch.keyTensorName)])
                        : nil
                    return (heads, value, key)
                }
            }

        let gates = try await onWorkQueue {
            try engram.branches.map { branch -> EngramGateStatistics? in
                guard branch.gate.hasKeyProjection else { return nil }
                // An empty sample runs no gate taps (there is nothing to
                // evaluate): its statistics are the empty ones, every
                // measure null. A non-empty sample without the tap is a bug.
                let values: [Float]
                if let tapped = sample.gateValues[Self.gateTapName(branch)] {
                    values = tapped
                } else if sample.positions == 0 {
                    values = []
                } else {
                    throw AnalyzerError.missingGateTap(Self.gateTapName(branch))
                }
                return EngramGateStatistics.build(gates: values, squareCodes: sample.squareCodes, phases: sample.phases)
            }
        }

        let evaluator = ModelTestSetEvaluator(testSets: testSets)
        let normal = await evaluator.evaluate(weights: weights, architecture: arch)
        var ablations: [EngramFileReport.Ablation] = []
        for branch in engram.branches {
            var off = weights
            let valueIndex = try index(branch.valueTensorName)
            off[valueIndex] = [Float](repeating: 0, count: off[valueIndex].count)
            ablations.append(.init(branch: branch.name, memoryOff: await evaluator.evaluate(weights: off, architecture: arch)))
        }

        return EngramFileReport(
            path: path, modelID: file.modelID, trainingStep: file.metadata.trainingStep, initialValues: initialValues,
            positions: positions,
            branches: engram.branches.enumerated().map { index, branch in
                EngramFileReport.Branch(branch: branch, heads: staticParts[index].heads, value: staticParts[index].value,
                                        key: staticParts[index].key, gate: gates[index])
            },
            normal: normal, ablations: ablations)
    }

    /// Everything the analysis keeps of the position sample: per lookup its
    /// row in every head and its key, per position its square codes and
    /// material bucket, and per gated branch its α values. Never the planes.
    private struct Sample: Sendable {
        let positions: Int
        let totalHeads: Int
        /// Each branch's first index plane (`EngramIndexer.Branch.firstHead`).
        let branchFirstHeads: [Int]
        /// `[positions, totalHeads, 64]` (the indexer's layout).
        var rows: [Int32] = []
        /// Per feature set the indexer reads (`EngramIndexer.keySources`):
        /// `[positions, 64]` keys.
        var keys: [EngramBranchFeatureSet: [UInt64]] = [:]
        /// `[positions, 64]`, encoder square order (`EngramGateStatistics.positionContext`).
        var squareCodes: [UInt8] = []
        var phases: [Int] = []
        /// `<branch>_gate` tap → `[positions, 64]` α.
        var gateValues: [String: [Float]] = [:]
    }

    /// One batch's share of `Sample`, with the batch's planes for the gate
    /// taps (dropped after them).
    private struct Batch: Sendable {
        let planes: [Float]
        let rows: [Int32]
        let keys: [EngramBranchFeatureSet: [UInt64]]
        let squareCodes: [UInt8]
        let phases: [Int]
    }

    static func gateTapName(_ branch: EngramBranch) -> String { "\(branch.name)_gate" }

    /// Reads the sample in batches of `gateBatchPositions`: each batch is
    /// encoded, indexed and summarized on the work queue, run through the
    /// gate taps of an inference network loaded with the file's weights
    /// (gated branches only), and then only its indices, keys, square codes,
    /// phases and α values are kept — so at most one batch's planes are
    /// alive at a time.
    private static func readSample(arch: NetworkArchitecture, configuration engram: EngramConfiguration,
                                   weights: [[Float]], positions: EngramAnalysisPositions) async throws -> Sample {
        let indexer = try await onWorkQueue {
            try EngramIndexer(inputEncoding: arch.inputEncoding, configuration: engram)
        }
        var sample = Sample(positions: positions.count, totalHeads: indexer.totalHeads,
                            branchFirstHeads: indexer.branches.map(\.firstHead))
        // Every feature set's key list exists, empty for an empty sample.
        for featureSet in indexer.keySources { sample.keys[featureSet] = [] }
        let gated = engram.branches.filter { $0.gate.hasKeyProjection }.map(gateTapName)
        var network: ChessNetwork?
        if !gated.isEmpty, positions.count > 0 {
            let built = try await onWorkQueue {
                try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad, analysisTaps: true)
            }
            built.commandQueue.label = "EngramSnapshotAnalyzer.gate"
            try await built.loadWeights(weights)
            network = built
        }
        var start = 0
        while start < positions.count {
            let range = start..<min(start + gateBatchPositions, positions.count)
            let batch = try await onWorkQueue { () throws -> Batch in
                let planes = positions.encoded(range, arch.inputEncoding)
                var rows = [Int32](repeating: 0, count: try indexer.outputCount(positions: range.count))
                var keys: [EngramBranchFeatureSet: [UInt64]] = [:]
                for featureSet in indexer.keySources {
                    keys[featureSet] = []
                    keys[featureSet]?.reserveCapacity(range.count * EngramIndexer.squareCount)
                }
                var squareCodes: [UInt8] = []
                squareCodes.reserveCapacity(range.count * EngramIndexer.squareCount)
                var phases: [Int] = []
                phases.reserveCapacity(range.count)
                let stride = try indexer.inputCount(positions: 1)
                try planes.withUnsafeBufferPointer { input in
                    try rows.withUnsafeMutableBufferPointer { output in
                        try indexer.computeIndices(positions: range.count, planes: input, into: output)
                    }
                    for position in 0..<range.count {
                        let one = UnsafeBufferPointer(rebasing: input[(position * stride)..<((position + 1) * stride)])
                        for featureSet in indexer.keySources {
                            keys[featureSet, default: []] += try indexer.squareKeys(ofPosition: one, featureSet: featureSet)
                        }
                        let context = EngramGateStatistics.positionContext(planes: one)
                        squareCodes += context.squareCodes
                        phases.append(context.phase)
                    }
                }
                return Batch(planes: planes, rows: rows, keys: keys, squareCodes: squareCodes, phases: phases)
            }
            if let network {
                let taps = try await network.evaluateAnalysisTaps(
                    boards: batch.planes, count: range.count, tapNames: Set(gated))
                for name in gated {
                    guard let tap = taps.first(where: { $0.name == name }) else { throw AnalyzerError.missingGateTap(name) }
                    sample.gateValues[name, default: []] += tap.values
                }
            }
            sample.rows += batch.rows
            for (featureSet, keys) in batch.keys {
                sample.keys[featureSet, default: []] += keys
            }
            sample.squareCodes += batch.squareCodes
            sample.phases += batch.phases
            start = range.upperBound
        }
        return sample
    }
}

// MARK: - Rendering

extension EngramFileReport {

    /// The JSON object of this file (`EngramAnalyzerCLI` documents the schema).
    var jsonObject: [String: Any] {
        var object: [String: Any] = [
            "path": path, "model_id": modelID, "training_step": json(trainingStep),
            "positions": positions.jsonObject,
        ]
        switch initialValues {
        case .rebuildable(let seed, let drawnUnder):
            object["initial_values"] = ["recorded": true, "source": "lineage_init_seed", "init_seed": String(seed),
                                        "scheme": WeightInitScheme.current,
                                        "drawn_under_compute_dtype": json(drawnUnder?.rawValue)]
        case .graft(let grafted):
            // Per table: each head's `initial_values` says whether it was
            // rebuilt.
            object["initial_values"] = ["recorded": "per_table", "source": "graft", "graft_model_id": grafted.graftModelID,
                                        "source_model_id": grafted.sourceModelID,
                                        "init_seed": json(grafted.initSeed.map(String.init)),
                                        "scheme": json(grafted.initRuleVersion)]
        case .unrecorded(let reason):
            object["initial_values"] = ["recorded": false, "reason": reason]
        }
        object["branches"] = branches.map { branch -> [String: Any] in
            [
                "name": branch.branch.name,
                "insertion": EngramLog.insertionToken(branch.branch.insertion),
                "gate_style": branch.branch.gate.rawValue,
                "heads": branch.heads.map(\.jsonObject),
                "value_projection": branch.value.jsonObject,
                "key_projection": branch.key.map { $0.jsonObject as Any } ?? NSNull(),
                "gate": branch.gate.map { $0.jsonObject as Any } ?? NSNull(),
            ]
        }
        object["test_sets"] = ["normal": Self.resultsObject(normal),
                               "memory_off": ablations.map { ablation -> [String: Any] in
                                   ["branch": ablation.branch, "results": Self.resultsObject(ablation.memoryOff),
                                    "delta": Self.deltas(normal: normal, off: ablation.memoryOff)]
                               }]
        return object
    }

    private static func resultsObject(_ field: ModelTestSetResultsField) -> Any {
        switch field {
        case .failed(let reason):
            return ["failed": reason]
        case .evaluated(let results):
            return results.sets.map { set -> [String: Any] in
                ["id": set.id, "positions": set.positions, "pelo": json(estimate(set.pElo)), "pelo_text": set.pElo.logText,
                 "nll": set.nll, "top1": set.top1Fraction, "top5": set.top5Fraction]
            }
        }
    }

    static func estimate(_ pElo: ModelTestSetResults.PuzzleElo) -> Double? {
        if case .estimate(let value) = pElo { return value }
        return nil
    }

    /// Per set, memory off − normal (a negative pElo, a positive NLL: what
    /// the memory was worth). pElo only between two estimates.
    static func deltas(normal: ModelTestSetResultsField, off: ModelTestSetResultsField) -> [[String: Any]] {
        guard case .evaluated(let a) = normal, case .evaluated(let b) = off else { return [] }
        return a.sets.compactMap { set -> [String: Any]? in
            guard let other = b.sets.first(where: { $0.id == set.id }) else { return nil }
            let pElo: Double? = estimate(set.pElo).flatMap { x in estimate(other.pElo).map { $0 - x } }
            return ["id": set.id, "pelo": json(pElo), "nll": other.nll - set.nll,
                    "top1": other.top1Fraction - set.top1Fraction, "top5": other.top5Fraction - set.top5Fraction]
        }
    }

    private static func f(_ value: Double?, _ format: String = "%.4g") -> String {
        value.map { String(format: format, $0) } ?? "--"
    }

    private static func pct(_ count: Int, _ total: Int) -> String {
        total > 0 ? String(format: "%.2f%%", 100 * Double(count) / Double(total)) : "--"
    }

    /// The human-readable report.
    var textLines: [String] {
        var lines: [String] = []
        lines.append("== \(path)")
        lines.append("   model \(modelID)  trainer step \(trainingStep.map(String.init) ?? "--")  positions: \(positions.description)"
            + (positions.shortfallNote.map { " (\($0))" } ?? ""))
        switch initialValues {
        case .rebuildable(let seed, let drawnUnder):
            lines.append("   initial values: rebuilt from init seed \(seed) (\(WeightInitScheme.current))"
                + (drawnUnder.map { ", drawn under \($0.rawValue)" } ?? ""))
        case .graft(let grafted):
            lines.append("   initial values: grafted lineage (graft \(grafted.graftModelID) from \(grafted.sourceModelID), "
                + "init seed \(grafted.initSeed.map(String.init) ?? "unrecorded")): tables the graft drew are rebuilt, "
                + "per table below")
        case .unrecorded(let reason): lines.append("   initial values unrecorded: \(reason); drift not measured")
        }
        for branch in branches {
            lines += Self.branchLines(branch)
        }
        lines += ablationLines
        return lines
    }

    private static func headRow(_ head: Head) -> String {
        let t = head.table
        let n = t.norms
        let c = head.collisions
        let drift = t.drift
        let cells: [(String, Int)] = [
            (String(head.head), 4),
            ("\(t.rows) x \(t.width)", 16),
            ("\(f(n.mean)) / \(f(n.p50)) / \(f(n.p90)) / \(f(n.p99)) / \(f(n.max))", 40),
            (drift.map { pct($0.neverMovedRows, t.rows) } ?? "--", 12),
            (drift.map { pct($0.movedNormRows, t.rows) } ?? "--", 10),
            (drift.map { "\(f($0.distance.p50)) / \(f($0.distance.max))" } ?? "--", 19),
            (String(c.rowsTouched), 12),
            (String(c.distinctPatterns), 9),
            (String(c.collidingRows), 15),
            (pct(c.lookupsInCollidingRows, c.lookups), 0),
        ]
        return "     " + cells.map { $0.0.padding(toLength: max($0.1, $0.0.count), withPad: " ", startingAt: 0) }
            .joined(separator: " ")
    }

    private static func branchLines(_ branch: Branch) -> [String] {
        var lines: [String] = []
        let b = branch.branch
        lines.append("   branch \(b.name)  \(EngramLog.insertionToken(b.insertion))  gate \(b.gate.rawValue)  "
            + "feature sets \(b.featureSets.map(\.featureSet.rawValue).joined(separator: "+"))  "
            + "heads \(NetworkArchitecture.engramBranchHeadsDescription(b))")
        lines.append("     head rows x width       norm mean / p50 / p90 / p99 / max        never moved  moved>1%   "
            + "drift p50 / max     sample rows  patterns  colliding rows  lookups in colliding rows")
        lines += branch.heads.map(headRow)
        for head in branch.heads {
            switch head.initialOrigin {
            case .drawn(let seed, let drawnUnder):
                lines.append("     head \(head.head) initial values: rebuilt from init seed \(seed)"
                    + (drawnUnder.map { " (drawn under \($0.rawValue))" } ?? ""))
            case .unrecorded(let reason):
                lines.append("     head \(head.head) initial values unrecorded: \(reason); drift not measured")
            }
        }
        let shown = 3
        for head in branch.heads {
            if let drift = head.table.drift {
                for (changed, patterns) in zip(drift.mostChanged.prefix(shown), head.collisions.requested) {
                    lines.append("     head \(head.head) most changed: row \(changed.row) drift \(f(changed.drift)) "
                        + "norm \(f(changed.initialNorm))->\(f(changed.norm)); "
                        + patternsText(patterns, featureSet: head.featureSet))
                }
            }
            for row in head.collisions.mostShared.prefix(shown) {
                lines.append("     head \(head.head) most shared: row \(row.row); \(patternsText(row, featureSet: head.featureSet))")
            }
        }
        let spectra: [(String, EngramSpectrum)] = [("value", branch.value)] + (branch.key.map { [("key", $0)] } ?? [])
        for (label, spectrum) in spectra {
            let rank = String(format: "%.2f", spectrum.entropyEffectiveRank)
            lines.append("     \(label) projection \(spectrum.rows)x\(spectrum.columns): sigma max \(f(spectrum.singularValues.first)), "
                + "effective rank \(rank) (entropy), \(spectrum.rankAboveOnePercent) above 1% of max")
        }
        guard let gate = branch.gate else {
            lines.append("     gate none: alpha = 1 everywhere")
            return lines
        }
        let o = gate.overall
        let below = f(gate.fractionBelow, "%.4f")
        let above = f(gate.fractionAbove, "%.4f")
        lines.append("     gate alpha: mean \(f(o.mean)) p10 \(f(o.p10)) p50 \(f(o.p50)) p90 \(f(o.p90)) <0.05 \(below) >0.95 \(above)")
        let content = gate.byContent.filter { $0.distribution.count > 0 }.map { group -> String in
            "\(group.label) \(f(group.distribution.mean, "%.3f"))"
        }
        lines.append("       by centre: " + content.joined(separator: "  "))
        let phases = gate.byPhase.filter { $0.distribution.count > 0 }.map { group -> String in
            "\(group.label) \(f(group.distribution.mean, "%.3f")) (n=\(group.distribution.count / 64))"
        }
        lines.append("       by phase:  " + phases.joined(separator: "  "))
        return lines
    }

    private var ablationLines: [String] {
        var lines = ["   test sets, memory off (value projection zero) vs normal; delta = off - normal"]
        guard case .evaluated(let results) = normal else {
            if case .failed(let reason) = normal { lines.append("     normal evaluation failed: \(reason)") }
            return lines
        }
        for ablation in ablations {
            guard case .evaluated(let off) = ablation.memoryOff else {
                if case .failed(let reason) = ablation.memoryOff {
                    lines.append("     \(ablation.branch) off: evaluation failed: \(reason)")
                }
                continue
            }
            for set in results.sets {
                guard let other = off.sets.first(where: { $0.id == set.id }) else { continue }
                lines.append(Self.ablationLine(branch: ablation.branch, normal: set, off: other))
            }
        }
        return lines
    }

    private static func ablationLine(branch: String, normal set: ModelTestSetResults.SetResult,
                                     off other: ModelTestSetResults.SetResult) -> String {
        let dElo: Double? = estimate(set.pElo).flatMap { x in estimate(other.pElo).map { $0 - x } }
        let eloText = dElo.map { String(format: "%+.1f", $0) } ?? "--"
        let nll = String(format: "%.4f->%.4f (%+.4f)", set.nll, other.nll, other.nll - set.nll)
        let top1 = String(format: "%+.2f%%", 100 * (other.top1Fraction - set.top1Fraction))
        let top5 = String(format: "%+.2f%%", 100 * (other.top5Fraction - set.top5Fraction))
        return "     \(branch) off  \(set.id.padding(toLength: 14, withPad: " ", startingAt: 0)) "
            + "pElo \(set.pElo.logText)->\(other.pElo.logText) (\(eloText))  NLL \(nll)  top1 \(top1)  top5 \(top5)"
    }

    private static func patternsText(_ row: EngramCollisionPicture.RowPatterns,
                                     featureSet: EngramBranchFeatureSet) -> String {
        guard row.lookups > 0 else { return "not reached by the sample" }
        return "\(row.lookups) lookups, \(row.distinctPatterns) patterns: "
            + row.topPatterns.map { "\($0.text(featureSet: featureSet).text) x\($0.count)" }.joined(separator: ", ")
    }

    /// One trend row per branch: the numbers that move over a run.
    var trendRows: [[String]] {
        branches.map { branch in
            let heads = branch.heads.map(\.table)
            let moved = heads.compactMap(\.drift).reduce(0) { $0 + $1.movedNormRows }
            let rows = heads.reduce(0) { $0 + $1.rows }
            let largestDelta: (Double?, Double?) = {
                guard case .evaluated(let a) = normal,
                      let ablation = ablations.first(where: { $0.branch == branch.branch.name }),
                      case .evaluated(let b) = ablation.memoryOff, let set = a.largestSet,
                      let other = b.sets.first(where: { $0.id == set.id }) else { return (nil, nil) }
                return (Self.estimate(set.pElo).flatMap { x in Self.estimate(other.pElo).map { $0 - x } }, other.nll - set.nll)
            }()
            return [
                (path as NSString).lastPathComponent,
                trainingStep.map(String.init) ?? "--",
                branch.branch.name,
                branch.heads.first?.table.norms.p50.map { String(format: "%.4g", $0) } ?? "--",
                heads.allSatisfy { $0.drift != nil } ? String(format: "%.2f%%", 100 * Double(moved) / Double(max(rows, 1))) : "--",
                String(format: "%.2f", branch.value.entropyEffectiveRank),
                branch.gate?.overall.mean.map { String(format: "%.4f", $0) } ?? "none",
                largestDelta.0.map { String(format: "%+.1f", $0) } ?? "--",
                largestDelta.1.map { String(format: "%+.4f", $0) } ?? "--",
            ]
        }
    }

    static let trendHeader = ["file", "step", "branch", "h0 norm p50", "moved>1%", "V erank", "gate mean",
                              "off dpElo", "off dNLL"]
}

extension EngramFileReport.Head {
    var jsonObject: [String: Any] {
        let t = table
        var object: [String: Any] = ["head": head, "feature_set": featureSet.rawValue, "rows": t.rows, "width": t.width,
                                     "row_norm": t.norms.jsonObject]
        switch initialOrigin {
        case .drawn(let seed, let drawnUnder):
            object["initial_values"] = ["recorded": true, "init_seed": String(seed),
                                        "drawn_under_compute_dtype": json(drawnUnder?.rawValue)]
        case .unrecorded(let reason):
            object["initial_values"] = ["recorded": false, "reason": reason]
        }
        if let drift = t.drift {
            object["drift"] = [
                "never_moved_rows": drift.neverMovedRows,
                "never_moved_fraction": Double(drift.neverMovedRows) / Double(t.rows),
                "moved_norm_over_1pct_rows": drift.movedNormRows,
                "moved_norm_over_1pct_fraction": Double(drift.movedNormRows) / Double(t.rows),
                "distance": drift.distance.jsonObject,
                "moved_rows_distance": drift.movedRowsDistance.jsonObject,
                "most_changed": zip(drift.mostChanged, collisions.requested).map { changed, patterns -> [String: Any] in
                    ["row": changed.row, "drift": changed.drift, "initial_norm": changed.initialNorm, "norm": changed.norm,
                     "sample": Self.rowObject(patterns, featureSet: featureSet)]
                },
            ] as [String: Any]
        } else {
            object["drift"] = NSNull()
        }
        object["collisions"] = [
            "lookups": collisions.lookups, "rows_touched": collisions.rowsTouched,
            "distinct_patterns": collisions.distinctPatterns, "colliding_rows": collisions.collidingRows,
            "lookups_in_colliding_rows": collisions.lookupsInCollidingRows,
            "most_shared": collisions.mostShared.map { Self.rowObject($0, featureSet: featureSet) },
        ] as [String: Any]
        return object
    }

    static func rowObject(_ row: EngramCollisionPicture.RowPatterns,
                          featureSet: EngramBranchFeatureSet) -> [String: Any] {
        ["row": row.row, "lookups": row.lookups, "distinct_patterns": row.distinctPatterns,
         "top_patterns": row.topPatterns.map {
             let text = $0.text(featureSet: featureSet)
             return ["key": String($0.key), "centre": text.centre, "window": text.window, "count": $0.count] as [String: Any]
         }]
    }
}
