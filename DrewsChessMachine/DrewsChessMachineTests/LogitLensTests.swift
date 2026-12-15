import os
import XCTest
@testable import DrewsChessMachine

/// A4's lens (plan validation V-A4): the raw lens at the last block is
/// production (checked against an independent `evaluateBatched`, on a tower
/// whose end activation is SiLU, so a tail applied twice cannot pass); the
/// feature-skip fusion runs once; the raw lens is refused where widths
/// differ; the tuned lens's fit recovers a planted map, fits the last block
/// onto itself as the identity, and targets the last block's state, not
/// `.tower`.
final class LogitLensTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    private func siluArchitecture() throws -> NetworkArchitecture {
        var arch = Fixtures.architecture
        try arch.setActivation(.silu, at: .towerEnd)
        try arch.validate()
        return arch
    }

    private func lensOutputs(_ arch: NetworkArchitecture, weights: [[Float]], readout: LogitLensReadout,
                             boards: (planes: [Float], count: Int)) async throws -> (policy: [Float], probs: [Float]) {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad, logitLens: readout)
        try await network.loadWeights(weights)
        let box = OSAllocatedUnfairLock<([Float], [Float])>(initialState: ([], []))
        try await network.evaluateBatched(batchBoards: boards.planes, count: boards.count) { policy, _, probs in
            let copied = (Array(policy), Array(probs))
            box.withLock { $0 = copied }
        }
        return box.withLock { (policy: $0.0, probs: $0.1) }
    }

    /// Protects: the lens network replaces only the tensor the tower-end BN
    /// reads, so at the last block it is production exactly; on a SiLU tower
    /// end a lens that applied the tower-end BN and activation twice would
    /// differ. An earlier block's lens differs (the lens is wired), and a
    /// tuned lens with the identity map equals the raw lens.
    func testTheRawLensAtTheLastBlockIsProduction() async throws {
        try Fixtures.requireMetal()
        let arch = try siluArchitecture()
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let production = try await Fixtures.production(arch, weights: weights, boards: boards)
        let last = try await lensOutputs(arch, weights: weights, readout: LogitLensReadout(block: 1, map: nil), boards: boards)
        XCTAssertEqual(Fixtures.maxAbsDifference(last.policy, production.policy), 0)
        XCTAssertEqual(Fixtures.maxAbsDifference(last.probs, production.probs), 0)
        let first = try await lensOutputs(arch, weights: weights, readout: LogitLensReadout(block: 0, map: nil), boards: boards)
        XCTAssertGreaterThan(Fixtures.maxAbsDifference(first.policy, production.policy), 1e-3)
        let channels = arch.expandedBlocks[0].channels
        let identity = LogitLensReadout.Map(
            weight: (0..<(channels * channels)).map { $0 / channels == $0 % channels ? 1 : 0 },
            bias: [Float](repeating: 0, count: channels), inputs: channels, outputs: channels)
        let tunedIdentity = try await lensOutputs(arch, weights: weights, readout: LogitLensReadout(block: 0, map: identity),
                                                  boards: boards)
        XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(tunedIdentity.policy, first.policy), 1e-5)
    }

    /// Protects: on a feature-skip architecture (compress fusion into both
    /// heads) the lens replays the fusion once: the last block's lens equals
    /// production. Fails if the lens bypassed or doubled the fusion.
    func testTheLensReplaysTheFeatureSkipFusionOnce() async throws {
        try Fixtures.requireMetal()
        var arch = Fixtures.architecture
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .compressConvBNReLU
        arch.featureSkipToPolicyHead = true
        arch.featureSkipToValueHead = true
        try arch.setActivation(.relu, at: .featureSkip)
        try arch.validate()
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let production = try await Fixtures.production(arch, weights: weights, boards: boards)
        let last = try await lensOutputs(arch, weights: weights, readout: LogitLensReadout(block: 1, map: nil), boards: boards)
        XCTAssertEqual(Fixtures.maxAbsDifference(last.policy, production.policy), 0)
    }

    /// Protects: on a width staircase the raw lens is refused where a block's
    /// width differs from the last block's (named), and the tuned lens of the
    /// right shape is built. Fails if a mismatched raw lens were built or a
    /// misshapen map accepted.
    func testTheRawLensIsRefusedWhereWidthsDiffer() throws {
        try Fixtures.requireMetal()
        var arch = Fixtures.architecture
        arch.blockGroups = [8, 16].map { width in
            BlockGroup(count: 1, channels: width, conv1KernelSize: 3, conv2KernelSize: 3, seStyle: .none, seReductionRatio: 4,
                       useRezero: false, rezeroAlphaInit: 1, activationFunction: .relu, activationStyle: .pre,
                       skipMerge: .cleanAdd, dropoutMultiplier: 1)
        }
        try arch.validate()
        XCTAssertNotNil(LogitLensReadout(block: 0, map: nil).refusal(for: arch))
        XCTAssertNil(LogitLensReadout(block: 1, map: nil).refusal(for: arch))
        XCTAssertThrowsError(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                              logitLens: LogitLensReadout(block: 0, map: nil)))
        let map = LogitLensReadout.Map(weight: [Float](repeating: 0.1, count: 16 * 8), bias: [Float](repeating: 0, count: 16),
                                       inputs: 8, outputs: 16)
        XCTAssertNil(LogitLensReadout(block: 0, map: map).refusal(for: arch))
        XCTAssertNoThrow(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                          logitLens: LogitLensReadout(block: 0, map: map)))
        let wrong = LogitLensReadout.Map(weight: [Float](repeating: 0.1, count: 16 * 16), bias: [Float](repeating: 0, count: 16),
                                         inputs: 16, outputs: 16)
        XCTAssertNotNil(LogitLensReadout(block: 0, map: wrong).refusal(for: arch))
    }

    /// Protects: the tuned lens's fit (V-A4): on rows with a planted map
    /// Y = A·X + b (A not the identity) ridge at λ → 0 recovers A and b
    /// within 1e-3, and the selected fit of a block onto itself is the
    /// identity within 1e-3. Fails on a transposed map, a missing intercept
    /// or a penalty that swamps the fit.
    func testTheTunedLensFitRecoversAPlantedMap() throws {
        var random = DCMRandom(seed: 41)
        func gaussian() -> Double {
            let u = max(Double(random.next() >> 11) / Double(1 << 53), 1e-12)
            let v = Double(random.next() >> 11) / Double(1 << 53)
            return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
        }
        let a: [[Double]] = [[1.5, -0.5, 0.25], [0.0, 2.0, -1.0], [0.75, 0.5, 0.5]]
        let b = [0.3, -0.2, 1.1]
        func gram(_ n: Int) throws -> GramSums {
            let dimension = 1 + 3 + 3
            let accumulator = ActivationGram(dimension: dimension)
            var rows = [Double](repeating: 0, count: dimension * n)
            for r in 0..<n {
                let x = (0..<3).map { _ in gaussian() }
                rows[r] = 1
                for i in 0..<3 { rows[(1 + i) * n + r] = x[i] }
                for o in 0..<3 { rows[(4 + o) * n + r] = b[o] + (0..<3).reduce(0.0) { $0 + a[o][$1] * x[$1] } }
            }
            try rows.withUnsafeBufferPointer { try accumulator.add(featureMajor: $0, rows: n) }
            return try GramSums(dimension: dimension, matrix: accumulator.matrix)
        }
        let train = try gram(1_000), validation = try gram(300)
        let exact = try RidgeFit.fit(train, features: [1, 2, 3], targets: [4, 5, 6], lambda: 0)
        for o in 0..<3 {
            for i in 0..<3 { XCTAssertEqual(exact.weights[i * 3 + o], a[o][i], accuracy: 1e-3) }
            XCTAssertEqual(exact.intercepts[o], b[o], accuracy: 1e-3)
        }
        let tuned = try LogitLensCLI.fitTunedLens(train: train, validation: validation, features: [1, 2, 3], targets: [4, 5, 6])
        for o in 0..<3 {
            for i in 0..<3 { XCTAssertEqual(Double(tuned.map.weight[o * 3 + i]), a[o][i], accuracy: 1e-3) }
        }
        let selfFit = try LogitLensCLI.fitTunedLens(train: train, validation: validation, features: [1, 2, 3], targets: [1, 2, 3])
        XCTAssertLessThan(LogitLensCLI.maxIdentityDeviation(selfFit.map), 1e-3)
    }

    /// A statistics folder of `kind` (`single`, or `pair` with the fixture
    /// model as B) holding the fixture's two block states over its boards,
    /// written by the statistics writer; the same rows in every fold.
    private func writeStatistics(kind: String, values: [String: [Float]], count: Int, modelSHA256: String) throws -> URL {
        let prefix = kind == "pair" ? "B:" : ""
        let specs = ["block0.state", "block1.state"].map {
            ActivationStatsAccumulator.SiteSpec(name: prefix + $0, units: 16, squares: 64)
        }
        let accumulator = ActivationStatsAccumulator(sites: specs, withLabels: false, withMoments: false)
        var named: [String: [Float]] = [:]
        for (site, data) in values { named[prefix + site] = data }
        for fold in ActivationSample.Fold.allCases {
            try accumulator.add(fold: fold, count: count, values: named, sampleIndices: Array(0..<count),
                                squareLabels: [], globalLabels: [])
        }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("LogitLensTests-\(UUID().uuidString)")
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let models = kind == "pair"
            ? [ActivationStatsFile.ModelRef(role: "A", path: "a", modelID: "a", fileSHA256: "other", encoding: "basic30"),
               ActivationStatsFile.ModelRef(role: "B", path: "b", modelID: "b", fileSHA256: modelSHA256, encoding: "basic30")]
            : [ActivationStatsFile.ModelRef(role: "model", path: "m", modelID: "m", fileSHA256: modelSHA256, encoding: "basic30")]
        let sample = ActivationStatsFile.SampleRef(path: "s", sha256: "s", corpusID: "c", positions: count, folds: [:])
        try ActivationStatsFile.write(folder: folder, manifest: { blocks, digest, heaps in
            ActivationStatsFile.Manifest(
                schema: ActivationStatsFile.schema, kind: kind, build: 0, git: "test", models: models, sample: sample,
                chunkPositions: count, sites: specs.map { .init(name: $0.name, site: $0.name, role: kind == "pair" ? "B" : "model",
                                                                 units: 16, squares: 64) },
                squareLabels: [], globalLabels: [], squareLayout: accumulator.squareLayout,
                positionLayout: accumulator.positionLayout, agreements: [], heapCapacity: nil, blocks: blocks,
                dataSHA256: digest, heapsSHA256: heaps, seconds: 0)
        }, accumulator: accumulator)
        return folder
    }

    /// Protects: the CLI's tuned-lens fitting (`tunedLenses`) reads the right
    /// columns from a statistics folder, single-model or paired (the model's
    /// own role): the last block's map onto itself is the identity, an earlier
    /// block's is not, and a folder of another model is refused. Fails if the
    /// column lookup picked another site, the other model's role, or `.tower`.
    func testTunedLensesReadTheModelsOwnColumns() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: ["block0.state", "block1.state"], ablationReadback: true)
        try await network.loadWeights(weights)
        let boards = try Fixtures.boards(arch)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let values = ["block0.state": try XCTUnwrap(read.sites[.blockState(block: 0)]),
                      "block1.state": try XCTUnwrap(read.sites[.blockState(block: 1)])]
        for kind in ["single", "pair"] {
            let folder = try writeStatistics(kind: kind, values: values, count: boards.count, modelSHA256: "fixture")
            let (fits, reference) = try LogitLensCLI.tunedLenses(statsURL: folder, fileSHA256: "fixture", arch: arch)
            XCTAssertLessThan(LogitLensCLI.maxIdentityDeviation(try XCTUnwrap(fits[1]).map), 1e-3, kind)
            XCTAssertGreaterThan(LogitLensCLI.maxIdentityDeviation(try XCTUnwrap(fits[0]).map), 1e-2, kind)
            XCTAssertEqual(reference["target_site"] as? String, "block1.state")
            XCTAssertThrowsError(try LogitLensCLI.tunedLenses(statsURL: folder, fileSHA256: "another", arch: arch))
        }
    }

    /// Protects: the tuned lens's target is the last block's state, which on
    /// a SiLU tower end is not `.tower`: fitted onto itself the last block's
    /// state gives the identity, while a fit onto `.tower` (read from the
    /// same network's readback) does not. Fails if the CLI's target were
    /// `.tower`.
    func testTheTunedLensTargetsTheLastBlockStateNotTheTower() async throws {
        try Fixtures.requireMetal()
        let arch = try siluArchitecture()
        XCTAssertEqual(LogitLensReadout.targetSite(for: arch), AblationSiteID.blockState(block: 1))
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: ["block1.state", "tower"], ablationReadback: true)
        try await network.loadWeights(weights)
        let boards = try Fixtures.boards(arch)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let state = try XCTUnwrap(read.sites[.blockState(block: 1)]), tower = try XCTUnwrap(read.sites[.tower])
        let accumulator = ActivationStatsAccumulator(
            sites: [.init(name: "block1.state", units: 16, squares: 64), .init(name: "tower", units: 16, squares: 64)],
            withLabels: false, withMoments: false)
        let rows = try accumulator.squareRows(values: ["block1.state": state, "tower": tower], positions: 0..<boards.count,
                                              labels: [])
        let gram = ActivationGram(dimension: accumulator.squareLayout.dimension)
        try rows.withUnsafeBufferPointer { try gram.add(featureMajor: $0, rows: boards.count * 64) }
        let sums = try GramSums(dimension: gram.dimension, matrix: gram.matrix)
        let stateColumns = try XCTUnwrap(RepresentationSimilarity.columns(of: "block1.state", in: accumulator.squareLayout)).features
        let towerColumns = try XCTUnwrap(RepresentationSimilarity.columns(of: "tower", in: accumulator.squareLayout)).features
        let onto = try RidgeFit.fit(sums, features: stateColumns, targets: stateColumns, lambda: 0)
        let ontoTower = try RidgeFit.fit(sums, features: stateColumns, targets: towerColumns, lambda: 0)
        func deviation(_ fit: RidgeFit) -> Double {
            var worst = 0.0
            for f in 0..<16 { for t in 0..<16 { worst = max(worst, abs(fit.weights[f * 16 + t] - (f == t ? 1 : 0))) } }
            return worst
        }
        XCTAssertLessThan(deviation(onto), 1e-3)
        XCTAssertGreaterThan(deviation(ontoTower), 1e-1)
    }
}
