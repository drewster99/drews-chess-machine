import CryptoKit
import XCTest
@testable import DrewsChessMachine

/// R7's and F3's standard deviation from centred sums (completion phase C2,
/// item 11): σ keeps its digits on a unit whose spread is tiny beside its
/// mean, statistics folders of schema 2 store the centred sums and folders of
/// schema 1 still read. CPU only (no MPSGraph).
final class ActivationStatisticsCentredSumsTests: XCTestCase {
    /// Values 1e4 + k · ulp(1e4) (k = 0…3, a pattern over positions and
    /// squares), exactly representable in Float32: a unit near 1e4 that moves
    /// by single Float32 steps. Returns the values (position-major, 1 unit ×
    /// 64 squares) and each value's k.
    private static func nearConstantValues(positions: Int) -> (values: [Float], steps: [Int]) {
        let base = Float(10_000)
        var values: [Float] = []
        var steps: [Int] = []
        for position in 0..<positions {
            for square in 0..<64 {
                let k = (position * 7 + square * 3 + position / 5) % 4
                steps.append(k)
                values.append(base + Float(k) * base.ulp)
            }
        }
        return (values, steps)
    }

    /// The exact population standard deviation of `steps` × ulp(1e4): the
    /// steps are small integers, so their mean and squared deviations are
    /// exact in Float64.
    private static func exactDeviation(_ steps: [Int]) -> Double {
        let n = Double(steps.count)
        let mean = Double(steps.reduce(0, +)) / n
        let variance = steps.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) } / n
        return variance.squareRoot() * Double(Float(10_000).ulp)
    }

    /// Protects: every σ (per square and pooled per unit) comes from centred
    /// sums, so a unit near 1e4 moving by one Float32 step keeps its σ to
    /// 1e-8 relative, through chunked accumulation and through `merged`.
    /// Fails on the old E[x²] − E[x]² code (`standardDeviation` and
    /// `summary(unit:)` before this change), which gives 0 or noise here:
    /// the fixture first proves that formula loses at least half of σ.
    func testStandardDeviationKeepsItsDigitsNearALargeMean() throws {
        let positions = 3_000
        let (values, steps) = Self.nearConstantValues(positions: positions)
        // In the production chunks (512 positions), as `siteMoments` feeds them.
        var chunked = ActivationStatistics(units: 1, squares: 64)
        var start = 0
        while start < positions {
            let end = min(start + ActivationStatsRun.defaultChunkPositions, positions)
            try values.withUnsafeBufferPointer { buffer in
                try chunked.accumulate(UnsafeBufferPointer(rebasing: buffer[(start * 64)..<(end * 64)]), positions: end - start)
            }
            start = end
        }
        // Two accumulators merged (uneven halves).
        let split = 1_111
        var first = ActivationStatistics(units: 1, squares: 64)
        var second = ActivationStatistics(units: 1, squares: 64)
        try values.withUnsafeBufferPointer { buffer in
            try first.accumulate(UnsafeBufferPointer(rebasing: buffer[0..<(split * 64)]), positions: split)
            try second.accumulate(UnsafeBufferPointer(rebasing: buffer[(split * 64)...]), positions: positions - split)
        }
        let merged = try first.merged(second)

        // The raw-sums formula on these very sums loses at least half of σ.
        let n = Double(positions * 64)
        let pooledMean = chunked.sum.reduce(0, +) / n
        let rawSumsVariance = chunked.sumSquares.reduce(0, +) / n - pooledMean * pooledMean
        let pooledExact = Self.exactDeviation(steps)
        XCTAssertGreaterThan(abs(max(0, rawSumsVariance).squareRoot() - pooledExact) / pooledExact, 0.5,
                             "the fixture must defeat E[x²] − E[x]², or it proves nothing")

        for statistics in [chunked, merged] {
            let summary = try XCTUnwrap(statistics.summary(unit: 0))
            XCTAssertEqual(summary.standardDeviation, pooledExact, accuracy: pooledExact * 1e-8)
            for square in [0, 17, 63] {
                let squareSteps = (0..<positions).map { steps[$0 * 64 + square] }
                let exact = Self.exactDeviation(squareSteps)
                let measured = try XCTUnwrap(statistics.standardDeviation(square))
                XCTAssertEqual(measured, exact, accuracy: exact * 1e-8, "square \(square)")
            }
        }
        // The stored σ of R7's file is the same function's.
        let file = try AblationSiteStatistics(
            site: .stem, unitNames: ["stem.ch000"], moments: chunked,
            weights: AblationUnitWeights.Site(incoming: nil, outgoing: [], norm: nil, units: [], note: "test"),
            modelFileSHA256: "model", sample: .init(corpusID: "c", positions: positions, positionsSHA256: "s"),
            readback: ActivationStatsRun.Agreement(sites: ["stem"], set: "test", setFingerprintSHA256: "set", puzzles: 100,
                                                   solveDifferences: 0, maxNLLDifference: 0, withinTolerance: true,
                                                   differenceAllowed: false, chunkPositions: 512))
        XCTAssertEqual(file.schema, 2)
        XCTAssertEqual(file.summaries[0].exactStandardDeviation, pooledExact, accuracy: pooledExact * 1e-8)
        XCTAssertEqual(file.squareStandardDeviations[0][17], try XCTUnwrap(chunked.standardDeviation(17)))
    }

    /// Protects: an ordinary unit's σ is unchanged in meaning: the centred
    /// sums give the textbook population σ of values of mixed sign and
    /// scale, pooled over squares, for a one-position chunk and an empty
    /// merge partner alike. Fails if the chunk join mis-weights the means'
    /// difference (n_a · n_b / (n_a + n_b)), pooling dropped the spread of
    /// the square means, or a merge with an empty accumulator changed M2.
    func testCentredSumsGiveThePopulationStandardDeviation() throws {
        var lcg: UInt64 = 0x00C2_5EED_0000_0011
        var values: [Float] = []
        let positions = 37
        for _ in 0..<(positions * 2 * 64) {
            lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
            values.append(Float(Int64(lcg >> 40) % 2_001 - 1_000) / 37)
        }
        var statistics = ActivationStatistics(units: 2, squares: 64)
        // Chunks of 1, 5 and the rest: a one-position chunk has M2 = 0.
        try values.withUnsafeBufferPointer { buffer in
            var start = 0
            for size in [1, 5, positions - 6] {
                try statistics.accumulate(UnsafeBufferPointer(rebasing: buffer[(start * 128)..<((start + size) * 128)]),
                                          positions: size)
                start += size
            }
        }
        let empty = ActivationStatistics(units: 2, squares: 64)
        for candidate in [statistics, try statistics.merged(empty), try empty.merged(statistics)] {
            for unit in 0..<2 {
                let pooled = (0..<positions).flatMap { p in (0..<64).map { Double(values[(p * 2 + unit) * 64 + $0]) } }
                let mean = pooled.reduce(0, +) / Double(pooled.count)
                let exact = (pooled.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / Double(pooled.count)).squareRoot()
                XCTAssertEqual(try XCTUnwrap(candidate.summary(unit: unit)).standardDeviation, exact, accuracy: exact * 1e-12)
            }
            let element = 64 + 9
            let column = (0..<positions).map { Double(values[$0 * 128 + element]) }
            let mean = column.reduce(0, +) / Double(positions)
            let exact = (column.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / Double(positions)).squareRoot()
            XCTAssertEqual(try XCTUnwrap(candidate.standardDeviation(element)), exact, accuracy: exact * 1e-12)
        }
    }

    /// A statistics folder written by the app's writer from an accumulator
    /// with moments (no labels), one site of 2 units × 64 squares, `count`
    /// positions per fold of `values`.
    private func writeFolderWithMoments(count: Int, values: [Float]) throws -> (URL, ActivationStatsAccumulator) {
        let site = ActivationStatsAccumulator.SiteSpec(name: "stem", units: 2, squares: 64)
        let accumulator = ActivationStatsAccumulator(sites: [site], withLabels: false, withMoments: true)
        for fold in ActivationSample.Fold.allCases {
            try accumulator.add(fold: fold, count: count, values: ["stem": values], sampleIndices: Array(0..<count),
                                squareLabels: [], globalLabels: [])
        }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("CentredSums-\(UUID().uuidString)")
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let folds = Dictionary(uniqueKeysWithValues: ActivationSample.Fold.allCases.map {
            ($0.rawValue, ActivationStatsFile.FoldRef(positions: count, digest: $0.rawValue))
        })
        try ActivationStatsFile.write(folder: folder, manifest: { blocks, digest, heaps in
            ActivationStatsFile.Manifest(
                schema: ActivationStatsFile.schema, kind: "single", build: 0, git: "test",
                models: [.init(role: "model", path: "model", modelID: "model", fileSHA256: "model", encoding: "basic30")],
                sample: .init(path: "sample", sha256: "sample", corpusID: "corpus", positions: 3 * count, folds: folds),
                chunkPositions: count, sites: [.init(name: "stem", site: "stem", role: "model", units: 2, squares: 64)],
                squareLabels: [], globalLabels: [], squareLayout: accumulator.squareLayout,
                positionLayout: accumulator.positionLayout,
                agreements: [.init(sites: ["stem"], set: "test", setFingerprintSHA256: "set", puzzles: 100, solveDifferences: 0,
                                   maxNLLDifference: 0, withinTolerance: true, differenceAllowed: false, chunkPositions: count)],
                heapCapacity: ActivationStatsRun.heapCapacity, blocks: blocks, dataSHA256: digest, heapsSHA256: heaps, seconds: 0)
        }, accumulator: accumulator)
        return (folder, accumulator)
    }

    /// Protects: a statistics folder of schema 2 stores each site's centred
    /// sums (`centred_sum_squares`) after the raw sums, and the σ computed
    /// from the stored block equals the accumulator's own. Fails if the
    /// writer dropped the block, the reader's canonical block list did not
    /// expect it (every new folder refused), or the stored values were not
    /// the accumulator's M2.
    func testASchema2FolderStoresTheCentredSums() throws {
        let count = 3
        let values = (0..<(count * 128)).map { Float(10_000) + Float($0 % 4) * Float(10_000).ulp }
        let (folder, accumulator) = try writeFolderWithMoments(count: count, values: values)
        let stored = try ActivationStatsFile.read(folder: folder)
        XCTAssertEqual(stored.manifest.schema, 2)
        XCTAssertEqual(try ActivationStatsFile.momentBlockNames(schema: 2).last, ActivationStatistics.centredSumSquaresBlockName)
        let moments = try XCTUnwrap(accumulator.moments[.validation]?["stem"])
        let block = try stored.block(ActivationStatistics.centredSumSquaresBlockName, fold: .validation, site: "stem")
        XCTAssertEqual(block, moments.centredSumSquares)
        let minimum = try stored.block("minimum", fold: .validation, site: "stem")
        let maximum = try stored.block("maximum", fold: .validation, site: "stem")
        for element in [0, 70, 127] {
            XCTAssertEqual(ActivationStatistics.populationStandardDeviation(
                observations: Double(count), centredSumSquares: block[element], minimum: minimum[element], maximum: maximum[element]),
                           try XCTUnwrap(moments.standardDeviation(element)))
        }
        // A schema-1 folder has no such block: its moments are the six raw sums.
        XCTAssertEqual(try ActivationStatsFile.momentBlockNames(schema: 1),
                       ["sum", "sum_squares", "sum_abs", "positive_count", "maximum", "minimum"])
        XCTAssertThrowsError(try ActivationStatsFile.momentBlockNames(schema: 3))
    }

    /// Protects: phase 5's statistics folder of 782,000 (schema 1, raw sums
    /// only) still reads, block layout and all, so the probes, lenses and
    /// similarity built on it keep working. Fails if the reader required
    /// schema 2 or the centred block of every folder. Skipped where the
    /// folder is not on this Mac.
    func testPhase5Schema1StatisticsFolderStillReads() throws {
        let folder = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
            "Library/Application Support/DrewsChessMachine/Insight/activation-stats/DCM-3045-fef5d724-782000")
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent(ActivationStatsFile.manifestName).path) else {
            throw XCTSkip("phase 5's statistics folder of 782,000 is not on this Mac")
        }
        let stored = try ActivationStatsFile.read(folder: folder)
        XCTAssertEqual(stored.manifest.schema, 1)
        let site = try XCTUnwrap(stored.manifest.sites.first).name
        XCTAssertThrowsError(try stored.block(ActivationStatistics.centredSumSquaresBlockName, fold: .train, site: site))
        XCTAssertFalse(try stored.block("sum_squares", fold: .train, site: site).isEmpty)
    }
}
