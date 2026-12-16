import Foundation
import XCTest
@testable import DrewsChessMachine

/// Statistics folders written by the app's own writer (`ActivationStatsFile`)
/// from per-fold site values, for phase 7's tests (A4's tuned lens, A8's
/// report): every reader check of a real folder applies to them.
enum InsightStatisticsFixtures {
    /// Writes a folder of `kind` (`single`, or `pair` with each site name
    /// carrying its `A:` / `B:` role) at a new temporary path. `values[fold]`
    /// maps layout names to `count × units × squares` values. `models` are
    /// the manifest's model references (role, file hash). Each site gets the
    /// readback check the writer records: within tolerance, except the sites
    /// in `disagreeingSites` (by layout name), whose check moved 50 of 100
    /// puzzles and was not allowed by name.
    static func write(kind: String, sites: [ActivationStatsAccumulator.SiteSpec], values: [ActivationSample.Fold: [String: [Float]]],
                      count: Int, models: [(role: String, sha256: String)], disagreeingSites: Set<String> = [],
                      testCase: XCTestCase) throws -> URL {
        let accumulator = ActivationStatsAccumulator(sites: sites, withLabels: false, withMoments: false)
        for fold in ActivationSample.Fold.allCases {
            let foldValues = try XCTUnwrap(values[fold], "no values for fold \(fold.rawValue)")
            try accumulator.add(fold: fold, count: count, values: foldValues, sampleIndices: Array(0..<count),
                                squareLabels: [], globalLabels: [])
        }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("InsightStatistics-\(UUID().uuidString)")
        testCase.addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let references = models.map {
            ActivationStatsFile.ModelRef(role: $0.role, path: $0.role, modelID: $0.role, fileSHA256: $0.sha256, encoding: "basic30")
        }
        let folds = Dictionary(uniqueKeysWithValues: ActivationSample.Fold.allCases.map {
            ($0.rawValue, ActivationStatsFile.FoldRef(positions: count, digest: $0.rawValue))
        })
        let sample = ActivationStatsFile.SampleRef(path: "sample", sha256: "sample", corpusID: "corpus", positions: 3 * count,
                                                   folds: folds)
        let siteRefs: [ActivationStatsFile.SiteRef] = sites.map { site in
            let parts = site.name.split(separator: ":", maxSplits: 1).map(String.init)
            return .init(name: site.name, site: parts.last ?? site.name, role: parts.count == 2 ? parts[0] : "model",
                         units: site.units, squares: site.squares)
        }
        let agreements = siteRefs.map { site in
            let disagrees = disagreeingSites.contains(site.name)
            return ActivationStatsRun.Agreement(
                sites: [site.site], set: "test", setFingerprintSHA256: "set", puzzles: 100, solveDifferences: disagrees ? 50 : 0,
                maxNLLDifference: 0, withinTolerance: !disagrees, differenceAllowed: false, chunkPositions: count)
        }
        try ActivationStatsFile.write(folder: folder, manifest: { blocks, digest, heaps in
            ActivationStatsFile.Manifest(
                schema: ActivationStatsFile.schema, kind: kind, build: 0, git: "test", models: references, sample: sample,
                chunkPositions: count, sites: siteRefs,
                squareLabels: [], globalLabels: [], squareLayout: accumulator.squareLayout,
                positionLayout: accumulator.positionLayout, agreements: agreements, heapCapacity: nil, blocks: blocks,
                dataSHA256: digest, heapsSHA256: heaps, seconds: 0)
        }, accumulator: accumulator)
        return folder
    }
}
