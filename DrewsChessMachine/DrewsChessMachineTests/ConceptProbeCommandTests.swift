import Foundation
import XCTest
@testable import DrewsChessMachine

/// `--concept-probes` end to end (`NETWORK_INSIGHT_PLAN.md` A3; phase 7
/// notes, "Left for the owner") through `ConceptProbeCLI.run`, the one path
/// the command runs, on files the app writes in the test: a tiny model file,
/// an activation sample drawn from a corpus the app's writer sealed
/// (`ActivationSample.draw`, the `--activation-sample` draw), and F3
/// statistics from `--activation-stats`' own pass and writer
/// (`ActivationStatsCLI.accumulateStatistics` / `writeStatistics`, readback
/// networks checked on the bundled 200-puzzle set, as `--ablation-set 200`
/// would check them).
///
/// GPU: builds MPSGraph readback networks (skipped without Metal).
final class ConceptProbeCommandTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// Sample positions: each fold's train rows must exceed the widest
    /// site's features plus the intercept (the ridge fit's row guard; the
    /// input site has 30 channels), with 60 % of the sample in train.
    private static let samplePositions = 160
    private static let sampleSeed: UInt64 = 5
    private static let probeSeed: UInt64 = 7
    /// Chunk of the statistics pass and of the probes' replay (the probes
    /// read the statistics' recorded chunk).
    private static let chunkPositions = 64

    /// Protects: the probes run over every site of the model and write
    /// `manifest.json` and `probes.json`: one entry per site in the
    /// catalog's order, every position label (and, on channel sites, every
    /// square label) with a λ from the relative grid, test metrics for the
    /// probe and its control, the piece-state square labels marked as their
    /// own control; the manifest names the model, sample and statistics it
    /// read and a replay check within tolerance on every site. A second run
    /// into the same folder is refused (outputUnusable) and leaves the
    /// written files alone. Fails if a site were skipped or reordered, a
    /// label dropped, λ taken off the grid, the replay check not recorded,
    /// or an existing output folder written into.
    func testProbesEverySiteAndRecordsTheReplayCheck() async throws {
        try Fixtures.requireMetal()
        let root = try InsightCommandFixtures.temporaryFolder("ConceptProbeCommandTests", testCase: self)
        let inputs = try await writeInputs(in: root)
        let outURL = root.appendingPathComponent("probes")

        let siteCatalog = try await runOffTheCooperativePool { () -> [String] in
            try ConceptProbeCLI.run(modelURL: inputs.model, sampleURL: inputs.sample, statsURL: inputs.statistics,
                                    outURL: outURL, seed: Self.probeSeed)
            let file = try AblationRunFolder.loadModel(at: inputs.model).file
            return try ActivationReadbackNetworks(file: file, sites: nil, label: "ConceptProbeCommandTests.catalog")
                .sites.map(\.id.description)
        }

        let manifest = try Self.jsonObject(at: outURL.appendingPathComponent("manifest.json"))
        XCTAssertEqual(manifest["kind"] as? String, "concept_probes")
        XCTAssertEqual(manifest["schema"] as? Int, ConceptProbeCLI.schema)
        let model = try XCTUnwrap(manifest["model"] as? [String: Any])
        XCTAssertEqual(model["file_sha256"] as? String, try AblationRunFolder.fileSHA256(at: inputs.model))
        let sample = try XCTUnwrap(manifest["sample"] as? [String: Any])
        XCTAssertEqual(sample["positions"] as? Int, Self.samplePositions)
        XCTAssertEqual(sample["sha256"] as? String, try ActivationSample.read(at: inputs.sample).sha256)
        let replay = try XCTUnwrap(manifest["replay_check"] as? [String: Any])
        let replaySites = try XCTUnwrap(replay["sites"] as? [[String: Any]])
        XCTAssertEqual(replaySites.compactMap { $0["site"] as? String }, siteCatalog)
        for site in replaySites {
            let difference = try XCTUnwrap(site["max_relative_difference"] as? Double, "\(site)")
            XCTAssertLessThanOrEqual(difference, ConceptProbeCLI.replayRelativeTolerance, "\(site)")
        }

        let probes = try XCTUnwrap(try Self.jsonObject(at: outURL.appendingPathComponent("probes.json"))["sites"] as? [[String: Any]])
        XCTAssertEqual(probes.compactMap { $0["site"] as? String }, siteCatalog)
        for site in probes {
            let name = try XCTUnwrap(site["site"] as? String)
            let squares = try XCTUnwrap(site["squares"] as? Int, name)
            let positionRows = try XCTUnwrap(site["position_labels"] as? [[String: Any]], name)
            try Self.checkLabelRows(positionRows, names: ActivationConceptLabels.globalNames, squareLabels: false, site: name)
            // Square rows exactly where F3's site spec has squares (`hasSquares`).
            if ActivationStatsAccumulator.SiteSpec(name: name, units: 1, squares: squares).hasSquares {
                let squareRows = try XCTUnwrap(site["square_labels"] as? [[String: Any]], name)
                try Self.checkLabelRows(squareRows, names: ActivationConceptLabels.squareNames, squareLabels: true, site: name)
            } else {
                XCTAssertNil(site["square_labels"], "\(name) has no squares")
            }
        }

        // The output folder now exists: a second run is refused before any
        // pass and leaves the written files as they are.
        let probesBefore = try Data(contentsOf: outURL.appendingPathComponent("probes.json"))
        let refusal = try await runOffTheCooperativePool { () -> ConceptProbeCLI.ExitCode? in
            do {
                try ConceptProbeCLI.run(modelURL: inputs.model, sampleURL: inputs.sample, statsURL: inputs.statistics,
                                        outURL: outURL, seed: Self.probeSeed)
                return nil
            } catch let failure as ConceptProbeCLI.Failure {
                return failure.code
            }
        }
        XCTAssertEqual(refusal, .outputUnusable)
        XCTAssertEqual(try Data(contentsOf: outURL.appendingPathComponent("probes.json")), probesBefore)
    }

    /// Protects: the probes check their own Gram matrices against the F3
    /// statistics' on every shared column. Statistics that name this model
    /// file but hold another network's activations (taken from a second
    /// model of the same architecture) are refused with the replay
    /// failure's exit status (149), and nothing is written. Fails if the
    /// replay check were skipped, compared only the columns the statistics
    /// do not share, or wrote the probes before checking.
    func testStatisticsOfOtherActivationsFailTheReplayCheck() async throws {
        try Fixtures.requireMetal()
        let root = try InsightCommandFixtures.temporaryFolder("ConceptProbeCommandTests", testCase: self)
        let inputs = try await writeInputs(in: root, statisticsFromOtherWeights: true)
        let outURL = root.appendingPathComponent("probes")

        let refusal = try await runOffTheCooperativePool { () -> ConceptProbeCLI.ExitCode? in
            do {
                try ConceptProbeCLI.run(modelURL: inputs.model, sampleURL: inputs.sample, statsURL: inputs.statistics,
                                        outURL: outURL, seed: Self.probeSeed)
                return nil
            } catch let failure as ConceptProbeCLI.Failure {
                return failure.code
            }
        }
        XCTAssertEqual(refusal, .replayFailed)
        XCTAssertNil(try FileSafety.existingItem(at: outURL), "nothing is written when the replay check fails")
    }

    // MARK: - Fixtures

    private struct WrittenInputs: Sendable {
        let model: URL
        let sample: URL
        let statistics: URL
    }

    /// The model file, the sample file and F3's statistics folder. With
    /// `statisticsFromOtherWeights`, the statistics are accumulated from a
    /// second, differently seeded model of the same architecture and
    /// written naming the first model (an inconsistent folder the reader's
    /// identity checks cannot see).
    private func writeInputs(in root: URL, statisticsFromOtherWeights: Bool = false) async throws -> WrittenInputs {
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let modelURL = try InsightCommandFixtures.writeModelFile(arch, weights: weights, modelID: "20261219-1-CPRB",
                                                                 name: "probed.safetensors", in: root)
        var statisticsSource = modelURL
        if statisticsFromOtherWeights {
            let other = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 52))
            statisticsSource = try InsightCommandFixtures.writeModelFile(
                arch, weights: try await other.exportWeights(), modelID: "20261219-2-CPRB", name: "other.safetensors", in: root)
        }
        // One position per game, so the corpus holds more games than the sample.
        let games = InsightCommandFixtures.randomGames(count: 2 * Self.samplePositions, seed: 0x5EED_0000_0000_00C3) { 8 + $0 % 33 }
        let corpusDirectory = try InsightCommandFixtures.writeCorpus(games, in: root)
        let sampleURL = root.appendingPathComponent("sample.json")
        let statisticsURL = root.appendingPathComponent("statistics")
        let source = statisticsSource
        try await runOffTheCooperativePool {
            // `--activation-sample`'s draw and file.
            let drawn = try ActivationSample.draw(corpusDirectory: corpusDirectory, count: Self.samplePositions,
                                                  seed: Self.sampleSeed)
            _ = try FileSafety.writeNewFile(try drawn.encoded(), at: sampleURL)
            let (sample, sampleSHA256) = try ActivationSample.read(at: sampleURL)
            let opened = ActivationStatsCLI.OpenedSample(url: sampleURL, sample: sample, sha256: sampleSHA256,
                                                         positions: try sample.positions())
            // `--activation-stats`' pass over the statistics source's
            // networks, recorded under the probed model.
            let probed = try AblationRunFolder.loadModel(at: modelURL)
            let sourceFile = try AblationRunFolder.loadModel(at: source).file
            let networks = try ActivationReadbackNetworks(file: sourceFile, sites: nil, label: "ConceptProbeCommandTests.stats")
            let agreements = try networks.agreements(battery: try AblationMapCLI.openBattery(for: .set200),
                                                     chunk: Self.chunkPositions) { _ in }
            XCTAssertTrue(agreements.allSatisfy(\.accepted), "every readback network agrees with production")
            let started = Date()
            let accumulator = try ActivationStatsCLI.accumulateStatistics(
                networks: networks, positions: opened.positions, encoding: arch.inputEncoding, chunk: Self.chunkPositions,
                started: started)
            try ActivationStatsCLI.writeStatistics(
                accumulator, networks: networks, agreements: agreements,
                model: ActivationStatsCLI.OpenedModel(url: modelURL, file: probed.file, identity: probed.identity),
                sample: opened, chunk: Self.chunkPositions, outURL: statisticsURL, started: started)
        }
        return WrittenInputs(model: modelURL, sample: sampleURL, statistics: statisticsURL)
    }

    /// One row per label in `names`' order, each with a λ whose relative
    /// value is on `RidgeFit.relativeLambdaGrid`, test metrics of the probe
    /// and its control, and (square labels only) the piece-state labels
    /// marked as their own control.
    private static func checkLabelRows(_ rows: [[String: Any]], names: [String], squareLabels: Bool, site: String) throws {
        XCTAssertEqual(rows.compactMap { $0["label"] as? String }, names, site)
        for (index, row) in rows.enumerated() {
            let context = "\(site) \(names[index])"
            let relative = try XCTUnwrap(row["lambda_relative"] as? Double, context)
            XCTAssertTrue(RidgeFit.relativeLambdaGrid.contains { abs($0 - relative) <= 1e-9 * $0 }, "\(context): λ \(relative)")
            XCTAssertEqual((row["validation_sse_by_lambda"] as? [Double])?.count, RidgeFit.relativeLambdaGrid.count, context)
            XCTAssertNotNil(row["test"] as? [String: Any], context)
            XCTAssertNotNil(row["control"] as? [String: Any], context)
            let controlIsLabel = try XCTUnwrap(row["control_is_label"] as? Bool, context)
            XCTAssertEqual(controlIsLabel, squareLabels && index < ConceptProbe.pieceStateLabelCount, context)
        }
    }

    private static func jsonObject(at url: URL) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: try Data(contentsOf: url)) as? [String: Any], url.path)
    }
}
