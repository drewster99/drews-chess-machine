import Metal
import XCTest
@testable import DrewsChessMachine

/// Products added to an existing ablation run (`AblationRunFolder` analysis
/// products; plan F0b, validation V-F0b): they may come from another build
/// while the map's own resume may not, the replay check refuses a build that
/// does not reproduce the stored rows, and means regenerated from a recorded
/// recipe are compared with the legacy bare arrays.
final class AblationAnalysisProductTests: XCTestCase {

    private func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationAnalysisProductTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url.appendingPathComponent("passes"), withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    /// A record of `rows` puzzles; puzzle i is solved when `solved(i)`.
    private func record(rows: Int, _ solved: (Int) -> Bool) throws -> AblationPassRecord {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        var record = AblationPassRecord(classes: 3)
        for i in 0..<rows {
            let s = solved(i)
            try record.append(ProbeResult(
                probe: probe, topMoves: [], expectedRank: s ? 1 : 3, expectedProb: s ? 0.6 : 0.1,
                legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                valueWDL: (0.5, 0.3, 0.2), verdict: s ? .correctAndConfident : .wrong))
        }
        return record
    }

    /// A schema-2 run made by build 100.
    private static let run: [String: Any] = [
        "schema": 2, "methods": ["zero"], "units": ["stem.ch000"], "sites": [["id": "stem", "units": 2]],
        "build": 100, "model_id": "m", "model_file_sha256": "file-hash", "model_content_sha256": "content-hash",
        "set": ["id": "wide", "fingerprint_sha256": "set-hash", "puzzles": 1000, "breakdown_fingerprint_sha256": "b"],
    ]

    private func product(build: Int, modelFile: String = "file-hash", set: String = "set-hash")
        -> AblationRunFolder.AnalysisProduct<AblationRunFolder.ReplayPayload> {
        AblationRunFolder.AnalysisProduct(
            product: "replay", schema: AblationRunFolder.ReplayPayload.schema, build: build, git: "g", modelID: "m",
            modelFileSHA256: modelFile, modelContentSHA256: "content-hash", setFingerprintSHA256: set, sites: [],
            payload: AblationRunFolder.ReplayPayload(sites: []))
    }

    /// Protects: a product from another build than the map's is accepted
    /// while a map resume from that build stays refused (two builds' passes
    /// would share one intact pass).
    /// Fails if: products are held to the map's build (no new product for
    /// an old map), or the resume guard is loosened along with them.
    func testAProductMayComeFromAnotherBuildButAResumeMayNot() throws {
        let url = try folder()
        let run = try AblationRunFolder.StoredRun(manifest: Self.run)
        XCTAssertNoThrow(try run.requireResumableBuild(100))
        XCTAssertThrowsError(try run.requireResumableBuild(101))
        let product = product(build: 101)
        try AblationRunFolder.publishAnalysisProduct(product, name: .replay, runFolder: url, previousIdentity: nil)
        let read = try AblationRunFolder.analysisProduct(
            named: .replay, schema: AblationRunFolder.ReplayPayload.schema, payload: AblationRunFolder.ReplayPayload.self,
            runFolder: url, run: run)
        XCTAssertEqual(read, product)
        XCTAssertNil(try AblationRunFolder.analysisProduct(
            named: .means, schema: AblationRunFolder.MeansPayload.schema, payload: AblationRunFolder.MeansPayload.self,
            runFolder: url, run: run))
    }

    /// Protects: a product is read only for the run's own model and set.
    /// Fails if: a product made on another model file or puzzle set is
    /// shown as this run's.
    func testAProductOfAnotherModelOrSetIsRefused() throws {
        let run = try AblationRunFolder.StoredRun(manifest: Self.run)
        for wrong in [product(build: 101, modelFile: "other"), product(build: 101, set: "other-set")] {
            let url = try folder()
            try AblationRunFolder.publishAnalysisProduct(wrong, name: .replay, runFolder: url, previousIdentity: nil)
            XCTAssertThrowsError(try AblationRunFolder.analysisProduct(
                named: .replay, schema: AblationRunFolder.ReplayPayload.schema,
                payload: AblationRunFolder.ReplayPayload.self, runFolder: url, run: run))
        }
    }

    /// Protects: the replay check's rule, the map's intact rule: at most one
    /// puzzle in a thousand may change solved. One stored row altered passes;
    /// two refuse the site.
    /// Fails if: the check compares NLL bit for bit (refusing float noise),
    /// counts differences per puzzle set instead of per thousand, or lets a
    /// second change through.
    func testTheReplayRefusesTwoChangesInAThousand() throws {
        let stored = try record(rows: 1000) { $0 % 2 == 0 }
        let one = try record(rows: 1000) { $0 % 2 == 0 || $0 == 1 }
        let two = try record(rows: 1000) { ($0 % 2 == 0 || $0 == 1) && $0 != 500 }
        let accepted = try AblationRunFolder.ReplayComparison.compare(record: "stem.ch000.zero.bin", stored: stored, replayed: one)
        XCTAssertEqual(accepted.solveDifferences, 1)
        XCTAssertTrue(accepted.withinTolerance)
        let refused = try AblationRunFolder.ReplayComparison.compare(record: "stem.ch000.zero.bin", stored: stored, replayed: two)
        XCTAssertEqual(refused.solveDifferences, 2)
        XCTAssertFalse(refused.withinTolerance)
        let intact = try AblationRunFolder.ReplayComparison.compare(record: "intact.stem.bin", stored: stored, replayed: stored)
        let site = AblationRunFolder.SiteReplay(site: "stem", build: 101, git: "g", passes: [intact, refused])
        XCTAssertFalse(site.accepted)
        let payload = AblationRunFolder.ReplayPayload(sites: [site])
        XCTAssertFalse(payload.accepts(site: "stem", build: 101))
        XCTAssertFalse(AblationRunFolder.SiteReplay(site: "stem", build: 101, git: "g", passes: [intact]).accepted,
                       "an intact pass alone replays no mask")
        let rerun = payload.merging([AblationRunFolder.SiteReplay(site: "stem", build: 102, git: "h", passes: [intact, accepted])])
        XCTAssertTrue(rerun.accepts(site: "stem", build: 102))
        XCTAssertFalse(rerun.accepts(site: "stem", build: 101), "an acceptance holds only for the build that replayed")
        XCTAssertEqual(rerun.sites.count, 1)
    }

    /// Protects: a schema-1 single-intact run (maps 1-3) is replayed on its
    /// own instrumented network (every site of the run), a per-site run on
    /// the site alone.
    /// Fails if: a single-intact map is replayed on a one-site network, so
    /// a refusal could reflect the mask set rather than the build.
    func testTheReplayNetworkCarriesTheRunsMaskSet() throws {
        var single = Self.run
        single["schema"] = 1
        single["intact_vs_production"] = ["solve_differences": 0]
        single["sites"] = [["id": "stem", "units": 2], ["id": "tower", "units": 2]]
        single["units"] = nil
        XCTAssertEqual(AblationIndexCLI.instrumentedSites(for: .stem, run: try AblationRunFolder.StoredRun(manifest: single)),
                       ["stem", "tower"])
        XCTAssertEqual(AblationIndexCLI.instrumentedSites(for: .stem, run: try AblationRunFolder.StoredRun(manifest: Self.run)),
                       ["stem"])
    }

    /// Protects: the passes a replay re-runs: the first, middle and last of
    /// the site's stored zero passes by unit name, each once.
    /// Fails if: units without a stored record are picked, or a small site
    /// repeats a unit.
    func testTheReplayPicksFirstMiddleAndLastStoredZeroPasses() throws {
        let url = try folder()
        let passes = url.appendingPathComponent("passes")
        let units = (0..<5).map { (index: Int) in
            AblationMapCLI.Unit(name: "stem.ch00\(index)", site: .stem, index: index, members: nil, meanRefusal: nil)
        }
        for unit in units where unit.index != 3 {
            try record(rows: 4) { _ in true }.encoded().write(to: AblationRunFolder.recordURL(passes, unit: unit.name, method: .zero))
        }
        XCTAssertEqual(AblationRunFolder.replayUnits(site: .stem, all: units, passesURL: passes, method: .zero).map(\.name),
                       ["stem.ch000", "stem.ch002", "stem.ch004"])
        try FileManager.default.removeItem(at: AblationRunFolder.recordURL(passes, unit: "stem.ch002", method: .zero))
        try FileManager.default.removeItem(at: AblationRunFolder.recordURL(passes, unit: "stem.ch004", method: .zero))
        XCTAssertEqual(AblationRunFolder.replayUnits(site: .stem, all: units, passesURL: passes, method: .zero).map(\.name),
                       ["stem.ch000", "stem.ch001"])
    }

    /// Protects: a mean-only map (no zero pass) is replayed on its mean passes, whose means are the run's own (schema
    /// 2); a schema-1 mean-only site has nothing replayable; zero passes are preferred when present.
    /// Fails if: a mean-only map's replay re-runs only the intact pass (always refused as "does not reproduce"), or a
    /// schema-1 site replays mean passes against means it cannot rebuild.
    func testAMeanOnlyMapReplaysItsMeanPasses() throws {
        let url = try folder()
        let passes = url.appendingPathComponent("passes")
        let units = (0..<3).map { (index: Int) in
            AblationMapCLI.Unit(name: "stem.ch00\(index)", site: .stem, index: index, members: nil, meanRefusal: nil)
        }
        for unit in units {
            try record(rows: 4) { _ in true }.encoded().write(to: AblationRunFolder.recordURL(passes, unit: unit.name, method: .mean))
        }
        var manifest = Self.run
        manifest["methods"] = ["mean"]
        let current = try AblationRunFolder.StoredRun(manifest: manifest)
        let chosen = try XCTUnwrap(AblationRunFolder.replayPasses(site: .stem, all: units, passesURL: passes, run: current))
        XCTAssertEqual(chosen.method, .mean)
        XCTAssertEqual(chosen.units.map(\.name), ["stem.ch000", "stem.ch001", "stem.ch002"])
        var legacy = manifest
        legacy["schema"] = 1
        legacy["units"] = nil
        legacy["intact_vs_production"] = ["solve_differences": 0]
        XCTAssertNil(AblationRunFolder.replayPasses(site: .stem, all: units, passesURL: passes,
                                                    run: try AblationRunFolder.StoredRun(manifest: legacy)))
        try record(rows: 4) { _ in true }.encoded().write(to: AblationRunFolder.recordURL(passes, unit: "stem.ch001", method: .zero))
        XCTAssertEqual(AblationRunFolder.replayPasses(site: .stem, all: units, passesURL: passes, run: current)?.method, .zero)
    }

    // MARK: - Means

    /// Map 4's recipe as `reference_sample.json` holds it.
    private static let map4Recipe: [String: Any] = [
        "corpus_id": "20260704-215145-op24Gp", "corpus_path": "/c", "note": NSNull(), "positions_per_game": 1,
        "requested": 16384, "rng_stream_derivation": "v1", "sample_seed": "4994007455408931121",
        "sample_stream": "analyzer.engram.position_sample", "source": "corpus", "used": 16384,
    ]

    /// Protects: the recipe a schema-1 run recorded is read exactly, and
    /// one this build's sampler would not reproduce is refused.
    /// Fails if: the seed is taken from this build's constant instead of
    /// the recipe, or another stream / derivation / short sample is
    /// accepted.
    func testAReferenceRecipeIsReadAndAnUnreproducibleOneRefused() throws {
        let recipe = try AblationRunFolder.ReferenceRecipe(Self.map4Recipe)
        XCTAssertEqual(recipe, try AblationRunFolder.ReferenceRecipe(Self.map4Recipe))
        XCTAssertEqual(recipe.corpusID, "20260704-215145-op24Gp")
        XCTAssertEqual(recipe.positions, 16384)
        XCTAssertEqual(recipe.sampleSeed, 4_994_007_455_408_931_121)
        for (key, value) in [("sample_stream", "other.stream" as Any), ("rng_stream_derivation", "v2"),
                             ("positions_per_game", 2), ("used", 100), ("sample_seed", "-1"), ("source", "test_sets")] {
            var changed = Self.map4Recipe
            changed[key] = value
            XCTAssertThrowsError(try AblationRunFolder.ReferenceRecipe(changed), key)
        }
        // Maps 1-3 recorded `used: true` (the count was checked, then
        // replaced by the flag).
        var legacy = Self.map4Recipe
        legacy["used"] = true
        XCTAssertEqual(try AblationRunFolder.ReferenceRecipe(legacy), recipe)
        legacy["used"] = false
        XCTAssertThrowsError(try AblationRunFolder.ReferenceRecipe(legacy))
        // A schema-2 recipe's encoding and digest are kept for the check.
        var schema2 = Self.map4Recipe
        schema2["encoding"] = "basic25"
        schema2["positions_sha256"] = "abc"
        let recorded = try AblationRunFolder.ReferenceRecipe(schema2)
        XCTAssertEqual(recorded.encoding, .basic25)
        XCTAssertEqual(recorded.positionsSHA256, "abc")
        XCTAssertNil(recipe.encoding)
        schema2["encoding"] = "basic99"
        XCTAssertThrowsError(try AblationRunFolder.ReferenceRecipe(schema2))
        let url = try folder()
        XCTAssertNil(try AblationRunFolder.ReferenceRecipe.recorded(runFolder: url, manifest: [:]))
        try JSONSerialization.data(withJSONObject: Self.map4Recipe).write(to: url.appendingPathComponent("reference_sample.json"))
        XCTAssertEqual(try AblationRunFolder.ReferenceRecipe.recorded(runFolder: url, manifest: [:]), recipe)
    }

    /// Protects: both legacy means layouts are read (maps 1-3's shared
    /// `means.json`, map 4's per-site bare arrays), a schema-2 `SiteMeans`
    /// file is not taken for a legacy array, and the comparison flags a
    /// difference above 1e-3 of the site's mean |value|.
    /// Fails if: a layout is missed (no comparison recorded), provenance
    /// means are compared as legacy, or the threshold is absolute.
    func testLegacyMeansAreReadAndComparedAgainstTheThreshold() throws {
        let url = try folder()
        let passes = url.appendingPathComponent("passes")
        try JSONSerialization.data(withJSONObject: [0.5, -2.0, 4.0]).write(to: AblationRunFolder.meansURL(passes, site: "stem"))
        try JSONSerialization.data(withJSONObject: ["block0.mid": [1.0, 2.0]]).write(to: url.appendingPathComponent("means.json"))
        try JSONEncoder().encode(AblationRunFolder.SiteMeans(site: "tower", referencePositionsSHA256: "p", modelFileSHA256: "f",
                                                             values: [1]))
            .write(to: AblationRunFolder.meansURL(passes, site: "tower"))
        XCTAssertEqual(try AblationRunFolder.legacyMeans(runFolder: url, site: "stem"), [0.5, -2.0, 4.0])
        XCTAssertEqual(try AblationRunFolder.legacyMeans(runFolder: url, site: "block0.mid"), [1.0, 2.0])
        XCTAssertNil(try AblationRunFolder.legacyMeans(runFolder: url, site: "tower"))
        XCTAssertNil(try AblationRunFolder.legacyMeans(runFolder: url, site: "value.conv"))

        // Mean |value| 2.1667: the threshold is 0.0021667.
        let close = try AblationRunFolder.MeansComparison.compare(regenerated: [0.5, -2.0, 4.0], legacy: [0.5, -2.002, 4.0])
        XCTAssertTrue(close.reproduced)
        let far = try AblationRunFolder.MeansComparison.compare(regenerated: [0.5, -2.0, 4.0], legacy: [0.5, -2.003, 4.0])
        XCTAssertFalse(far.reproduced)
        XCTAssertEqual(far.threshold, 1e-3 * 6.5 / 3, accuracy: 1e-12)
        XCTAssertThrowsError(try AblationRunFolder.MeansComparison.compare(regenerated: [1], legacy: [1, 2]))
    }

    /// Protects: means regenerated from a recipe reproduce means reduced on
    /// the same sample (the flag stays clear), and a recipe with another
    /// seed draws other positions and fails the threshold.
    /// Fails if: the regeneration ignores the recipe's seed (both would
    /// match), or the comparison cannot see a different sample.
    func testRegeneratedMeansReproduceTheirRecipeAndAnotherSeedFails() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        let root = try folder()
        var games: [GameRecord] = []
        var lcg: UInt64 = 0x5EED_0000_0000_0002
        for gameIndex in 0..<24 {
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < 30 + gameIndex {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                let move = legal[Int((lcg >> 33) % UInt64(legal.count))]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            games.append(GameRecord(moves: moves, outcome: .draw, terminationReason: .maxPlies))
        }
        let corpus = try GameCorpus.create(name: "means-recipe", comment: "AblationAnalysisProductTests",
                                           shardSoftLimitBytes: 4096, parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        for game in games { try corpus.append(game) }
        try corpus.seal()

        let arch = NetworkArchitecture(
            inputEncoding: .basic25, channels: 8, numBlocks: 1, stemConvKernelSize: 3,
            activationFunction: .silu, blockActivationStyle: .pre, blockSkipMerge: .cleanAdd,
            blockUseRezero: false, rezeroAlphaInit: 1, blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .none, blockSeReductionRatio: 4, policyHeadStyle: .simpleConv, policyPreConvChannels: 8,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 2, valueHeadHiddenUnits: 8, computeDataType: .float32)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 11),
                                       ablationSites: true, ablationSiteFilter: ["stem"])
        func means(seed: UInt64) throws -> [Float] {
            let sample = try EngramAnalysisPositions.corpus(directory: corpus.directory, requested: games.count, sampleSeed: seed)
            XCTAssertEqual(sample.count, games.count)
            return try XCTUnwrap(try AblationMapCLI.collectMeans(network: network, sample: sample, encoding: arch.inputEncoding,
                                                            chunk: AblationMapCLI.referenceChunkPositions)[.stem])
        }
        let legacy = try means(seed: 4_994_007_455_408_931_121)
        XCTAssertTrue(try AblationRunFolder.MeansComparison.compare(regenerated: try means(seed: 4_994_007_455_408_931_121),
                                                                    legacy: legacy).reproduced)
        XCTAssertFalse(try AblationRunFolder.MeansComparison.compare(regenerated: try means(seed: 4_994_007_455_408_931_122),
                                                                     legacy: legacy).reproduced)
    }
}
