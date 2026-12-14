import XCTest
@testable import DrewsChessMachine

/// The browser's live pass (`AblationLivePass`): it runs only on the run's
/// own model, and scores the puzzle the run scored.
final class AblationLivePassTests: XCTestCase {

    /// A small plain model file (3 blocks × 32 channels), with its SHA-256.
    private static func modelFile(directory: URL) async throws -> (url: URL, sha256: String) {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        try arch.validate()
        let built = arch
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: built, initialization: .seeded(initSeed: 5)) }
        let data = try SafetensorsModelIO.encode(
            modelID: "20261214-1-LIVE", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "live pass"),
            weights: try await network.exportWeights(), architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = directory.appendingPathComponent("live.safetensors")
        try data.write(to: url, options: .withoutOverwriting)
        return (url, try AblationRunFolder.fileSHA256(at: url))
    }

    private func runFolder(model: URL, sha256: String, in root: URL, name: String) throws -> URL {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        let manifest: [String: Any] = [
            "schema": 2, "methods": ["zero"], "sites": [["id": "stem", "units": 32]], "units": ["stem.ch000"],
            "model_path": model.path, "model_id": "20261214-1-LIVE", "model_file_sha256": sha256, "build": 1,
            "set": ["id": "s", "fingerprint_sha256": "f", "puzzles": 1]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
        return url
    }

    /// Protects: the live pass loads the run's model only when the file at
    /// the manifest's path is still the run's (its whole-file SHA-256), and
    /// refuses a changed or missing file instead of showing another model's
    /// moves as the run's.
    /// Fails if: the hash check is skipped, or a missing file falls back to
    /// anything.
    func testTheLivePassRefusesAModelWhoseHashDiffers() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("AblationLivePassTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let (model, sha256) = try await Self.modelFile(directory: root)
        let matching = try runFolder(model: model, sha256: sha256, in: root, name: "matching")
        let loadedID = try await runOffTheCooperativePool { try AblationLivePass.loadRunModel(runFolder: matching).file.modelID }
        XCTAssertEqual(loadedID, "20261214-1-LIVE")

        let changed = try runFolder(model: model, sha256: String(repeating: "0", count: 64), in: root, name: "changed")
        do {
            _ = try await runOffTheCooperativePool { try AblationLivePass.loadRunModel(runFolder: changed).file.modelID }
            XCTFail("a model whose hash differs from the run's was loaded")
        } catch AblationLivePass.LivePassError.refused(let reason) {
            XCTAssertTrue(reason.contains("no longer the run's model"), reason)
        }

        let missing = try runFolder(model: root.appendingPathComponent("gone.safetensors"), sha256: sha256, in: root, name: "missing")
        do {
            _ = try await runOffTheCooperativePool { try AblationLivePass.loadRunModel(runFolder: missing).file.modelID }
            XCTFail("a missing model was not refused")
        } catch AblationLivePass.LivePassError.refused(let reason) {
            XCTAssertTrue(reason.contains("missing"), reason)
        }
    }

    /// Protects: the puzzle the live pass rebuilds from `puzzles.json` is
    /// the probe the set parser built (position, accepted moves, category,
    /// name), so the live result is for the puzzle the run scored.
    /// Fails if: the FEN, moves or category are read from anything but the
    /// index's own fields, or a promotion move loses its piece.
    func testTheRebuiltPuzzleIsTheSetParsersProbe() throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "lichess_probes_200", withExtension: "json"))
        let parsed = try LichessProbeData.parseProbeSet(jsonData: Data(contentsOf: url))
        let puzzles = AblationMapCLI.summaryPuzzles(parsed.testSet.probes, metadata: parsed.metadata)
        let set = AblationRunFolder.SetIdentity(
            id: parsed.testSet.id, fingerprintSHA256: parsed.testSet.fingerprintSHA256, puzzles: puzzles.count,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(puzzles))
        let index = AblationRunFolder.PuzzleIndex(probes: parsed.testSet.probes, metadata: parsed.metadata, set: set)
        for (entry, probe) in zip(index.puzzles, parsed.testSet.probes) {
            let rebuilt = try AblationLivePass.probe(entry)
            XCTAssertEqual(rebuilt.name, probe.name)
            XCTAssertEqual(rebuilt.category, probe.category)
            XCTAssertEqual(rebuilt.acceptable, probe.acceptable)
            XCTAssertEqual(FENParser.fen(from: rebuilt.state), FENParser.fen(from: probe.state))
        }
    }
}
