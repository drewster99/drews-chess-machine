import XCTest
@testable import DrewsChessMachine

/// A6 on solved puzzles (completion plan C2): `--saliency-select` picks which
/// of production's puzzles the run draws from, the manifest records it, and
/// the card reader reads it — including manifests written before the option,
/// which drew missed puzzles only.
final class SaliencySelectionTests: XCTestCase {
    private func parse(_ extra: [String]) throws -> SaliencyCLI.Options {
        try SaliencyCLI.Options.parse([SaliencyCLI.flag, "/m.safetensors", SaliencyCLI.outFlag, "/out"] + extra)
    }

    /// Protects: missed puzzles stay the default, so every earlier command
    /// line keeps measuring what it measured.
    /// Fails if: the default selection changes or the flag is required.
    func testMissedIsTheDefaultAndSolvedIsSelectable() throws {
        XCTAssertEqual(try parse([]).selection, .missed)
        XCTAssertEqual(try parse([SaliencyCLI.selectFlag, "solved"]).selection, .solved)
        XCTAssertEqual(try parse([SaliencyCLI.selectFlag, "missed"]).selection, .missed)
    }

    /// Protects: an unknown selection and a selection on the pilot (which
    /// runs the whole set) are usage errors, never silently ignored.
    /// Fails if: either parses.
    func testAnUnknownSelectionAndASelectionOnThePilotAreRefused() {
        XCTAssertThrowsError(try parse([SaliencyCLI.selectFlag, "all"]))
        XCTAssertThrowsError(try parse([SaliencyCLI.selectFlag, "solved", SaliencyCLI.pilotFlag]))
    }

    /// Protects: the card reader takes the recorded selection, and a manifest
    /// without one (written before the option existed) as missed puzzles.
    /// Fails if: a solved run reads as missed, or an older manifest fails
    /// to decode.
    func testTheManifestCarriesTheSelectionAndOlderManifestsReadAsMissed() throws {
        let base: [String: Any] = ["schema": SaliencyCLI.schema, "build": 12, "git": "g", "model_file_sha256": "aaaa",
                                   "set_fingerprint_sha256": "ffff", "puzzles": 2, "trunk_only": false]
        var solved = base
        solved["puzzle_selection"] = "solved"
        let decoder = JSONDecoder()
        let older = try decoder.decode(SaliencyProduct.Manifest.self, from: JSONSerialization.data(withJSONObject: base))
        XCTAssertEqual(older.selection, .missed)
        let newer = try decoder.decode(SaliencyProduct.Manifest.self, from: JSONSerialization.data(withJSONObject: solved))
        XCTAssertEqual(newer.selection, .solved)
        var unknown = base
        unknown["puzzle_selection"] = "everything"
        XCTAssertThrowsError(try decoder.decode(SaliencyProduct.Manifest.self,
                                                from: JSONSerialization.data(withJSONObject: unknown)))
    }

    /// Protects: the draw takes solved or missed puzzles as asked, and only
    /// those with a margin.
    /// Fails if: the selection is ignored or inverted, or a puzzle without a
    /// rival (non-finite margin) is drawn.
    func testCandidatesAreTheSelectedPuzzlesWithAMargin() {
        let solved: [UInt8] = [1, 0, 1, 0, 1]
        let margins: [Float] = [0.5, -0.2, .nan, 1.0, .infinity]
        XCTAssertEqual(SaliencyCLI.candidatePuzzles(solved: solved, frozenMargins: margins, selection: .solved), [0])
        XCTAssertEqual(SaliencyCLI.candidatePuzzles(solved: solved, frozenMargins: margins, selection: .missed), [1, 3])
    }

    // MARK: - Cards

    private func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("SaliencySelectionTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    /// One saliency line for puzzle `index`, written by the command's own
    /// writer (`SaliencySummary.puzzleLine`).
    private func line(index: Int) throws -> Data {
        let state = try FENParser.parse("r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        let accepted = try XCTUnwrap(LichessProbeData.parseUCI("c3d5"))
        let probe = TacticalProbe(name: "p\(index)", shortDescription: "p", category: .lichessFork, state: state, acceptable: [accepted])
        let rival = try XCTUnwrap(MoveGenerator.legalMoves(for: state).first { $0.uci == "a2a3" })
        let target = try XCTUnwrap(SaliencyCLI.target(index: index, probe: probe,
                                                      rival: UInt16(PolicyEncoding.policyIndex(rival, currentPlayer: .white)),
                                                      encoding: .basic30))
        let values = [Double?](repeating: 0.1, count: 64)
        let maps = SaliencyCLI.Maps(occlusionBaseline: 1, editBaseline: 1, occlusion: values, edits: values,
                                    editStatus: Array(repeating: .empty, count: 64), gradientTimesInput: values, wholeBoard: 0,
                                    gradientMargin: 1, gradientSolved: true, continuousPlaneGradient: 0,
                                    continuousPlaneFiniteDifference: 0, solutionPolicyIndex: target.accepted[0].policyIndex)
        let object = SaliencySummary.puzzleLine(target: target, trained: maps, random: maps, productionFrozen: 0.5, themes: [],
                                                rating: nil, encoding: .basic30)
        return try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) + Data([0x0A])
    }

    private func writeRun(in root: URL, name: String, build: Int, selection: SaliencyPuzzleSelection, puzzle: Int) throws {
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        try writeJSON(["schema": SaliencyCLI.schema, "build": build, "git": "g", "model_file_sha256": "aaaa",
                       "set_fingerprint_sha256": "ffff", "puzzles": 1, "trunk_only": false, "occlusion": "zeroed",
                       "puzzle_selection": selection.rawValue], to: url.appendingPathComponent("manifest.json"))
        try line(index: puzzle).write(to: url.appendingPathComponent("puzzles.jsonl"))
        try writeJSON(["sanity_check": ["passed": true], "finite_difference": ["passed": true],
                       "fp32_vs_production": ["within_bound": true]], to: url.appendingPathComponent("summary.json"))
    }

    /// Protects: a missed-puzzle run and a solved-puzzle run of the same
    /// model and set are chosen each on its own, so the puzzle card finds a
    /// puzzle in whichever run measured it.
    /// Fails if: one lookup chooses across both selections (the newer solved
    /// run would hide the older missed run's puzzles: "not this one").
    func testANewerSolvedRunDoesNotHideTheMissedRunsPuzzles() throws {
        let root = try folder()
        try writeRun(in: root, name: "missed", build: 10, selection: .missed, puzzle: 3)
        try writeRun(in: root, name: "solved", build: 20, selection: .solved, puzzle: 5)
        let subject = AblationInsightProducts.Subject(modelFileSHA256: "aaaa", modelID: "m", trainerStep: 100, setID: "s",
                                                      setFingerprintSHA256: "ffff", puzzles: 10)
        let products = AblationInsightProducts.discover(root: root, subject: subject)
        XCTAssertEqual(products.saliency.located?.folder.lastPathComponent, "missed")
        XCTAssertEqual(products.solvedSaliency.located?.folder.lastPathComponent, "solved")
        let part = AblationCardSources.Part<AblationInsightProducts>.value(products)
        XCTAssertEqual(AblationPuzzleCard.saliencyMaps(puzzle: 3, products: part).maps.count, 3)
        XCTAssertEqual(AblationPuzzleCard.saliencyMaps(puzzle: 5, products: part).maps.count, 3)
        let neither = AblationPuzzleCard.saliencyMaps(puzzle: 7, products: part)
        XCTAssertTrue(neither.maps.isEmpty)
        guard case .notAvailable(let reason) = neither.field else { return XCTFail("puzzle 7 was measured by neither run") }
        XCTAssertTrue(reason.contains("missed puzzles") && reason.contains("solved puzzles"), reason)
    }
}
