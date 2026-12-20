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
}
