import SwiftUI
import XCTest
@testable import DrewsChessMachine

/// Compare (`AblationCompare`, S1) and export (`AblationExport`, S2;
/// validation V-S1/S2), on records in the map's own format.
final class AblationCompareExportTests: XCTestCase {

    private func record(solved: [UInt8], probability: [Double]) throws -> AblationPassRecord {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        var record = AblationPassRecord(classes: 3)
        for (s, p) in zip(solved, probability) {
            try record.append(ProbeResult(
                probe: probe, topMoves: [], expectedRank: s == 1 ? 1 : 3, expectedProb: Float(p),
                legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                valueWDL: (0.5, 0.3, 0.2), verdict: s == 1 ? .correctAndConfident : .wrong))
        }
        return record
    }

    private func randomRecord(seed: UInt64, count: Int) throws -> AblationPassRecord {
        var random = DCMRandom(seed: seed)
        var solved: [UInt8] = []
        var probability: [Double] = []
        for _ in 0..<count {
            let s: UInt8 = random.nextBounded(2) == 1 ? 1 : 0
            solved.append(s)
            probability.append(s == 1 ? 0.5 + Double(random.nextBounded(50)) / 100 : 0.01 + Double(random.nextBounded(40)) / 100)
        }
        return try record(solved: solved, probability: probability)
    }

    /// Protects: a pass compared with itself differs nowhere (V-S1).
    /// Fails if: the paired difference subtracts the wrong intact pass or
    /// mixes sides.
    func testAUnitComparedWithItselfIsAllZeros() throws {
        let intact = try randomRecord(seed: 1, count: 300), ablated = try randomRecord(seed: 2, count: 300)
        let side = AblationCompare.Side(label: "u", intact: intact, ablated: ablated)
        let result = try AblationCompare.compare(side, side)
        XCTAssertEqual(result.aWorse, 0)
        XCTAssertEqual(result.bWorse, 0)
        XCTAssertEqual(result.meanSolveDifference, 0)
        XCTAssertEqual(result.meanNLLDifference, 0)
        XCTAssertEqual(result.nllWilcoxonP, 1)
        XCTAssertTrue(result.largest.isEmpty)
    }

    /// Protects: a two-checkpoint compare (each side against its own intact
    /// pass) equals the paired difference computed here on the CPU from
    /// the four records (V-S1).
    /// Fails if: a side's effect ignores its own intact pass (two
    /// checkpoints have different intact passes), or a sign is flipped.
    func testATwoCheckpointCompareEqualsTheCPUPairedDifference() throws {
        let count = 400
        let intactA = try randomRecord(seed: 11, count: count), ablatedA = try randomRecord(seed: 12, count: count)
        let intactB = try randomRecord(seed: 21, count: count), ablatedB = try randomRecord(seed: 22, count: count)
        let result = try AblationCompare.compare(AblationCompare.Side(label: "A", intact: intactA, ablated: ablatedA),
                                                 AblationCompare.Side(label: "B", intact: intactB, ablated: ablatedB))
        var aWorse = 0, bWorse = 0, solveSum = 0
        var nll: [Double] = []
        for i in 0..<count {
            let solve = (Int(ablatedA.solved[i]) - Int(intactA.solved[i])) - (Int(ablatedB.solved[i]) - Int(intactB.solved[i]))
            if solve < 0 { aWorse += 1 }
            if solve > 0 { bWorse += 1 }
            solveSum += solve
            nll.append((Double(ablatedA.nll[i]) - Double(intactA.nll[i])) - (Double(ablatedB.nll[i]) - Double(intactB.nll[i])))
        }
        XCTAssertEqual(result.aWorse, aWorse)
        XCTAssertEqual(result.bWorse, bWorse)
        XCTAssertEqual(result.meanSolveDifference, Double(solveSum) / Double(count), accuracy: 1e-15)
        XCTAssertEqual(result.meanNLLDifference, nll.reduce(0, +) / Double(count), accuracy: 1e-12)
        XCTAssertEqual(result.nllWilcoxonP, AblationSummary.wilcoxonSignedRankP(nll), accuracy: 1e-15)
        let largest = try XCTUnwrap(result.largest.first)
        XCTAssertEqual(abs(largest.nllDifference), nll.map(abs).max() ?? 0, accuracy: 1e-15)
        XCTAssertEqual(result.largest.count, AblationCompare.largestListed)
    }

    /// Protects: networks that are not one lineage are compared on
    /// whole-network outcomes only (S1), and two runs of the same model on
    /// unit passes; runs of different sets are refused.
    /// Fails if: unit passes of unrelated networks are paired (channel k
    /// of one is not channel k of the other).
    func testTheScopeFollowsTheModelsLineage() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("AblationCompareExportTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        func run(_ name: String, model: String, set: String) throws -> URL {
            let url = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
            let manifest: [String: Any] = [
                "schema": 2, "methods": ["zero"], "sites": [["id": "stem", "units": 1]], "units": ["stem.ch000"],
                "model_path": root.appendingPathComponent("\(model).safetensors").path, "model_id": model,
                "model_file_sha256": "sha-\(model)", "set": ["id": "s", "fingerprint_sha256": set, "puzzles": 10]]
            try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("manifest.json"))
            return url
        }
        let a = try run("a", model: "m1", set: "s1"), sameModel = try run("b", model: "m1", set: "s1")
        let otherModel = try run("c", model: "m2", set: "s1"), otherSet = try run("d", model: "m1", set: "s2")
        XCTAssertEqual(try AblationCompare.scope(runA: a, runB: sameModel), .units)
        guard case .wholeNetworkOnly(let reason) = try AblationCompare.scope(runA: a, runB: otherModel) else {
            return XCTFail("two models whose lineage cannot be read must not pair unit passes")
        }
        XCTAssertTrue(reason.contains("lineage"), reason)
        XCTAssertThrowsError(try AblationCompare.scope(runA: a, runB: otherSet))
    }

    /// An RFC 4180 reader for the test: quoted fields, doubled quotes, CRLF.
    private func readCSV(_ data: Data) throws -> AblationExport.Table {
        let text = String(decoding: data, as: UTF8.self)
        var rows: [[String]] = []
        var row: [String] = []
        var field = ""
        var quoted = false
        var characters = Array(text)[...]
        while let c = characters.popFirst() {
            if quoted {
                if c == "\"" {
                    if characters.first == "\"" { field.append("\""); characters.removeFirst() } else { quoted = false }
                } else {
                    field.append(c)
                }
            } else if c == "\"" {
                quoted = true
            } else if c == "," {
                row.append(field); field = ""
            } else if c == "\r\n" || c == "\n" {
                row.append(field); field = ""
                rows.append(row); row = []
            } else {
                field.append(c)
            }
        }
        XCTAssertTrue(field.isEmpty && row.isEmpty, "the file ends with a line end")
        let header = try XCTUnwrap(rows.first)
        return AblationExport.Table(header: header, rows: Array(rows.dropFirst()))
    }

    /// Protects: an exported CSV re-reads equal to its table — commas,
    /// quotes, line ends (LF, CR, and CRLF inside a field) and empty fields
    /// included (V-S2) — and a ragged
    /// table is refused rather than written misaligned.
    /// Fails if: a field with a comma, quote or line end is written
    /// unquoted (a CRLF is one Swift Character, so a Character scan misses
    /// it), quotes are not doubled, or a short row is padded silently.
    func testAnExportedCSVReReadsEqualToItsTable() throws {
        let table = AblationExport.Table(
            header: ["unit", "note", "value"],
            rows: [["block2.state.ch011", "promotion, mostly", "-0.0123"], ["a\"b", "line\nbreak", ""], ["", "", "1e-300"],
                   ["first\r\nsecond", "cr\ronly", "x"]])
        XCTAssertEqual(try readCSV(try AblationExport.csv(table)), table)
        // A real table: a profile built from stored cells.
        let cells = [
            AblationSummary.Cell(kind: "tag", key: "fork", puzzles: 40, intactSolved: 20, solved: 18, lost: 3, gained: 1,
                                 deltaSolveRate: -0.05, mcnemarP: 0.625, meanDeltaNLL: 0.01, small: false, q: 0.9, flagged: false),
        ]
        let contrasts = [AblationSummary.Contrast(kind: "tag", key: "fork", contrast: -0.04, p: 0.2, q: 0.4, flagged: false)]
        let profile = AblationThemeTables.profileTable(AblationThemeTables.profile(cells: cells, contrasts: contrasts))
        XCTAssertEqual(try readCSV(try AblationExport.csv(profile)), profile)
        XCTAssertEqual(Double(profile.rows[0][8]), -0.04, "numbers keep full precision")
        XCTAssertThrowsError(try AblationExport.csv(AblationExport.Table(header: ["a", "b"], rows: [["only one"]])))
    }

    /// Protects: a view exports as a PNG image (V-S2).
    /// Fails if: the renderer returns nothing or the data is not a PNG.
    @MainActor
    func testAViewExportsAsPNG() throws {
        let data = try AblationExport.png(AblationProfileBarView(count: 3, largest: 4, color: .orange, growsLeft: true).padding())
        XCTAssertEqual(Array(data.prefix(8)), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationCompareExportTests-\(UUID().uuidString).png")
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        try FileSafety.publishOrReplace(data, at: url, inspectedIdentity: nil)
        XCTAssertEqual(try Data(contentsOf: url), data)
    }

    /// Protects: theme columns follow the plan's groups (tactics, mates,
    /// phases, endgame kinds, lengths, rating bands) with Lichess's
    /// outcome tags apart, phases and lengths in their natural order and
    /// bands by rating; categories are not columns.
    /// Fails if: a mate pattern or an endgame kind is counted as a tactic,
    /// or bands sort as text ("400-799" after "2800-3199").
    func testThemeColumnsAreGroupedAndOrdered() {
        let themes = ["fork", "mateIn2", "arabianMate", "mate", "rookEndgame", "endgame", "opening", "long", "oneMove", "crushing"]
            .map { AblationTheme(kind: "tag", key: $0) }
            + ["2800-3199", "400-799", "1200-1599"].map { AblationTheme(kind: "rating", key: $0) }
            + [AblationTheme(kind: "category", key: "lichessFork")]
        let columns = AblationThemeGroup.columns(themes)
        XCTAssertEqual(columns.map(\.group), [.tactics, .mates, .phases, .endgameKinds, .lengths, .outcomes, .ratingBands])
        XCTAssertEqual(columns[1].themes.map(\.key), ["arabianMate", "mate", "mateIn2"])
        XCTAssertEqual(columns[2].themes.map(\.key), ["opening", "endgame"])
        XCTAssertEqual(columns[4].themes.map(\.key), ["oneMove", "long"])
        XCTAssertEqual(columns[6].themes.map(\.key), ["400-799", "1200-1599", "2800-3199"])
    }
}
