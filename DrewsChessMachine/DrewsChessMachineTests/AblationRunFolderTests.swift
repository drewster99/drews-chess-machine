import XCTest
@testable import DrewsChessMachine

/// A run folder as a resume and a summary rebuild read it
/// (`AblationRunFolder`): manifests of both schemas, the passes a folder's
/// records hold, identity checks, means files and record validation. Every
/// folder is a temporary one this test writes.
final class AblationRunFolderTests: XCTestCase {

    private static let rows = 40

    private func folder() throws -> (run: URL, passes: URL) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationRunFolderTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let passes = url.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: false)
        return (url, passes)
    }

    /// A record of `rows` puzzles; puzzle i is solved when `solved(i)`.
    private func record(rows: Int = AblationRunFolderTests.rows, _ solved: (Int) -> Bool) throws -> AblationPassRecord {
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

    private func write(_ record: AblationPassRecord, _ url: URL) throws {
        try record.encoded().write(to: url)
    }

    private func writeJSON(_ object: Any, _ url: URL) throws {
        try JSONSerialization.data(withJSONObject: object).write(to: url)
    }

    private static let gatedRefusal = "gate · mean(value)"

    /// stem (2 channels), block 0's branch (whole + 2 channels), a gated
    /// Engram branch's whole unit (zero only) and a value unit.
    private static let all: [AblationMapCLI.Unit] = {
        func unit(_ name: String, _ site: AblationSiteID, _ index: Int?, refusal: String? = nil) -> AblationMapCLI.Unit {
            .init(name: name, site: site, index: index, members: nil, meanRefusal: refusal ?? site.meanRefusal)
        }
        return [
            unit("stem.ch000", .stem, 0), unit("stem.ch001", .stem, 1),
            unit("block0.branch", .blockBranch(block: 0), nil),
            unit("block0.branch.ch000", .blockBranch(block: 0), 0), unit("block0.branch.ch001", .blockBranch(block: 0), 1),
            unit("engram.engram0", .engramContribution(branch: "engram0", position: 0), nil, refusal: gatedRefusal),
            unit("value.fc1.u000", .valueFC1, 0),
        ]
    }()

    private static let puzzles = (0..<rows).map {
        AblationSummary.Puzzle(category: $0 % 2 == 0 ? "fork" : "pin", rating: 1200 + $0 * 10, tags: ["fork"])
    }

    /// Records for `units` × zero and mean (mean only where allowed, unless
    /// `meanForAll`).
    private func writeRecords(_ units: [String], passes: URL, meanForAll: Bool = false) throws {
        for name in units {
            let unit = try XCTUnwrap(Self.all.first { $0.name == name })
            let methods: [AblationMapCLI.Method] = meanForAll ? [.zero, .mean] : unit.methods([.zero, .mean])
            for method in methods {
                try write(try record { $0 % 3 != 0 }, AblationRunFolder.recordURL(passes, unit: name, method: method))
            }
        }
    }

    /// Maps 1–3: schema 1, one `passes/intact.bin` for every site, key
    /// `intact_vs_production`, no recorded selection.
    private func legacySingleManifest() -> [String: Any] {
        ["schema": 1, "methods": ["zero", "mean"], "model_id": "m", "model_content_sha256": "abc",
         "sites": [["id": "stem", "units": 2], ["id": "block0.branch", "units": 2]],
         "intact_vs_production": ["solve_differences": 0], "set": ["id": "wide", "fingerprint_sha256": "f", "puzzles": Self.rows]]
    }

    // MARK: - Summary rebuild of a run made before per-site networks

    /// A schema-1 run with one intact pass rebuilds every unit its records
    /// hold, both methods. Before the fix the rebuild looked only for
    /// `intact.<site>.bin`, skipped every site and wrote empty summaries.
    func testALegacySingleIntactRunRebuildsEveryRecordedUnit() throws {
        let (run, passes) = try folder()
        let units = ["stem.ch000", "stem.ch001", "block0.branch", "block0.branch.ch000", "block0.branch.ch001"]
        try write(try record { $0 % 2 == 0 }, AblationRunFolder.singleIntactRecordURL(passes))
        try writeRecords(units, passes: passes)
        let stored = try AblationRunFolder.StoredRun(manifest: legacySingleManifest())
        XCTAssertEqual(stored.intactLayout, .single)
        let recorded = try AblationRunFolder.recordedPasses(of: stored, all: Self.all, passesURL: passes, rows: Self.rows, classes: 3)
        XCTAssertEqual(recorded.units.map(\.name), units)
        XCTAssertEqual(Set(recorded.intactBySite.keys), [.stem, .blockBranch(block: 0)])
        try AblationMapCLI.writeSummaries(units: recorded.units, methods: stored.methods, intactBySite: recorded.intactBySite,
                                          puzzles: Self.puzzles, outURL: run, passesURL: passes, classes: 3)
        let lines = try String(contentsOf: run.appendingPathComponent("units.jsonl"), encoding: .utf8)
            .split(separator: "\n")
        XCTAssertEqual(lines.count, units.count * 2)
    }

    /// A selected unit missing one of its records is an error naming it,
    /// never a rebuild with fewer units.
    func testAMissingPassRecordIsAnErrorNamingIt() throws {
        let (_, passes) = try folder()
        try write(try record { _ in true }, AblationRunFolder.singleIntactRecordURL(passes))
        try writeRecords(["stem.ch000", "stem.ch001"], passes: passes)
        try FileManager.default.removeItem(at: AblationRunFolder.recordURL(passes, unit: "stem.ch001", method: .mean))
        let stored = try AblationRunFolder.StoredRun(manifest: legacySingleManifest())
        XCTAssertThrowsError(try AblationRunFolder.recordedPasses(of: stored, all: Self.all, passesURL: passes,
                                                                   rows: Self.rows, classes: 3)) { error in
            XCTAssertTrue(error.localizedDescription.contains("stem.ch001.mean"), error.localizedDescription)
        }
    }

    /// A schema-1 single-intact run without its `intact.bin` is an error
    /// naming the file.
    func testAMissingIntactRecordIsAnError() throws {
        let (_, passes) = try folder()
        try writeRecords(["stem.ch000"], passes: passes)
        let stored = try AblationRunFolder.StoredRun(manifest: legacySingleManifest())
        XCTAssertThrowsError(try AblationRunFolder.recordedPasses(of: stored, all: Self.all, passesURL: passes,
                                                                   rows: Self.rows, classes: 3)) { error in
            XCTAssertTrue(error.localizedDescription.contains("intact.bin"), error.localizedDescription)
        }
    }

    /// Schema 2: the recorded selection; a per-site run's site whose intact
    /// pass was outside tolerance and holds no record was skipped (named,
    /// left out); a gated Engram branch's whole-branch mean record is left
    /// out with a note; a site without its intact record is an error.
    func testASchema2RunRebuildsItsSelectionAndNamesSkippedSites() throws {
        let (_, passes) = try folder()
        let selected = ["stem.ch000", "stem.ch001", "block0.branch.ch000", "engram.engram0"]
        var manifest = legacySingleManifest()
        manifest["schema"] = 2
        manifest["intact_vs_production"] = nil
        manifest["units"] = selected
        manifest["sites"] = [["id": "stem", "units": 2], ["id": "block0.branch", "units": 2], ["id": "engram.engram0", "units": 16]]
        let stored = try AblationRunFolder.StoredRun(manifest: manifest)
        XCTAssertEqual(stored.intactLayout, .perSite)
        for site in ["stem", "block0.branch", "engram.engram0"] {
            try write(try record { _ in true }, AblationRunFolder.intactRecordURL(passes, site: site))
            // stem: 1 puzzle in 40 differs from production (outside 1 in 1,000).
            try writeJSON(["site": site, "solve_differences": site == "stem" ? 1 : 0, "max_nll_difference": 0.0],
                          AblationRunFolder.intactAgreementURL(passes, site: site))
        }
        try writeRecords(["block0.branch.ch000"], passes: passes)
        try writeRecords(["engram.engram0"], passes: passes, meanForAll: true)
        let recorded = try AblationRunFolder.recordedPasses(of: stored, all: Self.all, passesURL: passes, rows: Self.rows, classes: 3)
        XCTAssertEqual(recorded.units.map(\.name), ["block0.branch.ch000", "engram.engram0"])
        XCTAssertEqual(recorded.skippedSites.count, 1)
        XCTAssertTrue(recorded.skippedSites[0].hasPrefix("stem"))
        XCTAssertTrue(recorded.notes.contains { $0.contains("engram.engram0.mean") && $0.contains(Self.gatedRefusal) })

        try FileManager.default.removeItem(at: AblationRunFolder.intactRecordURL(passes, site: "block0.branch"))
        XCTAssertThrowsError(try AblationRunFolder.recordedPasses(of: stored, all: Self.all, passesURL: passes,
                                                                   rows: Self.rows, classes: 3)) { error in
            XCTAssertTrue(error.localizedDescription.contains("intact.block0.branch.bin"), error.localizedDescription)
        }
    }

    /// A record of another set's length or another head's class count is
    /// refused even with a valid checksum.
    func testARecordOfAnotherShapeIsRefused() throws {
        let (_, passes) = try folder()
        let url = passes.appendingPathComponent("r.bin")
        try write(try record(rows: Self.rows - 1) { _ in true }, url)
        XCTAssertThrowsError(try AblationPassRecord.read(at: url, rows: Self.rows, classes: 3))
        XCTAssertNoThrow(try AblationPassRecord.read(at: url, rows: Self.rows - 1, classes: 3))
        XCTAssertThrowsError(try AblationPassRecord.read(at: url, rows: Self.rows - 1, classes: 1))
        XCTAssertThrowsError(try AblationPassRecord.read(at: passes.appendingPathComponent("none.bin"), rows: 1, classes: 3)) { error in
            XCTAssertTrue(error.localizedDescription.contains("none.bin"))
        }
    }

    // MARK: - Resume checks

    /// The model: schema 2 by the whole file's hash; schema 1 by a non-null
    /// content hash and model ID (two hashless files never match).
    func testTheModelIdentity() throws {
        let current = AblationRunFolder.ModelIdentity(fileSHA256: "file1", contentSHA256: nil, modelID: "m")
        var legacy = legacySingleManifest()
        legacy["model_content_sha256"] = NSNull()
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: legacy).requireSameModel(current), "null never matches")
        legacy["model_content_sha256"] = "abc"
        XCTAssertNoThrow(try AblationRunFolder.StoredRun(manifest: legacy).requireSameModel(
            .init(fileSHA256: "x", contentSHA256: "abc", modelID: "m")))
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: legacy).requireSameModel(
            .init(fileSHA256: "x", contentSHA256: "abc", modelID: "other")))
        var manifest = legacySingleManifest()
        manifest["schema"] = 2
        manifest["units"] = ["stem.ch000"]
        manifest["model_file_sha256"] = "file1"
        XCTAssertNoThrow(try AblationRunFolder.StoredRun(manifest: manifest).requireSameModel(current))
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: manifest).requireSameModel(
            .init(fileSHA256: "file2", contentSHA256: "abc", modelID: "m")), "same content hash, other header")
    }

    /// The set: id, fingerprint, count, and (schema 2) the breakdown
    /// fingerprint, which a change to the tags alone moves.
    func testTheSetIdentityIncludesTheBreakdown() throws {
        let breakdown = AblationRunFolder.breakdownFingerprint(Self.puzzles)
        var retagged = Self.puzzles
        retagged[0] = AblationSummary.Puzzle(category: "fork", rating: 1200, tags: ["fork", "pin"])
        XCTAssertNotEqual(AblationRunFolder.breakdownFingerprint(retagged), breakdown)
        var doubled = Self.puzzles
        doubled[0] = AblationSummary.Puzzle(category: "fork", rating: 1200, tags: ["fork", "fork"])
        XCTAssertEqual(AblationRunFolder.breakdownFingerprint(doubled), breakdown, "a repeated tag is one tag")
        var manifest = legacySingleManifest()
        manifest["schema"] = 2
        manifest["units"] = ["stem.ch000"]
        manifest["set"] = ["id": "wide", "fingerprint_sha256": "f", "puzzles": Self.rows, "breakdown_fingerprint_sha256": breakdown]
        let stored = try AblationRunFolder.StoredRun(manifest: manifest)
        let same = AblationRunFolder.SetIdentity(id: "wide", fingerprintSHA256: "f", puzzles: Self.rows,
                                                 breakdownFingerprintSHA256: breakdown)
        XCTAssertEqual(try stored.requireSameSet(same), [])
        XCTAssertThrowsError(try stored.requireSameSet(.init(
            id: "wide", fingerprintSHA256: "f", puzzles: Self.rows,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(retagged))))
        XCTAssertThrowsError(try stored.requireSameSet(.init(id: "wide", fingerprintSHA256: "g", puzzles: Self.rows,
                                                             breakdownFingerprintSHA256: breakdown)))
    }

    /// A resume may widen the selection (the union, in run order) and never
    /// narrow it; a schema-1 run cannot be resumed with passes.
    func testAResumeWidensButNeverNarrowsTheSelection() throws {
        var manifest = legacySingleManifest()
        manifest["schema"] = 2
        manifest["units"] = ["stem.ch001", "block0.branch"]
        let stored = try AblationRunFolder.StoredRun(manifest: manifest)
        let pick = { (names: [String]) in Self.all.filter { names.contains($0.name) } }
        XCTAssertThrowsError(try stored.resumedSelection(requested: pick(["stem.ch001"]), all: Self.all)) { error in
            XCTAssertTrue(error.localizedDescription.contains("block0.branch"), error.localizedDescription)
        }
        let same = try stored.resumedSelection(requested: pick(["block0.branch", "stem.ch001"]), all: Self.all)
        XCTAssertFalse(same.widened)
        let wider = try stored.resumedSelection(requested: pick(["stem.ch000", "stem.ch001", "block0.branch"]), all: Self.all)
        XCTAssertTrue(wider.widened)
        XCTAssertEqual(wider.units.map(\.name), ["stem.ch000", "stem.ch001", "block0.branch"])
        XCTAssertThrowsError(try AblationRunFolder.StoredRun(manifest: legacySingleManifest())
            .resumedSelection(requested: pick(["stem.ch000"]), all: Self.all))
    }

    /// Means are tied to their site, sample and model, with a digest of the
    /// values.
    func testMeansFilesAreTiedToTheirSampleAndModel() throws {
        let (_, passes) = try folder()
        let url = AblationRunFolder.meansURL(passes, site: "stem")
        let means = AblationRunFolder.SiteMeans(site: "stem", referencePositionsSHA256: "p", modelFileSHA256: "m",
                                                values: [0.25, -1.5, 3e-8])
        try JSONEncoder().encode(means).write(to: url)
        XCTAssertEqual(try AblationRunFolder.SiteMeans.read(at: url, site: "stem", referencePositionsSHA256: "p",
                                                            modelFileSHA256: "m"), means)
        XCTAssertThrowsError(try AblationRunFolder.SiteMeans.read(at: url, site: "stem", referencePositionsSHA256: "q",
                                                                  modelFileSHA256: "m"))
        XCTAssertThrowsError(try AblationRunFolder.SiteMeans.read(at: url, site: "stem", referencePositionsSHA256: "p",
                                                                  modelFileSHA256: "n"))
        XCTAssertThrowsError(try AblationRunFolder.SiteMeans.read(at: url, site: "tower", referencePositionsSHA256: "p",
                                                                  modelFileSHA256: "m"))
        var object = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        object["values"] = [0.25, -1.5, 4e-8]
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        XCTAssertThrowsError(try AblationRunFolder.SiteMeans.read(at: url, site: "stem", referencePositionsSHA256: "p",
                                                                  modelFileSHA256: "m"), "values changed under their digest")
    }

    /// The first difference between two intact records names the puzzle
    /// and the field; equal records have none.
    func testIntactRecordsAreComparedExactly() throws {
        let a = try record { $0 % 2 == 0 }
        XCTAssertNil(AblationRunFolder.firstDifference(a, a))
        let b = try record { $0 % 2 == 0 || $0 == 7 }
        let difference = try XCTUnwrap(AblationRunFolder.firstDifference(a, b))
        XCTAssertTrue(difference.contains("puzzle 7"), difference)
    }

    /// A companion left by an interrupted pass (exemplars or an agreement
    /// whose record never landed) is replaced; a new one is published.
    func testALeftoverCompanionIsReplaced() throws {
        let (_, passes) = try folder()
        let url = passes.appendingPathComponent("x.json")
        try AblationRunFolder.publishReplacingLeftover(Data("1".utf8), at: url)
        try AblationRunFolder.publishReplacingLeftover(Data("2".utf8), at: url)
        XCTAssertEqual(try Data(contentsOf: url), Data("2".utf8))
    }
}
