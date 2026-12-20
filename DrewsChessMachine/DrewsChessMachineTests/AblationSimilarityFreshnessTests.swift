import XCTest
@testable import DrewsChessMachine

/// Whether a similarity file is current (`AblationSimilarity.staleRecords`
/// against a `RecordReference`): with the run's model, its header's record
/// list is compared with the writer's own list (`AblationRunFolder.recordedPasses`
/// → `writerUnits` → `writerRecordFiles`, what `--ablation-similarity` would
/// read now); without the model file, the folder-only rule runs and a file it
/// accepts is labeled. Every folder is a temporary one this test writes; no
/// network is built (CPU only).
final class AblationSimilarityFreshnessTests: XCTestCase {

    private static let rows = 40
    private static let refusal = "refused by this build"

    /// stem.ch000 takes both methods; stem.ch001 is refused mean ablation by
    /// this build (as a gated Engram branch's whole-branch mean is).
    private static let units: [AblationMapCLI.Unit] = [
        .init(name: "stem.ch000", site: .stem, index: 0, members: nil, meanRefusal: nil),
        .init(name: "stem.ch001", site: .stem, index: 1, members: nil, meanRefusal: refusal),
    ]

    private func folder() throws -> (run: URL, passes: URL) {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AblationSimilarityFreshnessTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let passes = url.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: false)
        return (url, passes)
    }

    /// A real pass record of `rows` puzzles (the writer's list is built from
    /// `recordedPasses`, which validates the intact record).
    private func writeRecord(_ url: URL, solvedEvery modulus: Int = 2) throws {
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        var record = AblationPassRecord(classes: 3)
        for i in 0..<Self.rows {
            let solved = i % modulus == 0
            try record.append(ProbeResult(
                probe: probe, topMoves: [], expectedRank: solved ? 1 : 3, expectedProb: solved ? 0.6 : 0.1,
                legalCount: 20, legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                valueWDL: (0.5, 0.3, 0.2), verdict: solved ? .correctAndConfident : .wrong))
        }
        try record.encoded().write(to: url)
    }

    /// A schema-2 map manifest running `methods` on `selected`, one site
    /// (stem), the model at `modelPath`.
    private func manifest(selected: [String], methods: [String], modelPath: String) -> [String: Any] {
        ["schema": 2, "methods": methods, "model_id": "m", "model_path": modelPath, "model_file_sha256": "m",
         "build": 1, "sites": [["id": "stem", "units": 2]], "units": selected,
         "set": ["id": "s", "fingerprint_sha256": "f", "puzzles": Self.rows]]
    }

    /// The site's intact record and agreement (inside tolerance).
    private func writeIntact(_ passes: URL) throws {
        try writeRecord(AblationRunFolder.intactRecordURL(passes, site: "stem"), solvedEvery: 1)
        try JSONSerialization.data(withJSONObject: ["site": "stem", "solve_differences": 0, "max_nll_difference": 0.0])
            .write(to: AblationRunFolder.intactAgreementURL(passes, site: "stem"))
    }

    /// A header of `method` listing `files` with their trailers as they are on disk now.
    private func header(method: AblationMapCLI.Method, listing files: [String], passes: URL) throws -> AblationSimilarity.Header {
        let records = try files.map { file in
            AblationSimilarity.Header.Record(
                file: file, sha256: try AblationRunIndex.trailer(ofRecordAt: passes.appendingPathComponent(file)))
        }
        return AblationSimilarity.Header(
            schema: AblationSimilarity.schema, method: method.rawValue, subset: .all, puzzles: Self.rows,
            puzzleRowsSHA256: AblationSimilarity.rowsDigest(Array(0..<Self.rows)), setFingerprintSHA256: "f",
            modelFileSHA256: "m", build: 1, git: "g",
            units: [.init(name: "stem.ch000", site: "stem", space: .policy, defined: true, residualDefined: true, index: 0,
                          lost: 0, gained: 0)],
            sites: [.init(site: "stem", coordinateGroup: nil)], components: [], baselines: [], clusters: [],
            records: records)
    }

    /// The writer's record list for `method` on the run in `passes` (the
    /// composition `OpenedMap.writerRecordFiles` makes once it has the model).
    private func writerFiles(_ manifest: [String: Any], passes: URL, method: AblationMapCLI.Method) throws -> [String] {
        let stored = try AblationRunFolder.StoredRun(manifest: manifest)
        let recorded = try AblationRunFolder.recordedPasses(of: stored, all: Self.units, passesURL: passes, rows: Self.rows,
                                                            classes: 3)
        let units = AblationSimilarity.writerUnits(of: recorded, runMethods: stored.methods, method: method)
        return AblationSimilarity.writerRecordFiles(units: units, method: method, intactLayout: stored.intactLayout,
                                                    passesURL: passes)
    }

    /// Protects (final review, closing, Codex second pass item 2): a mean
    /// file listing a unit this build now refuses mean ablation for (written
    /// by a build whose refusal rules differed, its record still on disk and
    /// unchanged) is refused when the model is available, naming the record.
    /// Fails if: freshness only checks the listed records' trailers and the
    /// unlisted records (the old rule: `staleRecords(…, recordFilesLeftOut:)`
    /// returns no difference for this file), or the writer's list ignores the
    /// build's refusal rules.
    func testAMeanFileListingAUnitThisBuildRefusesIsRefusedWithTheModel() throws {
        let (_, passes) = try folder()
        try writeIntact(passes)
        for file in ["stem.ch000.zero.bin", "stem.ch000.mean.bin", "stem.ch001.zero.bin", "stem.ch001.mean.bin"] {
            try writeRecord(passes.appendingPathComponent(file))
        }
        let run = manifest(selected: ["stem.ch000", "stem.ch001"], methods: ["zero", "mean"], modelPath: "/m.safetensors")
        let expected = try writerFiles(run, passes: passes, method: .mean)
        XCTAssertEqual(expected, ["stem.ch000.mean.bin", "intact.stem.bin"], "the refused unit's mean record is not read")
        let file = try header(method: .mean, listing: ["stem.ch000.mean.bin", "stem.ch001.mean.bin", "intact.stem.bin"],
                              passes: passes)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: file, method: .mean, passesFolder: passes,
                                                           against: .writerRecordFiles(expected)),
                       ["stem.ch001.mean.bin (not read by this build's writer)"])
        // The file the writer makes now is current.
        let current = try header(method: .mean, listing: expected, passes: passes)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: current, method: .mean, passesFolder: passes,
                                                           against: .writerRecordFiles(expected)), [])
    }

    /// Protects (final review, closing, Codex second pass item 3): a leftover
    /// pass of an eligible unit outside a schema-2 map's selection is not
    /// reported "recorded since" (a recompute would not read it either), while
    /// a unit the selection now includes and the file lacks still is, and a
    /// re-run record is still named.
    /// Fails if: freshness counts every unlisted record on disk as recorded
    /// since (the old rule reports `stem.ch001.zero.bin (recorded since)` here,
    /// refusing a file a recompute would reproduce byte for byte).
    func testALeftoverPassOutsideTheSelectionIsNotRecordedSince() throws {
        let (_, passes) = try folder()
        try writeIntact(passes)
        try writeRecord(passes.appendingPathComponent("stem.ch000.zero.bin"))
        try writeRecord(passes.appendingPathComponent("stem.ch001.zero.bin"))
        let narrow = manifest(selected: ["stem.ch000"], methods: ["zero"], modelPath: "/m.safetensors")
        let expected = try writerFiles(narrow, passes: passes, method: .zero)
        XCTAssertEqual(expected, ["stem.ch000.zero.bin", "intact.stem.bin"])
        let file = try header(method: .zero, listing: expected, passes: passes)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: file, method: .zero, passesFolder: passes,
                                                           against: .writerRecordFiles(expected)), [])

        // Widened: the selection now holds stem.ch001, which the file lacks.
        let widened = try writerFiles(manifest(selected: ["stem.ch000", "stem.ch001"], methods: ["zero"], modelPath: "/m.safetensors"),
                                      passes: passes, method: .zero)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: file, method: .zero, passesFolder: passes,
                                                           against: .writerRecordFiles(widened)),
                       ["stem.ch001.zero.bin (recorded since)"])

        // A pass re-run since the file was computed.
        try writeRecord(passes.appendingPathComponent("stem.ch000.zero.bin"), solvedEvery: 3)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: file, method: .zero, passesFolder: passes,
                                                           against: .writerRecordFiles(expected)),
                       ["stem.ch000.zero.bin (changed)"])
    }

    /// Protects: without the run's model file the browser applies the
    /// folder-only rule, labels a file it accepts as checked without the
    /// model, and refuses (naming the missing model file) an unlisted record
    /// of a method some unit may refuse, which only the model can classify.
    /// Fails if: a file read without the model is reported as fully checked,
    /// or the unlisted mean record is guessed either way.
    func testWithoutTheModelTheBrowserLabelsTheCheckAndRefusesWhatItCannotTell() throws {
        let (run, passes) = try folder()
        let modelPath = "/nonexistent-\(UUID().uuidString).safetensors"
        try JSONSerialization.data(withJSONObject: manifest(selected: ["stem.ch000"], methods: ["zero", "mean"],
                                                                modelPath: modelPath))
            .write(to: run.appendingPathComponent("manifest.json"))
        try writeIntact(passes)
        try writeRecord(passes.appendingPathComponent("stem.ch000.mean.bin"))
        try FileManager.default.createDirectory(at: run.appendingPathComponent("similarity"), withIntermediateDirectories: false)
        let url = AblationSimilarity.fileURL(runFolder: run, method: .mean, subset: .all)
        let matrices = AblationSimilarity.Matrices(units: [], lost: [], gained: [], defined: [], residualDefined: [],
                                                   raw: [1], residual: [1], components: [:])
        let file = try header(method: .mean, listing: ["stem.ch000.mean.bin", "intact.stem.bin"], passes: passes)
        try AblationSimilarity.encode(header: file, matrices: matrices).write(to: url)

        let checked = try AblationSimilarityModel.readChecked(runFolder: run, method: .mean)
        XCTAssertEqual(checked.basis, .withoutModel(modelPath: modelPath))
        XCTAssertTrue(checked.basis.note?.contains("checked without the model file") == true)
        XCTAssertNil(AblationSimilarity.RecordCheckBasis.writerRecordFiles.note, "the exact check carries no label")

        try writeRecord(passes.appendingPathComponent("stem.ch001.mean.bin"))
        XCTAssertThrowsError(try AblationSimilarityModel.readChecked(runFolder: run, method: .mean)) { error in
            XCTAssertTrue(error.localizedDescription.contains(modelPath), error.localizedDescription)
        }
    }
}
