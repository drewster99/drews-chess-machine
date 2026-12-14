import CryptoKit
import XCTest
@testable import DrewsChessMachine

/// A run folder's puzzle index and solved-bit index (`AblationRunFolder.PuzzleIndex`,
/// `AblationRunIndex`; plan F0, validation V-F0). Every folder is a temporary
/// one this test writes, with records in the map's own format.
final class AblationRunIndexTests: XCTestCase {

    private func folder() throws -> (run: URL, passes: URL) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("AblationRunIndexTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        let passes = url.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: false)
        return (url, passes)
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

    /// 21 puzzles (a row of three bytes, the last one padded) and four
    /// records with different solved columns.
    private static let puzzles = 21
    private static let records: [(file: String, solved: (Int) -> Bool)] = [
        ("intact.stem.bin", { $0 % 2 == 0 }),
        ("stem.ch000.zero.bin", { $0 % 3 == 0 }),
        ("stem.ch001.zero.bin", { $0 >= 17 }),
        ("block0.branch.ch000.mean.bin", { _ in false }),
    ]

    private func writeRecords(_ passes: URL) throws {
        for (file, solved) in Self.records {
            try record(rows: Self.puzzles, solved).encoded().write(to: passes.appendingPathComponent(file))
        }
    }

    private func build(_ passes: URL, previous: AblationRunIndex? = nil, notes: [String] = [])
        throws -> (index: AblationRunIndex, counts: AblationRunIndex.BuildCounts) {
        try AblationRunIndex.build(passesURL: passes, puzzles: Self.puzzles, setFingerprintSHA256: "set",
                                   notes: notes, previous: previous)
    }

    /// Protects: each row is its record's solved column, bit for bit, in
    /// puzzle order, and rows follow the records' file-name order.
    /// Fails if: bits are packed in another order (most significant first,
    /// row-major across records), a padding bit is set, or rows are
    /// assigned to the wrong record.
    func testEachRowEqualsItsRecordsSolvedColumn() throws {
        let (_, passes) = try folder()
        try writeRecords(passes)
        let index = try build(passes).index
        XCTAssertEqual(index.header.records.map(\.file), Self.records.map(\.file).sorted())
        XCTAssertEqual(index.header.rowBytes, 3)
        XCTAssertEqual(index.rows.count, 4 * 3)
        for (file, solved) in Self.records {
            let row = try XCTUnwrap(index.row(forRecord: file))
            let stored = try AblationPassRecord.read(at: passes.appendingPathComponent(file), rows: Self.puzzles, classes: 3)
            for puzzle in 0..<Self.puzzles {
                XCTAssertEqual(AblationRunIndex.isSolved(row, puzzle: puzzle), stored.solved[puzzle] == 1, "\(file) \(puzzle)")
                XCTAssertEqual(AblationRunIndex.isSolved(row, puzzle: puzzle), solved(puzzle))
            }
            XCTAssertEqual(row[row.startIndex + 2] >> 5, 0, "\(file): padding bits must be 0")
        }
    }

    /// Protects: a record changed after indexing is caught by its checksum
    /// and exactly its row is rebuilt; unchanged rows are reused.
    /// Fails if: the index trusts a file name (a rewritten record keeps its
    /// stale row), or a rebuild re-reads every record.
    func testAChangedRecordIsDetectedAndOnlyItsRowRebuilt() throws {
        let (run, passes) = try folder()
        try writeRecords(passes)
        let first = try build(passes)
        XCTAssertEqual(first.counts, AblationRunIndex.BuildCounts(reused: 0, read: 4))
        try first.index.publish(runFolder: run, previousIdentity: nil)
        let read = try XCTUnwrap(try AblationRunIndex.read(runFolder: run))
        XCTAssertEqual(read, first.index)
        XCTAssertEqual(try read.staleRecords(in: passes), [])

        let changed = "stem.ch000.zero.bin"
        try record(rows: Self.puzzles) { $0 == 4 }.encoded().write(to: passes.appendingPathComponent(changed))
        XCTAssertEqual(try read.staleRecords(in: passes), ["\(changed) (changed since indexing)"])

        let second = try build(passes, previous: read)
        XCTAssertEqual(second.counts, AblationRunIndex.BuildCounts(reused: 3, read: 1))
        let row = try XCTUnwrap(second.index.row(forRecord: changed))
        XCTAssertEqual((0..<Self.puzzles).filter { AblationRunIndex.isSolved(row, puzzle: $0) }, [4])
        XCTAssertEqual(second.index.row(forRecord: "intact.stem.bin"), first.index.row(forRecord: "intact.stem.bin"))
        XCTAssertEqual(try second.index.staleRecords(in: passes), [])
    }

    /// Protects: a warm rebuild holds a replaced record to the class count
    /// the index already validated, as a cold build would.
    /// Fails if: only freshly read records are compared, so a one-class
    /// record replacing a three-class one is indexed beside the reused rows.
    func testAWarmRebuildRefusesARecordOfAnotherClassCount() throws {
        let (_, passes) = try folder()
        try writeRecords(passes)
        let index = try build(passes).index
        XCTAssertEqual(index.header.classes, 3)
        // A one-class record cannot come from `append(ProbeResult)` (it
        // writes W/D/L); it is written in the record format directly and
        // must decode as a valid record.
        var bytes = AblationPassRecord.magic
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
        put(UInt32(1))  // the schema-1 row layout written below
        put(UInt32(Self.puzzles))
        put(UInt32(1))
        for _ in 0..<Self.puzzles {
            put(UInt8(1))
            put(UInt16(1))
            put(Float(0.5).bitPattern)
            put(Float(0.2).bitPattern)
        }
        bytes.append(contentsOf: SHA256.hash(data: bytes))
        XCTAssertEqual(try AblationPassRecord(decoding: bytes).classes, 1)
        try bytes.write(to: passes.appendingPathComponent("stem.ch000.zero.bin"))
        XCTAssertThrowsError(try build(passes, previous: index))
    }

    /// Protects: an index publication that found no file refuses one that
    /// appeared since, instead of overwriting it.
    /// Fails if: "nothing was there" is passed on as "replace whatever is".
    func testAPublicationRefusesAFileThatAppearedSinceInspection() throws {
        let (run, passes) = try folder()
        try writeRecords(passes)
        let index = try build(passes).index
        try index.publish(runFolder: run, previousIdentity: nil)
        XCTAssertThrowsError(try index.publish(runFolder: run, previousIdentity: nil))
        let identity = try XCTUnwrap(try FileSafety.existingItem(at: AblationRunIndex.bitsURL(run))).identity
        XCTAssertNoThrow(try index.publish(runFolder: run, previousIdentity: identity))
    }

    /// Protects: added and removed records are reported, and a record of
    /// another set's size or a damaged one is refused, never indexed.
    /// Fails if: the index silently covers fewer records than the folder
    /// holds, or packs a record of the wrong length.
    func testNewGoneAndWrongRecordsAreNamed() throws {
        let (_, passes) = try folder()
        try writeRecords(passes)
        let index = try build(passes).index
        try FileManager.default.removeItem(at: passes.appendingPathComponent("stem.ch001.zero.bin"))
        try record(rows: Self.puzzles) { _ in true }.encoded().write(to: passes.appendingPathComponent("tower.ch000.zero.bin"))
        XCTAssertEqual(Set(try index.staleRecords(in: passes)),
                       ["tower.ch000.zero.bin (not indexed)", "stem.ch001.zero.bin (gone)"])
        try record(rows: Self.puzzles + 1) { _ in true }.encoded().write(to: passes.appendingPathComponent("value.fc1.u000.zero.bin"))
        XCTAssertThrowsError(try build(passes))
        try FileManager.default.removeItem(at: passes.appendingPathComponent("value.fc1.u000.zero.bin"))
        var damaged = try record(rows: Self.puzzles) { _ in true }.encoded()
        damaged[20] ^= 1
        try damaged.write(to: passes.appendingPathComponent("value.fc1.u001.zero.bin"))
        XCTAssertThrowsError(try build(passes))
    }

    /// Protects: a damaged index file is refused, not read as rows.
    /// Fails if: the checksum is not verified on read.
    func testADamagedIndexIsRefused() throws {
        let (run, passes) = try folder()
        try writeRecords(passes)
        try build(passes, notes: ["schema 1: no breakdown fingerprint"]).index.publish(runFolder: run, previousIdentity: nil)
        XCTAssertEqual(try AblationRunIndex.read(runFolder: run)?.header.notes, ["schema 1: no breakdown fingerprint"])
        let url = AblationRunIndex.bitsURL(run)
        var data = try Data(contentsOf: url)
        data[data.count - 40] ^= 0x10
        try data.write(to: url)
        XCTAssertThrowsError(try AblationRunIndex.read(runFolder: run))
    }

    /// Protects: a crash after staging and before publication leaves no
    /// file under the final name (a reader then sees no index, never a
    /// partial one), and the next publication succeeds beside the leftover.
    /// Fails if: the index is written in place under its final name, or a
    /// leftover staging file blocks the next index.
    func testAStagedFileIsNeverVisibleUnderTheFinalName() throws {
        let (run, passes) = try folder()
        try writeRecords(passes)
        let index = try build(passes).index
        try FileManager.default.createDirectory(at: AblationRunIndex.indexFolderURL(run), withIntermediateDirectories: false)
        // What a crash between staging and the rename leaves: the staged
        // bytes under a temporary sibling name only.
        let staged = FileSafety.temporarySibling(of: AblationRunIndex.bitsURL(run))
        try index.encoded().write(to: staged)
        XCTAssertNil(try AblationRunIndex.read(runFolder: run))
        try index.publish(runFolder: run, previousIdentity: nil)
        XCTAssertEqual(try AblationRunIndex.read(runFolder: run), index)
        // A normal publication leaves only its own file behind.
        let fresh = try folder().run
        try index.publish(runFolder: fresh, previousIdentity: nil)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: AblationRunIndex.indexFolderURL(fresh).path),
                       ["solved.bits"])
    }

    /// Protects: an index command never runs beside a map writing the same
    /// folder, and refuses a folder that holds no run.
    /// Fails if: the lock is not taken, or taken by waiting.
    func testTheRunLockIsRefusedWhileAMapHoldsIt() throws {
        let (run, _) = try folder()
        XCTAssertThrowsError(try AblationRunFolder.lockExistingRun(run)) { error in
            guard case AblationRunFolder.FolderError.missing = error else { return XCTFail("\(error)") }
        }
        let map = try FileSafety.createNewFileHoldingExclusiveLock(at: run.appendingPathComponent(".lock"))
        XCTAssertThrowsError(try AblationRunFolder.lockExistingRun(run)) { error in
            XCTAssertEqual(error as? AblationRunFolder.FolderError, .inUse(run.path))
        }
        try map.handle.close()
        let held = try AblationRunFolder.lockExistingRun(run)
        try held.close()
    }

    // MARK: - puzzles.json

    /// The bundled 200 set's file as JSON.
    private func bundledSetObject() throws -> [String: Any] {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "lichess_probes_200", withExtension: "json"))
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    private func identity(_ parsed: LichessProbeData.ParsedProbeSet) -> AblationRunFolder.SetIdentity {
        let puzzles = AblationMapCLI.summaryPuzzles(parsed.testSet.probes, metadata: parsed.metadata)
        return AblationRunFolder.SetIdentity(
            id: parsed.testSet.id, fingerprintSHA256: parsed.testSet.fingerprintSHA256, puzzles: puzzles.count,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(puzzles))
    }

    /// Protects: `puzzles.json` rows are the set file's puzzles in file
    /// order (the order every record's rows follow), and a set with two
    /// puzzles swapped is refused by its fingerprint before any index is
    /// written for it.
    /// Fails if: the index reorders puzzles (sorted by id, say), or the set
    /// check accepts a reordered file.
    func testPuzzleRowsFollowTheSetFileAndASwapIsRefused() throws {
        var object = try bundledSetObject()
        let data = try JSONSerialization.data(withJSONObject: object)
        let parsed = try LichessProbeData.parseProbeSet(jsonData: data)
        let set = identity(parsed)
        let index = AblationRunFolder.PuzzleIndex(probes: parsed.testSet.probes, metadata: parsed.metadata, set: set)
        let fileIDs = try XCTUnwrap(object["puzzles"] as? [[String: Any]]).map { $0["id"] as? String }
        XCTAssertEqual(index.puzzles.map(\.id), fileIDs)
        XCTAssertEqual(index.puzzles.map(\.index), Array(0..<fileIDs.count))
        XCTAssertEqual(index.puzzles.map(\.name), parsed.testSet.probes.map(\.name))
        let first = try XCTUnwrap(object["puzzles"] as? [[String: Any]]).first
        XCTAssertEqual(index.puzzles.first?.fen, first?["fen"] as? String)
        XCTAssertEqual(index.puzzles.first?.accepted, [first?["best_move_uci"] as? String].compactMap { $0 })

        var puzzles = try XCTUnwrap(object["puzzles"] as? [[String: Any]])
        puzzles.swapAt(0, 1)
        object["puzzles"] = puzzles
        let swapped = identity(try LichessProbeData.parseProbeSet(jsonData: try JSONSerialization.data(withJSONObject: object)))
        let run = try AblationRunFolder.StoredRun(manifest: [
            "schema": 1, "methods": ["zero"], "intact": "per site", "sites": [["id": "stem", "units": 2]],
            "set": ["id": set.id, "fingerprint_sha256": set.fingerprintSHA256, "puzzles": set.puzzles]])
        XCTAssertNoThrow(try run.requireSameSet(set))
        XCTAssertThrowsError(try run.requireSameSet(swapped)) { error in
            guard case AblationRunFolder.FolderError.mismatch = error else { return XCTFail("\(error)") }
        }
    }

    /// Protects: `puzzles.json` is written once; the same index again is
    /// accepted, a different one refused, and it round-trips.
    /// Fails if: a rerun silently rewrites another run's puzzles.
    func testThePuzzleIndexIsWrittenOnceAndRoundTrips() throws {
        let (run, _) = try folder()
        let parsed = try LichessProbeData.parseProbeSet(jsonData: try JSONSerialization.data(withJSONObject: bundledSetObject()))
        let set = identity(parsed)
        let index = AblationRunFolder.PuzzleIndex(probes: parsed.testSet.probes, metadata: parsed.metadata, set: set)
        try AblationRunFolder.publishPuzzleIndex(index, runFolder: run)
        try AblationRunFolder.publishPuzzleIndex(index, runFolder: run)
        XCTAssertEqual(try AblationRunFolder.PuzzleIndex.read(at: AblationRunFolder.puzzlesURL(run)), index)
        let other = AblationRunFolder.PuzzleIndex(probes: Array(parsed.testSet.probes.dropFirst()), metadata: parsed.metadata,
                                                  set: set)
        XCTAssertThrowsError(try AblationRunFolder.publishPuzzleIndex(other, runFolder: run))
    }

    /// Protects: the manifest's set source, which `--ablation-index` reopens.
    /// Fails if: a bundled and a file source are confused, or a manifest
    /// naming both is accepted.
    func testTheSetSourceRoundTripsThroughTheManifest() throws {
        for source in [AblationRunFolder.SetSource.bundled("wide"), .file(path: "/sets/large.json")] {
            XCTAssertEqual(try AblationRunFolder.SetSource.recorded(in: source.manifestFields), source)
        }
        XCTAssertNil(try AblationRunFolder.SetSource.recorded(in: ["id": "wide"]))
        XCTAssertThrowsError(try AblationRunFolder.SetSource.recorded(in: ["bundled": "wide", "path": "/x.json"]))
    }
}
