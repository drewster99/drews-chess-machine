import CryptoKit
import XCTest
@testable import DrewsChessMachine

/// R7's product children named by their own bytes' SHA-256 and checked on
/// every read, phase 5's names still read (completion phase C2, item 15);
/// R7's sample sources and file schemas, and the puzzle-set row source
/// (item 10b). CPU only (no MPSGraph).
final class StatisticsProductChildTests: XCTestCase {
    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("StatisticsProductChild-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        return folder
    }

    /// An R7 file of this build (schema 2) over `sample`, from moments the
    /// app accumulates.
    private func statisticsFile(sample: AblationSiteStatistics.Sample) throws -> AblationSiteStatistics {
        var moments = ActivationStatistics(units: 2, squares: 64)
        let values = (0..<256).map { Float($0 % 7) - 3 }
        try values.withUnsafeBufferPointer { try moments.accumulate($0, positions: 2) }
        return try AblationSiteStatistics(
            site: .stem, unitNames: ["stem.ch000", "stem.ch001"], moments: moments,
            weights: AblationUnitWeights.Site(incoming: nil, outgoing: [], norm: nil, units: [], note: "test"),
            modelFileSHA256: "model", sample: sample,
            readback: ActivationStatsRun.Agreement(sites: ["stem"], set: "test", setFingerprintSHA256: "set-hash", puzzles: 100,
                                                   solveDifferences: 0, maxNLLDifference: 0, withinTolerance: true,
                                                   differenceAllowed: false, chunkPositions: 512))
    }

    private func encoded(_ file: AblationSiteStatistics) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(file)
    }

    private let expectation = AblationRunFolder.StatisticsExpectation(
        modelFileSHA256: "model", site: "stem", units: 2, setFingerprintSHA256: "set-hash", puzzles: 100, samplePositions: 2,
        samplePositionsSHA256: "sample-sha", allowsNamedDifference: true)

    /// Protects: a new child's name is `<site>[.quiet].sha256-<its bytes'
    /// SHA-256>.json`, and `readStatsChild` returns its bytes only when they
    /// still hash to the name: an edited byte, or the bytes under another
    /// valid digest name, are refused. Fails if a reader trusted a child's
    /// name without hashing its bytes (part B Codex review 11).
    func testAContentAddressedChildIsReadOnlyWhenItsBytesMatchItsName() throws {
        let folder = try temporaryFolder()
        let data = try encoded(try statisticsFile(sample: .init(corpusID: "c", positions: 2, positionsSHA256: "sample-sha")))
        let name = AblationRunFolder.StatsChildName.fileName(site: "stem", kind: .statistics, contents: data)
        let digest = AblationRunFolder.hex(SHA256.hash(data: data))
        XCTAssertEqual(name, "stem.sha256-\(digest).json")
        XCTAssertEqual(try AblationRunFolder.StatsChildName(fileName: name, site: "stem", kind: .statistics),
                       .contentAddressed(sha256: digest))
        XCTAssertEqual(AblationRunFolder.StatsChildName.fileName(site: "block0.state", kind: .quietMatches, contents: data),
                       "block0.state.quiet.sha256-\(digest).json")
        try data.write(to: folder.appendingPathComponent(name))
        let entry = AblationRunFolder.StatsPayload.SiteFile(site: "stem", file: name, build: 9_999)
        let read = try AblationRunFolder.readStatsChild(entry, kind: .statistics, folder: folder)
        XCTAssertEqual(read.data, data)
        XCTAssertNoThrow(try AblationRunFolder.decodeStatistics(read.data, source: name, expected: expectation))

        // Edited bytes under the old name (a trailing space: harmless to the decoder, not to the hash).
        var tampered = data
        tampered.append(contentsOf: Array(" ".utf8))
        XCTAssertNoThrow(try AblationRunFolder.decodeStatistics(tampered, source: name, expected: expectation))
        let otherDigest = String(digest.dropLast()) + (digest.last == "0" ? "1" : "0")
        let tamperedName = "stem.sha256-\(otherDigest).json"
        try tampered.write(to: folder.appendingPathComponent(name))
        XCTAssertThrowsError(try AblationRunFolder.readStatsChild(entry, kind: .statistics, folder: folder),
                             "edited bytes under their old name")
        // The original bytes renamed to another valid digest.
        try data.write(to: folder.appendingPathComponent(tamperedName))
        XCTAssertThrowsError(try AblationRunFolder.readStatsChild(.init(site: "stem", file: tamperedName, build: 9_999),
                                                                  kind: .statistics, folder: folder),
                             "bytes under a digest that is not theirs")
    }

    /// Protects: the name grammar accepts exactly the two forms for the
    /// entry's site and kind: another site's or kind's file, a digest of the
    /// wrong length or case, or a phase-5 name with a missing build or digest
    /// is refused. Fails if a parser matched by prefix only (a quiet file
    /// read as statistics, `block0.state` as `block0.states`) or accepted a
    /// truncated digest.
    func testTheChildNameGrammarRefusesEverythingElse() throws {
        typealias Name = AblationRunFolder.StatsChildName
        let digest = String(repeating: "ab", count: 32)
        XCTAssertEqual(try Name(fileName: "block0.state.quiet.sha256-\(digest).json", site: "block0.state", kind: .quietMatches),
                       .contentAddressed(sha256: digest))
        XCTAssertEqual(try Name(fileName: "block0.state.quiet.b3045.d40f428e8d59.json", site: "block0.state", kind: .quietMatches),
                       .legacy(build: 3045, digestPrefix: "d40f428e8d59"))
        XCTAssertEqual(try Name(fileName: "value.fc1.b3045.024089fcb216.json", site: "value.fc1", kind: .statistics),
                       .legacy(build: 3045, digestPrefix: "024089fcb216"))
        let refused: [(String, String, AblationRunFolder.StatsChildKind)] = [
            ("block0.state.quiet.sha256-\(digest).json", "block0.state", .statistics),
            ("block0.state.sha256-\(digest).json", "block0.state", .quietMatches),
            ("block0.states.sha256-\(digest).json", "block0.state", .statistics),
            ("stem.sha256-\(digest).json", "block0.state", .statistics),
            ("stem.sha256-\(digest.prefix(63)).json", "stem", .statistics),
            ("stem.sha256-\(digest.uppercased()).json", "stem", .statistics),
            ("stem.sha256-\(digest)a.json", "stem", .statistics),
            ("stem.sha256-\(digest).bin", "stem", .statistics),
            ("stem.b.024089fcb216.json", "stem", .statistics),
            ("stem.b3045x.024089fcb216.json", "stem", .statistics),
            ("stem.b3045.024089fcb21.json", "stem", .statistics),
            ("stem.b3045.024089FCB216.json", "stem", .statistics),
            ("stem.3045.024089fcb216.json", "stem", .statistics),
            ("stem..json", "stem", .statistics),
            ("stem.json", "stem", .statistics),
        ]
        for (file, site, kind) in refused {
            XCTAssertThrowsError(try Name(fileName: file, site: site, kind: kind), file)
        }
    }

    /// Protects: phase 5's children (map 4's `<site>.b3045.<sample 12>.json`)
    /// keep reading under their recorded naming: a legacy name is accepted
    /// when its digits begin the file's input digest or its own bytes'
    /// digest, and only for the build its entry lists. Fails if a legacy
    /// child were refused for lacking a full digest, or accepted with digits
    /// that match nothing in it, or under another build.
    func testAPhase5ChildStillReadsUnderItsRecordedName() throws {
        let folder = try temporaryFolder()
        let sampleDigest = "024089fcb21674f08b5431362a199af2551e7c1158ca0ea75913fc4eccbbf4fe"
        let data = Data("{\"schema\":1}".utf8)
        let name = "stem.b3045.\(sampleDigest.prefix(12)).json"
        try data.write(to: folder.appendingPathComponent(name))
        let read = try AblationRunFolder.readStatsChild(.init(site: "stem", file: name, build: 3045), kind: .statistics,
                                                        folder: folder)
        XCTAssertEqual(read.name, .legacy(build: 3045, digestPrefix: String(sampleDigest.prefix(12))))
        XCTAssertThrowsError(try AblationRunFolder.readStatsChild(.init(site: "stem", file: name, build: 3046), kind: .statistics,
                                                                  folder: folder),
                             "a phase-5 name listed under another build")
        typealias Name = AblationRunFolder.StatsChildName
        let prefix = String(sampleDigest.prefix(12))
        XCTAssertTrue(Name.legacyPrefixMatches(prefix, inputDigest: sampleDigest, contents: data))
        let bytesPrefix = String(AblationRunFolder.hex(SHA256.hash(data: data)).prefix(12))
        XCTAssertTrue(Name.legacyPrefixMatches(bytesPrefix, inputDigest: sampleDigest, contents: data))
        XCTAssertFalse(Name.legacyPrefixMatches("000000000000", inputDigest: sampleDigest, contents: data))
    }

    /// Protects: R7's sample states exactly one source — a reference
    /// sample's `corpus_id` (as every schema-1 file and map 4's manifest do)
    /// or a puzzle set's fingerprint — and round-trips it; a file stating
    /// both or neither is refused. Fails if an old file stopped decoding, or
    /// an ambiguous one were read with a guessed source.
    func testTheSampleStatesExactlyOneSource() throws {
        typealias Sample = AblationSiteStatistics.Sample
        let old = try JSONDecoder().decode(Sample.self, from: Data(
            #"{"corpus_id":"20260704-215145-op24Gp","positions":16384,"positions_sha256":"abc"}"#.utf8))
        XCTAssertEqual(old, Sample(corpusID: "20260704-215145-op24Gp", positions: 16_384, positionsSHA256: "abc"))
        let puzzles = Sample(source: .puzzleSet(fingerprintSHA256: "fp"), positions: 7, positionsSHA256: "d")
        XCTAssertEqual(try JSONDecoder().decode(Sample.self, from: try JSONEncoder().encode(puzzles)), puzzles)
        for text in [#"{"corpus_id":"c","puzzle_set_fingerprint_sha256":"fp","positions":1,"positions_sha256":"d"}"#,
                     #"{"positions":1,"positions_sha256":"d"}"#] {
            XCTAssertThrowsError(try JSONDecoder().decode(Sample.self, from: Data(text.utf8)), text)
        }
    }

    /// Protects: a schema-1 R7 file (σ from raw sums, map 4's form) still
    /// decodes and is read as recorded, while a schema-1 file claiming
    /// puzzle-set rows (a form schema 1 never had) and an unknown schema are
    /// refused. Fails if the reader required schema 2 (map 4 unreadable) or
    /// accepted any schema number.
    func testASchema1FileStillReadsAndSchema1HasOnlyReferenceSamples() throws {
        let reference = try statisticsFile(sample: .init(corpusID: "c", positions: 2, positionsSHA256: "sample-sha"))
        let puzzle = try statisticsFile(sample: .init(source: .puzzleSet(fingerprintSHA256: "set-hash"), positions: 2,
                                                      positionsSHA256: "sample-sha"))
        // The writer's own bytes with only the schema number changed.
        func withSchema(_ file: AblationSiteStatistics, _ schema: Int) throws -> Data {
            let text = try XCTUnwrap(String(data: try encoded(file), encoding: .utf8))
            let field = "\"schema\":\(AblationSiteStatistics.schema)"
            XCTAssertEqual(text.components(separatedBy: field).count, 2, "one schema field")
            return Data(text.replacingOccurrences(of: field, with: "\"schema\":\(schema)").utf8)
        }
        let schema1 = try AblationRunFolder.decodeStatistics(try withSchema(reference, 1), source: "schema 1", expected: expectation)
        XCTAssertEqual(schema1.schema, 1)
        XCTAssertEqual(schema1.summaries, reference.summaries)
        XCTAssertNoThrow(try AblationRunFolder.decodeStatistics(try encoded(puzzle), source: "schema 2", expected: expectation))
        XCTAssertThrowsError(try AblationRunFolder.decodeStatistics(try withSchema(puzzle, 1), source: "p", expected: expectation))
        XCTAssertThrowsError(try AblationRunFolder.decodeStatistics(try withSchema(reference, 3), source: "3", expected: expectation))
    }

    /// Protects: R7 on the puzzle set reads the set's positions exactly as
    /// the map and the readback check encode them (no history) in the set's
    /// order, and names them by the set's fingerprint and the digest of
    /// those planes. Fails if the rows took another encoding path (a
    /// history, another order) than the one the agreement and the map's
    /// passes use, or the digest covered other bytes. Uses the bundled
    /// 200-puzzle set.
    func testPuzzleSetRowsAreTheBatteryPositionsAsTheMapEncodesThem() throws {
        let battery = try AblationMapCLI.openBattery(for: .set200)
        let probes = battery.testSet.probes
        let encoding = InputEncoding.basic30
        let rows = AblationSiteStatistics.puzzleSetRows(probes: probes, setFingerprintSHA256: battery.testSet.fingerprintSHA256,
                                                        encoding: encoding)
        XCTAssertEqual(rows.positions.count, probes.count)
        XCTAssertEqual(rows.sample.positions, probes.count)
        XCTAssertEqual(rows.sample.source, .puzzleSet(fingerprintSHA256: battery.testSet.fingerprintSHA256))
        var hasher = SHA256()
        for (row, probe) in zip(rows.positions, probes) {
            XCTAssertTrue(row.history.isEmpty)
            let planes = BoardEncoder.encode(probe.state, encoding: encoding)
            XCTAssertEqual(BoardEncoder.encode(row.state, history: row.history, encoding: encoding), planes)
            planes.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        }
        XCTAssertEqual(rows.sample.positionsSHA256, AblationRunFolder.hex(hasher.finalize()))
    }
}
