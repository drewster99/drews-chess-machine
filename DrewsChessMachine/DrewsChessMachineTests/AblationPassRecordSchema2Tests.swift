import CryptoKit
import XCTest
@testable import DrewsChessMachine

/// F2's per-puzzle store (`AblationPassRecord` schema 2) and the probe records
/// built on it (`ProbeRecordStore`).
final class AblationPassRecordSchema2Tests: XCTestCase {
    /// A puzzle scored from crafted logits: every legal move 0 unless boosted,
    /// illegal moves −5.
    private func scored(_ probe: TacticalProbe, boost: [ChessMove: Float]) throws -> ProbeResult {
        var logits = [Float](repeating: -5, count: ChessNetwork.policySize)
        for move in MoveGenerator.legalMoves(for: probe.state) {
            logits[PolicyEncoding.policyIndex(move, currentPlayer: probe.state.currentPlayer)] = boost[move] ?? 0
        }
        return try XCTUnwrap(buildProbeResult(probe: probe, rawLogits: logits, wdl: (0.5, 0.3, 0.2)))
    }

    private func probe() throws -> TacticalProbe { try XCTUnwrap(LichessProbeData.set200.probes.first) }

    /// Protects: a schema-2 record with both blocks reads back equal (NaN margins included).
    /// Fails if: a block's field order, the blocks word or the row size changes on one side only.
    func testSchema2RecordRoundTripsWithBothBlocks() throws {
        let probe = try probe()
        let right = try XCTUnwrap(probe.acceptable.first)
        var record = AblationPassRecord(classes: 3, recordsTopMoves: true)
        try record.append(try scored(probe, boost: [right: 3]))
        try record.append(ProbeResult(probe: probe, topMoves: [], expectedRank: 2, expectedProb: 0.2, legalCount: 3,
                                      legalEntropyNats: 1, uniformLegalEntropy: 1, illegalMass: 0, valueWDL: (1, 0, 0),
                                      verdict: .wrong))
        let decoded = try AblationPassRecord(decoding: record.encoded())
        XCTAssertEqual(decoded, record)
        XCTAssertEqual(decoded.schemaVersion, 2)
        XCTAssertEqual(decoded.topMoves?.count, 2)
        XCTAssertTrue(try XCTUnwrap(decoded.margin)[1].isNaN, "a result with no logits has no margin")
    }

    /// Protects: schema-1 records (every existing map) still read, with margins and moves "not recorded".
    /// Fails if: the reader requires the schema-2 blocks word or reads it from a schema-1 row.
    func testSchema1RecordReadsWithMarginAndMovesNotRecorded() throws {
        var body = AblationPassRecord.magic
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { body.append(contentsOf: $0) } }
        put(UInt32(1)); put(UInt32(2)); put(UInt32(3))
        for row in 0..<2 {
            put(UInt8(row)); put(UInt16(row + 1)); put(Float(0.5).bitPattern)
            for _ in 0..<3 { put(Float(1.0 / 3).bitPattern) }
        }
        body.append(contentsOf: SHA256.hash(data: body))
        let record = try AblationPassRecord(decoding: body)
        XCTAssertEqual(record.schemaVersion, 1)
        XCTAssertEqual(record.solved, [0, 1])
        XCTAssertEqual(record.rank, [1, 2])
        XCTAssertNil(record.margin)
        XCTAssertNil(record.rival)
        XCTAssertNil(record.topMoves)
        XCTAssertEqual(try AblationPassRecord(decoding: record.encoded()), record, "a schema-1 record re-encodes as schema 1")
    }

    /// Protects: the record's top 1 is the move `--probe-positions-out` prints as top1Move (one scorer, two renderings).
    /// Fails if: the top-moves block stores another ordering or another frame's policy index.
    func testRecordTopOneEqualsPositionsOutTopOne() throws {
        let probes = Array(LichessProbeData.set200.probes.prefix(12))
        var record = AblationPassRecord(classes: 3, recordsTopMoves: true)
        for (i, probe) in probes.enumerated() {
            let legal = MoveGenerator.legalMoves(for: probe.state)
            let favourite = legal[i % legal.count]
            let result = try scored(probe, boost: [favourite: 4])
            try record.append(result)
            let line = ProbeModelCLI.positionRecord(result, index: i, setLabel: "200", logitAbsMax: nil, modelID: "m", modelPath: "p")
            let top = try XCTUnwrap(record.topMoves?[i].policyIndices.first)
            let move = try XCTUnwrap(PolicyEncoding.decode(channel: Int(top) / 64, row: Int(top) % 64 / 8, col: Int(top) % 8,
                                                          state: probe.state))
            XCTAssertEqual(move.uci, line["top1Move"] as? String)
            XCTAssertEqual(line["top2Move"] != nil, legal.count >= 2)
        }
    }

    /// Protects: a position with three legal moves records a top-moves count of 3, not 5 padded entries.
    /// Fails if: the count is written as 5 or padding entries are read back as moves.
    func testThreeLegalMovesGiveATopMovesCountOfThree() throws {
        // A lone king on a1 (the black king far away): a2, b1, b2.
        let state = try FENParser.parse("7k/8/8/8/8/8/8/K7 w - - 0 1")
        let legal = MoveGenerator.legalMoves(for: state)
        XCTAssertEqual(legal.count, 3)
        guard let first = legal.first else { return XCTFail("the fixture has legal moves") }
        let probe = TacticalProbe(name: "few", shortDescription: "few", category: .lichessEndgame, state: state, acceptable: [first])
        var record = AblationPassRecord(classes: 3, recordsTopMoves: true)
        try record.append(try scored(probe, boost: [:]))
        let decoded = try AblationPassRecord(decoding: record.encoded())
        XCTAssertEqual(decoded.topMoves?[0].policyIndices.count, 3)
        XCTAssertEqual(decoded.topMoves?[0].probabilities.count, 3)
    }

    /// Protects: an ablated arm's frozen margin is against the intact pass's rival, row by row.
    /// Fails if: `append(probes:…frozenRivals:)` ignores the reference and uses the arm's own rival.
    func testArmFrozenMarginUsesTheReferenceRivalPerRow() throws {
        let probe = try probe()
        let legal = MoveGenerator.legalMoves(for: probe.state)
        let right = try XCTUnwrap(probe.acceptable.first)
        let others = legal.filter { $0 != right }
        XCTAssertGreaterThanOrEqual(others.count, 2)
        let player = probe.state.currentPlayer
        var policy = [Float](repeating: -5, count: ChessNetwork.policySize)
        for move in legal { policy[PolicyEncoding.policyIndex(move, currentPlayer: player)] = 0 }
        policy[PolicyEncoding.policyIndex(right, currentPlayer: player)] = 1
        policy[PolicyEncoding.policyIndex(others[0], currentPlayer: player)] = 2   // this arm's rival
        let reference = UInt16(PolicyEncoding.policyIndex(others[1], currentPlayer: player))  // intact's rival, logit 0
        var record = AblationPassRecord(classes: 3)
        try record.append(probes: [probe][...], policy: policy, valueProbs: [0.4, 0.3, 0.3], frozenRivals: [reference][...])
        XCTAssertEqual(try XCTUnwrap(record.margin)[0], -1, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(record.frozenMargin)[0], 1, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(record.rival)[0], UInt16(PolicyEncoding.policyIndex(others[0], currentPlayer: player)))
    }

    /// Protects: a retry after an interrupted publication certifies only an orphan record holding exactly the new
    /// record's bytes.
    /// Fails if: an orphan whose payload is damaged but whose checksum trailer survived gets a companion written.
    func testRetryRefusesADamagedOrphanWithAnIntactTrailer() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ProbeRecordStore-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        var record = AblationPassRecord(classes: 3, recordsTopMoves: true)
        try record.append(try scored(try probe(), boost: [:]))
        let data = record.encoded()
        let trailer = AblationRunFolder.hex(data.suffix(SHA256.byteCount))
        let companion = ProbeRecordStore.Companion(
            schema: 1, modelPath: "/m", modelFileSHA256: "aaaa", modelID: "id", trainerStep: 7, setID: "s",
            setFingerprintSHA256: "fp", puzzles: 1, setFile: nil, build: 1, git: "g", recordSHA256: trailer, recordSchema: 2,
            checkpointListSHA256: nil, solved: record.solvedCount, top5Correct: 1, pElo: nil)
        // The orphan: the record's bytes with one payload byte flipped, trailer kept.
        var damaged = data
        damaged[0] ^= 0xFF
        let recordURL = ProbeRecordStore.recordURL(folder: folder, modelID: "id", trainerStep: 7, setLabel: "s")
        try damaged.write(to: recordURL)
        XCTAssertThrowsError(try ProbeRecordStore.publish(record, companion: companion, setLabel: "s", in: folder))
        let companionURL = ProbeRecordStore.companionURL(folder: folder, modelID: "id", trainerStep: 7, setLabel: "s")
        XCTAssertFalse(FileManager.default.fileExists(atPath: companionURL.path), "no companion certifies the damaged orphan")
        // An intact orphan is finished.
        try FileManager.default.removeItem(at: recordURL)
        try data.write(to: recordURL)
        try ProbeRecordStore.publish(record, companion: companion, setLabel: "s", in: folder)
        XCTAssertTrue(try ProbeRecordStore.existing(companion, setLabel: "s", in: folder))
    }

    /// Protects: a probe record is read only through a companion naming the listed model file.
    /// Fails if: a record of another file at the same model ID and step is accepted.
    func testProbeRecordOfAnotherModelFileIsRefused() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ProbeRecordStore-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        var record = AblationPassRecord(classes: 3, recordsTopMoves: true)
        try record.append(try scored(try probe(), boost: [:]))
        let trailer = AblationRunFolder.hex(record.encoded().suffix(SHA256.byteCount))
        let companion = ProbeRecordStore.Companion(
            schema: 1, modelPath: "/m", modelFileSHA256: "aaaa", modelID: "id", trainerStep: 7, setID: "s",
            setFingerprintSHA256: "fp", puzzles: 1, setFile: nil, build: 1, git: "g", recordSHA256: trailer, recordSchema: 2,
            checkpointListSHA256: nil, solved: record.solvedCount, top5Correct: 1, pElo: nil)
        try ProbeRecordStore.publish(record, companion: companion, setLabel: "s", in: folder)
        let listed = CheckpointList.Entry(path: "/m", sha256: "aaaa", modelID: "id", trainerStep: 7, lineageRunID: "run")
        XCTAssertEqual(try ProbeRecordStore.record(for: listed, setLabel: "s", setFingerprintSHA256: "fp", in: folder).record, record)
        let other = CheckpointList.Entry(path: "/m", sha256: "bbbb", modelID: "id", trainerStep: 7, lineageRunID: "run")
        XCTAssertThrowsError(try ProbeRecordStore.record(for: other, setLabel: "s", setFingerprintSHA256: "fp", in: folder))
        XCTAssertThrowsError(try ProbeRecordStore.record(for: listed, setLabel: "s", setFingerprintSHA256: "other", in: folder))
        XCTAssertTrue(try ProbeRecordStore.existing(companion, setLabel: "s", in: folder))
    }
}
