import XCTest
@testable import DrewsChessMachine

/// What a full disk did to the bot's games on 2026-12-21: journal appends
/// failed and their entries were dropped, so one game was filed with an
/// unreplayable move list (no `gameFull`, gaps) and another with no journal
/// at all was never filed. These cover the four owners involved: the
/// JSON Lines append (all or nothing), the journal writer (holds what it
/// couldn't write), the record builder (uses the export's moves when the
/// journal's don't replay) and the reconciler (files a game with no journal
/// from its export).
final class LichessBotFailedWriteRecoveryTests: XCTestCase {

    private var tempRoot: URL!
    private static let botID = "drewschessmachine"
    private let createdAt: Int64 = 1_759_000_000_000

    override func setUpWithError() throws {
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("LichessBotFailedWriteRecoveryTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: tempRoot)
    }

    private var directory: LichessBotDataDirectory { LichessBotDataDirectory(root: tempRoot) }

    // MARK: - Fixtures

    /// White castles short at ply 6; Lichess may send it king-to-rook.
    private static let castlingGame = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f8c5"]

    private static func stateJSON(_ tokens: [String], status: String = "started", winner: String? = nil) -> String {
        let winnerField = winner.map { #","winner":"\#($0)""# } ?? ""
        return #"{"type":"gameState","moves":"\#(tokens.joined(separator: " "))","wtime":170000,"btime":160000,"winc":2000,"binc":2000,"status":"\#(status)"\#(winnerField)}"#
    }

    private static func sanMoves(_ tokens: [String]) throws -> [String] {
        let engine = ChessGameEngine(adjudication: .serverAuthoritative)
        var sans: [String] = []
        for token in tokens {
            let move = try XCTUnwrap(ChessMove.parseUCI(token, legal: engine.currentLegalMoves, state: engine.state), "illegal fixture move \(token)")
            sans.append(try SANFormatter.san(for: move, in: engine.state, legalMoves: engine.currentLegalMoves))
            try engine.applyMoveAndAdvance(move)
        }
        return sans
    }

    private func exportData(gameID: String, tokens: [String], status: String, winner: String?) throws -> Data {
        let winnerField = winner.map { #""winner":"\#($0)","# } ?? ""
        let json = #"{"id":"\#(gameID)","rated":false,"variant":"standard","speed":"blitz","perf":"blitz","createdAt":\#(createdAt),"lastMoveAt":\#(createdAt + 60000),"status":"\#(status)",\#(winnerField)"players":{"white":{"user":{"name":"DrewsChessMachine","title":"BOT","id":"\#(Self.botID)"},"rating":1500},"black":{"user":{"name":"Alice","id":"alice"},"rating":1600}},"moves":"\#(try Self.sanMoves(tokens).joined(separator: " "))","clock":{"initial":180,"increment":2}}"#
        return Data(json.utf8)
    }

    private func export(gameID: String, tokens: [String], status: String, winner: String?) throws -> LichessBotGameExport {
        try LichessBotGameExport.decode(exportData(gameID: gameID, tokens: tokens, status: status, winner: winner))
    }

    private func header(_ gameID: String, at: Date) -> LichessBotJournalEntry {
        .init(at: at, event: .header(schemaVersion: LichessBotJournal.schemaVersion, gameID: gameID, build: 1, gitHash: "test", resumed: false))
    }

    // MARK: - Record builder: a journal whose moves don't replay

    /// Protects: a journal that lost its `gameFull` (and some states) to
    /// failed writes still yields the whole game, from the export, keeping
    /// the journal's receive times where its token agrees (a king-to-rook
    /// castle included, kept as sent so our POST still matches).
    /// Fails if: the builder keeps the journal's unreplayable moves (no SAN,
    /// short list) as it did for jtHGW7Nn, or drops the journal's receive
    /// times, or loses the castle's match.
    func testAJournalWithoutGameFullIsRebuiltFromTheExportsMoves() throws {
        let start = Date(timeIntervalSince1970: Double(createdAt) / 1000)
        let asSent = Self.castlingGame.map { $0 == "e1g1" ? "e1h1" : $0 }
        // States for plies 3 and 5 were lost; ply 7 never reached the journal.
        let entries: [LichessBotJournalEntry] = [
            header("g1", at: start),
            .init(at: start.addingTimeInterval(1), event: .streamLine(raw: Self.stateJSON(Array(asSent.prefix(1))))),
            .init(at: start.addingTimeInterval(2), event: .streamLine(raw: Self.stateJSON(Array(asSent.prefix(2))))),
            .init(at: start.addingTimeInterval(3), event: .streamLine(raw: Self.stateJSON(Array(asSent.prefix(3))))),
            .init(at: start.addingTimeInterval(5), event: .streamLine(raw: Self.stateJSON(Array(asSent.prefix(5))))),
            .init(at: start.addingTimeInterval(7), event: .movePosted(ply: 6, uci: "e1h1", offeringDraw: false, milliseconds: 40)),
            .init(at: start.addingTimeInterval(8), event: .streamLine(raw: Self.stateJSON(Array(asSent.prefix(7))))),
        ]
        let record = try LichessBotRecordBuilder.build(
            gameID: "g1", journal: .init(elements: entries, droppedTrailingByteCount: 0),
            export: export(gameID: "g1", tokens: Self.castlingGame, status: "resign", winner: "white"),
            exportUnavailableReason: nil, ourAccountID: Self.botID, checkedAt: Date()
        )
        XCTAssertEqual(record.moves.map(\.san), try Self.sanMoves(Self.castlingGame), "\(record.reconciliation.mismatches)")
        XCTAssertEqual(record.moves.map(\.ply), Array(0..<Self.castlingGame.count))
        guard record.moves.count == Self.castlingGame.count else { return }
        XCTAssertEqual(record.moves[6].uciAsGiven, "e1h1", "the castle keeps the token as sent")
        XCTAssertEqual(record.moves[6].postMilliseconds, 40, "our POST of the castle still matches")
        XCTAssertEqual(record.moves[6].receivedAt, start.addingTimeInterval(8))
        XCTAssertEqual(record.moves[4].receivedAt, start.addingTimeInterval(5), "a move first seen in a later state keeps that state's time")
        XCTAssertNil(record.moves[7].receivedAt, "known only from the export")
        XCTAssertEqual(record.reconciliation.outcome, .corrected)
        XCTAssertTrue(record.reconciliation.mismatches.contains { $0.contains("the export's 8 move(s) were used") }, "\(record.reconciliation.mismatches)")
        XCTAssertEqual(LichessBotPGNWriter.pgn(for: record).contains("could not be replayed"), false)
    }

    /// Protects: a journal holding only its header (every other line lost)
    /// is filed with the export's whole move list.
    /// Fails if: the builder treats the empty move list as a replayable
    /// prefix and tries to extend it with no position (no moves at all).
    func testAHeaderOnlyJournalGetsTheExportsMoves() throws {
        let start = Date(timeIntervalSince1970: Double(createdAt) / 1000)
        let record = try LichessBotRecordBuilder.build(
            gameID: "g2", journal: .init(elements: [header("g2", at: start)], droppedTrailingByteCount: 0),
            export: export(gameID: "g2", tokens: Self.castlingGame, status: "mate", winner: "black"),
            exportUnavailableReason: nil, ourAccountID: Self.botID, checkedAt: Date()
        )
        XCTAssertEqual(record.moves.map(\.san), try Self.sanMoves(Self.castlingGame), "\(record.reconciliation.mismatches)")
        XCTAssertEqual(record.moves.map(\.uciAsGiven), Self.castlingGame)
        XCTAssertTrue(record.moves.allSatisfy { $0.receivedAt == nil })
        XCTAssertEqual(record.outcome.pgnResult, "0-1")
    }

    /// Protects: an export that is not standard chess is never replayed as
    /// if it were; the journal's moves stay and the reason is recorded.
    /// Fails if: the variant guard is dropped and a variant's SAN is
    /// resolved against the standard start.
    func testAVariantExportIsNotUsedForAnUnreplayableJournal() throws {
        let start = Date(timeIntervalSince1970: Double(createdAt) / 1000)
        var json = String(decoding: try exportData(gameID: "g3", tokens: Self.castlingGame, status: "resign", winner: "white"), as: UTF8.self)
        json = json.replacingOccurrences(of: #""variant":"standard""#, with: #""variant":"chess960""#)
        let variantExport = try LichessBotGameExport.decode(Data(json.utf8))
        let entries: [LichessBotJournalEntry] = [
            header("g3", at: start),
            .init(at: start.addingTimeInterval(1), event: .streamLine(raw: Self.stateJSON(Array(Self.castlingGame.prefix(2))))),
        ]
        let record = try LichessBotRecordBuilder.build(
            gameID: "g3", journal: .init(elements: entries, droppedTrailingByteCount: 0),
            export: variantExport, exportUnavailableReason: nil, ourAccountID: Self.botID, checkedAt: Date()
        )
        XCTAssertEqual(record.moves.map(\.uciAsGiven), Array(Self.castlingGame.prefix(2)))
        XCTAssertTrue(record.reconciliation.mismatches.contains { $0.contains("variant is chess960") }, "\(record.reconciliation.mismatches)")
    }

    // MARK: - Reconciler: a game with no journal

    private final class OneExportAPI: LichessBotExportAPI, @unchecked Sendable {
        let response: Result<Data, Error>
        let calls = SyncBox(0)
        init(_ response: Result<Data, Error>) { self.response = response }
        func exportGame(gameID: String) async throws -> Data {
            calls.modify { $0 += 1 }
            return try response.get()
        }
    }

    private func runReconciler(api: OneExportAPI, gameID: String) async throws -> [LichessBotReconcilerEvent] {
        try directory.createDirectories()
        let time = LichessBotManualTime()
        let events = SyncBox<[LichessBotReconcilerEvent]>([])
        let reconciler = LichessBotReconciler(
            api: api,
            store: LichessBotRecordStore(directory: directory, fileQueue: LichessBotFileQueue(), ourAccountID: Self.botID),
            time: time,
            settingsProvider: { LichessBotSettings.testBaseline() },
            hasLiveFilingOwner: { _ in false },
            onEvent: { event in events.modify { $0.append(event) } }
        )
        await reconciler.enqueue(gameID: gameID)
        let run = Task { await reconciler.run() }
        for _ in 0..<4000 {
            if await reconciler.dueGameIDs.isEmpty { break }
            time.advance(by: .seconds(1))
            try await Task.sleep(for: .milliseconds(2))
        }
        run.cancel()
        await run.value
        return events.value
    }

    /// Protects: a finished game none of whose journal was ever written
    /// (5jMvE92e) is filed from Lichess's export, with all three files and
    /// the missing journal recorded as an anomaly.
    /// Fails if: the reconciler reports such a game as having nothing to
    /// file, dropping it.
    func testAGameWithNoJournalIsFiledFromItsExport() async throws {
        let api = OneExportAPI(.success(try exportData(gameID: "g4", tokens: Self.castlingGame, status: "mate", winner: "black")))
        let events = try await runReconciler(api: api, gameID: "g4")
        let finalized = events.compactMap { event -> LichessBotFinalizedGame? in
            if case .finalized(let game) = event { return game }
            return nil
        }
        XCTAssertEqual(finalized.count, 1, "\(events)")
        let game = try XCTUnwrap(finalized.first)
        XCTAssertEqual(game.record.moves.map(\.san), try Self.sanMoves(Self.castlingGame))
        XCTAssertEqual(game.record.outcome.pgnResult, "0-1")
        XCTAssertTrue(game.record.anomalies.contains { $0.text.contains("no journal entry was ever written") }, "\(game.record.anomalies)")
        XCTAssertTrue(FileManager.default.fileExists(atPath: game.recordURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: game.pgnURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: game.journalURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.inProgressJournalURL(gameID: "g4").path))
    }

    /// Protects: with no journal and no export (Lichess has no such game),
    /// nothing is filed and no journal is created.
    /// Fails if: a journal is created before the export is known, leaving
    /// an unfileable leftover in InProgress/.
    func testAGameWithNoJournalAndNoExportFilesNothing() async throws {
        let api = OneExportAPI(.failure(LichessBotAPIError.http(status: 404, message: nil)))
        let events = try await runReconciler(api: api, gameID: "g5")
        XCTAssertTrue(events.contains { if case .nothingToFile(let id, _) = $0 { return id == "g5" }; return false }, "\(events)")
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.inProgressJournalURL(gameID: "g5").path))
    }

    // MARK: - Journal writer: entries a failed append couldn't write

    private func makeWriter(failures: SyncBox<[String]>) -> LichessBotJournalWriter {
        LichessBotJournalWriter(
            directory: directory,
            fileQueue: LichessBotFileQueue(),
            onWriteFailure: { gameID, error in failures.modify { $0.append("\(gameID): \(error)") } },
            onGameFinished: { _ in }
        )
    }

    private func journalEvents(_ gameID: String) throws -> [LichessBotJournalEvent] {
        try LichessBotJournal.read(directory.inProgressJournalURL(gameID: gameID)).elements.map(\.event)
    }

    /// Something not a regular file at the journal's path makes every
    /// append fail, the way a full disk does, until it is removed.
    private func blockJournal(_ gameID: String) throws -> URL {
        try directory.createDirectories()
        let url = directory.inProgressJournalURL(gameID: gameID)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        return url
    }

    /// Protects: entries whose append failed are written, in order and once,
    /// ahead of the next append's, with the header.
    /// Fails if: a failed append's entries are dropped (the old behavior),
    /// reordered, or written twice.
    func testEntriesAFailedAppendCouldNotWriteGoAheadOfTheNextAppend() async throws {
        let failures = SyncBox<[String]>([])
        let writer = makeWriter(failures: failures)
        let block = try blockJournal("g6")
        await writer.gameEvent(gameID: "g6", .streamOpened(attempt: 0))
        await writer.gameEvent(gameID: "g6", .streamOpened(attempt: 1))
        XCTAssertEqual(failures.value.count, 2)
        XCTAssertEqual(writer.heldEntryCount(gameID: "g6"), 2)
        try FileManager.default.removeItem(at: block)
        await writer.gameEvent(gameID: "g6", .streamOpened(attempt: 2))
        XCTAssertEqual(failures.value.count, 2)
        XCTAssertEqual(writer.heldEntryCount(gameID: "g6"), 0)
        let events = try journalEvents("g6")
        XCTAssertEqual(events.count, 4, "\(events)")
        guard case .header = events.first else { return XCTFail("no header first: \(events)") }
        XCTAssertEqual(Array(events.dropFirst()), [.streamOpened(attempt: 0), .streamOpened(attempt: 1), .streamOpened(attempt: 2)])
    }

    /// Protects: `flushHeld` writes held entries with no new one, and a
    /// flush with nothing held creates no journal.
    /// Fails if: a flush is a no-op, or writes a header-only journal for a
    /// game that has nothing held.
    func testFlushHeldWritesHeldEntriesAndOtherwiseNothing() async throws {
        let failures = SyncBox<[String]>([])
        let writer = makeWriter(failures: failures)
        try await writer.flushHeld(gameID: "g7")
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.inProgressJournalURL(gameID: "g7").path))

        let block = try blockJournal("g8")
        await writer.gameEvent(gameID: "g8", .streamOpened(attempt: 0))
        do {
            try await writer.flushHeld(gameID: "g8")
            XCTFail("the flush should fail while the path is blocked")
        } catch {}
        XCTAssertEqual(writer.heldEntryCount(gameID: "g8"), 1, "a failed flush keeps them held")
        try FileManager.default.removeItem(at: block)
        try await writer.flushHeld(gameID: "g8")
        XCTAssertEqual(writer.heldEntryCount(gameID: "g8"), 0)
        XCTAssertEqual(Array(try journalEvents("g8").dropFirst()), [.streamOpened(attempt: 0)])
    }

    // MARK: - JSON Lines append: all or nothing

    private static func systemCalls(
        write: @escaping @Sendable (Data, FileHandle) throws -> Void,
        fsync: @escaping @Sendable (FileHandle) throws -> Void = LichessBotJSONLines.AppendSystemCalls.system.fsync
    ) -> LichessBotJSONLines.AppendSystemCalls {
        let system = LichessBotJSONLines.AppendSystemCalls.system
        return LichessBotJSONLines.AppendSystemCalls(write: write, fsync: fsync, fullSync: system.fullSync, fullSyncDirectory: system.fullSyncDirectory)
    }

    private struct InjectedFailure: Error {}

    /// Protects: a write the disk takes only part of leaves the file as it
    /// was, so writing the same lines again can't duplicate the part that
    /// made it.
    /// Fails if: a failed write's complete lines stay in the file (the
    /// next append's tail cut removes only a final partial line).
    func testAWriteThatFailsPartwayIsUndone() throws {
        let url = tempRoot.appendingPathComponent("partial.jsonl")
        let before = Data("{\"m\":\"kept\"}\n".utf8)
        try before.write(to: url)
        let lines = Data("{\"m\":\"one\"}\n{\"m\":\"two\"}\n".utf8)
        let calls = Self.systemCalls(write: { data, handle in
            try handle.write(contentsOf: data.prefix(data.count - 5))
            throw InjectedFailure()
        })
        XCTAssertThrowsError(try LichessBotJSONLines.append(to: url, synchronization: .none, systemCalls: calls) { _ in lines }) { error in
            XCTAssertTrue(error is InjectedFailure, "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: url), before)
    }

    /// Protects: a sync failure after a complete write is reported as such,
    /// with the lines left in place, so a caller doesn't write them again.
    /// Fails if: the lines are truncated away, or the failure isn't
    /// distinguishable from a failed write.
    func testASyncFailureLeavesTheLinesAndSaysSo() throws {
        let url = tempRoot.appendingPathComponent("unsynced.jsonl")
        let lines = Data("{\"m\":\"one\"}\n".utf8)
        let calls = Self.systemCalls(write: { data, handle in try handle.write(contentsOf: data) }, fsync: { _ in throw InjectedFailure() })
        XCTAssertThrowsError(try LichessBotJSONLines.append(to: url, synchronization: .fsync, systemCalls: calls) { _ in lines }) { error in
            XCTAssertTrue(error is LichessBotJSONLines.WrittenButNotSynchronized, "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: url), lines)
    }
}
