import Foundation
import os
import XCTest
@testable import DrewsChessMachine

/// `ModelHeaderStore` — the model pickers' and the follow-lineage source's
/// shared, persistent header cache: a file is read again only when its
/// fingerprint (inode, size, modification time) changes, a deleted file
/// drops out, a corrupt or foreign cache file is rebuilt, and remembered
/// entries are exactly what a fresh read produces. Every folder is a temp
/// folder; the real `Models/` is never touched.
final class ModelHeaderStoreTests: XCTestCase {

    /// XCTest makes one instance per test method, so each test has its own.
    private let root = FileManager.default.temporaryDirectory.appendingPathComponent("ModelHeaderStoreTests-\(UUID().uuidString)", isDirectory: true)

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Models", isDirectory: true), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Sessions", isDirectory: true), withIntermediateDirectories: true)
        let folder = root
        addTeardownBlock {
            do {
                try FileManager.default.removeItem(at: folder)
            } catch {
                XCTFail("cleanup failed: \(error)")
            }
        }
    }

    private var models: URL { root.appendingPathComponent("Models", isDirectory: true) }
    private var sessions: URL { root.appendingPathComponent("Sessions", isDirectory: true) }
    private var cacheFile: URL { root.appendingPathComponent("ModelHeaderCache.json", isDirectory: false) }

    /// A store over the temp folders; its log lines are collected in `logs`.
    private func makeStore(logs: LogBox = LogBox(), readConcurrency: Int = 3) -> ModelHeaderStore {
        ModelHeaderStore(modelsDirectory: models, sessionsDirectory: sessions, cacheFile: cacheFile,
                         readConcurrency: readConcurrency, log: { logs.append($0) })
    }

    final class LogBox: Sendable {
        private let stored = OSAllocatedUnfairLock(initialState: [String]())
        func append(_ line: String) { stored.withLock { $0.append(line) } }
        var lines: [String] { stored.withLock { $0 } }
    }

    private static let testSets = ModelTestSetResultsField.evaluated(ModelTestSetResults(
        evaluatedAtUnix: 1_791_414_697, build: 2427, policyTailPrecision: .mixedFinalProjection,
        sets: [ModelTestSetResults.SetResult(
            id: "wide", title: "Lichess puzzles, wide", description: "4435 puzzles.",
            fingerprintSHA256: String(repeating: "c", count: 64), positions: 4435,
            top1Correct: 2212, top5Correct: 3733, avgCorrectProbability: 0.1923, avgCorrectRank: 3.667,
            nll: 2.071, pElo: .estimate(1630.4), themes: [])]))

    /// A header-only model file: model ID, step, architecture, lineage
    /// record and test-set results, so a remembered entry carries every
    /// field the picker shows.
    @discardableResult
    private func writeModel(_ name: String, modelID: String = "20261206-1-AAAA", step: Int = 1000, in folder: URL? = nil) throws -> URL {
        let record = try LineageTestRuns.fresh(modelID: modelID, startedUnix: 1_000).record(localStep: step, at: 2_000)
        let metadata: [String: String] = [
            "model_id": modelID,
            "created_at_unix": "1790000000",
            "creator": "replay",
            "training_step": String(step),
            SafetensorsModelIO.Key.formatVersion: SafetensorsModelIO.formatVersion,
            LineageRecord.metadataKey: try record.jsonText(),
            ModelTestSetResultsField.metadataKey: try Self.testSets.metadataValue(),
        ]
        let url = (folder ?? models).appendingPathComponent(name)
        try SafetensorsFile.encode(tensors: [SafetensorsTensor(name: "w", shape: [2], data: [1, 2])], metadata: metadata).write(to: url)
        return url
    }

    private func byPath(_ files: [UnreadableModelFile]) -> [UnreadableModelFile] {
        files.sorted { $0.url.path < $1.url.path }
    }

    private func modelsScan(_ snapshot: ModelHeaderStore.Snapshot) throws -> ModelFolderScan {
        try snapshot.models.get()
    }

    // MARK: - Cache hits and misses

    func testASecondStoreReadsNothingFromAnUnchangedFolderAndMatchesAFreshRead() async throws {
        for index in 0..<5 {
            try writeModel("m \(index).safetensors", modelID: "20261206-\(index + 1)-AAAA", step: 1000 * (index + 1))
        }
        try Data("not a model".utf8).write(to: models.appendingPathComponent("junk.safetensors"))
        let session = sessions.appendingPathComponent("20261206-000000-20261206-9-SESS-manual.dcmsession", isDirectory: true)
        try FileManager.default.createDirectory(at: session, withIntermediateDirectories: false)
        try writeModel(SessionCheckpointLayout.championFilename, modelID: "20261206-9-SESS", step: 77, in: session)

        let first = await makeStore().refresh(qos: .userInitiated)
        XCTAssertEqual(try modelsScan(first).headersRead, 6)
        XCTAssertFalse(first.isRemembered)
        XCTAssertTrue(FileManager.default.fileExists(atPath: cacheFile.path), "a scan that read headers saves the cache file")

        // A new store is a new launch: it starts from the file.
        let logs = LogBox()
        let relaunched = makeStore(logs: logs)
        let maybeRemembered = await relaunched.remembered()
        let remembered = try XCTUnwrap(maybeRemembered)
        XCTAssertTrue(remembered.isRemembered)
        let second = await relaunched.refresh(qos: .userInitiated)
        let secondModels = try modelsScan(second)
        XCTAssertEqual(secondModels.headersRead, 0, "nothing changed, so no header is read")
        XCTAssertEqual(secondModels.reused, 6)
        XCTAssertEqual(try XCTUnwrap(second.sessions).get().headersRead, 0)
        XCTAssertTrue(logs.lines.contains { $0.contains("header cache") && $0.contains("loaded: 6 model files, 1 session champions") }, "\(logs.lines)")

        // Remembered and re-scanned entries equal a fresh, uncached read.
        let fresh = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: .empty)
        let freshEntries = Dictionary(uniqueKeysWithValues: fresh.entries.map { ($0.url, $0) })
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: secondModels.entries.map { ($0.url, $0) }), freshEntries)
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: try modelsScan(remembered).entries.map { ($0.url, $0) }), freshEntries)
        XCTAssertEqual(byPath(secondModels.unreadable), byPath(fresh.unreadable))
        XCTAssertEqual(byPath(try modelsScan(remembered).unreadable), byPath(fresh.unreadable))
        XCTAssertEqual(fresh.unreadable.count, 1)
        XCTAssertEqual(freshEntries.values.first?.testSets?.largestSet?.id, "wide", "the fixture carries test-set results")
        let freshSessions = try ModelFolderHeaderCache.scanSessionChampionsSynchronously(directory: sessions, previous: .empty)
        XCTAssertEqual(try XCTUnwrap(second.sessions).get().champions, freshSessions.champions)
        XCTAssertEqual(try XCTUnwrap(remembered.sessions).get().champions, freshSessions.champions)
    }

    func testAChangedSizeOrModificationTimeIsReadAgain() async throws {
        let url = try writeModel("a.safetensors", step: 1000)
        try writeModel("b.safetensors", modelID: "20261206-2-BBBB")
        _ = await makeStore().refresh(qos: .userInitiated)

        // Same inode, new contents and size.
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data([0]))
        try handle.close()
        var scan = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertEqual(scan.reused, 1)

        // Same size, new modification time.
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -3600)], ofItemAtPath: url.path)
        scan = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertEqual(scan.reused, 1)
    }

    func testAFileReplacedByAnotherInodeIsReadAgain() async throws {
        let url = try writeModel("run-latest.safetensors", step: 1000)
        _ = await makeStore().refresh(qos: .userInitiated)
        let original = try XCTUnwrap(try FileSafety.resolvedItem(at: url))

        // A rolling save: a new file renamed over the path, same size and
        // modification time, new inode.
        let staged = try writeModel("staged.tmp", step: 2000)
        try FileManager.default.setAttributes([.modificationDate: original.modifiedAt], ofItemAtPath: staged.path)
        XCTAssertEqual(rename(staged.path, url.path), 0)
        let replaced = try XCTUnwrap(try FileSafety.resolvedItem(at: url))
        XCTAssertNotEqual(replaced.identity, original.identity)

        let scan = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertEqual(scan.entries.map(\.trainingStep), [2000])
    }

    func testADeletedFileIsDroppedFromTheRowsAndTheCacheFile() async throws {
        let gone = try writeModel("gone.safetensors")
        try writeModel("kept.safetensors", modelID: "20261206-2-BBBB")
        _ = await makeStore().refresh(qos: .userInitiated)
        try FileManager.default.removeItem(at: gone)

        let scan = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(scan.entries.map(\.url.lastPathComponent), ["kept.safetensors"])
        XCTAssertNil(scan.cache.fingerprint(of: gone))
        let maybeRemembered = await makeStore().remembered()
        let remembered = try XCTUnwrap(maybeRemembered)
        XCTAssertEqual(try modelsScan(remembered).entries.map(\.url.lastPathComponent), ["kept.safetensors"], "the saved file no longer lists it")
    }

    func testAnUnreadableFileIsRememberedAndRetriedOnlyWhenItChanges() async throws {
        let junk = models.appendingPathComponent("half-copied.safetensors")
        try Data("not a model".utf8).write(to: junk)
        let first = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(first.unreadable.map(\.url.lastPathComponent), ["half-copied.safetensors"])

        let second = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(second.headersRead, 0)
        XCTAssertEqual(second.unreadable, first.unreadable, "the reason is shown as before")

        // The copy finishes: same path, real contents.
        try FileManager.default.removeItem(at: junk)
        try writeModel("half-copied.safetensors")
        let third = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(third.headersRead, 1)
        XCTAssertEqual(third.unreadable, [])
        XCTAssertEqual(third.entries.map(\.url.lastPathComponent), ["half-copied.safetensors"])
    }

    // MARK: - Bad cache files

    func testACorruptCacheFileIsRebuiltAndLogged() async throws {
        try writeModel("a.safetensors")
        try Data("{ not json".utf8).write(to: cacheFile)
        let logs = LogBox()
        let store = makeStore(logs: logs)
        let remembered = await store.remembered()
        XCTAssertNil(remembered, "a corrupt file remembers nothing")
        let scan = try modelsScan(await store.refresh(qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertTrue(logs.lines.contains { $0.contains("corrupt") && $0.contains("rebuilding") }, "\(logs.lines)")
        // Rewritten as a good file.
        let next = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(next.headersRead, 0)
    }

    /// A corrupt file over folders with nothing in them is still replaced:
    /// "nothing changed in the folders" must not leave a bad file behind.
    func testACorruptCacheFileOverEmptyFoldersIsRewritten() async throws {
        try Data("{ not json".utf8).write(to: cacheFile)
        _ = await makeStore().refresh(qos: .userInitiated)
        XCTAssertEqual(makeStore().loadCacheFile(readerSource: ModelHeaderStore.readerSource),
                       ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: true))
    }

    func testAnotherFormatVersionOrBuildSourceIsRebuilt() async throws {
        try writeModel("a.safetensors")
        _ = await makeStore().refresh(qos: .userInitiated)
        let saved = try JSONSerialization.jsonObject(with: Data(contentsOf: cacheFile))
        var object = try XCTUnwrap(saved as? [String: Any])

        object["format_version"] = ModelHeaderStore.StoredCaches.currentFormatVersion + 1
        try JSONSerialization.data(withJSONObject: object).write(to: cacheFile)
        var logs = LogBox()
        XCTAssertEqual(makeStore(logs: logs).loadCacheFile(readerSource: ModelHeaderStore.readerSource),
                       ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: false))
        XCTAssertTrue(logs.lines.contains { $0.contains("is format \(ModelHeaderStore.StoredCaches.currentFormatVersion + 1)") }, "\(logs.lines)")
        let reread = try modelsScan(await makeStore().refresh(qos: .userInitiated))
        XCTAssertEqual(reread.headersRead, 1, "a mismatched file is read again from the folder")

        // The rebuilt file is valid for this build, and only this build.
        logs = LogBox()
        let current = makeStore(logs: logs).loadCacheFile(readerSource: ModelHeaderStore.readerSource)
        XCTAssertTrue(current.fileIsCurrent)
        XCTAssertEqual(current.caches.models.count, 1)
        XCTAssertEqual(makeStore(logs: logs).loadCacheFile(readerSource: "0000000+another-build"),
                       ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: false))
        XCTAssertTrue(logs.lines.contains { $0.contains("written by build source") }, "\(logs.lines)")
    }

    func testACacheFileForOtherFoldersIsNotUsed() async throws {
        try writeModel("a.safetensors")
        _ = await makeStore().refresh(qos: .userInitiated)
        let otherModels = root.appendingPathComponent("OtherModels", isDirectory: true)
        try FileManager.default.createDirectory(at: otherModels, withIntermediateDirectories: false)
        let logs = LogBox()
        let other = ModelHeaderStore(modelsDirectory: otherModels, sessionsDirectory: sessions, cacheFile: cacheFile, log: { logs.append($0) })
        XCTAssertEqual(other.loadCacheFile(readerSource: ModelHeaderStore.readerSource),
                       ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: false))
        XCTAssertTrue(logs.lines.contains { $0.contains("describes other folders") }, "\(logs.lines)")
    }

    // MARK: - One scan at a time

    func testConcurrentRefreshesShareOneScan() async throws {
        let count = 200
        for index in 0..<count {
            try writeModel("m\(index).safetensors", modelID: "20261206-\(index + 1)-AAAA")
        }
        let store = makeStore(readConcurrency: 1)
        async let first = store.refresh(qos: .utility)
        async let second = store.refresh(qos: .userInitiated)
        let (a, b) = await (first, second)
        let scanA = try modelsScan(a)
        let scanB = try modelsScan(b)
        // Joined: both callers got the one scan (same timing, all read).
        // Not joined (the first finished before the second asked): the
        // second read none. Two scans that each read everything — the bug
        // this guards against — match neither.
        let joined = scanA.headersRead == count && scanB.headersRead == count && scanA.elapsedMilliseconds == scanB.elapsedMilliseconds
        let sequential = scanA.headersRead + scanB.headersRead == count
        XCTAssertTrue(joined || sequential, "first read \(scanA.headersRead) in \(scanA.elapsedMilliseconds) ms, second \(scanB.headersRead) in \(scanB.elapsedMilliseconds) ms")
    }

    func testConcurrentReadsMatchASerialRead() throws {
        for index in 0..<25 {
            try writeModel("m\(index).safetensors", modelID: "20261206-\(index + 1)-AAAA", step: index)
        }
        try Data("bad".utf8).write(to: models.appendingPathComponent("bad.safetensors"))
        let serial = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: .empty, readConcurrency: 1)
        let concurrent = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: .empty, readConcurrency: 6)
        // Two listings need not come back in the same order, so compare by
        // file.
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: concurrent.entries.map { ($0.url, $0) }),
                       Dictionary(uniqueKeysWithValues: serial.entries.map { ($0.url, $0) }))
        XCTAssertEqual(byPath(concurrent.unreadable), byPath(serial.unreadable))
        XCTAssertEqual(concurrent.cache, serial.cache)
    }
}
