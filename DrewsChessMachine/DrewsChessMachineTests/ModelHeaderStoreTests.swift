import Foundation
import os
import XCTest
@testable import DrewsChessMachine

/// `ModelHeaderStore` — the model pickers' and the follow-lineage source's
/// shared, persistent header cache: a file is read again only when a field
/// of its fingerprint (device, inode, size, modification or status-change
/// time) changes or it changed while being read, a deleted file drops out,
/// I/O failures are retried while content failures are remembered, a
/// corrupt or foreign cache file is rebuilt, a caller never gets a listing
/// taken before it asked, and remembered entries are exactly what a fresh
/// read produces. Every folder is a temp folder; the real `Models/` is
/// never touched.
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
    /// Only a `persistent` store has the cache file; a test using one waits
    /// for its writes (`waitForSavedCache`) before it ends, so no write
    /// races the folder's removal.
    private func makeStore(persistent: Bool = false, logs: LogBox = LogBox(), readConcurrency: Int = 3) -> ModelHeaderStore {
        ModelHeaderStore(modelsDirectory: models, sessionsDirectory: sessions, cacheFile: persistent ? cacheFile : nil,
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

    /// The cache file is written after a scan returns (off its callers'
    /// path); wait until it is current and remembers `expected` model files.
    private func waitForSavedCache(models expected: Int, sessions expectedSessions: Int = 0,
                                   file: StaticString = #filePath, line: UInt = #line) async throws {
        for _ in 0..<500 {
            let loaded = makeStore(persistent: true).loadCacheFile()
            if loaded.fileIsCurrent && loaded.caches.models.count == expected && loaded.caches.sessions.count == expectedSessions { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTFail("the cache file never held \(expected) model files and \(expectedSessions) session champions", file: file, line: line)
    }

    private func fingerprint(of url: URL) throws -> ModelFileFingerprint {
        ModelFileFingerprint(try XCTUnwrap(try FileSafety.resolvedItem(at: url)))
    }

    private func legacyChampion(in session: URL, modelID: String) throws {
        let metadata = ModelCheckpointMetadata(creator: "manual", trainingStep: 4200, parentModelID: "20260525-1-PRNT", notes: "legacy")
        try ModelCheckpointFile(modelID: modelID, createdAtUnix: 1_780_000_000, metadata: metadata, weights: [[1, 2]])
            .encode()
            .write(to: session.appendingPathComponent(SessionCheckpointLayout.legacyChampionFilename))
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

        let first = await makeStore(persistent: true).refresh(.modelsAndSessions, qos: .userInitiated)
        XCTAssertEqual(try modelsScan(first).headersRead, 6)
        XCTAssertFalse(first.isRemembered)
        try await waitForSavedCache(models: 6, sessions: 1)

        // A new store is a new launch: it starts from the file.
        let logs = LogBox()
        let relaunched = makeStore(persistent: true, logs: logs)
        let maybeRemembered = await relaunched.remembered()
        let remembered = try XCTUnwrap(maybeRemembered)
        XCTAssertTrue(remembered.isRemembered)
        let second = await relaunched.refresh(.modelsAndSessions, qos: .userInitiated)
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

    /// Each fingerprint field alone decides a re-read: the remembered
    /// fingerprint is altered in exactly one field (through the cache's own
    /// stored form), everything else equal to the file on disk.
    func testEachFingerprintFieldAloneForcesAReRead() throws {
        try writeModel("a.safetensors")
        try writeModel("b.safetensors", modelID: "20261206-2-BBBB")
        let first = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: .empty)
        // The URL as the listing spells it (the cache's key).
        let url = try XCTUnwrap(first.entries.first { $0.url.lastPathComponent == "a.safetensors" }?.url)
        let unchanged = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: first.cache)
        XCTAssertEqual(unchanged.headersRead, 0)

        let encoded = try JSONEncoder().encode(first.cache)
        for field in ["device", "inode", "size", "modifiedAt", "statusChangedAt"] {
            var object = try XCTUnwrap(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
            var items = try XCTUnwrap(object["items"] as? [[String: Any]])
            let index = try XCTUnwrap(items.firstIndex { ($0["url"] as? String)?.hasSuffix("/a.safetensors") == true })
            var stored = try XCTUnwrap(items[index]["fingerprint"] as? [String: Any])
            let value = try XCTUnwrap(stored[field] as? NSNumber)
            let isTime = field == "modifiedAt" || field == "statusChangedAt"
            stored[field] = isTime ? NSNumber(value: value.doubleValue + 1) : NSNumber(value: value.int64Value + 1)
            items[index]["fingerprint"] = stored
            object["items"] = items
            let altered = try JSONDecoder().decode(ModelFolderHeaderCache.self, from: try JSONSerialization.data(withJSONObject: object))

            let scan = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: altered)
            XCTAssertEqual(scan.headersRead, 1, "\(field) alone differs, so a.safetensors is read again")
            XCTAssertEqual(scan.reused, 1, field)
            XCTAssertEqual(scan.cache.fingerprint(of: url), try fingerprint(of: url), field)
        }
    }

    func testAFileRewrittenInPlaceIsReadAgain() async throws {
        let url = try writeModel("a.safetensors", step: 1000)
        try writeModel("b.safetensors", modelID: "20261206-2-BBBB")
        let store = makeStore()
        _ = await store.refresh(.models, qos: .userInitiated)
        let before = try fingerprint(of: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data([0]))
        try handle.close()
        XCTAssertEqual(try fingerprint(of: url).identity, before.identity, "same inode")
        let scan = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertEqual(scan.reused, 1)
    }

    func testAFileReplacedByAnotherInodeIsReadAgain() async throws {
        let url = try writeModel("run-latest.safetensors", step: 1000)
        let store = makeStore()
        _ = await store.refresh(.models, qos: .userInitiated)
        let original = try fingerprint(of: url)

        // A rolling save: a new file renamed over the path.
        let staged = try writeModel("staged.tmp", step: 2000)
        XCTAssertEqual(rename(staged.path, url.path), 0)
        XCTAssertNotEqual(try fingerprint(of: url).identity, original.identity)

        let scan = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertEqual(scan.entries.map(\.trainingStep), [2000])
    }

    /// A listing prefetches each URL's modification date; a file replaced
    /// after the listing must get the new file's time, not the prefetched
    /// one.
    func testAnEntryTakesTheModificationTimeOfTheFileItRead() throws {
        let url = try writeModel("run-latest.safetensors", step: 1000)
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1_700_000_000)], ofItemAtPath: url.path)
        let listed = try XCTUnwrap(try FileManager.default.contentsOfDirectory(
            at: models, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]
        ).first { $0.lastPathComponent == "run-latest.safetensors" })
        XCTAssertEqual(try listed.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
                       Date(timeIntervalSince1970: 1_700_000_000), "the listing's prefetched date")

        let staged = try writeModel("staged.tmp", step: 2000)
        let stagedDate = Date(timeIntervalSince1970: 1_800_000_000)
        try FileManager.default.setAttributes([.modificationDate: stagedDate], ofItemAtPath: staged.path)
        XCTAssertEqual(rename(staged.path, url.path), 0)

        let entry = try ModelFileCatalog.entry(for: listed)
        XCTAssertEqual(entry.trainingStep, 2000)
        XCTAssertEqual(entry.fileModifiedAt, stagedDate)
    }

    func testADeletedFileIsDroppedFromTheRowsAndTheCacheFile() async throws {
        let gone = try writeModel("gone.safetensors")
        try writeModel("kept.safetensors", modelID: "20261206-2-BBBB")
        let store = makeStore(persistent: true)
        _ = await store.refresh(.models, qos: .userInitiated)
        try await waitForSavedCache(models: 2)
        try FileManager.default.removeItem(at: gone)

        let scan = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(scan.entries.map(\.url.lastPathComponent), ["kept.safetensors"])
        XCTAssertEqual(scan.cache.count, 1)
        try await waitForSavedCache(models: 1)
        let maybeRemembered = await makeStore(persistent: true).remembered()
        let remembered = try XCTUnwrap(maybeRemembered)
        XCTAssertEqual(try modelsScan(remembered).entries.map(\.url.lastPathComponent), ["kept.safetensors"], "the saved file no longer lists it")
    }

    func testAnUnreadableFileIsRememberedAndRetriedOnlyWhenItChanges() async throws {
        let junk = models.appendingPathComponent("half-copied.safetensors")
        try Data("not a model".utf8).write(to: junk)
        let store = makeStore()
        let first = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(first.unreadable.map(\.url.lastPathComponent), ["half-copied.safetensors"])

        let second = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(second.headersRead, 0)
        XCTAssertEqual(second.unreadable, first.unreadable, "the reason is shown as before")

        // The copy finishes: same path, real contents.
        try FileManager.default.removeItem(at: junk)
        try writeModel("half-copied.safetensors")
        let third = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(third.headersRead, 1)
        XCTAssertEqual(third.unreadable, [])
        XCTAssertEqual(third.entries.map(\.url.lastPathComponent), ["half-copied.safetensors"])
    }

    /// A file that can't be opened (here: no read permission) fails for a
    /// reason that says nothing about its contents: shown, never remembered,
    /// so every scan tries it again.
    func testAnIOFailureIsShownButNotRemembered() throws {
        let url = try writeModel("locked.safetensors")
        XCTAssertEqual(chmod(url.path, 0), 0)
        addTeardownBlock { _ = chmod(url.path, 0o644) }
        let first = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: .empty)
        let listed = try XCTUnwrap(first.unreadable.first { $0.url.lastPathComponent == "locked.safetensors" }?.url)
        XCTAssertEqual(first.unreadable.count, 1)
        XCTAssertNil(first.cache.fingerprint(of: listed))
        XCTAssertEqual(first.cache.count, 0)
        let second = try ModelFolderHeaderCache.scanSynchronously(directory: models, previous: first.cache)
        XCTAssertEqual(second.headersRead, 1, "retried")
    }

    // MARK: - A file changing while it is read

    func testAFileReplacedDuringItsReadIsReadAgainAndRememberedAsTheNewFile() throws {
        let url = try writeModel("rolling.safetensors", step: 1000)
        let before = try fingerprint(of: url)
        var calls = 0
        let (outcome, remembered) = ModelFolderHeaderCache.readStably(url, statedBefore: before) { readURL in
            calls += 1
            let entry = try ModelFileCatalog.entry(for: readURL)
            if calls == 1 {
                let staged = try writeModel("staged.tmp", step: 2000)
                XCTAssertEqual(rename(staged.path, url.path), 0)
            }
            return entry
        }
        XCTAssertEqual(calls, 2)
        guard case .entry(let entry) = outcome else { return XCTFail("expected an entry, got \(outcome)") }
        XCTAssertEqual(entry.trainingStep, 2000, "the header of the file now at the path")
        XCTAssertEqual(remembered, try fingerprint(of: url))
    }

    func testAFileThatKeepsChangingIsShownButNotRemembered() throws {
        let url = try writeModel("growing.safetensors")
        var calls = 0
        let (_, remembered) = ModelFolderHeaderCache.readStably(url, statedBefore: try fingerprint(of: url)) { readURL in
            calls += 1
            let entry = try ModelFileCatalog.entry(for: readURL)
            let handle = try FileHandle(forWritingTo: readURL)
            try handle.seekToEnd()
            try handle.write(contentsOf: Data([0]))
            try handle.close()
            return entry
        }
        XCTAssertEqual(calls, 3)
        XCTAssertNil(remembered)
    }

    func testOnlyContentFailuresAreRemembered() throws {
        let url = try writeModel("a.safetensors")
        let stated = try fingerprint(of: url)
        let content = ModelFolderHeaderCache.readStably(url, statedBefore: stated) { _ in
            throw ModelFileCatalogError.missingModelID(file: "a.safetensors")
        }
        XCTAssertEqual(content.1, stated)
        let io = ModelFolderHeaderCache.readStably(url, statedBefore: stated) { _ in
            throw CocoaError(.fileReadUnknown)
        }
        XCTAssertNil(io.1)
        guard case .unreadable = io.0 else { return XCTFail("expected unreadable") }
    }

    // MARK: - Session champions

    func testALegacyDcmmodelChampionIsRememberedLikeAnyOther() async throws {
        let session = sessions.appendingPathComponent("20260529-182349-20260525-2-IWkd-manual.dcmsession", isDirectory: true)
        try FileManager.default.createDirectory(at: session, withIntermediateDirectories: false)
        try legacyChampion(in: session, modelID: "20260525-2-IWkd")
        let store = makeStore()
        let firstSnapshot = await store.refresh(.modelsAndSessions, qos: .userInitiated)
        let first = try XCTUnwrap(firstSnapshot.sessions).get()
        XCTAssertEqual(first.headersRead, 1)
        XCTAssertEqual(first.champions.map(\.entry.modelID), ["20260525-2-IWkd"])
        let secondSnapshot = await store.refresh(.modelsAndSessions, qos: .userInitiated)
        let second = try XCTUnwrap(secondSnapshot.sessions).get()
        XCTAssertEqual(second.headersRead, 0, "the full .dcmmodel read is not repeated")
        let fresh = try ModelFolderHeaderCache.scanSessionChampionsSynchronously(directory: sessions, previous: .empty)
        XCTAssertEqual(second.champions, fresh.champions)
    }

    /// A legacy champion whose bytes can't be read (no permission) is shown
    /// unreadable but not remembered: the read failure says nothing about
    /// the file, so each scan tries it again.
    func testALegacyChampionThatCannotBeReadIsNotRemembered() throws {
        let session = sessions.appendingPathComponent("20260529-182349-20260525-2-IWkd-manual.dcmsession", isDirectory: true)
        try FileManager.default.createDirectory(at: session, withIntermediateDirectories: false)
        try legacyChampion(in: session, modelID: "20260525-2-IWkd")
        let champion = session.appendingPathComponent(SessionCheckpointLayout.legacyChampionFilename)
        XCTAssertEqual(chmod(champion.path, 0), 0)
        addTeardownBlock { _ = chmod(champion.path, 0o644) }

        let first = try ModelFolderHeaderCache.scanSessionChampionsSynchronously(directory: sessions, previous: .empty)
        XCTAssertEqual(first.unreadable.map(\.url.lastPathComponent), [SessionCheckpointLayout.legacyChampionFilename])
        XCTAssertEqual(first.headersRead, 1)
        XCTAssertEqual(first.cache.count, 0)
        let second = try ModelFolderHeaderCache.scanSessionChampionsSynchronously(directory: sessions, previous: first.cache)
        XCTAssertEqual(second.headersRead, 1, "retried")
        XCTAssertEqual(second.cache.count, 0)
    }

    // MARK: - Bad cache files

    func testACorruptCacheFileIsRebuiltAndLogged() async throws {
        try writeModel("a.safetensors")
        try Data("{ not json".utf8).write(to: cacheFile)
        let logs = LogBox()
        let store = makeStore(persistent: true, logs: logs)
        let remembered = await store.remembered()
        XCTAssertNil(remembered, "a corrupt file remembers nothing")
        let scan = try modelsScan(await store.refresh(.models, qos: .userInitiated))
        XCTAssertEqual(scan.headersRead, 1)
        XCTAssertTrue(logs.lines.contains { $0.contains("corrupt") && $0.contains("rebuilding") }, "\(logs.lines)")
        try await waitForSavedCache(models: 1)
        let next = try modelsScan(await makeStore(persistent: true).refresh(.models, qos: .userInitiated))
        XCTAssertEqual(next.headersRead, 0)
    }

    /// A corrupt file over folders with nothing in them is still replaced:
    /// "nothing changed in the folders" must not leave a bad file behind.
    func testACorruptCacheFileOverEmptyFoldersIsRewritten() async throws {
        try Data("{ not json".utf8).write(to: cacheFile)
        _ = await makeStore(persistent: true).refresh(.modelsAndSessions, qos: .userInitiated)
        try await waitForSavedCache(models: 0)
    }

    func testAnotherFormatOrReaderVersionIsRebuilt() async throws {
        try writeModel("a.safetensors")
        _ = await makeStore(persistent: true).refresh(.models, qos: .userInitiated)
        try await waitForSavedCache(models: 1)
        let saved = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: cacheFile)) as? [String: Any])

        for (key, current, message) in [
            ("format_version", ModelHeaderStore.StoredCaches.currentFormatVersion, "is format"),
            ("reader_version", ModelFileCatalog.readerVersion, "holds reader version"),
        ] {
            var object = saved
            object[key] = current + 1
            try JSONSerialization.data(withJSONObject: object).write(to: cacheFile)
            let logs = LogBox()
            XCTAssertEqual(makeStore(persistent: true, logs: logs).loadCacheFile(), ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: false), key)
            XCTAssertTrue(logs.lines.contains { $0.contains("\(message) \(current + 1)") }, "\(logs.lines)")
            let reread = try modelsScan(await makeStore(persistent: true).refresh(.models, qos: .userInitiated))
            XCTAssertEqual(reread.headersRead, 1, "\(key): a mismatched file is read again from the folder")
            try await waitForSavedCache(models: 1)
        }
    }

    func testACacheFileForOtherFoldersIsNotUsed() async throws {
        try writeModel("a.safetensors")
        _ = await makeStore(persistent: true).refresh(.models, qos: .userInitiated)
        try await waitForSavedCache(models: 1)
        let otherModels = root.appendingPathComponent("OtherModels", isDirectory: true)
        try FileManager.default.createDirectory(at: otherModels, withIntermediateDirectories: false)
        let logs = LogBox()
        let other = ModelHeaderStore(modelsDirectory: otherModels, sessionsDirectory: sessions, cacheFile: cacheFile, log: { logs.append($0) })
        XCTAssertEqual(other.loadCacheFile(), ModelHeaderStore.LoadedCaches(caches: .empty, fileIsCurrent: false))
        XCTAssertTrue(logs.lines.contains { $0.contains("describes other folders") }, "\(logs.lines)")
    }

    // MARK: - One scan at a time, never older than the request

    func testConcurrentRefreshesShareOneScan() async throws {
        let count = 200
        for index in 0..<count {
            try writeModel("m\(index).safetensors", modelID: "20261206-\(index + 1)-AAAA")
        }
        let store = makeStore(readConcurrency: 1)
        async let first = store.refresh(.models, qos: .utility)
        async let second = store.refresh(.models, qos: .userInitiated)
        let (a, b) = await (first, second)
        let scanA = try modelsScan(a)
        let scanB = try modelsScan(b)
        // Joined: both callers got the one scan (same timing, all read).
        // Not joined (the second asked after the first listed): the second
        // got the next scan, which read none. Two scans that each read
        // everything match neither.
        let joined = scanA.headersRead == count && scanB.headersRead == count && scanA.elapsedMilliseconds == scanB.elapsedMilliseconds
        let sequential = scanA.headersRead + scanB.headersRead == count
        XCTAssertTrue(joined || sequential, "first read \(scanA.headersRead) in \(scanA.elapsedMilliseconds) ms, second \(scanB.headersRead) in \(scanB.elapsedMilliseconds) ms")
    }

    /// The store has logged that its cache file is missing: the first scan
    /// is about to list the folder.
    private func waitForFirstScanToStart(_ logs: LogBox) async throws {
        for _ in 0..<500 where !logs.lines.contains(where: { $0.contains("not found; reading every header") }) {
            try await Task.sleep(for: .milliseconds(2))
        }
        XCTAssertTrue(logs.lines.contains { $0.contains("not found; reading every header") }, "\(logs.lines)")
        // The listing itself takes a few milliseconds; 600 one-at-a-time
        // header reads take far longer.
        try await Task.sleep(for: .milliseconds(30))
    }

    /// A caller asking while a scan that listed the folder before it asked
    /// is still reading gets a later scan: it sees a file written just
    /// before it asked (a "Check Now" after a save must see the save).
    func testACallerArrivingMidScanSeesFilesWrittenBeforeItAsked() async throws {
        for index in 0..<600 {
            try writeModel("m\(index).safetensors", modelID: "20261206-\(index + 1)-AAAA")
        }
        let logs = LogBox()
        let store = makeStore(persistent: true, logs: logs, readConcurrency: 1)
        let early = Task { await store.refresh(.models, qos: .utility) }
        try await waitForFirstScanToStart(logs)
        try writeModel("newest.safetensors", modelID: "20261206-999-NEWW")
        let late = await store.refresh(.models, qos: .userInitiated)
        let earlyScan = try modelsScan(await early.value)
        XCTAssertTrue(try modelsScan(late).entries.contains { $0.url.lastPathComponent == "newest.safetensors" },
                      "the late caller's scan lists the file written before it asked")
        try await waitForSavedCache(models: 601)
        // The case under test needs the early scan to have listed before the
        // file was written; the store has no gate, so timing decides it.
        if earlyScan.entries.contains(where: { $0.url.lastPathComponent == "newest.safetensors" }) {
            throw XCTSkip("timing: the early scan listed after the file was written, so the late caller was answered by it legitimately")
        }
        XCTAssertEqual(try modelsScan(late).headersRead, 1, "the follow-up scan reads only the new file")
    }

    /// The bot's follow-lineage scanner scans `Models/` only and starts from
    /// the store's cache; a picker asking while such a scan runs still gets
    /// the session champions.
    func testTheSharedScannerScansModelsOnlyAndAPickerStillGetsSessions() async throws {
        for index in 0..<600 {
            try writeModel("m\(index).safetensors", modelID: "20261206-\(index + 1)-AAAA")
        }
        let session = sessions.appendingPathComponent("20261206-000000-20261206-9-SESS-manual.dcmsession", isDirectory: true)
        try FileManager.default.createDirectory(at: session, withIntermediateDirectories: false)
        try writeModel(SessionCheckpointLayout.championFilename, modelID: "20261206-9-SESS", step: 77, in: session)
        let logs = LogBox()
        let store = makeStore(persistent: true, logs: logs, readConcurrency: 1)
        let scanner = LichessBotSharedModelHeaderScanner(store: store)

        let follower = Task { try await scanner.scan(previous: .empty) }
        try await waitForFirstScanToStart(logs)
        let pickerSnapshot = await store.refresh(.modelsAndSessions, qos: .userInitiated)
        let first = try await follower.value
        XCTAssertEqual(first.headersRead, 600)
        let sessionsScan = try XCTUnwrap(pickerSnapshot.sessions).get()
        XCTAssertEqual(sessionsScan.champions.map(\.entry.modelID), ["20261206-9-SESS"])
        XCTAssertEqual(sessionsScan.headersRead, 1, "the follower's models-only scan never read the session champion")
        XCTAssertEqual(try modelsScan(pickerSnapshot).headersRead, 0, "the picker's follow-up reused the follower's reads")

        let again = try await scanner.scan(previous: .empty)
        XCTAssertEqual(again.headersRead, 0, "the store's cache, not the empty `previous`, is what a check starts from")
        try await waitForSavedCache(models: 600, sessions: 1)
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

/// The model-line picker's Choose rule: only a selected row from rows a
/// scan confirmed; remembered rows shown while the scan runs may name a
/// file that has since changed or gone.
final class LichessBotModelLinePickerChoiceTests: XCTestCase {
    func testChooseNeedsASelectionFromConfirmedRows() {
        XCTAssertTrue(LichessBotModelLinePicker.mayChoose(hasSelection: true, rowsAreConfirmed: true))
        XCTAssertFalse(LichessBotModelLinePicker.mayChoose(hasSelection: true, rowsAreConfirmed: false))
        XCTAssertFalse(LichessBotModelLinePicker.mayChoose(hasSelection: false, rowsAreConfirmed: true))
        XCTAssertFalse(LichessBotModelLinePicker.mayChoose(hasSelection: false, rowsAreConfirmed: false))
    }
}
