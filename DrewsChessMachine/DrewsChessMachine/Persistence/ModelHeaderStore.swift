import Foundation
import os

/// One process's knowledge of the model files under a models folder and a
/// sessions folder's champions, kept across launches (owner request
/// 2026-12-06: the Lichess bot's model pickers sat on "Reading model
/// headers…" while every one of ~5,750 headers was read on each open).
///
/// - **One scan at a time, shared, never older than the request.**
///   `refresh` joins the scan already running (a bot-start prefetch, the
///   lineage follower's check, a picker opening) when that scan listed its
///   folders after the caller asked; a caller that arrives after the
///   running scan's listing waits for it and then gets the next scan, which
///   every such late caller shares. So a caller never gets a listing taken
///   before it asked (a "Check Now" never reports a file older than one
///   already on disk), and two callers never read the same headers at
///   once.
/// - **Scope.** A scan covers the models folder and, when asked, the
///   sessions folder's champions: the follow-lineage checks need only
///   `Models/`, the pickers both. A models-only scan satisfies a
///   models-only caller only.
/// - **Incremental.** Each scan is `ModelFolderHeaderCache`'s: a listing and
///   one `stat` per file, a header read only for a new or changed file
///   (fingerprint: device and inode, size, modification and status-change
///   time), a deleted file dropped. Unreadable files are remembered the same
///   way, so one is retried only when it changes.
/// - **Persistent.** After a scan that changed anything, the caches are
///   written to `cacheFile` (one JSON file, through
///   `FileSafety.replaceRegularFile`) by a writer that runs after the
///   scan's callers have their result and coalesces back-to-back scans
///   into one write of the newest caches. The first scan of a launch starts
///   from that file. The file holds the reader's output (`ModelFileEntry`,
///   or the reason a file was unreadable), never raw headers: there is one
///   header reader. It is used only when its layout version
///   (`StoredCaches.currentFormatVersion`), the reader's version
///   (`ModelFileCatalog.readerVersion`, bumped whenever what the reader puts
///   in an entry changes meaning) and its folders match; an entry shape this
///   build can't decode fails the decode and rebuilds too. A missing,
///   unreadable, corrupt or foreign file is logged and rebuilt from the
///   folders, never trusted and never a crash. (2026-12-06 review:
///   2026-12-06: keyed on an explicit reader version rather than the build's
///   git source, which threw the cache away on every rebuild.)
///
/// Scans run on a global dispatch queue at the requested quality of service
/// (`ModelFolderHeaderCache` blocks while its workers read), never inside a
/// `Task`; callers await them through a continuation. State is guarded by an
/// `OSAllocatedUnfairLock` held only for short reads and writes of it.
final class ModelHeaderStore: @unchecked Sendable {

    /// What a scan covers.
    enum Scope: Sendable, Equatable {
        /// The models folder only.
        case models
        /// The models folder and the sessions folder's champions.
        case modelsAndSessions

        func covers(_ other: Scope) -> Bool {
            self == .modelsAndSessions || other == .models
        }
    }

    /// The folders at one moment.
    struct Snapshot: Sendable {
        /// The models folder's scan, or why it could not be listed.
        let models: Result<ModelFolderScan, any Error>
        /// The sessions folder's champions, or why it could not be listed;
        /// nil for a store without a sessions folder or a models-only scan.
        let sessions: Result<SessionChampionScan, any Error>?
        /// True when this is what the store remembered (from this process
        /// or the cache file), shown while a scan confirms it: a file listed
        /// here may since have changed or gone.
        let isRemembered: Bool
    }

    /// The app's store: `Models/`, `Sessions/` and the cache file beside
    /// them.
    static let shared = ModelHeaderStore(
        modelsDirectory: CheckpointPaths.modelsDir,
        sessionsDirectory: CheckpointPaths.sessionsDir,
        cacheFile: CheckpointPaths.modelHeaderCacheFile)

    /// The store for `modelsDirectory`: `shared` for the app's models
    /// folder, otherwise one in-memory store per folder for the process (a
    /// test's folder), so every reader of a folder shares one cache.
    static func store(forModelsDirectory modelsDirectory: URL) -> ModelHeaderStore {
        if modelsDirectory.standardizedFileURL == shared.modelsDirectory.standardizedFileURL {
            return shared
        }
        return otherStores.withLock { stores in
            if let existing = stores[modelsDirectory.standardizedFileURL] {
                return existing
            }
            let made = ModelHeaderStore(modelsDirectory: modelsDirectory, sessionsDirectory: nil, cacheFile: nil)
            stores[modelsDirectory.standardizedFileURL] = made
            return made
        }
    }

    private static let otherStores = OSAllocatedUnfairLock(initialState: [URL: ModelHeaderStore]())

    let modelsDirectory: URL
    let sessionsDirectory: URL?
    /// Nil: remembered for the process only.
    let cacheFile: URL?
    private let readConcurrency: Int
    private let log: @Sendable (String) -> Void

    /// A finished scan: its snapshot, what it covered, and the newest
    /// request it answers (the request count when it began listing).
    private struct ScanResult: Sendable {
        let snapshot: Snapshot
        let scope: Scope
        let answersRequestsThrough: Int

        func answers(request: Int, scope requested: Scope) -> Bool {
            answersRequestsThrough >= request && scope.covers(requested)
        }
    }

    /// What a waiting request does next.
    private enum NextStep {
        case answered(Snapshot)
        case wait(Task<ScanResult, Never>)
    }

    private struct State {
        /// What the next scan starts from; nil until the first scan adopted
        /// the cache file's.
        var caches: Caches?
        /// The newest scan results, for `remembered`.
        var latestModels: Result<ModelFolderScan, any Error>?
        var latestSessions: Result<SessionChampionScan, any Error>?
        /// `refresh` calls so far: each caller's request number.
        var requests = 0
        /// Requests waiting that need the sessions folder.
        var waitingSessionRequests = 0
        /// The newest finished scan.
        var lastResult: ScanResult?
        var running: (id: Int, task: Task<ScanResult, Never>)?
        var nextScanID = 0
        /// The one load of the cache file, joined by every caller; dropped
        /// once a scan adopted its caches.
        var fileLoad: Task<LoadedCaches, Never>?
        /// The cache file doesn't hold `caches`: it is missing, invalid, or
        /// a write failed. Cleared only by a successful write.
        var fileIsStale = true
        /// Counts changes to the caches, so the writer can tell whether
        /// what it wrote is still the newest.
        var cachesGeneration = 0
        /// The newest caches waiting for the writer, with their generation.
        var pendingWrite: (generation: Int, caches: Caches)?
        /// The generation the writer is writing now.
        var writingGeneration: Int?
        var writerIsRunning = false
    }

    /// The cache file's caches, and whether the file was current (this
    /// format, reader version and folders) — when not, the next scan writes
    /// it even if the folders are unchanged.
    struct LoadedCaches: Sendable, Equatable {
        let caches: Caches
        let fileIsCurrent: Bool
    }

    struct Caches: Sendable, Equatable {
        var models: ModelFolderHeaderCache
        var sessions: ModelFolderHeaderCache
        static let empty = Caches(models: .empty, sessions: .empty)
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    init(modelsDirectory: URL, sessionsDirectory: URL?, cacheFile: URL?,
         readConcurrency: Int = ModelFolderHeaderCache.defaultReadConcurrency,
         log: @escaping @Sendable (String) -> Void = { SessionLogger.shared.log($0) }) {
        self.modelsDirectory = modelsDirectory
        self.sessionsDirectory = sessionsDirectory
        self.cacheFile = cacheFile
        self.readConcurrency = readConcurrency
        self.log = log
    }

    // MARK: - Reading

    /// What the store knows without listing anything: this process's newest
    /// scan results, the rest from the caches (the cache file's, loaded
    /// once, off the caller's thread); nil when it knows nothing yet. A
    /// picker shows this at once and replaces it with `refresh`'s result.
    func remembered() async -> Snapshot? {
        let loaded = await loadedCaches()
        let (latestModels, latestSessions) = state.withLock { ($0.latestModels, $0.latestSessions) }
        let caches = loaded.caches
        guard latestModels != nil || caches.models.count > 0 || caches.sessions.count > 0 else { return nil }
        let sessionsDirectory = self.sessionsDirectory
        // Listing thousands of remembered entries in order is work for a
        // dispatch queue, not the caller's task.
        return await onQueue(qos: .userInitiated) {
            Snapshot(models: latestModels ?? .success(caches.models.rememberedScan()),
                     sessions: sessionsDirectory.map { _ in latestSessions ?? .success(caches.sessions.rememberedSessionScan()) },
                     isRemembered: true)
        }
    }

    /// The folders as they are now: the scan already running when it began
    /// listing after this call, otherwise the next one (see the type's
    /// documentation). A scan this call starts runs at `qos`; a joined one
    /// keeps the quality of service it started with.
    ///
    /// Every waiting request is registered with its scope, and a scan that
    /// starts covers the sessions folder whenever any waiting request needs
    /// it, so each request is answered by the first scan that starts after
    /// it (or one already running that listed after it) — a stream of
    /// models-only checks can't keep a picker waiting. The newest finished
    /// scan is kept, so a request that wakes late takes it rather than
    /// starting a redundant scan.
    func refresh(_ scope: Scope, qos: DispatchQoS.QoSClass) async -> Snapshot {
        let request = state.withLock { state -> Int in
            state.requests += 1
            if scope == .modelsAndSessions {
                state.waitingSessionRequests += 1
            }
            return state.requests
        }
        defer {
            if scope == .modelsAndSessions {
                state.withLock { $0.waitingSessionRequests -= 1 }
            }
        }
        while true {
            let next = state.withLock { state -> NextStep in
                if let finished = state.lastResult, finished.answers(request: request, scope: scope) {
                    return .answered(finished.snapshot)
                }
                if let running = state.running {
                    return .wait(running.task)
                }
                let id = state.nextScanID
                state.nextScanID += 1
                let scanScope: Scope = scope == .modelsAndSessions || state.waitingSessionRequests > 0 ? .modelsAndSessions : .models
                let task = Task.detached { [self] in
                    let (result, startWriter) = await self.scan(scanScope, qos: qos)
                    let ownTask = self.state.withLock { state -> Task<ScanResult, Never>? in
                        state.lastResult = result
                        guard let running = state.running, running.id == id else { return nil }
                        state.running = nil
                        return running.task
                    }
                    if startWriter {
                        // The write waits until this scan's callers have its
                        // result: it is never on their path.
                        Task.detached(priority: .utility) { [self] in
                            if let ownTask {
                                _ = await ownTask.value
                            }
                            await self.writePendingCaches()
                        }
                    }
                    return result
                }
                state.running = (id, task)
                return .wait(task)
            }
            switch next {
            case .answered(let snapshot):
                return snapshot
            case .wait(let task):
                let result = await task.value
                if result.answers(request: request, scope: scope) {
                    return result.snapshot
                }
                // The scan began listing before this call, or covered less
                // than it needs: the next scan answers it.
            }
        }
    }

    /// One scan from the current caches; updates them and hands the cache
    /// file to the writer. Only ever one at a time (`refresh`), so nothing
    /// else changes `state.caches` between this read and its write.
    /// Returns the scan and whether the caller must start the writer.
    private func scan(_ scope: Scope, qos: DispatchQoS.QoSClass) async -> (ScanResult, startWriter: Bool) {
        let start: Caches
        if let caches = state.withLock({ $0.caches }) {
            start = caches
        } else {
            let loaded = await loadedCaches()
            start = loaded.caches
            state.withLock { state in
                state.caches = loaded.caches
                state.fileIsStale = !loaded.fileIsCurrent
                // Adopted: the decoded file need not stay alive in the task.
                state.fileLoad = nil
            }
        }
        let (snapshot, caches, changed, answers) = await onQueue(qos: qos) { [self] in
            // Every request made before this point is answered by this
            // listing; a later one waits for the next scan.
            let answers = state.withLock { $0.requests }
            let (snapshot, caches) = scanSynchronously(scope, from: start)
            return (snapshot, caches, caches != start, answers)
        }
        let startWriter = state.withLock { state -> Bool in
            state.caches = caches
            state.latestModels = snapshot.models
            if let sessions = snapshot.sessions {
                state.latestSessions = sessions
            }
            if changed {
                state.cachesGeneration += 1
                state.fileIsStale = true
            }
            guard state.fileIsStale, cacheFile != nil else { return false }
            // These caches are already queued or being written.
            if state.pendingWrite?.generation == state.cachesGeneration || state.writingGeneration == state.cachesGeneration {
                return false
            }
            state.pendingWrite = (state.cachesGeneration, caches)
            guard !state.writerIsRunning else { return false }
            state.writerIsRunning = true
            return true
        }
        return (ScanResult(snapshot: snapshot, scope: scope, answersRequestsThrough: answers), startWriter)
    }

    /// Write the newest pending caches until none is left. Runs after the
    /// scan that queued them returned to its callers, one writer at a time;
    /// scans that land while a write is under way leave only their newest
    /// caches for the next write. A failed write is logged and left for the
    /// next scan to queue again.
    private func writePendingCaches() async {
        while true {
            let next = state.withLock { state -> (generation: Int, caches: Caches)? in
                guard let pending = state.pendingWrite else {
                    state.writerIsRunning = false
                    return nil
                }
                state.pendingWrite = nil
                state.writingGeneration = pending.generation
                return pending
            }
            guard let next else { return }
            let saved = await onQueue(qos: .utility) { [self] in
                save(next.caches)
            }
            state.withLock { state in
                state.writingGeneration = nil
                // A failure leaves the file stale: the next scan queues the
                // newest caches again.
                if saved, state.cachesGeneration == next.generation {
                    state.fileIsStale = false
                }
            }
        }
    }

    private func scanSynchronously(_ scope: Scope, from start: Caches) -> (Snapshot, Caches) {
        var caches = start
        let models: Result<ModelFolderScan, any Error>
        do {
            let scan = try ModelFolderHeaderCache.scanSynchronously(directory: modelsDirectory, previous: start.models, readConcurrency: readConcurrency)
            caches.models = scan.cache
            models = .success(scan)
        } catch {
            // The folder can't be listed: keep what was known, so it is not
            // all read again once the folder is back.
            models = .failure(error)
        }
        var sessions: Result<SessionChampionScan, any Error>?
        if scope == .modelsAndSessions, let sessionsDirectory {
            do {
                let scan = try ModelFolderHeaderCache.scanSessionChampionsSynchronously(directory: sessionsDirectory, previous: start.sessions, readConcurrency: readConcurrency)
                caches.sessions = scan.cache
                sessions = .success(scan)
            } catch {
                sessions = .failure(error)
            }
        }
        return (Snapshot(models: models, sessions: sessions, isRemembered: false), caches)
    }

    // MARK: - The cache file

    /// What the cache file holds. Bump `currentFormatVersion` on any change
    /// to this layout; bump `ModelFileCatalog.readerVersion` when what the
    /// reader stores in an entry changes meaning.
    struct StoredCaches: Codable {
        static let currentFormatVersion = 1

        let formatVersion: Int
        let readerVersion: Int
        let modelsDirectory: String
        let sessionsDirectory: String?
        let models: ModelFolderHeaderCache
        let sessions: ModelFolderHeaderCache

        enum CodingKeys: String, CodingKey {
            case formatVersion = "format_version"
            case readerVersion = "reader_version"
            case modelsDirectory = "models_directory"
            case sessionsDirectory = "sessions_directory"
            case models
            case sessions
        }
    }

    /// The caches a scan starts from: the adopted ones once a scan has run,
    /// else the cache file's, loaded once (every caller joins the one load).
    private func loadedCaches() async -> LoadedCaches {
        let task = state.withLock { state -> Task<LoadedCaches, Never>? in
            if state.caches != nil {
                return nil
            }
            if let load = state.fileLoad { return load }
            let load = Task.detached { [self] in
                await onQueue(qos: .utility) { [self] in
                    loadCacheFile()
                }
            }
            state.fileLoad = load
            return load
        }
        guard let task else {
            return state.withLock { state in
                LoadedCaches(caches: state.caches ?? .empty, fileIsCurrent: !state.fileIsStale)
            }
        }
        return await task.value
    }

    /// The cache file's caches, or empty ones — logged — when it is missing,
    /// unreadable, corrupt, of another format or reader version, or for
    /// other folders.
    func loadCacheFile() -> LoadedCaches {
        guard let cacheFile else { return LoadedCaches(caches: .empty, fileIsCurrent: true) }
        let rebuild = LoadedCaches(caches: .empty, fileIsCurrent: false)
        let data: Data
        do {
            guard try FileSafety.resolvedItem(at: cacheFile) != nil else {
                log("[MODELS] header cache \(cacheFile.path) not found; reading every header")
                return rebuild
            }
            data = try Data(contentsOf: cacheFile)
        } catch {
            log("[MODELS] header cache \(cacheFile.path) unreadable (\(error.localizedDescription)); rebuilding it")
            return rebuild
        }
        let stored: StoredCaches
        do {
            stored = try JSONDecoder().decode(StoredCaches.self, from: data)
        } catch {
            log("[MODELS] header cache \(cacheFile.path) corrupt (\(error)); rebuilding it")
            return rebuild
        }
        guard stored.formatVersion == StoredCaches.currentFormatVersion else {
            log("[MODELS] header cache \(cacheFile.path) is format \(stored.formatVersion), this build reads \(StoredCaches.currentFormatVersion); rebuilding it")
            return rebuild
        }
        guard stored.readerVersion == ModelFileCatalog.readerVersion else {
            log("[MODELS] header cache \(cacheFile.path) holds reader version \(stored.readerVersion), this build reads \(ModelFileCatalog.readerVersion); rebuilding it")
            return rebuild
        }
        guard stored.modelsDirectory == modelsDirectory.path, stored.sessionsDirectory == sessionsDirectory?.path else {
            log("[MODELS] header cache \(cacheFile.path) describes other folders (\(stored.modelsDirectory), \(stored.sessionsDirectory ?? "no sessions")); rebuilding it")
            return rebuild
        }
        log("[MODELS] header cache \(cacheFile.path) loaded: \(stored.models.count) model files, \(stored.sessions.count) session champions")
        return LoadedCaches(caches: Caches(models: stored.models, sessions: stored.sessions), fileIsCurrent: true)
    }

    /// Write `caches` to the cache file; false when it could not be
    /// written. A failure is logged and retried after the next scan; it
    /// never fails a scan.
    private func save(_ caches: Caches) -> Bool {
        guard let cacheFile else { return true }
        let stored = StoredCaches(formatVersion: StoredCaches.currentFormatVersion, readerVersion: ModelFileCatalog.readerVersion,
                                  modelsDirectory: modelsDirectory.path, sessionsDirectory: sessionsDirectory?.path,
                                  models: caches.models, sessions: caches.sessions)
        do {
            let data = try JSONEncoder().encode(stored)
            try FileSafety.replaceRegularFile(data, at: cacheFile, expectedIdentity: nil)
            return true
        } catch {
            log("[MODELS] header cache \(cacheFile.path) not saved: \(error.localizedDescription)")
            return false
        }
    }

    private func onQueue<T: Sendable>(qos: DispatchQoS.QoSClass, _ work: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: qos).async {
                continuation.resume(returning: work())
            }
        }
    }
}

extension ModelFolderHeaderCache {
    /// `rememberedScan` as a session-champion scan: each remembered champion
    /// under its session folder's name, newest first.
    func rememberedSessionScan() -> SessionChampionScan {
        let scan = rememberedScan()
        let champions = scan.entries.map { entry in
            SessionChampion(sessionName: entry.url.deletingLastPathComponent().deletingPathExtension().lastPathComponent, entry: entry)
        }
        return SessionChampionScan(cache: self, champions: champions.sorted { $0.entry.fileModifiedAt > $1.entry.fileModifiedAt },
                                   unreadable: scan.unreadable, listed: scan.listed, headersRead: 0, reused: scan.reused, elapsedMilliseconds: 0)
    }
}
