import Foundation
import os

/// One process's knowledge of the model files under a models folder and a
/// sessions folder's champions, kept across launches (owner request
/// 2026-12-06: the Lichess bot's model pickers sat on "Reading model
/// headers…" while every one of ~5,750 headers was read on each open).
///
/// - **One scan at a time, shared.** `refresh` starts a scan, or joins the
///   one already running (a bot-start prefetch, the lineage follower's
///   check, a picker opening), so two callers never read the same headers
///   twice at once.
/// - **Incremental.** Each scan is `ModelFolderHeaderCache`'s: a listing and
///   one `stat` per file, a header read only for a new or changed file
///   (fingerprint: inode, size, modification and status-change time), a
///   deleted file dropped. Unreadable files are remembered the same way, so
///   one is retried only when it changes.
/// - **Persistent.** After a scan that changed anything, the two caches are
///   written to `cacheFile` (one JSON file, through
///   `FileSafety.replaceRegularFile`). The first scan of a launch starts from
///   that file. The file holds the reader's output (`ModelFileEntry`, or the
///   reason a file was unreadable), never raw headers: there is one header
///   reader. It is used only when its `format_version` and the build source
///   that wrote it (`readerSource`: git commit plus the hash of any
///   uncommitted change) match this build's, since a different build may
///   read a header differently; a missing, unreadable, corrupt or foreign
///   file is logged and rebuilt from the folders, never trusted and never a
///   crash.
///
/// Scans run on a global dispatch queue at the requested quality of service
/// (`ModelFolderHeaderCache` blocks while its workers read), never inside a
/// `Task`; callers await them through a continuation. State is guarded by an
/// `OSAllocatedUnfairLock` held only for short reads and writes of it.
final class ModelHeaderStore: @unchecked Sendable {

    /// The two folders at one moment.
    struct Snapshot: Sendable {
        /// The models folder's scan, or why it could not be listed.
        let models: Result<ModelFolderScan, any Error>
        /// The sessions folder's champions, or why it could not be listed;
        /// nil for a store without a sessions folder.
        let sessions: Result<SessionChampionScan, any Error>?
        /// True when this is what the store remembered (from this process
        /// or the cache file), shown while a scan confirms it: a file listed
        /// here may since have changed or gone.
        let isRemembered: Bool

        /// This snapshot marked remembered: what a caller shows while a
        /// scan confirms it, and must not report as just found.
        var asRemembered: Snapshot {
            Snapshot(models: models, sessions: sessions, isRemembered: true)
        }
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

    private struct State {
        /// What the next scan starts from; nil until the first scan (or a
        /// remembered read) loaded the cache file.
        var caches: Caches?
        /// The newest snapshot, scanned or remembered.
        var latest: Snapshot?
        var running: (id: Int, task: Task<Snapshot, Never>)?
        var nextScanID = 0
        /// The one load of the cache file, joined by every caller.
        var fileLoad: Task<LoadedCaches, Never>?
        /// The cache file doesn't hold `caches`: it is missing, invalid, or
        /// a write failed. Cleared only by a successful write.
        var fileIsStale = true
    }

    /// The cache file's caches, and whether the file was current (this
    /// format, build source and folders) — when not, the next scan writes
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

    /// What the store knows without listing anything: the newest snapshot
    /// of this process, else the cache file's contents (loaded once, off
    /// the caller's thread); nil when it knows nothing yet. A picker shows
    /// this at once and replaces it with `refresh`'s result.
    func remembered() async -> Snapshot? {
        if let latest = state.withLock({ $0.latest }) {
            return latest.asRemembered
        }
        let loaded = await loadedCaches()
        if let latest = state.withLock({ $0.latest }) {
            return latest.asRemembered
        }
        let caches = loaded.caches
        guard caches.models.count > 0 || caches.sessions.count > 0 else { return nil }
        let sessionsDirectory = self.sessionsDirectory
        // Listing thousands of remembered entries in order is work for a
        // dispatch queue, not the caller's task.
        return await onQueue(qos: .userInitiated) {
            Snapshot(models: .success(caches.models.rememberedScan()),
                     sessions: sessionsDirectory.map { _ in .success(caches.sessions.rememberedSessionScan()) },
                     isRemembered: true)
        }
    }

    /// Scan both folders, or join the scan already running. A new scan runs
    /// at `qos`; a joined one keeps the quality of service it started with.
    func refresh(qos: DispatchQoS.QoSClass) async -> Snapshot {
        let task = state.withLock { state -> Task<Snapshot, Never> in
            if let running = state.running {
                return running.task
            }
            let id = state.nextScanID
            state.nextScanID += 1
            let task = Task.detached { [self] in
                let snapshot = await self.scan(qos: qos)
                self.state.withLock { state in
                    if state.running?.id == id {
                        state.running = nil
                    }
                }
                return snapshot
            }
            state.running = (id, task)
            return task
        }
        return await task.value
    }

    /// One scan from the current caches; updates them and the cache file.
    /// Only ever one at a time (`refresh`), so nothing else changes
    /// `state.caches` between this read and its write.
    private func scan(qos: DispatchQoS.QoSClass) async -> Snapshot {
        let start: Caches
        if let caches = state.withLock({ $0.caches }) {
            start = caches
        } else {
            let loaded = await loadedCaches()
            start = loaded.caches
            state.withLock { $0.fileIsStale = !loaded.fileIsCurrent }
        }
        let (snapshot, caches, changed) = await onQueue(qos: qos) { [self] in
            let (snapshot, caches) = scanSynchronously(from: start)
            return (snapshot, caches, caches != start)
        }
        let mustWrite = state.withLock { state -> Bool in
            state.caches = caches
            state.latest = snapshot
            if changed {
                state.fileIsStale = true
            }
            return state.fileIsStale
        }
        if mustWrite {
            let saved = await onQueue(qos: .utility) { [self] in
                save(caches)
            }
            if saved {
                // Only one scan runs at a time, so nothing newer was
                // written meanwhile.
                state.withLock { $0.fileIsStale = false }
            }
        }
        return snapshot
    }

    private func scanSynchronously(from start: Caches) -> (Snapshot, Caches) {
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
        if let sessionsDirectory {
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
    /// to this layout; a change to the stored types is covered by
    /// `readerSource`.
    struct StoredCaches: Codable {
        static let currentFormatVersion = 1

        let formatVersion: Int
        let readerSource: String
        let modelsDirectory: String
        let sessionsDirectory: String?
        let models: ModelFolderHeaderCache
        let sessions: ModelFolderHeaderCache

        enum CodingKeys: String, CodingKey {
            case formatVersion = "format_version"
            case readerSource = "reader_source"
            case modelsDirectory = "models_directory"
            case sessionsDirectory = "sessions_directory"
            case models
            case sessions
        }
    }

    /// The build source whose reader wrote a cache file: the git commit,
    /// plus the hash of the uncommitted change when the build had one. A
    /// cache written by any other build is rebuilt.
    static let readerSource: String = {
        guard let diff = BuildInfo.gitDiffSHA256 else { return BuildInfo.gitHash }
        return "\(BuildInfo.gitHash)+\(diff)"
    }()

    /// The cache file's caches, loaded once per process (every caller joins
    /// the one load).
    private func loadedCaches() async -> LoadedCaches {
        let task = state.withLock { state -> Task<LoadedCaches, Never> in
            if let load = state.fileLoad { return load }
            let load = Task.detached { [self] in
                await onQueue(qos: .utility) { [self] in
                    loadCacheFile(readerSource: Self.readerSource)
                }
            }
            state.fileLoad = load
            return load
        }
        return await task.value
    }

    /// The cache file's caches, or empty ones — logged — when it is missing,
    /// unreadable, corrupt, of another format version, written by another
    /// build or for other folders.
    func loadCacheFile(readerSource: String) -> LoadedCaches {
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
        guard stored.readerSource == readerSource else {
            log("[MODELS] header cache \(cacheFile.path) was written by build source \(stored.readerSource), this build is \(readerSource); rebuilding it")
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
        let stored = StoredCaches(formatVersion: StoredCaches.currentFormatVersion, readerSource: Self.readerSource,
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
