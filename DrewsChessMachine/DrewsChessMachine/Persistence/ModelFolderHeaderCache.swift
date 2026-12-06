import Foundation
import os

/// What a scan knows about a listed model file without reading it: the file
/// the path resolves to (device and inode, following a symbolic link the way
/// the header read and the load do), its size, its modification time and its
/// status change time. A file renamed over the path (a rolling
/// `--out-model` save) is a new inode, so it never matches its predecessor
/// even at the same size and second; a file made readable (a permission or
/// owner change) has a new status change time, so it is read again rather
/// than remembered as unreadable.
struct ModelFileFingerprint: Hashable, Sendable, Codable {
    let identity: FileSafety.FileIdentity
    let size: Int64
    let modifiedAt: Date
    let statusChangedAt: Date

    init(identity: FileSafety.FileIdentity, size: Int64, modifiedAt: Date, statusChangedAt: Date) {
        self.identity = identity
        self.size = size
        self.modifiedAt = modifiedAt
        self.statusChangedAt = statusChangedAt
    }

    init(_ resolved: FileSafety.ResolvedItem) {
        self.init(identity: resolved.identity, size: resolved.size, modifiedAt: resolved.modifiedAt, statusChangedAt: resolved.statusChangedAt)
    }

    // `FileSafety.FileIdentity` is spelled out here (device and inode) so
    // the persistent header cache (`ModelHeaderStore`) can store it without
    // FileSafety's type taking on a storage format.
    private enum CodingKeys: String, CodingKey {
        case device, inode, size, modifiedAt, statusChangedAt
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            identity: FileSafety.FileIdentity(device: try container.decode(dev_t.self, forKey: .device),
                                              inode: try container.decode(ino_t.self, forKey: .inode)),
            size: try container.decode(Int64.self, forKey: .size),
            modifiedAt: try container.decode(Date.self, forKey: .modifiedAt),
            statusChangedAt: try container.decode(Date.self, forKey: .statusChangedAt))
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(identity.device, forKey: .device)
        try container.encode(identity.inode, forKey: .inode)
        try container.encode(size, forKey: .size)
        try container.encode(modifiedAt, forKey: .modifiedAt)
        try container.encode(statusChangedAt, forKey: .statusChangedAt)
    }
}

/// One model folder's headers, read incrementally (follow-lineage plan
/// §3.2). A scan lists the folder exactly as `ModelFileCatalog` always has
/// (non-hidden items named `*.safetensors`, not recursive), `stat`s each,
/// and reads a header only when the file's fingerprint differs from the
/// previous scan's — so a folder of thousands of checkpoints costs one
/// listing and one `stat` per file once its headers are known. The headers
/// that do need reading are read `readConcurrency` at a time (each read is
/// an open, a small read and a JSON decode of the lineage record,
/// architecture and test-set results, so the first scan of a folder of
/// thousands is CPU-bound and scales with workers).
///
/// A file that could not be read is remembered by its fingerprint too: a
/// half-copied file is read again as soon as it grows, and not on every
/// scan while it sits unchanged. An item that resolves to something other
/// than a regular file (a folder named `x.safetensors`, a dangling link) is
/// listed as unreadable with that reason, never dropped.
///
/// The cache is `Codable` so `ModelHeaderStore` can keep it across
/// launches; what it stores is exactly what the scan computed (the
/// catalog's own `ModelFileEntry` or the reason a file was unreadable),
/// never raw headers, so there is one header reader.
struct ModelFolderHeaderCache: Sendable, Equatable, Codable {

    /// What a listed file turned out to be.
    enum Outcome: Sendable, Equatable, Codable {
        case entry(ModelFileEntry)
        case unreadable(UnreadableModelFile)
    }

    struct Item: Sendable, Equatable, Codable {
        let url: URL
        let fingerprint: ModelFileFingerprint
        let outcome: Outcome
    }

    private let items: [URL: Item]

    /// A cache that knows nothing: the next scan reads every header.
    static let empty = ModelFolderHeaderCache(items: [:])

    /// How many headers a scan reads at once by default: enough to make a
    /// cold scan of thousands of files several times faster, few enough
    /// that a background scan at utility priority leaves most cores to
    /// whatever else runs (the Lichess bot's games, training).
    static let defaultReadConcurrency = max(1, min(4, ProcessInfo.processInfo.activeProcessorCount / 2))

    private init(items: [URL: Item]) {
        self.items = items
    }

    private enum CodingKeys: String, CodingKey {
        case items
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let list = try container.decode([Item].self, forKey: .items)
        var items: [URL: Item] = [:]
        for item in list {
            guard items.updateValue(item, forKey: item.url) == nil else {
                throw DecodingError.dataCorruptedError(forKey: .items, in: container, debugDescription: "\(item.url.path) is listed twice")
            }
        }
        self.items = items
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(items.values.sorted { $0.url.path < $1.url.path }, forKey: .items)
    }

    /// The number of files the cache remembers.
    var count: Int {
        items.count
    }

    /// The fingerprint `url` had when the scan that built this cache read it,
    /// or nil when that scan did not list it (or could not stat it).
    func fingerprint(of url: URL) -> ModelFileFingerprint? {
        items[url]?.fingerprint
    }

    /// The remembered outcomes as a scan result, without listing or `stat`ing
    /// anything: what the folder held at the last scan, for showing at once
    /// while a fresh scan runs. Ordered by path.
    func rememberedScan() -> ModelFolderScan {
        var entries: [ModelFileEntry] = []
        var unreadable: [UnreadableModelFile] = []
        for item in items.values.sorted(by: { $0.url.path < $1.url.path }) {
            switch item.outcome {
            case .entry(let entry): entries.append(entry)
            case .unreadable(let file): unreadable.append(file)
            }
        }
        return ModelFolderScan(cache: self, entries: entries, unreadable: unreadable, listed: items.count,
                               headersRead: 0, reused: items.count, elapsedMilliseconds: 0)
    }

    /// Scan `directory`, reusing `previous` for every file whose fingerprint
    /// is unchanged. Throws when the folder itself cannot be listed — never
    /// "empty".
    static func scanSynchronously(directory: URL, previous: ModelFolderHeaderCache,
                                  readConcurrency: Int = defaultReadConcurrency) throws -> ModelFolderScan {
        let started = ContinuousClock.now
        let urls: [URL]
        do {
            urls = try FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.contentModificationDateKey, .isRegularFileKey],
                options: [.skipsHiddenFiles]
            ).filter { $0.pathExtension == "safetensors" }
        } catch {
            throw ModelFolderScanError.folderUnreadable(directory: directory, reason: error.localizedDescription)
        }
        let read = readOutcomes(of: urls, previous: previous, readConcurrency: readConcurrency, reader: ModelFileCatalog.entry(for:))
        var entries: [ModelFileEntry] = []
        var unreadable: [UnreadableModelFile] = []
        for outcome in read.outcomes {
            switch outcome {
            case .entry(let entry): entries.append(entry)
            case .unreadable(let file): unreadable.append(file)
            }
        }
        return ModelFolderScan(
            cache: ModelFolderHeaderCache(items: read.items),
            entries: entries,
            unreadable: unreadable,
            listed: urls.count,
            headersRead: read.headersRead,
            reused: read.reused,
            elapsedMilliseconds: Self.milliseconds(since: started)
        )
    }

    /// Every session's champion under `directory`, newest first, reusing
    /// `previous` for every champion file whose fingerprint is unchanged:
    /// its `champion.safetensors`, or the legacy `champion.dcmmodel` of a
    /// session saved before safetensors (the same resolution a session load
    /// uses, `SessionCheckpointLayout.existingChampionURL`; a `.dcmmodel` is
    /// read in full, so remembering it matters most). A session without a
    /// readable champion is reported, not skipped. Throws when the folder
    /// itself cannot be listed.
    static func scanSessionChampionsSynchronously(directory: URL, previous: ModelFolderHeaderCache,
                                                  readConcurrency: Int = defaultReadConcurrency) throws -> SessionChampionScan {
        let started = ContinuousClock.now
        let sessions = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ).filter { $0.pathExtension == "dcmsession" }
        var championURLs: [URL] = []
        var sessionNames: [String] = []
        var unreadable: [UnreadableModelFile] = []
        for session in sessions {
            let champion = SessionCheckpointLayout.existingChampionURL(in: session)
            guard FileManager.default.fileExists(atPath: champion.path) else {
                unreadable.append(UnreadableModelFile(url: champion, reason: ModelFileCatalogError.noSessionChampion.localizedDescription))
                continue
            }
            championURLs.append(champion)
            sessionNames.append(session.deletingPathExtension().lastPathComponent)
        }
        let read = readOutcomes(of: championURLs, previous: previous, readConcurrency: readConcurrency) { url in
            url.lastPathComponent == SessionCheckpointLayout.legacyChampionFilename
                ? try ModelFileCatalog.legacyEntry(for: url)
                : try ModelFileCatalog.entry(for: url)
        }
        var champions: [SessionChampion] = []
        for (sessionName, outcome) in zip(sessionNames, read.outcomes) {
            switch outcome {
            case .entry(let entry): champions.append(SessionChampion(sessionName: sessionName, entry: entry))
            case .unreadable(let file): unreadable.append(file)
            }
        }
        return SessionChampionScan(
            cache: ModelFolderHeaderCache(items: read.items),
            champions: champions.sorted { $0.entry.fileModifiedAt > $1.entry.fileModifiedAt },
            unreadable: unreadable,
            listed: sessions.count,
            headersRead: read.headersRead,
            reused: read.reused,
            elapsedMilliseconds: Self.milliseconds(since: started))
    }

    /// The outcome of each of `urls`, in order: remembered from `previous`
    /// when the fingerprint is unchanged, otherwise read with `reader`,
    /// `readConcurrency` files at a time. Only a file that could be
    /// `stat`ed is remembered (an item that cannot be resolved has nothing
    /// to compare the next time).
    private static func readOutcomes(
        of urls: [URL], previous: ModelFolderHeaderCache, readConcurrency: Int,
        reader: @escaping @Sendable (URL) throws -> ModelFileEntry
    ) -> (outcomes: [Outcome], items: [URL: Item], headersRead: Int, reused: Int) {
        enum Plan {
            case known(Outcome, remember: ModelFileFingerprint?)
            case read(ModelFileFingerprint)
        }
        var plans: [Plan] = []
        plans.reserveCapacity(urls.count)
        var reused = 0
        for url in urls {
            let resolved: FileSafety.ResolvedItem?
            do {
                resolved = try FileSafety.resolvedItem(at: url)
            } catch {
                plans.append(.known(.unreadable(UnreadableModelFile(url: url, reason: error.localizedDescription)), remember: nil))
                continue
            }
            guard let resolved else {
                plans.append(.known(.unreadable(UnreadableModelFile(url: url, reason: "\(url.lastPathComponent) is a symbolic link to nothing")), remember: nil))
                continue
            }
            let fingerprint = ModelFileFingerprint(resolved)
            if let known = previous.items[url], known.fingerprint == fingerprint {
                plans.append(.known(known.outcome, remember: fingerprint))
                reused += 1
            } else if resolved.kind != .regularFile {
                plans.append(.known(.unreadable(UnreadableModelFile(url: url, reason: "\(url.lastPathComponent) is a \(resolved.kind), not a model file")), remember: fingerprint))
            } else {
                plans.append(.read(fingerprint))
            }
        }

        var toRead: [(url: URL, fingerprint: ModelFileFingerprint)] = []
        for (url, plan) in zip(urls, plans) {
            if case .read(let fingerprint) = plan { toRead.append((url, fingerprint)) }
        }
        let readResults = readConcurrently(toRead, workers: readConcurrency) { url, fingerprint in
            readStably(url, statedBefore: fingerprint, reader: reader)
        }

        var outcomes: [Outcome] = []
        outcomes.reserveCapacity(urls.count)
        var items: [URL: Item] = [:]
        var nextRead = 0
        for (url, plan) in zip(urls, plans) {
            let outcome: Outcome
            let remembered: ModelFileFingerprint?
            switch plan {
            case .known(let known, let remember):
                outcome = known
                remembered = remember
            case .read:
                (outcome, remembered) = readResults[nextRead]
                nextRead += 1
            }
            if let remembered {
                items[url] = Item(url: url, fingerprint: remembered, outcome: outcome)
            }
            outcomes.append(outcome)
        }
        return (outcomes, items, toRead.count, reused)
    }

    /// How many times a file that changes while it is read is read again
    /// before its outcome is reported without being remembered.
    private static let stableReadAttempts = 3

    /// `url` read with `reader`, with the fingerprint the outcome may be
    /// remembered under. The file is `stat`ed again after the read: a file
    /// replaced or rewritten between the scan's `stat` and the read (a
    /// rolling save renamed over the path) would otherwise pair one file's
    /// header with another's fingerprint, so it is read again until the
    /// fingerprint holds still; one that never does is reported but not
    /// remembered (nil), so the next scan reads it again.
    ///
    /// Only a failure of the file's contents (`ModelFileCatalogError`: not
    /// a safetensors model, no model ID, an undecodable header) is
    /// remembered. Any other error (the open or read failing, say for want
    /// of file descriptors) says nothing about the file and is reported
    /// without being remembered, so the next scan retries it.
    private static func readStably(_ url: URL, statedBefore: ModelFileFingerprint,
                                   reader: (URL) throws -> ModelFileEntry) -> (Outcome, ModelFileFingerprint?) {
        var before = statedBefore
        var outcome: Outcome = .unreadable(UnreadableModelFile(url: url, reason: "\(url.lastPathComponent) kept changing while it was read"))
        for _ in 0..<stableReadAttempts {
            var isContentOutcome = true
            do {
                outcome = .entry(try reader(url))
            } catch let error as ModelFileCatalogError {
                outcome = .unreadable(UnreadableModelFile(url: url, reason: error.localizedDescription))
            } catch {
                outcome = .unreadable(UnreadableModelFile(url: url, reason: error.localizedDescription))
                isContentOutcome = false
            }
            let after: ModelFileFingerprint
            do {
                guard let resolved = try FileSafety.resolvedItem(at: url) else {
                    return (outcome, nil)
                }
                after = ModelFileFingerprint(resolved)
            } catch {
                return (outcome, nil)
            }
            if after == before {
                return (outcome, isContentOutcome ? after : nil)
            }
            before = after
        }
        return (outcome, nil)
    }

    /// `body` applied to each of `inputs`, results in the same order, on up to
    /// `workers` threads at the caller's quality of service
    /// (`DispatchQueue.concurrentPerform`, which blocks until all are done;
    /// callers are already on a dispatch queue, never in a `Task`). Each
    /// worker takes the next index from a shared counter, so one slow file
    /// never holds up the rest of a fixed slice.
    private static func readConcurrently<Input: Sendable, Output: Sendable>(
        _ inputs: [Input], workers: Int, body: @escaping @Sendable (Input) -> Output
    ) -> [Output] {
        let workerCount = min(max(1, workers), inputs.count)
        guard workerCount > 1 else {
            return inputs.map(body)
        }
        let nextIndex = OSAllocatedUnfairLock(initialState: 0)
        let collected = OSAllocatedUnfairLock(initialState: [(Int, Output)]())
        DispatchQueue.concurrentPerform(iterations: workerCount) { _ in
            var mine: [(Int, Output)] = []
            while true {
                let index = nextIndex.withLock { next -> Int in
                    let taken = next
                    next += 1
                    return taken
                }
                guard index < inputs.count else { break }
                mine.append((index, body(inputs[index])))
            }
            let finished = mine
            collected.withLock { $0.append(contentsOf: finished) }
        }
        let pairs = collected.withLock { $0 }
        precondition(pairs.count == inputs.count, "concurrent header read returned \(pairs.count) results for \(inputs.count) files")
        return pairs.sorted { $0.0 < $1.0 }.map(\.1)
    }

    private static func milliseconds(since started: ContinuousClock.Instant) -> Double {
        let elapsed = ContinuousClock.now - started
        return Double(elapsed.components.seconds) * 1000 + Double(elapsed.components.attoseconds) / 1e15
    }
}

/// One scan of a model folder.
struct ModelFolderScan: Sendable {
    /// What the next scan reuses.
    let cache: ModelFolderHeaderCache
    let entries: [ModelFileEntry]
    let unreadable: [UnreadableModelFile]
    /// Items named `*.safetensors` in the folder.
    let listed: Int
    /// Headers read by this scan (new or changed files).
    let headersRead: Int
    /// Files whose earlier result was reused unchanged.
    let reused: Int
    let elapsedMilliseconds: Double
}

/// One scan of a sessions folder's champions.
struct SessionChampionScan: Sendable {
    /// What the next scan reuses, keyed by champion file.
    let cache: ModelFolderHeaderCache
    /// Newest file first.
    let champions: [SessionChampion]
    let unreadable: [UnreadableModelFile]
    /// Session folders listed.
    let listed: Int
    let headersRead: Int
    let reused: Int
    let elapsedMilliseconds: Double
}

enum ModelFolderScanError: LocalizedError, Equatable {
    case folderUnreadable(directory: URL, reason: String)

    var errorDescription: String? {
        switch self {
        case .folderUnreadable(let directory, let reason):
            return "The folder \(directory.path) can't be listed: \(reason)"
        }
    }
}
