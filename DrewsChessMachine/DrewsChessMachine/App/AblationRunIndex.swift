import CryptoKit
import Foundation
import os

/// A run folder's puzzle index (`puzzles.json`) and solved-bit index
/// (`index/solved.bits`): what the browser's puzzle filter joins and counts
/// without reading the records (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F0). Map 4's 6,253 records hold 10.0 GB; their solved bits are 67.4 MB.
///
/// Written by `--ablation-map` (`puzzles.json`, new runs) and `--ablation-index`
/// (both, for any run), always under the run folder's `.lock` and through
/// `FileSafety`, `puzzles.json` first and `index/solved.bits` last.
extension AblationRunFolder {

    // MARK: - puzzles.json

    static func puzzlesURL(_ runFolder: URL) -> URL { runFolder.appendingPathComponent("puzzles.json") }

    /// Where a run's puzzle set came from: a bundled set (by name) or a set
    /// file (by path). Recorded as the manifest's `set.bundled` / `set.path`
    /// (exactly one is non-null), so `--ablation-index` can reopen the set
    /// without being told.
    enum SetSource: Equatable, Sendable {
        case bundled(String)
        case file(path: String)

        /// The manifest's `set` keys for this source.
        var manifestFields: [String: Any] {
            switch self {
            case .bundled(let name): return ["bundled": name, "path": NSNull()]
            case .file(let path): return ["bundled": NSNull(), "path": path]
            }
        }

        /// The source a manifest's `set` object records, or nil for a run
        /// made before the source was recorded (maps 1-4).
        static func recorded(in set: [String: Any]) throws -> SetSource? {
            let bundled = set["bundled"] as? String
            let path = set["path"] as? String
            switch (bundled, path) {
            case (nil, nil): return nil
            case (let name?, nil): return .bundled(name)
            case (nil, let path?): return .file(path: path)
            case (.some, .some): throw FolderError.manifest("set records both a bundled name and a path")
            }
        }
    }

    /// One puzzle of the ordered index: row `index` of every record.
    struct IndexedPuzzle: Codable, Equatable, Sendable {
        let index: Int
        /// The Lichess puzzle id, or nil for a puzzle without metadata.
        let id: String?
        /// `TacticalProbe.name`, unique within the set.
        let name: String
        let fen: String
        /// Every accepted answer, UCI, sorted.
        let accepted: [String]
        let rating: Int?
        let category: String
        /// The puzzle's distinct Lichess tags, sorted (the breakdown's tags).
        let tags: [String]
    }

    /// `puzzles.json`: the set's identity and its puzzles in record-row order.
    struct PuzzleIndex: Codable, Equatable, Sendable {
        static let currentSchema = 1
        let schema: Int
        let setID: String
        let setFingerprintSHA256: String
        let breakdownFingerprintSHA256: String
        let puzzles: [IndexedPuzzle]

        enum CodingKeys: String, CodingKey {
            case schema, puzzles
            case setID = "set_id"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case breakdownFingerprintSHA256 = "breakdown_fingerprint_sha256"
        }

        /// The index of `probes` in set order. A puzzle's FEN is its set
        /// file's (the text the exemplars show); one without metadata gets
        /// the FEN of its encoded position.
        init(probes: [TacticalProbe], metadata: [String: LichessProbeData.PuzzleMetadata], set: SetIdentity) {
            schema = Self.currentSchema
            setID = set.id
            setFingerprintSHA256 = set.fingerprintSHA256
            breakdownFingerprintSHA256 = set.breakdownFingerprintSHA256
            puzzles = probes.enumerated().map { index, probe in
                let meta = metadata[probe.name]
                return IndexedPuzzle(
                    index: index, id: meta?.id, name: probe.name, fen: meta?.fen ?? FENParser.fen(from: probe.state),
                    accepted: probe.acceptable.map(\.uci).sorted(), rating: meta?.rating,
                    category: probe.category.rawValue, tags: Set(meta?.allThemes ?? []).sorted())
            }
        }

        func encoded() throws -> Data {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(self)
        }

        static func read(at url: URL) throws -> PuzzleIndex {
            let index = try JSONDecoder().decode(PuzzleIndex.self, from: Data(contentsOf: url))
            guard index.schema == currentSchema else {
                throw FolderError.manifest("\(url.path): puzzle index schema \(index.schema) is not \(currentSchema)")
            }
            guard index.puzzles.enumerated().allSatisfy({ $0.offset == $0.element.index }) else {
                throw FolderError.manifest("\(url.path): puzzle rows are not in index order")
            }
            return index
        }
    }

    /// Publishes `index` as the run's `puzzles.json`: a new file, or the same
    /// bytes already there. Different bytes are refused (a run's puzzles
    /// never change; a different set is refused earlier by its fingerprint,
    /// so this names a different breakdown or a hand-edited file).
    static func publishPuzzleIndex(_ index: PuzzleIndex, runFolder: URL) throws {
        let url = puzzlesURL(runFolder)
        let data = try index.encoded()
        if let existing = try FileSafety.existingItem(at: url) {
            guard existing.kind == .regularFile else {
                throw FileSafetyError.notARegularFile(path: url.path, kind: existing.kind)
            }
            guard try Data(contentsOf: url) == data else {
                throw FolderError.mismatch("\(url.path) differs from the set's puzzle index; it was written for other "
                    + "puzzles or edited")
            }
            return
        }
        _ = try FileSafety.publishNewFile(data, to: url)
    }
}

/// `index/solved.bits`: every record's solved column, one packed bitset per
/// record (`passes/*.bin`, pass and intact records alike), in one file.
///
/// Layout, little-endian: magic `DCMIDX01`, UInt32 header length, the header
/// (JSON, `Header`), then one row per record in header order, each
/// ⌈puzzles / 8⌉ bytes with puzzle i at byte i / 8, bit i % 8 (least
/// significant first; padding bits 0), then the SHA-256 of everything before
/// it. One file, published atomically, so a reader never sees rows without
/// the header naming them.
///
/// Each row is keyed by its record's SHA-256 trailer (`AblationPassRecord`),
/// read without reading the record: a record changed after indexing no
/// longer matches its key (`staleRecords`), and a rebuild re-reads exactly
/// the records whose keys changed.
struct AblationRunIndex: Equatable, Sendable {
    static let magic = Data("DCMIDX01".utf8)
    static let currentSchema = 1

    struct Entry: Codable, Equatable, Sendable {
        /// The record's file name in `passes/`.
        let file: String
        /// The record's SHA-256 trailer, hex.
        let sha256: String
    }

    struct Header: Codable, Equatable, Sendable {
        let schema: Int
        let puzzles: Int
        let rowBytes: Int
        let setFingerprintSHA256: String
        /// Value classes per row of every indexed record (one count per
        /// run); nil for an index of no records.
        let classes: Int?
        /// What the index cannot check (a schema-1 run recorded no breakdown
        /// fingerprint), shown by the browser.
        let notes: [String]
        let records: [Entry]
        let build: Int
        let git: String

        enum CodingKeys: String, CodingKey {
            case schema, puzzles, notes, records, build, git, classes
            case rowBytes = "row_bytes"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
        }
    }

    let header: Header
    /// Every row, in header order.
    let rows: Data

    static func indexFolderURL(_ runFolder: URL) -> URL { runFolder.appendingPathComponent("index") }
    static func bitsURL(_ runFolder: URL) -> URL { indexFolderURL(runFolder).appendingPathComponent("solved.bits") }

    static func rowBytes(puzzles: Int) -> Int { (puzzles + 7) / 8 }

    /// Record `file`'s row, or nil when the index holds no such record.
    func row(forRecord file: String) -> Data? {
        guard let position = header.records.firstIndex(where: { $0.file == file }) else { return nil }
        let start = rows.startIndex + position * header.rowBytes
        return rows[start..<(start + header.rowBytes)]
    }

    /// Whether puzzle `puzzle` is solved in `row`.
    static func isSolved(_ row: Data, puzzle: Int) -> Bool {
        row[row.startIndex + puzzle / 8] & (1 << UInt8(puzzle % 8)) != 0
    }

    /// `solved` (one byte per puzzle, 0 or 1) packed into a row.
    static func pack(_ solved: [UInt8]) -> Data {
        var row = Data(count: rowBytes(puzzles: solved.count))
        for (puzzle, value) in solved.enumerated() where value != 0 {
            row[puzzle / 8] |= 1 << UInt8(puzzle % 8)
        }
        return row
    }

    // MARK: - File

    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = try encoder.encode(header)
        var data = Self.magic
        withUnsafeBytes(of: UInt32(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        data.append(rows)
        data.append(contentsOf: SHA256.hash(data: data))
        return data
    }

    init(header: Header, rows: Data) {
        self.header = header
        self.rows = rows
    }

    init(decoding data: Data) throws {
        let digestSize = SHA256.byteCount
        let fixed = Self.magic.count + 4
        guard data.count >= fixed + digestSize, data.prefix(Self.magic.count) == Self.magic else {
            throw AblationRunFolder.FolderError.manifest("not a solved-bit index")
        }
        let body = data.prefix(data.count - digestSize)
        guard Data(SHA256.hash(data: body)) == data.suffix(digestSize) else {
            throw AblationRunFolder.FolderError.manifest("solved-bit index: checksum mismatch")
        }
        var length: UInt32 = 0
        for k in 0..<4 { length |= UInt32(data[data.startIndex + Self.magic.count + k]) << (8 * k) }
        let headerStart = data.startIndex + fixed
        guard Int(length) <= body.count - fixed else {
            throw AblationRunFolder.FolderError.manifest("solved-bit index: header longer than the file")
        }
        let headerEnd = headerStart + Int(length)
        let header = try JSONDecoder().decode(Header.self, from: data[headerStart..<headerEnd])
        guard header.schema == Self.currentSchema else {
            throw AblationRunFolder.FolderError.manifest("solved-bit index schema \(header.schema) is not \(Self.currentSchema)")
        }
        guard header.rowBytes == Self.rowBytes(puzzles: header.puzzles),
              body.count - fixed - Int(length) == header.records.count * header.rowBytes else {
            throw AblationRunFolder.FolderError.manifest("solved-bit index: \(header.records.count) rows of "
                + "\(header.rowBytes) bytes do not fill the file")
        }
        self.header = header
        rows = Data(data[headerEnd..<(data.startIndex + body.count)])
    }

    /// The run's index, or nil when it has none.
    static func read(runFolder: URL) throws -> AblationRunIndex? {
        let url = bitsURL(runFolder)
        guard try FileSafety.existingItem(at: url) != nil else { return nil }
        return try AblationRunIndex(decoding: Data(contentsOf: url))
    }

    // MARK: - Records

    /// The record files in `passesURL` (`*.bin`, regular files, visible
    /// names), sorted by name: the index's row order.
    static func recordFiles(in passesURL: URL) throws -> [String] {
        let names = try FileManager.default.contentsOfDirectory(atPath: passesURL.path)
        return try names.filter { name in
            guard name.hasSuffix(".bin"), !name.hasPrefix(".") else { return false }
            let item = try FileSafety.existingItem(at: passesURL.appendingPathComponent(name))
            return item?.kind == .regularFile
        }.sorted()
    }

    /// A record's SHA-256 trailer (its last 32 bytes), hex, read without
    /// reading the record.
    static func trailer(ofRecordAt url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer {
            do {
                try handle.close()
            } catch {
                SessionLogger.shared.log("[ABLATION] closing \(url.path): \(error.localizedDescription)")
            }
        }
        let size = try handle.seekToEnd()
        guard size >= UInt64(SHA256.byteCount) else {
            throw AblationError.recordUnreadable("\(url.path) is shorter than its checksum")
        }
        try handle.seek(toOffset: size - UInt64(SHA256.byteCount))
        guard let digest = try handle.read(upToCount: SHA256.byteCount), digest.count == SHA256.byteCount else {
            throw AblationError.recordUnreadable("\(url.path): its checksum could not be read")
        }
        return AblationRunFolder.hex(digest)
    }

    /// What differs between the index and `passesURL` now: records whose
    /// trailer changed, records the index lacks, and indexed records that
    /// are gone. Empty when the index is current.
    func staleRecords(in passesURL: URL) throws -> [String] {
        let files = try Self.recordFiles(in: passesURL)
        let indexed = Dictionary(uniqueKeysWithValues: header.records.map { ($0.file, $0.sha256) })
        var stale: [String] = []
        for file in files {
            guard let key = indexed[file] else {
                stale.append("\(file) (not indexed)")
                continue
            }
            if try Self.trailer(ofRecordAt: passesURL.appendingPathComponent(file)) != key {
                stale.append("\(file) (changed since indexing)")
            }
        }
        let present = Set(files)
        for entry in header.records where !present.contains(entry.file) {
            stale.append("\(entry.file) (gone)")
        }
        return stale
    }

    /// What a build did: rows reused by key, rows read from their records.
    struct BuildCounts: Equatable, Sendable {
        let reused: Int
        let read: Int
    }

    /// The index of every record in `passesURL`. A row of `previous` whose
    /// record still has the same trailer is reused; every other record is
    /// read in full and validated (checksum, `puzzles` rows, one value-class
    /// count for the whole run) before its row is packed.
    static func build(passesURL: URL, puzzles: Int, setFingerprintSHA256: String, notes: [String],
                      previous: AblationRunIndex?) throws -> (index: AblationRunIndex, counts: BuildCounts) {
        let files = try recordFiles(in: passesURL)
        let keys = try files.map { try trailer(ofRecordAt: passesURL.appendingPathComponent($0)) }
        let rowBytes = rowBytes(puzzles: puzzles)
        let reusable = previous.flatMap { previous -> AblationRunIndex? in
            previous.header.puzzles == puzzles && previous.header.setFingerprintSHA256 == setFingerprintSHA256
                && previous.header.rowBytes == rowBytes ? previous : nil
        }
        var rows = [Data?](repeating: nil, count: files.count)
        var stale: [Int] = []
        // One lookup for every reused row: map 4 has 6,253 records.
        var reusablePositions: [String: Int] = [:]
        for (position, entry) in (reusable?.header.records ?? []).enumerated() { reusablePositions[entry.file] = position }
        for (position, file) in files.enumerated() {
            if let reusable, let old = reusablePositions[file], reusable.header.records[old].sha256 == keys[position] {
                let start = reusable.rows.startIndex + old * rowBytes
                rows[position] = Data(reusable.rows[start..<(start + rowBytes)])
            } else {
                stale.append(position)
            }
        }
        let toRead = stale
        // Each record is read and packed on its own; the disk is the limit.
        let results = OSAllocatedUnfairLock<[Int: Result<(row: Data, classes: Int, key: String), Error>]>(initialState: [:])
        DispatchQueue.concurrentPerform(iterations: toRead.count) { slot in
            let position = toRead[slot]
            let url = passesURL.appendingPathComponent(files[position])
            let outcome = Result<(row: Data, classes: Int, key: String), Error> {
                let data = try Data(contentsOf: url)
                let record = try AblationPassRecord(decoding: data)
                guard record.solved.count == puzzles else {
                    throw AblationError.recordUnreadable("\(url.path) holds \(record.solved.count) rows; the run has \(puzzles) puzzles")
                }
                return (pack(record.solved), record.classes, AblationRunFolder.hex(data.suffix(SHA256.byteCount)))
            }
            results.withLock { $0[position] = outcome }
        }
        // Reused rows were validated at their class count when first read.
        var classes: Set<Int> = Set([reusable?.header.classes].compactMap { $0 })
        var entries: [Entry] = []
        let collected = results.withLock { $0 }
        for (position, file) in files.enumerated() {
            if rows[position] == nil {
                guard let outcome = collected[position] else {
                    throw AblationError.recordUnreadable("\(file) was not read")
                }
                let read = try outcome.get()
                // The key must be the bytes just read: a record replaced
                // between the trailer read and this one is indexed as read.
                rows[position] = read.row
                classes.insert(read.classes)
                entries.append(Entry(file: file, sha256: read.key))
            } else {
                entries.append(Entry(file: file, sha256: keys[position]))
            }
        }
        guard classes.count <= 1 else {
            throw AblationError.recordUnreadable("the run's records hold different value-class counts \(classes.sorted())")
        }
        var packed = Data(capacity: files.count * rowBytes)
        for row in rows {
            guard let row else { throw AblationError.recordUnreadable("a row was not built") }
            packed.append(row)
        }
        let header = Header(schema: currentSchema, puzzles: puzzles, rowBytes: rowBytes,
                            setFingerprintSHA256: setFingerprintSHA256, classes: classes.first, notes: notes, records: entries,
                            build: BuildInfo.buildNumber, git: BuildInfo.gitHash)
        return (AblationRunIndex(header: header, rows: packed), BuildCounts(reused: files.count - toRead.count, read: toRead.count))
    }

    /// Publishes the index as `index/solved.bits`, replacing only the file
    /// read as `previousIdentity` (nil: none was there).
    func publish(runFolder: URL, previousIdentity: FileSafety.FileIdentity?) throws {
        let folder = Self.indexFolderURL(runFolder)
        if let existing = try FileSafety.existingItem(at: folder) {
            guard existing.kind == .directory else {
                throw AblationRunFolder.FolderError.mismatch("\(folder.path) is a \(existing.kind), not the index folder")
            }
        } else {
            _ = try FileSafety.createNewDirectory(at: folder)
        }
        try FileSafety.publishOrReplace(try encoded(), at: Self.bitsURL(runFolder), inspectedIdentity: previousIdentity)
    }
}
