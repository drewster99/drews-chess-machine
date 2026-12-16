import AppKit
import CryptoKit
import Foundation
import Observation
import os

/// A `--checkpoint-history` output folder as the browser's Checkpoints tab
/// reads it (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, A1): the
/// raster of right-move ranks (puzzle × checkpoint), each puzzle's summary
/// and classes, and the checkpoints' trainer steps. Read only through
/// `read(folder:)`, which checks the raster against the digest its header
/// names and every count against the others.
struct CheckpointHistoryData: Sendable {
    struct Puzzle: Sendable, Equatable {
        let index: Int
        let id: String
        let rating: Int?
        let category: String
        let firstSolvedStep: Int?
        let lastSolvedStep: Int?
        let flips: Int
        let classes: CheckpointHistory.Classes
    }

    enum ReadError: Error, LocalizedError {
        case unreadable(String)
        var errorDescription: String? {
            switch self { case .unreadable(let detail): return "checkpoint history unreadable: \(detail)" }
        }
    }

    let folder: URL
    let steps: [Int]
    let puzzles: [Puzzle]
    /// Row-major by puzzle: `raster[puzzle * steps.count + checkpoint]` is the
    /// right move's rank there (255 = 255 or worse).
    let raster: [UInt8]
    /// The set's fingerprint (`history.json`'s `set`); nil when the folder
    /// has no `history.json`. A row named by a puzzle's set name rather than
    /// a Lichess ID (`HistoryProduct.rowID`) links to a run's puzzle only on
    /// this same set.
    let setFingerprintSHA256: String?

    static func read(folder: URL) throws -> CheckpointHistoryData {
        guard let header = try JSONSerialization.jsonObject(
            with: Data(contentsOf: folder.appendingPathComponent("raster.json"))) as? [String: Any],
              header["schema"] as? Int == 1,
              let steps = header["steps"] as? [Int], let puzzleCount = header["puzzles"] as? Int,
              let checkpointCount = header["checkpoints"] as? Int,
              let digest = header["raster_sha256"] as? String, let puzzlesDigest = header["puzzles_sha256"] as? String else {
            throw ReadError.unreadable("\(folder.path)/raster.json is not a schema-1 raster header with steps, counts and digests")
        }
        guard puzzleCount > 0, !steps.isEmpty, steps.count == checkpointCount,
              zip(steps, steps.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw ReadError.unreadable("raster.json: \(puzzleCount) puzzles, \(steps.count) steps (\(checkpointCount) declared); "
                + "both must be positive and the steps strictly increasing")
        }
        let (bytes, overflow) = puzzleCount.multipliedReportingOverflow(by: steps.count)
        let raster = try Data(contentsOf: folder.appendingPathComponent("raster.bin"))
        guard !overflow, raster.count == bytes else {
            throw ReadError.unreadable("raster.bin holds \(raster.count) bytes, not \(puzzleCount) × \(steps.count)")
        }
        guard AblationRunFolder.hex(SHA256.hash(data: raster)) == digest else {
            throw ReadError.unreadable("raster.bin's SHA-256 is not the one raster.json names")
        }
        let puzzlesData = try Data(contentsOf: folder.appendingPathComponent("puzzles.jsonl"))
        guard AblationRunFolder.hex(SHA256.hash(data: puzzlesData)) == puzzlesDigest else {
            throw ReadError.unreadable("puzzles.jsonl's SHA-256 is not the one raster.json names (another history's?)")
        }
        let puzzles = try lines(puzzlesData, count: puzzleCount)
        guard puzzles.count == puzzleCount, puzzles.enumerated().allSatisfy({ $0.offset == $0.element.index }) else {
            throw ReadError.unreadable("puzzles.jsonl holds \(puzzles.count) puzzles in some other order; raster.json says \(puzzleCount)")
        }
        return CheckpointHistoryData(folder: folder, steps: steps, puzzles: puzzles, raster: [UInt8](raster),
                                     setFingerprintSHA256: try setFingerprint(folder: folder))
    }

    /// Each line of `puzzles.jsonl`, in file order.
    private static func lines(_ data: Data, count: Int) throws -> [Puzzle] {
        var puzzles: [Puzzle] = []
        puzzles.reserveCapacity(count)
        for line in String(decoding: data, as: UTF8.self).split(separator: "\n") where !line.isEmpty {
            puzzles.append(try puzzle(line))
        }
        return puzzles
    }

    private static func puzzle(_ line: Substring) throws -> Puzzle {
        guard let object = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let index = object["index"] as? Int, let id = object["id"] as? String,
              let category = object["category"] as? String, let flips = object["flips"] as? Int,
              let classNames = object["classes"] as? [String] else {
            throw ReadError.unreadable("a line of puzzles.jsonl lacks index, id, category, flips or classes")
        }
        var classes: CheckpointHistory.Classes = []
        for name in classNames {
            guard let match = CheckpointHistory.Classes.all.first(where: { $0.1 == name }) else {
                throw ReadError.unreadable("unknown class \(name)")
            }
            classes.insert(match.0)
        }
        return Puzzle(index: index, id: id, rating: object["rating"] as? Int, category: category,
                      firstSolvedStep: object["first_solved_step"] as? Int,
                      lastSolvedStep: object["last_solved_step"] as? Int, flips: flips, classes: classes)
    }

    /// `history.json`'s set fingerprint, or nil when there is no
    /// `history.json`; a file without one is refused.
    private static func setFingerprint(folder: URL) throws -> String? {
        let url = folder.appendingPathComponent("history.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let header = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              let set = header["set"] as? [String: Any], let fingerprint = set["fingerprint_sha256"] as? String else {
            throw ReadError.unreadable("\(url.path) names no set fingerprint")
        }
        return fingerprint
    }
}

/// The Checkpoints tab's state: the history shown, its row order and class
/// filter, the page of rows drawn, and the drawn raster image. The rows and
/// the image are computed on a GCD queue (never the cooperative pool: the
/// read hashes the whole raster) and published only if the choices that
/// asked for them are still the current ones. The image is published with
/// the rows it draws (`DrawnPage`), so a click or hover always names the
/// puzzle drawn under the pointer, even while a new page is rendering.
@MainActor
@Observable
final class AblationCheckpointHistoryModel {
    enum Order: String, CaseIterable, Identifiable {
        case setOrder = "Set order"
        case firstSolve = "First solve"
        case lastSolve = "Last solve"
        case flips = "Flips"
        var id: String { rawValue }
    }

    enum State {
        case empty
        case loading
        case loaded(CheckpointHistoryData)
        case failed(String)
    }

    /// One drawn page: the image and the puzzle (history index) of each of
    /// its pixel rows, top to bottom.
    struct DrawnPage {
        let image: CGImage
        let puzzles: [Int]

        /// The puzzle drawn at pixel row `y`, or nil outside the image.
        func puzzle(atPixelRow y: Int) -> Int? {
            puzzles.indices.contains(y) ? puzzles[y] : nil
        }
    }

    /// Rows drawn per page (one pixel row each).
    nonisolated static let pageRows = 2_000
    /// Pixels shared out by trainer step; each checkpoint adds one more.
    nonisolated static let proportionalWidth = 1_000

    private(set) var state: State = .empty
    var order: Order = .setOrder { didSet { if order != oldValue { refreshRows() } } }
    /// The classes shown; empty shows every puzzle.
    var classFilter: CheckpointHistory.Classes = [] { didSet { if classFilter != oldValue { refreshRows() } } }
    var page = 0 { didSet { if page != oldValue { refreshImage() } } }
    /// Puzzle indices in display order, after the class filter.
    private(set) var rows: [Int] = []
    /// The page on screen; nil while none is drawn.
    private(set) var drawn: DrawnPage?
    var image: CGImage? { drawn?.image }
    /// The puzzle and checkpoint under the pointer, when it is over the raster.
    private(set) var hovered: String?
    /// Increases with every load, so work started for an earlier history is
    /// never published over a later one.
    private var generation = 0
    /// Increases with every render request; a render queued behind a newer
    /// one is skipped before it draws.
    nonisolated private let latestRender = OSAllocatedUnfairLock(initialState: 0)

    var pageCount: Int { max(1, (rows.count + Self.pageRows - 1) / Self.pageRows) }

    var history: CheckpointHistoryData? {
        if case .loaded(let data) = state { return data }
        return nil
    }

    private static let queue = DispatchQueue(label: "AblationCheckpointHistoryModel", qos: .userInitiated)

    /// Ask for a history folder, then read it.
    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.message = "Choose a --checkpoint-history output folder"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        load(url)
    }

    func load(_ folder: URL) {
        generation += 1
        let requested = generation
        state = .loading
        rows = []
        drawn = nil
        pinned = nil
        Self.queue.async { [weak self] in
            let result = Result { try CheckpointHistoryData.read(folder: folder) }
            Task { @MainActor in
                guard let self, self.generation == requested else { return }
                switch result {
                case .success(let data):
                    self.state = .loaded(data)
                    self.refreshRows()
                case .failure(let error):
                    self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    func toggle(_ classes: CheckpointHistory.Classes) {
        if classFilter.contains(classes) { classFilter.remove(classes) } else { classFilter.insert(classes) }
    }

    private func refreshRows() {
        guard let history else { return }
        let order = self.order, filter = self.classFilter, requested = generation
        Self.queue.async { [weak self] in
            let rows = Self.rows(history, order: order, filter: filter)
            Task { @MainActor in
                guard let self, self.generation == requested, self.order == order, self.classFilter == filter else { return }
                self.rows = rows
                // One render per new row order: page 0's (a page change
                // renders it through `page`'s observer).
                if self.page != 0 { self.page = 0 } else { self.refreshImage() }
            }
        }
    }

    private func refreshImage() {
        guard let history else { return }
        let rows = self.rows, page = self.page, requested = generation
        let render = latestRender.withLock { latest -> Int in
            latest += 1
            return latest
        }
        let latestRender = self.latestRender
        Self.queue.async { [weak self] in
            guard latestRender.withLock({ $0 }) == render else { return }
            let drawn = Self.render(history, rows: rows, page: page)
            Task { @MainActor in
                guard let self, self.generation == requested, self.rows == rows, self.page == page else { return }
                self.drawn = drawn
            }
        }
    }

    /// Puzzle indices passing `filter` (any of its classes), in `order`
    /// (ties by set order; never-solved puzzles last for solve orders).
    nonisolated static func rows(_ history: CheckpointHistoryData, order: Order, filter: CheckpointHistory.Classes) -> [Int] {
        let kept = history.puzzles.filter { filter.isEmpty || !$0.classes.intersection(filter).isEmpty }
        let sorted: [CheckpointHistoryData.Puzzle]
        switch order {
        case .setOrder: sorted = kept
        case .firstSolve: sorted = kept.sorted { ($0.firstSolvedStep ?? Int.max, $0.index) < ($1.firstSolvedStep ?? Int.max, $1.index) }
        case .lastSolve: sorted = kept.sorted { ($0.lastSolvedStep ?? Int.max, $0.index) < ($1.lastSolvedStep ?? Int.max, $1.index) }
        case .flips: sorted = kept.sorted { ($1.flips, $0.index) < ($0.flips, $1.index) }
        }
        return sorted.map(\.index)
    }

    /// Each checkpoint's first pixel column: checkpoint k starts at
    /// k + its step's share of `proportionalWidth`, so every checkpoint
    /// (short off-grid intervals and the last one included) gets at least one
    /// pixel and longer intervals are wider. The raster is
    /// `proportionalWidth + steps.count` pixels wide.
    nonisolated static func columnStarts(steps: [Int]) -> [Int] {
        guard let first = steps.first, let last = steps.last, last > first else { return Array(steps.indices) }
        return steps.enumerated().map { k, step in
            k + Int((Double(step - first) / Double(last - first) * Double(proportionalWidth)).rounded(.down))
        }
    }

    nonisolated static func rasterWidth(steps: [Int]) -> Int { proportionalWidth + steps.count }

    /// The checkpoint drawn at pixel column `x` (the last start at or before it).
    nonisolated static func checkpoint(atPixel x: Int, starts: [Int]) -> Int {
        var low = 0, high = starts.count - 1
        while low < high {
            let mid = (low + high + 1) / 2
            if starts[mid] <= x { low = mid } else { high = mid - 1 }
        }
        return low
    }

    /// The puzzle a click on the raster picked (its history index, its row
    /// ID and the history's set), for its puzzle card (A11); nil until a
    /// click.
    private(set) var pinned: (index: Int, id: String, setFingerprintSHA256: String?)?

    /// Picks the puzzle drawn at a clicked point of the image on screen.
    func pin(at point: CGPoint) {
        guard let history, let puzzle = drawn?.puzzle(atPixelRow: Int(point.y)) else { return }
        let entry = history.puzzles[puzzle]
        pinned = (entry.index, entry.id, history.setFingerprintSHA256)
    }

    /// The hover text for a point of the image on screen.
    func hover(at point: CGPoint?) {
        guard let point, let history, point.x >= 0, let puzzle = drawn?.puzzle(atPixelRow: Int(point.y)) else {
            hovered = nil
            return
        }
        let k = Self.checkpoint(atPixel: Int(point.x), starts: Self.columnStarts(steps: history.steps))
        let entry = history.puzzles[puzzle]
        let rank = history.raster[puzzle * history.steps.count + k]
        hovered = "puzzle \(entry.id) (\(entry.category), rating \(entry.rating.map(String.init) ?? "none"), "
            + "\(entry.classes.names.joined(separator: ", "))) at step \(history.steps[k]): rank \(rank == 255 ? "255 or worse" : String(rank))"
    }

    /// One page of rows as an RGBA image: solved (rank 1) dark, ranks 2-5 a
    /// middle tone, worse ranks lighter the worse they are.
    nonisolated static func render(_ history: CheckpointHistoryData, rows: [Int], page: Int) -> DrawnPage? {
        let pageRows = Array(rows.dropFirst(page * pageRows).prefix(pageRows))
        guard !pageRows.isEmpty else { return nil }
        let width = rasterWidth(steps: history.steps), height = pageRows.count
        let starts = columnStarts(steps: history.steps)
        let columns = (0..<width).map { checkpoint(atPixel: $0, starts: starts) }
        let stride = history.steps.count
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for (y, puzzle) in pageRows.enumerated() {
            for x in 0..<width {
                let rank = history.raster[puzzle * stride + columns[x]]
                let (r, g, b) = AblationCheckpointPalette.rgb(rank: rank)
                let o = (y * width + x) * 4
                pixels[o] = r; pixels[o + 1] = g; pixels[o + 2] = b; pixels[o + 3] = 255
            }
        }
        let data = Data(pixels) as CFData
        guard let provider = CGDataProvider(data: data),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return DrawnPage(image: image, puzzles: pageRows)
    }
}

/// The raster's colors, in one place (`AblationBrowserStyle` holds the
/// browser's SwiftUI colors; this is the bitmap's RGB form).
enum AblationCheckpointPalette {
    /// Solved: the browser's gain blue.
    static let solved: (UInt8, UInt8, UInt8) = (0, 122, 255)
    /// Right move in the top 5: amber.
    static let top5: (UInt8, UInt8, UInt8) = (255, 179, 64)

    static func rgb(rank: UInt8) -> (UInt8, UInt8, UInt8) {
        switch rank {
        case 1: return solved
        case 2...5: return top5
        default:
            // Rank 6 is mid gray, fading to near white at 255.
            let t = Double(Int(rank) - 6) / 249.0
            let v = UInt8(140 + 105 * t)
            return (v, v, v)
        }
    }

    static let legend: [(label: String, rank: UInt8)] = [("solved", 1), ("rank 2-5", 3), ("rank 6", 6), ("rank 255+", 255)]
}
