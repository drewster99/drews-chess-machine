import Foundation
import os

/// A puzzle filter over a whole ablation run (`NETWORK_INSIGHT_PLAN.md` R11 /
/// R12): a set of themes (categories and tags; any or all of them) and a
/// rating range. What it keeps is counted on the run's solved-bit index
/// (`AblationFilterIndex`), and every statistic comes from `AblationSummary`'s
/// count forms (ST5), so a filter equal to a stored cell gives the cell's
/// counts and p.
struct AblationPuzzleFilter: Equatable, Sendable {
    enum Match: String, CaseIterable, Sendable {
        /// A puzzle with at least one of the themes.
        case any
        /// A puzzle with every theme.
        case all
    }

    /// ST6: the full range is no rating filter (unrated puzzles stay in);
    /// a bounded range keeps rated puzzles inside it only.
    enum RatingRange: Equatable, Sendable {
        case full
        case bounded(ClosedRange<Int>)

        /// Whether a puzzle rated `rating` (nil: unrated) is kept.
        func keeps(_ rating: Int?) -> Bool {
            switch self {
            case .full: return true
            case .bounded(let range):
                guard let rating else { return false }
                return range.contains(rating)
            }
        }
    }

    /// Categories and tags (a rating band is a `rating` range, not a theme).
    var themes: Set<AblationTheme> = []
    var match: Match = .any
    var rating: RatingRange = .full

    /// Whether the filter keeps every puzzle.
    var keepsEverything: Bool { themes.isEmpty && rating == .full }

    /// A readable description ("tags fork + pin (any) · rating 1200-1599").
    var description: String {
        var parts: [String] = []
        if !themes.isEmpty {
            parts.append(themes.sorted().map(\.label).joined(separator: " + ") + (themes.count > 1 ? " (\(match.rawValue))" : ""))
        }
        if case .bounded(let range) = rating { parts.append("rating \(range.lowerBound)-\(range.upperBound)") }
        return parts.isEmpty ? "every puzzle" : parts.joined(separator: " · ")
    }
}

/// A run's puzzles and solved bits, loaded for the filter: `puzzles.json`
/// joined to `index/solved.bits` by row order, each record's row as 64-bit
/// words (padding bits 0), and which rows pair as a unit's pass and its
/// site's intact pass.
struct AblationFilterIndex: Sendable {
    let puzzles: [AblationRunFolder.IndexedPuzzle]
    /// UInt64 words per row.
    let words: Int
    /// Every row, `words` apart, in the index's record order.
    let rows: [UInt64]
    /// A record file's row number.
    let rowOfRecord: [String: Int]
    let intactLayout: AblationRunFolder.StoredRun.IntactLayout
    /// What the index and the set check record about provenance (a
    /// schema-1 run's tags, read from the set as it is now).
    let notes: [String]
    /// Each category's, tag's and side to move's puzzles as a bitset
    /// (`words` long).
    let themeBits: [AblationTheme: [UInt64]]
    /// Every puzzle's rating (nil: unrated), in puzzle order.
    let ratings: [Int?]
    /// log(k!) up to the puzzle count: every unit's McNemar p of a recompute.
    let logFactorials: AblationSummary.LogFactorials

    enum LoadError: Error, LocalizedError {
        case noIndex(String)
        case stale([String])
        case mismatch(String)

        var errorDescription: String? {
            switch self {
            case .noIndex(let folder): return "\(folder) has no puzzle index (run --ablation-index)"
            case .stale(let records):
                return "the run's index is out of date for \(records.count) record(s) ("
                    + records.prefix(3).joined(separator: ", ") + (records.count > 3 ? ", …" : "") + "); run --ablation-index"
            case .mismatch(let detail): return detail
            }
        }
    }

    /// Reads the run folder's `puzzles.json`, `index/solved.bits` and
    /// manifest; refuses an index that is out of date with the records
    /// (`AblationRunIndex.staleRecords`) or of another set than the
    /// puzzle index. Synchronous file work: call off the main actor.
    static func load(runFolder: URL) throws -> AblationFilterIndex {
        guard let index = try AblationRunIndex.read(runFolder: runFolder) else { throw LoadError.noIndex(runFolder.path) }
        let puzzleIndex = try AblationRunFolder.PuzzleIndex.read(at: AblationRunFolder.puzzlesURL(runFolder))
        guard puzzleIndex.puzzles.count == index.header.puzzles,
              puzzleIndex.setFingerprintSHA256 == index.header.setFingerprintSHA256 else {
            throw LoadError.mismatch("puzzles.json (\(puzzleIndex.puzzles.count) puzzles) and index/solved.bits "
                + "(\(index.header.puzzles)) are of different sets")
        }
        let stale = try index.staleRecords(in: runFolder.appendingPathComponent("passes"))
        guard stale.isEmpty else { throw LoadError.stale(stale) }
        // The puzzles' categories, ratings and tags must be the run's (its
        // breakdown fingerprint): a set with the same positions and other
        // tags would silently change what a filter keeps.
        let run = try AblationRunFolder.readStoredRun(runFolder)
        let breakdown = puzzleIndex.puzzles.map { AblationSummary.Puzzle(category: $0.category, rating: $0.rating, tags: $0.tags) }
        // Each puzzle's side to move, from its position (the stored
        // `side_to_move` cells' groups).
        let sides = try puzzleIndex.puzzles.map { puzzle -> PieceColor in
            do {
                return try FENParser.parse(puzzle.fen).currentPlayer
            } catch {
                throw LoadError.mismatch("puzzles.json: puzzle \(puzzle.name): \(error.localizedDescription)")
            }
        }
        let setNotes = try run.requireSameSet(AblationRunFolder.SetIdentity(
            id: puzzleIndex.setID, fingerprintSHA256: puzzleIndex.setFingerprintSHA256, puzzles: puzzleIndex.puzzles.count,
            breakdownFingerprintSHA256: AblationRunFolder.breakdownFingerprint(breakdown)))
        return AblationFilterIndex(index: index, puzzles: puzzleIndex.puzzles, sidesToMove: sides, intactLayout: run.intactLayout,
                                   notes: setNotes)
    }

    /// `sidesToMove`: each puzzle's side to move, in puzzle order.
    init(index: AblationRunIndex, puzzles: [AblationRunFolder.IndexedPuzzle], sidesToMove: [PieceColor],
         intactLayout: AblationRunFolder.StoredRun.IntactLayout, notes setNotes: [String]) {
        precondition(sidesToMove.count == puzzles.count, "one side to move per puzzle")
        self.puzzles = puzzles
        self.intactLayout = intactLayout
        notes = index.header.notes + setNotes.filter { !index.header.notes.contains($0) }
        let words = (index.header.puzzles + 63) / 64
        self.words = words
        let rowBytes = index.header.rowBytes
        var rows = [UInt64](repeating: 0, count: index.header.records.count * words)
        index.rows.withUnsafeBytes { source in
            rows.withUnsafeMutableBytes { target in
                for record in 0..<index.header.records.count {
                    // Little-endian words: byte k of a row is bits 8k…8k+7,
                    // as the index packs puzzle i at byte i / 8, bit i % 8.
                    let from = source.baseAddress.map { UnsafeRawBufferPointer(start: $0 + record * rowBytes, count: rowBytes) }
                    let to = UnsafeMutableRawBufferPointer(rebasing: target[(record * words * 8)..<(record * words * 8 + rowBytes)])
                    if let from { to.copyMemory(from: from) }
                }
            }
        }
        self.rows = rows
        var rowOfRecord: [String: Int] = [:]
        for (row, entry) in index.header.records.enumerated() { rowOfRecord[entry.file] = row }
        self.rowOfRecord = rowOfRecord
        var themeBits: [AblationTheme: [UInt64]] = [:]
        for (i, puzzle) in puzzles.enumerated() {
            let bit: UInt64 = 1 << UInt64(i % 64)
            let side = AblationTheme(kind: AblationSummary.Kind.sideToMove, key: AblationSummary.sideToMoveKey(sidesToMove[i]))
            for theme in [AblationTheme(kind: AblationSummary.Kind.category, key: puzzle.category), side]
                + Set(puzzle.tags).map({ AblationTheme(kind: AblationSummary.Kind.tag, key: $0) }) {
                themeBits[theme, default: [UInt64](repeating: 0, count: words)][i / 64] |= bit
            }
        }
        self.themeBits = themeBits
        ratings = puzzles.map(\.rating)
        logFactorials = AblationSummary.LogFactorials(upTo: puzzles.count)
    }

    /// The puzzles `filter` keeps as a bitset (`words` long, padding bits
    /// 0), how many, and how many that passed the themes a bounded rating
    /// range dropped for having no rating (ST6). Themes are OR-ed (any) or
    /// AND-ed (all) from their bitsets; a theme no puzzle has is empty.
    func membership(_ filter: AblationPuzzleFilter) -> (mask: [UInt64], kept: Int, unratedDropped: Int) {
        var mask: [UInt64]
        if filter.themes.isEmpty {
            mask = [UInt64](repeating: ~0, count: words)
            let tail = puzzles.count % 64
            if tail != 0, words > 0 { mask[words - 1] = (1 << UInt64(tail)) - 1 }
        } else {
            let empty = [UInt64](repeating: 0, count: words)
            let sets = filter.themes.map { themeBits[$0] ?? empty }
            mask = sets[0]
            for other in sets.dropFirst() {
                for w in 0..<words { mask[w] = filter.match == .any ? mask[w] | other[w] : mask[w] & other[w] }
            }
        }
        var unratedDropped = 0
        if filter.rating != .full {
            for i in 0..<puzzles.count where mask[i / 64] & (1 << UInt64(i % 64)) != 0 && !filter.rating.keeps(ratings[i]) {
                mask[i / 64] &= ~(1 << UInt64(i % 64))
                if ratings[i] == nil { unratedDropped += 1 }
            }
        }
        return (mask, mask.reduce(0) { $0 + $1.nonzeroBitCount }, unratedDropped)
    }

    /// The intact record a pass of `site` pairs with.
    func intactRecordFile(site: String) -> String {
        AblationRunFolder.intactRecordFile(layout: intactLayout, site: site)
    }

    /// The row numbers of a pass and its site's intact pass.
    func rows(passID: String, site: String) throws -> (intact: Int, ablated: Int) {
        let ablatedFile = "\(passID).bin", intactFile = intactRecordFile(site: site)
        guard let ablated = rowOfRecord[ablatedFile] else { throw LoadError.mismatch("the index holds no record \(ablatedFile)") }
        guard let intact = rowOfRecord[intactFile] else { throw LoadError.mismatch("the index holds no record \(intactFile)") }
        return (intact, ablated)
    }

    /// Puzzle `index`, or nil outside the run.
    func puzzle(_ index: Int) -> AblationRunFolder.IndexedPuzzle? {
        puzzles.indices.contains(index) ? puzzles[index] : nil
    }

    /// Whether puzzle `puzzle` is solved in row `row`.
    func isSolved(row: Int, puzzle: Int) -> Bool {
        rows[row * words + puzzle / 64] & (1 << UInt64(puzzle % 64)) != 0
    }

    /// The passes of `passes` whose removal changes puzzle `puzzle` (A11's
    /// puzzle card): lost, solved by the site's intact pass and missed by the
    /// pass; gained, the reverse. Read from the same rows as a filter's
    /// lists (`changedPuzzles`), in `passes`' order.
    func changes(puzzle: Int, passes: [AblationFilterPass]) throws -> (lost: [AblationFilterPass], gained: [AblationFilterPass]) {
        guard puzzles.indices.contains(puzzle) else { throw LoadError.mismatch("the run has no puzzle \(puzzle)") }
        var lost: [AblationFilterPass] = []
        var gained: [AblationFilterPass] = []
        for pass in passes {
            let pair = try rows(passID: pass.passID, site: pass.site)
            let before = isSolved(row: pair.intact, puzzle: puzzle), after = isSolved(row: pair.ablated, puzzle: puzzle)
            if before, !after { lost.append(pass) }
            if !before, after { gained.append(pass) }
        }
        return (lost, gained)
    }
}

/// One unit's numbers under a filter.
struct AblationFilterUnitResult: Sendable, Equatable, Identifiable {
    /// ST4: what the specificity of the filtered group is.
    enum Specificity: Sendable, Equatable {
        /// The filter keeps fewer than `minimumCellPuzzles`: counts only.
        case smallGroup
        /// The puzzles outside the filter are fewer than
        /// `minimumCellPuzzles` (a filter keeping every puzzle has none).
        case noComplement
        case tested(contrast: Double, p: Double, q: Double, flagged: Bool)
    }

    let passID: String
    let unit: String
    let site: String
    let index: Int?
    let puzzles: Int
    let intactSolved: Int
    let solved: Int
    let lost: Int
    let gained: Int
    /// nil when the filter keeps no puzzle.
    let statistics: AblationSummary.CellStatistics?
    /// BY q over every unit of the run (ST1, ST7); nil for a small group.
    let q: Double?
    let flagged: Bool
    let specificity: Specificity
    /// The unit's change in solve rate over every puzzle (context, ST2).
    let overallDeltaRate: Double

    var id: String { passID }
    var deltaSolved: Int { solved - intactSolved }
    var small: Bool { puzzles < AblationSummary.minimumCellPuzzles }
}

/// A filter's numbers for every unit of one method.
struct AblationFilterResult: Sendable, Equatable {
    let filter: AblationPuzzleFilter
    let method: String
    /// Puzzles the filter keeps.
    let puzzles: Int
    /// Puzzles the themes kept that a bounded rating range dropped for
    /// having no rating (ST6).
    let unratedDropped: Int
    let units: [AblationFilterUnitResult]
    /// Seconds of the recompute (counting, statistics and BY).
    let seconds: Double
    /// ST3: a filter chosen interactively is exploratory.
    static let exploratoryLabel = "exploratory (filter chosen after looking)"
}

/// A pass of the run, as the filter needs it.
struct AblationFilterPass: Sendable, Equatable {
    let passID: String
    let unit: String
    let site: String
    let index: Int?
}

extension AblationFilterIndex {
    /// The filter's numbers for every pass in `passes` (one method):
    /// counts from the bits, then `AblationSummary`'s cell statistics,
    /// contrast and BY over all of `passes` (ST1, ST7). Counting runs in
    /// parallel; the families are corrected once every count is in.
    func compute(_ filter: AblationPuzzleFilter, method: String, passes: [AblationFilterPass]) throws -> AblationFilterResult {
        let start = DispatchTime.now().uptimeNanoseconds
        let (mask, kept, unratedDropped) = membership(filter)
        let pairs = try passes.map { try rows(passID: $0.passID, site: $0.site) }
        struct Counts: Sendable {
            var intactSolved = 0, solved = 0, lost = 0, gained = 0, allLost = 0, allGained = 0
        }
        // Each pass counts on its own; results join under one lock.
        let words = self.words, bits = rows, keep = mask
        let collected = OSAllocatedUnfairLock<[Counts]>(initialState: [Counts](repeating: Counts(), count: passes.count))
        DispatchQueue.concurrentPerform(iterations: passes.count) { p in
            let intact = pairs[p].intact * words, ablated = pairs[p].ablated * words
            // Raw pointers inside the task: the inner loop runs 6,000+
            // times over 1,400+ words per recompute.
            let counted = bits.withUnsafeBufferPointer { b in
                keep.withUnsafeBufferPointer { k in
                    var c = Counts()
                    for w in 0..<words {
                        let i = b[intact + w], a = b[ablated + w], f = k[w]
                        let lostBits = i & ~a, gainedBits = ~i & a
                        c.intactSolved += (i & f).nonzeroBitCount
                        c.solved += (a & f).nonzeroBitCount
                        c.lost += (lostBits & f).nonzeroBitCount
                        c.gained += (gainedBits & f).nonzeroBitCount
                        c.allLost += lostBits.nonzeroBitCount
                        c.allGained += gainedBits.nonzeroBitCount
                    }
                    return c
                }
            }
            collected.withLock { $0[p] = counted }
        }
        let counts = collected.withLock { $0 }
        let total = puzzles.count
        let small = kept < AblationSummary.minimumCellPuzzles
        // ST4 per unit, before the families are corrected.
        enum Pending {
            case smallGroup
            case noComplement
            case tested(difference: Double, p: Double)
        }
        var cellP: [Double] = []
        var contrastP: [Double] = []
        var statistics: [AblationSummary.CellStatistics?] = []
        var pending: [Pending] = []
        for c in counts {
            let stats = kept > 0
                ? AblationSummary.cellStatistics(lost: c.lost, gained: c.gained, intactSolved: c.intactSolved, solved: c.solved,
                                                 count: kept, logFactorials: logFactorials)
                : nil
            statistics.append(stats)
            if let stats, !small { cellP.append(stats.mcnemarP) }
            let inside = AblationSummary.SolveChanges(lost: c.lost, gained: c.gained, unchanged: kept - c.lost - c.gained)
            let all = AblationSummary.SolveChanges(lost: c.allLost, gained: c.allGained, unchanged: total - c.allLost - c.allGained)
            guard let outside = all.complement(of: inside) else {
                throw LoadError.mismatch("the filter counted more changes than the whole set holds")
            }
            if small {
                pending.append(.smallGroup)
            } else if !AblationSummary.hasSpecificity(inside: inside, outside: outside) {
                pending.append(.noComplement)
            } else {
                let contrast = AblationSummary.welch(inside: inside, outside: outside)
                contrastP.append(contrast.p)
                pending.append(.tested(difference: contrast.difference, p: contrast.p))
            }
        }
        let cellQ = AblationSummary.benjaminiYekutieli(cellP)
        let contrastQ = AblationSummary.benjaminiYekutieli(contrastP)
        var nextCell = 0, nextContrast = 0
        var units: [AblationFilterUnitResult] = []
        for (p, pass) in passes.enumerated() {
            let c = counts[p]
            var q: Double?
            var flagged = false
            if let stats = statistics[p], !small {
                let cq = cellQ[nextCell]
                nextCell += 1
                q = cq
                flagged = cq <= AblationSummary.falseDiscoveryRate && abs(stats.deltaSolveRate) >= AblationSummary.minimumEffect
            }
            let specificity: AblationFilterUnitResult.Specificity
            switch pending[p] {
            case .smallGroup: specificity = .smallGroup
            case .noComplement: specificity = .noComplement
            case .tested(let difference, let contrastPValue):
                let cq = contrastQ[nextContrast]
                nextContrast += 1
                specificity = .tested(contrast: difference, p: contrastPValue, q: cq,
                                      flagged: AblationSummary.isFlaggedContrast(difference, q: cq))
            }
            units.append(AblationFilterUnitResult(
                passID: pass.passID, unit: pass.unit, site: pass.site, index: pass.index, puzzles: kept,
                intactSolved: c.intactSolved, solved: c.solved, lost: c.lost, gained: c.gained,
                statistics: statistics[p], q: q, flagged: flagged, specificity: specificity,
                overallDeltaRate: Double(c.allGained - c.allLost) / Double(total)))
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        return AblationFilterResult(filter: filter, method: method, puzzles: kept, unratedDropped: unratedDropped,
                                    units: units, seconds: seconds)
    }

    /// The puzzles `filter` keeps that a pass loses and gains, in puzzle
    /// order (the theme grid's and filter table's puzzle lists).
    func changedPuzzles(passID: String, site: String, filter: AblationPuzzleFilter) throws -> (lost: [Int], gained: [Int]) {
        let pair = try rows(passID: passID, site: site)
        let mask = membership(filter).mask
        var lost: [Int] = []
        var gained: [Int] = []
        for i in 0..<puzzles.count where mask[i / 64] & (1 << UInt64(i % 64)) != 0 {
            let before = isSolved(row: pair.intact, puzzle: i), after = isSolved(row: pair.ablated, puzzle: i)
            if before, !after { lost.append(i) }
            if !before, after { gained.append(i) }
        }
        return (lost, gained)
    }
}
