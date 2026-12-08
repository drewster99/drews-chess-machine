import Foundation

/// Every candidate Engram feature set the frequency analysis counts
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Feature
/// sets and exact keys" and "Third pass"). Each turns a position's square
/// codes (`EngramSquareCodes`, side-to-move frame) into exact packed keys, each
/// with the region of the board it reads, so the move signal can tell whether
/// the played move touches what the key saw.
///
/// The 3×3 family's key arithmetic lives in `EngramFeatureVariant`; the other
/// six sets are packed here. Pawn code (2 bits): 0 no pawn (empty or any other
/// piece), 1 my pawn, 2 their pawn, 3 off the board.
enum EngramFeatureSet: String, CaseIterable, Sendable {
    case patch3x3 = "patch3x3"
    case patch3x3Rank = "patch3x3_rank"
    case patch3x3File = "patch3x3_file"
    case patch3x3Square = "patch3x3_square"
    /// 25 pawn codes around the centre, 2 bits each (50 bits), one key per square.
    case pawnWindow5x5 = "pawn_window5x5"
    /// Pawns on chess ranks 2–7 (plan ranks 1–6) of a file and its two
    /// neighbours, 2 bits each, then the file (39 bits); one key per file.
    case pawnFiles = "pawn_files"
    /// The pieces along one line in walk order, 4 bits each, then piece count,
    /// line type and line id (42 bits); one key per line (46 lines).
    case rays = "rays"
    /// The 3×3 patch around each king, then the king's square and a side bit
    /// (0 mine, 1 theirs) (42 bits); two keys.
    case kingZone = "king_zone"
    /// Counts of P, N, B, R, Q, mine then theirs, 4 bits each (40 bits); one key.
    case material = "material"
    /// The 8 knight-jump squares around a square, base 14 (31 bits); one key per square.
    case knightSquares = "knight_squares"

    /// The 3×3 variant behind this set, for the four 3×3 sets.
    var windowVariant: EngramFeatureVariant? {
        switch self {
        case .patch3x3: return .patch3x3
        case .patch3x3Rank: return .patch3x3Rank
        case .patch3x3File: return .patch3x3File
        case .patch3x3Square: return .patch3x3Square
        case .pawnWindow5x5, .pawnFiles, .rays, .kingZone, .material, .knightSquares: return nil
        }
    }

    var keyBits: Int {
        if let w = windowVariant { return w.keyBits }
        switch self {
        case .pawnWindow5x5: return 50
        case .pawnFiles: return 39
        case .rays: return 42
        case .kingZone: return 42
        case .material: return 40
        case .knightSquares: return 31
        case .patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square: preconditionFailure("handled above")
        }
    }

    var keysPerPosition: Int {
        switch self {
        case .patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square, .pawnWindow5x5, .knightSquares: return 64
        case .pawnFiles: return 8
        case .rays: return EngramLines.count
        case .kingZone: return 2
        case .material: return 1
        }
    }

    // MARK: Keys

    /// Calls `body(key, regionID)` for each of the position's keys. The
    /// region ID indexes `regions` (−1: the key reads no particular squares).
    func forEachKey(_ codes: EngramSquareCodes, _ body: (UInt64, Int) -> Void) {
        switch self {
        case .patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square:
            guard let variant = windowVariant else { preconditionFailure("a 3×3 set has a variant") }
            for square in 0..<64 { body(variant.key(codes, square: square), square) }
        case .pawnWindow5x5:
            for square in 0..<64 { body(Self.pawnWindowKey(codes, centre: square), square) }
        case .pawnFiles:
            for file in 0..<8 { body(Self.pawnFilesKey(codes, file: file), file) }
        case .rays:
            for line in 0..<EngramLines.count { body(Self.rayKey(codes, line: line), line) }
        case .kingZone:
            let kings = Self.kingSquares(codes)
            body(Self.kingZoneKey(codes, kingSquare: kings.mine, side: 0), kings.mine)
            body(Self.kingZoneKey(codes, kingSquare: kings.theirs, side: 1), kings.theirs)
        case .material:
            body(Self.materialKey(codes), -1)
        case .knightSquares:
            for square in 0..<64 { body(Self.knightKey(codes, centre: square), square) }
        }
    }

    /// Pawn code of the square at plan (rank, file).
    static func pawnCode(_ codes: EngramSquareCodes, rank: Int, file: Int) -> UInt64 {
        guard (0..<8).contains(rank), (0..<8).contains(file) else { return 3 }
        switch codes.codes[rank * 8 + file] {
        case 1: return 1
        case 7: return 2
        default: return 0
        }
    }

    static func pawnWindowKey(_ codes: EngramSquareCodes, centre: Int) -> UInt64 {
        let rank = centre / 8, file = centre % 8
        var key: UInt64 = 0
        for dr in -2...2 {
            for df in -2...2 {
                let slot = UInt64((dr + 2) * 5 + (df + 2))
                key |= pawnCode(codes, rank: rank + dr, file: file + df) << (2 * slot)
            }
        }
        return key
    }

    static func pawnFilesKey(_ codes: EngramSquareCodes, file: Int) -> UInt64 {
        var key: UInt64 = 0
        for j in 0..<3 {
            for k in 0..<6 {
                let slot = UInt64(j * 6 + k)
                key |= pawnCode(codes, rank: k + 1, file: file - 1 + j) << (2 * slot)
            }
        }
        return key | (UInt64(file) << 36)
    }

    static func rayKey(_ codes: EngramSquareCodes, line: Int) -> UInt64 {
        return rayKey(line: EngramLines.all[line]) { codes.codes[$0] }
    }

    static func rayKey(line l: EngramLines.Line, codeAt: (Int) -> UInt8) -> UInt64 {
        var key: UInt64 = 0
        var n: UInt64 = 0
        for square in l.squares {
            let code = UInt64(codeAt(square))
            guard code != 0 else { continue }
            key |= code << (4 * n)
            n += 1
        }
        return key | (n << 32) | (UInt64(l.type) << 36) | (UInt64(l.id) << 38)
    }

    /// Plan squares of my king (code 6) and their king (code 12); exactly one
    /// each in every position the analysis reads.
    static func kingSquares(_ codes: EngramSquareCodes) -> (mine: Int, theirs: Int) {
        var mine = -1, theirs = -1
        for (square, code) in codes.codes.enumerated() {
            if code == 6 { precondition(mine < 0, "two kings of the side to move"); mine = square }
            if code == 12 { precondition(theirs < 0, "two opposing kings"); theirs = square }
        }
        precondition(mine >= 0 && theirs >= 0, "a position without both kings")
        return (mine, theirs)
    }

    static func kingZoneKey(_ codes: EngramSquareCodes, kingSquare: Int, side: UInt64) -> UInt64 {
        EngramFeatureVariant.patch(codes, rank: kingSquare / 8, file: kingSquare % 8)
            | (UInt64(kingSquare) << 35) | (side << 41)
    }

    static func materialKey(_ codes: EngramSquareCodes) -> UInt64 {
        var counts = [UInt64](repeating: 0, count: 10)   // P N B R Q mine, then theirs
        for code in codes.codes where code != 0 {
            let c = Int(code)
            if c >= 1 && c <= 5 { counts[c - 1] += 1 }
            if c >= 7 && c <= 11 { counts[c - 2] += 1 }
        }
        var key: UInt64 = 0
        for (i, n) in counts.enumerated() {
            precondition(n <= 15, "more than 15 of one piece type")
            key |= n << UInt64(4 * i)
        }
        return key
    }

    /// Knight jumps in the plan's fixed order, as (dr, df).
    static let knightJumps: [(dr: Int, df: Int)] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]

    static func knightKey(_ codes: EngramSquareCodes, centre: Int) -> UInt64 {
        let rank = centre / 8, file = centre % 8
        var key: UInt64 = 0
        var place: UInt64 = 1
        for jump in knightJumps {
            key += UInt64(codes.code(rank: rank + jump.dr, file: file + jump.df)) * place
            place *= EngramSquareCodes.codeBase
        }
        return key
    }

    // MARK: Regions (move signal)

    /// One region: its anchor square (move offsets are measured from it) and
    /// the board squares it reads, as a bitboard.
    struct Region {
        let anchor: Int
        let mask: UInt64
        func contains(_ square: Int) -> Bool { (mask >> UInt64(square)) & 1 == 1 }
    }

    /// This set's regions by region ID; empty for material.
    var regions: [Region] { Self.regionTables[self] ?? [] }

    private static func windowMask(centre: Int, radius: Int) -> UInt64 {
        var mask: UInt64 = 0
        for dr in -radius...radius {
            for df in -radius...radius {
                let r = centre / 8 + dr, f = centre % 8 + df
                if (0..<8).contains(r) && (0..<8).contains(f) { mask |= 1 << UInt64(r * 8 + f) }
            }
        }
        return mask
    }

    private static let regionTables: [EngramFeatureSet: [Region]] = {
        var tables: [EngramFeatureSet: [Region]] = [:]
        let windows3 = (0..<64).map { Region(anchor: $0, mask: windowMask(centre: $0, radius: 1)) }
        for set in [EngramFeatureSet.patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square, .kingZone] {
            tables[set] = windows3
        }
        tables[.pawnWindow5x5] = (0..<64).map { Region(anchor: $0, mask: windowMask(centre: $0, radius: 2)) }
        tables[.knightSquares] = (0..<64).map { centre in
            var mask: UInt64 = 0
            for jump in knightJumps {
                let r = centre / 8 + jump.dr, f = centre % 8 + jump.df
                if (0..<8).contains(r) && (0..<8).contains(f) { mask |= 1 << UInt64(r * 8 + f) }
            }
            return Region(anchor: centre, mask: mask)
        }
        tables[.pawnFiles] = (0..<8).map { file in
            var mask: UInt64 = 0
            for f in (file - 1)...(file + 1) where (0..<8).contains(f) {
                for r in 1...6 { mask |= 1 << UInt64(r * 8 + f) }
            }
            return Region(anchor: file, mask: mask)
        }
        tables[.rays] = EngramLines.all.map { line in
            Region(anchor: line.squares[0], mask: line.squares.reduce(UInt64(0)) { $0 | (1 << UInt64($1)) })
        }
        return tables
    }()

    // MARK: Reading keys back

    /// Pieces (codes 1–12, or pawns for the pawn sets) a key holds.
    func pieceCount(ofKey key: UInt64) -> Int {
        if windowVariant != nil { return EngramFeatureVariant.pieceCount(ofKey: key) }
        switch self {
        case .pawnWindow5x5:
            return (0..<25).filter { let c = (key >> UInt64(2 * $0)) & 3; return c == 1 || c == 2 }.count
        case .pawnFiles:
            return (0..<18).filter { let c = (key >> UInt64(2 * $0)) & 3; return c == 1 || c == 2 }.count
        case .rays:
            return Int((key >> 32) & 0xF)
        case .kingZone:
            return EngramFeatureVariant.pieceCount(ofKey: key)
        case .material:
            return (0..<10).reduce(0) { $0 + Int((key >> UInt64(4 * $1)) & 0xF) }
        case .knightSquares:
            var patch = key
            var pieces = 0
            for _ in 0..<8 {
                let c = patch % EngramSquareCodes.codeBase
                if c >= 1 && c <= 12 { pieces += 1 }
                patch /= EngramSquareCodes.codeBase
            }
            return pieces
        case .patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square:
            preconditionFailure("handled above")
        }
    }

    static let pieceSymbols: [Character] = [".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k", "#"]
    static let pawnSymbols: [Character] = [".", "P", "p", "#"]

    /// Readable form for the dumps: grid rows from the top (toward the
    /// opponent) down, separated by `/` — mine uppercase, theirs lowercase,
    /// `.` empty, `#` off the board, `-` a square the key does not read, `o`
    /// the centre a knight key is read around — then what else the key holds.
    /// Material is plain text. No commas (the CSVs do not quote this field).
    func readable(_ key: UInt64) -> String {
        if let w = windowVariant { return w.readable(key) }
        switch self {
        case .pawnWindow5x5:
            var rows: [String] = []
            for dr in stride(from: 2, through: -2, by: -1) {
                rows.append(String((-2...2).map { df in
                    Self.pawnSymbols[Int((key >> UInt64(2 * ((dr + 2) * 5 + (df + 2)))) & 3)]
                }))
            }
            return rows.joined(separator: "/")
        case .pawnFiles:
            var rows: [String] = []
            for k in stride(from: 5, through: 0, by: -1) {
                rows.append(String((0..<3).map { j in Self.pawnSymbols[Int((key >> UInt64(2 * (j * 6 + k))) & 3)] }))
            }
            return rows.joined(separator: "/") + " file=\(key >> 36)"
        case .rays:
            let n = Int((key >> 32) & 0xF)
            let type = Int((key >> 36) & 3)
            let id = Int((key >> 38) & 0xF)
            let pieces = String((0..<n).map { Self.pieceSymbols[Int((key >> UInt64(4 * $0)) & 0xF)] })
            return (pieces.isEmpty ? "-" : pieces) + " \(EngramLines.typeNames[type])=\(id)"
        case .kingZone:
            let patch = key & ((1 << EngramFeatureVariant.patchBits) - 1)
            let king = (key >> 35) & 63
            let side = (key >> 41) & 1 == 0 ? "mine" : "theirs"
            return EngramFeatureVariant.patch3x3.readable(patch) + " king=\(king) \(side)"
        case .material:
            let names = ["P", "N", "B", "R", "Q"]
            let mine = (0..<5).map { "\(names[$0])\((key >> UInt64(4 * $0)) & 0xF)" }.joined(separator: " ")
            let theirs = (0..<5).map { "\(names[$0].lowercased())\((key >> UInt64(4 * ($0 + 5))) & 0xF)" }.joined(separator: " ")
            return mine + " | " + theirs
        case .knightSquares:
            var grid = Array(repeating: Array(repeating: Character("-"), count: 5), count: 5)
            grid[2][2] = "o"
            var patch = key
            for jump in Self.knightJumps {
                grid[2 - jump.dr][2 + jump.df] = Self.pieceSymbols[Int(patch % EngramSquareCodes.codeBase)]
                patch /= EngramSquareCodes.codeBase
            }
            return grid.map { String($0) }.joined(separator: "/")
        case .patch3x3, .patch3x3Rank, .patch3x3File, .patch3x3Square:
            preconditionFailure("handled above")
        }
    }

    /// Parse `--engram-sets` names (`all` = every set).
    static func parseList(_ text: String) -> [EngramFeatureSet]? {
        if text == "all" { return allCases }
        var sets: [EngramFeatureSet] = []
        for name in text.split(separator: ",") {
            guard let set = EngramFeatureSet(rawValue: String(name)), !sets.contains(set) else { return nil }
            sets.append(set)
        }
        return sets.isEmpty ? nil : sets
    }
}

/// The 46 lines the rays set walks: 8 ranks (a → h), 8 files (rank 0 → 7),
/// 15 diagonals in the a1–h8 direction (id = rank − file + 7) and 15
/// anti-diagonals (id = rank + file), both walked by ascending rank.
enum EngramLines {
    struct Line {
        let type: Int
        let id: Int
        let squares: [Int]
    }

    enum Direction: Int, CaseIterable {
        case rank, file, diagonal, antidiagonal

        var lines: [Line] { linesByDirection[rawValue] }

        func line(containing square: Int) -> Line {
            lines[lineIndexBySquare[rawValue][square]]
        }
    }

    private static let linesByDirection = Direction.allCases.map { direction in
        all.filter { $0.type == direction.rawValue }
    }

    private static let lineIndexBySquare = linesByDirection.map { lines in
        var indices = Array(repeating: -1, count: 64)
        for (index, line) in lines.enumerated() {
            for square in line.squares { indices[square] = index }
        }
        return indices
    }

    static let typeNames = ["rank", "file", "diag", "anti"]

    static let all: [Line] = {
        var lines: [Line] = []
        for r in 0..<8 { lines.append(Line(type: 0, id: r, squares: (0..<8).map { r * 8 + $0 })) }
        for f in 0..<8 { lines.append(Line(type: 1, id: f, squares: (0..<8).map { $0 * 8 + f })) }
        for d in 0..<15 {
            lines.append(Line(type: 2, id: d, squares: (0..<8).compactMap { r in
                let f = r - (d - 7)
                return (0..<8).contains(f) ? r * 8 + f : nil
            }))
        }
        for a in 0..<15 {
            lines.append(Line(type: 3, id: a, squares: (0..<8).compactMap { r in
                let f = a - r
                return (0..<8).contains(f) ? r * 8 + f : nil
            }))
        }
        return lines
    }()

    static var count: Int { all.count }
}
