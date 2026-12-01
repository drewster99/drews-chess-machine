import Foundation

/// The 64 square codes of one position as the Engram feature-set analysis
/// reads them (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`):
/// index = plan square `rank × 8 + file` in the side-to-move frame, rank 0
/// the mover's back rank; code 0 empty, 1–6 my P, N, B, R, Q, K, 7–12 their
/// P, N, B, R, Q, K.
///
/// Read from an encoded position's piece planes rather than from a board, so
/// the perspective is the input encoder's own (decision D1): `BoardEncoder`
/// writes plane `(mine ? 0 : 6) + PieceType.rawValue` at encoder row `row`,
/// with the mover at rows 6–7, so plan rank = 7 − encoder row and the code
/// is plane + 1. Nothing here re-derives the flip.
struct EngramSquareCodes: Equatable {
    /// Code for a square outside the board (padding of a window at the edge).
    static let offBoard: UInt8 = 13
    /// Number of distinct square codes, the base the patch keys pack in.
    static let codeBase: UInt64 = 14
    /// Piece planes at the start of every input encoding's first frame.
    static let piecePlaneCount = 12

    /// Indexed by plan square.
    private(set) var codes: [UInt8]

    init(codes: [UInt8]) {
        precondition(codes.count == 64, "EngramSquareCodes needs 64 squares, got \(codes.count)")
        precondition(codes.allSatisfy { $0 <= 12 }, "a board square code is 0…12")
        self.codes = codes
    }

    /// Reads planes 0–11 of one encoded position (`planes[plane × 64 + row × 8 + col]`).
    ///
    /// Each square must hold at most one piece and every plane value must be
    /// exactly 0 or 1; anything else is not an encoded position and traps,
    /// because counting it would silently count garbage.
    init(encodedPosition planes: UnsafePointer<Float>) {
        var codes = [UInt8](repeating: 0, count: 64)
        for plane in 0..<Self.piecePlaneCount {
            let base = plane * 64
            for row in 0..<8 {
                for col in 0..<8 {
                    let value = planes[base + row * 8 + col]
                    if value == 0 { continue }
                    precondition(value == 1, "piece plane \(plane) row \(row) col \(col) holds \(value), not 0 or 1")
                    let square = (7 - row) * 8 + col
                    precondition(codes[square] == 0, "two pieces on encoder row \(row) col \(col)")
                    codes[square] = UInt8(plane + 1)
                }
            }
        }
        self.init(codes: codes)
    }

    /// Code at plan coordinates, `offBoard` outside the board.
    func code(rank: Int, file: Int) -> UInt8 {
        guard (0..<8).contains(rank), (0..<8).contains(file) else { return Self.offBoard }
        return codes[rank * 8 + file]
    }
}

/// The 3×3 family of feature sets: one key per square (64 per position).
enum EngramFeatureVariant: String, CaseIterable, Sendable {
    /// The 9 codes around the centre, base 14 (35 bits).
    case patch3x3 = "patch3x3"
    /// Patch | rank << 35 (38 bits).
    case patch3x3Rank = "patch3x3_rank"
    /// Patch | file << 35 (38 bits).
    case patch3x3File = "patch3x3_file"
    /// Patch | square << 35 (41 bits).
    case patch3x3Square = "patch3x3_square"

    /// Bit position of the centre's rank / file / square above the patch.
    static let patchBits: UInt64 = 35
    /// Largest patch value, 14⁹ − 1, which fits in `patchBits`.
    static let maximumPatch: UInt64 = {
        var value: UInt64 = 1
        for _ in 0..<9 { value *= EngramSquareCodes.codeBase }
        return value - 1
    }()

    /// Bits a key of this variant can occupy.
    var keyBits: Int {
        switch self {
        case .patch3x3: return 35
        case .patch3x3Rank, .patch3x3File: return 38
        case .patch3x3Square: return 41
        }
    }

    /// The 3×3 patch around plan square (`rank`, `file`): slot
    /// `(dr + 1) × 3 + (df + 1)` for dr, df in −1…+1, slot 0 the least
    /// significant base-14 digit (lower-left neighbour), slot 8 the most
    /// (upper-right).
    static func patch(_ codes: EngramSquareCodes, rank: Int, file: Int) -> UInt64 {
        var key: UInt64 = 0
        var place: UInt64 = 1
        for dr in -1...1 {
            for df in -1...1 {
                key += UInt64(codes.code(rank: rank + dr, file: file + df)) * place
                place *= EngramSquareCodes.codeBase
            }
        }
        return key
    }

    /// This variant's key for the window centred on plan square `square`.
    func key(_ codes: EngramSquareCodes, square: Int) -> UInt64 {
        key(patch: Self.patch(codes, rank: square / 8, file: square % 8), square: square)
    }

    /// This variant's key from an already computed patch (the counter
    /// computes each square's patch once for all four variants).
    func key(patch: UInt64, square: Int) -> UInt64 {
        let rank = square / 8
        let file = square % 8
        switch self {
        case .patch3x3: return patch
        case .patch3x3Rank: return patch | (UInt64(rank) << Self.patchBits)
        case .patch3x3File: return patch | (UInt64(file) << Self.patchBits)
        case .patch3x3Square: return patch | (UInt64(square) << Self.patchBits)
        }
    }

    /// A key taken apart: the nine slot codes (slot order) and the centre
    /// coordinate the variant carries.
    struct Decoded: Equatable {
        var slots: [UInt8]
        var rank: Int?
        var file: Int?
        var square: Int?
    }

    func decode(_ key: UInt64) -> Decoded {
        let patchMask: UInt64 = (1 << Self.patchBits) - 1
        var patch = key & patchMask
        precondition(patch <= Self.maximumPatch, "\(rawValue) key \(key) has a patch above 14^9 − 1")
        var slots: [UInt8] = []
        for _ in 0..<9 {
            slots.append(UInt8(patch % EngramSquareCodes.codeBase))
            patch /= EngramSquareCodes.codeBase
        }
        let high = Int(key >> Self.patchBits)
        switch self {
        case .patch3x3:
            precondition(high == 0, "patch3x3 key \(key) has bits above the patch")
            return Decoded(slots: slots)
        case .patch3x3Rank:
            precondition(high < 8, "rank above 7 in key \(key)")
            return Decoded(slots: slots, rank: high)
        case .patch3x3File:
            precondition(high < 8, "file above 7 in key \(key)")
            return Decoded(slots: slots, file: high)
        case .patch3x3Square:
            precondition(high < 64, "square above 63 in key \(key)")
            return Decoded(slots: slots, square: high)
        }
    }

    /// Readable form of a key for the pattern dumps: the 3×3 window as three
    /// rows from the top (rank + 1) down, `/`-separated; mine uppercase
    /// `PNBRQK`, theirs lowercase, `.` empty, `#` off the board; then the
    /// centre coordinate the variant carries (`rank=`, `file=` or `sq=`,
    /// plan frame, 0-based).
    func readable(_ key: UInt64) -> String {
        let decoded = decode(key)
        let symbols: [Character] = [".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k", "#"]
        var rows: [String] = []
        for dr in stride(from: 1, through: -1, by: -1) {
            var row = ""
            for df in -1...1 {
                row.append(symbols[Int(decoded.slots[(dr + 1) * 3 + (df + 1)])])
            }
            rows.append(row)
        }
        var text = rows.joined(separator: "/")
        if let rank = decoded.rank { text += " rank=\(rank)" }
        if let file = decoded.file { text += " file=\(file)" }
        if let square = decoded.square { text += " sq=\(square)" }
        return text
    }
}
