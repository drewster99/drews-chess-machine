import Foundation

/// The result of a match played in pairs: each opening twice, with the colors
/// swapped (games `2k` and `2k + 1`), from player A's side.
///
/// The error is taken over the pairs, not the games. The two games of a pair
/// start from the same position, so their results are related: an opening that
/// favors White gives each side one likely win, which looks like noise when
/// the games are counted singly and cancels when the pair is one observation.
struct PairedMatchResult: Sendable, Equatable {
    enum ResultError: Error, LocalizedError, Equatable {
        case incompletePair(opening: Int)

        var errorDescription: String? {
            switch self {
            case .incompletePair(let opening):
                return "opening \(opening) was not played exactly once with each color"
            }
        }
    }

    /// A's mean score of each opening's two games, in opening order.
    let pairScores: [Double]
    let score: Double
    /// Of `score`, over the pairs.
    let standardError: Double

    static let confidenceZ = 1.96

    init(records: [TournamentGameRecord], openings: Int) throws {
        precondition(openings > 1, "PairedMatchResult: an error needs at least two openings")
        var asWhite = [Double?](repeating: nil, count: openings)
        var asBlack = [Double?](repeating: nil, count: openings)
        for record in records {
            let opening = record.gameIndex / 2
            guard opening < openings, (record.aIsWhite ? asWhite[opening] : asBlack[opening]) == nil else {
                throw ResultError.incompletePair(opening: opening)
            }
            if record.aIsWhite {
                asWhite[opening] = Self.scoreForA(record)
            } else {
                asBlack[opening] = Self.scoreForA(record)
            }
        }
        var pairs: [Double] = []
        pairs.reserveCapacity(openings)
        for opening in 0..<openings {
            guard let white = asWhite[opening], let black = asBlack[opening] else {
                throw ResultError.incompletePair(opening: opening)
            }
            pairs.append((white + black) / 2)
        }
        let mean = pairs.reduce(0, +) / Double(openings)
        let squares = pairs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
        self.pairScores = pairs
        self.score = mean
        self.standardError = (squares / Double(openings - 1) / Double(openings)).squareRoot()
    }

    /// nil when A scored nothing or everything: no finite Elo. A bound is nil
    /// when it reaches either end, and both are when every pair had that same
    /// result, because a sample without spread gives no error to widen it by.
    var elo: Double? { ArenaEloStats.elo(fromScore: score) }
    var eloLow: Double? { ArenaEloStats.elo(fromScore: score - Self.confidenceZ * standardError) }
    var eloHigh: Double? { ArenaEloStats.elo(fromScore: score + Self.confidenceZ * standardError) }

    static func scoreForA(_ record: TournamentGameRecord) -> Double {
        switch record.result {
        case .checkmate(let winner):
            return (winner == .white) == record.aIsWhite ? 1 : 0
        case .stalemate, .drawByFiftyMoveRule, .drawByInsufficientMaterial, .drawByThreefoldRepetition:
            return 0.5
        }
    }
}
