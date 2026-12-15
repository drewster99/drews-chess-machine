import Foundation

/// A5's quiet-match pass for one site (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F3 "Quiet-match pass", A5): for each channel c, the distinct squares S_c
/// of its top boards (F3's heaps), every sample position's activation of c
/// at each s ∈ S_c, the exact median there, and for each top board the
/// nearest board below that median (`QuietMatcher`: an exact 3×3
/// neighbourhood match first, else the smallest Hamming distance, from
/// another game; ties to the lower activation).
///
/// The file is self-contained for the feature card: boards as FENs with the
/// square in both frames, so the browser never reads the sample or the
/// statistics.
enum ActivationQuietMatches {
    static let schema = 1

    struct Board: Codable, Equatable, Sendable {
        /// Index in the sample.
        let position: Int
        let game: String
        let fen: String
        /// Encoder-frame square (the activations' frame).
        let encoderSquare: Int
        /// The same square on the board as displayed (`GameState.board`
        /// index, row 0 = rank 8) and in algebraic notation.
        let boardSquare: Int
        let algebraic: String
        let activation: Float

        enum CodingKeys: String, CodingKey {
            case position, game, fen, algebraic, activation
            case encoderSquare = "encoder_square"
            case boardSquare = "board_square"
        }
    }

    struct Card: Codable, Equatable, Sendable {
        let top: Board
        /// Nil when no board from another game lies below the median there.
        let match: Board?
        let hammingDistance: Int?

        enum CodingKeys: String, CodingKey {
            case top, match
            case hammingDistance = "hamming_distance"
        }
    }

    struct SquareMedian: Codable, Equatable, Sendable {
        let encoderSquare: Int
        let median: Double

        enum CodingKeys: String, CodingKey {
            case median
            case encoderSquare = "encoder_square"
        }
    }

    struct Channel: Codable, Equatable, Sendable {
        let unit: String
        let index: Int
        let medians: [SquareMedian]
        let cards: [Card]
    }

    struct File: Codable, Equatable, Sendable {
        let schema: Int
        let site: String
        let build: Int
        let git: String
        let modelFileSHA256: String
        let sampleSHA256: String
        /// The statistics whose heaps chose the top boards.
        let statsDataSHA256: String
        let agreement: ActivationStatsRun.Agreement
        /// The largest |difference| between a top board's activation stored
        /// in the heap and the same activation read in this pass (0 when the
        /// two passes ran the same graph on the same build).
        let maxTopValueDifference: Double
        let channels: [Channel]

        enum CodingKeys: String, CodingKey {
            case schema, site, build, git, agreement, channels
            case modelFileSHA256 = "model_file_sha256"
            case sampleSHA256 = "sample_sha256"
            case statsDataSHA256 = "stats_data_sha256"
            case maxTopValueDifference = "max_top_value_difference"
        }
    }

    /// The distinct squares of each unit's top boards, ascending.
    static func squares(of heaps: [ActivationStatsFile.HeapUnit]) -> [Int: [Int]] {
        var out: [Int: [Int]] = [:]
        for heap in heaps { out[heap.unit] = Array(Set(heap.entries.map(\.square))).sorted() }
        return out
    }

    /// Every position's activation of each unit at each of its squares, in
    /// sample order: `values[unit][k][position]` for square `squares[unit][k]`.
    /// At most units × 32 × positions Float32 (312.5 MB at 128 units and
    /// 20,000 positions).
    final class Collector {
        let squares: [Int: [Int]]
        let units: Int
        private(set) var values: [[[Float]]]

        init(units: Int, squares: [Int: [Int]], positions: Int) {
            self.units = units
            self.squares = squares
            values = (0..<units).map { unit in
                (squares[unit] ?? []).map { _ in [Float](repeating: .nan, count: positions) }
            }
        }

        /// Takes the site's readback of `sampleIndices.count` positions
        /// (`units × 64` values each).
        func add(_ data: [Float], sampleIndices: [Int]) throws {
            let perPosition = units * 64
            guard data.count == sampleIndices.count * perPosition else {
                throw ActivationStatistics.StatisticsError.shape("\(data.count) values for \(sampleIndices.count) positions")
            }
            for (j, position) in sampleIndices.enumerated() {
                for unit in 0..<units {
                    guard let list = squares[unit] else { continue }
                    for (k, square) in list.enumerated() {
                        values[unit][k][position] = data[j * perPosition + unit * 64 + square]
                    }
                }
            }
        }
    }

    /// One channel's medians and cards. `codesBySquare[square][position]`
    /// is a position's neighbourhood code at an encoder-frame square, `games` each
    /// position's game (an index), `board` renders a sample position.
    static func channel(unit: Int, name: String, heap: [ActivationTopActivations.Entry], squares: [Int],
                        values: [[Float]], codesBySquare: [[UInt64]], games: [Int],
                        board: (_ position: Int, _ encoderSquare: Int, _ activation: Float) throws -> Board) throws -> Channel {
        var medians: [Int: Double] = [:]
        for (k, square) in squares.enumerated() {
            guard !values[k].contains(where: { $0.isNaN }) else {
                throw ActivationStatistics.StatisticsError.shape("\(name): not every position read at square \(square)")
            }
            guard let median = QuietMatcher.median(values[k]) else {
                throw ActivationStatistics.StatisticsError.shape("\(name): no positions")
            }
            medians[square] = median
        }
        let cards = try heap.map { entry -> Card in
            guard let k = squares.firstIndex(of: entry.square), let median = medians[entry.square] else {
                throw ActivationStatistics.StatisticsError.shape("\(name): square \(entry.square) not collected")
            }
            let top = try board(entry.position, entry.square, values[k][entry.position])
            guard let match = QuietMatcher.match(top: entry.position, median: median, values: values[k], codes: codesBySquare[entry.square],
                                                 games: games) else {
                return Card(top: top, match: nil, hammingDistance: nil)
            }
            return Card(top: top, match: try board(match.position, entry.square, match.value),
                        hammingDistance: match.hammingDistance)
        }
        return Channel(unit: name, index: unit,
                       medians: squares.compactMap { square in medians[square].map { SquareMedian(encoderSquare: square, median: $0) } },
                       cards: cards)
    }

    /// The displayed board square and its algebraic name for encoder-frame
    /// `square` of a position whose side to move is `mover`.
    static func boardSquare(encoderSquare square: Int, mover: PieceColor) -> (index: Int, algebraic: String) {
        let absolute = BoardEncoder.absoluteSquare(encoderRow: square / 8, encoderCol: square % 8, perspective: mover)
        let files = Array("abcdefgh")
        return (absolute.row * 8 + absolute.col, "\(files[absolute.col])\(8 - absolute.row)")
    }
}
