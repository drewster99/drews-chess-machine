import XCTest
@testable import DrewsChessMachine

/// A5's matched quiet positions (plan validation V-A5): each match lies
/// below the exact median of the channel at that square (a CPU oracle over
/// the stored values), comes from another game, and is the nearest board by
/// the 3×3 neighbourhood (an exact match first, ties to the lower
/// activation); the test reads the boards back from their FENs.
final class QuietMatchTests: XCTestCase {

    private func sample(games: Int, count: Int) throws -> ActivationSample {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("QuietMatchTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        var lcg: UInt64 = 0x5EED_0000_0000_00A5
        let corpus = try GameCorpus.create(name: "quiet", comment: "QuietMatchTests", shardSoftLimitBytes: 4096,
                                           parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        for index in 0..<games {
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < 16 + index % 24 {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                let move = legal[Int((lcg >> 33) % UInt64(legal.count))]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            try corpus.append(GameRecord(moves: moves, outcome: .draw, terminationReason: .maxPlies))
        }
        try corpus.seal()
        return try ActivationSample.draw(corpusDirectory: corpus.directory, count: count, seed: 11)
    }

    /// Protects: A5's matching rule end to end on real boards. Fails if a
    /// match sat at or above the median, came from the top board's own game,
    /// or was not the nearest neighbourhood (or the lower activation among
    /// the nearest).
    func testMatchesLieBelowTheMedianInAnotherGameAndAreTheNearestBoards() throws {
        let sample = try sample(games: 160, count: 120)
        let positions = try sample.positions()
        // Synthetic activations of one channel at two squares: a hash of the position.
        let squares = [27, 52]
        let values: [[Float]] = squares.map { square in
            positions.indices.map { Float((($0 &* 2654435761) ^ (square &* 40503)) % 997) / 10 }
        }
        let states = positions.map { ActivationNeighbourhood.encoderFrameStates($0.state) }
        let codesBySquare = (0..<64).map { square in states.map { ActivationNeighbourhood.code(states: $0, square: square) } }
        // One position per game: a position's game is its sample index.
        let games = Array(positions.indices)
        let heap: [ActivationTopActivations.Entry] = squares.enumerated().flatMap { k, square in
            positions.indices.sorted { values[k][$0] > values[k][$1] }.prefix(4).map {
                ActivationTopActivations.Entry(value: values[k][$0], position: $0, square: square)
            }
        }
        let channel = try ActivationQuietMatches.channel(
            unit: 0, name: "test.ch000", heap: heap, squares: squares, values: values, codesBySquare: codesBySquare,
            games: games) { position, square, activation in
            let displayed = ActivationQuietMatches.boardSquare(encoderSquare: square, mover: positions[position].state.currentPlayer)
            return ActivationQuietMatches.Board(position: position, game: sample.entries[position].game,
                                                fen: sample.entries[position].fen, encoderSquare: square,
                                                boardSquare: displayed.index, algebraic: displayed.algebraic, activation: activation)
        }
        XCTAssertEqual(channel.cards.count, heap.count)
        for (k, square) in squares.enumerated() {
            // CPU oracle: the median of the stored values.
            let sorted = values[k].sorted()
            let median = sorted.count % 2 == 1 ? Double(sorted[sorted.count / 2])
                : (Double(sorted[sorted.count / 2 - 1]) + Double(sorted[sorted.count / 2])) / 2
            XCTAssertEqual(channel.medians.first { $0.encoderSquare == square }?.median, median)
            for card in channel.cards where card.top.encoderSquare == square {
                let match = try XCTUnwrap(card.match)
                XCTAssertLessThan(Double(match.activation), median)
                XCTAssertNotEqual(match.game, card.top.game)
                // The boards read back from their FENs.
                let topCode = ActivationNeighbourhood.code(
                    states: ActivationNeighbourhood.encoderFrameStates(try FENParser.parse(card.top.fen)), square: square)
                let matchCode = ActivationNeighbourhood.code(
                    states: ActivationNeighbourhood.encoderFrameStates(try FENParser.parse(match.fen)), square: square)
                let distance = ActivationNeighbourhood.hammingDistance(topCode, matchCode)
                XCTAssertEqual(card.hammingDistance, distance)
                // Nothing qualifying is nearer, or as near with a lower activation.
                for q in positions.indices where Double(values[k][q]) < median && q != card.top.position {
                    let other = ActivationNeighbourhood.hammingDistance(codesBySquare[square][q], topCode)
                    XCTAssertFalse(other < distance || (other == distance && values[k][q] < match.activation),
                                   "position \(q) is a better match than \(match.position)")
                }
            }
        }
    }

    /// Protects: an exact neighbourhood match wins over a nearer-in-value
    /// one, ties go to the lower activation, and the top board's own game
    /// is never its match. Fails with a matcher ranking by activation first.
    func testAnExactNeighbourhoodWinsAndTiesGoToTheLowerActivation() {
        let top: UInt64 = 0x1_2345_6789
        let oneOff: UInt64 = 0x1_2345_6780
        let values: [Float] = [9, 1, 0.5, 2, 0.1]
        let codes: [UInt64] = [top, oneOff, oneOff, top, top]
        // Position 4 is the top board's own game: never its match.
        let games = [0, 1, 2, 3, 0]
        let match = QuietMatcher.match(top: 0, median: 5, values: values, codes: codes, games: games)
        XCTAssertEqual(match?.position, 3, "the exact match in another game, though position 2 is lower")
        XCTAssertEqual(match?.hammingDistance, 0)
        let noExact = QuietMatcher.match(top: 0, median: 5, values: values, codes: [top, oneOff, oneOff, oneOff, top],
                                         games: games)
        XCTAssertEqual(noExact?.position, 2, "equal distance: the lower activation")
        XCTAssertEqual(noExact?.hammingDistance, 1)
        XCTAssertNil(QuietMatcher.match(top: 0, median: 0.05, values: values, codes: codes, games: games))
        XCTAssertEqual(QuietMatcher.median([3, 1, 2, 4]), 2.5)
        XCTAssertEqual(QuietMatcher.median([3, 1, 2]), 2)
    }

    /// Protects: a card's square is drawn where the activation is. Encoder
    /// row 7 is the mover's back rank: e1 for White, e8 for Black. Fails
    /// if the display ignored the vertical flip.
    func testTheDisplayedSquareFollowsTheMover() {
        let square = 7 * 8 + 4
        XCTAssertEqual(ActivationQuietMatches.boardSquare(encoderSquare: square, mover: .white).algebraic, "e1")
        XCTAssertEqual(ActivationQuietMatches.boardSquare(encoderSquare: square, mover: .white).index, 60)
        XCTAssertEqual(ActivationQuietMatches.boardSquare(encoderSquare: square, mover: .black).algebraic, "e8")
        XCTAssertEqual(ActivationQuietMatches.boardSquare(encoderSquare: square, mover: .black).index, 4)
    }

    /// Protects: the neighbourhood code is the encoder frame's 3×3 window,
    /// written out by hand (an oracle independent of the matcher): e2 in
    /// the start position, White to move, is encoder row 6, column 4, with
    /// the third rank empty above it, the d2-e2-f2 pawns beside it and
    /// d1-e1-f1 (queen, king, bishop) below; a corner square reads off-board
    /// states. Black to move flips the rows: e7 is then the mover's pawn at
    /// encoder row 6. Fails with a wrong slot order, colour or flip.
    func testTheNeighbourhoodCodeIsTheEncoderFramesWindow() throws {
        func code(_ slots: [UInt8]) -> UInt64 {
            slots.enumerated().reduce(UInt64(0)) { $0 | (UInt64($1.element) << (4 * $1.offset)) }
        }
        let white = ActivationNeighbourhood.encoderFrameStates(.starting)
        // Row-major from the upper left: rank 3 (empty), rank 2 (P P P), rank 1 (Q K B).
        XCTAssertEqual(ActivationNeighbourhood.code(states: white, square: 6 * 8 + 4), code([0, 0, 0, 1, 1, 1, 5, 6, 3]))
        // a1 (encoder row 7, column 0): off the board left and below.
        XCTAssertEqual(ActivationNeighbourhood.code(states: white, square: 7 * 8 + 0), code([13, 1, 1, 13, 4, 2, 13, 13, 13]))
        let black = try FENParser.parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
        let states = ActivationNeighbourhood.encoderFrameStates(black)
        // Black's e7 pawn sits at encoder row 6, column 4, with Black's own
        // d8 queen, e8 king and f8 bishop below it, all the mover's pieces.
        XCTAssertEqual(ActivationNeighbourhood.code(states: states, square: 6 * 8 + 4), code([0, 0, 0, 1, 1, 1, 5, 6, 3]))
        // White's e4 pawn: encoder row 3 (absolute rank 4 seen from Black), an opponent pawn.
        XCTAssertEqual(states[3 * 8 + 4], 7)
        XCTAssertEqual(ActivationNeighbourhood.hammingDistance(code([0, 0, 0, 1, 1, 1, 5, 6, 3]),
                                                               code([0, 7, 0, 1, 1, 1, 5, 6, 4])), 2)
    }

    /// Protects: the collector files each value under its unit, square and
    /// sample index (the square stride is 64 per unit, positions in the
    /// order given). Fails with a unit-major / square-major mix-up or an
    /// ignored index.
    func testTheCollectorFilesEachValueUnderItsUnitSquareAndPosition() throws {
        let collector = ActivationQuietMatches.Collector(units: 2, squares: [0: [3, 60], 1: [7]], positions: 4)
        // Two positions read in the order 2, 0: value = 1000·position + 100·unit + square.
        var data: [Float] = []
        for position in [2, 0] {
            for unit in 0..<2 {
                for square in 0..<64 { data.append(Float(1000 * position + 100 * unit + square)) }
            }
        }
        try collector.add(data, sampleIndices: [2, 0])
        XCTAssertEqual(collector.values[0][0][2], 2003)
        XCTAssertEqual(collector.values[0][1][2], 2060)
        XCTAssertEqual(collector.values[1][0][0], 107)
        XCTAssertTrue(collector.values[0][0][1].isNaN, "an unread position stays unread")
        XCTAssertThrowsError(try collector.add(Array(data.prefix(64)), sampleIndices: [1]))
    }
}
