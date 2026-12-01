import XCTest
@testable import DrewsChessMachine

/// The Engram 3×3-family key packers and the counter's statistics
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`). Positions
/// go through the real input encoder, so the perspective tested is the one
/// the analysis reads.
final class EngramFeatureKeyTests: XCTestCase {

    private func codes(_ fen: String, encoding: InputEncoding = .basic25) throws -> EngramSquareCodes {
        let planes = BoardEncoder.encode(try FENParser.parse(fen), encoding: encoding)
        return planes.withUnsafeBufferPointer { EngramSquareCodes(encodedPosition: $0.baseAddress!) }
    }

    private func allKeys(_ c: EngramSquareCodes) -> [[UInt64]] {
        EngramFeatureVariant.allCases.map { variant in (0..<64).map { variant.key(c, square: $0) } }
    }

    func testStartingPositionCodesInTheMoversFrame() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        // Rank 0 is the mover's back rank: my R N B Q K B N R = 4 2 3 5 6 3 2 4.
        XCTAssertEqual((0..<8).map { c.code(rank: 0, file: $0) }, [4, 2, 3, 5, 6, 3, 2, 4])
        XCTAssertEqual((0..<8).map { c.code(rank: 1, file: $0) }, Array(repeating: 1, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 3, file: $0) }, Array(repeating: 0, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 6, file: $0) }, Array(repeating: 7, count: 8))
        XCTAssertEqual((0..<8).map { c.code(rank: 7, file: $0) }, [10, 8, 9, 11, 12, 9, 8, 10])
        XCTAssertEqual(c.code(rank: -1, file: 0), EngramSquareCodes.offBoard)
        XCTAssertEqual(c.code(rank: 0, file: 8), EngramSquareCodes.offBoard)
    }

    /// Black to move sees the board rank-mirrored with colors swapped and
    /// files unchanged (decision D1), so a position and its color mirror with
    /// the other side to move give identical codes and keys.
    func testColorMirrorWithTheOtherSideToMoveGivesTheSameKeys() throws {
        let white = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        let black = try codes("r3k2n/1p6/8/3q4/8/2N5/8/4K3 b - - 0 1")
        XCTAssertEqual(white, black)
        XCTAssertEqual(allKeys(white), allKeys(black))
        // And it is not the same as the unmirrored position with black to move.
        let other = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N b - - 0 1")
        XCTAssertNotEqual(white, other)
    }

    func testCornerAndEdgeWindowsPadWithOffBoard() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let off = EngramSquareCodes.offBoard
        // a1 (square 0): slots (dr + 1) × 3 + (df + 1).
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 0)).slots,
                       [off, off, off, off, 4, 2, off, 1, 1])
        // h8 (square 63).
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 63)).slots,
                       [7, 7, off, 8, 10, off, off, off, off])
        // e4 (square 28), mid-board: all empty but nothing off the board.
        XCTAssertEqual(EngramFeatureVariant.patch3x3.decode(EngramFeatureVariant.patch3x3.key(c, square: 28)).slots,
                       Array(repeating: 0, count: 9))
        XCTAssertEqual(EngramFeatureVariant.patch3x3.readable(EngramFeatureVariant.patch3x3.key(c, square: 0)),
                       "#PP/#RN/###")
    }

    func testBitLayoutAndDecodeRoundTrip() throws {
        XCTAssertEqual(EngramFeatureVariant.maximumPatch, 20_661_046_783)
        XCTAssertLessThan(EngramFeatureVariant.maximumPatch, UInt64(1) << 35)
        let c = try codes("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 3 8")
        for square in 0..<64 {
            let patch = EngramFeatureVariant.patch(c, rank: square / 8, file: square % 8)
            var expectedSlots: [UInt8] = []
            for dr in -1...1 { for df in -1...1 { expectedSlots.append(c.code(rank: square / 8 + dr, file: square % 8 + df)) } }
            for variant in EngramFeatureVariant.allCases {
                let key = variant.key(c, square: square)
                XCTAssertEqual(key, variant.key(patch: patch, square: square))
                XCTAssertLessThan(key, UInt64(1) << UInt64(variant.keyBits), "\(variant) key fits its bits")
                let decoded = variant.decode(key)
                XCTAssertEqual(decoded.slots, expectedSlots, "\(variant) square \(square)")
                XCTAssertEqual(key & ((UInt64(1) << 35) - 1), patch)
                switch variant {
                case .patch3x3: XCTAssertEqual(decoded, .init(slots: expectedSlots))
                case .patch3x3Rank: XCTAssertEqual(decoded.rank, square / 8)
                case .patch3x3File: XCTAssertEqual(decoded.file, square % 8)
                case .patch3x3Square: XCTAssertEqual(decoded.square, square)
                }
            }
        }
    }

    /// The same patch at two squares of one rank shares a `+rank` key but
    /// not a `+square` key.
    func testCentreCoordinateSeparatesOnlyWhatItCarries() throws {
        let c = try codes("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        // c4 and f4 (squares 26 and 29): both empty windows.
        XCTAssertEqual(EngramFeatureVariant.patch3x3.key(c, square: 26), EngramFeatureVariant.patch3x3.key(c, square: 29))
        XCTAssertEqual(EngramFeatureVariant.patch3x3Rank.key(c, square: 26), EngramFeatureVariant.patch3x3Rank.key(c, square: 29))
        XCTAssertNotEqual(EngramFeatureVariant.patch3x3File.key(c, square: 26), EngramFeatureVariant.patch3x3File.key(c, square: 29))
        XCTAssertNotEqual(EngramFeatureVariant.patch3x3Square.key(c, square: 26), EngramFeatureVariant.patch3x3Square.key(c, square: 29))
    }

    func testCounterStatisticsAddUp() throws {
        let counter = EngramFrequencyCounter()
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let other = try codes("4k3/8/2n5/8/3Q4/8/1P6/R3K2N w - - 0 1")
        counter.count(start, outcome: 1)
        counter.count(start, outcome: 0)
        counter.count(other, outcome: -1)
        XCTAssertEqual(counter.positions, 3)
        for (index, variant) in EngramFrequencyCounter.variants.enumerated() {
            let s = EngramVariantStatistics(variant: variant, counts: counter.counts(at: index))
            XCTAssertEqual(s.lookups, 3 * 64)
            XCTAssertEqual(s.histogram.reduce(0) { $0 + $1.occurrences }, s.lookups)
            XCTAssertEqual(s.histogram.reduce(0) { $0 + $1.patterns }, s.distinct)
            XCTAssertEqual(s.coverage.first?.share, 1.0)
            XCTAssertEqual(s.topPatterns.reduce(0) { $0 + $1.count }, s.lookups, "fewer than 1,000 patterns: all dumped")
            XCTAssertEqual(s.topPatterns.map(\.count), s.topPatterns.map(\.count).sorted(by: >))
            XCTAssertLessThanOrEqual(s.patternsForCoverage.last?.patterns ?? .max, s.distinct)
            XCTAssertEqual(s.topMass.first?.share, 1.0)
        }
    }

    func testGrowthCountsNewAndCrossingPatterns() {
        let before: [UInt64: UInt32] = [1: 1, 2: 5, 3: 200]
        let now: [UInt64: UInt32] = [1: 3, 2: 12, 3: 400, 4: 2, 5: 150]
        let g = EngramVariantGrowth(variant: .patch3x3, before: before, now: now)
        XCTAssertEqual(g.rows, [
            .init(threshold: 2, atLeastNow: 5, unseenBefore: 2, belowBefore: 3),
            .init(threshold: 10, atLeastNow: 3, unseenBefore: 1, belowBefore: 2),
            .init(threshold: 100, atLeastNow: 2, unseenBefore: 1, belowBefore: 1),
        ])
    }

    func testPatternsForCoverageIsTheFewestMostFrequent() {
        // 10 lookups: one pattern seen 6 times, two seen 2.
        let s = EngramVariantStatistics(variant: .patch3x3, counts: [7: 6, 8: 2, 9: 2])
        XCTAssertEqual(s.lookups, 10)
        XCTAssertEqual(s.patternsForCoverage.map(\.patterns), [1, 2, 3, 3])   // 50%, 80%, 90%, 95%
        XCTAssertEqual(s.topPatterns.map(\.key), [7, 8, 9], "ties by ascending key")
        XCTAssertEqual(s.coverage.map(\.share), [1.0, 1.0, 0.6, 0.0, 0.0, 0.0])
    }

    // MARK: Relevance measures

    func testPieceCountOfAKey() throws {
        let c = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3.key(c, square: 0)), 4)
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3Square.key(c, square: 9)), 6)
        XCTAssertEqual(EngramFeatureVariant.pieceCount(ofKey: EngramFeatureVariant.patch3x3.key(c, square: 28)), 0)
    }

    func testCounterKeepsOutcomeAndSquareTotals() throws {
        let counter = EngramFrequencyCounter()
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        counter.count(start, outcome: 1)
        counter.count(start, outcome: -1)
        counter.count(start, outcome: 1)
        XCTAssertEqual(counter.outcomeSum, 1)
        XCTAssertEqual(counter.decisivePositions, 3)
        XCTAssertEqual(counter.squareCodeCounts[4][6], 3, "my king on e1 in every position")
        XCTAssertEqual(counter.squareCodeCounts[28][0], 3)
        let tally = counter.tallies[counter.index(of: .patch3x3)][EngramFeatureVariant.patch3x3.key(start, square: 0)]
        XCTAssertEqual(tally, EngramKeyTally(count: 3, outcomeSum: 1))
    }

    /// The policy index is in the mover's (encoder) frame, so white's e2–e4
    /// and black's e7–e5 are the same plan move: rank 1 → rank 3 on file e.
    func testPolicyIndexDecodesToPlanSquaresInTheMoversFrame() {
        let whiteMove = ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil)
        let blackMove = ChessMove(fromRow: 1, fromCol: 4, toRow: 3, toCol: 4, promotion: nil)
        let w = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(whiteMove, currentPlayer: .white))
        let b = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(blackMove, currentPlayer: .black))
        XCTAssertEqual(w.from, 12); XCTAssertEqual(w.to, 28)
        XCTAssertEqual(b.from, 12); XCTAssertEqual(b.to, 28)
        let knight = ChessMove(fromRow: 7, fromCol: 6, toRow: 5, toCol: 5, promotion: nil)   // Ng1–f3
        let k = EngramMoveCode.planSquares(ofPolicyIndex: PolicyEncoding.policyIndex(knight, currentPlayer: .white))
        XCTAssertEqual(k.from, 6); XCTAssertEqual(k.to, 21)
    }

    func testMoveCodeRelativeToTheWindow() {
        // e2 (12) → e4 (28) seen from the window centred on e2: starts at the centre, +2 ranks.
        let fromCentre = EngramMoveCode.code(from: 12, to: 28, center: 12)
        XCTAssertEqual(fromCentre.map(EngramMoveCode.describe), "(0,0)→(+2,0)")
        // Window centred on e4 (28): the move enters at the centre.
        XCTAssertEqual(EngramMoveCode.code(from: 12, to: 28, center: 28).map(EngramMoveCode.describe), "enters (0,0)")
        // Window centred on d3 (19): e2 is its lower-right square.
        XCTAssertEqual(EngramMoveCode.code(from: 12, to: 28, center: 19).map(EngramMoveCode.describe), "(-1,+1)→(+1,+1)")
        // Window centred on a8 (56): not involved.
        XCTAssertNil(EngramMoveCode.code(from: 12, to: 28, center: 56))
        // Every from-window code is below the entering codes.
        XCTAssertLessThan(EngramMoveCode.code(from: 63, to: 0, center: 63) ?? .max, EngramMoveCode.enteringBase)
    }

    func testOutcomeSignalDeviationAndStrength() {
        // 400 positions, mean z 0.1 (score 0.55); z² sum 200 (σ_z = √(0.5 − 0.01) = 0.7).
        let tallies: [UInt64: EngramKeyTally] = [
            1: EngramKeyTally(count: 100, outcomeSum: 60),   // mean z 0.6: score 0.8, +0.25
            2: EngramKeyTally(count: 100, outcomeSum: -40),  // mean z −0.4: score 0.3, −0.25
            3: EngramKeyTally(count: 400, outcomeSum: 40),   // at the baseline
            4: EngramKeyTally(count: 99, outcomeSum: 99),    // below the minimum count
        ]
        let s = EngramOutcomeSignal(variant: .patch3x3, tallies: tallies, positions: 400, outcomeSum: 40, decisivePositions: 200)
        XCTAssertEqual(s.baselineScore, 0.55, accuracy: 1e-12)
        XCTAssertEqual(s.sigmaZ, 0.49.squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(s.eligiblePatterns, 3)
        XCTAssertEqual(s.top.map(\.key), [1, 2, 3], "equal |strength| ties by key; the baseline pattern last")
        XCTAssertEqual(s.top[0].deviation, 0.25, accuracy: 1e-12)
        XCTAssertEqual(s.top[1].deviation, -0.25, accuracy: 1e-12)
        XCTAssertEqual(s.top[0].strength, 0.5 / (0.7 / 10), accuracy: 1e-9)
        XCTAssertEqual(s.weightedMeanAbsDeviation, (100 * 0.25 + 100 * 0.25) / 600, accuracy: 1e-12)
        // All lookups (eligible or not) = 699; one pattern each way past ±0.05.
        XCTAssertEqual(s.winningLookupShare, 100.0 / 699, accuracy: 1e-12)
        XCTAssertEqual(s.losingLookupShare, 100.0 / 699, accuracy: 1e-12)
        XCTAssertEqual(s.meanPositiveDeviation, 0.25, accuracy: 1e-12)
        XCTAssertEqual(s.meanNegativeDeviation, -0.25, accuracy: 1e-12, "the baseline pattern counts on neither side")
    }

    func testLiftExpectedCountUsesEachSquaresOwnFrequency() throws {
        let counter = EngramFrequencyCounter()
        let start = try codes("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        let open = try codes("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        counter.count(start, outcome: 0)
        counter.count(start, outcome: 0)
        counter.count(open, outcome: 0)
        counter.count(open, outcome: 0)
        // a1's window (all squares identical in both positions): expected = 4 × 1 = 4, lift 1.
        let a1 = EngramFeatureVariant.patch3x3Square.key(start, square: 0)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3Square, key: a1, squareCodeCounts: counter.squareCodeCounts, positions: 4), 4,
                       accuracy: 1e-12)
        // e7's window (plan square 52 = rank 6 × 8 + file 4) in the start position: its centre holds their pawn there, but in
        // `open` (black to move, so the mover's frame is black's) the opponent's e-pawn has left that
        // square; every other square of the window matches. Expected = 4 × ½ = 2.
        let e7 = EngramFeatureVariant.patch3x3Square.key(start, square: 52)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3Square, key: e7, squareCodeCounts: counter.squareCodeCounts, positions: 4), 2,
                       accuracy: 1e-12)
        // The plain patch sums over all 64 centres: a1's corner window fits only at a1 (off-board slots
        // must line up with the edge), and e7's pieces (their q, k, b over their pawns) occur together
        // only around e7 in these positions, so both expected counts are unchanged.
        let a1Plain = EngramFeatureVariant.patch3x3.key(start, square: 0)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: a1Plain, squareCodeCounts: counter.squareCodeCounts,
                                                            positions: 4), 4, accuracy: 1e-12)
        let e7Plain = EngramFeatureVariant.patch3x3.key(start, square: 52)
        XCTAssertEqual(EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: e7Plain, squareCodeCounts: counter.squareCodeCounts,
                                                            positions: 4), 2, accuracy: 1e-12)
        // An empty window fits at many centres: its expected count sums them.
        let empty = EngramFeatureVariant.patch3x3.key(start, square: 28)
        let rank3 = EngramFeatureVariant.patch3x3Rank.key(start, square: 28)
        let plainExpected = EngramCooccurrenceLift.expectedCount(of: .patch3x3, key: empty, squareCodeCounts: counter.squareCodeCounts,
                                                                 positions: 4)
        let rankExpected = EngramCooccurrenceLift.expectedCount(of: .patch3x3Rank, key: rank3, squareCodeCounts: counter.squareCodeCounts,
                                                                positions: 4)
        XCTAssertGreaterThan(plainExpected, rankExpected)
        XCTAssertGreaterThan(rankExpected, 4, "several centres on rank 3 have an empty window in both positions")
    }

    func testMoveSignalEntropies() {
        var predictable = EngramMoveCounter.Tally()
        for _ in 0..<150 { predictable.record(7) }
        for _ in 0..<50 { predictable.record(nil) }
        var mixed = EngramMoveCounter.Tally()
        for i in 0..<200 { mixed.record(i % 2 == 0 ? 1 : 2) }
        let m = EngramMoveSignal(variant: .patch3x3, tallies: [10: predictable, 11: mixed])
        XCTAssertEqual(m.lookups, 400)
        XCTAssertEqual(m.involved, 350)
        XCTAssertEqual(m.conditionalEntropyBits, (150 * 0 + 200 * 1) / 350, accuracy: 1e-12)
        let p7 = 150.0 / 350, p12 = 100.0 / 350
        XCTAssertEqual(m.moveEntropyBits, -(p7 * log2(p7) + 2 * p12 * log2(p12)), accuracy: 1e-12)
        XCTAssertEqual(m.mostPredictable.map(\.key), [10, 11])
        XCTAssertEqual(m.mostPredictable[0].topMoveShare, 1.0)
        XCTAssertEqual(m.mostPredictable[0].involvementRate, 0.75)
        XCTAssertEqual(m.mostInvolved.map(\.key), [11, 10])
    }
}
