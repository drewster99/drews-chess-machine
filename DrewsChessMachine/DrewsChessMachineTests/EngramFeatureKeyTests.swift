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
        counter.count(start)
        counter.count(start)
        counter.count(other)
        XCTAssertEqual(counter.positions, 3)
        for (index, variant) in EngramFrequencyCounter.variants.enumerated() {
            let s = EngramVariantStatistics(variant: variant, counts: counter.counts[index])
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
}
