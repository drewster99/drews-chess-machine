import XCTest
@testable import DrewsChessMachine

/// The sixth pass's pieces (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`,
/// "Sixth pass"): row hashing, per-pattern counts, rows shared by patterns,
/// the scores against the exact table, collisions and the low-rank fit.
final class EngramCapacityTests: XCTestCase {
    private let startFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    func testRowHashHeadsReadSuccessiveSlicesOfOneMix() {
        let key: UInt64 = 0x1234_5678_9ABC
        let mixed = EngramRowHash.mixed(key)
        XCTAssertEqual(mixed, DCMSplitMix64.mix(key), "the app's one stable mix")
        XCTAssertEqual(EngramRowHash.mixed(key), mixed, "deterministic")
        XCTAssertEqual(EngramRowHash.row(mixed: mixed, head: 0, rowBits: 21), Int(mixed & 0x1F_FFFF))
        XCTAssertEqual(EngramRowHash.row(mixed: mixed, head: 1, rowBits: 21), Int((mixed >> 21) & 0x1F_FFFF))
        XCTAssertEqual(EngramRowHash.row(mixed: mixed, head: 2, rowBits: 21), Int((mixed >> 42) & 0x1F_FFFF))
        XCTAssertEqual(EngramRowHash.row(mixed: UInt64.max, head: 0, rowBits: 17), (1 << 17) - 1)
    }

    func testPackedLookupsSortIntoPerPatternCounts() {
        var packed: [UInt64] = [
            EngramPatternMoves.pack(key: 9, code: 3), EngramPatternMoves.pack(key: 2, code: 7),
            EngramPatternMoves.pack(key: 9, code: 3), EngramPatternMoves.pack(key: 2, code: 1),
            EngramPatternMoves.pack(key: 9, code: 50_000), EngramPatternMoves.pack(key: 2, code: 7),
        ]
        let moves = EngramPatternMoves(packed: &packed)
        XCTAssertTrue(packed.isEmpty, "the packed lookups are consumed")
        XCTAssertEqual(moves.keys, [2, 9])
        XCTAssertEqual(moves.offsets, [0, 2, 4])
        XCTAssertEqual(moves.codes, [1, 7, 3, 50_000])
        XCTAssertEqual(moves.counts, [1, 2, 2, 1])
        XCTAssertEqual(moves.involved, [3, 3])
        XCTAssertEqual(moves.index(of: 9), 1)
        XCTAssertNil(moves.index(of: 5))
        XCTAssertEqual(EngramPatternMoves.count(of: 7, in: 0..<2, codes: moves.codes, counts: moves.counts), 2)
        XCTAssertEqual(EngramPatternMoves.count(of: 3, in: 0..<2, codes: moves.codes, counts: moves.counts), 0,
                       "another pattern's code is not this pattern's")
    }

    func testPatternsSharingARowAddTheirCounts() {
        var packed: [UInt64] = [
            EngramPatternMoves.pack(key: 1, code: 4), EngramPatternMoves.pack(key: 1, code: 4),
            EngramPatternMoves.pack(key: 2, code: 4), EngramPatternMoves.pack(key: 2, code: 6),
            EngramPatternMoves.pack(key: 3, code: 6),
        ]
        let moves = EngramPatternMoves(packed: &packed)
        // Mixed keys chosen so patterns 1 and 2 share row 0 and pattern 3 has row 1 (one row bit).
        let rows = EngramHashedRows(patterns: moves, mixedKeys: [0b10, 0b00, 0b01], rowBits: 1, head: 0)
        XCTAssertEqual(rows.patternRows, [0, 0, 1])
        XCTAssertEqual(rows.offsets, [0, 2, 3])
        XCTAssertEqual(rows.codes, [4, 6, 6])
        XCTAssertEqual(rows.counts, [3, 1, 1], "row 0: code 4 twice from pattern 1 and once from 2")
        XCTAssertEqual(rows.rowLookups, [4, 1])

        let one = EngramCollisionStats(patterns: moves, eligible: [1], tables: [rows], heads: 1)
        // Pattern 1 holds 2/4 of row 0, pattern 2 holds 2/4, pattern 3 all of row 1.
        XCTAssertEqual(one.byPopulation[.all]?.lookups, 5)
        XCTAssertEqual(one.byPopulation[.all]?.withCleanRow, 1)
        XCTAssertEqual(one.byPopulation[.all]?.crowdedEverywhere, 0, "a half share is not below one half")
        XCTAssertEqual(one.byPopulation[.eligible]?.lookups, 2)
        XCTAssertEqual(one.occupiedRowShare, 1, accuracy: 1e-12)
    }

    func testHashedAndExactScoresAgreeWhenEveryPatternHasItsOwnRows() throws {
        let position = try FENParser.parse(startFEN)
        let planes = BoardEncoder.encode(position, encoding: .basic25)
        let e2e4 = PolicyEncoding.policyIndex(ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil),
                                              currentPlayer: .white)
        let stream = EngramKeyStream.of(.patch3x3Square)
        var scored: (codes: EngramSquareCodes, legal: [(from: Int, to: Int)])?
        try planes.withUnsafeBufferPointer { buffer in
            let base = try XCTUnwrap(buffer.baseAddress)
            scored = (EngramSquareCodes(encodedPosition: base), EngramLegality.planMoves(encodedPosition: base))
        }
        let (codes, legal) = try XCTUnwrap(scored)

        let recorder = EngramFitLookupRecorder(stream: stream)
        recorder.count(codes, policyIndex: e2e4)
        recorder.count(codes, policyIndex: e2e4)
        let moves = recorder.finish()
        var keys: [UInt64] = []
        stream.forEachKey(codes) { key, _ in keys.append(key) }
        let eligible = Set(keys)
        let mixed = moves.keys.map(EngramRowHash.mixed)
        let tables = try [17, 21].map { rowBits in
            try (0..<3).map { head in
                let table = EngramHashedRows(patterns: moves, mixedKeys: mixed, rowBits: rowBits, head: head)
                // The test's premise: no two of these patterns share a row.
                XCTAssertEqual(Set(table.patternRows).count, moves.keys.count, "rows at 2^\(rowBits) head \(head) collide")
                try XCTSkipIf(Set(table.patternRows).count != moves.keys.count, "premise not met")
                return table
            }
        }
        let model = EngramLowRankModel.fit(patterns: moves, eligible: eligible, width: 4, seed: 1) { _ in }
        let scorer = EngramCapacityScorer(stream: stream, patterns: moves, eligible: eligible, tables: tables, heads: 3,
                                          models: [model])
        scorer.count(codes, policyIndex: e2e4, legal: legal)

        // The fifth pass on the same data.
        let fifthFit = EngramMoveCounter(streams: [stream], eligible: [keys])
        fifthFit.count(codes, policyIndex: e2e4)
        fifthFit.count(codes, policyIndex: e2e4)
        let fifth = EngramHeldOutScorer(streams: [stream], eligible: [keys], fitTallies: fifthFit.tallies,
                                        patchStreamIndex: nil, comparisonStreamIndices: [])
        fifth.count(codes, policyIndex: e2e4, legal: legal)

        let exact = try XCTUnwrap(scorer.exact[.eligible])
        XCTAssertEqual(exact.lookups, 15, "windows touching e2 or e4")
        XCTAssertEqual(exact.lookups, fifth.tallies[0].lookups)
        XCTAssertEqual(exact.bits, fifth.tallies[0].bits, "the same formula on the same counts, bit for bit")
        XCTAssertGreaterThan(exact.bits, 0, "the fitted move beats a uniform legal pick")
        XCTAssertEqual(scorer.exact[.all]?.lookups, 15)

        for rowBits in [17, 21] {
            for heads in 1...3 {
                for combination in EngramHeadCombination.allCases {
                    let t = scorer.hashed(.init(rowBits: rowBits, heads: heads, combination: combination, population: .eligible))
                    XCTAssertEqual(t.lookups, 15)
                    XCTAssertEqual(t.bits, exact.bits, accuracy: 1e-9,
                                   "2^\(rowBits) × \(heads) \(combination.rawValue): rows holding one pattern are the exact table")
                    XCTAssertEqual(t.exactBits, exact.bits, accuracy: 1e-9)
                }
            }
        }
        XCTAssertEqual(scorer.widths[0].lookups, 15)
        XCTAssertEqual(scorer.playedNotLegal, 0)

        let widthLines = EngramCapacityCSV.width(scorer).split(separator: "\n")
        XCTAssertEqual(widthLines.count, 3, "header, width 4, exact")
        XCTAssertTrue(widthLines[2].hasPrefix("exact,,,,15,"))
        // Header + 2 row counts × (1 head geometric + 2 heads × 2 + 3 heads × 2) × 2 populations.
        XCTAssertEqual(EngramCapacityCSV.hash(scorer).split(separator: "\n").count, 1 + 2 * 5 * 2)
    }

    func testOneHeadCombinationsAreTheHeadItself() throws {
        // Two patterns in one row (one row bit, both mixed to row 0) so the row is not either pattern's.
        let position = try FENParser.parse(startFEN)
        let planes = BoardEncoder.encode(position, encoding: .basic25)
        let e2e4 = PolicyEncoding.policyIndex(ChessMove(fromRow: 6, fromCol: 4, toRow: 4, toCol: 4, promotion: nil),
                                              currentPlayer: .white)
        let stream = EngramKeyStream.of(.patch3x3Square)
        var scored: (codes: EngramSquareCodes, legal: [(from: Int, to: Int)])?
        try planes.withUnsafeBufferPointer { buffer in
            let base = try XCTUnwrap(buffer.baseAddress)
            scored = (EngramSquareCodes(encodedPosition: base), EngramLegality.planMoves(encodedPosition: base))
        }
        let (codes, legal) = try XCTUnwrap(scored)
        let recorder = EngramFitLookupRecorder(stream: stream)
        recorder.count(codes, policyIndex: e2e4)
        let moves = recorder.finish()
        let tables = [(0..<3).map { head in
            EngramHashedRows(patterns: moves, mixedKeys: moves.keys.map(EngramRowHash.mixed), rowBits: 1, head: head)
        }]
        let scorer = EngramCapacityScorer(stream: stream, patterns: moves, eligible: [], tables: tables, heads: 3, models: [])
        scorer.count(codes, policyIndex: e2e4, legal: legal)
        let geometric = scorer.hashed(.init(rowBits: 1, heads: 1, combination: .geometric, population: .all))
        let arithmetic = scorer.hashed(.init(rowBits: 1, heads: 1, combination: .arithmetic, population: .all))
        XCTAssertGreaterThan(geometric.lookups, 0)
        XCTAssertEqual(geometric.lookups, arithmetic.lookups)
        XCTAssertEqual(geometric.bits, arithmetic.bits, accuracy: 1e-9)
        XCTAssertEqual(scorer.hashed(.init(rowBits: 1, heads: 1, combination: .geometric, population: .eligible)).lookups, 0,
                       "nothing is eligible")
        XCTAssertLessThan(geometric.bits, geometric.exactBits, "two rows shared by every pattern lose to the exact table")
    }

    func testLowRankFitRecoversASmallDistribution() throws {
        func lookups(_ key: UInt64, _ code: Int, _ count: Int) -> [UInt64] {
            Array(repeating: EngramPatternMoves.pack(key: key, code: code), count: count)
        }
        var packed = lookups(1, 10, 30) + lookups(1, 11, 10) + lookups(2, 10, 5) + lookups(2, 12, 35)
        let moves = EngramPatternMoves(packed: &packed)
        let model = EngramLowRankModel.fit(patterns: moves, eligible: [1, 2], width: 4, seed: 7) { _ in }
        XCTAssertEqual(model.patternKeys, [1, 2])
        XCTAssertEqual(model.vocabularySize, 4, "codes 10, 11, 12 and other")
        XCTAssertEqual(model.lossBits.count, EngramLowRankModel.iterations)
        XCTAssertLessThan(try XCTUnwrap(model.lossBits.last), try XCTUnwrap(model.lossBits.first), "the fit improves")
        let first = model.legalDistribution(pattern: 0, legalCodes: [10, 11, 12])
        let second = model.legalDistribution(pattern: 1, legalCodes: [10, 11, 12])
        XCTAssertEqual(first[0], 0.75, accuracy: 0.05)
        XCTAssertEqual(first[1], 0.25, accuracy: 0.05)
        XCTAssertEqual(second[0], 0.125, accuracy: 0.05)
        XCTAssertEqual(second[2], 0.875, accuracy: 0.05)
        XCTAssertEqual(first.reduce(0, +), 1, accuracy: 1e-9)

        let again = EngramLowRankModel.fit(patterns: moves, eligible: [1, 2], width: 4, seed: 7) { _ in }
        XCTAssertEqual(again.lossBits, model.lossBits, "same seed, same fit")
    }
}
