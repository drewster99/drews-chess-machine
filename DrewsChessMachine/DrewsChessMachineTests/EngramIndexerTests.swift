//
//  EngramIndexerTests.swift
//  DrewsChessMachineTests
//
//  The Engram row hash and indexer (`ENGRAM_MEMORY_PLAN.md` phase 2): seeded
//  `splitmix64_bit_slice` words, seed 0 against the frequency analysis's
//  `EngramRowHash`, multi-word layouts, key parity with the analysis code on
//  real encoded positions, the encoder-order output, malformed planes, the
//  multi-branch output layout and concurrent use.
//

import os
import XCTest
@testable import DrewsChessMachine

final class EngramIndexerTests: XCTestCase {

    // MARK: - Fixtures

    private static func branch(
        name: String = "engram0",
        insertion: EngramInsertion = .afterBlock(index: 0),
        heads: [EngramHead] = Array(repeating: EngramHead(rows: 1 << 20, width: 32), count: 3),
        seed: UInt64 = 0
    ) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: heads),
            tableInit: .normal(std: 0.125), valueInit: .zero, keyInit: .standard, gate: .keyValueDot,
            storage: .modelComputeDtype)
    }

    private static func indexer(
        _ branches: [EngramBranch], encoding: InputEncoding = .basic25
    ) throws -> EngramIndexer {
        try EngramIndexer(inputEncoding: encoding, configuration: EngramConfiguration(branches: branches))
    }

    /// Keys spread over the whole 41-bit `patch3x3_square` range and beyond.
    private static func sampleKeys(count: Int = 2000) -> [UInt64] {
        var random = DCMRandom(seed: 0xE16A)
        var keys: [UInt64] = [0, 1, UInt64.max, (1 << 41) - 1]
        while keys.count < count { keys.append(random.next() >> UInt64(random.nextBounded(40))) }
        return keys
    }

    /// Every position of a deterministic random legal game of up to `plies`
    /// plies, each with its history (most recent first, as `BoardEncoder`
    /// takes it).
    private static func randomGame(seed: UInt64, plies: Int) throws -> [(state: GameState, history: [GameState])] {
        var random = DCMRandom(seed: seed)
        let engine = ChessGameEngine(adjudication: .serverAuthoritative)
        var played: [GameState] = []
        var out: [(state: GameState, history: [GameState])] = [(engine.state, [])]
        for _ in 0..<plies {
            let legal = MoveGenerator.legalMoves(for: engine.state)
            if legal.isEmpty { break }
            played.insert(engine.state, at: 0)
            _ = try engine.applyMoveAndAdvance(legal[random.nextBounded(legal.count)])
            out.append((engine.state, played))
        }
        return out
    }

    /// Hand-built positions: pieces on edges and corners, both sides to move.
    private static let edgeFENs = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "R6r/8/8/3k4/8/8/8/K6N w - - 0 1",
        "R6r/8/8/3k4/8/8/8/K6N b - - 0 1",
        "q6n/p6P/8/8/8/8/P6p/Q3K2k b - - 0 1",
        "7k/8/8/8/8/8/8/K7 w - - 0 1",
        "N3k2b/8/8/8/8/8/8/b3K2N w - - 0 1",
    ]

    /// The analysis code's `patch3x3_square` keys in encoder order:
    /// encoder (row, col) holds the key of plan square (7 − row) × 8 + col.
    private static func analysisKeys(_ planes: [Float]) throws -> [UInt64] {
        let codes = try planes.withUnsafeBufferPointer { EngramSquareCodes(encodedPosition: try XCTUnwrap($0.baseAddress)) }
        return (0..<64).map { encoderSquare in
            let planSquare = (7 - encoderSquare / 8) * 8 + encoderSquare % 8
            return EngramFeatureVariant.patch3x3Square.key(codes, square: planSquare)
        }
    }

    /// Indices of `positions` (concatenated planes) as one array.
    private static func indices(_ indexer: EngramIndexer, _ planes: [Float], positions: Int) throws -> [Int32] {
        var out = [Int32](repeating: -1, count: try indexer.outputCount(positions: positions))
        try planes.withUnsafeBufferPointer { input in
            try out.withUnsafeMutableBufferPointer { output in
                try indexer.computeIndices(positions: positions, planes: input, into: output)
            }
        }
        return out
    }

    /// Reference rows of `hash` for `key`, from the algorithm's definition.
    private static func referenceRows(_ hash: EngramHash, key: UInt64) throws -> [Int] {
        let layout = try hash.layout()
        guard case .stated(let branchSeed) = hash.seed else { throw EngramBranchHasher.HasherError.seedNotResolved }
        return layout.heads.map { field in
            let seed = EngramBranchHasher.wordSeed(branchSeed: branchSeed, word: field.word)
            let word = DCMSplitMix64.mix(key ^ seed)
            return Int((word >> UInt64(field.bitOffset)) & ((UInt64(1) << UInt64(field.bitCount)) - 1))
        }
    }

    // MARK: - Hash

    func testSeedZeroReproducesTheAnalysisRows() throws {
        for (rowBits, headCount) in [(20, 3), (21, 3), (16, 4), (31, 2)] {
            let hash = EngramHash(algorithm: .splitmix64BitSlice, seed: 0,
                                  heads: Array(repeating: EngramHead(rows: 1 << rowBits, width: 8), count: headCount))
            let hasher = try EngramBranchHasher(hash: hash)
            let layout = try hash.layout()
            for key in Self.sampleKeys() {
                let rows = hasher.rows(ofKey: key)
                for head in 0..<headCount where layout.heads[head].word == 0 {
                    XCTAssertEqual(rows[head], EngramRowHash.row(mixed: EngramRowHash.mixed(key), head: head, rowBits: rowBits),
                                   "rowBits \(rowBits) head \(head) key \(key)")
                }
            }
        }
        XCTAssertEqual(EngramBranchHasher.wordSeed(branchSeed: 0, word: 0), 0)
    }

    func testWordSeedsAreDistinctAndDerivedFromTheBranchSeed() throws {
        for seed: UInt64 in [0, 1, 0xDEAD_BEEF, UInt64.max] {
            let seeds = (0..<6).map { EngramBranchHasher.wordSeed(branchSeed: seed, word: $0) }
            XCTAssertEqual(Set(seeds).count, seeds.count, "seed \(seed) word seeds collide")
            for word in 1..<6 {
                XCTAssertEqual(seeds[word], DCMRandomStreams.childSeed(parent: seed, name: "engram.hash.word/\(word)"))
            }
            if seed != 0 {
                XCTAssertEqual(seeds[0], DCMRandomStreams.childSeed(parent: seed, name: "engram.hash.word/0"))
            }
        }
    }

    func testNonzeroSeedIsDeterministicAndDiffersFromSeedZero() throws {
        let heads = Array(repeating: EngramHead(rows: 1 << 20, width: 32), count: 3)
        let zero = try EngramBranchHasher(hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 0, heads: heads))
        let seeded = try EngramBranchHasher(hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 42, heads: heads))
        let again = try EngramBranchHasher(hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 42, heads: heads))
        let other = try EngramBranchHasher(hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 43, heads: heads))
        var differFromZero = 0, differFromOther = 0
        let keys = Self.sampleKeys()
        for key in keys {
            XCTAssertEqual(seeded.rows(ofKey: key), again.rows(ofKey: key))
            if seeded.rows(ofKey: key) != zero.rows(ofKey: key) { differFromZero += 1 }
            if seeded.rows(ofKey: key) != other.rows(ofKey: key) { differFromOther += 1 }
        }
        // Three 20-bit rows agree by chance with probability ~2⁻⁶⁰.
        XCTAssertEqual(differFromZero, keys.count)
        XCTAssertEqual(differFromOther, keys.count)
    }

    func testMultiWordLayoutsReadTheirOwnWords() throws {
        let layouts: [[Int]] = [
            [31, 31, 31],          // one head per word
            [22, 22, 21],          // two in word 0, the third spills to word 1
            [16, 16, 16, 16, 20],  // word 0 full, then word 1
        ]
        for seed: UInt64 in [0, 7] {
            for bits in layouts {
                let hash = EngramHash(algorithm: .splitmix64BitSlice, seed: seed,
                                      heads: bits.map { EngramHead(rows: 1 << $0, width: 4) })
                let hasher = try EngramBranchHasher(hash: hash)
                for key in Self.sampleKeys(count: 500) {
                    XCTAssertEqual(hasher.rows(ofKey: key), try Self.referenceRows(hash, key: key), "bits \(bits) seed \(seed)")
                }
            }
        }
        let spill = try EngramBranchHasher(hash: EngramHash(
            algorithm: .splitmix64BitSlice, seed: 0, heads: [22, 22, 21].map { EngramHead(rows: 1 << $0, width: 4) }))
        XCTAssertEqual(spill.heads.map(\.word), [0, 0, 1])
        XCTAssertEqual(spill.heads.map(\.shift), [0, 22, 0])
        XCTAssertEqual(spill.wordSeeds.count, 2)
        // 3 × 2³¹ rows: heads 0 and 1 share word 0 (bits 0–30 and 31–61);
        // head 2 does not fit in the 2 bits left and takes word 1's low 31.
        let wide = try EngramBranchHasher(hash: EngramHash(
            algorithm: .splitmix64BitSlice, seed: 0, heads: Array(repeating: EngramHead(rows: 1 << 31, width: 4), count: 3)))
        XCTAssertEqual(wide.heads.map(\.word), [0, 0, 1])
        XCTAssertEqual(wide.heads.map(\.shift), [0, 31, 0])
        XCTAssertEqual(wide.wordSeeds.count, 2)
        for key in Self.sampleKeys(count: 200) {
            let rows = wide.rows(ofKey: key)
            for head in 0..<3 {
                let field = wide.heads[head]
                XCTAssertEqual(rows[head], Int((wide.word(field.word, ofKey: key) >> field.shift) & ((1 << 31) - 1)))
                XCTAssertLessThan(rows[head], 1 << 31)
            }
        }
    }

    func testWiderThan31BitHeadsAreRefused() {
        let hash = EngramHash(algorithm: .splitmix64BitSlice, seed: 0, heads: [EngramHead(rows: 1 << 32, width: 4)])
        XCTAssertThrowsError(try EngramBranchHasher(hash: hash)) { error in
            XCTAssertEqual(error as? EngramBranchHasher.HasherError, .rowIndexWiderThanInt32(head: 0, bits: 32))
        }
        XCTAssertThrowsError(try Self.indexer([EngramBranch(
            name: "wide", featureSet: .patch3x3Square, insertion: .afterStem, placement: .afterOutputNorm,
            hash: hash, tableInit: .zero, valueInit: .zero, keyInit: .standard, gate: .none,
            storage: .modelComputeDtype)])) { error in
            XCTAssertEqual(error as? EngramIndexerError,
                           .branchHash(branch: "wide", .rowIndexWiderThanInt32(head: 0, bits: 32)))
        }
    }

    func testBranchSeedDerivesFromTheInitSeedAndName() {
        XCTAssertEqual(EngramBranchHasher.branchSeed(initSeed: 99, branchName: "engram0"),
                       DCMRandomStreams.childSeed(parent: 99, name: "engram/engram0/hash"))
        XCTAssertNotEqual(EngramBranchHasher.branchSeed(initSeed: 99, branchName: "engram0"),
                          EngramBranchHasher.branchSeed(initSeed: 99, branchName: "engram1"))
        XCTAssertNotEqual(EngramBranchHasher.branchSeed(initSeed: 99, branchName: "engram0"),
                          EngramBranchHasher.branchSeed(initSeed: 100, branchName: "engram0"))
    }

    // MARK: - Keys and output

    func testKeysMatchTheAnalysisCodeOnRealPositions() throws {
        var states: [(state: GameState, history: [GameState])] = []
        for fen in Self.edgeFENs { states.append((try FENParser.parse(fen), [])) }
        for seed: UInt64 in 1...6 { states += try Self.randomGame(seed: seed, plies: 160) }
        XCTAssertTrue(states.contains { $0.state.currentPlayer == .black })
        XCTAssertTrue(states.contains { $0.state.currentPlayer == .white })

        for encoding in [InputEncoding.basic25, .basic30, .full10ply200] {
            let indexer = try Self.indexer([Self.branch()], encoding: encoding)
            var withHistory = 0
            for (state, history) in states {
                let planes = BoardEncoder.encode(state, history: history, encoding: encoding)
                let keys = try planes.withUnsafeBufferPointer { try indexer.squareKeys(ofPosition: $0) }
                XCTAssertEqual(keys, try Self.analysisKeys(planes), "\(encoding)")
                // Only frame 0 is read: the same keys as the single-frame encoding.
                if encoding.historyFrameCount > 1 && !history.isEmpty {
                    withHistory += 1
                    XCTAssertEqual(keys, try Self.analysisKeys(BoardEncoder.encode(state, encoding: .basic25)))
                }
            }
            if encoding.historyFrameCount > 1 { XCTAssertGreaterThan(withHistory, 100) }
        }
    }

    /// The batch output: head h of position n at encoder (row, col) is the
    /// row the reference hash gives the analysis key of plan square
    /// (7 − row) × 8 + col.
    func testBatchIndicesAreTheHashedAnalysisKeysInEncoderOrder() throws {
        let branch = Self.branch(heads: [22, 22, 21].map { EngramHead(rows: 1 << $0, width: 8) }, seed: 12_345)
        for encoding in [InputEncoding.basic25, .full10Ply10Reps210] {
            let indexer = try Self.indexer([branch], encoding: encoding)
            let positions = try Self.randomGame(seed: 77, plies: 70)   // 71 positions: 3 chunks, the last partial
            var planes: [Float] = []
            for (state, history) in positions { planes += BoardEncoder.encode(state, history: history, encoding: encoding) }
            let out = try Self.indices(indexer, planes, positions: positions.count)
            let stride = indexer.planeCount * 64
            for n in positions.indices {
                let keys = try Self.analysisKeys(Array(planes[(n * stride)..<((n + 1) * stride)]))
                for square in 0..<64 {
                    let rows = try Self.referenceRows(branch.featureSets[0].hash, key: keys[square])
                    for head in 0..<3 {
                        XCTAssertEqual(out[(n * 3 + head) * 64 + square], Int32(rows[head]), "n \(n) head \(head) sq \(square)")
                    }
                }
            }
        }
    }

    func testEncoderSquareOrder() throws {
        // A lone white king on a1 (white to move): encoder row 7 col 0, plan square 0.
        let indexer = try Self.indexer([Self.branch()])
        let planes = BoardEncoder.encode(try FENParser.parse("7k/8/8/8/8/8/8/K7 w - - 0 1"), encoding: .basic25)
        let keys = try planes.withUnsafeBufferPointer { try indexer.squareKeys(ofPosition: $0) }
        let a1 = EngramFeatureVariant.patch3x3Square.decode(keys[7 * 8 + 0])
        XCTAssertEqual(a1.square, 0)
        XCTAssertEqual(a1.slots[4], 6, "my king at the centre of a1's window")
        let h8 = EngramFeatureVariant.patch3x3Square.decode(keys[0 * 8 + 7])
        XCTAssertEqual(h8.square, 63)
        XCTAssertEqual(h8.slots[4], 12, "their king at the centre of h8's window")
        // Black to move: the board mirrors, so black's king on h8 is now "mine" at plan h1 (square 7),
        // encoder row 7 col 7.
        let black = BoardEncoder.encode(try FENParser.parse("7k/8/8/8/8/8/8/K7 b - - 0 1"), encoding: .basic25)
        let blackKeys = try black.withUnsafeBufferPointer { try indexer.squareKeys(ofPosition: $0) }
        let h1 = EngramFeatureVariant.patch3x3Square.decode(blackKeys[7 * 8 + 7])
        XCTAssertEqual(h1.square, 7)
        XCTAssertEqual(h1.slots[4], 6)
    }

    func testAllZeroPlanesAreEmptySquares() throws {
        let indexer = try Self.indexer([Self.branch(seed: 5)])
        let positions = 40
        let planes = [Float](repeating: 0, count: try indexer.inputCount(positions: positions))
        let out = try Self.indices(indexer, planes, positions: positions)
        let emptyCodes = EngramSquareCodes(codes: Array(repeating: 0, count: 64))
        for n in 0..<positions {
            for square in 0..<64 {
                let planSquare = (7 - square / 8) * 8 + square % 8
                let rows = try Self.referenceRows(Self.branch(seed: 5).featureSets[0].hash,
                                                  key: EngramFeatureVariant.patch3x3Square.key(emptyCodes, square: planSquare))
                for head in 0..<3 { XCTAssertEqual(out[(n * 3 + head) * 64 + square], Int32(rows[head])) }
            }
        }
        // Zero positions: nothing to do, empty buffers accepted.
        XCTAssertEqual(try Self.indices(indexer, [], positions: 0), [])
    }

    func testMultipleBranchesConcatenateInBranchThenHeadOrder() throws {
        let first = Self.branch(name: "early", insertion: .afterStem,
                                heads: [EngramHead(rows: 1 << 12, width: 4), EngramHead(rows: 1 << 31, width: 4)], seed: 3)
        let second = Self.branch(name: "late", insertion: .afterBlock(index: 1),
                                 heads: Array(repeating: EngramHead(rows: 1 << 18, width: 8), count: 3), seed: 0)
        let both = try Self.indexer([first, second])
        XCTAssertEqual(both.totalHeads, 5)
        XCTAssertEqual(both.branches.map(\.firstHead), [0, 2])
        let alone = [try Self.indexer([first]), try Self.indexer([second])]
        let positions = try Self.randomGame(seed: 9, plies: 50).map { BoardEncoder.encode($0.state, encoding: .basic25) }
        let planes = positions.flatMap { $0 }
        let combined = try Self.indices(both, planes, positions: positions.count)
        let separate = try alone.map { try Self.indices($0, planes, positions: positions.count) }
        for n in positions.indices {
            for (b, single) in separate.enumerated() {
                let heads = alone[b].totalHeads
                for head in 0..<heads {
                    let combinedHead = both.branches[b].firstHead + head
                    XCTAssertEqual(combined[((n * 5 + combinedHead) * 64)..<((n * 5 + combinedHead + 1) * 64)],
                                   single[((n * heads + head) * 64)..<((n * heads + head + 1) * 64)])
                }
            }
        }
    }

    func testMakeReturnsNilWithoutEngram() throws {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        XCTAssertNil(try EngramIndexer.make(for: arch))
        arch.engram = EngramConfiguration(branches: [Self.branch()])
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        XCTAssertEqual(indexer.inputEncoding, arch.inputEncoding)
        XCTAssertEqual(indexer.totalHeads, 3)
    }

    // MARK: - Malformed input

    private func assertIndexingThrows(
        _ planes: [Float], positions: Int, _ expected: EngramIndexerError, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let indexer = try Self.indexer([Self.branch()])
        XCTAssertThrowsError(try Self.indices(indexer, planes, positions: positions), file: file, line: line) { error in
            XCTAssertEqual(error as? EngramIndexerError, expected, file: file, line: line)
        }
    }

    func testMalformedPlanesThrowNamingThePositionAndSquare() throws {
        let indexer = try Self.indexer([Self.branch()])
        let stride = indexer.planeCount * 64
        let start = BoardEncoder.encode(GameState.starting, encoding: .basic25)
        let positions = 70
        let batch = Array([[Float]](repeating: start, count: positions).joined())

        // A value other than 0 or 1 at position 45, plane 3, encoder row 4 col 5.
        var half = batch
        half[45 * stride + 3 * 64 + 4 * 8 + 5] = 0.5
        try assertIndexingThrows(half, positions: positions,
                                 .pieceValueNotZeroOrOne(position: 45, plane: 3, row: 4, col: 5, value: 0.5))

        // Two pieces on one square: their pawn (plane 6) at encoder row 1 col 2 plus my knight there.
        var doubled = batch
        doubled[33 * stride + 1 * 64 + 1 * 8 + 2] = 1
        try assertIndexingThrows(doubled, positions: positions,
                                 .twoPiecesOnOneSquare(position: 33, row: 1, col: 2, firstPlane: 1, secondPlane: 6))

        // NaN is not 0 or 1.
        var nan = batch
        nan[2 * stride + 11 * 64 + 63] = .nan
        XCTAssertThrowsError(try Self.indices(indexer, nan, positions: positions)) { error in
            guard case let .pieceValueNotZeroOrOne(position, plane, row, col, value)? = error as? EngramIndexerError else {
                return XCTFail("unexpected error \(error)")
            }
            XCTAssertEqual([position, plane, row, col], [2, 11, 7, 7])
            XCTAssertTrue(value.isNaN)
        }

        // Errors in several chunks: the lowest chunk's is reported.
        var many = batch
        many[66 * stride + 0 * 64 + 10] = 2
        many[5 * stride + 7 * 64 + 20] = -1
        try assertIndexingThrows(many, positions: positions,
                                 .pieceValueNotZeroOrOne(position: 5, plane: 7, row: 2, col: 4, value: -1))

        // Planes past 11 are not read: any value there is fine.
        var tail = batch
        tail[10 * stride + 12 * 64] = 0.25
        XCTAssertNoThrow(try Self.indices(indexer, tail, positions: positions))
    }

    func testBufferSizesMustMatchExactly() throws {
        let indexer = try Self.indexer([Self.branch()])
        let planes = [Float](repeating: 0, count: try indexer.inputCount(positions: 2))
        let outputTwo = try indexer.outputCount(positions: 2)
        let inputTwo = try indexer.inputCount(positions: 2), inputThree = try indexer.inputCount(positions: 3)
        var output = [Int32](repeating: 0, count: outputTwo + 1)
        XCTAssertThrowsError(try planes.withUnsafeBufferPointer { input in
            try output.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: 2, planes: input, into: $0) }
        }) { error in
            XCTAssertEqual(error as? EngramIndexerError,
                           .outputCountMismatch(positions: 2, expected: outputTwo, actual: outputTwo + 1))
        }
        XCTAssertThrowsError(try Self.indices(indexer, planes, positions: 3)) { error in
            XCTAssertEqual(error as? EngramIndexerError,
                           .inputCountMismatch(positions: 3, expected: inputThree, actual: inputTwo))
        }
        // Called directly: the `indices` helper sizes its output from the
        // position count, which cannot be negative.
        var emptyOutput: [Int32] = []
        let emptyPlanes: [Float] = []
        XCTAssertThrowsError(try emptyPlanes.withUnsafeBufferPointer { input in
            try emptyOutput.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: -1, planes: input, into: $0) }
        }) { error in
            XCTAssertEqual(error as? EngramIndexerError, .negativePositionCount(-1))
        }
    }

    /// Protects (F11): a position count whose buffer sizes overflow `Int` is
    /// the indexer's named error — from the count helpers and from
    /// `computeIndices` called directly with empty buffers — never a trap,
    /// and nothing is allocated from it first.
    /// Fails if: a count helper multiplies unchecked again (the product
    /// traps before any size check can report it).
    func testAnOverflowingPositionCountIsANamedErrorNotATrap() throws {
        let indexer = try Self.indexer([Self.branch()])
        let perInput = indexer.planeCount * 64, perOutput = indexer.totalHeads * 64
        XCTAssertThrowsError(try indexer.inputCount(positions: Int.max)) { error in
            XCTAssertEqual(error as? EngramIndexerError, .sizeOverflow(positions: Int.max, perPosition: perInput))
        }
        XCTAssertThrowsError(try indexer.outputCount(positions: Int.max / perOutput + 1)) { error in
            XCTAssertEqual(error as? EngramIndexerError,
                           .sizeOverflow(positions: Int.max / perOutput + 1, perPosition: perOutput))
        }
        var emptyOutput: [Int32] = []
        let emptyPlanes: [Float] = []
        XCTAssertThrowsError(try emptyPlanes.withUnsafeBufferPointer { input in
            try emptyOutput.withUnsafeMutableBufferPointer {
                try indexer.computeIndices(positions: Int.max, planes: input, into: $0)
            }
        }) { error in
            XCTAssertEqual(error as? EngramIndexerError, .sizeOverflow(positions: Int.max, perPosition: perInput))
        }
        XCTAssertEqual(try indexer.inputCount(positions: 3), 3 * perInput)
    }

    // MARK: - Concurrency and speed

    func testConcurrentCallsMatchSequentialResults() throws {
        let indexer = try Self.indexer([Self.branch(seed: 11), Self.branch(name: "second", insertion: .afterStem, seed: 12)])
        let batches: [[Float]] = try (0..<4).map { seed in
            try Self.randomGame(seed: UInt64(100 + seed), plies: 90).flatMap { BoardEncoder.encode($0.state, encoding: .basic25) }
        }
        let floatsPerPosition = try indexer.inputCount(positions: 1)
        let positionCounts = batches.map { $0.count / floatsPerPosition }
        let sequential = try batches.indices.map { try Self.indices(indexer, batches[$0], positions: positionCounts[$0]) }
        let results = ConcurrentResults(count: batches.count * 8)
        DispatchQueue.concurrentPerform(iterations: batches.count * 8) { i in
            let b = i % batches.count
            do {
                results.set(i, .success(try Self.indices(indexer, batches[b], positions: positionCounts[b])))
            } catch let error as EngramIndexerError {
                results.set(i, .failure(error))
            } catch {
                preconditionFailure("EngramIndexer threw a non-indexer error: \(error)")
            }
        }
        for i in 0..<(batches.count * 8) {
            XCTAssertEqual(try results.get(i).get(), sequential[i % batches.count], "call \(i)")
        }
    }

    /// Not asserted: prints the time of one 4096-position batch.
    func testTimingAtBatch4096() throws {
        let indexer = try Self.indexer([Self.branch()])
        var positions: [Float] = []
        var seed: UInt64 = 1
        let batchFloats = try indexer.inputCount(positions: 4096)
        while positions.count < batchFloats {
            for (state, _) in try Self.randomGame(seed: seed, plies: 120) {
                positions += BoardEncoder.encode(state, encoding: .basic25)
                if positions.count == batchFloats { break }
            }
            seed += 1
        }
        var output = [Int32](repeating: 0, count: try indexer.outputCount(positions: 4096))
        var timings: [Double] = []
        for _ in 0..<10 {
            let start = DispatchTime.now().uptimeNanoseconds
            try positions.withUnsafeBufferPointer { input in
                try output.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: 4096, planes: input, into: $0) }
            }
            timings.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        print("[EngramIndexerTests] 4096 positions, 3 heads: \(timings.map { String(format: "%.2f", $0) }.joined(separator: " ")) ms")
        // The same batch with the placement fingerprints the trainer's
        // telemetry takes from this pass (review: the cost of fingerprinting).
        var placements = [UInt64](repeating: 0, count: 4096)
        var withPlacements: [Double] = []
        for _ in 0..<10 {
            let start = DispatchTime.now().uptimeNanoseconds
            try positions.withUnsafeBufferPointer { input in
                try output.withUnsafeMutableBufferPointer { out in
                    try placements.withUnsafeMutableBufferPointer {
                        try indexer.computeIndices(positions: 4096, planes: input, into: out, placements: $0)
                    }
                }
            }
            withPlacements.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        }
        print("[EngramIndexerTests] 4096 positions, 3 heads, with placements: "
              + "\(withPlacements.map { String(format: "%.2f", $0) }.joined(separator: " ")) ms")
    }
}

/// Results written by `concurrentPerform` iterations, one slot each.
private final class ConcurrentResults: Sendable {
    private let slots: OSAllocatedUnfairLock<[Result<[Int32], EngramIndexerError>?]>
    init(count: Int) { slots = OSAllocatedUnfairLock(initialState: Array(repeating: nil, count: count)) }
    func set(_ index: Int, _ result: Result<[Int32], EngramIndexerError>) { slots.withLock { $0[index] = result } }
    func get(_ index: Int) throws -> Result<[Int32], EngramIndexerError> {
        try XCTUnwrap(slots.withLock { $0[index] })
    }
}
