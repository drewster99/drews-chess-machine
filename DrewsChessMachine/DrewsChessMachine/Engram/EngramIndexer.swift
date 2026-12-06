//
//  EngramIndexer.swift
//  DrewsChessMachine
//
//  Row indices of every Engram hash head for a batch of encoded positions —
//  the network's `engram_indices` input (plan
//  `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`, "Inputs: computing
//  indices everywhere the network runs").
//

import Foundation

/// A position whose piece planes are not an encoded position.
enum EngramIndexerError: Error, Equatable, CustomStringConvertible {
    /// A piece plane holds something other than exactly 0 or 1 (NaN included).
    /// Row and column are the encoder's (row 0 = the encoder's top row).
    case pieceValueNotZeroOrOne(position: Int, plane: Int, row: Int, col: Int, value: Float)
    /// Two piece planes are 1 on the same square.
    case twoPiecesOnOneSquare(position: Int, row: Int, col: Int, firstPlane: Int, secondPlane: Int)
    /// The position count is negative.
    case negativePositionCount(Int)
    /// The input buffer is not exactly `positions × planeCount × 64` floats.
    case inputCountMismatch(positions: Int, expected: Int, actual: Int)
    /// The output buffer is not exactly `positions × totalHeads × 64` indices.
    case outputCountMismatch(positions: Int, expected: Int, actual: Int)
    /// A branch's hash cannot be built (`EngramBranchHasher.HasherError`).
    case branchHash(branch: String, EngramBranchHasher.HasherError)
    /// `positions × perPosition` (floats of input or indices of output) does
    /// not fit in `Int`.
    case sizeOverflow(positions: Int, perPosition: Int)
    /// The placement-fingerprint buffer is not exactly one per position.
    case placementCountMismatch(positions: Int, actual: Int)

    var description: String {
        switch self {
        case .pieceValueNotZeroOrOne(let position, let plane, let row, let col, let value):
            return "Engram indexer: position \(position) piece plane \(plane) row \(row) col \(col) holds \(value), not 0 or 1"
        case .twoPiecesOnOneSquare(let position, let row, let col, let firstPlane, let secondPlane):
            return "Engram indexer: position \(position) row \(row) col \(col) has pieces on planes \(firstPlane) and \(secondPlane)"
        case .negativePositionCount(let positions):
            return "Engram indexer: negative position count \(positions)"
        case .inputCountMismatch(let positions, let expected, let actual):
            return "Engram indexer: \(positions) positions need \(expected) input floats, got \(actual)"
        case .outputCountMismatch(let positions, let expected, let actual):
            return "Engram indexer: \(positions) positions need \(expected) output indices, got \(actual)"
        case .branchHash(let branch, let error):
            return "Engram indexer: branch '\(branch)': \(error.description)"
        case .sizeOverflow(let positions, let perPosition):
            return "Engram indexer: \(positions) positions × \(perPosition) per position does not fit in Int"
        case .placementCountMismatch(let positions, let actual):
            return "Engram indexer: \(positions) positions need \(positions) placement fingerprints, got \(actual)"
        }
    }
}

/// Computes `engram_indices` for one network: for N positions, as contiguous
/// fp32 planes in the network's input encoding (`[N, planeCount, 8, 8]`),
/// the Int32 tensor `[N, totalHeads, 8, 8]` — every branch's heads, in branch
/// order, then each branch's feature sets in order, then each set's heads
/// (`EngramBranch.heads`, the branch-global head order), each an 8×8 plane in the encoder's square order
/// (`row × 8 + col`, row 0 the encoder's top row), holding the row its head's
/// table is read at for that square.
///
/// Why from the planes: every evaluation and training path already hands the
/// network encoded planes, and planes 0–11 of every `InputEncoding` are the
/// current position's pieces in the side-to-move frame (`BoardEncoder`:
/// history encodings stack older frames after frame 0). Reading them here
/// means no caller, replay buffer, corpus or session format changes, and the
/// key is by construction the one the frequency analysis counted.
///
/// Keys: each feature set's key of the plan-frame square (plan square =
/// (7 − row) × 8 + col; codes from `EngramSquareCodes`, off-board neighbours
/// code 13), computed once per position for every set any branch reads.
/// `patch3x3_square` (`EngramFeatureVariant.patch3x3Square`) is repeated
/// here in a flat, allocation-free form, which `EngramIndexerTests` pins to
/// the analysis code bit for bit; every other set calls
/// `EngramBranchFeatureSet.key(_:square:)`, the shared definition, on the
/// position's square codes.
///
/// Malformed planes (a piece value other than 0 or 1, two pieces on a square)
/// throw `EngramIndexerError` naming the position and square instead of
/// trapping, so a corrupt buffer stops the caller with a message rather than
/// killing a training process. All-zero planes are valid (every square empty;
/// the dummy feeds use them).
///
/// Thread safety: immutable and `Sendable`. A call keeps all its scratch in
/// stack memory per chunk (`withUnsafeTemporaryAllocation`), so one indexer
/// may be called concurrently from any number of threads (a network's serial
/// execution queue, other networks', tests) as long as each call has its own
/// output buffer. Work runs on `DispatchQueue.concurrentPerform`; call it
/// from a dispatch queue, never from inside a Swift `Task`, like other long
/// synchronous work.
struct EngramIndexer: Sendable {
    /// One feature set of a branch: its hash and its place in the output.
    struct FeatureSet: Sendable, Equatable {
        let featureSet: EngramBranchFeatureSet
        let hasher: EngramBranchHasher
        /// Output head index of this set's head 0.
        let firstHead: Int
    }

    /// One branch's place in the output.
    struct Branch: Sendable, Equatable {
        let name: String
        /// Output head index of this branch's head 0 (its first set's).
        let firstHead: Int
        /// The branch's feature sets, in its order.
        let featureSets: [FeatureSet]
    }

    /// Positions per `concurrentPerform` iteration: enough work to amortize
    /// dispatch (each position is ~64 keys and a few hashes each), small
    /// enough that a 4096-position batch spreads over every core.
    static let positionsPerChunk = 32

    /// Squares on the board.
    static let squareCount = 64

    let inputEncoding: InputEncoding
    let branches: [Branch]
    /// Heads of all branches.
    let totalHeads: Int
    /// The feature sets whose keys a position needs, each once, in the
    /// order branches first read them.
    let keySources: [EngramBranchFeatureSet]

    /// Input planes per position.
    var planeCount: Int { inputEncoding.planeCount }

    // Flattened for the hot loop: every feature set's words in one array
    // (word i of the flat list is `DCMSplitMix64.mix(key ^ flatWordSeeds[i])`
    // with `key` the square's key of source `flatWordKeySources[i]`), and
    // every head's extraction from that flat list, in output head order.
    private let flatWordSeeds: [UInt64]
    private let flatWordKeySources: [Int]
    private let flatHeadWords: [Int]
    private let flatHeadShifts: [UInt64]
    private let flatHeadMasks: [UInt64]

    /// The indexer of `architecture`, or nil when it has no Engram. The
    /// architecture is expected to be validated; what the indexer itself
    /// relies on (layout, 31-bit rows) is checked again and thrown.
    static func make(for architecture: NetworkArchitecture) throws -> EngramIndexer? {
        guard let engram = architecture.engram else { return nil }
        return try EngramIndexer(inputEncoding: architecture.inputEncoding, configuration: engram)
    }

    init(inputEncoding: InputEncoding, configuration: EngramConfiguration) throws {
        var built: [Branch] = []
        var sources: [EngramBranchFeatureSet] = []
        var wordSeeds: [UInt64] = []
        var wordKeySources: [Int] = []
        var headWords: [Int] = []
        var headShifts: [UInt64] = []
        var headMasks: [UInt64] = []
        for branch in configuration.branches {
            let branchFirstHead = headWords.count
            var sets: [FeatureSet] = []
            for entry in branch.featureSets {
                let hasher: EngramBranchHasher
                do {
                    hasher = try EngramBranchHasher(hash: entry.hash)
                } catch let error as EngramBranchHasher.HasherError {
                    throw EngramIndexerError.branchHash(branch: branch.name, error)
                }
                let source: Int
                if let existing = sources.firstIndex(of: entry.featureSet) {
                    source = existing
                } else {
                    source = sources.count
                    sources.append(entry.featureSet)
                }
                sets.append(FeatureSet(featureSet: entry.featureSet, hasher: hasher, firstHead: headWords.count))
                let wordBase = wordSeeds.count
                wordSeeds.append(contentsOf: hasher.wordSeeds)
                wordKeySources.append(contentsOf: hasher.wordSeeds.map { _ in source })
                for head in hasher.heads {
                    headWords.append(wordBase + head.word)
                    headShifts.append(head.shift)
                    headMasks.append(head.mask)
                }
            }
            built.append(Branch(name: branch.name, firstHead: branchFirstHead, featureSets: sets))
        }
        self.inputEncoding = inputEncoding
        branches = built
        totalHeads = headWords.count
        keySources = sources
        flatWordSeeds = wordSeeds
        flatWordKeySources = wordKeySources
        flatHeadWords = headWords
        flatHeadShifts = headShifts
        flatHeadMasks = headMasks
    }

    /// Floats of input for `positions` positions. Throws instead of trapping
    /// when the count overflows `Int` (a corrupt or hostile count reaches
    /// here before any buffer is sized from it).
    func inputCount(positions: Int) throws -> Int {
        try Self.count(positions: positions, perPosition: planeCount * Self.squareCount)
    }

    /// Indices of output for `positions` positions; throws like `inputCount`.
    func outputCount(positions: Int) throws -> Int {
        try Self.count(positions: positions, perPosition: totalHeads * Self.squareCount)
    }

    /// `positions × perPosition`, checked. `perPosition` is small (planes or
    /// heads × 64, fixed by a validated architecture), so only the product
    /// with an outside count can overflow.
    private static func count(positions: Int, perPosition: Int) throws -> Int {
        guard positions >= 0 else { throw EngramIndexerError.negativePositionCount(positions) }
        let (product, overflow) = positions.multipliedReportingOverflow(by: perPosition)
        guard !overflow else { throw EngramIndexerError.sizeOverflow(positions: positions, perPosition: perPosition) }
        return product
    }

    /// Writes the indices of `positions` positions (`planes`, exactly
    /// `inputCount(positions:)` floats) into `indices` (exactly
    /// `outputCount(positions:)` Int32s). On a throw the contents of
    /// `indices` are unspecified. When several positions are malformed, the
    /// error names one in the lowest-numbered chunk of
    /// `positionsPerChunk` positions that has one (the first in that chunk).
    func computeIndices(
        positions: Int, planes: UnsafeBufferPointer<Float>, into indices: UnsafeMutableBufferPointer<Int32>
    ) throws {
        try computeIndices(positions: positions, planes: planes, into: indices, placements: nil)
    }

    /// `computeIndices`, also writing one placement fingerprint per position
    /// into `placements` (exactly `positions` values) when given: a 64-bit
    /// hash of the position's piece placement — the 64 square codes the
    /// kernel already decoded for the keys — so two positions share one only
    /// if their pieces stand on the same squares (or by a 64-bit collision).
    ///
    /// Why here: the trainer's Engram telemetry counts the distinct positions
    /// a window looked up (`EngramDistinctPositions`). Reading the decoded
    /// codes costs 8 word mixes per position on top of the 64 keys' hashing;
    /// a second pass over the 12 piece planes cost about 170 ms per
    /// 4,096-position batch (3.1 M float reads) on the trainer's queue.
    func computeIndices(
        positions: Int, planes: UnsafeBufferPointer<Float>, into indices: UnsafeMutableBufferPointer<Int32>,
        placements: UnsafeMutableBufferPointer<UInt64>?
    ) throws {
        let expectedInput = try inputCount(positions: positions)
        guard planes.count == expectedInput else {
            throw EngramIndexerError.inputCountMismatch(positions: positions, expected: expectedInput, actual: planes.count)
        }
        let expectedOutput = try outputCount(positions: positions)
        guard indices.count == expectedOutput else {
            throw EngramIndexerError.outputCountMismatch(
                positions: positions, expected: expectedOutput, actual: indices.count)
        }
        if let placements, placements.count != positions {
            throw EngramIndexerError.placementCountMismatch(positions: positions, actual: placements.count)
        }
        guard positions > 0 else { return }
        guard let planeBase = planes.baseAddress, let indexBase = indices.baseAddress else {
            preconditionFailure("non-empty buffers (\(planes.count) floats, \(indices.count) indices) without a base address")
        }

        let chunkCount = (positions + Self.positionsPerChunk - 1) / Self.positionsPerChunk
        var chunkErrors = [EngramIndexerError?](repeating: nil, count: chunkCount)
        let keySources = self.keySources
        flatWordSeeds.withUnsafeBufferPointer { wordSeeds in
            flatWordKeySources.withUnsafeBufferPointer { wordKeySources in
                flatHeadWords.withUnsafeBufferPointer { headWords in
                    flatHeadShifts.withUnsafeBufferPointer { headShifts in
                        flatHeadMasks.withUnsafeBufferPointer { headMasks in
                            chunkErrors.withUnsafeMutableBufferPointer { errors in
                                let kernel = Kernel(
                                    positions: positions, planeStride: planeCount * Self.squareCount,
                                    totalHeads: totalHeads, planes: planeBase, indices: indexBase,
                                    keySources: keySources, wordSeeds: wordSeeds, wordKeySources: wordKeySources,
                                    headWords: headWords, headShifts: headShifts,
                                    headMasks: headMasks, placements: placements?.baseAddress, chunkErrors: errors)
                                DispatchQueue.concurrentPerform(iterations: chunkCount) { chunk in
                                    kernel.run(chunk: chunk)
                                }
                            }
                        }
                    }
                }
            }
        }
        for case let error? in chunkErrors {
            throw error
        }
    }

    /// The 64 `patch3x3_square` keys of one position (`planeCount × 64`
    /// floats), in the encoder's square order — the keys `computeIndices`
    /// hashes, through the same code. Allocates; for tests and tools.
    func squareKeys(ofPosition planes: UnsafeBufferPointer<Float>) throws -> [UInt64] {
        try squareKeys(ofPosition: planes, featureSet: .patch3x3Square)
    }

    /// The 64 keys of `featureSet` for one position, in the encoder's square
    /// order, through the code `computeIndices` hashes them with — for any
    /// set, read by a branch of this network or not. Allocates; for tests
    /// and tools (the analyzer's collision picture).
    func squareKeys(ofPosition planes: UnsafeBufferPointer<Float>,
                    featureSet: EngramBranchFeatureSet) throws -> [UInt64] {
        let expected = try inputCount(positions: 1)
        guard planes.count == expected else {
            throw EngramIndexerError.inputCountMismatch(positions: 1, expected: expected, actual: planes.count)
        }
        guard let base = planes.baseAddress else {
            preconditionFailure("a non-empty buffer of \(planes.count) floats without a base address")
        }
        var keys = [UInt64](repeating: 0, count: Self.squareCount)
        var grid = Self.emptyPaddedGrid()
        try keys.withUnsafeMutableBufferPointer { keyBuffer in
            try grid.withUnsafeMutableBufferPointer { gridBuffer in
                guard let keyBase = keyBuffer.baseAddress, let gridBase = gridBuffer.baseAddress else {
                    preconditionFailure("non-empty key and grid arrays without a base address")
                }
                try Self.readPosition(position: 0, planes: base, grid: gridBase)
                Self.writeKeys(of: [featureSet], grid: gridBase, keys: keyBase)
            }
        }
        return keys
    }

    // MARK: - Keys

    /// Side of the padded code grid: the 8×8 board plus a one-square border
    /// of off-board codes, so every 3×3 window is nine plain reads.
    private static let gridSide = 10
    private static let gridCount = gridSide * gridSide

    /// A grid with the off-board border set and an empty board.
    private static func emptyPaddedGrid() -> [UInt8] {
        var grid = [UInt8](repeating: EngramSquareCodes.offBoard, count: gridCount)
        for rank in 0..<8 {
            for file in 0..<8 { grid[(rank + 1) * gridSide + file + 1] = 0 }
        }
        return grid
    }

    /// Reads position `position`'s piece planes (at `planes`) into `grid`
    /// (whose border must hold the off-board code; the board area is
    /// overwritten).
    @inline(__always)
    private static func readPosition(
        position: Int, planes: UnsafePointer<Float>, grid: UnsafeMutablePointer<UInt8>
    ) throws {
        // Board area to empty. The code a square gets is plane + 1 (1–6 my
        // P N B R Q K, 7–12 theirs), at plan rank 7 − encoder row.
        for rank in 0..<8 {
            (grid + (rank + 1) * gridSide + 1).update(repeating: 0, count: 8)
        }
        for plane in 0..<EngramSquareCodes.piecePlaneCount {
            let planeValues = planes + plane * squareCount
            for square in 0..<squareCount {
                let value = planeValues[square]
                if value == 0 { continue }
                let row = square >> 3
                let col = square & 7
                guard value == 1 else {
                    throw EngramIndexerError.pieceValueNotZeroOrOne(
                        position: position, plane: plane, row: row, col: col, value: value)
                }
                let cell = (8 - row) * gridSide + col + 1
                let existing = grid[cell]
                guard existing == 0 else {
                    throw EngramIndexerError.twoPiecesOnOneSquare(
                        position: position, row: row, col: col, firstPlane: Int(existing) - 1, secondPlane: plane)
                }
                grid[cell] = UInt8(plane + 1)
            }
        }
    }

    /// Writes the 64 keys of each of `sources` for the board in `grid` (as
    /// `readPosition` left it) to `keys`: source s's keys at
    /// `keys[s × 64 + encoder square]`. `patch3x3_square` through the flat
    /// form below; every other set through `EngramBranchFeatureSet.key` on
    /// the position's square codes (read from the grid once, only when such
    /// a set is asked for).
    @inline(__always)
    private static func writeKeys(
        of sources: [EngramBranchFeatureSet], grid: UnsafePointer<UInt8>, keys: UnsafeMutablePointer<UInt64>
    ) {
        var codes: EngramSquareCodes?
        for (source, featureSet) in sources.enumerated() {
            let out = keys + source * squareCount
            switch featureSet {
            case .patch3x3Square:
                patch3x3SquareKeys(grid: grid, keys: out)
            case .patch3x3PawnWindow5x5, .patch3x3KnightSquares:
                let positionCodes = codes ?? squareCodes(grid: grid)
                codes = positionCodes
                for row in 0..<8 {
                    for col in 0..<8 {
                        out[row * 8 + col] = featureSet.key(positionCodes, square: (7 - row) * 8 + col)
                    }
                }
            }
        }
    }

    /// The board in `grid` as `EngramSquareCodes` (plan square order).
    private static func squareCodes(grid: UnsafePointer<UInt8>) -> EngramSquareCodes {
        var codes = [UInt8](repeating: 0, count: squareCount)
        for rank in 0..<8 {
            for file in 0..<8 {
                codes[rank * 8 + file] = grid[(rank + 1) * gridSide + file + 1]
            }
        }
        return EngramSquareCodes(codes: codes)
    }

    /// The 64 `patch3x3_square` keys of the board in `grid`, in encoder
    /// square order: `EngramFeatureVariant.patch3x3Square`'s arithmetic in
    /// flat form.
    @inline(__always)
    private static func patch3x3SquareKeys(grid: UnsafePointer<UInt8>, keys: UnsafeMutablePointer<UInt64>) {
        let base = EngramSquareCodes.codeBase
        let squareShift = EngramFeatureVariant.patchBits
        for row in 0..<8 {
            let rank = 7 - row
            for col in 0..<8 {
                let centre = grid + (rank + 1) * gridSide + col + 1
                // Horner over slots 8 … 0: slot 0 ends least significant.
                var patch: UInt64 = 0
                patch = patch &* base &+ UInt64(centre[gridSide + 1])
                patch = patch &* base &+ UInt64(centre[gridSide])
                patch = patch &* base &+ UInt64(centre[gridSide - 1])
                patch = patch &* base &+ UInt64(centre[1])
                patch = patch &* base &+ UInt64(centre[0])
                patch = patch &* base &+ UInt64(centre[-1])
                patch = patch &* base &+ UInt64(centre[-gridSide + 1])
                patch = patch &* base &+ UInt64(centre[-gridSide])
                patch = patch &* base &+ UInt64(centre[-gridSide - 1])
                let planSquare = rank * 8 + col
                keys[row * 8 + col] = patch | (UInt64(planSquare) << squareShift)
            }
        }
    }

    /// The placement fingerprint of the board in `grid` (as `readPosition`
    /// left it): each rank's eight square codes (one byte each, 0–12) read
    /// as one 64-bit word and folded through SplitMix64. The codes are the
    /// whole piece placement, so equal placements give equal fingerprints.
    @inline(__always)
    private static func placementFingerprint(grid: UnsafePointer<UInt8>) -> UInt64 {
        var hash: UInt64 = 0
        for rank in 0..<8 {
            let rankCodes = UnsafeRawPointer(grid + (rank + 1) * gridSide + 1).loadUnaligned(as: UInt64.self)
            hash = DCMSplitMix64.mix(hash ^ rankCodes ^ UInt64(rank))
        }
        return hash
    }

    // MARK: - Kernel

    /// One call's pointers, shared by its `concurrentPerform` chunks.
    ///
    /// `@unchecked Sendable` because the compiler cannot see the discipline:
    /// every pointer outlives `concurrentPerform` (the enclosing
    /// `withUnsafe…` scopes); the planes and the hash tables are only read;
    /// chunk c writes only its own positions' slice of `indices` (and of
    /// `placements`) and its own `chunkErrors[c]`.
    private struct Kernel: @unchecked Sendable {
        let positions: Int
        let planeStride: Int
        let totalHeads: Int
        let planes: UnsafePointer<Float>
        let indices: UnsafeMutablePointer<Int32>
        let keySources: [EngramBranchFeatureSet]
        let wordSeeds: UnsafeBufferPointer<UInt64>
        let wordKeySources: UnsafeBufferPointer<Int>
        let headWords: UnsafeBufferPointer<Int>
        let headShifts: UnsafeBufferPointer<UInt64>
        let headMasks: UnsafeBufferPointer<UInt64>
        /// One fingerprint per position, or nil when not asked for.
        let placements: UnsafeMutablePointer<UInt64>?
        let chunkErrors: UnsafeMutableBufferPointer<EngramIndexerError?>

        func run(chunk: Int) {
            let first = chunk * EngramIndexer.positionsPerChunk
            let end = min(first + EngramIndexer.positionsPerChunk, positions)
            let wordCount = wordSeeds.count
            let keyCount = max(keySources.count, 1) * EngramIndexer.squareCount
            withUnsafeTemporaryAllocation(of: UInt8.self, capacity: EngramIndexer.gridCount) { gridBuffer in
                withUnsafeTemporaryAllocation(of: UInt64.self, capacity: keyCount) { keyBuffer in
                    withUnsafeTemporaryAllocation(of: UInt64.self, capacity: max(wordCount, 1)) { wordBuffer in
                        guard let grid = gridBuffer.baseAddress, let keys = keyBuffer.baseAddress,
                              let words = wordBuffer.baseAddress else {
                            preconditionFailure("withUnsafeTemporaryAllocation returned a nil base address")
                        }
                        // Border once per chunk; `squareKeys` rewrites only the board area.
                        grid.initialize(repeating: EngramSquareCodes.offBoard, count: EngramIndexer.gridCount)
                        keys.initialize(repeating: 0, count: keyCount)
                        words.initialize(repeating: 0, count: max(wordCount, 1))
                        for position in first..<end {
                            do {
                                try EngramIndexer.readPosition(
                                    position: position, planes: planes + position * planeStride, grid: grid)
                            } catch let error as EngramIndexerError {
                                chunkErrors[chunk] = error
                                return
                            } catch {
                                preconditionFailure("EngramIndexer.readPosition threw a non-indexer error: \(error)")
                            }
                            EngramIndexer.writeKeys(of: keySources, grid: grid, keys: keys)
                            placements?[position] = EngramIndexer.placementFingerprint(grid: grid)
                            let out = indices + position * totalHeads * EngramIndexer.squareCount
                            for square in 0..<EngramIndexer.squareCount {
                                for w in 0..<wordCount {
                                    let key = keys[wordKeySources[w] * EngramIndexer.squareCount + square]
                                    words[w] = EngramBranchHasher.hashWord(ofKey: key, wordSeed: wordSeeds[w])
                                }
                                for head in 0..<totalHeads {
                                    let row = EngramBranchHasher.row(
                                        ofWord: words[headWords[head]], shift: headShifts[head], mask: headMasks[head])
                                    // At most 31 bits (`EngramBranchHasher` refuses wider heads),
                                    // so the conversion never changes the value.
                                    out[head * EngramIndexer.squareCount + square] = Int32(truncatingIfNeeded: row)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
