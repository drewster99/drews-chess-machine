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
        }
    }
}

/// Computes `engram_indices` for one network: for N positions, as contiguous
/// fp32 planes in the network's input encoding (`[N, planeCount, 8, 8]`),
/// the Int32 tensor `[N, totalHeads, 8, 8]` — every branch's heads, in branch
/// order then head order, each an 8×8 plane in the encoder's square order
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
/// Key: `patch3x3_square` — `EngramFeatureVariant.patch3x3Square`'s key of
/// the plan-frame square (plan square = (7 − row) × 8 + col; codes from
/// `EngramSquareCodes`, off-board neighbours code 13). The arithmetic is
/// repeated here in a flat, allocation-free form; `EngramIndexerTests` pins
/// it to the analysis code bit for bit.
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
    /// One branch's place in the output.
    struct Branch: Sendable, Equatable {
        let name: String
        let hasher: EngramBranchHasher
        /// Output head index of this branch's head 0.
        let firstHead: Int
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

    /// Input planes per position.
    var planeCount: Int { inputEncoding.planeCount }

    // Flattened for the hot loop: every branch's words in one array (word i
    // of the flat list is `DCMSplitMix64.mix(key ^ flatWordSeeds[i])`), and
    // every head's extraction from that flat list, in output head order.
    private let flatWordSeeds: [UInt64]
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
        var wordSeeds: [UInt64] = []
        var headWords: [Int] = []
        var headShifts: [UInt64] = []
        var headMasks: [UInt64] = []
        for branch in configuration.branches {
            switch branch.featureSet {
            case .patch3x3Square:
                break
            }
            let hasher: EngramBranchHasher
            do {
                hasher = try EngramBranchHasher(hash: branch.hash)
            } catch let error as EngramBranchHasher.HasherError {
                throw EngramIndexerError.branchHash(branch: branch.name, error)
            }
            built.append(Branch(name: branch.name, hasher: hasher, firstHead: headWords.count))
            let wordBase = wordSeeds.count
            wordSeeds.append(contentsOf: hasher.wordSeeds)
            for head in hasher.heads {
                headWords.append(wordBase + head.word)
                headShifts.append(head.shift)
                headMasks.append(head.mask)
            }
        }
        self.inputEncoding = inputEncoding
        branches = built
        totalHeads = headWords.count
        flatWordSeeds = wordSeeds
        flatHeadWords = headWords
        flatHeadShifts = headShifts
        flatHeadMasks = headMasks
    }

    /// Floats of input for `positions` positions.
    func inputCount(positions: Int) -> Int { positions * planeCount * Self.squareCount }

    /// Indices of output for `positions` positions.
    func outputCount(positions: Int) -> Int { positions * totalHeads * Self.squareCount }

    /// Writes the indices of `positions` positions (`planes`, exactly
    /// `inputCount(positions:)` floats) into `indices` (exactly
    /// `outputCount(positions:)` Int32s). On a throw the contents of
    /// `indices` are unspecified. When several positions are malformed, the
    /// error names one in the lowest-numbered chunk of
    /// `positionsPerChunk` positions that has one (the first in that chunk).
    func computeIndices(
        positions: Int, planes: UnsafeBufferPointer<Float>, into indices: UnsafeMutableBufferPointer<Int32>
    ) throws {
        guard positions >= 0 else { throw EngramIndexerError.negativePositionCount(positions) }
        let expectedInput = inputCount(positions: positions)
        guard planes.count == expectedInput else {
            throw EngramIndexerError.inputCountMismatch(positions: positions, expected: expectedInput, actual: planes.count)
        }
        let expectedOutput = outputCount(positions: positions)
        guard indices.count == expectedOutput else {
            throw EngramIndexerError.outputCountMismatch(
                positions: positions, expected: expectedOutput, actual: indices.count)
        }
        guard positions > 0 else { return }
        guard let planeBase = planes.baseAddress, let indexBase = indices.baseAddress else {
            preconditionFailure("non-empty buffers (\(planes.count) floats, \(indices.count) indices) without a base address")
        }

        let chunkCount = (positions + Self.positionsPerChunk - 1) / Self.positionsPerChunk
        var chunkErrors = [EngramIndexerError?](repeating: nil, count: chunkCount)
        flatWordSeeds.withUnsafeBufferPointer { wordSeeds in
            flatHeadWords.withUnsafeBufferPointer { headWords in
                flatHeadShifts.withUnsafeBufferPointer { headShifts in
                    flatHeadMasks.withUnsafeBufferPointer { headMasks in
                        chunkErrors.withUnsafeMutableBufferPointer { errors in
                            let kernel = Kernel(
                                positions: positions, planeStride: planeCount * Self.squareCount,
                                totalHeads: totalHeads, planes: planeBase, indices: indexBase,
                                wordSeeds: wordSeeds, headWords: headWords, headShifts: headShifts,
                                headMasks: headMasks, chunkErrors: errors)
                            DispatchQueue.concurrentPerform(iterations: chunkCount) { chunk in
                                kernel.run(chunk: chunk)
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
        guard planes.count == inputCount(positions: 1) else {
            throw EngramIndexerError.inputCountMismatch(
                positions: 1, expected: inputCount(positions: 1), actual: planes.count)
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
                try Self.squareKeys(position: 0, planes: base, grid: gridBase, keys: keyBase)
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
    /// overwritten) and writes its 64 keys to `keys` in encoder square order.
    @inline(__always)
    private static func squareKeys(
        position: Int, planes: UnsafePointer<Float>, grid: UnsafeMutablePointer<UInt8>,
        keys: UnsafeMutablePointer<UInt64>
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

    // MARK: - Kernel

    /// One call's pointers, shared by its `concurrentPerform` chunks.
    ///
    /// `@unchecked Sendable` because the compiler cannot see the discipline:
    /// every pointer outlives `concurrentPerform` (the enclosing
    /// `withUnsafe…` scopes); the planes and the hash tables are only read;
    /// chunk c writes only its own positions' slice of `indices` and its own
    /// `chunkErrors[c]`.
    private struct Kernel: @unchecked Sendable {
        let positions: Int
        let planeStride: Int
        let totalHeads: Int
        let planes: UnsafePointer<Float>
        let indices: UnsafeMutablePointer<Int32>
        let wordSeeds: UnsafeBufferPointer<UInt64>
        let headWords: UnsafeBufferPointer<Int>
        let headShifts: UnsafeBufferPointer<UInt64>
        let headMasks: UnsafeBufferPointer<UInt64>
        let chunkErrors: UnsafeMutableBufferPointer<EngramIndexerError?>

        func run(chunk: Int) {
            let first = chunk * EngramIndexer.positionsPerChunk
            let end = min(first + EngramIndexer.positionsPerChunk, positions)
            let wordCount = wordSeeds.count
            withUnsafeTemporaryAllocation(of: UInt8.self, capacity: EngramIndexer.gridCount) { gridBuffer in
                withUnsafeTemporaryAllocation(of: UInt64.self, capacity: EngramIndexer.squareCount) { keyBuffer in
                    withUnsafeTemporaryAllocation(of: UInt64.self, capacity: max(wordCount, 1)) { wordBuffer in
                        guard let grid = gridBuffer.baseAddress, let keys = keyBuffer.baseAddress,
                              let words = wordBuffer.baseAddress else {
                            preconditionFailure("withUnsafeTemporaryAllocation returned a nil base address")
                        }
                        // Border once per chunk; `squareKeys` rewrites only the board area.
                        grid.initialize(repeating: EngramSquareCodes.offBoard, count: EngramIndexer.gridCount)
                        keys.initialize(repeating: 0, count: EngramIndexer.squareCount)
                        words.initialize(repeating: 0, count: max(wordCount, 1))
                        for position in first..<end {
                            do {
                                try EngramIndexer.squareKeys(
                                    position: position, planes: planes + position * planeStride, grid: grid, keys: keys)
                            } catch let error as EngramIndexerError {
                                chunkErrors[chunk] = error
                                return
                            } catch {
                                preconditionFailure("EngramIndexer.squareKeys threw a non-indexer error: \(error)")
                            }
                            let out = indices + position * totalHeads * EngramIndexer.squareCount
                            for square in 0..<EngramIndexer.squareCount {
                                let key = keys[square]
                                for w in 0..<wordCount {
                                    words[w] = DCMSplitMix64.mix(key ^ wordSeeds[w])
                                }
                                for head in 0..<totalHeads {
                                    let row = (words[headWords[head]] >> headShifts[head]) & headMasks[head]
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
