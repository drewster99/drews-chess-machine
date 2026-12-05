import Foundation

/// The compact form of one batch's Engram lookups that a `touched_rows`
/// training step feeds its graph (`EngramTableUpdate.touchedRows`;
/// `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md` S4).
///
/// Per head, from the batch's row indices (`EngramIndexer`'s
/// `[batch, totalHeads, 8, 8]` Int32 layout):
///
/// - `uniqueRows` — the distinct rows the head's lookups hit, ascending, then
///   padded to `slotCount` by repeating the last one;
/// - `slots` — for each lookup, in the gather's order (position-major, then
///   square: the head's plane flattened), its position in `uniqueRows`;
/// - `sources` — for each slot, `min(slot, count − 1)`: the slot whose
///   gradient it applies. A padded slot repeats the last real row and takes
///   that row's gradient, so its scatter writes the same bits as the real
///   slot: the duplicate writes are identical, their order cannot matter, and
///   no row outside the batch's set is ever written. Nothing is masked;
/// - `realSlotMasks` — 1 for a real slot, 0 for padding, fp32: the
///   `[DYNAMICS]` sums read it so padding is not counted twice;
/// - `uniqueCounts` — the number of real slots, 1…`slotCount`.
///
/// Why the shapes are fixed: the training executable is compiled per batch
/// size, so the slot count must not depend on the data. `slotCount` is
/// `min(rows, batch × 64)` — every lookup distinct is the worst case — so a
/// step's cost never depends on its data, and the random-data benchmark
/// measures the real cost.
///
/// Ascending rows: deterministic, and the scatter walks memory in order.
/// Method per head: mark a bitset of the head's rows (reused across batches),
/// walk its set bits in order writing slot numbers into a reused row → slot
/// map, then map each lookup through it. Heads run in parallel
/// (`DispatchQueue.concurrentPerform`, called on the trainer's queue, never
/// inside a `Task`). Every array is reused across calls; a call fully
/// rewrites every element it publishes, so nothing from an earlier batch can
/// leak into a later one.
///
/// Not thread-safe: one instance per trainer per batch size, used on the
/// trainer's serial execution queue.
final class EngramTouchedRows {
    enum CompactionError: Error, CustomStringConvertible, LocalizedError, Equatable {
        case wrongIndexCount(expected: Int, got: Int)
        case indexOutOfRange(head: Int, lookup: Int, value: Int32, rows: Int)
        case invalidConfiguration(String)

        var description: String {
            switch self {
            case .wrongIndexCount(let expected, let got):
                return "Engram touched rows: \(got) row indices for a batch that holds \(expected)"
            case .indexOutOfRange(let head, let lookup, let value, let rows):
                return "Engram touched rows: head \(head) lookup \(lookup) has row \(value), outside 0..<\(rows)"
            case .invalidConfiguration(let detail):
                return "Engram touched rows: \(detail)"
            }
        }

        var errorDescription: String? { description }
    }

    /// One head's reused arrays.
    final class Head {
        let rows: Int
        let slotCount: Int
        fileprivate(set) var uniqueRows: [Int32]
        fileprivate(set) var slots: [Int32]
        fileprivate(set) var sources: [Int32]
        fileprivate(set) var realSlotMask: [Float]
        fileprivate(set) var uniqueCount = 0
        fileprivate var seen: [UInt64]
        fileprivate var slotOfRow: [Int32]
        fileprivate var failure: CompactionError?

        init(rows: Int, lookups: Int) {
            self.rows = rows
            self.slotCount = EngramTouchedRows.slotCount(rows: rows, lookups: lookups)
            self.uniqueRows = [Int32](repeating: 0, count: slotCount)
            self.slots = [Int32](repeating: 0, count: lookups)
            self.sources = [Int32](repeating: 0, count: slotCount)
            self.realSlotMask = [Float](repeating: 0, count: slotCount)
            self.seen = [UInt64](repeating: 0, count: (rows + 63) / 64)
            self.slotOfRow = [Int32](repeating: 0, count: rows)
        }
    }

    let batchSize: Int
    let lookupsPerHead: Int
    let heads: [Head]

    /// `min(rows, lookups)`: the most distinct rows a head can see in one batch.
    static func slotCount(rows: Int, lookups: Int) -> Int { min(rows, lookups) }

    /// `headRowCounts`: each index plane's table rows, in plane order (branch
    /// then head — `EngramIndexer`'s order).
    init(headRowCounts: [Int], batchSize: Int) throws {
        guard batchSize > 0 else {
            throw CompactionError.invalidConfiguration("batch size \(batchSize) must be positive")
        }
        guard !headRowCounts.isEmpty, headRowCounts.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }) else {
            throw CompactionError.invalidConfiguration("head row counts \(headRowCounts) must be 1…\(Int32.max)")
        }
        self.batchSize = batchSize
        self.lookupsPerHead = batchSize * EngramIndexer.squareCount
        self.heads = headRowCounts.map { Head(rows: $0, lookups: batchSize * EngramIndexer.squareCount) }
    }

    /// Compact `indices` (`[batch, heads, 8, 8]`, the batch this instance
    /// was made for). On return every head's arrays describe this batch;
    /// on a throw they are unspecified.
    func compute(indices: UnsafeBufferPointer<Int32>) throws {
        let squares = EngramIndexer.squareCount
        let planes = heads.count
        let expected = batchSize * planes * squares
        guard indices.count == expected, let base = indices.baseAddress else {
            throw CompactionError.wrongIndexCount(expected: expected, got: indices.count)
        }
        let kernel = Kernel(heads: heads, planes: planes, batch: batchSize, indices: base)
        DispatchQueue.concurrentPerform(iterations: planes) { plane in
            kernel.run(plane: plane)
        }
        for head in heads {
            if let failure = head.failure { throw failure }
        }
    }

    /// `compute(indices:)` over an array.
    func compute(indices: [Int32]) throws {
        try indices.withUnsafeBufferPointer { try compute(indices: $0) }
    }

    /// One call's inputs, shared by its `concurrentPerform` iterations.
    ///
    /// `@unchecked Sendable` because the compiler cannot see the discipline:
    /// `indices` outlives `concurrentPerform` (the caller's buffer scope) and
    /// is only read; iteration p touches only `heads[p]`, whose arrays no
    /// other iteration reads or writes.
    private struct Kernel: @unchecked Sendable {
        let heads: [Head]
        let planes: Int
        let batch: Int
        let indices: UnsafePointer<Int32>

        func run(plane: Int) {
            EngramTouchedRows.compact(head: heads[plane], plane: plane, planes: planes, batch: batch, indices: indices)
        }
    }

    fileprivate static func compact(head: Head, plane: Int, planes: Int, batch: Int, indices: UnsafePointer<Int32>) {
        head.failure = nil
        let squares = EngramIndexer.squareCount
        let rows = head.rows
        // Mark.
        for word in head.seen.indices { head.seen[word] = 0 }
        for position in 0..<batch {
            let planeBase = (position * planes + plane) * squares
            for square in 0..<squares {
                let row = indices[planeBase + square]
                guard row >= 0, Int(row) < rows else {
                    head.failure = .indexOutOfRange(head: plane, lookup: position * squares + square, value: row, rows: rows)
                    return
                }
                head.seen[Int(row) >> 6] |= 1 << UInt64(Int(row) & 63)
            }
        }
        // Walk the set bits in ascending row order.
        var count = 0
        for word in head.seen.indices {
            var bits = head.seen[word]
            while bits != 0 {
                let bit = bits.trailingZeroBitCount
                bits &= bits - 1
                let row = Int32(word * 64 + bit)
                head.uniqueRows[count] = row
                head.slotOfRow[Int(row)] = Int32(count)
                count += 1
            }
        }
        // `batch ≥ 1`, so at least one lookup marked one row.
        let last = count - 1
        for slot in 0..<head.slotCount {
            let real = slot < count
            if !real { head.uniqueRows[slot] = head.uniqueRows[last] }
            head.sources[slot] = Int32(real ? slot : last)
            head.realSlotMask[slot] = real ? 1 : 0
        }
        // Map each lookup to its slot, in the gather's order.
        for position in 0..<batch {
            let planeBase = (position * planes + plane) * squares
            for square in 0..<squares {
                head.slots[position * squares + square] = head.slotOfRow[Int(indices[planeBase + square])]
            }
        }
        head.uniqueCount = count
    }
}
