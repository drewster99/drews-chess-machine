import XCTest
@testable import DrewsChessMachine

/// `EngramTouchedRows`, the CPU compaction a `touched_rows` training step
/// feeds its graph (`documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md`
/// phase 2, S4). Pure: no Metal.
///
/// The graph scatters each slot's new values into row `uniqueRows[slot]`, so
/// every property here is a property the update's correctness rests on: the
/// rows are the batch's distinct rows exactly (no row outside them is ever
/// written), each lookup's slot points back at its own row, padding repeats
/// the last real row with that row's gradient source (identical writes), and
/// nothing from an earlier batch leaks into a later one.
final class EngramTouchedRowsTests: XCTestCase {

    private static let squares = EngramIndexer.squareCount

    /// `[batch, heads, 8, 8]` indices from a per-(head, lookup) rule.
    private static func indices(batch: Int, headCount: Int, _ row: (_ head: Int, _ lookup: Int) -> Int32) -> [Int32] {
        var out = [Int32](repeating: 0, count: batch * headCount * squares)
        for position in 0..<batch {
            for head in 0..<headCount {
                for square in 0..<squares {
                    out[(position * headCount + head) * squares + square] = row(head, position * squares + square)
                }
            }
        }
        return out
    }

    /// Every invariant of one head's arrays against the lookups it was built
    /// from.
    private static func checkHead(_ head: EngramTouchedRows.Head, lookups: [Int32],
                                  file: StaticString = #filePath, line: UInt = #line) {
        let distinct = Array(Set(lookups)).sorted()
        XCTAssertEqual(head.uniqueCount, distinct.count, "distinct count", file: file, line: line)
        XCTAssertEqual(Array(head.uniqueRows.prefix(head.uniqueCount)), distinct, "ascending distinct rows", file: file, line: line)
        XCTAssertEqual(head.slots.count, lookups.count, file: file, line: line)
        for (lookup, row) in lookups.enumerated() {
            let slot = Int(head.slots[lookup])
            XCTAssertTrue(slot >= 0 && slot < head.uniqueCount, "lookup \(lookup) slot \(slot) is a real slot", file: file, line: line)
            if slot >= 0 && slot < head.uniqueCount {
                XCTAssertEqual(head.uniqueRows[slot], row, "U[slots[k]] == indices[k] at \(lookup)", file: file, line: line)
            }
        }
        let last = head.uniqueCount - 1
        for slot in 0..<head.slotCount {
            let real = slot < head.uniqueCount
            XCTAssertEqual(head.sources[slot], Int32(real ? slot : last), "source of slot \(slot)", file: file, line: line)
            XCTAssertEqual(head.realSlotMask[slot], real ? 1 : 0, "mask of slot \(slot)", file: file, line: line)
            if !real {
                XCTAssertEqual(head.uniqueRows[slot], head.uniqueRows[last], "padding repeats the last row", file: file, line: line)
            }
        }
    }

    private static func lookups(of indices: [Int32], head: Int, headCount: Int, batch: Int) -> [Int32] {
        (0..<(batch * squares)).map { lookup in
            indices[((lookup / squares) * headCount + head) * squares + lookup % squares]
        }
    }

    /// Protects: every lookup to one row gives n = 1 and P − 1 padding slots,
    /// each a copy of that row with source 0.
    /// Fails if: padding is written with another row or another source.
    func testEveryLookupToOneRow() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [1 << 12], batchSize: 3)
        let indices = Self.indices(batch: 3, headCount: 1) { _, _ in 77 }
        try compactor.compute(indices: indices)
        let head = compactor.heads[0]
        XCTAssertEqual(head.slotCount, 3 * 64)
        XCTAssertEqual(head.uniqueCount, 1)
        XCTAssertTrue(head.uniqueRows.allSatisfy { $0 == 77 })
        XCTAssertTrue(head.sources.allSatisfy { $0 == 0 })
        Self.checkHead(head, lookups: Self.lookups(of: indices, head: 0, headCount: 1, batch: 3))
    }

    /// Protects: all lookups distinct give n = P and no padding.
    /// Fails if: a distinct lookup is merged or dropped.
    func testAllLookupsDistinct() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [1 << 12], batchSize: 2)
        let indices = Self.indices(batch: 2, headCount: 1) { _, lookup in Int32(4000 - lookup * 3) }
        try compactor.compute(indices: indices)
        XCTAssertEqual(compactor.heads[0].uniqueCount, compactor.heads[0].slotCount)
        Self.checkHead(compactor.heads[0], lookups: Self.lookups(of: indices, head: 0, headCount: 1, batch: 2))
    }

    /// Protects: a table with fewer rows than the batch's lookups gets
    /// P = rows; a batch touching every row fills every slot.
    /// Fails if: P is sized from the lookups alone.
    func testATableSmallerThanTheBatch() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [16], batchSize: 2)
        XCTAssertEqual(compactor.heads[0].slotCount, 16)
        let indices = Self.indices(batch: 2, headCount: 1) { _, lookup in Int32(lookup % 16) }
        try compactor.compute(indices: indices)
        XCTAssertEqual(compactor.heads[0].uniqueCount, 16)
        Self.checkHead(compactor.heads[0], lookups: Self.lookups(of: indices, head: 0, headCount: 1, batch: 2))
    }

    /// Protects: several heads of different sizes (two branches' worth) are
    /// each compacted from their own plane, in the indexer's plane order.
    /// Fails if: a head reads another head's plane or its row count.
    func testSeveralHeadsReadTheirOwnPlanes() throws {
        let rows = [1 << 10, 1 << 8, 1 << 12]
        let batch = 5
        let compactor = try EngramTouchedRows(headRowCounts: rows, batchSize: batch)
        var random = DCMRandom(seed: 9)
        let indices = Self.indices(batch: batch, headCount: rows.count) { head, _ in
            Int32(Int.random(in: 0..<(head == 1 ? 40 : rows[head]), using: &random))
        }
        try compactor.compute(indices: indices)
        for head in 0..<rows.count {
            XCTAssertEqual(compactor.heads[head].slotCount, min(rows[head], batch * 64))
            Self.checkHead(compactor.heads[head], lookups: Self.lookups(of: indices, head: head, headCount: rows.count, batch: batch))
        }
        XCTAssertLessThanOrEqual(compactor.heads[1].uniqueCount, 40)
    }

    /// Protects: a batch of one position works (64 lookups).
    func testABatchOfOnePosition() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [1 << 20], batchSize: 1)
        let indices = Self.indices(batch: 1, headCount: 1) { _, lookup in Int32((lookup * 7919) % (1 << 20)) }
        try compactor.compute(indices: indices)
        XCTAssertEqual(compactor.heads[0].slotCount, 64)
        Self.checkHead(compactor.heads[0], lookups: Self.lookups(of: indices, head: 0, headCount: 1, batch: 1))
    }

    /// Protects: out-of-range and negative indices, and a wrong-length
    /// array, throw named errors instead of writing a wrong row.
    func testBadIndicesAndLengthsThrow() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [64, 32], batchSize: 1)
        var indices = Self.indices(batch: 1, headCount: 2) { head, lookup in Int32(lookup % (head == 0 ? 64 : 32)) }
        indices[64 + 5] = 32
        XCTAssertThrowsError(try compactor.compute(indices: indices)) { error in
            XCTAssertEqual(error as? EngramTouchedRows.CompactionError,
                           .indexOutOfRange(head: 1, lookup: 5, value: 32, rows: 32))
        }
        indices[64 + 5] = -1
        XCTAssertThrowsError(try compactor.compute(indices: indices)) { error in
            XCTAssertEqual(error as? EngramTouchedRows.CompactionError,
                           .indexOutOfRange(head: 1, lookup: 5, value: -1, rows: 32))
        }
        XCTAssertThrowsError(try compactor.compute(indices: Array(indices.dropLast()))) { error in
            XCTAssertEqual(error as? EngramTouchedRows.CompactionError, .wrongIndexCount(expected: 128, got: 127))
        }
        XCTAssertThrowsError(try EngramTouchedRows(headRowCounts: [64], batchSize: 0))
        XCTAssertThrowsError(try EngramTouchedRows(headRowCounts: [], batchSize: 1))
    }

    /// Protects: reusing the scratch across batches leaves nothing behind — a
    /// row of batch k that batch k+1 does not look up is not in its rows —
    /// and repeated calls on one batch give identical arrays.
    /// Fails if: the bitset or the row → slot map is not cleared or rewritten.
    func testScratchReuseLeavesNoStaleRowsAndRepeats() throws {
        let compactor = try EngramTouchedRows(headRowCounts: [1 << 14], batchSize: 4)
        let first = Self.indices(batch: 4, headCount: 1) { _, lookup in Int32(lookup) }
        let second = Self.indices(batch: 4, headCount: 1) { _, lookup in Int32(8000 + lookup % 10) }
        try compactor.compute(indices: first)
        try compactor.compute(indices: second)
        let head = compactor.heads[0]
        XCTAssertEqual(head.uniqueCount, 10)
        XCTAssertFalse(head.uniqueRows.contains { $0 < 8000 })
        Self.checkHead(head, lookups: Self.lookups(of: second, head: 0, headCount: 1, batch: 4))
        let snapshot = (head.uniqueRows, head.slots, head.sources, head.realSlotMask)
        try compactor.compute(indices: second)
        XCTAssertEqual(head.uniqueRows, snapshot.0)
        XCTAssertEqual(head.slots, snapshot.1)
        XCTAssertEqual(head.sources, snapshot.2)
        XCTAssertEqual(head.realSlotMask, snapshot.3)
    }

    /// The experiment's size: batch 4096, 3 heads of 2²⁰ rows, Engram-like
    /// duplicate traffic. Prints ms (plan S4 estimated 1–3 ms); not asserted.
    func testCostAtExperimentSize() throws {
        let batch = 4096, rows = 1 << 20
        let compactor = try EngramTouchedRows(headRowCounts: [rows, rows, rows], batchSize: batch)
        var random = DCMRandom(seed: 3)
        let hot = (0..<20_000).map { _ in Int32(Int.random(in: 0..<rows, using: &random)) }
        let indices = Self.indices(batch: batch, headCount: 3) { _, _ in
            Int.random(in: 0..<10, using: &random) < 7 ? hot[Int.random(in: 0..<hot.count, using: &random)]
                : Int32(Int.random(in: 0..<rows, using: &random))
        }
        try compactor.compute(indices: indices)
        var times: [Double] = []
        for _ in 0..<10 {
            let start = CFAbsoluteTimeGetCurrent()
            try compactor.compute(indices: indices)
            times.append((CFAbsoluteTimeGetCurrent() - start) * 1000)
        }
        times.sort()
        print("[SPARSE-FEASIBILITY] EngramTouchedRows batch 4096 x 3 heads x 2^20: median "
              + String(format: "%.2f", times[times.count / 2]) + " ms, n=\(compactor.heads[0].uniqueCount)")
    }
}
