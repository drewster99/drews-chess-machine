//
//  PolicyCreditReplayBufferTests.swift
//  DrewsChessMachineTests
//
//  The policy credit a position is fed with stays with that position in the
//  replay buffer, and a position fed without one never shows another's.
//

import XCTest
@testable import DrewsChessMachine

final class PolicyCreditReplayBufferTests: XCTestCase {

    private static let positionsPerGame = 5

    private func makeBuffer(capacity: Int) -> ReplayBuffer {
        ReplayBuffer(capacity: capacity, inputEncoding: .basic30, sampler: DCMRandom(seed: 7))
    }

    /// One game whose position `i` has the state hash `firstHash + i` and,
    /// when `withCredits`, the credit `credit(ofHash:)`.
    private func append(gameWithFirstHash firstHash: UInt64, withCredits: Bool, to buffer: ReplayBuffer) throws {
        let n = Self.positionsPerGame
        let boards = [Float](repeating: 0, count: n * buffer.floatsPerBoard)
        let hashes = (0..<n).map { firstHash + UInt64($0) }
        let credits = hashes.map(credit(ofHash:))
        let moves = [Int32](repeating: 3, count: n)
        let plies = (0..<n).map { UInt16($0) }
        let taus = [Float](repeating: 1, count: n)
        let materials = [UInt8](repeating: 32, count: n)
        let outcomes = [Float](repeating: 0, count: n)
        try boards.withUnsafeBufferPointer { b in
        try hashes.withUnsafeBufferPointer { h in
        try credits.withUnsafeBufferPointer { c in
        try moves.withUnsafeBufferPointer { m in
        try plies.withUnsafeBufferPointer { p in
        try taus.withUnsafeBufferPointer { t in
        try materials.withUnsafeBufferPointer { mc in
        try outcomes.withUnsafeBufferPointer { o in
            buffer.append(
                boards: try XCTUnwrap(b.baseAddress), policyIndices: try XCTUnwrap(m.baseAddress),
                plyIndices: try XCTUnwrap(p.baseAddress), samplingTaus: try XCTUnwrap(t.baseAddress),
                stateHashes: try XCTUnwrap(h.baseAddress), materialCounts: try XCTUnwrap(mc.baseAddress),
                gameLength: UInt16(n), workerId: 0, intraWorkerGameIndex: UInt32(firstHash),
                outcomes: try XCTUnwrap(o.baseAddress), policyCredits: withCredits ? c.baseAddress : nil, count: n)
        }}}}}}}}
    }

    private func credit(ofHash hash: UInt64) -> Float { Float(hash) / 1024 - 0.5 }

    /// `(state hash, credit)` of 40 batches as large as the buffer allows;
    /// the credit is nil when the draws did not ask for credits.
    private func draw(_ buffer: ReplayBuffer, askingForCredits: Bool = true) -> [(hash: UInt64, credit: Float?)] {
        (0..<40).flatMap { _ in drawBatch(buffer, askingForCredits: askingForCredits) }
    }

    private func drawBatch(_ buffer: ReplayBuffer, askingForCredits: Bool) -> [(hash: UInt64, credit: Float?)] {
        let n = buffer.count
        var boards = [Float](repeating: 0, count: n * BoardEncoder.tensorLength(for: .basic30))
        var moves = [Int32](repeating: 0, count: n)
        var outcomes = [Float](repeating: 0, count: n)
        var hashes = [UInt64](repeating: 0, count: n)
        var credits = [Float](repeating: 99, count: n)
        let filled = boards.withUnsafeMutableBufferPointer { b in
            moves.withUnsafeMutableBufferPointer { m in
                outcomes.withUnsafeMutableBufferPointer { o in
                    hashes.withUnsafeMutableBufferPointer { h in
                        credits.withUnsafeMutableBufferPointer { c -> Bool in
                            guard let bb = b.baseAddress, let mb = m.baseAddress, let ob = o.baseAddress else { return false }
                            return buffer.sample(count: n, intoBoards: bb, moves: mb, zs: ob, hashes: h.baseAddress,
                                                 policyCredits: askingForCredits ? c.baseAddress : nil)
                        }
                    }
                }
            }
        }
        XCTAssertTrue(filled, "the buffer holds positions to sample")
        return zip(hashes, credits).map { ($0, askingForCredits ? $1 : nil) }
    }

    /// Protects: a sampled position's credit is the one it was fed with, for
    /// games appended before and after the ring wraps, and split by the wrap.
    /// Fails if: credits are written at another slot than their position, or
    /// the wrapped part of an append reads the wrong source offset.
    func testCreditsFollowTheirPositionsAcrossTheRingWrap() throws {
        let buffer = makeBuffer(capacity: 12)
        for game in 0..<4 { try append(gameWithFirstHash: UInt64(100 * (game + 1)), withCredits: true, to: buffer) }
        let drawn = draw(buffer)
        XCTAssertEqual(Set(drawn.map(\.hash)).count, 12, "the draws reach every one of the 12 slots")
        for position in drawn { XCTAssertEqual(position.credit, credit(ofHash: position.hash), "hash \(position.hash)") }
    }

    /// Protects: a position fed without a credit says so (NaN, which the
    /// trainer refuses), even in a slot that held another position's credit.
    /// Fails if: an append without credits leaves the slot's old credit.
    func testAPositionFedWithoutACreditNeverShowsTheSlotsOldOne() throws {
        let buffer = makeBuffer(capacity: 10)
        try append(gameWithFirstHash: 100, withCredits: true, to: buffer)
        try append(gameWithFirstHash: 200, withCredits: true, to: buffer)
        try append(gameWithFirstHash: 300, withCredits: false, to: buffer)
        let drawn = draw(buffer)
        XCTAssertEqual(Set(drawn.map(\.hash)).count, 10)
        for position in drawn {
            let drawnCredit = try XCTUnwrap(position.credit)
            if position.hash >= 300 {
                XCTAssertTrue(drawnCredit.isNaN, "hash \(position.hash): \(drawnCredit)")
            } else {
                XCTAssertEqual(drawnCredit, credit(ofHash: position.hash))
            }
        }
    }

    /// Protects: a restored buffer has no credits (the file carries none).
    /// Fails if: `restore` leaves the credits this ring held before it, which
    /// belong to other positions.
    func testARestoredBufferHasNoCredits() throws {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("dcm-credit-buffer-\(UUID().uuidString).bin")
        defer {
            do { try FileManager.default.removeItem(at: file) } catch { XCTFail("cleanup: \(error)") }
        }
        let saved = makeBuffer(capacity: 10)
        try append(gameWithFirstHash: 100, withCredits: true, to: saved)
        _ = try saved.write(to: file)

        let restored = makeBuffer(capacity: 10)
        try append(gameWithFirstHash: 500, withCredits: true, to: restored)
        try restored.restore(from: file)
        for position in draw(restored) {
            XCTAssertTrue((100..<105).contains(position.hash), "\(position.hash)")
            XCTAssertTrue(try XCTUnwrap(position.credit).isNaN)
        }
    }

    /// Protects: asking for credits changes no draw, so every credit mode
    /// trains on the same batches from the same seed.
    /// Fails if: the credit read consumes or skips a random draw.
    func testAskingForCreditsChangesNoDraw() throws {
        var draws: [[UInt64]] = []
        for asking in [true, false] {
            let buffer = makeBuffer(capacity: 12)
            for game in 0..<3 { try append(gameWithFirstHash: UInt64(100 * (game + 1)), withCredits: true, to: buffer) }
            draws.append((0..<3).flatMap { _ in draw(buffer, askingForCredits: asking).map(\.hash) })
        }
        XCTAssertEqual(draws[0], draws[1])
    }
}
