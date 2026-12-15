import XCTest
@testable import DrewsChessMachine

/// `ChessRunner.softmax` over buffer pointers must give exactly the earlier
/// `map` / `reduce` form's bits: stored probe records and summaries are
/// compared across builds.
final class ChessRunnerSoftmaxTests: XCTestCase {
    /// Protects: bit-identical probabilities to the original formula.
    /// Fails if: the sum is reordered (pairwise / vectorized) or normalized by multiplying with 1 / sum.
    func testSoftmaxIsBitIdenticalToTheOriginalFormula() throws {
        var random = SplitMix64(seed: 3)
        for _ in 0..<50 {
            let logits = (0..<ChessNetwork.policySize).map { _ in Float(Int(random.next() % 4_000_001) - 2_000_000) / 100_000 }
            let maxLogit = try XCTUnwrap(logits.max())
            var reference = logits.map { expf($0 - maxLogit) }
            let sum = reference.reduce(0, +)
            for i in reference.indices { reference[i] /= sum }
            XCTAssertEqual(ChessRunner.softmax(logits).map(\.bitPattern), reference.map(\.bitPattern))
        }
        XCTAssertEqual(ChessRunner.softmax([]), [])
    }

    /// Protects: the softmax keeps the original formula's output bits on edge vectors (signed zeros, a NaN first or
    /// later, one element), where the loop maximum could differ from `Sequence.max()`.
    /// Fails if: the loop starts from something other than the first element (a leading NaN, which the original keeps
    /// as the maximum, would be skipped) or lets a later NaN replace the maximum. Which of two signed zeros is kept is
    /// not observable here (`expf` maps both to 1).
    func testSoftmaxEdgeVectorsMatchTheOriginalFormula() throws {
        let vectors: [[Float]] = [[0, -0.0, 1, 1], [-0.0, 0, -1], [.nan, 1, 2], [1, .nan, 2], [3]]
        for logits in vectors {
            let maxLogit = try XCTUnwrap(logits.max())
            var reference = logits.map { expf($0 - maxLogit) }
            let sum = reference.reduce(0, +)
            if sum > 0 { for i in reference.indices { reference[i] /= sum } }
            XCTAssertEqual(ChessRunner.softmax(logits).map(\.bitPattern), reference.map(\.bitPattern), "\(logits)")
        }
    }
}
