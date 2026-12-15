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

    /// Protects: the loop maximum equals `Sequence.max()`'s on the cases where they could differ (signed zeros, a
    /// NaN first or later), so the softmax keeps its bits there too.
    /// Fails if: the loop keeps the last of equal maxima, compares with `>`, or starts from something other than the
    /// first element.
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
