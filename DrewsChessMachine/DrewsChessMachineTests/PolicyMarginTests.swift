import XCTest
@testable import DrewsChessMachine

/// F2's logit margin (`PolicyMargin`), checked against Float64 arithmetic done
/// here from the raw logits.
final class PolicyMarginTests: XCTestCase {
    private func logit(_ index: Int, _ z: Float) -> PolicyMargin.LegalMoveLogit {
        PolicyMargin.LegalMoveLogit(move: ChessMove(fromRow: 0, fromCol: 0, toRow: 0, toCol: 0, promotion: nil),
                                    policyIndex: index, logit: z)
    }

    /// Protects: one accepted move's margin is its logit minus the strongest other legal logit.
    /// Fails if: the margin is taken from probabilities, or the rival is not the argmax of the rest.
    func testOneAcceptedMoveMarginIsLogitDifference() {
        let result = PolicyMargin.compute(logits: [logit(10, 2.5), logit(20, 3.0), logit(30, 1.0)], accepted: [10], frozen: .ownRival)
        XCTAssertEqual(result.rival, 20)
        XCTAssertEqual(result.margin, 2.5 - 3.0, accuracy: 1e-12)
        XCTAssertEqual(result.frozenMargin, result.margin, accuracy: 0)
    }

    /// Protects: a multi-answer puzzle's margin is logsumexp over its accepted moves.
    /// Fails if: only the best accepted logit (max) is used, or the accepted logits are summed.
    func testMultiAnswerPuzzleUsesLogSumExp() {
        let result = PolicyMargin.compute(logits: [logit(1, 1.0), logit(2, 1.5), logit(3, 0.25)], accepted: [1, 2], frozen: .ownRival)
        let expected = log(exp(1.0) + exp(1.5)) - 0.25
        XCTAssertEqual(result.margin, expected, accuracy: 1e-9)
        XCTAssertEqual(result.rival, 3)
    }

    /// Protects: the margin is exact where the floored NLL is not (accepted probability below 1e-8).
    /// Fails if: the margin is derived from the stored NLL (floored at −log 1e-8 ≈ 18.42 nats).
    func testTinyAcceptedProbabilityGivesTrueMarginNotTheFlooredOne() {
        let result = PolicyMargin.compute(logits: [logit(5, -30), logit(6, 0)], accepted: [5], frozen: .ownRival)
        XCTAssertEqual(result.margin, -30, accuracy: 1e-9)
        // The stored NLL of the same puzzle is floored at −log 1e-8, so it
        // would put the margin near −18.4, not −30.
        XCTAssertEqual(ProbeBookmoveNLL.nats(expectedProb: Float(exp(-30.0))), -log(1e-8), accuracy: 1e-3)
    }

    /// Protects: the rival is found among every legal move, not only the top 5.
    /// Fails if: the rival is chosen from a top-k list that the rival falls outside.
    func testRivalOutsideTheTopFiveIsStillTheRival() {
        // Accepted move first in logit order is impossible here: the five
        // highest are accepted moves; the rival is sixth overall.
        let logits = (0..<5).map { logit($0, Float(10 - $0)) } + [logit(99, 1), logit(100, 0.5)]
        let result = PolicyMargin.compute(logits: logits, accepted: Set(0..<5), frozen: .ownRival)
        XCTAssertEqual(result.rival, 99)
        XCTAssertEqual(result.margin, PolicyMargin.logSumExp((0..<5).map { Double(10 - $0) }) - 1, accuracy: 1e-9)
    }

    /// Protects: no rival (every legal move accepted) and no accepted legal move both give NaN, never 0.
    /// Fails if: an empty side defaults to 0 or to −∞.
    func testEmptyAcceptedOrRivalSetGivesNaN() {
        XCTAssertTrue(PolicyMargin.compute(logits: [logit(1, 1), logit(2, 2)], accepted: [1, 2], frozen: .ownRival).margin.isNaN)
        XCTAssertNil(PolicyMargin.compute(logits: [logit(1, 1), logit(2, 2)], accepted: [1, 2], frozen: .ownRival).rival)
        XCTAssertTrue(PolicyMargin.compute(logits: [logit(1, 1), logit(2, 2)], accepted: [7], frozen: .ownRival).margin.isNaN)
    }

    /// Protects: the frozen margin is taken against the reference pass's rival, even when this pass's own rival differs.
    /// Fails if: the frozen margin uses this pass's rival.
    func testFrozenMarginUsesTheReferenceRival() {
        let result = PolicyMargin.compute(logits: [logit(1, 2), logit(2, 3), logit(3, 1)], accepted: [1], frozen: .rival(3))
        XCTAssertEqual(result.rival, 2)
        XCTAssertEqual(result.margin, -1, accuracy: 1e-12)
        XCTAssertEqual(result.frozenMargin, 1, accuracy: 1e-12)
        XCTAssertFalse(result.frozenRivalRemoved)
    }

    /// Protects: a reference rival that is not legal here is "move removed" with NaN, and a reference with no rival is NaN.
    /// Fails if: a missing rival logit is read as 0 or the flag is not set.
    func testFrozenRivalAbsentIsMoveRemovedAndNoReferenceRivalIsNaN() {
        let removed = PolicyMargin.compute(logits: [logit(1, 2), logit(2, 3)], accepted: [1], frozen: .rival(42))
        XCTAssertTrue(removed.frozenMargin.isNaN)
        XCTAssertTrue(removed.frozenRivalRemoved)
        let none = PolicyMargin.compute(logits: [logit(1, 2), logit(2, 3)], accepted: [1], frozen: .rival(nil))
        XCTAssertTrue(none.frozenMargin.isNaN)
        XCTAssertFalse(none.frozenRivalRemoved)
    }

    /// Protects: a tie for the rival goes to the lowest policy index, so equal logits always name the same rival.
    /// Fails if: ties resolve by input order.
    func testRivalTieGoesToLowestPolicyIndex() {
        let result = PolicyMargin.compute(logits: [logit(1, 0), logit(9, 2), logit(4, 2)], accepted: [1], frozen: .ownRival)
        XCTAssertEqual(result.rival, 4)
    }
}
