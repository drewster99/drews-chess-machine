//
//  SharpnessEigenIterationTests.swift
//  DrewsChessMachineTests
//
//  The `--sharpness` eigenvalue iteration (`SharpnessEigenIteration`) on known
//  symmetric matrices: the convergence rule that needs the eigen-residual as
//  well as a settled Rayleigh quotient, the diagnosis of a run that did not
//  converge (oscillating / creeping / irregular), the Rayleigh–Ritz pair from
//  the last two iterates, and the shifted iteration that finds the top
//  algebraic eigenvalue. Pure: no Metal, no files.
//

import Foundation
import XCTest
@testable import DrewsChessMachine

final class SharpnessEigenIterationTests: XCTestCase {

    /// Q·diag(eigenvalues)·Qᵀ for a fixed 3×3 rotation Q (two Givens
    /// rotations), so no eigenvector is a coordinate axis; with Q's columns.
    private func rotatedMatrix(eigenvalues: [Double]) -> (matrix: [[Double]], eigenvectors: [[Double]]) {
        let (c1, s1) = (cos(0.7), sin(0.7))
        let (c2, s2) = (cos(0.4), sin(0.4))
        let first: [[Double]] = [[c1, -s1, 0], [s1, c1, 0], [0, 0, 1]]
        let second: [[Double]] = [[1, 0, 0], [0, c2, -s2], [0, s2, c2]]
        let rotation = (0..<3).map { row in
            (0..<3).map { column in (0..<3).reduce(0) { $0 + first[row][$1] * second[$1][column] } }
        }
        let matrix = (0..<3).map { row in
            (0..<3).map { column in
                (0..<3).reduce(0) { $0 + rotation[row][$1] * eigenvalues[$1] * rotation[column][$1] }
            }
        }
        let eigenvectors = (0..<3).map { column in (0..<3).map { rotation[$0][column] } }
        return (matrix, eigenvectors)
    }

    /// The matrix as the iteration's operator, on a one-tensor vector.
    private func operatorOf(_ matrix: [[Double]]) -> ([[Float]]) -> [[Float]] {
        { vector in
            let flat = vector[0].map(Double.init)
            return [matrix.map { row in Float(zip(row, flat).reduce(0) { $0 + $1.0 * $1.1 }) }]
        }
    }

    /// Σ cᵢ·eigenvectorᵢ as a one-tensor vector.
    private func combination(_ coefficients: [Double], of eigenvectors: [[Double]]) -> [[Float]] {
        [(0..<3).map { element in Float(zip(coefficients, eigenvectors).reduce(0) { $0 + $1.0 * $1.1[element] }) }]
    }

    private func settings(iterations: Int, tolerance: Double, residual: Double,
                          shift: Double) -> SharpnessEigenIteration.Settings {
        SharpnessEigenIteration.Settings(maximumIterations: iterations, relativeTolerance: tolerance,
                                         residualTolerance: residual, shift: shift)
    }

    // MARK: - Regression: ±a (insight completion C3 16c)

    /// Protects: with eigenvalues +2 and −2 dominant, power iteration's
    /// Rayleigh quotient settles at (c₊²·2 − c₋²·2)/(c₊² + c₋²) ≈ 0.876 —
    /// neither eigenvalue — while the iterate 2-cycles. The iteration must not
    /// call that converged; it must name the 2-cycle and give ±2 as the Ritz
    /// pair of the last two iterates.
    /// Fails if: convergence is decided by consecutive Rayleigh quotients
    /// alone — the rule `SharpnessCLI.powerIterate` used before this fix
    /// (`hasConverged(previous:current:)` then `converged = true; break`),
    /// which stopped at iteration 4 and reported `lambda_max` 0.876 with
    /// `converged: true`. `rayleighAgreed` below is that old verdict.
    func testEqualAndOppositeEigenvaluesAreNotReportedAsConverged() throws {
        let (matrix, eigenvectors) = rotatedMatrix(eigenvalues: [2, -2, 0.5])
        let result = try SharpnessEigenIteration.run(
            start: combination([0.8, 0.5, 0.3], of: eigenvectors),
            settings: settings(iterations: 30, tolerance: 1e-3, residual: 0.1, shift: 0),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertTrue(result.rayleighAgreed, "the old rule's verdict: λ settled")
        XCTAssertEqual(result.lambda, 0.39 * 2 / 0.89, accuracy: 1e-4, "the Rayleigh quotient is the mixture")
        XCTAssertFalse(result.converged)
        XCTAssertEqual(result.outcome, .oscillating)
        XCTAssertEqual(result.sequence.count, 30, "a non-converged run uses its whole budget")
        XCTAssertGreaterThan(try XCTUnwrap(result.residualSequence.last), 0.5)
        let ritz = try XCTUnwrap(result.ritzPair)
        XCTAssertEqual(ritz.upper, 2, accuracy: 1e-4)
        XCTAssertEqual(ritz.lower, -2, accuracy: 1e-4)
    }

    /// Protects: the shifted iteration (shift = the plain run's largest ‖Jv‖)
    /// finds +2, the top algebraic eigenvalue, where the plain one oscillates.
    /// Fails if: the shift is not applied to the multiplied vector, or λ is
    /// reported for J + σI instead of J.
    func testShiftedIterationResolvesEqualAndOppositeEigenvalues() throws {
        let (matrix, eigenvectors) = rotatedMatrix(eigenvalues: [2, -2, 0.5])
        let start = combination([0.8, 0.5, 0.3], of: eigenvectors)
        let plain = try SharpnessEigenIteration.run(
            start: start, settings: settings(iterations: 30, tolerance: 1e-3, residual: 0.1, shift: 0),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertEqual(plain.largestProductNorm, 2, accuracy: 1e-4)
        let shifted = try SharpnessEigenIteration.run(
            start: start, settings: settings(iterations: 200, tolerance: 1e-6, residual: 1e-3, shift: plain.largestProductNorm),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertTrue(shifted.converged)
        XCTAssertEqual(shifted.outcome, .converged)
        XCTAssertEqual(shifted.lambda, 2, accuracy: 1e-4)
    }

    // MARK: - Dominant negative eigenvalue

    /// Protects: plain power iteration converges (residual included) to the
    /// largest-magnitude eigenvalue −5, and the shifted run converges to the
    /// top algebraic eigenvalue +3 — the two answers the CLI records as
    /// `lambda_max` and `top_algebraic.lambda`.
    /// Fails if: the residual test rejects a genuine eigenpair, or the shift
    /// is too small to make λmax + σ dominant.
    func testShiftFindsTheTopAlgebraicEigenvalueBelowADominantNegativeOne() throws {
        let (matrix, _) = rotatedMatrix(eigenvalues: [-5, 3, 1])
        let start: [[Float]] = [[0.3, 0.5, 0.7]]
        let plain = try SharpnessEigenIteration.run(
            start: start, settings: settings(iterations: 200, tolerance: 1e-6, residual: 1e-3, shift: 0),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertTrue(plain.converged)
        XCTAssertEqual(plain.lambda, -5, accuracy: 1e-4)
        XCTAssertLessThanOrEqual(try XCTUnwrap(plain.residualSequence.last), 1e-3)
        let shifted = try SharpnessEigenIteration.run(
            start: start, settings: settings(iterations: 300, tolerance: 1e-6, residual: 1e-3, shift: plain.largestProductNorm),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertTrue(shifted.converged)
        XCTAssertEqual(shifted.lambda, 3, accuracy: 1e-3)
    }

    /// Protects: a start that is already an eigenvector converges at the
    /// second iteration with residual 0, and the Ritz pair is absent because
    /// the two iterates are parallel (no second direction to project on).
    /// Fails if: a near-zero second basis vector is normalized anyway
    /// (rounding passed off as a Ritz value), or the first iteration is
    /// called converged with nothing to compare against.
    func testEigenvectorStartConvergesWithoutARitzPair() throws {
        let (matrix, eigenvectors) = rotatedMatrix(eigenvalues: [4, 1, -1])
        let result = try SharpnessEigenIteration.run(
            start: combination([1, 0, 0], of: eigenvectors),
            settings: settings(iterations: 10, tolerance: 1e-4, residual: 1e-3, shift: 0),
            apply: operatorOf(matrix), onIteration: { _, _ in })
        XCTAssertTrue(result.converged)
        XCTAssertEqual(result.sequence.count, 2)
        XCTAssertEqual(result.lambda, 4, accuracy: 1e-5)
        XCTAssertNil(result.ritzPair)
    }

    /// Protects: an exact eigenpair at the first iteration is final: a flat
    /// operator (J v = 0) and, shifted, J = −1 with shift 1 (shifted product
    /// zero) both converge instead of normalizing a zero vector.
    /// Fails if: the iteration needs a second quotient before it may stop.
    func testAnExactEigenpairAtTheFirstIterationConverges() throws {
        let flat = try SharpnessEigenIteration.run(
            start: [[1, 2]], settings: settings(iterations: 10, tolerance: 1e-3, residual: 0.1, shift: 0),
            apply: { vector in vector.map { $0.map { _ in Float(0) } } }, onIteration: { _, _ in })
        XCTAssertTrue(flat.converged)
        XCTAssertEqual(flat.lambda, 0)
        XCTAssertEqual(flat.sequence.count, 1)
        let negative = try SharpnessEigenIteration.run(
            start: [[1]], settings: settings(iterations: 10, tolerance: 1e-3, residual: 0.1, shift: 1),
            apply: { vector in vector.map { $0.map { -$0 } } }, onIteration: { _, _ in })
        XCTAssertTrue(negative.converged)
        XCTAssertEqual(negative.lambda, -1)
    }

    /// Protects: every iteration is reported to `onIteration` in order, and
    /// zero iterations or a non-finite shift are refused.
    /// Fails if: progress skips iterations, or a bad setting runs silently.
    func testProgressAndRefusals() throws {
        let (matrix, _) = rotatedMatrix(eigenvalues: [3, 1, -1])
        var seen: [Int] = []
        let result = try SharpnessEigenIteration.run(
            start: [[1, 1, 1]], settings: settings(iterations: 5, tolerance: 1e-12, residual: 1e-12, shift: 0),
            apply: operatorOf(matrix), onIteration: { iteration, _ in seen.append(iteration) })
        XCTAssertEqual(seen, [1, 2, 3, 4, 5])
        XCTAssertEqual(result.outcome, .tooFewIterationsToClassify)
        XCTAssertThrowsError(try SharpnessEigenIteration.run(
            start: [[1, 1, 1]], settings: settings(iterations: 0, tolerance: 1e-3, residual: 0.1, shift: 0),
            apply: operatorOf(matrix), onIteration: { _, _ in }))
        XCTAssertThrowsError(try SharpnessEigenIteration.run(
            start: [[1, 1, 1]], settings: settings(iterations: 3, tolerance: 1e-3, residual: 0.1, shift: .infinity),
            apply: operatorOf(matrix), onIteration: { _, _ in }))
    }

    // MARK: - Diagnosis

    /// Protects: the four non-converged diagnoses on λ sequences shaped like
    /// the recorded runs — file-every-block's alternation (…12.3, 18.8, 12.2,
    /// 18.9…), R-mxrv 200,000's monotone creep, a settled λ with an unsettled
    /// vector, and anything else.
    /// Fails if: the window is read from the wrong end, tiny noise steps count
    /// as alternation, or "λ settled" is named before a 2-cycle.
    func testOutcomeDiagnosis() {
        func diagnose(_ sequence: [Double], agreed: Bool = false,
                      cosines: (previous: Double, twoBack: Double)? = nil) -> SharpnessEigenIteration.Outcome {
            SharpnessEigenIteration.outcome(converged: false, rayleighAgreed: agreed, sequence: sequence,
                                            cosineToPrevious: cosines?.previous, cosineToTwoBack: cosines?.twoBack,
                                            relativeTolerance: 1e-3)
        }
        XCTAssertEqual(diagnose([20, 13.7, 20.3, 12.7, 18.8, 11.8, 18.3, 12.3, 18.8]), .oscillating)
        XCTAssertEqual(diagnose([22.8, 23.0, 23.2, 23.4, 23.6, 23.8, 23.9, 24.1]), .creeping)
        XCTAssertEqual(diagnose([5, 5, 5, 5, 5, 5, 5, 5], agreed: true, cosines: (0.44, 1.0)), .oscillating)
        XCTAssertEqual(diagnose([5, 5, 5, 5, 5, 5, 5, 5], agreed: true, cosines: (0.95, 0.96)),
                       .rayleighSettledVectorUnsettled)
        XCTAssertEqual(diagnose([10, 12, 11, 13, 13.5, 12, 14, 15]), .irregular)
        // Alternating, but every step below the tolerance: noise, not a cycle.
        XCTAssertEqual(diagnose([10, 10.000_1, 10, 10.000_1, 10, 10.000_1, 10, 10.000_1]), .irregular)
        XCTAssertEqual(diagnose([1, 2, 3]), .tooFewIterationsToClassify)
        XCTAssertEqual(SharpnessEigenIteration.outcome(converged: true, rayleighAgreed: true, sequence: [1, 1],
                                                       cosineToPrevious: 1, cosineToTwoBack: nil, relativeTolerance: 1e-3),
                       .converged)
    }
}
