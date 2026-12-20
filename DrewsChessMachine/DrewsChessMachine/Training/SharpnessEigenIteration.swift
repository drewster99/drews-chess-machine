import Foundation

/// The eigenvalue iteration of `--sharpness` (`SharpnessCLI`): power iteration
/// on an operator given as a closure (the CLI's finite-difference
/// Hessian-vector product; a known matrix in `SharpnessEigenIterationTests`),
/// with the convergence rule, the diagnosis of a run that did not converge,
/// a Rayleigh–Ritz pair from the last two iterates, and an optional shift.
/// Pure — no GPU, no files.
///
/// Why it is more than "repeat v ← Jv/‖Jv‖ until λ settles" (the rule the CLI
/// used before, insight completion C3 16c):
///
/// - **λ settling is not convergence.** Power iteration converges to the
///   eigenvector of largest |λ|. When the top positive and the most negative
///   eigenvalue have about the same magnitude (+a and −b, b ≈ a), the iterate
///   never settles: it alternates between v₊ + v₋ and v₊ − v₋, while the
///   Rayleigh quotient of a symmetric operator stays at
///   (c₊²a − c₋²b)/(c₊² + c₋²) — a constant that is neither eigenvalue. The old
///   rule (two consecutive λ within tolerance) reported that constant as a
///   converged `lambda_max`. Convergence now also needs the eigen-residual
///   ‖Jv − λv‖/‖Jv‖ within `residualTolerance`: zero for an eigenvector, large
///   for a mixture.
/// - **Why it did not converge is recorded** (`Outcome`), because the causes
///   call for different remedies: an oscillation (a 2-cycle of the iterate, or
///   λ alternating up and down) means two eigenvalues of comparable magnitude
///   or an operator that is not linear over the finite-difference step;
///   creep (λ moving the same way every step) means a slow eigengap and more
///   iterations; anything else is irregular.
/// - **Rayleigh–Ritz on span{vₖ₋₁, vₖ}.** The last two iterates and their
///   products (already computed: no extra operator evaluation) give the 2×2
///   projection of J. In the ±a case that span holds both dominant
///   eigenvectors, so its Ritz values are −b and +a exactly; when one
///   eigenvalue dominates, the upper (or lower) Ritz value refines the
///   Rayleigh quotient. The projection is symmetrized, since the CLI's J is
///   symmetric only up to the value-baseline term and finite-difference error.
/// - **Shift.** Power iteration on J + σI with σ ≥ −λmin has λmax + σ as its
///   dominant eigenvalue, so it converges to the top *algebraic* eigenvalue
///   (the curvature that bounds stable training), not the largest magnitude.
///   σ = the largest ‖Jv‖ a plain run measured, a lower bound on the spectral
///   radius that equals it at convergence. Every reported quantity (λ,
///   residual, product norm) is of the unshifted J.
enum SharpnessEigenIteration {

    /// Why an iteration ended where it did (`iteration_outcome`).
    enum Outcome: String, Equatable, Sendable {
        /// Two consecutive λ agree and the eigen-residual is within tolerance.
        case converged
        /// The iterate 2-cycles, or λ alternated up and down over the whole
        /// diagnosis window: two eigenvalues of comparable magnitude, or a
        /// finite-difference operator that is not linear over its step.
        case oscillating
        /// λ settled but the vector did not (eigen-residual above tolerance)
        /// and no 2-cycle was seen.
        case rayleighSettledVectorUnsettled = "rayleigh_settled_vector_unsettled"
        /// λ moved the same way at every step of the diagnosis window.
        case creeping
        /// None of the above.
        case irregular
        /// Fewer iterations than the diagnosis window needs, without converging.
        case tooFewIterationsToClassify = "too_few_iterations_to_classify"
    }

    /// The last λ steps the oscillation and creep diagnoses read: six steps
    /// (seven estimates) span three full periods of a 2-cycle, enough that a
    /// transient overshoot is not mistaken for one.
    static let diagnosisWindowSteps = 6
    /// |cos| between iterates above which two unit vectors count as the same
    /// direction (up to sign) for the 2-cycle test: about 8° apart.
    static let sameDirectionCosine = 0.99
    /// The smallest ‖vₖ − (vₖ₋₁·vₖ)vₖ₋₁‖ for which span{vₖ₋₁, vₖ} is treated as
    /// two-dimensional. Below it the iterates are nearly parallel and the
    /// second basis vector would be mostly rounding (vectors are `Float`).
    static let minimumSubspaceSeparation = 1e-3

    struct Settings: Equatable {
        /// At least 1.
        let maximumIterations: Int
        /// Two consecutive λ within this fraction of the newer one's magnitude.
        let relativeTolerance: Double
        /// The largest eigen-residual ‖Jv − λv‖/‖Jv‖ that counts as converged.
        let residualTolerance: Double
        /// σ: the iteration multiplies by J + σI. 0 is plain power iteration.
        let shift: Double
    }

    /// The Rayleigh–Ritz values of J on a two-dimensional subspace.
    struct RitzPair: Equatable {
        let lower: Double
        let upper: Double
    }

    struct Result {
        /// The Rayleigh quotient vᵀJv of the final iterate (of J, unshifted).
        let lambda: Double
        /// λ at every iteration.
        let sequence: [Double]
        /// ‖Jv − λv‖/‖Jv‖ at every iteration.
        let residualSequence: [Double]
        /// ‖Jv‖ at every iteration (v is a unit vector).
        let productNormSequence: [Double]
        /// The largest entry of `productNormSequence`: the shift a later
        /// top-algebraic run uses.
        let largestProductNorm: Double
        /// The old stopping rule's verdict: the last two λ agree to tolerance.
        let rayleighAgreed: Bool
        /// `rayleighAgreed` and the final residual within tolerance.
        let converged: Bool
        let outcome: Outcome
        /// From span{vₖ₋₁, vₖ}; nil after a single iteration or when the two
        /// iterates are nearly parallel (`minimumSubspaceSeparation`).
        let ritzPair: RitzPair?
        /// The final iterate and J applied to it (unshifted).
        let finalVector: [[Float]]
        let finalProduct: [[Float]]
    }

    enum IterationError: LocalizedError, Equatable {
        case noIterations
        case nonFiniteRayleighQuotient(iteration: Int)
        case nonFiniteShift(Double)

        var errorDescription: String? {
            switch self {
            case .noIterations:
                return "the eigenvalue iteration needs at least one iteration"
            case .nonFiniteRayleighQuotient(let iteration):
                return "the Rayleigh quotient at iteration \(iteration) is not finite"
            case .nonFiniteShift(let shift):
                return "the iteration's shift \(shift) is not finite"
            }
        }
    }

    /// Power iteration from `start` (normalized here) on `apply` (J), shifted
    /// by `settings.shift`. `onIteration` sees each iteration's number and λ
    /// (progress logging).
    static func run(start: [[Float]], settings: Settings,
                    apply: ([[Float]]) throws -> [[Float]],
                    onIteration: (_ iteration: Int, _ lambda: Double) -> Void) throws -> Result {
        guard settings.maximumIterations >= 1 else { throw IterationError.noIterations }
        guard settings.shift.isFinite else { throw IterationError.nonFiniteShift(settings.shift) }
        var vector = try SharpnessVectorMath.normalized(start).unit
        var product: [[Float]] = []
        // The two iterates before `vector`, newest first, with the previous
        // one's product (the Ritz pair needs it).
        var previous: (vector: [[Float]], product: [[Float]])?
        var twoBack: [[Float]]?
        var sequence: [Double] = []
        var residuals: [Double] = []
        var productNorms: [Double] = []
        var rayleighAgreed = false
        var converged = false
        var ritzPair: RitzPair?
        for iteration in 1...settings.maximumIterations {
            if iteration > 1 {
                // Advance only when another product follows, so `vector` is
                // always the iterate `product` belongs to.
                let shiftedProduct = settings.shift == 0
                    ? product : try SharpnessVectorMath.adding(vector, scaledBy: settings.shift, to: product)
                twoBack = previous?.vector
                previous = (vector, product)
                vector = try SharpnessVectorMath.normalized(shiftedProduct).unit
            }
            product = try apply(vector)
            let lambda = try SharpnessVectorMath.rayleighQuotient(vector: vector, product: product)
            guard lambda.isFinite else { throw IterationError.nonFiniteRayleighQuotient(iteration: iteration) }
            let productNorm = SharpnessVectorMath.norm(product)
            sequence.append(lambda)
            productNorms.append(productNorm)
            residuals.append(try relativeResidual(vector: vector, product: product, lambda: lambda, productNorm: productNorm))
            if let previous {
                ritzPair = try self.ritzPair(first: previous.vector, firstProduct: previous.product,
                                             second: vector, secondProduct: product)
            }
            onIteration(iteration, lambda)
            if let before = sequence.dropLast().last {
                rayleighAgreed = SharpnessVectorMath.hasConverged(previous: before, current: lambda,
                                                                  relativeTolerance: settings.relativeTolerance)
            }
            // An exact eigenpair (zero residual: a flat direction, J v = 0,
            // or a start already on an eigenvector) is final at once; going
            // on would normalize a zero shifted product.
            if let residual = residuals.last, residual == 0 {
                rayleighAgreed = true
                converged = true
                break
            }
            if let residual = residuals.last, rayleighAgreed, residual <= settings.residualTolerance {
                converged = true
                break
            }
        }
        let cosineToPrevious = try previous.map { try abs(SharpnessVectorMath.dot(vector, $0.vector)) }
        let cosineToTwoBack = try twoBack.map { try abs(SharpnessVectorMath.dot(vector, $0)) }
        guard let lambda = sequence.last, let largestProductNorm = productNorms.max() else {
            throw IterationError.noIterations
        }
        return Result(
            lambda: lambda, sequence: sequence, residualSequence: residuals, productNormSequence: productNorms,
            largestProductNorm: largestProductNorm, rayleighAgreed: rayleighAgreed, converged: converged,
            outcome: outcome(converged: converged, rayleighAgreed: rayleighAgreed, sequence: sequence,
                             cosineToPrevious: cosineToPrevious, cosineToTwoBack: cosineToTwoBack,
                             relativeTolerance: settings.relativeTolerance),
            ritzPair: ritzPair, finalVector: vector, finalProduct: product)
    }

    /// ‖Jv − λv‖/‖Jv‖ for a unit v. Jv = 0 makes v an exact eigenvector
    /// (λ = 0), so its residual is exactly 0.
    static func relativeResidual(vector: [[Float]], product: [[Float]], lambda: Double,
                                 productNorm: Double) throws -> Double {
        guard productNorm > 0 else { return 0 }
        let residual = try SharpnessVectorMath.adding(vector, scaledBy: -lambda, to: product)
        return SharpnessVectorMath.norm(residual) / productNorm
    }

    /// The Ritz values of J on span{first, second} (unit vectors, with their
    /// products), from the symmetrized 2×2 projection on an orthonormal basis
    /// q₁ = first, q₂ ∝ second − (q₁·second)q₁. nil when the two are nearly
    /// parallel (`minimumSubspaceSeparation`).
    static func ritzPair(first: [[Float]], firstProduct: [[Float]],
                         second: [[Float]], secondProduct: [[Float]]) throws -> RitzPair? {
        let overlap = try SharpnessVectorMath.dot(first, second)
        let separationSquared = try SharpnessVectorMath.dot(second, second) - overlap * overlap
        guard separationSquared > minimumSubspaceSeparation * minimumSubspaceSeparation else { return nil }
        let separation = separationSquared.squareRoot()
        // With q₂ = (second − overlap·first)/separation, Jq₂ follows by
        // linearity from the two products already in hand.
        let firstFirst = try SharpnessVectorMath.dot(first, firstProduct)
        let firstSecond = try SharpnessVectorMath.dot(first, secondProduct)
        let secondFirst = try SharpnessVectorMath.dot(second, firstProduct)
        let secondSecond = try SharpnessVectorMath.dot(second, secondProduct)
        let t11 = firstFirst
        let t12 = (firstSecond - overlap * firstFirst) / separation
        let t21 = (secondFirst - overlap * firstFirst) / separation
        let t22 = (secondSecond - overlap * firstSecond - overlap * secondFirst + overlap * overlap * firstFirst)
            / separationSquared
        let offDiagonal = (t12 + t21) / 2
        let centre = (t11 + t22) / 2
        let radius = (((t11 - t22) / 2) * ((t11 - t22) / 2) + offDiagonal * offDiagonal).squareRoot()
        return RitzPair(lower: centre - radius, upper: centre + radius)
    }

    /// The diagnosis of a finished iteration (see `Outcome`). Order matters:
    /// a 2-cycle is named before "λ settled", because in the symmetric ±a
    /// case λ settles exactly while the iterate alternates.
    static func outcome(converged: Bool, rayleighAgreed: Bool, sequence: [Double],
                        cosineToPrevious: Double?, cosineToTwoBack: Double?, relativeTolerance: Double) -> Outcome {
        if converged { return .converged }
        if let cosineToPrevious, let cosineToTwoBack,
           cosineToTwoBack >= sameDirectionCosine, cosineToPrevious < sameDirectionCosine {
            return .oscillating
        }
        let window = sequence.suffix(diagnosisWindowSteps + 1)
        let steps = zip(window.dropFirst(), window).map { $0 - $1 }
        let enoughSteps = steps.count == diagnosisWindowSteps
        if enoughSteps, let last = sequence.last {
            // A step smaller than the tolerance is noise, not a direction.
            let noise = relativeTolerance * abs(last)
            let alternating = zip(steps.dropFirst(), steps).allSatisfy { $0 * $1 < 0 }
                && steps.allSatisfy { abs($0) > noise }
            if alternating { return .oscillating }
        }
        if rayleighAgreed { return .rayleighSettledVectorUnsettled }
        guard enoughSteps else { return .tooFewIterationsToClassify }
        if steps.allSatisfy({ $0 > 0 }) || steps.allSatisfy({ $0 < 0 }) { return .creeping }
        return .irregular
    }
}
