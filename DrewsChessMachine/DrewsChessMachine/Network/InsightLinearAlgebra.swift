import Foundation

/// The Float64 algebra phase 7's analyses share (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// A3 concept probes, A4 tuned lens, A8 representation similarity), every
/// quantity computed from F3's Gram matrices (`ActivationGram`): a Gram
/// matrix over one feature layout holds every column sum (its constant
/// column), every cross product and every squared row norm, so ridge fits,
/// fold errors, correlations and debiased CKA need no second pass over the
/// activations.
///
/// Hand-written rather than LAPACK: the systems are at most a few hundred
/// columns, and the app target builds without `ACCELERATE_NEW_LAPACK`, under
/// which every CLAPACK entry point warns.
enum InsightLinearAlgebra {
    enum AlgebraError: Error, LocalizedError, Equatable {
        case shape(String)
        case notPositiveDefinite(String)
        case tooFewRows(String)

        var errorDescription: String? {
            switch self {
            case .shape(let detail): return "linear algebra: \(detail)"
            case .notPositiveDefinite(let detail): return "linear algebra: not positive definite (\(detail))"
            case .tooFewRows(let detail): return "linear algebra: too few rows (\(detail))"
            }
        }
    }

    /// Solves `A X = B` for a symmetric positive definite `A` (`n × n`,
    /// row-major) and `B` (`n × m`, row-major) by Cholesky; returns `X`
    /// (`n × m`, row-major).
    static func solveSymmetricPositiveDefinite(_ a: [Double], n: Int, _ b: [Double], columns m: Int) throws -> [Double] {
        guard n > 0, m > 0, a.count == n * n, b.count == n * m else {
            throw AlgebraError.shape("\(a.count) and \(b.count) values for a \(n)×\(n) system with \(m) right-hand sides")
        }
        // A = L Lᵀ, L lower triangular, row-major in `l`.
        var l = [Double](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = a[i * n + j]
                for k in 0..<j { sum -= l[i * n + k] * l[j * n + k] }
                if i == j {
                    guard sum > 0, sum.isFinite else {
                        throw AlgebraError.notPositiveDefinite("pivot \(i) is \(sum)")
                    }
                    l[i * n + i] = sum.squareRoot()
                } else {
                    l[i * n + j] = sum / l[j * n + j]
                }
            }
        }
        var x = b
        for column in 0..<m {
            // L y = b, then Lᵀ x = y.
            for i in 0..<n {
                var sum = x[i * m + column]
                for k in 0..<i { sum -= l[i * n + k] * x[k * m + column] }
                x[i * m + column] = sum / l[i * n + i]
            }
            for i in stride(from: n - 1, through: 0, by: -1) {
                var sum = x[i * m + column]
                for k in (i + 1)..<n { sum -= l[k * n + i] * x[k * m + column] }
                x[i * m + column] = sum / l[i * n + i]
            }
        }
        return x
    }
}

/// Sums over the rows of one Gram matrix (`ActivationGram`), read by column
/// index: column 0 is the layout's constant column, so entry (0, 0) is the
/// row count and entry (0, i) column i's sum.
struct GramSums: Sendable, Equatable {
    let dimension: Int
    /// `dimension × dimension`, row-major (symmetric).
    let matrix: [Double]

    init(dimension: Int, matrix: [Double]) throws {
        guard dimension > 0, matrix.count == dimension * dimension else {
            throw InsightLinearAlgebra.AlgebraError.shape("\(matrix.count) values for a \(dimension)² Gram matrix")
        }
        self.dimension = dimension
        self.matrix = matrix
    }

    /// The element-wise sum of several folds' matrices (rows of every fold).
    static func combined(_ parts: [GramSums]) throws -> GramSums {
        guard let first = parts.first else { throw InsightLinearAlgebra.AlgebraError.shape("no Gram matrices to combine") }
        var total = first.matrix
        for part in parts.dropFirst() {
            guard part.dimension == first.dimension else {
                throw InsightLinearAlgebra.AlgebraError.shape("Gram matrices of \(first.dimension) and \(part.dimension) columns")
            }
            for index in total.indices { total[index] += part.matrix[index] }
        }
        return try GramSums(dimension: first.dimension, matrix: total)
    }

    var rows: Double { matrix[0] }
    func entry(_ i: Int, _ j: Int) -> Double { matrix[i * dimension + j] }
    func sum(_ i: Int) -> Double { matrix[i] }

    /// Σ (a − ā)(b − b̄) for every a in `rowColumns`, b in `columnColumns`
    /// (`rowColumns.count × columnColumns.count`, row-major): the centered
    /// cross products, not divided by the row count.
    func centered(_ rowColumns: [Int], _ columnColumns: [Int]) -> [Double] {
        let n = rows
        var out = [Double](repeating: 0, count: rowColumns.count * columnColumns.count)
        for (r, i) in rowColumns.enumerated() {
            let si = sum(i)
            for (c, j) in columnColumns.enumerated() {
                out[r * columnColumns.count + c] = entry(i, j) - si * sum(j) / n
            }
        }
        return out
    }
}

/// A ridge regression of targets on features, fitted from a Gram matrix: the
/// intercept unpenalized (features and targets centered), the penalty λ on
/// the weights only.
struct RidgeFit: Sendable, Equatable {
    /// `features × targets`, row-major: column t holds target t's weights.
    let weights: [Double]
    /// One intercept per target.
    let intercepts: [Double]
    let features: Int
    let targets: Int
    let lambda: Double

    /// The relative penalties tried by `select` (λ = α · trace(Sxx) / p,
    /// so the grid scales with the features' own variance).
    static let relativeLambdaGrid: [Double] = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]

    /// Fits every target in `targetColumns` on `featureColumns` from
    /// `gram`'s rows at absolute penalty `lambda` (≥ 0).
    static func fit(_ gram: GramSums, features featureColumns: [Int], targets targetColumns: [Int],
                    lambda: Double) throws -> RidgeFit {
        let p = featureColumns.count, q = targetColumns.count
        guard p > 0, q > 0, lambda >= 0, lambda.isFinite else {
            throw InsightLinearAlgebra.AlgebraError.shape("a ridge fit of \(q) targets on \(p) features at λ \(lambda)")
        }
        let n = gram.rows
        guard n > Double(p + 1) else {
            throw InsightLinearAlgebra.AlgebraError.tooFewRows("\(n) rows for \(p) features")
        }
        var sxx = gram.centered(featureColumns, featureColumns)
        for i in 0..<p { sxx[i * p + i] += lambda }
        let sxy = gram.centered(featureColumns, targetColumns)
        let weights = try InsightLinearAlgebra.solveSymmetricPositiveDefinite(sxx, n: p, sxy, columns: q)
        var intercepts = [Double](repeating: 0, count: q)
        for t in 0..<q {
            var value = gram.sum(targetColumns[t]) / n
            for f in 0..<p { value -= weights[f * q + t] * gram.sum(featureColumns[f]) / n }
            intercepts[t] = value
        }
        return RidgeFit(weights: weights, intercepts: intercepts, features: p, targets: q, lambda: lambda)
    }

    /// trace(Sxx) / p of `gram`'s features: the scale of `relativeLambdaGrid`.
    static func penaltyScale(_ gram: GramSums, features featureColumns: [Int]) -> Double {
        let n = gram.rows
        let total = featureColumns.reduce(0.0) { $0 + gram.entry($1, $1) - gram.sum($1) * gram.sum($1) / n }
        return max(total / Double(featureColumns.count), Double.leastNormalMagnitude)
    }

    /// Σ (y − b − xᵀw)² of target `t` over another fold's rows (`gram`,
    /// same layout), from its raw sums alone.
    func squaredError(target t: Int, on gram: GramSums, features featureColumns: [Int], targetColumn: Int) -> Double {
        let n = gram.rows
        let b = intercepts[t]
        var total = gram.entry(targetColumn, targetColumn) - 2 * b * gram.sum(targetColumn) + n * b * b
        for (f, column) in featureColumns.enumerated() {
            let w = weights[f * targets + t]
            total -= 2 * w * gram.entry(column, targetColumn)
            total += 2 * b * w * gram.sum(column)
        }
        for (f, column) in featureColumns.enumerated() {
            let wf = weights[f * targets + t]
            guard wf != 0 else { continue }
            var inner = 0.0
            for (g, other) in featureColumns.enumerated() { inner += weights[g * targets + t] * gram.entry(column, other) }
            total += wf * inner
        }
        return max(total, 0)
    }

    /// Σ (y − ȳ)² of `targetColumn` over `gram`'s rows.
    static func totalSquares(_ gram: GramSums, targetColumn: Int) -> Double {
        max(gram.entry(targetColumn, targetColumn) - gram.sum(targetColumn) * gram.sum(targetColumn) / gram.rows, 0)
    }

    /// For each target, the grid penalty with the least validation error:
    /// fits on `train` at every `relativeLambdaGrid` value, scores on
    /// `validation`, and returns the fit of each target at its own best λ
    /// (`fits[t]`, one target each) with the validation errors of the grid.
    static func select(train: GramSums, validation: GramSums, features featureColumns: [Int],
                       targets targetColumns: [Int]) throws -> [(fit: RidgeFit, validationErrors: [Double])] {
        let scale = penaltyScale(train, features: featureColumns)
        var errors = [[Double]](repeating: [], count: targetColumns.count)
        var fits: [RidgeFit] = []
        for alpha in relativeLambdaGrid {
            let fit = try fit(train, features: featureColumns, targets: targetColumns, lambda: alpha * scale)
            fits.append(fit)
            for (t, column) in targetColumns.enumerated() {
                errors[t].append(fit.squaredError(target: t, on: validation, features: featureColumns, targetColumn: column))
            }
        }
        return targetColumns.indices.map { t in
            // Ties keep the larger penalty (the simpler model).
            var best = 0
            for (index, error) in errors[t].enumerated() where error <= errors[t][best] { best = index }
            return (fits[best].single(target: t), errors[t])
        }
    }

    /// Target `t`'s weights and intercept as a one-target fit.
    func single(target t: Int) -> RidgeFit {
        RidgeFit(weights: (0..<features).map { weights[$0 * targets + t] }, intercepts: [intercepts[t]],
                 features: features, targets: 1, lambda: lambda)
    }

    /// The fit's score of one row: `b + xᵀw` for target `t`.
    func score(_ x: UnsafeBufferPointer<Double>, target t: Int = 0) -> Double {
        var value = intercepts[t]
        for f in 0..<features { value += weights[f * targets + t] * x[f] }
        return value
    }
}

/// Debiased linear CKA (Song et al. 2012's unbiased HSIC estimator; Nguyen et
/// al. 2021's debiased CKA) of two sites' features over the same rows, from
/// one Gram matrix holding both sites' features and squared row norms
/// (`ActivationFeatureLayout`'s `site` and `norm` blocks): with K = XXᵀ and
/// L = YYᵀ, every term of the estimator is a Gram entry —
/// tr(K̃L̃) = ‖XᵀY‖²_F − Σ‖x‖²‖y‖², 1ᵀK̃1 = ‖Σx‖² − Σ‖x‖²,
/// 1ᵀK̃L̃1 = (Σx)ᵀXᵀY(Σy) − (Σ‖x‖²y)·Σy − (Σ‖y‖²x)·Σx + Σ‖x‖²‖y‖².
enum DebiasedCKA {
    /// One site's columns in a Gram matrix.
    struct SiteColumns: Sendable, Equatable {
        let features: [Int]
        let norm: Int
    }

    /// The unbiased HSIC of the two sites' linear kernels.
    static func hsic(_ gram: GramSums, _ x: SiteColumns, _ y: SiteColumns) throws -> Double {
        let n = gram.rows
        guard n > 3 else { throw InsightLinearAlgebra.AlgebraError.tooFewRows("\(n) rows; debiased CKA needs at least 4") }
        var crossSquared = 0.0
        var sxCrossSy = 0.0
        for i in x.features {
            var rowDotSy = 0.0
            for j in y.features {
                let value = gram.entry(i, j)
                crossSquared += value * value
                rowDotSy += value * gram.sum(j)
            }
            sxCrossSy += gram.sum(i) * rowDotSy
        }
        let normProduct = gram.entry(x.norm, y.norm)
        let sumXNorm = gram.sum(x.norm), sumYNorm = gram.sum(y.norm)
        let sxSquared = x.features.reduce(0.0) { $0 + gram.sum($1) * gram.sum($1) }
        let sySquared = y.features.reduce(0.0) { $0 + gram.sum($1) * gram.sum($1) }
        let xNormDotSy = y.features.reduce(0.0) { $0 + gram.entry(x.norm, $1) * gram.sum($1) }
        let yNormDotSx = x.features.reduce(0.0) { $0 + gram.entry(y.norm, $1) * gram.sum($1) }
        let traceKL = crossSquared - normProduct
        let onesK = sxSquared - sumXNorm
        let onesL = sySquared - sumYNorm
        let onesKL = sxCrossSy - xNormDotSy - yNormDotSx + normProduct
        return (traceKL + onesK * onesL / ((n - 1) * (n - 2)) - 2 / (n - 2) * onesKL) / (n * (n - 3))
    }

    /// CKA = HSIC(K, L) / √(HSIC(K, K) · HSIC(L, L)); nil when either site's
    /// self-similarity is not positive (a constant site).
    static func cka(_ gram: GramSums, _ x: SiteColumns, _ y: SiteColumns) throws -> Double? {
        let xx = try hsic(gram, x, x), yy = try hsic(gram, y, y)
        guard xx > 0, yy > 0 else { return nil }
        return try hsic(gram, x, y) / (xx * yy).squareRoot()
    }
}

/// Pearson correlations between two sites' channels over one Gram matrix's
/// rows, and the matching of channels by them (A8).
enum ChannelCorrelation {
    /// A column's centered sum of squares Σx² − (Σx)²/n at or below this
    /// share of its raw Σx² is taken as 0 (a constant column). The Gram sums
    /// are fp64 accumulations over up to millions of rows, so the
    /// subtraction keeps rounding of order n·ε·Σx² (≈ 3e-10 at 1.3 M rows
    /// in the worst case, far less typically) where the true value is 0; a
    /// column varying by less than 1e-5 of its magnitude (σ/|x| below the
    /// floor's square root) is below what a bf16 or fp32 activation resolves
    /// anyway. Without it a channel constant on the test fold kept a few
    /// rounding units of "variance" and got a finite, meaningless r.
    static let relativeVarianceFloor = 1e-10

    /// Column `column`'s centered sum of squares, 0 at or below the floor.
    static func centeredSumOfSquares(_ gram: GramSums, _ column: Int) -> Double {
        let raw = gram.entry(column, column)
        let centered = raw - gram.sum(column) * gram.sum(column) / gram.rows
        return centered > relativeVarianceFloor * raw ? centered : 0
    }

    /// `a.count × b.count`, row-major; entries with a constant channel are
    /// NaN. Each r is clamped to [−1, 1]: rounding in the centered sums can
    /// push a near-perfect correlation just past ±1.
    static func matrix(_ gram: GramSums, _ a: [Int], _ b: [Int]) -> [Double] {
        let cross = gram.centered(a, b)
        let varianceA = a.map { centeredSumOfSquares(gram, $0) }
        let varianceB = b.map { centeredSumOfSquares(gram, $0) }
        var out = cross
        for i in a.indices {
            for j in b.indices {
                let scale = (varianceA[i] * varianceB[j]).squareRoot()
                out[i * b.count + j] = scale > 0 ? min(1, max(-1, cross[i * b.count + j] / scale)) : .nan
            }
        }
        return out
    }

    /// Each column's standard deviation over the Gram matrix's rows (0 for a
    /// constant column, by the same floor as `matrix`).
    static func standardDeviations(_ gram: GramSums, _ columns: [Int]) -> [Double] {
        columns.map { (centeredSumOfSquares(gram, $0) / gram.rows).squareRoot() }
    }

    /// The channels kept for matching: σ at least `relativeFloor` × the
    /// site's median σ (the plan's 1e-3), and positive.
    static func keptChannels(standardDeviations sigma: [Double], relativeFloor: Double = 1e-3) -> [Int] {
        let sorted = sigma.sorted()
        let median = sorted.isEmpty ? 0 : (sorted.count % 2 == 1 ? sorted[sorted.count / 2]
            : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2)
        return sigma.indices.filter { sigma[$0] > 0 && sigma[$0] >= relativeFloor * median }
    }
}

/// The Hungarian method (Kuhn-Munkres, shortest augmenting path with
/// potentials): an assignment of every row to a distinct column that
/// maximizes the summed score, for `rows ≤ columns`.
enum HungarianAssignment {
    /// `scores` is `rows × columns`, row-major, finite. Returns, for each row,
    /// its column.
    static func maximize(_ scores: [Double], rows n: Int, columns m: Int) throws -> [Int] {
        guard n > 0, n <= m, scores.count == n * m, scores.allSatisfy(\.isFinite) else {
            throw InsightLinearAlgebra.AlgebraError.shape("an assignment of \(n) rows to \(m) columns from \(scores.count) finite scores")
        }
        // Minimizes cost = −score; 1-based arrays as in the classic form.
        let infinity = Double.infinity
        var u = [Double](repeating: 0, count: n + 1)
        var v = [Double](repeating: 0, count: m + 1)
        var assigned = [Int](repeating: 0, count: m + 1)   // column → row (1-based; 0 = free)
        var way = [Int](repeating: 0, count: m + 1)
        for row in 1...n {
            assigned[0] = row
            var column0 = 0
            var minimum = [Double](repeating: infinity, count: m + 1)
            var used = [Bool](repeating: false, count: m + 1)
            repeat {
                used[column0] = true
                let row0 = assigned[column0]
                var delta = infinity
                var column1 = 0
                for column in 1...m where !used[column] {
                    let reduced = -scores[(row0 - 1) * m + (column - 1)] - u[row0] - v[column]
                    if reduced < minimum[column] { minimum[column] = reduced; way[column] = column0 }
                    if minimum[column] < delta { delta = minimum[column]; column1 = column }
                }
                for column in 0...m {
                    if used[column] { u[assigned[column]] += delta; v[column] -= delta } else { minimum[column] -= delta }
                }
                column0 = column1
            } while assigned[column0] != 0
            repeat {
                let column1 = way[column0]
                assigned[column0] = assigned[column1]
                column0 = column1
            } while column0 != 0
        }
        var out = [Int](repeating: -1, count: n)
        for column in 1...m where assigned[column] != 0 { out[assigned[column] - 1] = column - 1 }
        guard !out.contains(-1) else { throw InsightLinearAlgebra.AlgebraError.shape("an unassigned row") }
        return out
    }
}
