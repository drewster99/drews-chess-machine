import Foundation

/// One Engram branch's statistics from one training step
/// (`TrainStepTiming.engramBranchStatistics`), computed in the training
/// graph from the step's own forward and read back on diagnostics steps.
/// The trainer's `EngramTelemetryLog` averages them over each step-line
/// window for the `[ENGRAM] step` line and the `engram_memory_ignored` /
/// `engram_memory_dominant` health rules.
struct EngramBranchStepStatistics: Sendable, Equatable {
    /// Gate values below this count as "closed" in `gateFractionBelow`.
    static let gateClosedBelow: Float = 0.05
    /// Gate values above this count as "open" in `gateFractionAbove`.
    static let gateOpenAbove: Float = 0.95

    /// The branch's configured name (`EngramBranch.name`).
    let branch: String
    /// Batch mean of the gate α over positions and squares; exactly 1 for
    /// gate `none`, where α is 1 by definition.
    let gateMean: Double
    /// Standard deviation of α over positions and squares, from the batch
    /// means of α and α² (0 for gate `none`).
    let gateStandardDeviation: Double
    /// Fraction of (position, square) gates below `gateClosedBelow`.
    let gateFractionBelow: Double
    /// Fraction of (position, square) gates above `gateOpenAbove` (1 for
    /// gate `none`).
    let gateFractionAbove: Double
    /// Mean over positions and squares of ‖α·v‖ / (‖h‖ + ε), the norms over
    /// the trunk's C channels at each square
    /// (`ChessTrainer.engramContributionRatioEpsilon`): how loud the memory
    /// is relative to the trunk it is added to. 0 while the value projection
    /// is zero (a fresh branch).
    let contributionRatioMean: Double

    /// Numbers per branch in the training graph's statistics tensor
    /// (`ChessTrainer.buildEngramBranchStatistics`), in this order: mean α,
    /// mean α², fraction below, fraction above, contribution ratio.
    static let graphComponentCount = 5

    /// One branch's statistics from its `graphComponentCount` graph numbers.
    /// The standard deviation is √max(0, E[α²] − E[α]²): fp32 rounding can
    /// leave the difference a hair below 0 for a near-constant gate.
    init(branch: String, graphComponents c: ArraySlice<Float>) {
        precondition(c.count == Self.graphComponentCount,
                     "Engram branch statistics need \(Self.graphComponentCount) numbers, got \(c.count)")
        let base = c.startIndex
        let mean = Double(c[base])
        let meanSquare = Double(c[base + 1])
        self.init(
            branch: branch,
            gateMean: mean,
            gateStandardDeviation: max(0, meanSquare - mean * mean).squareRoot(),
            gateFractionBelow: Double(c[base + 2]),
            gateFractionAbove: Double(c[base + 3]),
            contributionRatioMean: Double(c[base + 4]))
    }

    init(branch: String, gateMean: Double, gateStandardDeviation: Double, gateFractionBelow: Double,
         gateFractionAbove: Double, contributionRatioMean: Double) {
        self.branch = branch
        self.gateMean = gateMean
        self.gateStandardDeviation = gateStandardDeviation
        self.gateFractionBelow = gateFractionBelow
        self.gateFractionAbove = gateFractionAbove
        self.contributionRatioMean = contributionRatioMean
    }
}
