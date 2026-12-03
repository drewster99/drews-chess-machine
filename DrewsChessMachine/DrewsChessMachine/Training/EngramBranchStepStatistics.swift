import Foundation

/// One Engram branch's statistics from one training step
/// (`TrainStepTiming.engramBranchStatistics`), computed in the training
/// graph from the step's own forward and read back on diagnostics steps.
/// Phase 6 of `documentation/plans-active/ENGRAM_MEMORY_PLAN.md` logs them
/// (`[ENGRAM] step`) and feeds the `engram_memory_ignored` /
/// `engram_memory_dominant` health rules.
struct EngramBranchStepStatistics: Sendable, Equatable {
    /// The branch's configured name (`EngramBranch.name`).
    let branch: String
    /// Batch mean of the gate α over positions and squares; exactly 1 for
    /// gate `none`, where α is 1 by definition.
    let gateMean: Double
    /// Mean over positions and squares of ‖α·v‖ / (‖h‖ + ε), the norms over
    /// the trunk's C channels at each square
    /// (`ChessTrainer.engramContributionRatioEpsilon`): how loud the memory
    /// is relative to the trunk it is added to. 0 while the value projection
    /// is zero (a fresh branch).
    let contributionRatioMean: Double
}
