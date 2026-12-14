import Foundation

/// Puzzle learning and forgetting across a lineage's checkpoints
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, A1): each puzzle's
/// solved / missed trajectory over the frozen checkpoint list, its classes, and
/// the flip rates between consecutive checkpoints. Pure: the CLI
/// (`CheckpointHistoryCLI`) reads the records and writes what this computes.
///
/// Checkpoints are in trainer-step order and unequally spaced (the off-grid
/// segment ends 765, 106,140, … sit between grid steps), so every rate is per
/// 10,000 trainer steps of the interval it covers, never per checkpoint: two
/// flips over 765 steps are a faster rate than two over 1,000.
enum CheckpointHistory {
    /// Classes of one puzzle's trajectory, over the observed checkpoints in
    /// step order. A puzzle can be in several (late and durable, say).
    struct Classes: OptionSet, Sendable, Hashable, Codable {
        let rawValue: Int
        /// Solved at every checkpoint from its first solve on.
        static let durable = Classes(rawValue: 1 << 0)
        /// At least `flappingFlips` solved ↔ missed changes.
        static let flapping = Classes(rawValue: 1 << 1)
        /// First solved after half the trainer steps (step > half the last
        /// checkpoint's step).
        static let late = Classes(rawValue: 1 << 2)
        /// Solved somewhere, missed at every checkpoint in the last 10% of
        /// trainer steps (step > 0.9 × the last checkpoint's step).
        static let forgotten = Classes(rawValue: 1 << 3)
        /// Never solved.
        static let never = Classes(rawValue: 1 << 4)

        static let all: [(Classes, String)] = [(.durable, "durable"), (.flapping, "flapping"), (.late, "late"),
                                               (.forgotten, "forgotten"), (.never, "never")]
        var names: [String] { Self.all.filter { contains($0.0) }.map(\.1) }
    }

    static let flappingFlips = 2
    static let lateFraction = 0.5
    static let forgottenWindowFraction = 0.9
    static let ratePerSteps = 10_000.0

    /// One puzzle's trajectory summary.
    struct PuzzleTrajectory: Sendable, Equatable {
        /// Index (into the checkpoint list) of the first and last checkpoint
        /// that solved it; nil when none did.
        let firstSolve: Int?
        let lastSolve: Int?
        let flips: Int
        let classes: Classes
    }

    /// `solved[k]` is 1 when checkpoint k solved the puzzle; `steps[k]` is
    /// checkpoint k's trainer step (strictly increasing).
    static func trajectory(solved: [UInt8], steps: [Int]) -> PuzzleTrajectory {
        precondition(solved.count == steps.count && !steps.isEmpty, "one solved flag per checkpoint")
        let firstSolve = solved.firstIndex(of: 1)
        let lastSolve = solved.lastIndex(of: 1)
        var flips = 0
        for k in solved.indices.dropFirst() where solved[k] != solved[k - 1] { flips += 1 }
        var classes: Classes = []
        let lastStep = Double(steps[steps.count - 1])
        if let firstSolve {
            if !solved[firstSolve...].contains(0) { classes.insert(.durable) }
            if Double(steps[firstSolve]) > lateFraction * lastStep { classes.insert(.late) }
            let window = steps.indices.filter { Double(steps[$0]) > forgottenWindowFraction * lastStep }
            if !window.isEmpty, window.allSatisfy({ solved[$0] == 0 }) { classes.insert(.forgotten) }
        } else {
            classes.insert(.never)
        }
        if flips >= flappingFlips { classes.insert(.flapping) }
        return PuzzleTrajectory(firstSolve: firstSolve, lastSolve: lastSolve, flips: flips, classes: classes)
    }

    /// Flips between two consecutive checkpoints, over every puzzle.
    struct Interval: Sendable, Equatable, Codable {
        let fromStep: Int
        let toStep: Int
        /// Missed at `fromStep`, solved at `toStep`.
        let gained: Int
        /// Solved at `fromStep`, missed at `toStep`.
        let lost: Int

        var steps: Int { toStep - fromStep }
        var flips: Int { gained + lost }
        /// Flips per 10,000 trainer steps of this interval.
        var flipRate: Double { Double(flips) / Double(steps) * ratePerSteps }
        var gainedRate: Double { Double(gained) / Double(steps) * ratePerSteps }
        var lostRate: Double { Double(lost) / Double(steps) * ratePerSteps }

        enum CodingKeys: String, CodingKey {
            case fromStep = "from_step", toStep = "to_step", gained, lost
        }
    }

    /// The intervals of a solved matrix: `columns[k]` is checkpoint k's solved
    /// column (one byte per puzzle).
    static func intervals(columns: [[UInt8]], steps: [Int]) -> [Interval] {
        precondition(columns.count == steps.count, "one column per checkpoint")
        return steps.indices.dropFirst().map { k in
            var gained = 0, lost = 0
            let before = columns[k - 1], after = columns[k]
            for i in before.indices where before[i] != after[i] {
                if after[i] == 1 { gained += 1 } else { lost += 1 }
            }
            return Interval(fromStep: steps[k - 1], toStep: steps[k], gained: gained, lost: lost)
        }
    }
}

/// Where a trainer step sits on the LR schedule's cycle
/// (`LRMomentumCycleReadout`, the trainer's own readout): the cycle step and
/// the fed learning rate, folded into `bins` equal phase bins of the cycle's
/// period. A1's flips, B5's telemetry and B2's trough choice are all placed on
/// the cycle by this one function.
struct LRCyclePhase: Sendable {
    let parameters: TrainingParametersSnapshot
    let bins: Int

    var period: Int { parameters.lrMomentumCycle.lrPeriodSteps }

    struct Placement: Sendable, Equatable {
        let cycleStep: Int
        /// (cycle step mod period) / period, in [0, 1).
        let phase: Double
        let bin: Int
        let learningRate: Double
    }

    enum PhaseError: Error, LocalizedError {
        case noCycle
        var errorDescription: String? { "the parameters run no LR cycle (lr_cycle_enabled off or period 0)" }
    }

    init(parameters: TrainingParametersSnapshot, bins: Int) throws {
        guard parameters.lrMomentumCycle.lrEnabled, parameters.lrMomentumCycle.lrPeriodSteps > 0 else {
            throw PhaseError.noCycle
        }
        self.parameters = parameters
        self.bins = bins
    }

    func place(trainerStep: Int) -> Placement {
        let p = parameters
        let fed = LRMomentumCycleReadout.values(
            completedTrainSteps: trainerStep, lrWarmupSteps: p.lrWarmupSteps, cycle: p.lrMomentumCycle,
            staticLearningRate: Float(p.learningRate), staticMomentum: Float(p.momentumCoeff), batchSize: p.trainingBatchSize,
            sqrtBatchScaling: p.sqrtBatchScalingLR, sqrtScaleBaseBatchSize: ChessTrainer.sqrtScaleBaseBatchSize)
        let within = ((fed.cycleStep % period) + period) % period
        let phase = Double(within) / Double(period)
        return Placement(cycleStep: fed.cycleStep, phase: phase, bin: min(bins - 1, Int(phase * Double(bins))),
                         learningRate: Double(fed.learningRate))
    }
}
