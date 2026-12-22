import Foundation

/// Evaluates fed games' positions for `PolicyMoveCredit.valueChange`: an
/// inference-mode copy of the trainer's network, whose values the credits are
/// computed from.
///
/// **Why a copy, and why refreshed only every
/// `refreshIntervalTrainerSteps`.** A credit is stored beside its position and
/// sampled for as long as the position stays in the replay buffer (hundreds of
/// steps), so the weights behind it are always somewhat behind the trainer's;
/// refreshing before every step would copy the whole network each time to
/// remove a delay that is already small beside that. The copy also evaluates
/// with batch-norm running statistics, so a position's value does not depend
/// on which positions it is evaluated with.
///
/// The refresh is keyed to the trainer step, so a resumed run refreshes at the
/// same steps as an uninterrupted one.
///
/// Observes the trainer (a weight export between steps) and never changes it.
/// Used by one run's feed loop, sequentially.
final class PolicyCreditValueNetwork {
    /// Trainer steps between refreshes of the copy.
    static let refreshIntervalTrainerSteps = 25

    /// The batch sizes the network is compiled for, ascending. Few, because
    /// each size is its own executable with its own GPU memory; a remainder
    /// is padded up to the smallest that holds it.
    private static let batchSizes = [512, 1024, 2048, 4096]

    private let network: ChessMPSNetwork
    /// The credits' λ (`policy_move_credit_lambda`).
    let lambda: Double
    private let floatsPerPosition: Int
    private var window = PolicyCreditStepLineReading()

    init(network: ChessMPSNetwork, lambda: Double) {
        self.network = network
        self.lambda = lambda
        self.floatsPerPosition = BoardEncoder.tensorLength(for: network.inputEncoding)
        // GPU fault and allocation log lines name a network by its queue.
        network.network.commandQueue.label = "CorpusReplay.policyCreditValues"
    }

    /// Copies the trainer's current weights and batch-norm statistics.
    func refresh(from trainer: ChessTrainer) async throws {
        let started = ContinuousClock.now
        let target = network.network
        let tensorCount = target.trainableVariables.count + target.bnRunningStatsVariables.count
        let exported = try await trainer.network.exportWeights()
        try await target.loadWeights(Array(exported.prefix(tensorCount)))
        window.evaluationMs += Self.milliseconds(since: started)
    }

    /// `refresh` when the trainer's completed-step count is a multiple of
    /// `refreshIntervalTrainerSteps`. Call once per step, before the step's
    /// games are evaluated.
    func refreshIfDue(from trainer: ChessTrainer) async throws {
        guard trainer.completedTrainSteps.isMultiple(of: Self.refreshIntervalTrainerSteps) else { return }
        try await refresh(from: trainer)
    }

    /// `p_win − p_loss` for the side to move of each of `positions` positions,
    /// whose full network inputs lie one after another in `planes`.
    func values(ofPositions positions: Int, planes: [Float]) async throws -> [Float] {
        precondition(planes.count == positions * floatsPerPosition,
                     "PolicyCreditValueNetwork: \(planes.count) plane values for \(positions) positions")
        let started = ContinuousClock.now
        var values: [Float] = []
        values.reserveCapacity(positions)
        while values.count < positions {
            let first = values.count
            let batch = Self.batch(forRemaining: positions - first)
            let used = min(positions - first, batch)
            var boards = Array(planes[(first * floatsPerPosition)..<((first + used) * floatsPerPosition)])
            // Padding repeats a real position: its values are dropped, and an
            // invented board could be one the Engram indexer refuses.
            let padding = boards[0..<floatsPerPosition]
            for _ in used..<batch { boards.append(contentsOf: padding) }
            let evaluated = try await network.network.evaluateValues(batchBoards: boards, count: batch)
            values.append(contentsOf: evaluated.prefix(used))
        }
        if let position = values.firstIndex(where: { !$0.isFinite }) {
            throw PolicyCreditValueError.nonFinite(position: position, value: values[position])
        }
        window.evaluationMs += Self.milliseconds(since: started)
        return values
    }

    /// Counts the credits stored for one game, for the next step line.
    func record(_ credits: [Float]) {
        window.add(credits)
    }

    /// What was stored since the previous call; starts a new window.
    func takeStepLineReading() -> PolicyCreditStepLineReading {
        defer { window = PolicyCreditStepLineReading() }
        return window
    }

    /// The compiled batch size the next evaluation uses: the smallest that
    /// holds `remaining` positions, or the largest.
    static func batch(forRemaining remaining: Int) -> Int {
        guard let largest = batchSizes.last else {
            preconditionFailure("PolicyCreditValueNetwork needs at least one batch size")
        }
        return batchSizes.first { $0 >= remaining } ?? largest
    }

    private static func milliseconds(since start: ContinuousClock.Instant) -> Double {
        (ContinuousClock.now - start) / .milliseconds(1)
    }
}

/// What the feed stored since the previous step line, and what it cost.
struct PolicyCreditStepLineReading: Sendable, Equatable {
    private(set) var positions = 0
    private var sum = 0.0
    private var sumOfSquares = 0.0
    /// Wall time spent refreshing the copy and evaluating positions.
    var evaluationMs = 0.0

    mutating func add(_ credits: [Float]) {
        positions += credits.count
        for credit in credits {
            sum += Double(credit)
            sumOfSquares += Double(credit) * Double(credit)
        }
    }

    /// Mean and root mean square of the stored credits; nil when none were.
    var mean: Double? { positions > 0 ? sum / Double(positions) : nil }
    var rms: Double? { positions > 0 ? (sumOfSquares / Double(positions)).squareRoot() : nil }

    var logFields: String {
        let credits = mean.flatMap { mean in rms.map { String(format: "%.4f/%.4f", mean, $0) } } ?? "none"
        return " credit=\(credits) creditN=\(positions)" + String(format: " creditMs=%.0f", evaluationMs)
    }
}

/// Why fed positions have no usable values.
enum PolicyCreditValueError: LocalizedError, Equatable {
    case nonFinite(position: Int, value: Float)

    var errorDescription: String? {
        switch self {
        case .nonFinite(let position, let value):
            return "the network's value of fed position \(position) is \(value), so its policy credit cannot be computed"
        }
    }
}
