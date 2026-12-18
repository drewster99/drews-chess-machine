import Foundation

// MARK: - Training-loss gradients
//
// The backward pass, measured the way the forward checks measure the forward:
// for each audit build (`AuditBuild`: fp32, then bf16 and fp16 under each
// reduced-precision policy tail) a throwaway `ChessTrainer` is built at that
// build's architecture from the audited weights, and the trainer's own
// training graph computes the training loss's gradient for every trainable on
// the audit positions that have a played move and a game result. The fp32
// build is the reference; each build's gradients are compared with it per
// tensor: the largest |g| and its headroom to the gradient's format, the
// fraction of the reference's nonzero gradients below that format's normal
// range, the fraction this build flushed to exactly zero, and the relative L2
// error ‖g − g₃₂‖ / ‖g₃₂‖.
//
// One definition of the loss: the gradients are the training graph's own
// gradient tensors (`ChessTrainer.lossGradients`), fed exactly as a training
// step feeds them (`buildFeeds`, the step's value baseline, draw penalty,
// legal mask). Nothing is applied: no update, no BatchNorm running-statistic
// assign, no dropout (the zero rate is bound; the RNG state is never
// advanced). The trainers are the audit's own, configured from the training
// parameters' declared defaults (not any live setting), and dropped when the
// audit ends — no live trainer, optimizer, replay buffer or stream is read or
// touched (probe isolation).
//
// Batches are the planned training batch (`plannedTrainingBatchSize`, 4096
// positions), or every eligible position when there are fewer: the batch size
// sets the per-position scale of the mean loss's gradient, which is what
// decides whether a gradient underflows a narrow format. Positions past the
// last whole batch are left out (reported).
//
// Small tensors (at most `gradientValuesElementLimit` elements: every
// BatchNorm / LayerNorm γ and β, biases, ReZero α) also report each build's
// gradient element by element (`GradientFormatReport.elementGradients`), so a
// relative error can be read channel by channel against fp32 instead of only
// as one norm. Larger tensors report the summary statistics alone: their
// values would dwarf the rest of the audit file.

extension NumericsAudit {

    struct GradientFormatReport: Codable, Sendable {
        let format: NumericFormat
        let policyTail: PolicyTailPrecisionSetting
        /// The format this build's gradient of the tensor is computed in (a
        /// table stored fp32 in a bf16 model has an fp32 gradient).
        let gradientFormat: NumericFormat
        let maxAbs: Double
        let nonFiniteFraction: Double
        /// `gradientFormat`'s largest finite value over the larger of this
        /// build's and the fp32 gradient's largest |g|; nil when both are zero.
        let headroomToFormatMax: Double?
        /// Fraction of the fp32 gradient's finite nonzero values below
        /// `gradientFormat`'s normal range.
        let underflowFraction: Double
        /// Fraction of the fp32 gradient's finite nonzero values that are
        /// exactly zero in this build, whatever the cause (underflow,
        /// cancellation, a ReLU gate that flipped); nil for fp32 itself.
        let zeroedFraction: Double?
        /// The part of `zeroedFraction` whose fp32 value lies below
        /// `gradientFormat`'s normal range: zeroed by underflow. nil for fp32.
        let flushToZeroFraction: Double?
        /// Values this build has nonzero where the fp32 gradient is exactly
        /// zero; nil for fp32.
        let nonzeroWhereFP32IsZero: Int?
        /// ‖g − g₃₂‖ / ‖g₃₂‖ over the audited batches; nil for fp32 and for an
        /// all-zero reference.
        let relativeErrorVsFP32: Double?
        let verdict: NumericsVerdict
        /// This build's gradient of the tensor, element by element in the
        /// tensor's own layout, averaged over the audited batches; an element
        /// that is not finite in any batch is nil. Present only for tensors of
        /// at most `gradientValuesElementLimit` elements; nil for larger ones
        /// and in audit files written before this field existed.
        let elementGradients: [Double?]?
    }

    /// The largest tensor whose gradient the audit reports element by
    /// element: per-channel vectors (γ, β, biases, α) of towers up to 1024
    /// channels wide, small enough that the audit file stays a few MB.
    static let gradientValuesElementLimit = 1024

    struct GradientTensorReport: Codable, Sendable {
        /// The trainable's graph variable name (the audit's tensor names).
        let name: String
        let elementCount: Int
        let perFormat: [GradientFormatReport]
    }

    struct GradientLossReport: Codable, Sendable {
        let format: NumericFormat
        let policyTail: PolicyTailPrecisionSetting
        /// Means over the audited batches of the training graph's losses;
        /// nil when a batch's value is not finite (`nonFinite`).
        let totalLoss: Double?
        let policyLoss: Double?
        let valueLoss: Double?
        let totalLossDeltaVsFP32: Double?
        let nonFinite: Bool
    }

    struct GradientResult: Codable, Sendable {
        /// Positions with a played move and a game result.
        let eligiblePositions: Int
        let batchSize: Int
        let batches: Int
        /// Eligible positions past the last whole batch.
        let positionsLeftOut: Int
        let buildsBuilt: [AuditBuild]
        /// Builds whose trainer couldn't be built or run, by label.
        let buildErrors: [String: String]
        let losses: [GradientLossReport]
        let tensors: [GradientTensorReport]
        /// How the loss was configured.
        let lossConfiguration: String
    }

    static let gradientLossConfiguration = "the training loss as a training step computes it (training-mode BatchNorm, "
        + "the step's value baseline, draw penalty, legal mask, label smoothing), every training parameter at its "
        + "declared default, dropout off"

    static let noGradientPositionsNote = "no audit position has both a played move and a game result (they come from "
        + "the corpus sample and the Lichess bot's finished games)"

    /// The gradient checks for `weights` (plan layout) built as each audit
    /// build of `arch`, over `positions`' eligible positions; nil with the
    /// reason when no position is eligible.
    static func runGradients(
        weights: [[Float]],
        arch: NetworkArchitecture,
        positions: PositionSet
    ) async throws -> (result: GradientResult?, note: String?) {
        let eligible = positions.positions.filter { $0.valueTarget != nil && $0.playedPolicyIndex != nil }
        guard !eligible.isEmpty else { return (nil, noGradientPositionsNote) }
        let batchSize = min(ConvolutionWeightGradientWorkaround.plannedTrainingBatchSize, eligible.count)
        let batchCount = eligible.count / batchSize
        let batches = try (0..<batchCount).map { index in
            try GradientBatch(positions: Array(eligible[(index * batchSize)..<((index + 1) * batchSize)]), arch: arch)
        }

        var accumulator: GradientAccumulator?
        var built: [AuditBuild] = []
        var buildErrors: [String: String] = [:]
        for build in AuditBuild.all {
            do {
                let trainer = try await buildAuditTrainer(arch: try build.architecture(from: arch))
                try await trainer.loadBaseWeightsResetVelocity(weights)
                let names = trainer.network.trainableVariables.map { $0.operation.name }
                if accumulator == nil {
                    guard build == .reference else {
                        throw NumericsAuditError.gradientCheckFailed("the fp32 reference gradients are missing")
                    }
                    accumulator = GradientAccumulator(names: names)
                }
                guard let accumulator else { throw NumericsAuditError.gradientCheckFailed("the fp32 reference gradients are missing") }
                var readbacks: [ChessTrainer.LossGradientReadback] = []
                for batch in batches {
                    readbacks.append(try await trainer.lossGradients(
                        boards: batch.boards, moves: batch.moves, zs: batch.zs, legalMasks: batch.legalMasks))
                }
                try await accumulateGradients(accumulator: accumulator, build: build, names: names, readbacks: readbacks)
                built.append(build)
            } catch {
                // Without the fp32 reference nothing can be compared.
                if build == .reference {
                    throw NumericsAuditError.formatBuildFailed(format: build.format, error: "training graph: \(error)")
                }
                buildErrors[build.label] = "\(error)"
            }
        }
        guard let accumulator else { throw NumericsAuditError.gradientCheckFailed("the fp32 reference gradients are missing") }
        let reports = accumulator.result(builds: built)
        return (GradientResult(
            eligiblePositions: eligible.count,
            batchSize: batchSize,
            batches: batchCount,
            positionsLeftOut: eligible.count - batchCount * batchSize,
            buildsBuilt: built,
            buildErrors: buildErrors,
            losses: reports.losses,
            tensors: reports.tensors,
            lossConfiguration: gradientLossConfiguration
        ), nil)
    }

    /// A throwaway trainer at `arch`, built off the cooperative pool (graph
    /// construction, autodiff included, is long synchronous work). Its
    /// dropout stream is the audit's own and never drawn from (the gradient
    /// pass binds the zero rate).
    private static func buildAuditTrainer(arch: NetworkArchitecture) async throws -> ChessTrainer {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let trainer = try ChessTrainer(
                        dropoutStream: DCMRandomStreams(masterSeed: 0).generator(
                            .probe(name: "numerics_audit.dropout", trainerStep: 0)),
                        arch: arch,
                        initialization: .overwrittenByLoad)
                    trainer.network.commandQueue.label = "NumericsAudit.gradients(\(arch.computeDataType.rawValue))"
                    continuation.resume(returning: trainer)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private static func accumulateGradients(
        accumulator: GradientAccumulator,
        build: AuditBuild,
        names: [String],
        readbacks: [ChessTrainer.LossGradientReadback]
    ) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            accumulationQueue.async {
                do {
                    try accumulator.add(build: build, names: names, readbacks: readbacks)
                    continuation.resume()
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    static func gradientFindings(_ result: GradientResult) -> [Finding] {
        var findings: [Finding] = []
        for loss in result.losses where loss.nonFinite {
            findings.append(Finding(
                area: "gradients", subject: "training loss" + tailSuffix(loss.policyTail), format: loss.format,
                verdict: .bad, detail: "a non-finite total, policy or value loss"))
        }
        let builds = Dictionary(uniqueKeysWithValues: AuditBuild.all.map { ($0.label, $0) })
        for (label, error) in result.buildErrors.sorted(by: { $0.key < $1.key }) {
            findings.append(Finding(area: "gradients", subject: "training graph \(label)", format: builds[label]?.format,
                                    verdict: .bad, detail: error))
        }
        for tensor in result.tensors {
            for report in tensor.perFormat where report.verdict != .fine {
                findings.append(Finding(
                    area: "gradients", subject: tensor.name + tailSuffix(report.policyTail), format: report.format,
                    verdict: report.verdict,
                    detail: "max |g| \(fmt(report.maxAbs)), headroom \(fmt(report.headroomToFormatMax)) "
                        + "(\(report.gradientFormat.rawValue)), underflow \(fmt(report.underflowFraction)), "
                        + "flush-to-zero \(fmt(report.flushToZeroFraction)), zeroed \(fmt(report.zeroedFraction)), "
                        + "nonzero where fp32 is 0 \(report.nonzeroWhereFP32IsZero.map(String.init) ?? "-"), error vs fp32 "
                        + "\(fmt(report.relativeErrorVsFP32)), non-finite \(fmt(report.nonFiniteFraction))"
                ))
            }
        }
        return findings
    }
}

// MARK: - Batches

/// One gradient batch in the training step's feed layout.
private struct GradientBatch {
    let boards: [Float]
    let moves: [Int32]
    /// The game result from the side to move: +1 win, 0 draw, −1 loss (the
    /// replay buffer's z).
    let zs: [Float]
    let legalMasks: [Float]

    init(positions: [NumericsAudit.AuditPosition], arch: NetworkArchitecture) throws {
        let planeCount = arch.inputPlanes * ChessNetwork.boardSize * ChessNetwork.boardSize
        let policySize = ChessNetwork.policySize
        var boards: [Float] = []
        boards.reserveCapacity(positions.count * planeCount)
        var moves: [Int32] = []
        var zs: [Float] = []
        var masks = [Float](repeating: 0, count: positions.count * policySize)
        for (row, position) in positions.enumerated() {
            guard let played = position.playedPolicyIndex, let target = position.valueTarget else {
                throw NumericsAuditError.gradientCheckFailed("a gradient position has no played move or game result")
            }
            guard position.board.count == planeCount else {
                throw NumericsAuditError.gradientCheckFailed(
                    "a gradient position has \(position.board.count) plane values, the network reads \(planeCount)")
            }
            boards.append(contentsOf: position.board)
            moves.append(Int32(played))
            switch target {
            case 0: zs.append(1)
            case 1: zs.append(0)
            case 2: zs.append(-1)
            default:
                throw NumericsAuditError.gradientCheckFailed("value target \(target) is not 0 (win), 1 (draw) or 2 (loss)")
            }
            for index in position.legalPolicyIndices {
                guard (0..<policySize).contains(index) else {
                    throw NumericsAuditError.gradientCheckFailed("legal policy index \(index) is outside 0..<\(policySize)")
                }
                masks[row * policySize + index] = 1
            }
            guard position.legalPolicyIndices.contains(played) else {
                throw NumericsAuditError.gradientCheckFailed("played policy index \(played) is not a legal move")
            }
        }
        self.boards = boards
        self.moves = moves
        self.zs = zs
        self.legalMasks = masks
    }
}

// MARK: - Accumulation

/// Per-tensor running statistics across builds and batches. Used strictly
/// sequentially: each build is added on `NumericsAudit.accumulationQueue` and
/// awaited before the next (the fp32 reference first), and `result` runs
/// after the last — never concurrently.
final class GradientAccumulator: @unchecked Sendable {
    typealias AuditBuild = NumericsAudit.AuditBuild

    struct Stats {
        var gradientFormat: NumericFormat = .fp32
        var maxAbs = 0.0
        var nonFinite = 0
        var total = 0
        var referenceNonzero = 0
        var referenceUnderflow = 0
        var zeroed = 0
        var flushed = 0
        var nonzeroWhereReferenceZero = 0
        var errorSq = 0.0
        var referenceSq = 0.0
        var ownSq = 0.0
    }

    struct Losses {
        var total = 0.0
        var policy = 0.0
        var value = 0.0
        var count = 0
        var nonFinite = false
    }

    let names: [String]
    /// The fp32 reference gradients, per batch then per tensor.
    private var reference: [[[Float]]] = []
    private var stats: [AuditBuild: [Stats]] = [:]
    private var losses: [AuditBuild: Losses] = [:]
    /// Per build, per small tensor (index into `names`): the element-wise sum
    /// of its gradient over the batches; nil where a batch was not finite.
    private var elementSums: [AuditBuild: [Int: [Double?]]] = [:]

    init(names: [String]) {
        self.names = names
    }

    func add(build: AuditBuild, names buildNames: [String], readbacks: [ChessTrainer.LossGradientReadback]) throws {
        guard buildNames == names else {
            throw NumericsAuditError.gradientCheckFailed("\(build.label) trains other tensors than fp32")
        }
        let isReference = build == .reference
        if isReference {
            reference = readbacks.map(\.gradients)
        }
        guard readbacks.count == reference.count else {
            throw NumericsAuditError.gradientCheckFailed("\(build.label): \(readbacks.count) batches, fp32 \(reference.count)")
        }
        var perTensor = [Stats](repeating: Stats(), count: names.count)
        var loss = Losses()
        var sums: [Int: [Double?]] = [:]
        for (batch, readback) in readbacks.enumerated() {
            guard readback.gradients.count == names.count, readback.gradientFormats.count == names.count else {
                throw NumericsAuditError.gradientCheckFailed("\(build.label): \(readback.gradients.count) gradients for \(names.count) trainables")
            }
            if [readback.totalLoss, readback.policyLoss, readback.valueLoss].allSatisfy(\.isFinite) {
                loss.total += Double(readback.totalLoss)
                loss.policy += Double(readback.policyLoss)
                loss.value += Double(readback.valueLoss)
                loss.count += 1
            } else {
                loss.nonFinite = true
            }
            for tensor in names.indices {
                let values = readback.gradients[tensor]
                let ref = reference[batch][tensor]
                guard values.count == ref.count else {
                    throw NumericsAuditError.gradientCheckFailed("\(names[tensor]): \(build.label) gradient has \(values.count) values, fp32 \(ref.count)")
                }
                let format = readback.gradientFormats[tensor]
                var s = perTensor[tensor]
                s.gradientFormat = format
                let minNormal = format.minNormal
                values.withUnsafeBufferPointer { own in
                    ref.withUnsafeBufferPointer { r in
                        for i in 0..<own.count {
                            s.total += 1
                            let v = own[i]
                            let rv = Double(r[i])
                            let referenceFinite = rv.isFinite
                            if referenceFinite && rv != 0 {
                                s.referenceNonzero += 1
                                let belowNormal = abs(rv) < minNormal
                                if belowNormal { s.referenceUnderflow += 1 }
                                if !isReference && v == 0 {
                                    s.zeroed += 1
                                    if belowNormal { s.flushed += 1 }
                                }
                            }
                            guard v.isFinite else {
                                s.nonFinite += 1
                                continue
                            }
                            let d = Double(v)
                            s.maxAbs = max(s.maxAbs, abs(d))
                            if referenceFinite {
                                if !isReference && rv == 0 && d != 0 { s.nonzeroWhereReferenceZero += 1 }
                                let e = d - rv
                                s.errorSq += e * e
                                s.referenceSq += rv * rv
                                s.ownSq += d * d
                            }
                        }
                    }
                }
                perTensor[tensor] = s
                if values.count <= NumericsAudit.gradientValuesElementLimit {
                    var sum = sums[tensor] ?? [Double?](repeating: 0, count: values.count)
                    for i in values.indices {
                        let v = values[i]
                        sum[i] = v.isFinite ? sum[i].map { $0 + Double(v) } : nil
                    }
                    sums[tensor] = sum
                }
            }
        }
        stats[build] = perTensor
        losses[build] = loss
        elementSums[build] = sums
    }

    func result(builds: [AuditBuild]) -> (losses: [NumericsAudit.GradientLossReport], tensors: [NumericsAudit.GradientTensorReport]) {
        typealias T = NumericsAudit.Threshold
        func mean(_ sum: Double, _ l: Losses) -> Double? { !l.nonFinite && l.count > 0 ? sum / Double(l.count) : nil }
        let referenceLoss = losses[.reference].flatMap { mean($0.total, $0) }
        let lossReports: [NumericsAudit.GradientLossReport] = builds.compactMap { build in
            guard let l = losses[build] else { return nil }
            let total = mean(l.total, l)
            var delta: Double?
            if build != .reference, let total, let referenceLoss { delta = total - referenceLoss }
            return NumericsAudit.GradientLossReport(
                format: build.format, policyTail: build.policyTail,
                totalLoss: total, policyLoss: mean(l.policy, l), valueLoss: mean(l.value, l),
                totalLossDeltaVsFP32: delta, nonFinite: l.nonFinite)
        }
        let referenceStats = stats[.reference] ?? []
        var tensorReports: [NumericsAudit.GradientTensorReport] = []
        for (index, name) in names.enumerated() {
            let referenceMax = referenceStats.indices.contains(index) ? referenceStats[index].maxAbs : 0
            let perFormat: [NumericsAudit.GradientFormatReport] = builds.compactMap { build in
                guard let all = stats[build], all.indices.contains(index) else { return nil }
                let s = all[index]
                let isReference = build == .reference
                let nonFinite = s.total > 0 ? Double(s.nonFinite) / Double(s.total) : 0
                let peak = max(referenceMax, s.maxAbs)
                let headroom: Double? = peak > 0 ? s.gradientFormat.maxFinite / peak : nil
                func ofReferenceNonzero(_ count: Int) -> Double {
                    s.referenceNonzero > 0 ? Double(count) / Double(s.referenceNonzero) : 0
                }
                let underflow = ofReferenceNonzero(s.referenceUnderflow)
                let zeroed: Double? = isReference ? nil : ofReferenceNonzero(s.zeroed)
                let flush: Double? = isReference ? nil : ofReferenceNonzero(s.flushed)
                let spurious: Int? = isReference ? nil : s.nonzeroWhereReferenceZero
                let relativeError: Double? = isReference || s.referenceSq <= 0 ? nil : (s.errorSq / s.referenceSq).squareRoot()
                // An all-zero fp32 gradient that this build makes nonzero has
                // no relative error to judge; it is degraded on its own.
                let nonzeroOverZeroReference = !isReference && s.referenceSq <= 0 && s.ownSq > 0
                var verdict = NumericsVerdict.fine
                if nonFinite > 0 || (headroom.map { $0 < 1 } ?? false)
                    || (flush.map { $0 >= T.flushToZeroFractionBad } ?? false)
                    || (relativeError.map { $0 >= T.gradientRelativeErrorBad } ?? false) {
                    verdict = .bad
                } else if (headroom.map { $0 < T.overflowHeadroomDegraded } ?? false)
                    || underflow >= T.underflowFractionDegraded
                    || (zeroed.map { $0 >= T.gradientZeroedFractionDegraded } ?? false)
                    || (relativeError.map { $0 >= T.gradientRelativeErrorDegraded } ?? false)
                    || nonzeroOverZeroReference {
                    verdict = .degraded
                }
                return NumericsAudit.GradientFormatReport(
                    format: build.format, policyTail: build.policyTail, gradientFormat: s.gradientFormat,
                    maxAbs: s.maxAbs, nonFiniteFraction: nonFinite, headroomToFormatMax: headroom,
                    underflowFraction: underflow, zeroedFraction: zeroed, flushToZeroFraction: flush,
                    nonzeroWhereFP32IsZero: spurious, relativeErrorVsFP32: relativeError,
                    verdict: verdict,
                    elementGradients: elementGradients(build: build, tensor: index))
            }
            let elementCount = reference.first.map { $0.indices.contains(index) ? $0[index].count : 0 } ?? 0
            tensorReports.append(NumericsAudit.GradientTensorReport(name: name, elementCount: elementCount, perFormat: perFormat))
        }
        return (lossReports, tensorReports)
    }

    /// `build`'s batch-mean gradient of tensor `tensor`, element by element;
    /// nil for a tensor above the element limit.
    private func elementGradients(build: AuditBuild, tensor: Int) -> [Double?]? {
        guard let sums = elementSums[build]?[tensor] else { return nil }
        let batches = Double(reference.count)
        return sums.map { sum in sum.map { $0 / batches } }
    }
}
