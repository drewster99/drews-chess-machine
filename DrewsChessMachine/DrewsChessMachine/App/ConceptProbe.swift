import Accelerate
import Foundation

/// A3, concept probes (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// "A3 / A4 / A8"): ridge probes of F1's board labels from each site's
/// activations, fitted on F3's train fold, λ chosen on the validation fold,
/// scored on the test fold.
///
/// **Features.** Square labels read the site's vector at that square
/// ((position, square) rows); position labels read the per-channel board
/// means (position rows; `value.fc1`'s units). **Fitting** is closed-form from
/// sums (`RidgeFit`): logistic probes cannot be fitted from streamed
/// sufficient statistics, so binary labels are fitted by least squares too and
/// scored by ranking (AUROC, average precision), which a linear score's scale
/// does not affect.
///
/// **Controls, reported beside every result, never a gate:**
/// - the `input` site's probe (the board planes themselves: material, for
///   one, is linear in them, so a block that only matches it is the finding);
/// - a randomly initialized network of the same architecture (the same
///   command on its own statistics, λ tuned on its own validation fold);
/// - a control task (`controlLabels`): each square label's values permuted
///   among the rows of one fold that share the square and its piece state,
///   so the control keeps the label's prevalence per (square, piece) and
///   nothing else; selectivity = score − control score. The 13 piece-state
///   labels are constant within such a group, so their control is the label
///   itself and their selectivity is 0 by construction (reported as such).
///   Position labels are permuted among the positions of one fold.
enum ConceptProbe {
    /// The piece-state labels (`ActivationConceptLabels.squareNames`' first
    /// 13: empty and the twelve pieces), the control task's grouping.
    static let pieceStateLabelCount = 13

    /// Whether a position label is binary (scored by AUROC and average
    /// precision as well as R² and mean absolute error). Every square label
    /// is binary.
    static func isBinary(globalLabel index: Int) -> Bool {
        ActivationConceptLabels.globalNames[index] == "in_check"
    }

    /// The control task's square labels: for each fold and each (square,
    /// piece state), each label's values permuted among the group's rows by
    /// `random`. `labels` is `positions × 64 × labelCount` (position-major,
    /// then square, then label; 0 or 1), `folds[p]` position p's fold,
    /// `states[p × 64 + s]` its piece state at encoder square s.
    static func controlSquareLabels(_ labels: [UInt8], labelCount: Int, folds: [ActivationSample.Fold],
                                    states: [UInt8], random: inout DCMRandom) -> [UInt8] {
        var out = labels
        // Groups in a fixed order (fold, square, state), rows in sample order,
        // so the permutation depends on the seed alone.
        var groups: [Int: [Int]] = [:]
        for p in folds.indices {
            let foldIndex: Int
            switch folds[p] {
            case .train: foldIndex = 0
            case .validation: foldIndex = 1
            case .test: foldIndex = 2
            }
            for square in 0..<64 {
                let key = (foldIndex * 64 + square) * 16 + Int(states[p * 64 + square])
                groups[key, default: []].append(p * 64 + square)
            }
        }
        for key in groups.keys.sorted() {
            guard let rows = groups[key], rows.count > 1 else { continue }
            for label in 0..<labelCount {
                var order = rows
                shuffle(&order, random: &random)
                for (destination, source) in zip(rows, order) {
                    out[destination * labelCount + label] = labels[source * labelCount + label]
                }
            }
        }
        return out
    }

    /// The control task's position labels: each label's values permuted
    /// among the positions of each fold. `labels` is `positions × labelCount`.
    static func controlGlobalLabels(_ labels: [Double], labelCount: Int, folds: [ActivationSample.Fold],
                                    random: inout DCMRandom) -> [Double] {
        var out = labels
        for fold in ActivationSample.Fold.allCases {
            let rows = folds.indices.filter { folds[$0] == fold }
            guard rows.count > 1 else { continue }
            for label in 0..<labelCount {
                var order = rows
                shuffle(&order, random: &random)
                for (destination, source) in zip(rows, order) {
                    out[destination * labelCount + label] = labels[source * labelCount + label]
                }
            }
        }
        return out
    }

    /// Fisher-Yates through `random` (no defaulted generator).
    static func shuffle(_ values: inout [Int], random: inout DCMRandom) {
        guard values.count > 1 else { return }
        for i in stride(from: values.count - 1, to: 0, by: -1) {
            values.swapAt(i, random.nextBounded(i + 1))
        }
    }

    /// The scores of one probe on the test fold.
    struct Metrics: Codable, Equatable, Sendable {
        let rows: Int
        /// Binary labels: the fraction of positive rows.
        let prevalence: Double?
        /// Nil when the test rows hold one class only.
        let auroc: Double?
        let averagePrecision: Double?
        /// Nil when the label is constant on the test rows.
        let r2: Double?
        let meanAbsoluteError: Double

        enum CodingKeys: String, CodingKey {
            case rows, prevalence, auroc, r2
            case averagePrecision = "average_precision"
            case meanAbsoluteError = "mae"
        }
    }

    /// The metrics of `scores` against `labels` (same length).
    static func metrics(scores: [Float], labels: [Float], binary: Bool) -> Metrics {
        let n = scores.count
        var sse = 0.0, sae = 0.0, sum = 0.0, sumSquares = 0.0
        for i in 0..<n {
            let residual = Double(labels[i]) - Double(scores[i])
            sse += residual * residual
            sae += abs(residual)
            sum += Double(labels[i])
            sumSquares += Double(labels[i]) * Double(labels[i])
        }
        let sst = n > 0 ? sumSquares - sum * sum / Double(n) : 0
        let r2: Double? = sst > 0 ? 1 - sse / sst : nil
        guard binary else {
            return Metrics(rows: n, prevalence: nil, auroc: nil, averagePrecision: nil, r2: r2,
                           meanAbsoluteError: n > 0 ? sae / Double(n) : .nan)
        }
        let positives = labels.reduce(0) { $0 + ($1 > 0.5 ? 1 : 0) }
        let ranking = rankingMetrics(scores: scores, positive: labels.map { $0 > 0.5 })
        return Metrics(rows: n, prevalence: n > 0 ? Double(positives) / Double(n) : nil, auroc: ranking.auroc,
                       averagePrecision: ranking.averagePrecision, r2: r2,
                       meanAbsoluteError: n > 0 ? sae / Double(n) : .nan)
    }

    /// Exact AUROC (Mann-Whitney, tied scores sharing their average rank)
    /// and average precision (tied scores one threshold, as scikit-learn's
    /// `average_precision_score`). AUROC is nil with one class; average
    /// precision is nil without a positive and 1 with positives only.
    static func rankingMetrics(scores: [Float], positive: [Bool]) -> (auroc: Double?, averagePrecision: Double?) {
        let n = scores.count
        let positives = positive.filter { $0 }.count
        let negatives = n - positives
        // Average precision needs a positive; AUROC needs both classes. With
        // positives only, every threshold's precision is 1.
        guard positives > 0 else { return (nil, nil) }
        guard negatives > 0 else { return (nil, 1) }
        // Ascending order of scores (vDSP's index sort: hundreds of thousands
        // of test rows per label, so no closure per comparison). Its order
        // among equal scores is unspecified; ties are handled as groups below.
        var sortedIndices = [vDSP_Length](0..<vDSP_Length(n))
        scores.withUnsafeBufferPointer { values in
            guard let base = values.baseAddress else { return }
            vDSP_vsorti(base, &sortedIndices, nil, vDSP_Length(n), 1)
        }
        let order = sortedIndices.map { Int($0) }
        // AUROC from the positives' ranks (1-based, ties averaged).
        var rankSum = 0.0
        var start = 0
        while start < n {
            var end = start
            while end + 1 < n, scores[order[end + 1]] == scores[order[start]] { end += 1 }
            let averageRank = Double(start + end) / 2 + 1
            for k in start...end where positive[order[k]] { rankSum += averageRank }
            start = end + 1
        }
        let auroc = (rankSum - Double(positives) * Double(positives + 1) / 2) / (Double(positives) * Double(negatives))
        // Average precision, thresholds from the highest score down.
        var truePositives = 0, seen = 0
        var precisionSum = 0.0
        var index = n - 1
        while index >= 0 {
            var low = index
            while low - 1 >= 0, scores[order[low - 1]] == scores[order[index]] { low -= 1 }
            var groupPositives = 0
            for k in low...index where positive[order[k]] { groupPositives += 1 }
            truePositives += groupPositives
            seen += index - low + 1
            precisionSum += Double(groupPositives) * Double(truePositives) / Double(seen)
            index = low - 1
        }
        return (auroc, precisionSum / Double(positives))
    }
}
