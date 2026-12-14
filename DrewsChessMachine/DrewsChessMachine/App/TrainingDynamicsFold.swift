import Foundation

/// Training dynamics folded on the LR cycle (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// B5): step-line, `[DYNAMICS]` and `[LAYER-HEALTH] live` values from a run's
/// session logs, each placed on the schedule's cycle by `LRCyclePhase` (the
/// trainer's own readout) and averaged per phase bin, beside A1's solved →
/// missed / missed → solved counts per phase bin.
///
/// A run's logs overlap where a segment trained past its last save (R-mxrv's
/// segment 5 ran to ~609,493 before its GPU fault; segment 6 resumed from
/// 609,000). Everything an earlier log recorded at or after a later log's
/// first step is the abandoned tail — the weights continued from the save the
/// later log resumed — so it is dropped (and counted), whether or not the
/// later log logged the same steps.
///
/// A step line labelled trainer step N reports the update fed at clock N − 1
/// (the trainer reads the schedule before its update and counts the step
/// after), so `fold` places it at N − 1 on the cycle.
enum TrainingDynamicsFold {
    /// One metric's value at one trainer step.
    struct Sample: Sendable, Equatable {
        let trainerStep: Int
        let metric: String
        let value: Double
    }

    /// The step-line keys folded (`[REPLAY]` / `[VS-UCI]` / `[STATS]`).
    static let stepLineKeys = ["loss", "pLoss", "vLoss", "gNorm", "pIllM", "lr", "mom", "pEnt", "vAbs"]

    /// Every sample in one log's lines, and how many values were not finite
    /// numbers (`--`, `nan`, a damaged field): skipped and counted.
    static func samples(lines: [Substring]) -> (samples: [Sample], unreadable: Int) {
        var out: [Sample] = []
        var unreadable = 0
        func add(_ step: Int, _ metric: String, _ raw: Substring?) {
            guard let raw else { return }
            guard let value = Double(raw), value.isFinite else { unreadable += 1; return }
            out.append(Sample(trainerStep: step, metric: metric, value: value))
        }
        for line in lines {
            if line.contains("[REPLAY] step=") || line.contains("[VS-UCI] step=") || line.contains("[STATS] ") {
                guard let step = intValue(after: "trainerStep=", in: line) else { continue }
                for key in stepLineKeys { add(step, key, field(after: " \(key)=", in: line)) }
                add(step, "advRMS", field(after: " advRMS=", in: line)?.split(separator: "/").first)
            } else if line.contains("[DYNAMICS] trainerStep=") {
                guard let step = intValue(after: "[DYNAMICS] trainerStep=", in: line) else { continue }
                // <layer>=g:<last>/<max>,v:<‖v‖>,dww:<last>/<max>,cos:<cos>
                // for `all` and every named layer.
                for token in line.split(separator: " ") {
                    let named = token.split(separator: "=", maxSplits: 1)
                    guard named.count == 2, named[1].contains(":") else { continue }
                    let layer = named[0]
                    for part in named[1].split(separator: ",") {
                        let pair = part.split(separator: ":", maxSplits: 1)
                        guard pair.count == 2 else { unreadable += 1; continue }
                        add(step, "dynamics.\(layer).\(pair[0])", pair[1].split(separator: "/").first)
                    }
                }
            } else if line.contains("[LAYER-HEALTH] live trainerStep=") {
                guard let step = intValue(after: "[LAYER-HEALTH] live trainerStep=", in: line) else { continue }
                add(step, "layer.rvMaxOverMedian", field(after: " rvMaxOverMedian=", in: line)?.split(separator: "@").first)
                for key in ["parkedCh", "rvOver10xMedian"] { add(step, "layer.\(key)", field(after: " \(key)=", in: line)) }
            }
        }
        return (out, unreadable)
    }

    /// Samples of several logs, in the given order (oldest first): each log's
    /// samples at or after any later log's first step are dropped (the
    /// abandoned tail).
    static func merged(_ perLog: [[Sample]]) -> (samples: [Sample], duplicatesDropped: Int) {
        var kept: [Sample] = []
        var dropped = 0
        for (index, samples) in perLog.enumerated() {
            let resumedAt = perLog[(index + 1)...].compactMap { $0.map(\.trainerStep).min() }.min()
            for sample in samples {
                if let resumedAt, sample.trainerStep >= resumedAt { dropped += 1 } else { kept.append(sample) }
            }
        }
        return (kept.sorted { ($0.trainerStep, $0.metric) < ($1.trainerStep, $1.metric) }, dropped)
    }

    /// One metric's mean per phase bin.
    struct Folded: Sendable, Equatable, Codable {
        let metric: String
        let means: [Double?]
        let counts: [Int]
    }

    static func fold(_ samples: [Sample], phase: LRCyclePhase) -> [Folded] {
        var sums: [String: [Double]] = [:]
        var counts: [String: [Int]] = [:]
        for sample in samples {
            let bin = phase.place(trainerStep: sample.trainerStep - 1).bin
            sums[sample.metric, default: [Double](repeating: 0, count: phase.bins)][bin] += sample.value
            counts[sample.metric, default: [Int](repeating: 0, count: phase.bins)][bin] += 1
        }
        return sums.keys.sorted().compactMap { metric in
            guard let total = sums[metric], let n = counts[metric] else { return nil }
            return Folded(metric: metric, means: zip(total, n).map { $1 > 0 ? $0 / Double($1) : nil }, counts: n)
        }
    }

    // MARK: - Fields

    static func field(after marker: String, in line: Substring) -> Substring? {
        guard let range = line.range(of: marker) else { return nil }
        let rest = line[range.upperBound...]
        return rest.prefix { !$0.isWhitespace }
    }

    static func intValue(after marker: String, in line: Substring) -> Int? {
        field(after: marker, in: line).flatMap { Int($0) }
    }

    static func doubleValue(after marker: String, in line: Substring) -> Double? {
        field(after: marker, in: line).flatMap { Double($0) }
    }
}
