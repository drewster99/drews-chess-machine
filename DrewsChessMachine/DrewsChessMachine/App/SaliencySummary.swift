import Foundation

/// A6's per-puzzle lines and `summary.json` (`SaliencyCLI`): the checks
/// (weight-randomization sanity check, the plane-17 finite difference, the
/// fp32 network's agreement with production), method agreement, and per theme
/// the maps aligned on the solution move's from-square.
struct SaliencySummary {
    let object: [String: Any]
    let sanityCheckPassed: Bool
    let finiteDifferencePassed: Bool
    let fp32WithinBound: Bool

    /// The methods, in output order, with each map's comparison domain.
    enum Method: String, CaseIterable {
        case edits
        case occlusion
        case gradientTimesInput = "gradient_x_input"

        func map(_ maps: SaliencyCLI.Maps) -> [Double?] {
            switch self {
            case .edits: return maps.edits
            case .occlusion: return maps.occlusion
            case .gradientTimesInput: return maps.gradientTimesInput
            }
        }

        /// The squares where the method can be non-zero: measured edits, or
        /// squares whose per-square planes hold anything.
        func domain(_ maps: SaliencyCLI.Maps, occupied: Set<Int>) -> Set<Int> {
            switch self {
            case .edits: return Set(maps.editStatus.indices.filter { maps.editStatus[$0] == .measured })
            case .occlusion, .gradientTimesInput: return occupied
            }
        }
    }

    static func json(_ value: Double?) -> Any { value.map { $0 as Any } ?? NSNull() }

    static func json(_ map: [Double?]) -> [Any] { map.map { json($0) } }

    /// The median of the defined values, nil without any.
    static func median(_ values: [Double?]) -> Double? {
        let defined = values.compactMap { $0 }
        return defined.isEmpty ? nil : AblationPropagation.median(defined)
    }

    /// The solution move (`maps.solutionPolicyIndex`) of `target`.
    static func solution(_ target: SaliencyCLI.Target, _ maps: SaliencyCLI.Maps) -> ChessMove? {
        target.accepted.first { $0.policyIndex == maps.solutionPolicyIndex }?.move
    }

    /// Board squares of the solution move's from / to and the rival's from / to.
    static func anchors(_ target: SaliencyCLI.Target, _ maps: SaliencyCLI.Maps) -> [Int]? {
        guard let move = solution(target, maps) else { return nil }
        let rival = target.rival.move
        return [move.fromRow * 8 + move.fromCol, move.toRow * 8 + move.toCol,
                rival.fromRow * 8 + rival.fromCol, rival.toRow * 8 + rival.toCol]
    }

    /// The fewest puzzles a group's statistics are shown for, and the fewest
    /// defined correlations the sanity check accepts per method (ST4,
    /// `AblationSummary.minimumCellPuzzles`).
    static let minimumPuzzles = AblationSummary.minimumCellPuzzles

    static func make(targets: [SaliencyCLI.Target], trained: [SaliencyCLI.Maps], random: [SaliencyCLI.Maps],
                     productionFrozen: [Double], productionSolved: [Bool], themes: [[String]], encoding: InputEncoding,
                     trunkOnly: Bool) -> SaliencySummary {
        precondition(targets.count == trained.count && trained.count == random.count && random.count == productionFrozen.count
                     && productionFrozen.count == themes.count && themes.count == productionSolved.count,
                     "saliency summary inputs disagree in length")
        let occupied = targets.map { Saliency.occupiedSquares($0.planes, encoding: encoding, mover: $0.mover) }
        // Sanity check: trained vs random, per method.
        var sanity: [String: Any] = [:]
        var sanityPassed = true
        for method in Method.allCases {
            let rhos = targets.indices.map { k in
                Saliency.spearman(method.map(trained[k]), method.map(random[k]),
                                  over: method.domain(trained[k], occupied: occupied[k]))
            }
            let middle = median(rhos)
            let defined = rhos.compactMap { $0 }.count
            let passed = defined >= minimumPuzzles && (middle.map { $0 <= Saliency.sanityCheckMaximumMedianSpearman } ?? false)
            sanityPassed = sanityPassed && passed
            sanity[method.rawValue] = ["median_spearman": json(defined >= minimumPuzzles ? middle : nil),
                                       "puzzles_defined": defined, "passed": passed] as [String: Any]
        }
        // Method agreement within the trained network.
        func agreement(_ a: Method, _ b: Method, domain: Method) -> [String: Any] {
            let rhos = targets.indices.map { k in
                Saliency.spearman(a.map(trained[k]), b.map(trained[k]), over: domain.domain(trained[k], occupied: occupied[k]))
            }
            let defined = rhos.compactMap { $0 }.count
            return ["median_spearman": json(defined >= minimumPuzzles ? median(rhos) : nil), "puzzles_defined": defined]
        }
        // The finite-difference check (trained; random recorded).
        let agreeing = targets.indices.filter {
            InputGradientNetwork.agrees(gradient: trained[$0].continuousPlaneGradient,
                                        finiteDifference: trained[$0].continuousPlaneFiniteDifference)
        }.count
        let randomAgreeing = targets.indices.filter {
            InputGradientNetwork.agrees(gradient: random[$0].continuousPlaneGradient,
                                        finiteDifference: random[$0].continuousPlaneFiniteDifference)
        }.count
        let agreementFraction = Double(agreeing) / Double(max(targets.count, 1))
        let finiteDifferencePassed = !targets.isEmpty && agreementFraction >= InputGradientNetwork.finiteDifferenceRequiredAgreement
        // The fp32 network against production on these puzzles: the solved
        // bits (the allowance), and the frozen margins as a diagnostic.
        let solveDifferences = targets.indices.filter { trained[$0].gradientSolved != productionSolved[$0] }.count
        let signDifferences = targets.indices.filter { (trained[$0].gradientMargin > 0) != (productionFrozen[$0] > 0) }.count
        let largestDifference = targets.indices.map { abs(trained[$0].gradientMargin - productionFrozen[$0]) }.max() ?? 0
        let fp32WithinBound = Double(solveDifferences) <= InputGradientNetwork.maximumSolveDifferenceFraction * Double(targets.count)
        // Edit statuses.
        var statusCounts: [String: Int] = [:]
        for maps in trained { for status in maps.editStatus { statusCounts[status.rawValue, default: 0] += 1 } }
        // Per theme, aligned on the solution move's from-square.
        var members: [String: [Int]] = ["all": Array(targets.indices)]
        for (k, tags) in themes.enumerated() { for tag in Set(tags) { members[tag, default: []].append(k) } }
        var byTheme: [String: Any] = [:]
        for (theme, indices) in members {
            var entry: [String: Any] = ["puzzles": indices.count]
            // ST4: a group under the minimum shows its count only.
            guard indices.count >= minimumPuzzles else {
                entry["statistics"] = "n/a (fewer than \(minimumPuzzles) puzzles)"
                byTheme[theme] = entry
                continue
            }
            for method in Method.allCases {
                var aligned = Saliency.AlignedMap()
                let names = ["solution_from", "solution_to", "rival_from", "rival_to"]
                var shareSums = [Double](repeating: 0, count: names.count)
                var shareCounts = [Int](repeating: 0, count: names.count)
                for k in indices {
                    guard let squares = anchors(targets[k], trained[k]) else { continue }
                    aligned.add(method.map(trained[k]), anchor: squares[0], mover: targets[k].mover)
                    // Per anchor, over the puzzles that measured it.
                    for (slot, share) in Saliency.shares(of: method.map(trained[k]), at: squares).enumerated() {
                        guard let share else { continue }
                        shareSums[slot] += share
                        shareCounts[slot] += 1
                    }
                }
                var meanShares: [String: Any] = [:]
                for (slot, name) in names.enumerated() {
                    let mean: Any = shareCounts[slot] >= minimumPuzzles ? shareSums[slot] / Double(shareCounts[slot]) : NSNull()
                    meanShares[name] = ["mean": mean, "puzzles": shareCounts[slot]] as [String: Any]
                }
                // Aligned cells measured on fewer than the minimum: shown blank.
                let alignedMeans = zip(aligned.means, aligned.counts).map { $1 >= minimumPuzzles ? $0 : nil }
                entry[method.rawValue] = ["aligned_mean": json(alignedMeans), "aligned_count": aligned.counts,
                                          "mean_share_of_abs_saliency": meanShares] as [String: Any]
            }
            let wholeShares = indices.compactMap { k -> Double? in
                let total = trained[k].gradientTimesInput.reduce(0) { $0 + abs($1 ?? 0) } + abs(trained[k].wholeBoard)
                return total > 0 ? abs(trained[k].wholeBoard) / total : nil
            }
            let wholeShareMean: Any = wholeShares.count >= minimumPuzzles
                ? wholeShares.reduce(0, +) / Double(wholeShares.count) : NSNull()
            entry["gradient_whole_board_share_mean"] = wholeShareMean
            entry["gradient_whole_board_share_puzzles"] = wholeShares.count
            byTheme[theme] = entry
        }
        let object: [String: Any] = [
            "puzzles": targets.count,
            "aligned_grid": ["side": Saliency.alignedSide, "centre": "the solution move's from-square",
                             "rows": "encoder frame: negative = toward the opponent's back rank"] as [String: Any],
            "sanity_check": ["by_method": sanity, "maximum_median_spearman": Saliency.sanityCheckMaximumMedianSpearman,
                             "passed": sanityPassed,
                             "domain": "edits: measured squares; occlusion and gradient × input: squares with per-square input"]
                as [String: Any],
            "method_agreement": [
                "occlusion_vs_gradient_x_input": agreement(.occlusion, .gradientTimesInput, domain: .occlusion),
                "edits_vs_occlusion": agreement(.edits, .occlusion, domain: .edits),
                "edits_vs_gradient_x_input": agreement(.edits, .gradientTimesInput, domain: .edits),
            ] as [String: Any],
            "finite_difference": ["agreeing": agreeing, "agreement": agreementFraction, "passed": finiteDifferencePassed,
                                  "relative_error": SaliencyCLI.ContinuousPlaneCheck(
                                      gradient: trained.map(\.continuousPlaneGradient),
                                      finiteDifference: trained.map(\.continuousPlaneFiniteDifference)).relativeErrors,
                                  "required": InputGradientNetwork.finiteDifferenceRequiredAgreement,
                                  "random_network_agreeing": randomAgreeing] as [String: Any],
            "gradient": ["trunk_only": trunkOnly,
                         "note": "gradient × input credits only squares with per-square input (a piece, or the en-passant "
                            + "target): an empty square gets 0 and cannot credit a missing blocker; broadcast and constant "
                            + "planes are the whole-board number"
                            + (trunkOnly ? "; trunk only: Engram rows are hashed from the planes on the CPU" : "")]
                as [String: Any],
            "fp32_vs_production": ["solve_differences": solveDifferences, "margin_sign_differences": signDifferences,
                                   "max_abs_margin_difference": largestDifference,
                                   "bound_fraction": InputGradientNetwork.maximumSolveDifferenceFraction,
                                   "within_bound": fp32WithinBound] as [String: Any],
            "edit_status_counts": statusCounts,
            "by_theme": byTheme,
        ]
        return SaliencySummary(object: object, sanityCheckPassed: sanityPassed, finiteDifferencePassed: finiteDifferencePassed,
                               fp32WithinBound: fp32WithinBound)
    }

    /// One network's maps as a JSON object.
    static func mapsObject(_ maps: SaliencyCLI.Maps) -> [String: Any] {
        ["occlusion_baseline": maps.occlusionBaseline, "edit_baseline": maps.editBaseline,
         "occlusion": json(maps.occlusion), "edits": json(maps.edits), "edit_status": maps.editStatus.map(\.rawValue),
         "gradient_x_input": json(maps.gradientTimesInput), "whole_board": maps.wholeBoard,
         "fp32_margin": maps.gradientMargin, "fp32_solved": maps.gradientSolved, "plane_gradient": maps.continuousPlaneGradient,
         "plane_finite_difference": maps.continuousPlaneFiniteDifference]
    }

    static func puzzleLine(target: SaliencyCLI.Target, trained: SaliencyCLI.Maps, random: SaliencyCLI.Maps,
                           productionFrozen: Double, themes: [String], rating: Int?, encoding: InputEncoding) -> [String: Any] {
        let occupied = Saliency.occupiedSquares(target.planes, encoding: encoding, mover: target.mover)
        var sanity: [String: Any] = [:]
        for method in Method.allCases {
            sanity[method.rawValue] = json(Saliency.spearman(method.map(trained), method.map(random),
                                                             over: method.domain(trained, occupied: occupied)))
        }
        return [
            "puzzle": target.probe.name, "puzzle_index": target.puzzleIndex, "category": target.probe.category.rawValue,
            "themes": themes, "rating": rating.map { $0 as Any } ?? NSNull(),
            "mover": target.mover == .white ? "white" : "black",
            "accepted": target.accepted.map(\.move.uci), "rival": target.rival.move.uci,
            "solution": solution(target, trained).map { $0.uci as Any } ?? NSNull(),
            "production_frozen_margin": productionFrozen,
            "trained": mapsObject(trained), "random": mapsObject(random), "trained_vs_random_spearman": sanity,
        ]
    }
}
