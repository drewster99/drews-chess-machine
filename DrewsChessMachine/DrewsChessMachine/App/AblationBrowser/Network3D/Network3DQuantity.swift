import Foundation

/// The activation statistic (R7) the 3D view colours by.
enum Network3DStatistic: String, CaseIterable, Identifiable, Sendable {
    case mean = "mean"
    case standardDeviation = "std"
    case meanAbs = "mean |x|"
    case fractionPositive = "fraction > 0"

    var id: String { rawValue }

    /// Whether the statistic has a sign worth two hues.
    var isSigned: Bool { self == .mean }

    /// Per unit and square of `file` (encoder frame), or one per unit on a
    /// hidden-unit site (its pooled summary).
    func values(of file: AblationSiteStatistics) -> [[Double]] {
        guard file.squares > 1 else {
            return file.summaries.map { summary in
                switch self {
                case .mean: return [summary.mean]
                case .standardDeviation: return [summary.standardDeviation]
                case .meanAbs: return [summary.meanAbs]
                case .fractionPositive: return [summary.fractionPositive]
                }
            }
        }
        switch self {
        case .mean: return file.squareMeans
        case .standardDeviation: return file.squareStandardDeviations
        case .meanAbs: return file.squareMeanAbs
        case .fractionPositive: return file.squareFractionPositive
        }
    }
}

/// The one quantity the 3D view's colour and size come from
/// (`NETWORK_INSIGHT_PLAN.md` R9), each stating its granularity.
enum Network3DQuantity: Hashable, Sendable, Identifiable {
    /// Each pass's change in solve rate over all its puzzles: per channel
    /// (single-unit passes), or per square across all channels (R6's square
    /// units).
    case ablationCost(perSquare: Bool)
    /// The same under the browser's puzzle filter or theme preview (R11).
    case filteredCost(perSquare: Bool)
    /// R7's activation statistics over the run's reference sample.
    case statistic(Network3DStatistic)
    /// How far each downstream channel moves when the selected unit is
    /// removed (R8).
    case propagation

    var id: String { title }

    var title: String {
        switch self {
        case .ablationCost(let perSquare): return perSquare ? "Ablation cost per square" : "Ablation cost per channel"
        case .filteredCost(let perSquare): return perSquare ? "Filtered cost per square" : "Filtered cost per channel"
        case .statistic(let statistic): return "Activation \(statistic.rawValue)"
        case .propagation: return "Propagation of the selected unit"
        }
    }

    /// The quantity in an exported file's name.
    var fileNameSlug: String {
        switch self {
        case .ablationCost(let perSquare): return perSquare ? "cost-square" : "cost-channel"
        case .filteredCost(let perSquare): return perSquare ? "filtered-cost-square" : "filtered-cost-channel"
        case .statistic(let statistic):
            switch statistic {
            case .mean: return "activation-mean"
            case .standardDeviation: return "activation-std"
            case .meanAbs: return "activation-mean-abs"
            case .fractionPositive: return "activation-fraction-positive"
            }
        case .propagation: return "propagation"
        }
    }

    var granularity: Network3DSceneModel.Granularity {
        switch self {
        case .ablationCost(let perSquare), .filteredCost(let perSquare): return perSquare ? .squareAcrossChannels : .unit
        case .statistic: return .element
        case .propagation: return .unit
        }
    }

    /// What one colour covers, as the view states it.
    var granularityText: String {
        switch self {
        case .ablationCost(true), .filteredCost(true):
            return "One value per square, across all channels of a site (R6 square units; mover's frame)."
        case .ablationCost(false), .filteredCost(false):
            return "One value per channel: every square of a channel shares its pass's change in solve rate."
        case .statistic:
            return "One value per channel and square (encoder frame), over the run's reference sample (R7)."
        case .propagation:
            return "One value per downstream channel of the selected unit: mean |Δ| / σ (R8)."
        }
    }

    /// Whether values have a sign shown in two hues.
    var isSigned: Bool {
        switch self {
        case .ablationCost, .filteredCost: return true
        case .statistic(let statistic): return statistic.isSigned
        case .propagation: return false
        }
    }

    /// The quantities `run` can show on `scene`: per-channel cost where a
    /// pass removes one unit (`Network3DPassLookup.unitIndex`), per-square
    /// cost only where it holds R6 square units, every statistic,
    /// propagation.
    static func available(in run: AblationRun, scene: Network3DSceneModel) -> [Network3DQuantity] {
        let hasChannels = run.passes.contains { pass in
            Network3DPassLookup.unitIndex(of: pass, unitCount: scene.slabIndex(site: pass.site).map { scene.slabs[$0].units }) != nil
        }
        let hasSquares = run.passes.contains { Network3DPassLookup.encoderSquare(ofSquareUnit: $0) != nil }
        var out: [Network3DQuantity] = []
        if hasChannels { out += [.ablationCost(perSquare: false), .filteredCost(perSquare: false)] }
        if hasSquares { out += [.ablationCost(perSquare: true), .filteredCost(perSquare: true)] }
        out += Network3DStatistic.allCases.map { .statistic($0) }
        out.append(.propagation)
        return out
    }
}

/// Matching passes to the scene: which pass a pick selects, which instances
/// a selected pass covers, and the cost values keyed as the scene's fill
/// rules read them. Every rate is the pass's own (`AblationRun.Pass`), never
/// recomputed.
enum Network3DPassLookup {
    /// The encoder-frame square of an R6 square unit removing every channel
    /// (`<site>.sq<e1>`), else nil.
    static func encoderSquare(ofSquareUnit pass: AblationRun.Pass) -> Int? {
        guard let cut = pass.spatial, cut.channel == nil, case .square = cut.squares else { return nil }
        let squares = cut.encoderSquares
        return squares.count == 1 ? squares[0] : nil
    }

    /// Whether `pass` is a single channel or hidden unit (not a group, a
    /// whole site or a spatial cut).
    static func isSingleUnit(_ pass: AblationRun.Pass) -> Bool {
        pass.index != nil && pass.spatial == nil
    }

    /// The one unit `pass` removes, or nil when it removes several or none:
    /// a single unit's index, or 0 for the whole-site pass of a site with one
    /// unit (an Engram gate: the map runs only its whole-gate pass). The
    /// one pass-to-unit mapping of colouring and picking. `unitCount` is the
    /// pass's site's (nil: the scene has no such site).
    static func unitIndex(of pass: AblationRun.Pass, unitCount: Int?) -> Int? {
        if isSingleUnit(pass) { return pass.index }
        guard pass.index == nil, pass.spatial == nil, pass.members == nil, unitCount == 1 else { return nil }
        return 0
    }

    /// Per site and key (unit index, or encoder square when `perSquare`),
    /// `rate(pass)` of every pass of `method` of that kind; a pass `rate`
    /// gives nil for is left out. Of a one-unit site's indexed pass and its
    /// whole-site pass, the indexed pass is the unit's (`passID` picks the
    /// same one).
    static func costs(_ passes: [AblationRun.Pass], method: String, perSquare: Bool, scene: Network3DSceneModel,
                      rate: (AblationRun.Pass) -> Double?) -> [String: [Int: Double]] {
        // The unit's pass first (the indexed one over a whole-site pass, as
        // `passID` picks), then its rate: a unit whose pass has no rate is
        // left uncoloured, never coloured by the other pass.
        var chosen: [String: [Int: AblationRun.Pass]] = [:]
        for pass in passes where pass.method == method {
            let key: Int?
            if perSquare {
                key = encoderSquare(ofSquareUnit: pass)
            } else {
                key = unitIndex(of: pass, unitCount: scene.slabIndex(site: pass.site).map { scene.slabs[$0].units })
            }
            guard let key else { continue }
            if let held = chosen[pass.site]?[key], isSingleUnit(held) || !isSingleUnit(pass) { continue }
            chosen[pass.site, default: [:]][key] = pass
        }
        return chosen.mapValues { units in units.compactMapValues(rate) }.filter { !$0.value.isEmpty }
    }

    /// The pass of `method` a pick selects, or nil when the run has none.
    static func passID(for pick: Network3DSceneModel.Pick, in passes: [AblationRun.Pass], method: String,
                       scene: Network3DSceneModel) -> String? {
        switch pick {
        case .unit(let site, let index):
            let units = scene.slabIndex(site: site.description).map { scene.slabs[$0].units }
            let ofUnit = passes.filter {
                $0.method == method && $0.site == site.description && unitIndex(of: $0, unitCount: units) == index
            }
            // The indexed pass when there is one (as `costs` colours), else
            // a one-unit site's whole-site pass.
            return (ofUnit.first(where: isSingleUnit) ?? ofUnit.first)?.id
        case .square(let site, let square):
            return passes.first { $0.method == method && $0.site == site.description && encoderSquare(ofSquareUnit: $0) == square }?.id
        }
    }

    /// The instances `pass` removes: a unit's every square, a group's units,
    /// a whole site, or a spatial cut's squares (of one channel, or of every
    /// unit the cut removes there: `unitsCutOnEveryChannel`). Empty when the
    /// scene has no slab of the pass's site; a pass naming units the site
    /// does not have (a group that is no `[first, last]` range inside it, an
    /// index or channel outside it) covers nothing and is named in `problem`.
    static func instances(of pass: AblationRun.Pass, in scene: Network3DSceneModel) -> (instances: Set<Int>, problem: String?) {
        guard let slabIndex = scene.slabIndex(site: pass.site) else {
            return ([], "\(pass.unit): the scene has no site \(pass.site)")
        }
        let slab = scene.slabs[slabIndex]
        let malformed = "\(pass.unit) names units \(pass.site) does not have (\(slab.units) units); it is not highlighted"
        if pass.hasMalformedMembers { return ([], malformed) }
        if let group = pass.memberUnits, group.upperBound >= slab.units { return ([], malformed) }
        if let index = pass.index ?? pass.spatial?.channel, !(0..<slab.units).contains(index) { return ([], malformed) }
        var out = Set<Int>()
        func add(unit: Int, squares: [Int]) {
            guard (0..<slab.units).contains(unit) else { return }
            for square in squares where (0..<slab.squaresPerUnit).contains(square) {
                out.insert(slab.firstInstance + unit * slab.squaresPerUnit + square)
            }
        }
        let allSquares = Array(0..<slab.squaresPerUnit)
        if let cut = pass.spatial {
            let units = cut.channel.map { [$0] } ?? scene.unitsCutOnEveryChannel(slab: slabIndex)
            for unit in units { add(unit: unit, squares: slab.squaresPerUnit > 1 ? cut.encoderSquares : []) }
        } else if let index = pass.index {
            add(unit: index, squares: allSquares)
        } else if let group = pass.memberUnits {
            for unit in group { add(unit: unit, squares: allSquares) }
        } else {
            for unit in 0..<slab.units { add(unit: unit, squares: allSquares) }
        }
        return (out, nil)
    }

    /// Encoder-frame square → its name in the mover's frame as White sees
    /// it (`e4`), through R6's own mapping (`AblationSpatialCut`), so a
    /// square is never named by a second formula.
    static let squareNames: [Int: String] = {
        var names: [Int: String] = [:]
        for file in 0..<ChessNetwork.boardSize {
            for rank in 1...ChessNetwork.boardSize {
                let cut = AblationSpatialCut(squares: .square(file: file, rank: rank), channel: nil)
                for square in cut.encoderSquares { names[square] = String(cut.squaresName.dropFirst(2)) }
            }
        }
        return names
    }()
}
