import CryptoKit
import Foundation

/// A10's two halves of a puzzle set (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// "Pairs, nulls and held-out puzzles"): pairs are chosen from similarities
/// on the selection half and their interactions reported on the evaluation
/// half, so a pair is never judged on the puzzles that picked it. The split
/// is by puzzle ID, not by row, so it is the same in every run of the set.
enum AblationPuzzleHalf: String, Codable, Sendable {
    case selection
    case evaluation

    /// How the split is recorded in every product that uses it.
    static let rule = "SHA-256 of the puzzle ID (the set name when the puzzle has no ID): first byte even = selection"

    /// The half `puzzleID` belongs to.
    static func of(puzzleID: String) -> AblationPuzzleHalf {
        let digest = Array(SHA256.hash(data: Data(puzzleID.utf8)))
        return digest[0] % 2 == 0 ? .selection : .evaluation
    }

    /// The rows of `puzzles` in `half`, in row order.
    static func rows(of half: AblationPuzzleHalf, in puzzles: [AblationRunFolder.IndexedPuzzle]) -> [Int] {
        rows(of: half, ids: puzzles.map { $0.id ?? $0.name })
    }

    /// The rows in `half` of puzzles whose IDs (`ids`, row order) are given.
    static func rows(of half: AblationPuzzleHalf, ids: [String]) -> [Int] {
        ids.indices.filter { of(puzzleID: ids[$0]) == half }
    }

    /// Each probe's split ID: its Lichess puzzle ID, else its set name (the
    /// rule `puzzles.json` rows follow).
    static func ids(of probes: [TacticalProbe], metadata: [String: LichessProbeData.PuzzleMetadata]) -> [String] {
        probes.map { metadata[$0.name]?.id ?? $0.name }
    }
}

/// A sorted, duplicate-free set of sites: the identity of the network an
/// intervention record ran on (F4a "Identity of a record"). Its name joins
/// the sites in build order with `+` (`block1.branch+block2.state`); a record
/// keyed by it is never the ordinary map's single-site record.
struct AblationSiteSet: Hashable, Comparable, Sendable, CustomStringConvertible {
    let sites: [AblationSiteID]

    init<S: Sequence>(_ sites: S) where S.Element == AblationSiteID {
        self.sites = Array(Set(sites)).sorted()
    }

    var description: String { sites.map(\.description).joined(separator: "+") }
    /// The network's `ablationSiteFilter`.
    var filter: Set<String> { Set(sites.map(\.description)) }

    static func < (a: AblationSiteSet, b: AblationSiteSet) -> Bool { a.description < b.description }
}

/// The pairs and curves an `--ablation-pairs` run measures, chosen by
/// `--ablation-choose-pairs` (`pairs.json`).
struct AblationPairPlan: Codable, Equatable, Sendable {
    /// Schema 2 adds `map_reference_positions_sha256`. Schema 1 plans still
    /// read; they recorded no reference sample. Schema 3 adds cost-matched
    /// null pairs (kind `cost_matched_null`, each naming the chosen pair it
    /// was matched to in `matched_to`) and their rule and per-pair counts
    /// (`cost_match`); a schema-3 plan may have none. Schema 1 and 2 plans
    /// still read, and carry neither.
    static let currentSchema = 3
    static let readableSchemas: Set<Int> = [1, 2, 3]
    /// The first schema that may carry cost-matched nulls.
    static let costMatchSchema = 3

    enum Kind: String, Codable, Sendable {
        /// The selection half's most positively correlated (residualized) pairs among the costliest units.
        case correlated
        /// The most negatively correlated.
        case anticorrelated
        /// The pairs closest to no correlation.
        case unrelated
        /// A random pair from the same two sites and method as chosen pairs (the null).
        case null
        /// A random pair from the same two sites and method as one chosen
        /// pair (`Pair.matchedTo`) whose units' single-unit costs on the
        /// selection half each lie within the plan's tolerance of that pair's
        /// units' (`AblationPairChoice.costMatchedNulls`): the null that
        /// separates "these two units interact" from "units this costly
        /// interact" (plain nulls are mostly weak units).
        case costMatchedNull = "cost_matched_null"

        /// Whether the pair was chosen (correlated, anticorrelated or
        /// unrelated), as opposed to drawn as a null of either kind.
        var isChosen: Bool {
            switch self {
            case .correlated, .anticorrelated, .unrelated: return true
            case .null, .costMatchedNull: return false
            }
        }
    }

    struct Pair: Codable, Equatable, Sendable {
        let a: String
        let b: String
        let method: String
        let kind: Kind
        /// The instrumented network's site set (`AblationSiteSet.description`).
        let siteSet: String
        /// Selection-half correlations; nil for a pair with none (a null pair
        /// may hold an undefined unit).
        let rawR: Float?
        let residualR: Float?
        /// A cost-matched null's chosen pair (`armName`); nil for every other
        /// kind (and absent from the file, so pairs of schema 1 and 2 encode
        /// as they always did).
        let matchedTo: String?

        enum CodingKeys: String, CodingKey {
            case a, b, method, kind
            case siteSet = "site_set"
            case rawR = "raw_r"
            case residualR = "residual_r"
            case matchedTo = "matched_to"
        }

        /// A chosen pair or a plain null (no matched pair).
        init(a: String, b: String, method: String, kind: Kind, siteSet: String, rawR: Float?, residualR: Float?) {
            self.init(a: a, b: b, method: method, kind: kind, siteSet: siteSet, rawR: rawR, residualR: residualR,
                      matchedTo: nil)
        }

        init(a: String, b: String, method: String, kind: Kind, siteSet: String, rawR: Float?, residualR: Float?,
             matchedTo: String?) {
            self.a = a
            self.b = b
            self.method = method
            self.kind = kind
            self.siteSet = siteSet
            self.rawR = rawR
            self.residualR = residualR
            self.matchedTo = matchedTo
        }

        /// The pair's arm name (`a+b`, canonical order).
        var armName: String { "\(a)+\(b)" }
    }

    enum CurveKind: String, Codable, Sendable {
        /// The k costliest units on the selection half, k = 1…units.count.
        case top
        /// Units drawn from the same sites in the same proportions.
        case random
    }

    struct Curve: Codable, Equatable, Sendable {
        let id: String
        let method: String
        let kind: CurveKind
        /// In removal order: arm k removes the first k.
        let units: [String]
        let siteSet: String

        enum CodingKeys: String, CodingKey {
            case id, method, kind, units
            case siteSet = "site_set"
        }

        /// Arm k's name (`<id>.k<k>`).
        func armName(k: Int) -> String { "\(id).k\(k)" }
    }

    let schema: Int
    let mapRun: String
    let modelPath: String
    let modelFileSHA256: String
    let setID: String
    let setFingerprintSHA256: String
    let puzzles: Int
    let split: String
    let seed: UInt64
    /// Per method, the SHA-256 of the selection-half similarity file chosen from.
    let similaritySHA256: [String: String]
    /// The input-plane digest of the reference sample the map's mean passes
    /// replaced channels with (`reference_sample.positions_sha256`), so the
    /// pairs' mean arms are run with the same means the similarities the
    /// pairs were chosen from were measured under. Nil when the map recorded
    /// no reference sample (a schema-1 map, or a schema-1 plan).
    let mapReferencePositionsSHA256: String?
    let pairs: [Pair]
    let curves: [Curve]
    /// How the cost-matched nulls were drawn and, per chosen pair, how many
    /// matched candidates existed and how many were drawn; nil when the plan
    /// has none (every schema-1 and schema-2 plan).
    let costMatch: CostMatch?

    /// The cost-matched null rule a plan was drawn under, and its outcome
    /// per chosen pair (a pair with fewer matched candidates than wanted is
    /// recorded here with the count, never dropped silently).
    struct CostMatch: Codable, Equatable, Sendable {
        struct Entry: Codable, Equatable, Sendable {
            /// The chosen pair's arm name (`a+b`).
            let pair: String
            let method: String
            /// The chosen units' single-unit costs (lost − gained, selection half).
            let costA: Int
            let costB: Int
            /// Distinct matched null pairs available (`AblationPairChoice.costMatchedNulls`).
            let candidates: Int
            let drawn: Int

            enum CodingKeys: String, CodingKey {
                case pair, method, candidates, drawn
                case costA = "cost_a"
                case costB = "cost_b"
            }
        }

        let rule: String
        let relativeTolerance: Double
        let minimumTolerancePuzzles: Int
        let nullsPerChosenPair: Int
        /// Per method, the name of the seeded stream the draws came from
        /// (`DCMStream.ablationCostMatchedNull`, under the plan's seed).
        let streams: [String: String]
        let streamDerivation: String
        let entries: [Entry]

        enum CodingKeys: String, CodingKey {
            case rule, streams, entries
            case relativeTolerance = "relative_tolerance"
            case minimumTolerancePuzzles = "minimum_tolerance_puzzles"
            case nullsPerChosenPair = "nulls_per_chosen_pair"
            case streamDerivation = "stream_derivation"
        }
    }

    enum CodingKeys: String, CodingKey {
        case schema, split, seed, pairs, curves, puzzles
        case costMatch = "cost_match"
        case mapRun = "map_run"
        case modelPath = "model_path"
        case modelFileSHA256 = "model_file_sha256"
        case setID = "set_id"
        case setFingerprintSHA256 = "set_fingerprint_sha256"
        case similaritySHA256 = "similarity_sha256"
        case mapReferencePositionsSHA256 = "map_reference_positions_sha256"
    }

    init(schema: Int, mapRun: String, modelPath: String, modelFileSHA256: String, setID: String,
         setFingerprintSHA256: String, puzzles: Int, split: String, seed: UInt64, similaritySHA256: [String: String],
         mapReferencePositionsSHA256: String?, pairs: [Pair], curves: [Curve]) {
        self.init(schema: schema, mapRun: mapRun, modelPath: modelPath, modelFileSHA256: modelFileSHA256, setID: setID,
                  setFingerprintSHA256: setFingerprintSHA256, puzzles: puzzles, split: split, seed: seed,
                  similaritySHA256: similaritySHA256, mapReferencePositionsSHA256: mapReferencePositionsSHA256,
                  pairs: pairs, curves: curves, costMatch: nil)
    }

    init(schema: Int, mapRun: String, modelPath: String, modelFileSHA256: String, setID: String,
         setFingerprintSHA256: String, puzzles: Int, split: String, seed: UInt64, similaritySHA256: [String: String],
         mapReferencePositionsSHA256: String?, pairs: [Pair], curves: [Curve], costMatch: CostMatch?) {
        self.schema = schema
        self.mapRun = mapRun
        self.modelPath = modelPath
        self.modelFileSHA256 = modelFileSHA256
        self.setID = setID
        self.setFingerprintSHA256 = setFingerprintSHA256
        self.puzzles = puzzles
        self.split = split
        self.seed = seed
        self.similaritySHA256 = similaritySHA256
        self.mapReferencePositionsSHA256 = mapReferencePositionsSHA256
        self.pairs = pairs
        self.curves = curves
        self.costMatch = costMatch
    }

    /// A schema-2 plan must state the map's reference digest (null when the
    /// map recorded none); a schema-1 plan must not.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try c.decode(Int.self, forKey: .schema)
        mapRun = try c.decode(String.self, forKey: .mapRun)
        modelPath = try c.decode(String.self, forKey: .modelPath)
        modelFileSHA256 = try c.decode(String.self, forKey: .modelFileSHA256)
        setID = try c.decode(String.self, forKey: .setID)
        setFingerprintSHA256 = try c.decode(String.self, forKey: .setFingerprintSHA256)
        puzzles = try c.decode(Int.self, forKey: .puzzles)
        split = try c.decode(String.self, forKey: .split)
        seed = try c.decode(UInt64.self, forKey: .seed)
        similaritySHA256 = try c.decode([String: String].self, forKey: .similaritySHA256)
        pairs = try c.decode([Pair].self, forKey: .pairs)
        curves = try c.decode([Curve].self, forKey: .curves)
        if schema == 1 {
            guard !c.contains(.mapReferencePositionsSHA256) else {
                throw AblationError.passFailed("a schema-1 pairs file records no map reference sample, but this one does")
            }
            mapReferencePositionsSHA256 = nil
        } else {
            mapReferencePositionsSHA256 = try c.decode(String?.self, forKey: .mapReferencePositionsSHA256)
        }
        // Cost-matched nulls exist from schema 3 on; an older plan carrying
        // them (or their rule) is refused rather than read as a plain plan.
        let decodedCostMatch = try c.decodeIfPresent(CostMatch.self, forKey: .costMatch)
        let hasMatchedPairs = pairs.contains { $0.kind == .costMatchedNull || $0.matchedTo != nil }
        if schema < Self.costMatchSchema {
            guard decodedCostMatch == nil, !hasMatchedPairs else {
                throw AblationError.passFailed("a schema-\(schema) pairs file has no cost-matched nulls, but this one does")
            }
        } else if hasMatchedPairs && decodedCostMatch == nil {
            throw AblationError.passFailed("the pairs file has cost-matched null pairs but no cost_match rule")
        }
        costMatch = decodedCostMatch
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schema, forKey: .schema)
        try c.encode(mapRun, forKey: .mapRun)
        try c.encode(modelPath, forKey: .modelPath)
        try c.encode(modelFileSHA256, forKey: .modelFileSHA256)
        try c.encode(setID, forKey: .setID)
        try c.encode(setFingerprintSHA256, forKey: .setFingerprintSHA256)
        try c.encode(puzzles, forKey: .puzzles)
        try c.encode(split, forKey: .split)
        try c.encode(seed, forKey: .seed)
        try c.encode(similaritySHA256, forKey: .similaritySHA256)
        try c.encode(pairs, forKey: .pairs)
        try c.encode(curves, forKey: .curves)
        if schema != 1 { try c.encode(mapReferencePositionsSHA256, forKey: .mapReferencePositionsSHA256) }
        try c.encodeIfPresent(costMatch, forKey: .costMatch)
    }

    /// Whether the plan has mean-ablation arms (which need a reference sample).
    var needsMeans: Bool {
        let mean = AblationMapCLI.Method.mean.rawValue
        return pairs.contains { $0.method == mean } || curves.contains { $0.method == mean }
    }

    /// How a run's reference sample (`runPositionsSHA256`, nil when the run
    /// read none) stands against the map's.
    enum ReferenceCheck: Equatable {
        /// No mean arm: no reference sample is used.
        case notNeeded
        /// The run's sample is the map's.
        case matchesMap
        /// The map recorded none, so the run's cannot be checked; said and recorded.
        case mapUnrecorded
    }

    /// Refuses a run whose mean arms would replace channels with another
    /// sample's means than the map's: the selection correlations and the
    /// held-out interactions would then describe different interventions.
    func checkReferenceSample(runPositionsSHA256: String?) throws -> ReferenceCheck {
        guard needsMeans else { return .notNeeded }
        guard let run = runPositionsSHA256 else {
            throw AblationError.passFailed("the plan has mean-ablation arms but the run read no reference sample")
        }
        guard let map = mapReferencePositionsSHA256 else { return .mapUnrecorded }
        guard run == map else {
            throw AblationError.passFailed("the reference sample's positions (SHA-256 \(run)) are not the map's (\(map)); "
                                           + "mean arms must replace channels with the means the pairs were chosen under")
        }
        return .matchesMap
    }

    /// Checks the plan against a model's units (`units`, by name) and returns
    /// its networks' site sets by name: every unit exists and takes its
    /// method by channel select (an input plane is zero ablation only), a
    /// pair names two different units, every site set is its units', and
    /// curve IDs are unique file-name components (letters, digits, `-`,
    /// `_`) whose units are distinct.
    func validatedSiteSets(units: [String: AblationMapCLI.Unit]) throws -> [String: AblationSiteSet] {
        func unit(_ name: String, method: String) throws -> AblationMapCLI.Unit {
            guard let unit = units[name] else { throw AblationError.passFailed("no unit \(name) in this model") }
            guard let parsed = AblationMapCLI.Method(rawValue: method) else {
                throw AblationError.passFailed("unknown method \(method)")
            }
            guard unit.methods([parsed]) == [parsed] else {
                throw AblationError.passFailed("\(name) does not take \(method) ablation (\(unit.meanRefusal ?? "refused"))")
            }
            if let refusal = unit.site.interventionRefusal(.channelSelect) { throw AblationError.passFailed("\(name): \(refusal)") }
            return unit
        }
        var out: [String: AblationSiteSet] = [:]
        for pair in pairs {
            guard pair.a != pair.b else { throw AblationError.passFailed("pair \(pair.armName) names one unit twice") }
            let sites = AblationSiteSet([try unit(pair.a, method: pair.method).site, try unit(pair.b, method: pair.method).site])
            guard sites.description == pair.siteSet else {
                throw AblationError.passFailed("pair \(pair.armName) names site set \(pair.siteSet), its units \(sites)")
            }
            out[sites.description] = sites
        }
        // Each cost-matched null names a chosen pair of its own method and
        // site set, and each plain or chosen pair names none: the summary
        // compares a chosen pair with exactly the nulls matched to it.
        let chosen = Set(pairs.filter(\.kind.isChosen).map { "\($0.method)|\($0.siteSet)|\($0.armName)" })
        for pair in pairs {
            switch (pair.kind, pair.matchedTo) {
            case (.costMatchedNull, let matched?):
                guard chosen.contains("\(pair.method)|\(pair.siteSet)|\(matched)") else {
                    throw AblationError.passFailed("cost-matched null \(pair.armName) names \(matched), no chosen \(pair.method) "
                        + "pair on \(pair.siteSet)")
                }
            case (.costMatchedNull, nil):
                throw AblationError.passFailed("cost-matched null \(pair.armName) names no chosen pair")
            case (_, let matched?):
                throw AblationError.passFailed("\(pair.kind.rawValue) pair \(pair.armName) names a matched pair (\(matched))")
            case (_, nil):
                break
            }
        }
        var curveIDs: Set<String> = []
        let allowed = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
        for curve in curves {
            guard !curve.id.isEmpty, curve.id.allSatisfy({ allowed.contains($0) }), curveIDs.insert(curve.id).inserted else {
                throw AblationError.passFailed("curve ID '\(curve.id)' is empty, repeated, or not letters, digits, - and _")
            }
            guard !curve.units.isEmpty, Set(curve.units).count == curve.units.count else {
                throw AblationError.passFailed("curve \(curve.id) names no unit or one twice")
            }
            let sites = AblationSiteSet(try curve.units.map { try unit($0, method: curve.method).site })
            guard sites.description == curve.siteSet else {
                throw AblationError.passFailed("curve \(curve.id) names site set \(curve.siteSet), its units \(sites)")
            }
            out[sites.description] = sites
        }
        return out
    }

    /// The plan's pairs and curves of one site set (one network's share).
    func restricted(toSiteSet siteSet: String) -> AblationPairPlan {
        AblationPairPlan(schema: schema, mapRun: mapRun, modelPath: modelPath, modelFileSHA256: modelFileSHA256, setID: setID,
                         setFingerprintSHA256: setFingerprintSHA256, puzzles: puzzles, split: split, seed: seed,
                         similaritySHA256: similaritySHA256, mapReferencePositionsSHA256: mapReferencePositionsSHA256, pairs: pairs.filter { $0.siteSet == siteSet },
                         curves: curves.filter { $0.siteSet == siteSet }, costMatch: costMatch)
    }

    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        return try encoder.encode(self)
    }

    static func read(_ data: Data) throws -> AblationPairPlan {
        let plan = try JSONDecoder().decode(AblationPairPlan.self, from: data)
        guard readableSchemas.contains(plan.schema) else {
            throw AblationError.passFailed("pairs file schema \(plan.schema), this build reads \(readableSchemas.sorted())")
        }
        return plan
    }
}

/// Choosing A10's pairs, nulls and curves from the selection half.
enum AblationPairChoice {
    /// Units ranked by cost considered for chosen pairs, per method.
    static let candidateUnits = 64
    /// Chosen pairs per method and kind (correlated, anticorrelated, unrelated).
    static let pairsPerKind: [AblationPairPlan.Kind: Int] = [.correlated: 34, .anticorrelated: 33, .unrelated: 33]
    /// Units in a cumulative curve.
    static let curveLength = 8
    /// Random-k curves per method.
    static let randomCurves = 9

    struct UnitInfo: Sendable {
        let name: String
        let site: AblationSiteID
        let index: Int?
        let lost: Int
        let gained: Int
        let defined: Bool
        let residualDefined: Bool
        let space: AblationSimilarity.Space
        /// lost − gained: positive costs puzzles.
        var cost: Int { lost - gained }
    }

    /// Whether a unit may be paired: a single channel or hidden unit of a
    /// select site whose policy effect is defined (input planes, whole
    /// sites, groups, value-only and Engram weight-masked units are not
    /// paired).
    static func pairable(_ unit: UnitInfo) -> Bool {
        guard unit.index != nil, unit.space == .policy, unit.defined, unit.residualDefined else { return false }
        switch unit.site {
        case .inputPlanes, .engramRows, .engramContribution, .engramGate, .blockSE: return false
        default: return true
        }
    }

    /// One method's chosen pairs, nulls and curves. `units` and `residual`
    /// (n × n) come from the method's selection-half similarity file.
    static func choose(method: String, units: [UnitInfo], residual: [Float], raw: [Float], seed: UInt64) throws
        -> (pairs: [AblationPairPlan.Pair], curves: [AblationPairPlan.Curve]) {
        let n = units.count
        let ranked = units.indices.filter { pairable(units[$0]) }
            .sorted { units[$0].cost > units[$1].cost || (units[$0].cost == units[$1].cost && units[$0].name < units[$1].name) }
        let candidates = Array(ranked.prefix(candidateUnits))
        var candidatePairs: [(Int, Int, Float)] = []
        for (x, a) in candidates.enumerated() {
            for b in candidates[(x + 1)...] {
                let r = residual[a * n + b]
                if r.isFinite { candidatePairs.append((min(a, b), max(a, b), r)) }
            }
        }
        func key(_ pair: (Int, Int, Float)) -> String { "\(pair.0)-\(pair.1)" }
        var taken: Set<String> = []
        var chosen: [(Int, Int, AblationPairPlan.Kind)] = []
        func take(_ ordered: [(Int, Int, Float)], kind: AblationPairPlan.Kind) {
            var count = 0
            for pair in ordered where count < pairsPerKind[kind, default: 0] && taken.insert(key(pair)).inserted {
                chosen.append((pair.0, pair.1, kind))
                count += 1
            }
        }
        // Ties broken by unit order, so the choice is deterministic.
        func tie(_ a: (Int, Int, Float), _ b: (Int, Int, Float)) -> Bool { (a.0, a.1) < (b.0, b.1) }
        take(candidatePairs.sorted { $0.2 > $1.2 || ($0.2 == $1.2 && tie($0, $1)) }, kind: .correlated)
        take(candidatePairs.sorted { $0.2 < $1.2 || ($0.2 == $1.2 && tie($0, $1)) }, kind: .anticorrelated)
        take(candidatePairs.sorted { abs($0.2) < abs($1.2) || (abs($0.2) == abs($1.2) && tie($0, $1)) }, kind: .unrelated)

        func pair(_ a: Int, _ b: Int, _ kind: AblationPairPlan.Kind) -> AblationPairPlan.Pair {
            let (first, second) = canonicalOrder(a, b, units: units)
            let r = residual[first * n + second], rr = raw[first * n + second]
            return AblationPairPlan.Pair(
                a: units[first].name, b: units[second].name, method: method, kind: kind,
                siteSet: AblationSiteSet([units[first].site, units[second].site]).description,
                rawR: rr.isFinite ? rr : nil, residualR: r.isFinite ? r : nil)
        }
        var pairs = chosen.map { pair($0.0, $0.1, $0.2) }

        // Nulls: per site set of the chosen pairs, as many random pairs from
        // the same sites (each unit from its own site's pairable units).
        var random = SplitMix64(seed: seed)
        var bySiteSet: [String: [(AblationSiteID, AblationSiteID)]] = [:]
        for (a, b, _) in chosen {
            let sites = (units[a].site, units[b].site)
            bySiteSet[AblationSiteSet([sites.0, sites.1]).description, default: []].append(sites)
        }
        let pairableBySite = Dictionary(grouping: units.indices.filter { pairable(units[$0]) }, by: { units[$0].site })
        var takenNames = Set(pairs.map { "\($0.a)|\($0.b)" })
        for siteSet in bySiteSet.keys.sorted() {
            guard let entries = bySiteSet[siteSet], let sites = entries.first else { continue }
            let poolA = pairableBySite[sites.0] ?? [], poolB = pairableBySite[sites.1] ?? []
            var made = 0
            var attempts = 0
            while made < entries.count && attempts < entries.count * 1_000 && !poolA.isEmpty && !poolB.isEmpty {
                attempts += 1
                let a = poolA[Int(random.next() % UInt64(poolA.count))]
                let b = poolB[Int(random.next() % UInt64(poolB.count))]
                guard a != b else { continue }
                let candidate = pair(a, b, .null)
                guard takenNames.insert("\(candidate.a)|\(candidate.b)").inserted else { continue }
                pairs.append(candidate)
                made += 1
            }
        }

        // Every kind and every site set's nulls complete: a short choice is
        // refused, never published.
        for (kind, wanted) in pairsPerKind {
            let made = chosen.filter { $0.2 == kind }.count
            guard made == wanted else {
                throw AblationError.passFailed("\(method): \(made) \(kind.rawValue) pairs among the candidates, \(wanted) wanted")
            }
        }
        for (siteSet, entries) in bySiteSet.sorted(by: { $0.key < $1.key }) {
            let wanted = entries.count
            let made = pairs.filter { $0.kind == .null && $0.siteSet == siteSet }.count
            guard made == wanted else {
                throw AblationError.passFailed("\(method): \(made) null pairs for \(siteSet), \(wanted) wanted "
                    + "(too few distinct pairable units there)")
            }
        }

        // Curves: the top curve, then random ones drawing each position's
        // unit from the same site as the top curve's unit there.
        var curves: [AblationPairPlan.Curve] = []
        let top = Array(ranked.prefix(curveLength))
        if top.count == curveLength {
            let siteSet = AblationSiteSet(top.map { units[$0].site }).description
            curves.append(.init(id: "top-\(method)", method: method, kind: .top, units: top.map { units[$0].name }, siteSet: siteSet))
            let topSet = Set(top)
            for r in 0..<randomCurves {
                var drawn: [Int] = []
                for position in top {
                    let pool = (pairableBySite[units[position].site] ?? []).filter { !topSet.contains($0) && !drawn.contains($0) }
                    guard !pool.isEmpty else { break }
                    drawn.append(pool[Int(random.next() % UInt64(pool.count))])
                }
                guard drawn.count == curveLength else {
                    throw AblationError.passFailed("\(method): random curve \(r) could not draw \(curveLength) units from "
                        + "the top curve's sites")
                }
                curves.append(.init(id: "random\(r)-\(method)", method: method, kind: .random,
                                    units: drawn.map { units[$0].name }, siteSet: siteSet))
            }
        } else {
            throw AblationError.passFailed("\(method): \(top.count) pairable units, fewer than a \(curveLength)-unit curve")
        }
        return (pairs, curves)
    }
}

extension AblationPairChoice {
    /// A pair's units in canonical order: site build order, then name. One
    /// rule for chosen pairs and every null, so a pair has one arm name.
    static func canonicalOrder(_ a: Int, _ b: Int, units: [UnitInfo]) -> (Int, Int) {
        units[a].site < units[b].site || (units[a].site == units[b].site && units[a].name < units[b].name) ? (a, b) : (b, a)
    }

    /// The default relative cost tolerance (`CostTolerance.relative`).
    static let defaultRelativeCostTolerance = 0.25
    /// The absolute floor of the tolerance, in puzzles: a band of at least a
    /// few puzzles for a chosen unit of small cost, where a relative band
    /// alone would hold only units of exactly its cost.
    static let minimumCostTolerancePuzzles = 10
    /// The default number of cost-matched nulls drawn per chosen pair.
    static let defaultCostMatchedNullsPerChosenPair = 3

    /// When a unit's single-unit cost matches a chosen unit's: within
    /// `relative` × the chosen unit's |cost|, and never tighter than
    /// `minimumPuzzles`. The cost is the one the choice ranks by
    /// (`UnitInfo.cost`: lost − gained on the selection half).
    struct CostTolerance: Equatable, Sendable {
        let relative: Double
        let minimumPuzzles: Int

        /// Whether `candidateCost` lies in the band around `chosenCost`
        /// (both ends inclusive).
        func admits(candidateCost: Int, chosenCost: Int) -> Bool {
            let band = max(relative * Double(abs(chosenCost)), Double(minimumPuzzles))
            return Double(abs(candidateCost - chosenCost)) <= band
        }

        /// The rule as recorded in `pairs.json`.
        var recordedRule: String {
            "a null pair (x, y) for chosen pair (a, b): x a pairable unit of a's site, y of b's, x ≠ y, neither a nor b; "
                + "|cost(x) − cost(a)| ≤ max(\(relative) × |cost(a)|, \(minimumPuzzles)) and likewise y against b, where "
                + "cost = lost − gained on the selection half; never a pair already in the plan; drawn uniformly without "
                + "replacement from the matching pairs"
        }
    }

    /// One method's cost-matched nulls: for each chosen pair of `pairs` (in
    /// plan order), up to `nullsPerChosenPair` distinct random pairs whose
    /// units each match the chosen pair's unit of the same site in cost
    /// (`tolerance`), from the same two sites (so the same instrumented
    /// network) and method, excluding the chosen pair's own units and every
    /// pair already in the plan or drawn before. `units`, `residual` and
    /// `raw` are the method's selection-half similarity file (the same input
    /// `choose` read). Draws come from the method's own named stream under
    /// `seed`, never the system generator, so a plan is reproducible and the
    /// plain nulls and curves are unchanged by these draws.
    ///
    /// A chosen pair with fewer matching candidates than wanted gets every
    /// one there is, and its entry records the count (never a silent short
    /// draw); a method where no chosen pair has any match is refused, since
    /// its chosen pairs would have no cost-matched comparison at all.
    static func costMatchedNulls(method: String, units: [UnitInfo], residual: [Float], raw: [Float],
                                 pairs: [AblationPairPlan.Pair], tolerance: CostTolerance, nullsPerChosenPair: Int,
                                 seed: UInt64) throws
        -> (nulls: [AblationPairPlan.Pair], entries: [AblationPairPlan.CostMatch.Entry]) {
        guard nullsPerChosenPair > 0 else {
            throw AblationError.passFailed("\(method): cost-matched nulls per chosen pair must be positive")
        }
        let n = units.count
        guard residual.count == n * n, raw.count == n * n else {
            throw AblationError.passFailed("\(method): matrices of \(residual.count) and \(raw.count) values for \(n) units")
        }
        var indexByName: [String: Int] = [:]
        for (index, unit) in units.enumerated() {
            guard indexByName.updateValue(index, forKey: unit.name) == nil else {
                throw AblationError.passFailed("\(method): unit \(unit.name) appears twice in the similarity file")
            }
        }
        let pairableBySite = Dictionary(grouping: units.indices.filter { pairable(units[$0]) }, by: { units[$0].site })
        var generator = DCMRandomStreams(masterSeed: seed).generator(.ablationCostMatchedNull(method: method))
        let methodPairs = pairs.filter { $0.method == method }
        var taken = Set(methodPairs.map { "\($0.a)|\($0.b)" })
        var nulls: [AblationPairPlan.Pair] = []
        var entries: [AblationPairPlan.CostMatch.Entry] = []
        for chosen in methodPairs where chosen.kind.isChosen {
            guard let a = indexByName[chosen.a], let b = indexByName[chosen.b] else {
                throw AblationError.passFailed("\(method): chosen pair \(chosen.armName) names a unit not in the similarity file")
            }
            func band(around unit: Int) -> [Int] {
                (pairableBySite[units[unit].site] ?? []).filter { candidate in
                    candidate != a && candidate != b
                        && tolerance.admits(candidateCost: units[candidate].cost, chosenCost: units[unit].cost)
                }
            }
            // Every distinct matching pair, in unit order (deterministic
            // before the draw); a within-site pair can arise from either
            // band, so pairs are kept by canonical name.
            var candidates: [(Int, Int)] = []
            var seen: Set<String> = []
            let bandB = band(around: b)
            for x in band(around: a) {
                for y in bandB where x != y {
                    let (first, second) = canonicalOrder(x, y, units: units)
                    let name = "\(units[first].name)|\(units[second].name)"
                    guard !taken.contains(name), seen.insert(name).inserted else { continue }
                    candidates.append((first, second))
                }
            }
            // Uniform draw without replacement: a partial Fisher–Yates shuffle.
            let drawn = min(nullsPerChosenPair, candidates.count)
            for i in 0..<drawn {
                candidates.swapAt(i, i + generator.nextBounded(candidates.count - i))
                let (first, second) = candidates[i]
                let r = residual[first * n + second], rr = raw[first * n + second]
                let null = AblationPairPlan.Pair(
                    a: units[first].name, b: units[second].name, method: method, kind: .costMatchedNull,
                    siteSet: AblationSiteSet([units[first].site, units[second].site]).description,
                    rawR: rr.isFinite ? rr : nil, residualR: r.isFinite ? r : nil, matchedTo: chosen.armName)
                taken.insert("\(null.a)|\(null.b)")
                nulls.append(null)
            }
            entries.append(.init(pair: chosen.armName, method: method, costA: units[a].cost, costB: units[b].cost,
                                 candidates: candidates.count, drawn: drawn))
        }
        guard !entries.isEmpty else { throw AblationError.passFailed("\(method): no chosen pair to match") }
        guard !nulls.isEmpty else {
            throw AblationError.passFailed("\(method): no chosen pair has a cost-matched null within the tolerance "
                + "(\(tolerance.relative) relative, \(tolerance.minimumPuzzles) puzzles)")
        }
        return (nulls, entries)
    }
}

/// The interaction of two removals on the evaluation half (A10
/// "Interaction"). Damage is measured so that larger is worse on both
/// scales: Δ NLL = arm − intact (NLL of the right move), Δ margin = intact
/// margin − arm's frozen margin (against the intact pass's rival, F2). The
/// interaction I = Δ_AB − Δ_A − Δ_B, per puzzle. Units on disjoint paths can
/// still interact through the softmax's shared denominator, so I ≠ 0 alone
/// is no evidence of a shared circuit; both scales are reported, and each
/// chosen pair beside the random pairs of its own sites and method.
enum AblationInteraction {
    struct Moments: Codable, Equatable, Sendable {
        let n: Int
        let mean: Double
        let sd: Double
        /// Standard error of the mean.
        let se: Double
    }

    static func moments(_ values: [Double]) -> Moments? {
        guard values.count >= 2 else { return nil }
        let n = Double(values.count)
        let mean = values.reduce(0, +) / n
        let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (n - 1)
        return Moments(n: values.count, mean: mean, sd: variance.squareRoot(), se: (variance / n).squareRoot())
    }

    /// The NLL the probe stores at its probability floor
    /// (`ProbeBookmoveNLL.probabilityFloor`): a stored NLL at or above it is
    /// not the true one.
    static let nllFloor = Float(ProbeBookmoveNLL.nats(expectedProb: 0))

    /// Per-puzzle interactions on `rows`: NLL for rows where no arm sits at
    /// the NLL floor (there the stored NLL is clipped, and an interaction on
    /// clipped values is not the unbounded one A10 asks for), margin for rows
    /// where all four margins are finite (a puzzle without a rival has none).
    static func perPuzzle(intact: AblationPassRecord, a: AblationPassRecord, b: AblationPassRecord,
                          ab: AblationPassRecord, rows: [Int]) throws -> (nll: [Double], margin: [Double]) {
        guard let intactMargin = intact.frozenMargin, let marginA = a.frozenMargin, let marginB = b.frozenMargin,
              let marginAB = ab.frozenMargin else {
            throw AblationError.passFailed("an arm has no margin block (schema-1 records cannot give margin interactions)")
        }
        var nll: [Double] = []
        var margin: [Double] = []
        nll.reserveCapacity(rows.count)
        for i in rows {
            let base = Double(intact.nll[i])
            if [intact.nll[i], a.nll[i], b.nll[i], ab.nll[i]].allSatisfy({ $0 < nllFloor }) {
                nll.append((Double(ab.nll[i]) - base) - (Double(a.nll[i]) - base) - (Double(b.nll[i]) - base))
            }
            let m0 = Double(intactMargin[i])
            let values = [Double(marginA[i]), Double(marginB[i]), Double(marginAB[i])]
            guard m0.isFinite, values.allSatisfy(\.isFinite) else { continue }
            margin.append((m0 - values[2]) - (m0 - values[0]) - (m0 - values[1]))
        }
        return (nll, margin)
    }

    /// One category's solve changes against independence:
    /// expected P(lost under A+B) = 1 − (1 − p_A)(1 − p_B), over the puzzles
    /// the intact pass solved. On solve bits interactions are fake by
    /// construction (a puzzle is lost only once), so only this comparison is
    /// made. A category with fewer than `AblationSummary.minimumCellPuzzles`
    /// intact-solved puzzles shows its counts only (ST4): both rates are null.
    struct CategoryIndependence: Codable, Equatable, Sendable {
        let category: String
        let intactSolved: Int
        let lostA: Int
        let lostB: Int
        let lostAB: Int
        let expectedLostRateAB: Double?
        let observedLostRateAB: Double?

        /// Null rates are written as JSON null, never left out, so a reader
        /// sees the small-group rule applied rather than a missing field.
        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(category, forKey: .category)
            try c.encode(intactSolved, forKey: .intactSolved)
            try c.encode(lostA, forKey: .lostA)
            try c.encode(lostB, forKey: .lostB)
            try c.encode(lostAB, forKey: .lostAB)
            try c.encode(expectedLostRateAB, forKey: .expectedLostRateAB)
            try c.encode(observedLostRateAB, forKey: .observedLostRateAB)
        }
    }

    static func independence(intact: AblationPassRecord, a: AblationPassRecord, b: AblationPassRecord, ab: AblationPassRecord,
                             rows: [Int], categories: [String]) -> [CategoryIndependence] {
        var groups: [String: [Int]] = [:]
        for i in rows where intact.solved[i] != 0 { groups[categories[i], default: []].append(i) }
        return groups.keys.sorted().compactMap { category in
            guard let members = groups[category], !members.isEmpty else { return nil }
            let lostA = members.filter { a.solved[$0] == 0 }.count
            let lostB = members.filter { b.solved[$0] == 0 }.count
            let lostAB = members.filter { ab.solved[$0] == 0 }.count
            guard members.count >= AblationSummary.minimumCellPuzzles else {
                return CategoryIndependence(category: category, intactSolved: members.count, lostA: lostA, lostB: lostB,
                                            lostAB: lostAB, expectedLostRateAB: nil, observedLostRateAB: nil)
            }
            let total = Double(members.count)
            let pA = Double(lostA) / total, pB = Double(lostB) / total
            return CategoryIndependence(category: category, intactSolved: members.count, lostA: lostA, lostB: lostB,
                                        lostAB: lostAB, expectedLostRateAB: 1 - (1 - pA) * (1 - pB),
                                        observedLostRateAB: Double(lostAB) / total)
        }
    }

    /// A chosen pair beside its nulls: the mid-rank percentile of its mean I
    /// among the null pairs' mean I, and the nulls' mean and sd.
    struct NullComparison: Codable, Equatable, Sendable {
        let nulls: Int
        let percentile: Double
        let nullMean: Double
        let nullSD: Double
    }

    static func compare(_ value: Double, toNulls nulls: [Double]) -> NullComparison? {
        guard !nulls.isEmpty else { return nil }
        let below = nulls.filter { $0 < value }.count, equal = nulls.filter { $0 == value }.count
        let mean = nulls.reduce(0, +) / Double(nulls.count)
        let variance = nulls.count > 1
            ? nulls.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(nulls.count - 1) : 0
        return NullComparison(nulls: nulls.count, percentile: 100 * (Double(below) + Double(equal) / 2) / Double(nulls.count),
                              nullMean: mean, nullSD: variance.squareRoot())
    }
}

/// Every arm a pair run measures, by the network it runs on: per pair the
/// single arms A and B and the pair arm A+B, per curve the arms k = 1…n, all
/// on the network of the pair's (curve's) site set, so a comparison's arms
/// always share one network and its one intact pass. An arm two pairs share
/// on the same network (same name and method) is listed once.
enum AblationPairArms {
    struct Arm: Equatable, Sendable {
        let name: String
        /// The units the arm removes.
        let units: [String]
        let method: String
        /// `single`, `pair` or `curve`.
        let role: String
        /// The curve and k of a curve arm.
        let curve: String?
        let k: Int?
    }

    /// Refuses two arms of one name and method on one network that remove
    /// different units (they would share one record).
    static func arms(of plan: AblationPairPlan) throws -> [String: [Arm]] {
        var out: [String: [Arm]] = [:]
        func add(_ siteSet: String, _ arm: Arm) throws {
            if let existing = out[siteSet, default: []].first(where: { $0.name == arm.name && $0.method == arm.method }) {
                guard existing.units == arm.units else {
                    throw AblationError.passFailed("arm \(arm.name) \(arm.method) on \(siteSet) removes \(existing.units) "
                        + "and \(arm.units)")
                }
                return
            }
            out[siteSet, default: []].append(arm)
        }
        for pair in plan.pairs {
            try add(pair.siteSet, Arm(name: pair.a, units: [pair.a], method: pair.method, role: "single", curve: nil, k: nil))
            try add(pair.siteSet, Arm(name: pair.b, units: [pair.b], method: pair.method, role: "single", curve: nil, k: nil))
            try add(pair.siteSet, Arm(name: pair.armName, units: [pair.a, pair.b], method: pair.method, role: "pair",
                                  curve: nil, k: nil))
        }
        for curve in plan.curves {
            for k in stride(from: 1, through: curve.units.count, by: 1) {
                try add(curve.siteSet, Arm(name: curve.armName(k: k), units: Array(curve.units.prefix(k)), method: curve.method,
                                       role: "curve", curve: curve.id, k: k))
            }
        }
        return out
    }
}
