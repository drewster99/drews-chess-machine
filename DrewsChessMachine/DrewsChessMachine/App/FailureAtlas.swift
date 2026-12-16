import Foundation
import os

/// The failure atlas (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// A2): puzzles the lineage never solved or forgot, clustered by board labels
/// (`BoardConceptLabels`) and by the move the network played instead, with
/// each cluster set against rating-matched solved puzzles so a cluster cannot
/// just be "hard puzzles".
///
/// Method: k-medoids on Gower distance, k chosen by mean silhouette. Clusters
/// are fitted on a seeded sample (a full distance matrix over tens of
/// thousands of puzzles is gigabytes) and every puzzle is assigned to its
/// nearest medoid. Stability: the clustered puzzles are split into two
/// disjoint halves by a seeded hash of the puzzle ID, k-medoids is fitted on
/// each half at the chosen k, every clustered puzzle (the common evaluation
/// set) is assigned to its nearest medoid of each fit, and the adjusted Rand
/// index (ARI) between those two assignments of the same puzzles is the
/// stability, over `stabilitySplits` seeded splits.
enum FailureAtlas {
    static let maximumK = 10
    static let fitSampleSize = 2_000
    static let stabilitySplits = 20
    static let stableARI = 0.5
    static let ratingMatchWindow = 100

    // MARK: - The move played instead

    /// How the played (wrong) move relates to the right move.
    enum PlayedInstead: String, CaseIterable, Sendable, Codable {
        case missedUnderpromotion = "missed_underpromotion"
        case samePieceWrongSquare = "same_piece_wrong_square"
        case wrongPieceSameTarget = "wrong_piece_same_target"
        case captureInsteadOfQuiet = "capture_instead_of_quiet"
        case checkInsteadOfQuiet = "check_instead_of_quiet"
        case other
    }

    /// The first matching kind, in the enum's order. Each label means what
    /// its name says: "wrong square" needs another destination (a move from
    /// and to the right squares differs only in its promotion piece, which is
    /// `other` unless it missed an underpromotion), "wrong piece" another
    /// origin, and "instead of quiet" a right move with no move type at all
    /// (`MoveTypes.quiet`: no capture, check, promotion, castling or en
    /// passant), not merely one lacking the played move's type.
    static func playedInstead(played: ChessMove, right: ChessMove, labels: BoardConceptLabels) throws -> PlayedInstead {
        let playedTypes = try labels.moveTypes(played)
        let rightTypes = try labels.moveTypes(right)
        let sameOrigin = played.fromRow == right.fromRow && played.fromCol == right.fromCol
        let sameTarget = played.toRow == right.toRow && played.toCol == right.toCol
        if rightTypes.contains(.underpromotion), !playedTypes.contains(.underpromotion) { return .missedUnderpromotion }
        if sameOrigin, !sameTarget { return .samePieceWrongSquare }
        if sameTarget, !sameOrigin { return .wrongPieceSameTarget }
        let rightIsQuiet = rightTypes == .quiet
        if rightIsQuiet, playedTypes.contains(.capture) { return .captureInsteadOfQuiet }
        if rightIsQuiet, playedTypes.contains(.check) { return .checkInsteadOfQuiet }
        return .other
    }

    // MARK: - Features and Gower distance

    /// One puzzle's features as labelled: categorical values (compared equal
    /// / not) and numeric values (compared by |a − b| over the feature's range).
    struct LabelledFeatures: Sendable, Equatable {
        let categorical: [String]
        let numeric: [Double]
    }

    /// `LabelledFeatures` with each categorical value replaced by its code
    /// (`encode`), so a distance compares integers: the stability fits
    /// compute tens of millions of distances.
    struct Features: Sendable, Equatable {
        let categorical: [Int]
        let numeric: [Double]
    }

    /// Codes each categorical column's values in order of first appearance.
    static func encode(_ labelled: [LabelledFeatures]) -> (features: [Features], codebooks: [[String]]) {
        let columns = labelled.first?.categorical.count ?? 0
        var codebooks = [[String]](repeating: [], count: columns)
        var codes = [[String: Int]](repeating: [:], count: columns)
        let features = labelled.map { item in
            Features(categorical: item.categorical.enumerated().map { column, value in
                if let code = codes[column][value] { return code }
                let code = codebooks[column].count
                codes[column][value] = code
                codebooks[column].append(value)
                return code
            }, numeric: item.numeric)
        }
        return (features, codebooks)
    }

    static let categoricalNames = ["phase", "category", "played_instead", "right_move_type", "in_check"]
    static let numericNames = ["legal_moves", "material_lead", "mover_hanging", "opponent_hanging", "mover_pinned",
                               "opponent_pinned", "mover_king_ring_attacked", "opponent_king_ring_attacked",
                               "mover_passed_pawns", "opponent_passed_pawns", "mobility_difference"]

    static func features(labels: BoardConceptLabels, category: String, played: PlayedInstead, right: ChessMove) throws
        -> LabelledFeatures {
        let mover = labels.moverSide, opponent = labels.opponentSide
        let rightType = try labels.moveTypes(right).names.joined(separator: "+")
        return LabelledFeatures(
            categorical: [labels.phaseLabel, category, played.rawValue, rightType, labels.inCheck ? "check" : "no_check"],
            numeric: [Double(labels.legalMoves.count), Double(labels.material.lead(for: labels.mover)),
                      Double(mover.hanging.nonzeroBitCount), Double(opponent.hanging.nonzeroBitCount),
                      Double(mover.pinned.nonzeroBitCount), Double(opponent.pinned.nonzeroBitCount),
                      Double(mover.kingRingAttacked.nonzeroBitCount), Double(opponent.kingRingAttacked.nonzeroBitCount),
                      Double(mover.passedPawns.nonzeroBitCount), Double(opponent.passedPawns.nonzeroBitCount),
                      Double(mover.mobility - opponent.mobility)])
    }

    /// Gower distance over a fixed feature layout: the mean, over features,
    /// of a categorical mismatch (0 / 1) or |a − b| / range (0 when the
    /// feature is constant).
    struct Gower: Sendable {
        let ranges: [Double]

        init(_ population: [Features]) {
            guard let first = population.first else { ranges = []; return }
            var low = first.numeric, high = first.numeric
            for item in population {
                for j in item.numeric.indices {
                    low[j] = min(low[j], item.numeric[j])
                    high[j] = max(high[j], item.numeric[j])
                }
            }
            ranges = zip(low, high).map { $1 - $0 }
        }

        // `while` loops throughout the atlas's inner loops: the stability
        // fits compute tens of millions of distances, and in an unoptimized
        // build a range loop steps a generic iterator per element.
        func distance(_ a: Features, _ b: Features) -> Double {
            var total = 0.0
            var j = 0
            while j < a.categorical.count {
                if a.categorical[j] != b.categorical[j] { total += 1 }
                j += 1
            }
            j = 0
            while j < a.numeric.count {
                if ranges[j] > 0 { total += abs(a.numeric[j] - b.numeric[j]) / ranges[j] }
                j += 1
            }
            return total / Double(a.categorical.count + a.numeric.count)
        }
    }

    // MARK: - k-medoids

    struct Fit: Sendable, Equatable {
        /// Medoids, as indices into the population fitted.
        let medoids: [Int]
        let cost: Double
    }

    /// k-medoids on a precomputed distance matrix (`distances[i][j]`):
    /// k-medoids++ seeding then alternate assignment and medoid update until
    /// nothing changes, best of `restarts` seeded starts.
    static func kMedoids(distances: [[Double]], k: Int, seed: UInt64, restarts: Int = 5) -> Fit {
        let n = distances.count
        precondition(k >= 1 && k <= n, "k must be in 1...n")
        var random = SplitMix64(seed: seed)
        var best: Fit?
        for _ in 0..<restarts {
            // Seeding: the first medoid uniformly, each next one with
            // probability proportional to its squared distance to the nearest.
            var medoids = [Int(random.next() % UInt64(n))]
            while medoids.count < k {
                let weights = (0..<n).map { i in
                    let d = medoids.map { distances[i][$0] }.min() ?? 0
                    return d * d
                }
                let total = weights.reduce(0, +)
                if total <= 0 {
                    // Every remaining point sits on a medoid; take the first
                    // non-medoid so k medoids still exist.
                    guard let free = (0..<n).first(where: { !medoids.contains($0) }) else { break }
                    medoids.append(free)
                    continue
                }
                var target = Double(random.next() % (1 << 53)) / Double(1 << 53) * total
                var chosen = n - 1
                for i in 0..<n {
                    target -= weights[i]
                    if target <= 0 { chosen = i; break }
                }
                if !medoids.contains(chosen) { medoids.append(chosen) }
            }
            var changed = true
            var iterations = 0
            while changed && iterations < 100 {
                changed = false
                iterations += 1
                let assignment = assign(distances: distances, medoids: medoids)
                for c in medoids.indices {
                    let members = (0..<n).filter { assignment[$0] == c }
                    // The member with the least total distance to the others.
                    func cost(_ center: Int) -> Double {
                        let row = distances[center]
                        var total = 0.0, m = 0
                        while m < members.count { total += row[members[m]]; m += 1 }
                        return total
                    }
                    var center = medoids[c]
                    var centerCost = cost(center)
                    var m = 0
                    while m < members.count {
                        let candidateCost = cost(members[m])
                        if candidateCost < centerCost { center = members[m]; centerCost = candidateCost }
                        m += 1
                    }
                    if center != medoids[c] { medoids[c] = center; changed = true }
                }
            }
            let assignment = assign(distances: distances, medoids: medoids)
            let cost = (0..<n).reduce(0) { $0 + distances[$1][medoids[assignment[$1]]] }
            if let current = best, current.cost <= cost { continue }
            best = Fit(medoids: medoids, cost: cost)
        }
        guard let best else { preconditionFailure("restarts must be at least 1") }
        return best
    }

    /// Each point's nearest medoid (index into `medoids`; ties to the first).
    static func assign(distances: [[Double]], medoids: [Int]) -> [Int] {
        distances.indices.map { i in
            var bestCluster = 0
            for c in medoids.indices.dropFirst() where distances[i][medoids[c]] < distances[i][medoids[bestCluster]] {
                bestCluster = c
            }
            return bestCluster
        }
    }

    /// Mean silhouette of an assignment (a cluster of one point scores 0).
    static func silhouette(distances: [[Double]], assignment: [Int], k: Int) -> Double {
        let n = distances.count
        guard k > 1, n > 1 else { return 0 }
        var total = 0.0
        for i in 0..<n {
            var sums = [Double](repeating: 0, count: k)
            var counts = [Int](repeating: 0, count: k)
            let row = distances[i]
            var j = 0
            while j < n {
                if j != i {
                    sums[assignment[j]] += row[j]
                    counts[assignment[j]] += 1
                }
                j += 1
            }
            let own = assignment[i]
            guard counts[own] > 0 else { continue }
            let a = sums[own] / Double(counts[own])
            let b = (0..<k).filter { $0 != own && counts[$0] > 0 }.map { sums[$0] / Double(counts[$0]) }.min()
            guard let b else { continue }
            // a == b == 0 (the point's own cluster and its nearest other
            // cluster both hold only copies of it, common with discrete
            // features) scores 0 by the silhouette's definition; dividing
            // would make NaN, and one NaN poisons every k's comparison.
            let scale = max(a, b)
            total += scale > 0 ? (b - a) / scale : 0
        }
        return total / Double(n)
    }

    /// Adjusted Rand index of two labelings of the same points.
    static func adjustedRandIndex(_ a: [Int], _ b: [Int]) -> Double {
        precondition(a.count == b.count, "two labelings of the same points")
        let n = a.count
        guard n > 1 else { return 1 }
        var table: [Int: [Int: Int]] = [:]
        var rows: [Int: Int] = [:], columns: [Int: Int] = [:]
        for i in 0..<n {
            table[a[i], default: [:]][b[i], default: 0] += 1
            rows[a[i], default: 0] += 1
            columns[b[i], default: 0] += 1
        }
        func pairs(_ x: Int) -> Double { Double(x) * Double(x - 1) / 2 }
        let index = table.values.flatMap(\.values).reduce(0) { $0 + pairs($1) }
        let rowPairs = rows.values.reduce(0) { $0 + pairs($1) }
        let columnPairs = columns.values.reduce(0) { $0 + pairs($1) }
        let expected = rowPairs * columnPairs / pairs(n)
        let maximum = (rowPairs + columnPairs) / 2
        guard maximum != expected else { return 1 }
        return (index - expected) / (maximum - expected)
    }

    // MARK: - Fitting a population

    /// A seeded sample of at most `fitSampleSize` of `indices` (all when fewer).
    static func sample(_ indices: [Int], seed: UInt64) -> [Int] {
        guard indices.count > fitSampleSize else { return indices }
        var random = SplitMix64(seed: seed)
        var pool = indices
        for i in 0..<fitSampleSize {
            let j = i + Int(random.next() % UInt64(pool.count - i))
            pool.swapAt(i, j)
        }
        return Array(pool.prefix(fitSampleSize))
    }

    /// Every pairwise distance (`Gower.distance`, the same terms in the same
    /// order), rows computed in parallel over flat copies of the features: in
    /// an unoptimized build, reading each item's arrays per pair dominated the
    /// stability fits.
    static func distanceMatrix(_ items: [Features], gower: Gower) -> [[Double]] {
        let n = items.count
        guard let first = items.first else { return [] }
        let categoricalCount = first.categorical.count, numericCount = first.numeric.count
        let categorical = items.flatMap(\.categorical)
        let numeric = items.flatMap(\.numeric)
        let ranges = gower.ranges
        let featureCount = Double(categoricalCount + numericCount)
        let rows = OSAllocatedUnfairLock<[[Double]]>(initialState: [[Double]](repeating: [], count: n))
        DispatchQueue.concurrentPerform(iterations: n) { i in
            var row = [Double](repeating: 0, count: n)
            categorical.withUnsafeBufferPointer { cat in
                numeric.withUnsafeBufferPointer { num in
                    ranges.withUnsafeBufferPointer { range in
                        row.withUnsafeMutableBufferPointer { out in
                            var j = 0
                            while j < n {
                                if j != i {
                                    var total = 0.0
                                    var f = 0
                                    while f < categoricalCount {
                                        if cat[i * categoricalCount + f] != cat[j * categoricalCount + f] { total += 1 }
                                        f += 1
                                    }
                                    f = 0
                                    while f < numericCount {
                                        if range[f] > 0 {
                                            total += abs(num[i * numericCount + f] - num[j * numericCount + f]) / range[f]
                                        }
                                        f += 1
                                    }
                                    out[j] = total / featureCount
                                }
                                j += 1
                            }
                        }
                    }
                }
            }
            let finished = row
            rows.withLock { $0[i] = finished }
        }
        return rows.withLock { $0 }
    }

    /// Medoids (as `Features`) fitted on a sample of `indices` of `population`.
    static func fitMedoids(population: [Features], indices: [Int], k: Int, gower: Gower, seed: UInt64) -> [Features] {
        let chosen = sample(indices, seed: seed)
        let items = chosen.map { population[$0] }
        let fit = kMedoids(distances: distanceMatrix(items, gower: gower), k: min(k, items.count), seed: seed)
        return fit.medoids.map { items[$0] }
    }

    /// Each item's nearest medoid.
    static func nearest(_ items: [Features], medoids: [Features], gower: Gower) -> [Int] {
        // Items in parallel (every stability split assigns the whole
        // population twice); ties go to the first medoid.
        let assigned = OSAllocatedUnfairLock<[Int]>(initialState: [Int](repeating: 0, count: items.count))
        DispatchQueue.concurrentPerform(iterations: items.count) { i in
            var best = 0
            var bestDistance = Double.infinity
            var c = 0
            while c < medoids.count {
                let d = gower.distance(items[i], medoids[c])
                if d < bestDistance { bestDistance = d; best = c }
                c += 1
            }
            let chosen = best
            assigned.withLock { $0[i] = chosen }
        }
        return assigned.withLock { $0 }
    }

    /// The k (2…`maximumK`, at most the sample size − 1) with the highest
    /// mean silhouette on a seeded sample, and every k's silhouette.
    static func chooseK(population: [Features], gower: Gower, seed: UInt64) -> (k: Int, silhouettes: [Int: Double]) {
        let chosen = sample(Array(population.indices), seed: seed)
        let items = chosen.map { population[$0] }
        let distances = distanceMatrix(items, gower: gower)
        var silhouettes: [Int: Double] = [:]
        let upper = min(maximumK, items.count - 1)
        guard upper >= 2 else { return (1, [:]) }
        for k in 2...upper {
            let fit = kMedoids(distances: distances, k: k, seed: seed &+ UInt64(k))
            silhouettes[k] = silhouette(distances: distances, assignment: assign(distances: distances, medoids: fit.medoids), k: k)
        }
        // Highest silhouette; ties to the smaller k. `silhouettes` holds
        // every k in 2...upper, so the scan starts from a real entry.
        var bestK = 2
        for k in 3...max(3, upper) where k <= upper {
            if let value = silhouettes[k], let current = silhouettes[bestK], value > current { bestK = k }
        }
        return (bestK, silhouettes)
    }

    /// Stability at `k`: per seeded split of the population into two halves
    /// by `hashKey(seed, i)`, the ARI between the nearest-medoid assignments
    /// of every item under each half's fit; nil for a split where a half has
    /// fewer than `k` items (it cannot be fitted at k, and fitting it at a
    /// smaller k would report another clustering's stability).
    static func stability(population: [Features], k: Int, gower: Gower, seeds: [UInt64],
                          hashKey: (UInt64, Int) -> UInt64) -> [Double?] {
        seeds.map { seed in
            let halves = population.indices.reduce(into: ([Int](), [Int]())) { halves, i in
                if hashKey(seed, i) & 1 == 0 { halves.0.append(i) } else { halves.1.append(i) }
            }
            guard halves.0.count >= k, halves.1.count >= k else { return nil }
            let first = fitMedoids(population: population, indices: halves.0, k: k, gower: gower, seed: seed &+ 1)
            let second = fitMedoids(population: population, indices: halves.1, k: k, gower: gower, seed: seed &+ 2)
            return adjustedRandIndex(nearest(population, medoids: first, gower: gower),
                                     nearest(population, medoids: second, gower: gower))
        }
    }

    /// A 64-bit seeded hash of a puzzle ID (FNV-1a over the seed's bytes and
    /// the ID's), for split assignment that depends only on the ID and seed.
    static func splitHash(seed: UInt64, id: String) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        withUnsafeBytes(of: seed.littleEndian) { bytes in
            for byte in bytes { hash ^= UInt64(byte); hash = hash &* 0x0000_0100_0000_01B3 }
        }
        for byte in id.utf8 { hash ^= UInt64(byte); hash = hash &* 0x0000_0100_0000_01B3 }
        // FNV's low bit alone is weak; fold the high half in.
        return hash ^ (hash >> 29)
    }
}

/// SplitMix64: a small seeded generator for the atlas's samples and seeds,
/// so every fit is reproducible from its seed.
struct SplitMix64: Sendable {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
