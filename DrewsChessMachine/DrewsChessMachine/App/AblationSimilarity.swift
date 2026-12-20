import Accelerate
import CryptoKit
import Foundation
import os

/// How alike two units' ablations are (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// R2): per-puzzle effect vectors, Spearman rank correlation raw and
/// residualized on the run's first principal component, a random-pair
/// baseline, and each site's channel clustering. Written once per run and
/// method as `similarity/<method>.bin` (every puzzle) and, for A10's pair
/// choice, `similarity/<method>.selection.bin` (the selection half only).
///
/// **Effect vectors.** A policy unit's is the per-puzzle Δ NLL of the right
/// move (its pass record minus its site's intact record). The value sites'
/// units (value.conv, value.fc1) leave the policy bit for bit unchanged, so
/// their Δ NLL is identically 0: they are compared in a separate value space
/// on Δv (v = p_win − p_loss). Units of different spaces have no
/// similarity. A vector that is constant (every puzzle the same change) has
/// no rank correlation: "undefined", never 0 or NaN.
///
/// **Why ranks, and why residualized.** Ranks keep the NLL floor's long tail
/// (a few puzzles a unit wrecks) from deciding the correlation. And any
/// damage raises NLL on the same fragile puzzles, so raw correlations mostly
/// rank effect size; regressing each rank vector on the run's first
/// principal component (the shared "fragility" direction) leaves what is
/// specific to the unit.
///
/// **Computation.** Each unit's ranks (average ranks for ties) are centred
/// and scaled to unit length, so a dot product is the Spearman correlation.
/// The vectors go to a scratch file in Float32 (`1.05 GB` for map 4's 3,126
/// zero units on 90,378 puzzles), and the Gram matrix of each space is
/// accumulated in Float64 over blocks of `blockUnits` units and chunks of
/// puzzles with `vDSP_mmulD`, so memory stays at two blocks (≈ 185 MB at 256
/// units of 90,378 puzzles in Float32, plus 32 MB of Float64 chunks), never
/// the whole matrix. The first principal component comes from the Gram
/// matrix itself (power iteration on the unit × unit matrix; the vectors are
/// not centred across units, so the component is the shared direction every
/// damage moves along). With unit-length rows z_i, eigenvector v and
/// eigenvalue λ, unit i's projection on the component is p_i = √λ · v_i and
/// the residual dot products are G_ij − p_i·p_j: no second pass over the
/// vectors.
enum AblationSimilarity {
    static let schema = 1
    static let magic = Data("DCMSIM01".utf8)
    /// Units per Gram block (the plan's "blocks of 256 units").
    static let blockUnits = 256
    /// Puzzles per Float64 chunk of a block product.
    static let chunkPuzzles = 8_192
    /// Random pairs in each space's baseline.
    static let baselinePairs = 10_000
    static let baselineSeed: UInt64 = 0x5249_4D32_4241_5345
    /// Power-iteration limits for the first principal component.
    static let powerIterations = 2_000
    static let powerTolerance = 1e-13

    enum SimilarityError: Error, LocalizedError {
        case invalid(String)
        var errorDescription: String? {
            switch self { case .invalid(let detail): return "similarity: \(detail)" }
        }
    }

    /// Which effect a unit is compared on.
    enum Space: String, Codable, Sendable, CaseIterable {
        /// Per-puzzle Δ NLL of the right move.
        case policy
        /// Per-puzzle Δv, v = p_win − p_loss (value-only units).
        case value
    }

    /// The space a site's units are compared in.
    static func space(of site: AblationSiteID) -> Space {
        switch site {
        case .valueConv, .valueFC1: return .value
        default: return .policy
        }
    }

    /// Which puzzles a similarity is computed on.
    enum PuzzleSubset: String, Codable, Sendable {
        /// Every puzzle of the set.
        case all
        /// A10's selection half (`AblationPuzzleHalf.selection`).
        case selection
    }

    // MARK: - Vectors

    /// `values` rank-transformed (average ranks for ties), centred and
    /// scaled to unit length, or nil when every value is the same (no rank
    /// correlation exists). Non-finite values are refused by the caller.
    static func rankStandardized(_ values: [Float]) -> [Double]? {
        let n = values.count
        guard n >= 2 else { return nil }
        let order = values.indices.sorted { values[$0] < values[$1] || (values[$0] == values[$1] && $0 < $1) }
        var ranks = [Double](repeating: 0, count: n)
        var start = 0
        while start < n {
            var end = start + 1
            while end < n && values[order[end]] == values[order[start]] { end += 1 }
            // Ranks start..<end share their average (1-based ranks).
            let average = Double(start + end + 1) / 2
            for k in start..<end { ranks[order[k]] = average }
            start = end
        }
        let mean = Double(n + 1) / 2
        var norm = 0.0
        for i in 0..<n {
            ranks[i] -= mean
            norm += ranks[i] * ranks[i]
        }
        guard norm > 0 else { return nil }
        let scale = 1 / norm.squareRoot()
        for i in 0..<n { ranks[i] *= scale }
        return ranks
    }

    /// One unit's effect over `puzzles` (record rows), in `space`: its
    /// effect vector and its solve changes.
    static func effect(record: AblationPassRecord, intact: AblationPassRecord, space: Space, puzzles: [Int]) throws -> UnitEffect {
        guard record.classes == 3, intact.classes == 3, record.nll.count == intact.nll.count else {
            throw SimilarityError.invalid("records of different shapes (\(record.nll.count) vs \(intact.nll.count) rows)")
        }
        var out = [Float](repeating: 0, count: puzzles.count)
        var lost = 0
        var gained = 0
        for (k, i) in puzzles.enumerated() {
            if intact.solved[i] != 0 && record.solved[i] == 0 { lost += 1 }
            if intact.solved[i] == 0 && record.solved[i] != 0 { gained += 1 }
            let delta: Float
            switch space {
            case .policy:
                delta = record.nll[i] - intact.nll[i]
            case .value:
                let v = record.value[i * 3] - record.value[i * 3 + 2]
                let v0 = intact.value[i * 3] - intact.value[i * 3 + 2]
                delta = v - v0
            }
            guard delta.isFinite else { throw SimilarityError.invalid("a non-finite effect at row \(i)") }
            out[k] = delta
        }
        return UnitEffect(values: out, lost: lost, gained: gained)
    }

    // MARK: - Gram matrix

    /// A unit's place in the computation.
    struct UnitInput: Sendable {
        let name: String
        let site: AblationSiteID
        let space: Space
    }

    /// One unit's effect on the puzzles compared: its effect vector and its
    /// solve changes against the intact pass (puzzles lost and gained).
    struct UnitEffect: Sendable {
        let values: [Float]
        let lost: Int
        let gained: Int
    }

    /// The result before it is written: per unit its space and whether it is
    /// defined, its solve changes, and the raw and residualized correlations
    /// (n × n, row-major, NaN where either unit is undefined or the units are
    /// in different spaces; 1 on a defined diagonal).
    struct Matrices: Sendable {
        let units: [UnitInput]
        let lost: [Int]
        let gained: [Int]
        let defined: [Bool]
        let residualDefined: [Bool]
        let raw: [Float]
        let residual: [Float]
        /// Per space: λ of the first component, its share of the trace, and
        /// whether power iteration converged.
        let components: [Space: (eigenvalue: Double, share: Double, iterations: Int, converged: Bool)]
    }

    /// Correlations of `units`, whose effect vectors `effect(i)` returns
    /// (each `length` long), with Gram blocks of `blockSize` units. Vectors
    /// are produced a block at a time, in parallel, and staged in a scratch
    /// file under `scratchFolder` that is removed before returning.
    static func compute(units: [UnitInput], length: Int, blockSize: Int = blockUnits, scratchFolder: URL,
                        effect: @Sendable (Int) throws -> UnitEffect) throws -> Matrices {
        let n = units.count
        guard n > 0, length >= 2, blockSize > 0 else {
            throw SimilarityError.invalid("\(n) units of \(length) puzzles (block \(blockSize))")
        }
        // Created exclusively (`FileSafety.createNewFile`: never an existing
        // file or a link), reopened for reading and writing only after its
        // identity is proven the same, and removed only while it still is.
        let scratch = scratchFolder.appendingPathComponent("similarity-\(UUID().uuidString).f32")
        let created = try FileSafety.createNewFile(at: scratch)
        do { try created.handle.close() } catch {
            SessionLogger.shared.log("[SIMILARITY] closing the new scratch file: \(error.localizedDescription)")
        }
        defer {
            do { try FileSafety.removeOwnedItem(at: scratch, identity: created.identity) } catch {
                SessionLogger.shared.log("[SIMILARITY] could not remove the scratch file \(scratch.path): \(error.localizedDescription)")
            }
        }
        let handle = try FileHandle(forUpdating: scratch)
        defer {
            do { try handle.close() } catch {
                SessionLogger.shared.log("[SIMILARITY] closing the scratch file: \(error.localizedDescription)")
            }
        }
        guard try FileSafety.identity(ofOpenFileDescriptor: handle.fileDescriptor, path: scratch.path) == created.identity else {
            throw SimilarityError.invalid("the scratch file \(scratch.path) was replaced after it was created")
        }

        // Every unit's standardized ranks, staged in unit order. A unit with
        // a constant vector is staged as zeros and marked undefined.
        var defined = [Bool](repeating: false, count: n)
        var lost = [Int](repeating: 0, count: n)
        var gained = [Int](repeating: 0, count: n)
        let rowBytes = length * MemoryLayout<Float>.size
        var blockStart = 0
        while blockStart < n {
            let blockEnd = min(blockStart + blockSize, n)
            let first = blockStart
            let count = blockEnd - first
            typealias Computed = (ranks: [Double]?, lost: Int, gained: Int)
            let rows = OSAllocatedUnfairLock<[Result<Computed, Error>?]>(initialState: Array(repeating: nil, count: count))
            DispatchQueue.concurrentPerform(iterations: count) { k in
                let outcome = Result<Computed, Error> {
                    let unitEffect = try effect(first + k)
                    guard unitEffect.values.count == length else {
                        throw SimilarityError.invalid("unit \(units[first + k].name): \(unitEffect.values.count) values, not \(length)")
                    }
                    return (rankStandardized(unitEffect.values), unitEffect.lost, unitEffect.gained)
                }
                rows.withLock { $0[k] = outcome }
            }
            var bytes = Data(capacity: count * rowBytes)
            for (k, slot) in rows.withLock({ $0 }).enumerated() {
                guard let slot else { throw SimilarityError.invalid("unit \(units[blockStart + k].name) was not computed") }
                let computed = try slot.get()
                let ranks = computed.ranks
                lost[blockStart + k] = computed.lost
                gained[blockStart + k] = computed.gained
                defined[blockStart + k] = ranks != nil
                let row = ranks.map { $0.map { Float($0) } } ?? [Float](repeating: 0, count: length)
                row.withUnsafeBytes { bytes.append(contentsOf: $0) }
            }
            try handle.seek(toOffset: UInt64(blockStart) * UInt64(rowBytes))
            try handle.write(contentsOf: bytes)
            blockStart = blockEnd
        }

        // Per space: the Gram matrix of its defined units, blocked.
        var raw = [Float](repeating: .nan, count: n * n)
        var residual = [Float](repeating: .nan, count: n * n)
        var residualDefined = [Bool](repeating: false, count: n)
        var components: [Space: (eigenvalue: Double, share: Double, iterations: Int, converged: Bool)] = [:]
        for space in Space.allCases {
            let members = (0..<n).filter { units[$0].space == space && defined[$0] }
            guard !members.isEmpty else { continue }
            let m = members.count
            var gram = [Double](repeating: 0, count: m * m)
            func readBlock(_ range: Range<Int>) throws -> [Float] {
                var out = [Float](repeating: 0, count: range.count * length)
                for (k, position) in range.enumerated() {
                    // Each row's read is released at once: `FileHandle.read`
                    // returns autoreleased storage, and a command-line run's
                    // main thread never drains its pool, so map 4's 46,592 row
                    // reads (16 GB) were all held until exit.
                    try autoreleasepool {
                        try handle.seek(toOffset: UInt64(members[position]) * UInt64(rowBytes))
                        guard let data = try handle.read(upToCount: rowBytes), data.count == rowBytes else {
                            throw SimilarityError.invalid("the scratch file is short")
                        }
                        out.withUnsafeMutableBytes { buffer in
                            _ = data.copyBytes(to: UnsafeMutableRawBufferPointer(rebasing: buffer[(k * rowBytes)..<((k + 1) * rowBytes)]))
                        }
                    }
                }
                return out
            }
            var i0 = 0
            while i0 < m {
                let i1 = min(i0 + blockSize, m)
                let blockI = try readBlock(i0..<i1)
                var j0 = i0
                while j0 < m {
                    let j1 = min(j0 + blockSize, m)
                    let blockJ = j0 == i0 ? blockI : try readBlock(j0..<j1)
                    let product = blockProduct(blockI, rows: i1 - i0, blockJ, columns: j1 - j0, length: length)
                    for a in 0..<(i1 - i0) {
                        for b in 0..<(j1 - j0) {
                            let value = product[a * (j1 - j0) + b]
                            gram[(i0 + a) * m + (j0 + b)] = value
                            gram[(j0 + b) * m + (i0 + a)] = value
                        }
                    }
                    j0 = j1
                }
                i0 = i1
            }
            let component = firstComponent(gram: gram, count: m)
            var trace = 0.0
            for i in 0..<m { trace += gram[i * m + i] }
            components[space] = (component.eigenvalue, trace > 0 ? component.eigenvalue / trace : 0, component.iterations,
                                 component.converged)
            let projection = component.vector.map { $0 * component.eigenvalue.squareRoot() }
            let correlations = residualCorrelations(gram: gram, count: m, projection: projection)
            for (a, unitA) in members.enumerated() {
                residualDefined[unitA] = correlations.defined[a]
                for (b, unitB) in members.enumerated() {
                    raw[unitA * n + unitB] = Float(min(1, max(-1, gram[a * m + b])))
                    residual[unitA * n + unitB] = correlations.values[a * m + b]
                }
            }
        }
        return Matrices(units: units, lost: lost, gained: gained, defined: defined, residualDefined: residualDefined,
                        raw: raw, residual: residual, components: components)
    }

    /// `a` (rows × length) times `b` (columns × length) transposed, in
    /// Float64, accumulated over puzzle chunks in chunk order.
    static func blockProduct(_ a: [Float], rows: Int, _ b: [Float], columns: Int, length: Int) -> [Double] {
        var product = [Double](repeating: 0, count: rows * columns)
        var partial = [Double](repeating: 0, count: rows * columns)
        var start = 0
        while start < length {
            let width = min(chunkPuzzles, length - start)
            // A chunk: a[:, start..<start+width] (rows × width) and the
            // transposed b chunk (width × columns), in Float64.
            let left = widen(a, rowLength: length, start: start, rows: rows, width: width)
            let rightRows = widen(b, rowLength: length, start: start, rows: columns, width: width)
            var right = [Double](repeating: 0, count: width * columns)
            // columns × width → width × columns.
            vDSP_mtransD(rightRows, 1, &right, 1, vDSP_Length(width), vDSP_Length(columns))
            vDSP_mmulD(left, 1, right, 1, &partial, 1, vDSP_Length(rows), vDSP_Length(columns), vDSP_Length(width))
            for k in 0..<(rows * columns) { product[k] += partial[k] }
            start += width
        }
        return product
    }

    /// `rows` slices `[start, start + width)` of the `rowLength`-long rows of
    /// `source`, widened to Float64, packed row after row.
    static func widen(_ source: [Float], rowLength: Int, start: Int, rows: Int, width: Int) -> [Double] {
        var out = [Double](repeating: 0, count: rows * width)
        source.withUnsafeBufferPointer { from in
            out.withUnsafeMutableBufferPointer { to in
                guard let fromBase = from.baseAddress, let toBase = to.baseAddress else {
                    preconditionFailure("widen: \(rows) rows of \(width) from \(from.count) values")
                }
                for r in 0..<rows {
                    vDSP_vspdp(fromBase + r * rowLength + start, 1, toBase + r * width, 1, vDSP_Length(width))
                }
            }
        }
        return out
    }

    /// The leading eigenvector (unit length) and eigenvalue of a symmetric
    /// positive semi-definite `count` × `count` matrix, by power iteration
    /// from a seeded pseudo-random vector (deterministic). Never from the
    /// all-ones vector: it can be orthogonal to the leading eigenvector (two
    /// reverse-ranked units give [[1, −1], [−1, 1]], whose product with
    /// all-ones is zero). `converged` is false when the change per iteration
    /// never fell under `powerTolerance` (nearly equal leading eigenvalues);
    /// the file records it.
    static func firstComponent(gram: [Double], count: Int)
        -> (vector: [Double], eigenvalue: Double, iterations: Int, converged: Bool) {
        var random = SplitMix64(seed: 0x5043_3153_5441_5254)
        var v = (0..<count).map { _ in Double(random.next() % 2_000_001) / 1_000_000 - 1 }
        var norm = 0.0
        vDSP_svesqD(v, 1, &norm, vDSP_Length(count))
        let startScale = 1 / norm.squareRoot()
        for i in 0..<count { v[i] *= startScale }
        var next = [Double](repeating: 0, count: count)
        var eigenvalue = 0.0
        for iteration in 1...powerIterations {
            vDSP_mmulD(gram, 1, v, 1, &next, 1, vDSP_Length(count), 1, vDSP_Length(count))
            var length = 0.0
            vDSP_svesqD(next, 1, &length, vDSP_Length(count))
            length = length.squareRoot()
            // Gv = 0 for a unit start vector only when G is zero.
            guard length > 0 else { return (v, 0, iteration, true) }
            for i in 0..<count { next[i] /= length }
            var change = 0.0
            for i in 0..<count { change = max(change, abs(next[i] - v[i])) }
            swap(&v, &next)
            eigenvalue = length
            if change < powerTolerance { return (v, eigenvalue, iteration, true) }
        }
        return (v, eigenvalue, powerIterations, false)
    }

    /// Residual correlations: (G_ij − p_i·p_j) / √((G_ii − p_i²)(G_jj − p_j²)).
    /// A unit whose residual length is (numerically) nothing lies on the
    /// component and has no residual correlation (undefined, NaN).
    static func residualCorrelations(gram: [Double], count m: Int, projection p: [Double])
        -> (values: [Float], defined: [Bool]) {
        var lengths = [Double](repeating: 0, count: m)
        var defined = [Bool](repeating: false, count: m)
        for i in 0..<m {
            let length = gram[i * m + i] - p[i] * p[i]
            defined[i] = length > 1e-9 * max(gram[i * m + i], 1e-300)
            lengths[i] = defined[i] ? length.squareRoot() : 0
        }
        var values = [Float](repeating: .nan, count: m * m)
        for i in 0..<m where defined[i] {
            for j in 0..<m where defined[j] {
                let r = (gram[i * m + j] - p[i] * p[j]) / (lengths[i] * lengths[j])
                values[i * m + j] = Float(min(1, max(-1, r)))
            }
        }
        return (values, defined)
    }

    // MARK: - Baseline, percentiles, clusters

    /// Sorted correlations of `pairs` random distinct pairs among `members`
    /// (seeded), read from `matrix` (n × n); NaN entries are skipped.
    static func baseline(_ matrix: [Float], n: Int, members: [Int], pairs: Int, seed: UInt64) -> [Float] {
        guard members.count >= 2 else { return [] }
        var random = SplitMix64(seed: seed)
        var out: [Float] = []
        out.reserveCapacity(pairs)
        var attempts = 0
        while out.count < pairs && attempts < pairs * 20 {
            attempts += 1
            let a = members[Int(random.next() % UInt64(members.count))]
            let b = members[Int(random.next() % UInt64(members.count))]
            guard a != b else { continue }
            let r = matrix[a * n + b]
            if r.isFinite { out.append(r) }
        }
        return out.sorted()
    }

    /// The share of `sorted` below `r`, counting ties as half (a mid-rank
    /// percentile, 0…100).
    static func percentile(_ r: Float, in sorted: [Float]) -> Double {
        guard !sorted.isEmpty else { return .nan }
        var below = 0
        var equal = 0
        for value in sorted {
            if value < r { below += 1 } else if value == r { equal += 1 } else { break }
        }
        return 100 * (Double(below) + Double(equal) / 2) / Double(sorted.count)
    }

    /// Average-linkage order of `members` on the distance 1 − r (r from
    /// `matrix`): the dendrogram's leaves left to right. Units with no
    /// correlation to the others (undefined) follow in their own order.
    /// Ties merge the pair with the smallest indices first, and a merge puts
    /// the cluster holding the smaller member first, so the order is
    /// deterministic.
    static func averageLinkageOrder(_ matrix: [Float], n: Int, members: [Int]) -> [Int] {
        let clustered = members.filter { member in members.contains { $0 != member && matrix[member * n + $0].isFinite } }
        let left = members.filter { !clustered.contains($0) }
        guard clustered.count > 1 else { return clustered + left }
        var clusters: [[Int]] = clustered.map { [$0] }
        let size = clustered.count
        // Pairwise average distance between clusters, kept as a matrix over
        // the original slots (a merged slot is retired).
        var distance = [Double](repeating: 0, count: size * size)
        for a in 0..<size {
            for b in 0..<size where a != b {
                let r = matrix[clustered[a] * n + clustered[b]]
                distance[a * size + b] = r.isFinite ? 1 - Double(r) : 2
            }
        }
        var alive = [Bool](repeating: true, count: size)
        var weight = [Int](repeating: 1, count: size)
        for _ in 0..<(size - 1) {
            var best = (a: -1, b: -1, d: Double.infinity)
            for a in 0..<size where alive[a] {
                for b in (a + 1)..<size where alive[b] && distance[a * size + b] < best.d {
                    best = (a, b, distance[a * size + b])
                }
            }
            let (a, b) = (best.a, best.b)
            // Each cluster's first member is its smallest (true of a
            // singleton, and kept by every merge below).
            let first = clusters[a][0] <= clusters[b][0]
            clusters[a] = first ? clusters[a] + clusters[b] : clusters[b] + clusters[a]
            for c in 0..<size where alive[c] && c != a && c != b {
                let merged = (distance[a * size + c] * Double(weight[a]) + distance[b * size + c] * Double(weight[b]))
                    / Double(weight[a] + weight[b])
                distance[a * size + c] = merged
                distance[c * size + a] = merged
            }
            weight[a] += weight[b]
            alive[b] = false
        }
        guard let root = (0..<size).first(where: { alive[$0] }) else { return clustered + left }
        return clusters[root] + left
    }

    /// Pearson correlation of two theme-profile vectors (Δ solve rate per
    /// shared group), the cheap profile shown beside the full similarity;
    /// nil with fewer than 3 shared groups or a constant profile.
    static func profileCorrelation(_ a: [String: Double], _ b: [String: Double]) -> Double? {
        let keys = Set(a.keys).intersection(b.keys).sorted()
        guard keys.count >= 3 else { return nil }
        let x = keys.compactMap { a[$0] }, y = keys.compactMap { b[$0] }
        let mx = x.reduce(0, +) / Double(x.count), my = y.reduce(0, +) / Double(y.count)
        var sxy = 0.0, sxx = 0.0, syy = 0.0
        for i in x.indices {
            sxy += (x[i] - mx) * (y[i] - my)
            sxx += (x[i] - mx) * (x[i] - mx)
            syy += (y[i] - my) * (y[i] - my)
        }
        guard sxx > 0, syy > 0 else { return nil }
        return sxy / (sxx * syy).squareRoot()
    }
}

// MARK: - The file

extension AblationSimilarity {
    /// `similarity/<method>.bin` (or `<method>.selection.bin`): magic
    /// `DCMSIM01`, UInt32 header length, the JSON header, the raw and then
    /// the residualized correlations (n × n Float32, little-endian,
    /// row-major, NaN = no correlation), then the SHA-256 of everything
    /// before it. Published once with one rename, so a reader never sees
    /// matrices without the header naming their units.
    struct Header: Codable, Equatable, Sendable {
        struct Unit: Codable, Equatable, Sendable {
            let name: String
            let site: String
            let space: Space
            let defined: Bool
            let residualDefined: Bool
            /// The unit's channel number at its site (nil for a whole site).
            let index: Int?
            /// Puzzles of the subset the unit's removal lost and gained.
            let lost: Int
            let gained: Int
        }
        struct Site: Codable, Equatable, Sendable {
            let site: String
            /// `AblationSiteDataflow.residualCoordinateGroup`; nil when the
            /// site's channel numbers are not residual coordinates.
            let coordinateGroup: Int?
        }
        struct Component: Codable, Equatable, Sendable {
            let space: Space
            let eigenvalue: Double
            /// λ over the trace: the share of the space's variance the first
            /// component holds.
            let share: Double
            /// Power iterations run, and whether they converged
            /// (`firstComponent`); an unconverged component is reported, never
            /// hidden.
            let iterations: Int
            let converged: Bool
        }
        struct Baseline: Codable, Equatable, Sendable {
            let space: Space
            /// Sorted correlations of random distinct unit pairs.
            let raw: [Float]
            let residual: [Float]
        }
        struct Cluster: Codable, Equatable, Sendable {
            let site: String
            /// The site's units (names) in average-linkage leaf order on
            /// 1 − residualized r; units without a correlation last.
            let order: [String]
        }
        struct Record: Codable, Equatable, Sendable {
            let file: String
            let sha256: String
        }

        let schema: Int
        let method: String
        let subset: PuzzleSubset
        let puzzles: Int
        /// SHA-256 of the puzzle rows used (UInt32 little-endian each).
        let puzzleRowsSHA256: String
        let setFingerprintSHA256: String
        let modelFileSHA256: String?
        let build: Int
        let git: String
        let units: [Unit]
        let sites: [Site]
        let components: [Component]
        let baselines: [Baseline]
        let clusters: [Cluster]
        /// Every record read (pass and intact), with its trailer: a record
        /// changed since is named by `staleRecords`.
        let records: [Record]
    }

    /// A read similarity file.
    struct File: Sendable {
        let header: Header
        let raw: [Float]
        let residual: [Float]
        var count: Int { header.units.count }

        func raw(_ a: Int, _ b: Int) -> Float { raw[a * count + b] }
        func residual(_ a: Int, _ b: Int) -> Float { residual[a * count + b] }

        /// The baseline of `space`, raw or residualized.
        func baseline(_ space: Space, residualized: Bool) -> [Float] {
            guard let entry = header.baselines.first(where: { $0.space == space }) else { return [] }
            return residualized ? entry.residual : entry.raw
        }
    }

    /// SHA-256 of puzzle rows (UInt32 little-endian each): the header's
    /// `puzzleRowsSHA256`.
    static func rowsDigest(_ rows: [Int]) -> String {
        var data = Data(capacity: rows.count * 4)
        for row in rows { withUnsafeBytes(of: UInt32(row).littleEndian) { data.append(contentsOf: $0) } }
        return AblationRunFolder.hex(SHA256.hash(data: data))
    }

    /// What a run's similarity file must describe: the method and subset its
    /// name says, the run's set, the subset's puzzle rows and the run's model
    /// file.
    struct Expectation: Sendable {
        let method: String
        let subset: PuzzleSubset
        let setFingerprintSHA256: String
        let puzzleRows: [Int]
        let modelFileSHA256: String
    }

    /// Why `header` is not the file `expected` describes (another method,
    /// subset, set, puzzle rows or model: an internally valid file restored
    /// under another name), or nil when it is.
    static func mismatch(of header: Header, expected: Expectation) -> String? {
        var differences: [String] = []
        if header.method != expected.method { differences.append("method \(header.method), not \(expected.method)") }
        if header.subset != expected.subset {
            differences.append("puzzle subset \(header.subset.rawValue), not \(expected.subset.rawValue)")
        }
        if header.setFingerprintSHA256 != expected.setFingerprintSHA256 { differences.append("another puzzle set") }
        if header.puzzles != expected.puzzleRows.count || header.puzzleRowsSHA256 != rowsDigest(expected.puzzleRows) {
            differences.append("other puzzle rows (\(header.puzzles), not \(expected.puzzleRows.count))")
        }
        if header.modelFileSHA256 != expected.modelFileSHA256 {
            differences.append("model file \(header.modelFileSHA256.map { "\($0.prefix(12))…" } ?? "unrecorded"), "
                + "not \(expected.modelFileSHA256.prefix(12))…")
        }
        return differences.isEmpty ? nil : differences.joined(separator: "; ")
    }

    /// What a similarity file's record list is checked against
    /// (`staleRecords(of:method:passesFolder:against:)`, the one freshness
    /// rule the browser and the pair chooser share).
    enum RecordReference: Sendable {
        /// The record files the writer would read for the run now
        /// (`writerRecordFiles`, from `AblationRunFolder.recordedPasses` with
        /// the run's model): the selection, the build's refusal rules and the
        /// records present, applied exactly as `--ablation-similarity` applies
        /// them. Needs the model file.
        case writerRecordFiles([String])
        /// The run's model file (`modelPath`) is not on this Mac. Only what
        /// the folder shows without it is checked: every listed record's
        /// trailer, and no unlisted record of the method on disk.
        case withoutModel(modelPath: String)

        /// How the check was made, for a reader to show beside the result.
        var basis: RecordCheckBasis {
            switch self {
            case .writerRecordFiles: return .writerRecordFiles
            case .withoutModel(let modelPath): return .withoutModel(modelPath: modelPath)
            }
        }
    }

    /// How an accepted similarity file's records were checked.
    enum RecordCheckBasis: Equatable, Sendable {
        case writerRecordFiles
        case withoutModel(modelPath: String)

        /// What a reader shows beside the file: nothing for the exact check;
        /// for the check without the model, what it could not see, so a file
        /// accepted by the weaker rule is never presented as fully checked.
        var note: String? {
            switch self {
            case .writerRecordFiles:
                return nil
            case .withoutModel(let modelPath):
                return "checked without the model file (\(modelPath) not found): the records it lists are unchanged, "
                    + "but whether this build still reads every unit it lists was not checked"
            }
        }
    }

    /// The units `--ablation-similarity` reads for `method` among the passes
    /// the run records (`recorded`, from `AblationRunFolder.recordedPasses`):
    /// those that run the method (`AblationMapCLI.Unit.methods`, which
    /// applies this build's refusal rules). The writer and the freshness rule
    /// both use it, so the two lists cannot drift.
    static func writerUnits(of recorded: AblationRunFolder.RecordedPasses, runMethods: [AblationMapCLI.Method],
                            method: AblationMapCLI.Method) -> [AblationMapCLI.Unit] {
        recorded.units.filter { $0.methods(runMethods).contains(method) }
    }

    /// The record files the writer reads for `units` (from `writerUnits`), in
    /// the header's order: each unit's pass record, then each of their sites'
    /// intact record once (a single-intact run's `intact.bin` once for all).
    static func writerRecordFiles(units: [AblationMapCLI.Unit], method: AblationMapCLI.Method,
                                  intactLayout: AblationRunFolder.StoredRun.IntactLayout, passesURL: URL) -> [String] {
        var files = units.map { AblationRunFolder.recordURL(passesURL, unit: $0.name, method: method).lastPathComponent }
        var sites: [AblationSiteID] = []
        for unit in units where !sites.contains(unit.site) { sites.append(unit.site) }
        for site in sites {
            let file = AblationRunFolder.intactRecordFile(layout: intactLayout, site: site.description)
            if !files.contains(file) { files.append(file) }
        }
        return files
    }

    /// What differs between the records `header` was computed from and the
    /// run now, checked against `reference`; empty when the file is current.
    ///
    /// Against the writer's record list (the model is available): a listed
    /// record the writer would no longer read (a unit this build refuses the
    /// method for, or one the run no longer selects), a record the writer
    /// would read that the file does not list (recorded since: a widened
    /// map), and a listed record whose trailer changed or that is gone (a
    /// pass re-run since). Records on disk that the writer would not read
    /// (a leftover pass outside a schema-2 selection) are not consulted: they
    /// are not part of the file a recompute would write.
    ///
    /// Without the model: `staleRecords(of:method:passesFolder:recordFilesLeftOut:)`,
    /// where an unlisted record of a method some unit may refuse cannot be
    /// told from one recorded since, so it is refused naming the missing
    /// model file rather than guessed.
    static func staleRecords(of header: Header, method: AblationMapCLI.Method, passesFolder: URL,
                             against reference: RecordReference) throws -> [String] {
        switch reference {
        case .withoutModel(let modelPath):
            return try staleRecords(of: header, method: method, passesFolder: passesFolder) {
                throw SimilarityError.invalid("an unlisted \(method.rawValue) record can be told from one this build "
                    + "leaves out only with the run's model file, which is not at \(modelPath)")
            }
        case .writerRecordFiles(let expected):
            var stale: [String] = []
            let expectedSet = Set(expected)
            let listed = header.records.map(\.file)
            let listedSet = Set(listed)
            for record in header.records where !expectedSet.contains(record.file) {
                stale.append("\(record.file) (not read by this build's writer)")
            }
            for file in expected where !listedSet.contains(file) { stale.append("\(file) (recorded since)") }
            for record in header.records where expectedSet.contains(record.file) {
                let url = passesFolder.appendingPathComponent(record.file)
                guard FileManager.default.fileExists(atPath: url.path) else {
                    stale.append("\(record.file) (gone)")
                    continue
                }
                if try AblationRunIndex.trailer(ofRecordAt: url) != record.sha256 { stale.append("\(record.file) (changed)") }
            }
            return stale
        }
    }

    /// The freshness rule without the run's model (`RecordReference.withoutModel`):
    /// a record whose trailer changed or that is gone (a pass re-run since),
    /// and an unlisted record of `method` on disk (recorded since, as far as
    /// the folder alone can tell). Empty when the file passes.
    ///
    /// A record on disk that the writer leaves out (`recordFilesLeftOut`: a
    /// mean record of a unit this build refuses mean ablation for, such as a
    /// gated Engram branch's whole-branch mean) is not "recorded since": a
    /// freshly computed file never lists it. `recordFilesLeftOut` is asked
    /// only when an unlisted record of a method some unit may refuse exists,
    /// so a current file, and any zero file, needs no model.
    static func staleRecords(of header: Header, method: AblationMapCLI.Method, passesFolder: URL,
                             recordFilesLeftOut: () throws -> Set<String>) throws -> [String] {
        var stale: [String] = []
        let suffix = ".\(method.rawValue).bin"
        let listed = Set(header.records.map(\.file))
        let unlisted = try FileManager.default.contentsOfDirectory(atPath: passesFolder.path)
            .filter { $0.hasSuffix(suffix) && !$0.hasPrefix("intact") && !listed.contains($0) }
        if !unlisted.isEmpty {
            let leftOut = AblationMapCLI.Unit.mayBeRefused(method) ? try recordFilesLeftOut() : []
            for file in unlisted.sorted() where !leftOut.contains(file) { stale.append("\(file) (recorded since)") }
        }
        for record in header.records {
            let url = passesFolder.appendingPathComponent(record.file)
            guard FileManager.default.fileExists(atPath: url.path) else {
                stale.append("\(record.file) (gone)")
                continue
            }
            if try AblationRunIndex.trailer(ofRecordAt: url) != record.sha256 { stale.append("\(record.file) (changed)") }
        }
        return stale
    }

    static func fileURL(runFolder: URL, method: AblationMapCLI.Method, subset: PuzzleSubset) -> URL {
        let name = subset == .all ? "\(method.rawValue).bin" : "\(method.rawValue).\(subset.rawValue).bin"
        return runFolder.appendingPathComponent("similarity").appendingPathComponent(name)
    }

    static func encode(header: Header, matrices: Matrices) throws -> Data {
        let n = header.units.count
        guard matrices.raw.count == n * n, matrices.residual.count == n * n else {
            throw SimilarityError.invalid("matrices of \(matrices.raw.count) values for \(n) units")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = try encoder.encode(header)
        var data = magic
        withUnsafeBytes(of: UInt32(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        data.reserveCapacity(data.count + 8 * n * n + 32)
        for matrix in [matrices.raw, matrices.residual] {
            for value in matrix { withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
        }
        data.append(contentsOf: SHA256.hash(data: data))
        return data
    }

    static func read(at url: URL) throws -> File {
        try read(data: try Data(contentsOf: url), path: url.path)
    }

    /// The file in `data` (read once by a caller that also hashes those bytes).
    static func read(data: Data, path url: String) throws -> File {
        let digest = SHA256.byteCount
        guard data.count >= magic.count + 4 + digest, data.prefix(magic.count) == magic else {
            throw SimilarityError.invalid("\(url) is not a similarity file")
        }
        let body = data.prefix(data.count - digest)
        guard Data(SHA256.hash(data: body)) == data.suffix(digest) else {
            throw SimilarityError.invalid("\(url): checksum mismatch")
        }
        let bytes = [UInt8](body)
        let headerLength = Int(bytes.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: magic.count, as: UInt32.self)) })
        let headerStart = magic.count + 4
        guard headerStart + headerLength <= bytes.count else { throw SimilarityError.invalid("\(url): short header") }
        let header = try JSONDecoder().decode(Header.self, from: Data(bytes[headerStart..<(headerStart + headerLength)]))
        guard header.schema == schema else {
            throw SimilarityError.invalid("\(url): schema \(header.schema), this build reads \(schema)")
        }
        let n = header.units.count
        let matrixStart = headerStart + headerLength
        guard bytes.count == matrixStart + 8 * n * n else {
            throw SimilarityError.invalid("\(url): \(bytes.count - matrixStart) matrix bytes for \(n) units")
        }
        func matrix(at offset: Int) -> [Float] {
            var out = [Float](repeating: 0, count: n * n)
            bytes.withUnsafeBytes { raw in
                for k in 0..<(n * n) {
                    out[k] = Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset + 4 * k, as: UInt32.self)))
                }
            }
            return out
        }
        return File(header: header, raw: matrix(at: matrixStart), residual: matrix(at: matrixStart + 4 * n * n))
    }

    /// One neighbour of a unit.
    struct Neighbour: Equatable, Sendable {
        let unit: Int
        let r: Float
        /// Mid-rank percentile of `r` in the space's random-pair baseline.
        let percentile: Double
    }

    /// The `limit` units most correlated with `unit` (raw or residualized),
    /// strongest first; ties by unit order. Undefined correlations are
    /// skipped.
    static func neighbours(of unit: Int, in file: File, residualized: Bool, limit: Int) -> [Neighbour] {
        let n = file.count
        guard (0..<n).contains(unit) else { return [] }
        let baseline = file.baseline(file.header.units[unit].space, residualized: residualized)
        var candidates: [(Int, Float)] = []
        for other in 0..<n where other != unit {
            let r = residualized ? file.residual(unit, other) : file.raw(unit, other)
            if r.isFinite { candidates.append((other, r)) }
        }
        candidates.sort { $0.1 > $1.1 || ($0.1 == $1.1 && $0.0 < $1.0) }
        return candidates.prefix(limit).map { Neighbour(unit: $0.0, r: $0.1, percentile: percentile($0.1, in: baseline)) }
    }

    /// The same channel number at every other site of `unit`'s residual
    /// coordinate group ("channels like ch015 across blocks"), in file order.
    static func sameChannelAcrossBlocks(_ unit: Int, in file: File) -> [Int] {
        let header = file.header
        let groups = Dictionary(uniqueKeysWithValues: header.sites.map { ($0.site, $0.coordinateGroup) })
        let entry = header.units[unit]
        guard let index = entry.index, let group = groups[entry.site] ?? nil else { return [] }
        return header.units.indices.filter { other in
            let candidate = header.units[other]
            return other != unit && candidate.index == index && candidate.site != entry.site
                && (groups[candidate.site] ?? nil) == group
        }
    }
}
