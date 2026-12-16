import Accelerate
import Foundation

/// Moments of one site's activations, per unit and square, accumulated in
/// Float64 over positions (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F3 and R7). The one moments type: F3's streamed statistics, R7's
/// statistics per unit of an ablation map and the feature cards all read it,
/// so a channel's mean is never computed two ways.
///
/// Elements are laid out as the readback gives them, `unit × squares + square`
/// (NCHW within a position; `squares` is 1 on a hidden-unit site). Every
/// position contributes one observation to every element, so `positions` is
/// each element's count.
///
/// Accumulation runs through vDSP over whole positions: the app's builds are
/// unoptimized, and an element loop over 191,680 values a position would cost
/// minutes per checkpoint.
struct ActivationStatistics: Sendable, Equatable {
    enum StatisticsError: Error, LocalizedError, Equatable {
        case shape(String)
        case nonFinite(String)

        var errorDescription: String? {
            switch self {
            case .shape(let detail): return "activation statistics: \(detail)"
            case .nonFinite(let detail): return "activation statistics: non-finite activations (\(detail))"
            }
        }
    }

    let units: Int
    /// 64 on a channel site, 1 on a hidden-unit site.
    let squares: Int
    /// Observations of every element.
    private(set) var positions = 0
    private(set) var sum: [Double]
    private(set) var sumSquares: [Double]
    private(set) var sumAbs: [Double]
    /// Observations with x > 0, as an exact Float64 count.
    private(set) var positiveCount: [Double]
    /// −∞ before any observation.
    private(set) var maximum: [Double]
    /// +∞ before any observation.
    private(set) var minimum: [Double]

    var elementCount: Int { units * squares }

    init(units: Int, squares: Int) {
        precondition(units > 0 && squares > 0, "a site has at least one unit and one square")
        self.units = units
        self.squares = squares
        let count = units * squares
        sum = [Double](repeating: 0, count: count)
        sumSquares = [Double](repeating: 0, count: count)
        sumAbs = [Double](repeating: 0, count: count)
        positiveCount = [Double](repeating: 0, count: count)
        maximum = [Double](repeating: -.infinity, count: count)
        minimum = [Double](repeating: .infinity, count: count)
    }

    /// Adds `positions` positions, each `elementCount` values back to back.
    /// Throws, changing nothing, on a wrong length or any non-finite value
    /// (a non-finite activation is a broken pass, never a statistic).
    mutating func accumulate(_ values: UnsafeBufferPointer<Float>, positions count: Int) throws {
        let n = elementCount
        guard count >= 0, values.count == count * n else {
            throw StatisticsError.shape("\(values.count) values for \(count) positions of \(n) elements")
        }
        guard count > 0, let base = values.baseAddress else { return }
        try Self.requireFinite(values, what: "\(count) positions")
        var wide = [Double](repeating: 0, count: n)
        var scratch = [Double](repeating: 0, count: n)
        let length = vDSP_Length(n)
        var threshold = Double.leastNonzeroMagnitude
        var one = 1.0
        var half = 0.5
        for position in 0..<count {
            vDSP_vspdp(base + position * n, 1, &wide, 1, length)
            vDSP_vaddD(sum, 1, wide, 1, &sum, 1, length)
            vDSP_vmaD(wide, 1, wide, 1, sumSquares, 1, &sumSquares, 1, length)
            vDSP_vabsD(wide, 1, &scratch, 1, length)
            vDSP_vaddD(sumAbs, 1, scratch, 1, &sumAbs, 1, length)
            vDSP_vmaxD(maximum, 1, wide, 1, &maximum, 1, length)
            vDSP_vminD(minimum, 1, wide, 1, &minimum, 1, length)
            // ±1 for x > 0 / x ≤ 0 (every positive Float is far above the
            // least positive Double), then (s + 1) / 2 is the 0/1 indicator.
            vDSP_vlimD(wide, 1, &threshold, &one, &scratch, 1, length)
            vDSP_vsmsaD(scratch, 1, &half, &half, &scratch, 1, length)
            vDSP_vaddD(positiveCount, 1, scratch, 1, &positiveCount, 1, length)
        }
        positions += count
    }

    /// Throws when any of `values` is NaN or infinite. The values are
    /// widened to Float64 in pieces and summed there: IEEE addition carries
    /// a NaN or an infinity through, and a sum of finite Float values cannot
    /// overflow a Float64, so the sum is finite exactly when every value is.
    static func requireFinite(_ values: UnsafeBufferPointer<Float>, what: String) throws {
        guard let base = values.baseAddress, !values.isEmpty else { return }
        let piece = 65_536
        var wide = [Double](repeating: 0, count: min(piece, values.count))
        var start = 0
        while start < values.count {
            let length = min(piece, values.count - start)
            vDSP_vspdp(base + start, 1, &wide, 1, vDSP_Length(length))
            var total = 0.0
            vDSP_sveD(wide, 1, &total, vDSP_Length(length))
            guard total.isFinite else { throw StatisticsError.nonFinite(what) }
            start += length
        }
    }

    /// `self` with `other`'s observations added (both of one site).
    func merged(_ other: ActivationStatistics) throws -> ActivationStatistics {
        guard units == other.units, squares == other.squares else {
            throw StatisticsError.shape("merging \(units)×\(squares) with \(other.units)×\(other.squares)")
        }
        var out = self
        out.positions += other.positions
        let length = vDSP_Length(elementCount)
        vDSP_vaddD(sum, 1, other.sum, 1, &out.sum, 1, length)
        vDSP_vaddD(sumSquares, 1, other.sumSquares, 1, &out.sumSquares, 1, length)
        vDSP_vaddD(sumAbs, 1, other.sumAbs, 1, &out.sumAbs, 1, length)
        vDSP_vaddD(positiveCount, 1, other.positiveCount, 1, &out.positiveCount, 1, length)
        vDSP_vmaxD(maximum, 1, other.maximum, 1, &out.maximum, 1, length)
        vDSP_vminD(minimum, 1, other.minimum, 1, &out.minimum, 1, length)
        return out
    }

    /// Element `element`'s mean; nil before any observation.
    func mean(_ element: Int) -> Double? {
        positions > 0 ? sum[element] / Double(positions) : nil
    }

    /// Element `element`'s population standard deviation; nil before any
    /// observation. Exactly 0 when every observation was the same value
    /// (`minimum == maximum`): E[x²] − E[x]² of a constant is rounding (about
    /// 1e-8 of a non-dyadic value), which a reader dividing by σ would turn
    /// into a huge ratio. A rounding-negative variance is 0.
    func standardDeviation(_ element: Int) -> Double? {
        guard let mean = mean(element) else { return nil }
        guard minimum[element] != maximum[element] else { return 0 }
        return max(0, sumSquares[element] / Double(positions) - mean * mean).squareRoot()
    }

    /// One unit's statistics pooled over its squares (every square of every
    /// position one observation), and how its mean varies across squares.
    struct UnitSummary: Codable, Equatable, Sendable {
        let mean: Double
        /// Population standard deviation over every (position, square).
        let standardDeviation: Double
        let meanAbs: Double
        let fractionPositive: Double
        let maximum: Double
        let minimum: Double
        /// Standard deviation across squares of the per-square means (0 on a
        /// hidden unit): a channel that is large on some squares and quiet
        /// on others has a high one even with a small pooled deviation.
        let spatialStandardDeviation: Double

        /// The standard deviation every reader uses: exactly 0 for a unit
        /// that took one value (`minimum == maximum`). This build's writer
        /// stores that 0 (`summary(unit:)`); files written before it hold
        /// E[x²] − E[x]² rounding there (about 1e-8), which R8 would divide
        /// by and a card would show as a huge |mean| / σ. Reading through
        /// this keeps every phase on one rule without rewriting those files.
        var exactStandardDeviation: Double { minimum == maximum ? 0 : standardDeviation }

        enum CodingKeys: String, CodingKey {
            case mean, maximum, minimum
            case standardDeviation = "std"
            case meanAbs = "mean_abs"
            case fractionPositive = "fraction_positive"
            case spatialStandardDeviation = "spatial_std"
        }
    }

    /// Unit `unit` pooled over its squares; nil before any observation.
    func summary(unit: Int) -> UnitSummary? {
        guard positions > 0, (0..<units).contains(unit) else { return nil }
        let range = (unit * squares)..<((unit + 1) * squares)
        let n = Double(positions * squares)
        let mean = range.reduce(0.0) { $0 + sum[$1] } / n
        let meanSquare = range.reduce(0.0) { $0 + sumSquares[$1] } / n
        let squareMeans = range.map { sum[$0] / Double(positions) }
        let squareMeansMean = squareMeans.reduce(0, +) / Double(squares)
        let spatialVariance = squareMeans.reduce(0.0) { $0 + ($1 - squareMeansMean) * ($1 - squareMeansMean) } / Double(squares)
        let minimum = range.reduce(Double.infinity) { min($0, self.minimum[$1]) }
        let maximum = range.reduce(-Double.infinity) { max($0, self.maximum[$1]) }
        return UnitSummary(
            mean: mean,
            standardDeviation: minimum == maximum ? 0 : max(0, meanSquare - mean * mean).squareRoot(),
            meanAbs: range.reduce(0.0) { $0 + sumAbs[$1] } / n,
            fractionPositive: range.reduce(0.0) { $0 + positiveCount[$1] } / n,
            maximum: maximum,
            minimum: minimum,
            spatialStandardDeviation: max(0, spatialVariance).squareRoot())
    }

    /// The moments as named Float64 blocks, for the statistics data file
    /// (`ActivationStatsFile`), in a fixed order.
    /// The moments' block names in the data file's order (`blocks`).
    static let blockNames = ["sum", "sum_squares", "sum_abs", "positive_count", "maximum", "minimum"]

    var blocks: [(name: String, values: [Double])] {
        zip(Self.blockNames, [sum, sumSquares, sumAbs, positiveCount, maximum, minimum]).map { ($0, $1) }
    }
}

/// Which columns of a Gram matrix hold what (F3): one constant column (so
/// the matrix also holds every column sum and the row count), each site's
/// features, each site's squared row norm (the terms debiased CKA needs:
/// Σ‖x‖²‖y‖², Σx‖y‖², Σ‖x‖²y are all entries of one Gram matrix), then the
/// board labels (so XᵀX, Xᵀy and yᵀy for every ridge probe are entries too).
struct ActivationFeatureLayout: Codable, Equatable, Sendable {
    /// What a row is.
    enum Rows: String, Codable, Sendable {
        /// One row per (position, square): channel sites' features at one
        /// square, square labels. Hidden-unit sites have no square and are
        /// left out.
        case positionSquare = "position_square"
        /// One row per position: channel sites' per-channel board means,
        /// hidden-unit sites' units, global labels (`value.fc1` has no square
        /// axis, so its products with a channel site use that site's board
        /// mean, one row per position).
        case position
    }

    enum BlockKind: String, Codable, Sendable {
        case one
        case site
        case norm
        case label
    }

    struct Block: Codable, Equatable, Sendable {
        let kind: BlockKind
        /// The site's name (`site`, `norm`), the label's (`label`), `one`.
        let name: String
        let offset: Int
        let width: Int
    }

    let rows: Rows
    let blocks: [Block]
    var dimension: Int { blocks.last.map { $0.offset + $0.width } ?? 0 }

    /// The layout for `sites` (name, units, whether it has squares) and
    /// `labels`, in that order.
    init(rows: Rows, sites: [(name: String, units: Int, hasSquares: Bool)], labels: [String]) {
        self.rows = rows
        var blocks = [Block(kind: .one, name: "one", offset: 0, width: 1)]
        var offset = 1
        let included = sites.filter { rows == .position || $0.hasSquares }
        for site in included {
            blocks.append(Block(kind: .site, name: site.name, offset: offset, width: site.units))
            offset += site.units
        }
        for site in included {
            blocks.append(Block(kind: .norm, name: site.name, offset: offset, width: 1))
            offset += 1
        }
        for label in labels {
            blocks.append(Block(kind: .label, name: label, offset: offset, width: 1))
            offset += 1
        }
        self.blocks = blocks
    }

    func block(_ kind: BlockKind, _ name: String) -> Block? {
        blocks.first { $0.kind == kind && $0.name == name }
    }

    /// Refuses a layout (read from a manifest a person can edit) whose
    /// blocks are not the contiguous tiling `init` builds: the constant
    /// column first, positive widths, each block starting where the last
    /// ended, no (kind, name) twice, and `dimension` columns in all (at most
    /// `maximumDimension`, so `dimension²` cannot overflow).
    static let maximumDimension = 65_536

    func validate(dimension expected: Int) throws {
        guard let first = blocks.first, first.kind == .one, first.offset == 0, first.width == 1,
              (1...Self.maximumDimension).contains(expected) else {
            throw ActivationStatistics.StatisticsError.shape("a feature layout without its constant column first")
        }
        var end = 0
        var seen = Set<String>()
        for block in blocks {
            guard block.width > 0, block.width <= expected - end, block.offset == end,
                  seen.insert("\(block.kind.rawValue)/\(block.name)").inserted else {
                throw ActivationStatistics.StatisticsError.shape("feature layout block \(block.kind.rawValue) \(block.name) "
                    + "does not continue the tiling at column \(end)")
            }
            end += block.width
        }
        guard end == expected else {
            throw ActivationStatistics.StatisticsError.shape("a feature layout of \(end) columns for a \(expected)-column Gram matrix")
        }
    }
}

/// Σ xᵀx over rows x of one feature layout, in Float64 (F3's ridge, lens
/// and CKA statistics). Rows arrive feature-major (`layout.dimension × n`,
/// one row per column) as the row builder fills them; each batch is
/// transposed and multiplied once (`vDSP_mmulD`).
final class ActivationGram {
    let dimension: Int
    private(set) var rows = 0
    /// `dimension × dimension`, row-major (symmetric).
    private(set) var matrix: [Double]
    private var rowMajor: [Double] = []
    private var partial: [Double]

    init(dimension: Int) {
        precondition(dimension > 0, "a Gram matrix has at least one column")
        self.dimension = dimension
        matrix = [Double](repeating: 0, count: dimension * dimension)
        partial = [Double](repeating: 0, count: dimension * dimension)
    }

    /// Adds `count` rows given feature-major: `featureMajor[f × count + r]`
    /// is feature f of row r.
    func add(featureMajor: UnsafeBufferPointer<Double>, rows count: Int) throws {
        guard featureMajor.count == dimension * count else {
            throw ActivationStatistics.StatisticsError.shape(
                "\(featureMajor.count) values for \(count) rows of \(dimension) features")
        }
        guard count > 0, let base = featureMajor.baseAddress else { return }
        if rowMajor.count < count * dimension { rowMajor = [Double](repeating: 0, count: count * dimension) }
        vDSP_mtransD(base, 1, &rowMajor, 1, vDSP_Length(count), vDSP_Length(dimension))
        vDSP_mmulD(base, 1, rowMajor, 1, &partial, 1, vDSP_Length(dimension), vDSP_Length(dimension), vDSP_Length(count))
        vDSP_vaddD(matrix, 1, partial, 1, &matrix, 1, vDSP_Length(dimension * dimension))
        rows += count
    }

    /// Entry (i, j).
    func entry(_ i: Int, _ j: Int) -> Double { matrix[i * dimension + j] }

    /// Restores a stored matrix (the data file's).
    init(dimension: Int, rows: Int, matrix: [Double]) throws {
        guard matrix.count == dimension * dimension else {
            throw ActivationStatistics.StatisticsError.shape("a stored Gram matrix of \(matrix.count) values, not \(dimension)²")
        }
        self.dimension = dimension
        self.rows = rows
        self.matrix = matrix
        partial = []
    }
}

/// Each unit's highest activations over (position, square) (F3's heaps; the
/// feature cards' top boards). Ties rank the earlier observation (lower
/// sample index, then lower square) higher, and the kept set is the top
/// `capacity` under that order, so the result never depends on the order
/// chunks arrive in.
struct ActivationTopActivations: Sendable, Equatable {
    struct Entry: Codable, Equatable, Sendable {
        let value: Float
        /// Index in the sample.
        let position: Int
        /// Encoder-frame square (0 on a hidden unit).
        let square: Int
    }

    let units: Int
    let squares: Int
    let capacity: Int
    /// Per unit, unsorted while filling; `sorted(unit:)` orders them.
    private(set) var entries: [[Entry]]
    /// Per unit, the smallest kept value once full (−∞ until then).
    private var thresholds: [Float]
    /// Per unit, the index in `entries` of the lowest-ranked kept entry once
    /// full.
    private var worst: [Int]

    init(units: Int, squares: Int, capacity: Int) {
        precondition(units > 0 && squares > 0 && capacity > 0, "a heap needs units, squares and room")
        self.units = units
        self.squares = squares
        self.capacity = capacity
        entries = Array(repeating: [], count: units)
        thresholds = Array(repeating: -.infinity, count: units)
        worst = Array(repeating: 0, count: units)
    }

    /// Offers `count` positions (`units × squares` values each); position j
    /// is sample index `sampleIndices[j]`.
    mutating func offer(_ values: UnsafeBufferPointer<Float>, positions count: Int, sampleIndices: [Int]) throws {
        guard values.count == count * units * squares, sampleIndices.count == count else {
            throw ActivationStatistics.StatisticsError.shape(
                "\(values.count) values and \(sampleIndices.count) indices for \(count) positions")
        }
        guard count > 0, let base = values.baseAddress else { return }
        for position in 0..<count {
            for unit in 0..<units {
                let row = base + (position * units + unit) * squares
                if entries[unit].count == capacity {
                    var largest: Float = 0
                    vDSP_maxv(row, 1, &largest, vDSP_Length(squares))
                    // Below the cutoff, or equal to it from a later position
                    // than the lowest-ranked kept entry: nothing here can rank
                    // above it (a dead or constant unit stops here at once).
                    if largest < thresholds[unit] { continue }
                    if largest == thresholds[unit], sampleIndices[position] > entries[unit][worst[unit]].position { continue }
                }
                for square in 0..<squares {
                    insert(Entry(value: row[square], position: sampleIndices[position], square: square), unit: unit)
                }
            }
        }
    }

    private mutating func insert(_ entry: Entry, unit: Int) {
        if entries[unit].count < capacity {
            entries[unit].append(entry)
            if entries[unit].count == capacity { refreshWorst(unit) }
            return
        }
        // Replaced only by an entry ranking above the lowest-ranked kept one.
        guard Self.ranksBelow(entries[unit][worst[unit]], entry) else { return }
        entries[unit][worst[unit]] = entry
        refreshWorst(unit)
    }

    private mutating func refreshWorst(_ unit: Int) {
        var lowest = 0
        for i in entries[unit].indices where Self.ranksBelow(entries[unit][i], entries[unit][lowest]) { lowest = i }
        worst[unit] = lowest
        thresholds[unit] = entries[unit][lowest].value
    }

    /// Whether `a` ranks below `b`: a smaller value, or an equal value seen
    /// later (higher sample index, then higher square).
    static func ranksBelow(_ a: Entry, _ b: Entry) -> Bool {
        if a.value != b.value { return a.value < b.value }
        if a.position != b.position { return a.position > b.position }
        return a.square > b.square
    }

    /// Unit `unit`'s entries, highest first.
    func sorted(unit: Int) -> [Entry] {
        entries[unit].sorted { Self.ranksBelow($1, $0) }
    }
}

/// A square's 3×3 neighbourhood as one code (A5's matching key): 9 squares
/// in the encoder frame (row-major from the upper left, the square itself in
/// the middle), each a 4-bit state, packed in a UInt64.
enum ActivationNeighbourhood {
    /// 0 empty, 1-6 the mover's pawn … king, 7-12 the opponent's, 13 off the
    /// board.
    static let offBoard: UInt8 = 13

    /// The 64 encoder-frame square states of `state`, from the side to
    /// move (`BoardEncoder.encoderSquare`, the encoder's own mapping).
    static func encoderFrameStates(_ state: GameState) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: 64)
        let mover = state.currentPlayer
        for row in 0..<8 {
            for col in 0..<8 {
                guard let piece = state.board[row * 8 + col] else { continue }
                let encoded = BoardEncoder.encoderSquare(row: row, col: col, perspective: mover)
                out[encoded.row * 8 + encoded.col] = UInt8(1 + piece.type.rawValue + (piece.color == mover ? 0 : 6))
            }
        }
        return out
    }

    /// The code of encoder-frame square `square` from its board's states.
    static func code(states: [UInt8], square: Int) -> UInt64 {
        let row = square / 8, col = square % 8
        var code: UInt64 = 0
        var slot = 0
        for dr in -1...1 {
            for dc in -1...1 {
                let r = row + dr, c = col + dc
                let value = (0..<8).contains(r) && (0..<8).contains(c) ? states[r * 8 + c] : offBoard
                code |= UInt64(value) << (4 * slot)
                slot += 1
            }
        }
        return code
    }

    /// How many of the 9 squares differ between two codes.
    static func hammingDistance(_ a: UInt64, _ b: UInt64) -> Int {
        let x = a ^ b
        let nibbles = (x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x1_1111_1111
        return nibbles.nonzeroBitCount
    }
}

/// A5's quiet matches for one (channel, square): the exact median of the
/// channel there over the sample, and for each top board the nearest board
/// below that median, from another game.
enum QuietMatcher {
    struct Match: Codable, Equatable, Sendable {
        /// Index in the sample.
        let position: Int
        let value: Float
        /// Squares of the 3×3 neighbourhood that differ from the top board's
        /// (0: an exact match).
        let hammingDistance: Int
    }

    /// The exact median of `values` (mean of the two middle values for an
    /// even count); nil when empty.
    static func median(_ values: [Float]) -> Double? {
        guard !values.isEmpty else { return nil }
        var sorted = values
        vDSP_vsort(&sorted, vDSP_Length(sorted.count), 1)
        let middle = sorted.count / 2
        return sorted.count % 2 == 1
            ? Double(sorted[middle])
            : (Double(sorted[middle - 1]) + Double(sorted[middle])) / 2
    }

    /// The match for the top board at sample index `top`: among positions
    /// whose value is strictly below `median` and whose game differs from
    /// `top`'s, the smallest Hamming distance of the neighbourhood codes
    /// (an exact match first), then the lower activation, then the lower
    /// index. Nil when no position qualifies.
    static func match(top: Int, median: Double, values: [Float], codes: [UInt64], games: [Int]) -> Match? {
        precondition(values.count == codes.count && codes.count == games.count, "one value, code and game per position")
        var best: Match?
        for q in values.indices where Double(values[q]) < median && games[q] != games[top] {
            let distance = ActivationNeighbourhood.hammingDistance(codes[q], codes[top])
            if let current = best {
                if distance > current.hammingDistance { continue }
                if distance == current.hammingDistance, values[q] >= current.value { continue }
            }
            best = Match(position: q, value: values[q], hammingDistance: distance)
        }
        return best
    }
}
