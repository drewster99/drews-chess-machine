import Accelerate
import Foundation

// Sixth pass (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`,
// "Sixth pass"): how wide a table row for the 3×3 + square key must be, and
// how many hashed rows it needs, before a table is trained into a network.
// Both checks ride on the held-out passes: pass 4 (fit half) also records
// every involved lookup of the key, pass 5 (score half) also scores the
// low-rank models and the hashed rows next to the exact per-pattern table.

/// Row numbers of a hashed table: one 64-bit mix of the exact key, head h
/// reading bits [h·b, (h+1)·b). The mix is SplitMix64's (`DCMSplitMix64.mix`),
/// a bijection on 64-bit words, so two keys collide only in the slices a head
/// reads, never before; and it is the app's one stable mixing function, so a
/// trained table built later reads the same rows this check measured.
enum EngramRowHash {
    /// Largest row count exponent; a head's slice must stay inside 64 bits.
    static let maximumRowBits = 32

    static func mixed(_ key: UInt64) -> UInt64 { DCMSplitMix64.mix(key) }

    static func row(mixed: UInt64, head: Int, rowBits: Int) -> Int {
        precondition((1...maximumRowBits).contains(rowBits), "row bits \(rowBits) outside 1…\(maximumRowBits)")
        precondition(head >= 0 && (head + 1) * rowBits <= 64, "head \(head) at \(rowBits) row bits reads past bit 63")
        return Int((mixed >> UInt64(head * rowBits)) & ((UInt64(1) << UInt64(rowBits)) - 1))
    }
}

/// Fit-half move counts of every pattern of one key stream, eligible or not,
/// in flat sorted arrays (12.5M patterns at 16M positions would not fit as
/// dictionaries). Entries of `keys[i]` are `offsets[i]..<offsets[i + 1]`,
/// codes ascending.
struct EngramPatternMoves {
    /// Bits a packed lookup keeps for the move code, below the key.
    static let codeBits: UInt64 = 16
    static let maximumKeyBits: UInt64 = 64 - codeBits

    let keys: [UInt64]
    let offsets: [Int]
    let codes: [UInt16]
    let counts: [UInt32]
    /// Involved lookups per pattern (the sum of its counts).
    let involved: [UInt64]

    static func pack(key: UInt64, code: Int) -> UInt64 {
        precondition(key >> maximumKeyBits == 0, "key \(key) needs more than \(maximumKeyBits) bits")
        precondition(code >= 0 && code < 1 << codeBits, "move code \(code) does not fit in \(codeBits) bits")
        return key << codeBits | UInt64(code)
    }

    /// Sorts `packed` (one value per involved lookup) and run-length encodes
    /// it. Consumes the array's contents.
    init(packed: inout [UInt64]) {
        packed.sort()
        var keys: [UInt64] = []
        var offsets: [Int] = [0]
        var codes: [UInt16] = []
        var counts: [UInt32] = []
        var involved: [UInt64] = []
        var index = 0
        let codeMask = (UInt64(1) << Self.codeBits) - 1
        while index < packed.count {
            let value = packed[index]
            var end = index + 1
            while end < packed.count && packed[end] == value { end += 1 }
            let key = value >> Self.codeBits
            if keys.last != key {
                if !keys.isEmpty { offsets.append(codes.count) }
                keys.append(key)
                involved.append(0)
            }
            let run = end - index
            guard let count = UInt32(exactly: run) else { preconditionFailure("a (pattern, code) count above 2^32") }
            codes.append(UInt16(value & codeMask))
            counts.append(count)
            involved[involved.count - 1] += UInt64(run)
            index = end
        }
        if !keys.isEmpty { offsets.append(codes.count) }
        packed = []
        self.keys = keys
        self.offsets = offsets
        self.codes = codes
        self.counts = counts
        self.involved = involved
    }

    /// Index of `key` in `keys`, or nil.
    func index(of key: UInt64) -> Int? {
        var low = 0, high = keys.count
        while low < high {
            let mid = (low + high) / 2
            if keys[mid] < key { low = mid + 1 } else { high = mid }
        }
        return low < keys.count && keys[low] == key ? low : nil
    }

    /// The count of `code` in entries `range` (codes ascending), 0 if absent.
    static func count(of code: Int, in range: Range<Int>, codes: [UInt16], counts: [UInt32]) -> Int {
        var low = range.lowerBound, high = range.upperBound
        while low < high {
            let mid = (low + high) / 2
            if Int(codes[mid]) < code { low = mid + 1 } else { high = mid }
        }
        return low < range.upperBound && Int(codes[low]) == code ? Int(counts[low]) : 0
    }
}

/// Pass 4's recorder: every involved lookup of one key stream on the fit
/// half, packed, then sorted into `EngramPatternMoves`.
final class EngramFitLookupRecorder {
    let stream: EngramKeyStream
    private var packed: [UInt64] = []

    init(stream: EngramKeyStream) { self.stream = stream }

    func count(_ codes: EngramSquareCodes, policyIndex: Int) {
        let move = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        let regions = stream.regions
        stream.forEachKey(codes) { key, regionID in
            guard regionID >= 0,
                  let code = EngramMoveCode.code(from: move.from, to: move.to, region: regions[regionID]) else { return }
            packed.append(EngramPatternMoves.pack(key: key, code: code))
        }
    }

    var recordedLookups: Int { packed.count }

    /// The per-pattern counts; the recorder is empty afterwards.
    func finish() -> EngramPatternMoves { EngramPatternMoves(packed: &packed) }
}

/// One head of a hashed table at 2^b rows: every pattern's fit counts added
/// into the row its key hashes to. Entries of row r are
/// `offsets[r]..<offsets[r + 1]`, codes ascending.
struct EngramHashedRows {
    let rowBits: Int
    let head: Int
    let offsets: [Int]
    let codes: [UInt16]
    let counts: [UInt32]
    /// Involved fit lookups per row (all its patterns').
    let rowLookups: [UInt64]
    /// The row of each pattern, in `patterns.keys` order.
    let patternRows: [Int32]

    init(patterns: EngramPatternMoves, mixedKeys: [UInt64], rowBits: Int, head: Int) {
        precondition(mixedKeys.count == patterns.keys.count, "one mixed key per pattern")
        let rowCount = 1 << rowBits
        var patternRows = [Int32](repeating: 0, count: patterns.keys.count)
        var entriesPerRow = [Int](repeating: 0, count: rowCount + 1)
        var rowLookups = [UInt64](repeating: 0, count: rowCount)
        for p in patterns.keys.indices {
            let row = EngramRowHash.row(mixed: mixedKeys[p], head: head, rowBits: rowBits)
            patternRows[p] = Int32(row)
            entriesPerRow[row + 1] += patterns.offsets[p + 1] - patterns.offsets[p]
            rowLookups[row] += patterns.involved[p]
        }
        // Bucket every pattern's entries by row (counting sort), then sort and
        // merge each row's entries by code.
        for r in 0..<rowCount { entriesPerRow[r + 1] += entriesPerRow[r] }
        var cursor = entriesPerRow
        var bucketCodes = [UInt16](repeating: 0, count: patterns.codes.count)
        var bucketCounts = [UInt32](repeating: 0, count: patterns.codes.count)
        for p in patterns.keys.indices {
            let row = Int(patternRows[p])
            for e in patterns.offsets[p]..<patterns.offsets[p + 1] {
                bucketCodes[cursor[row]] = patterns.codes[e]
                bucketCounts[cursor[row]] = patterns.counts[e]
                cursor[row] += 1
            }
        }
        var offsets = [Int](repeating: 0, count: rowCount + 1)
        var codes: [UInt16] = []
        var counts: [UInt32] = []
        codes.reserveCapacity(patterns.codes.count)
        counts.reserveCapacity(patterns.codes.count)
        var scratch: [(code: UInt16, count: UInt32)] = []
        for r in 0..<rowCount {
            scratch.removeAll(keepingCapacity: true)
            for e in entriesPerRow[r]..<entriesPerRow[r + 1] { scratch.append((bucketCodes[e], bucketCounts[e])) }
            scratch.sort { $0.code < $1.code }
            for entry in scratch {
                if let lastCode = codes.last, codes.count > offsets[r], lastCode == entry.code {
                    let (sum, overflow) = counts[counts.count - 1].addingReportingOverflow(entry.count)
                    precondition(!overflow, "a row's count for one code above 2^32")
                    counts[counts.count - 1] = sum
                } else {
                    codes.append(entry.code)
                    counts.append(entry.count)
                }
            }
            offsets[r + 1] = codes.count
        }
        self.rowBits = rowBits
        self.head = head
        self.offsets = offsets
        self.codes = codes
        self.counts = counts
        self.rowLookups = rowLookups
        self.patternRows = patternRows
    }
}

/// How the heads of a hashed table are combined into one distribution over
/// the legal codes.
enum EngramHeadCombination: String, CaseIterable {
    /// p ∝ Π p_h^{1/H}: averaging log-probabilities, the analogue of summing
    /// the heads' embeddings into one set of logits.
    case geometric
    /// Mean of the heads' distributions.
    case arithmetic
}

/// Which lookups a score is summed over.
enum EngramCapacityPopulation: String, CaseIterable {
    /// Patterns seen ≥ `EngramRelevance.minimumCount` times in pass 1, the
    /// fifth pass's population.
    case eligible
    /// Every involved lookup of the key.
    case all
}

/// Low-rank move model over the eligible patterns (check 1): logit(k, m) =
/// u_k · v_m + b_m, v and b shared by all patterns, fitted on the fit half's
/// counts by full-batch Adam on the count-weighted cross-entropy over every
/// code in the vocabulary.
struct EngramLowRankModel {
    static let iterations = 400
    static let learningRate: Float = 0.02
    static let initScale: Float = 0.05
    static let convergenceWindow = 50
    /// Rows per parallel chunk of the fit.
    static let chunkRows = 8192

    let width: Int
    /// Sorted; patterns with at least one fit involved lookup.
    let patternKeys: [UInt64]
    /// Pattern-major, `width` per pattern.
    let u: [Float]
    /// Vocabulary index of each move code; the last index is "other" (codes
    /// the fit half never played).
    let vocabularyIndex: [Int32]
    let vocabularySize: Int
    /// Code-major, `width` per code.
    let v: [Float]
    let b: [Float]
    /// Fit loss in bits per fit involved lookup, by iteration.
    let lossBits: [Double]

    var parameterCount: Int { patternKeys.count * width + vocabularySize * (width + 1) }

    /// (loss − final loss) / final loss over the last `convergenceWindow` iterations.
    var relativeChangeOverWindow: Double {
        guard let last = lossBits.last, lossBits.count > Self.convergenceWindow, last > 0 else { return .nan }
        return (lossBits[lossBits.count - 1 - Self.convergenceWindow] - last) / last
    }

    func patternIndex(of key: UInt64) -> Int? {
        var low = 0, high = patternKeys.count
        while low < high {
            let mid = (low + high) / 2
            if patternKeys[mid] < key { low = mid + 1 } else { high = mid }
        }
        return low < patternKeys.count && patternKeys[low] == key ? low : nil
    }

    /// The model's distribution over `legalCodes` (renormalised over them).
    func legalDistribution(pattern: Int, legalCodes: [Int]) -> [Double] {
        var logits = [Double](repeating: 0, count: legalCodes.count)
        let uBase = pattern * width
        for (i, code) in legalCodes.enumerated() {
            let m = code < vocabularyIndex.count ? Int(vocabularyIndex[code]) : vocabularySize - 1
            var z = Double(b[m])
            let vBase = m * width
            for j in 0..<width { z += Double(u[uBase + j]) * Double(v[vBase + j]) }
            logits[i] = z
        }
        let top = logits.max() ?? 0
        var total = 0.0
        for i in logits.indices { logits[i] = exp(logits[i] - top); total += logits[i] }
        return logits.map { $0 / total }
    }

    /// Fits the model on `patterns`' counts for the keys in `eligible`.
    static func fit(patterns: EngramPatternMoves, eligible: Set<UInt64>, width: Int, seed: UInt64,
                    progress: (String) -> Void) -> EngramLowRankModel {
        precondition(width > 0, "width must be positive")
        // Patterns and vocabulary.
        var patternIndices: [Int] = []
        for p in patterns.keys.indices where eligible.contains(patterns.keys[p]) { patternIndices.append(p) }
        let codeSpace = 1 << Int(EngramPatternMoves.codeBits)
        var seen = [Bool](repeating: false, count: codeSpace)
        for p in patternIndices { for e in patterns.offsets[p]..<patterns.offsets[p + 1] { seen[Int(patterns.codes[e])] = true } }
        var vocabularyIndex = [Int32](repeating: -1, count: codeSpace)
        var vocabularySize = 0
        for code in 0..<codeSpace where seen[code] { vocabularyIndex[code] = Int32(vocabularySize); vocabularySize += 1 }
        let other = vocabularySize
        vocabularySize += 1
        for code in 0..<codeSpace where vocabularyIndex[code] < 0 { vocabularyIndex[code] = Int32(other) }
        let rows = patternIndices.count
        let codes = vocabularySize
        precondition(rows > 0, "no eligible pattern has a fit lookup")

        // Count-weighted targets, sparse per pattern.
        var targetOffsets = [Int](repeating: 0, count: rows + 1)
        var targetCodes: [Int32] = []
        var targetCounts: [Float] = []
        var rowWeight = [Float](repeating: 0, count: rows)
        var globalCounts = [Double](repeating: 0, count: codes)
        var total = 0.0
        for (r, p) in patternIndices.enumerated() {
            for e in patterns.offsets[p]..<patterns.offsets[p + 1] {
                let m = vocabularyIndex[Int(patterns.codes[e])]
                targetCodes.append(m)
                targetCounts.append(Float(patterns.counts[e]))
                globalCounts[Int(m)] += Double(patterns.counts[e])
            }
            targetOffsets[r + 1] = targetCodes.count
            rowWeight[r] = Float(patterns.involved[p])
            total += Double(patterns.involved[p])
        }
        let inverseTotal = Float(1 / total)

        // Parameters and Adam state, in manually managed buffers: the chunks
        // write disjoint slices of them concurrently.
        var generator = DCMRandom(seed: DCMRandomStreams.childSeed(parent: seed, name: "engram.capacity.width.\(width)"))
        let u = FloatBuffer(count: rows * width)
        for i in 0..<u.count { u[i] = (generator.nextUnitFloat() * 2 - 1) * initScale }
        let v = FloatBuffer(count: codes * width)
        for i in 0..<v.count { v[i] = (generator.nextUnitFloat() * 2 - 1) * initScale }
        let b = FloatBuffer(count: codes)
        for m in 0..<codes { b[m] = Float(log((globalCounts[m] + 1) / (total + Double(codes)))) }
        let adamU = AdamState(count: u.count), adamV = AdamState(count: v.count), adamB = AdamState(count: b.count)

        let chunkCount = (rows + chunkRows - 1) / chunkRows
        let vTransposed = FloatBuffer(count: width * codes)
        let gradU = FloatBuffer(count: u.count)
        let gradV = FloatBuffer(count: v.count)
        let gradB = FloatBuffer(count: codes)
        let partialV = FloatBuffer(count: chunkCount * codes * width)
        let partialB = FloatBuffer(count: chunkCount * codes)
        let partialLoss = SharedBuffer<Double>(count: chunkCount)
        var lossBits: [Double] = []
        lossBits.reserveCapacity(iterations)
        let targetOffsetsCopy = targetOffsets, targetCodesCopy = targetCodes, targetCountsCopy = targetCounts
        let rowWeightCopy = rowWeight

        for iteration in 1...iterations {
            vDSP_mtrans(v.base, 1, vTransposed.base, 1, vDSP_Length(width), vDSP_Length(codes))
            DispatchQueue.concurrentPerform(iterations: chunkCount) { chunk in
                let r0 = chunk * chunkRows
                let n = min(chunkRows, rows - r0)
                let g = FloatBuffer(count: n * codes)
                let gT = FloatBuffer(count: codes * n)
                // logits = U_chunk · Vᵀ, then + b per row.
                vDSP_mmul(u.base + r0 * width, 1, vTransposed.base, 1, g.base, 1,
                          vDSP_Length(n), vDSP_Length(codes), vDSP_Length(width))
                var loss = 0.0
                for i in 0..<n {
                    let row = g.base + i * codes
                    vDSP_vadd(row, 1, b.base, 1, row, 1, vDSP_Length(codes))
                    var top: Float = 0
                    vDSP_maxv(row, 1, &top, vDSP_Length(codes))
                    var negTop = -top
                    vDSP_vsadd(row, 1, &negTop, row, 1, vDSP_Length(codes))
                    // −log softmax(m) = log Σ exp(shifted) − shifted(m), read before exponentiating.
                    let r = r0 + i
                    var targetShifted = 0.0
                    for t in targetOffsetsCopy[r]..<targetOffsetsCopy[r + 1] {
                        targetShifted += Double(targetCountsCopy[t]) * Double(row[Int(targetCodesCopy[t])])
                    }
                    var count32 = Int32(codes)
                    vvexpf(row, row, &count32)
                    var sum: Float = 0
                    vDSP_sve(row, 1, &sum, vDSP_Length(codes))
                    loss += Double(rowWeightCopy[r]) * Double(log(sum)) - targetShifted
                    // G = (weight · softmax − counts) / total.
                    var scale = rowWeightCopy[r] / sum * inverseTotal
                    vDSP_vsmul(row, 1, &scale, row, 1, vDSP_Length(codes))
                    for t in targetOffsetsCopy[r]..<targetOffsetsCopy[r + 1] {
                        row[Int(targetCodesCopy[t])] -= targetCountsCopy[t] * inverseTotal
                    }
                }
                partialLoss[chunk] = loss
                // dU_chunk = G · V; dV partial = Gᵀ · U_chunk; db partial = column sums of G.
                vDSP_mmul(g.base, 1, v.base, 1, gradU.base + r0 * width, 1,
                          vDSP_Length(n), vDSP_Length(width), vDSP_Length(codes))
                vDSP_mtrans(g.base, 1, gT.base, 1, vDSP_Length(codes), vDSP_Length(n))
                vDSP_mmul(gT.base, 1, u.base + r0 * width, 1, partialV.base + chunk * codes * width, 1,
                          vDSP_Length(codes), vDSP_Length(width), vDSP_Length(n))
                let pb = partialB.base + chunk * codes
                for m in 0..<codes { pb[m] = 0 }
                for i in 0..<n { vDSP_vadd(pb, 1, g.base + i * codes, 1, pb, 1, vDSP_Length(codes)) }
            }
            // Reduce the chunks in chunk order (deterministic).
            for k in 0..<gradV.count { gradV[k] = 0 }
            for m in 0..<codes { gradB[m] = 0 }
            var loss = 0.0
            for chunk in 0..<chunkCount {
                vDSP_vadd(gradV.base, 1, partialV.base + chunk * codes * width, 1, gradV.base, 1, vDSP_Length(gradV.count))
                vDSP_vadd(gradB.base, 1, partialB.base + chunk * codes, 1, gradB.base, 1, vDSP_Length(codes))
                loss += partialLoss[chunk]
            }
            lossBits.append(loss / total / log(2))
            adamU.step(u, gradient: gradU, iteration: iteration)
            adamV.step(v, gradient: gradV, iteration: iteration)
            adamB.step(b, gradient: gradB, iteration: iteration)
            if iteration % 100 == 0 {
                progress("width \(width): iteration \(iteration), fit loss \(String(format: "%.5f", lossBits[lossBits.count - 1])) bits")
            }
        }
        return EngramLowRankModel(width: width, patternKeys: patternIndices.map { patterns.keys[$0] }, u: u.array(),
                                  vocabularyIndex: vocabularyIndex, vocabularySize: vocabularySize, v: v.array(),
                                  b: b.array(), lossBits: lossBits)
    }

    /// A buffer the fit's chunks share inside `concurrentPerform`.
    ///
    /// `@unchecked Sendable` because the compiler cannot see the discipline:
    /// within one `concurrentPerform`, every chunk only reads the buffers it
    /// does not own (U, Vᵀ, b, V) and writes only its own disjoint slice of
    /// the ones it does (its rows of dU, its block of the partial dV / db, its
    /// loss slot); nothing else touches them until `concurrentPerform`
    /// returns. Freed when the fit releases it.
    private final class SharedBuffer<Element: Numeric>: @unchecked Sendable {
        let base: UnsafeMutablePointer<Element>
        let count: Int
        init(count: Int) {
            self.count = count
            base = UnsafeMutablePointer<Element>.allocate(capacity: max(count, 1))
            base.initialize(repeating: 0, count: max(count, 1))
        }
        deinit { base.deallocate() }
        subscript(index: Int) -> Element {
            get { base[index] }
            set { base[index] = newValue }
        }
        func array() -> [Element] { Array(UnsafeBufferPointer(start: base, count: count)) }
    }
    private typealias FloatBuffer = SharedBuffer<Float>

    /// Adam (Kingma & Ba) with bias correction, β 0.9 / 0.999.
    private final class AdamState {
        let m: FloatBuffer
        let s: FloatBuffer
        init(count: Int) {
            m = FloatBuffer(count: count)
            s = FloatBuffer(count: count)
        }

        func step(_ parameters: FloatBuffer, gradient: FloatBuffer, iteration: Int) {
            let beta1: Float = 0.9, beta2: Float = 0.999, epsilon: Float = 1e-8
            let correction1 = 1 - pow(beta1, Float(iteration))
            let correction2 = 1 - pow(beta2, Float(iteration))
            let rate = EngramLowRankModel.learningRate
            let p = parameters.base, g = gradient.base, mb = m.base, sb = s.base
            for i in 0..<parameters.count {
                mb[i] = beta1 * mb[i] + (1 - beta1) * g[i]
                sb[i] = beta2 * sb[i] + (1 - beta2) * g[i] * g[i]
                p[i] -= rate * (mb[i] / correction1) / ((sb[i] / correction2).squareRoot() + epsilon)
            }
        }
    }
}

/// Collisions of one hashed configuration (check 2), over fit-half involved
/// lookups: a pattern "owns" a row when it holds ≥ `cleanShare` of the row's
/// lookups, and is "crowded out" when it holds < `crowdedShare` in every head.
struct EngramCollisionStats {
    static let cleanShare = 0.9
    static let crowdedShare = 0.5

    struct Shares {
        var lookups: UInt64 = 0
        var withCleanRow: UInt64 = 0
        var crowdedEverywhere: UInt64 = 0
    }

    let rowBits: Int
    let heads: Int
    var byPopulation: [EngramCapacityPopulation: Shares] = [:]
    /// Share of head 0's rows holding at least one pattern.
    var occupiedRowShare = 0.0

    /// `tables[h]` is head h at `rowBits`; uses heads 0..<heads.
    init(patterns: EngramPatternMoves, eligible: Set<UInt64>, tables: [EngramHashedRows], heads: Int) {
        precondition(heads >= 1 && heads <= tables.count, "heads within the built tables")
        let rowBits = tables[0].rowBits
        precondition(tables.allSatisfy { $0.rowBits == rowBits }, "one row count per configuration")
        self.rowBits = rowBits
        self.heads = heads
        var all = Shares(), eligibleShares = Shares()
        for p in patterns.keys.indices {
            let n = patterns.involved[p]
            var best = 0.0
            for h in 0..<heads {
                let table = tables[h]
                let share = Double(n) / Double(table.rowLookups[Int(table.patternRows[p])])
                best = max(best, share)
            }
            let clean = best >= Self.cleanShare
            let crowded = best < Self.crowdedShare
            all.lookups += n
            if clean { all.withCleanRow += n }
            if crowded { all.crowdedEverywhere += n }
            if eligible.contains(patterns.keys[p]) {
                eligibleShares.lookups += n
                if clean { eligibleShares.withCleanRow += n }
                if crowded { eligibleShares.crowdedEverywhere += n }
            }
        }
        byPopulation[.all] = all
        byPopulation[.eligible] = eligibleShares
        let occupied = tables[0].rowLookups.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
        occupiedRowShare = Double(occupied) / Double(tables[0].rowLookups.count)
    }
}

/// Pass 5's scorer for the sixth pass: every involved lookup of one key
/// stream on the score half, scored exactly (the pattern's own fit counts),
/// through hashed rows (1…`heads` heads at each row count, both
/// combinations) and through each low-rank model (eligible patterns only).
/// All use `EngramLegality.heldOutChoiceBits`' formula and pseudocount.
final class EngramCapacityScorer {
    struct Tally: Equatable {
        var lookups = 0
        var bits = 0.0
        /// The exact table's bits on the same lookups.
        var exactBits = 0.0
    }

    struct HashKey: Hashable {
        let rowBits: Int
        let heads: Int
        let combination: EngramHeadCombination
        let population: EngramCapacityPopulation
    }

    let stream: EngramKeyStream
    let patterns: EngramPatternMoves
    let eligible: Set<UInt64>
    /// `tables[i][h]`: row count `rowBitsList[i]`, head h.
    let tables: [[EngramHashedRows]]
    let rowBitsList: [Int]
    let heads: Int
    let models: [EngramLowRankModel]

    private(set) var exact: [EngramCapacityPopulation: Tally] = [:]
    /// Flat, indexed by `hashedIndex`: updated per lookup, so no dictionary.
    private var hashedTallies: [Tally]
    /// By model index, eligible lookups.
    private(set) var widths: [Tally]
    private(set) var playedNotLegal = 0

    init(stream: EngramKeyStream, patterns: EngramPatternMoves, eligible: Set<UInt64>, tables: [[EngramHashedRows]],
         heads: Int, models: [EngramLowRankModel]) {
        precondition(tables.allSatisfy { $0.count >= heads }, "every row count has the heads scored")
        self.stream = stream
        self.patterns = patterns
        self.eligible = eligible
        self.tables = tables
        rowBitsList = tables.map { $0[0].rowBits }
        self.heads = heads
        self.models = models
        widths = Array(repeating: Tally(), count: models.count)
        for population in EngramCapacityPopulation.allCases { exact[population] = Tally() }
        hashedTallies = Array(repeating: Tally(),
                              count: tables.count * heads * Self.combinations.count * Self.populations.count)
    }

    private static let combinations = EngramHeadCombination.allCases
    private static let populations = EngramCapacityPopulation.allCases
    private static let eligibleSlot = slot(of: .eligible)
    private static let allSlot = slot(of: .all)
    private static func slot(of population: EngramCapacityPopulation) -> Int {
        guard let slot = populations.firstIndex(of: population) else { preconditionFailure("every population has a slot") }
        return slot
    }

    private func hashedIndex(table: Int, headCount: Int, combination: Int, population: Int) -> Int {
        ((table * heads + headCount - 1) * Self.combinations.count + combination) * Self.populations.count + population
    }

    /// One hashed configuration's tally (zero lookups if never scored).
    func hashed(_ key: HashKey) -> Tally {
        guard let table = rowBitsList.firstIndex(of: key.rowBits), (1...heads).contains(key.heads),
              let combination = Self.combinations.firstIndex(of: key.combination),
              let population = Self.populations.firstIndex(of: key.population) else { return Tally() }
        return hashedTallies[hashedIndex(table: table, headCount: key.heads, combination: combination, population: population)]
    }

    func count(_ codes: EngramSquareCodes, policyIndex: Int, legal: [(from: Int, to: Int)]) {
        let played = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        let regions = stream.regions
        let alpha = EngramHeldOutScorer.pseudocount
        stream.forEachKey(codes) { key, regionID in
            guard regionID >= 0 else { return }
            let region = regions[regionID]
            guard let playedCode = EngramMoveCode.code(from: played.from, to: played.to, region: region) else { return }
            let (legalCodes, playedWasLegal) = EngramLegality.legalCodes(legal, region: region, playedCode: playedCode)
            if !playedWasLegal { playedNotLegal += 1 }
            guard let playedIndex = legalCodes.firstIndex(of: playedCode) else {
                preconditionFailure("legalCodes always holds the played code")
            }
            let isEligible = eligible.contains(key)
            let populations: [EngramCapacityPopulation] = isEligible ? [.eligible, .all] : [.all]

            // Exact: the pattern's own fit counts.
            var exactCounts = [Int](repeating: 0, count: legalCodes.count)
            if let p = patterns.index(of: key) {
                let range = patterns.offsets[p]..<patterns.offsets[p + 1]
                for (i, code) in legalCodes.enumerated() {
                    exactCounts[i] = EngramPatternMoves.count(of: code, in: range, codes: patterns.codes, counts: patterns.counts)
                }
            }
            let exactBits = EngramLegality.heldOutChoiceBits(playedIndex: playedIndex, legalCounts: exactCounts,
                                                              pseudocount: alpha)
            for population in populations {
                exact[population]?.lookups += 1
                exact[population]?.bits += exactBits
            }

            // Hashed rows.
            let mixed = EngramRowHash.mixed(key)
            let legalCount = Double(legalCodes.count)
            var logSum = [Double](repeating: 0, count: legalCodes.count)
            var probabilitySum = [Double](repeating: 0, count: legalCodes.count)
            var counts = [Int](repeating: 0, count: legalCodes.count)
            for (t, rowBits) in rowBitsList.enumerated() {
                for i in legalCodes.indices { logSum[i] = 0; probabilitySum[i] = 0 }
                for h in 0..<heads {
                    let table = tables[t][h]
                    let row = EngramRowHash.row(mixed: mixed, head: h, rowBits: rowBits)
                    let range = table.offsets[row]..<table.offsets[row + 1]
                    var mass = 0
                    for (i, code) in legalCodes.enumerated() {
                        counts[i] = EngramPatternMoves.count(of: code, in: range, codes: table.codes, counts: table.counts)
                        mass += counts[i]
                    }
                    for i in legalCodes.indices {
                        let p = EngramLegality.heldOutProbability(count: Double(counts[i]), mass: Double(mass),
                                                                  legalCodeCount: legalCodes.count, pseudocount: alpha)
                        logSum[i] += log(p)
                        probabilitySum[i] += p
                    }
                    let headCount = h + 1
                    // Geometric: p ∝ exp(mean log p_h), renormalised over L.
                    let scale = 1 / Double(headCount)
                    var top = -Double.infinity
                    for i in legalCodes.indices { top = max(top, logSum[i] * scale) }
                    var z = 0.0
                    for i in legalCodes.indices { z += exp(logSum[i] * scale - top) }
                    let geometric = exp(logSum[playedIndex] * scale - top) / z
                    let arithmetic = probabilitySum[playedIndex] / Double(headCount)
                    for (c, combination) in Self.combinations.enumerated() {
                        let value: Double
                        switch combination {
                        case .geometric: value = log2(geometric) + log2(legalCount)
                        case .arithmetic: value = log2(arithmetic) + log2(legalCount)
                        }
                        for slot in [Self.allSlot, Self.eligibleSlot] where slot == Self.allSlot || isEligible {
                            let index = hashedIndex(table: t, headCount: headCount, combination: c, population: slot)
                            hashedTallies[index].lookups += 1
                            hashedTallies[index].bits += value
                            hashedTallies[index].exactBits += exactBits
                        }
                    }
                }
            }

            // Low-rank models: the exact formula with counts n_L · q.
            guard isEligible else { return }
            let fitMass = exactCounts.reduce(0, +)
            for (w, model) in models.enumerated() {
                let bits: Double
                if fitMass > 0, let pattern = model.patternIndex(of: key) {
                    let q = model.legalDistribution(pattern: pattern, legalCodes: legalCodes)
                    let p = EngramLegality.heldOutProbability(count: Double(fitMass) * q[playedIndex], mass: Double(fitMass),
                                                              legalCodeCount: legalCodes.count, pseudocount: alpha)
                    bits = log2(p) + log2(legalCount)
                } else {
                    // No fit count on L: uniform over L, as the exact table.
                    bits = 0
                }
                widths[w].lookups += 1
                widths[w].bits += bits
                widths[w].exactBits += exactBits
            }
        }
    }
}

/// The sixth pass's CSV files.
enum EngramCapacityCSV {
    private static func f(_ value: Double) -> String { String(format: "%.6f", value) }

    /// Check 1: held-out bits by row width, beside the exact table.
    static func width(_ scorer: EngramCapacityScorer) -> String {
        var text = "width,parameters,fit_loss_bits_per_involved,relative_loss_change_last_\(EngramLowRankModel.convergenceWindow),"
            + "scored_lookups,held_out_choice_bits_per_involved,exact_bits_per_involved,gap_to_exact\n"
        for (model, t) in zip(scorer.models, scorer.widths) {
            let per = t.lookups > 0 ? t.bits / Double(t.lookups) : 0
            let exact = t.lookups > 0 ? t.exactBits / Double(t.lookups) : 0
            text += "\(model.width),\(model.parameterCount),\(f(model.lossBits.last ?? .nan)),"
                + "\(f(model.relativeChangeOverWindow)),\(t.lookups),\(f(per)),\(f(exact)),\(f(exact - per))\n"
        }
        if let e = scorer.exact[.eligible] {
            let per = e.lookups > 0 ? e.bits / Double(e.lookups) : 0
            text += "exact,,,,\(e.lookups),\(f(per)),\(f(per)),\(f(0))\n"
        }
        return text
    }

    /// Check 2: held-out bits through hashed rows, beside the exact table on
    /// the same lookups.
    static func hash(_ scorer: EngramCapacityScorer) -> String {
        var text = "row_bits,rows_per_head,heads,parameters_per_width_unit,combination,population,lookups,"
            + "hashed_bits_per_involved,exact_bits_per_involved,gap_to_exact\n"
        for rowBits in scorer.rowBitsList {
            for heads in 1...scorer.heads {
                for combination in EngramHeadCombination.allCases where heads > 1 || combination == .geometric {
                    for population in EngramCapacityPopulation.allCases {
                        let key = EngramCapacityScorer.HashKey(rowBits: rowBits, heads: heads, combination: combination,
                                                               population: population)
                        let t = scorer.hashed(key)
                        let per = t.lookups > 0 ? t.bits / Double(t.lookups) : 0
                        let exact = t.lookups > 0 ? t.exactBits / Double(t.lookups) : 0
                        text += "\(rowBits),\(1 << rowBits),\(heads),\(heads << rowBits),\(combination.rawValue),"
                            + "\(population.rawValue),\(t.lookups),\(f(per)),\(f(exact)),\(f(exact - per))\n"
                    }
                }
            }
        }
        return text
    }

    static func collisions(_ stats: [EngramCollisionStats]) -> String {
        var text = "row_bits,heads,population,fit_involved_lookups,share_with_clean_row,share_crowded_everywhere,"
            + "occupied_row_share\n"
        for s in stats {
            for population in EngramCapacityPopulation.allCases {
                let shares = s.byPopulation[population] ?? .init()
                let total = Double(max(shares.lookups, 1))
                text += "\(s.rowBits),\(s.heads),\(population.rawValue),\(shares.lookups),"
                    + "\(f(Double(shares.withCleanRow) / total)),\(f(Double(shares.crowdedEverywhere) / total)),"
                    + "\(f(s.occupiedRowShare))\n"
            }
        }
        return text
    }
}

/// The sixth pass's fixed configuration (owner go, 2026-12-02).
enum EngramCapacityCheck {
    /// The key the checks size a table for.
    static let set = EngramFeatureSet.patch3x3Square
    /// Rows per head: 2^17 … 2^21 (3 × 21 = 63 bits of one 64-bit mix).
    static let rowBits = Array(17...21)
    static let heads = 3
    static let widths = [4, 8, 16, 32, 64]
}
