import CryptoKit
import Foundation

/// R8, propagation (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`): how
/// removing one unit changes every site downstream of it, measured on a fixed
/// sample of puzzles as the mean |Δ| and mean Δ² per downstream unit against
/// the same network's intact activations.
///
/// This file holds the pure parts the CLI, the browser and the tests share:
/// the stratified sample, the "constant" rule on each unit's reference σ (R7's
/// statistics over the map's reference sample), and the product file (one per
/// ablated site).
/// The GPU side is `PropagationCLI`.
///
/// A "row" of a channel unit is one (position, square); of a hidden unit, one
/// position. Mean |Δ| is Σ|x − x₀| / rows, never |Σx − Σx₀| / rows: a unit with
/// mixed-sign changes would read as unchanged from sums (V-R8).
enum AblationPropagation {
    static let schema = 1

    /// The stream every sample is drawn from (`DCMRandomStreams`, `.probe`
    /// form, step 0) with `sampleSeed`.
    static let sampleStreamName = "propagation.sample"
    static let sampleSeed: UInt64 = 8
    /// Puzzles per sample: 1/88 of the large set, the plan's size.
    static let defaultPuzzles = 1_024
    /// Positions per submission by default: every downstream site's intact
    /// activations of a chunk are kept resident, and at 1,024 positions all
    /// 191,680 of R-mxrv's elements per position are 374 MB in bf16, inside
    /// the plan's 512 MB per readback (`maximumResidentBytes`).
    static let defaultChunkPositions = 1_024
    /// The plan's bound on one chunk's intact activations ("Cost and
    /// contention": a chunk's readback stays ≤ 512 MB); a larger chunk is
    /// refused per network, never run.
    static let maximumResidentBytes = 512 * 1_024 * 1_024
    /// The largest share of the puzzles a network allowed to differ by name
    /// may change, for every named readback allowance (propagation networks,
    /// and F3 / R7 / A5's readback networks through
    /// `ActivationStatsRun.Agreement.allowable`): twice phase 5's worst
    /// allowed readback network (591 of 90,378, 0.65 %), so an allowance
    /// covers the bf16 fusion effect, never a broken graph.
    static let maximumAllowedDifferenceFraction = 0.0131

    // MARK: - Sample

    /// The puzzles a product measures: indices into the run's set, drawn
    /// once, recorded in the manifest, and the same for every ablated site.
    struct Sample: Codable, Equatable, Sendable {
        let stream: String
        let seed: String
        /// Indices into the set, ascending.
        let indices: [Int]
        /// Puzzles per category in the sample (the strata).
        let categoryCounts: [String: Int]
        /// SHA-256 of the indices (little-endian Int64 each).
        let indicesSHA256: String

        enum CodingKeys: String, CodingKey {
            case stream, seed, indices
            case categoryCounts = "category_counts"
            case indicesSHA256 = "indices_sha256"
        }

        init(indices: [Int], categories: [String]) {
            stream = AblationPropagation.sampleStreamName
            seed = String(AblationPropagation.sampleSeed)
            self.indices = indices
            var counts: [String: Int] = [:]
            for index in indices { counts[categories[index], default: 0] += 1 }
            categoryCounts = counts
            indicesSHA256 = Self.digest(indices)
        }

        static func digest(_ indices: [Int]) -> String {
            var data = Data()
            for index in indices { withUnsafeBytes(of: Int64(index).littleEndian) { data.append(contentsOf: $0) } }
            return AblationRunFolder.hex(SHA256.hash(data: data))
        }
    }

    enum PropagationError: Error, LocalizedError, Equatable {
        case sample(String)
        case file(String)

        var errorDescription: String? {
            switch self {
            case .sample(let detail): return "propagation sample: \(detail)"
            case .file(let detail): return "propagation file: \(detail)"
            }
        }
    }

    /// `count` puzzle indices stratified by category: each category gets its
    /// share of `count` by largest remainder (ties to the category name), and
    /// within a category the puzzles are drawn without replacement by a
    /// seeded shuffle of its indices. Ascending. Refuses a count above the
    /// set or below 1.
    static func stratifiedSample(categories: [String], count: Int, seed: UInt64 = sampleSeed) throws -> [Int] {
        guard count >= 1, count <= categories.count else {
            throw PropagationError.sample("\(count) puzzles from a set of \(categories.count)")
        }
        var members: [String: [Int]] = [:]
        for (index, category) in categories.enumerated() { members[category, default: []].append(index) }
        let names = members.keys.sorted()
        let total = Double(categories.count)
        var quotas: [String: Int] = [:]
        var remainders: [(name: String, remainder: Double)] = []
        for name in names {
            let exact = Double(count) * Double(members[name]?.count ?? 0) / total
            quotas[name] = Int(exact.rounded(.down))
            remainders.append((name, exact - exact.rounded(.down)))
        }
        let left = count - quotas.values.reduce(0, +)
        let order = remainders.sorted { $0.remainder != $1.remainder ? $0.remainder > $1.remainder : $0.name < $1.name }
        for entry in order.prefix(left) { quotas[entry.name, default: 0] += 1 }
        var random = DCMRandomStreams(masterSeed: seed).generator(.probe(name: sampleStreamName, trainerStep: 0))
        var picked: [Int] = []
        for name in names {
            guard let quota = quotas[name], quota > 0, var pool = members[name] else { continue }
            pool.shuffle(using: &random)
            picked += pool.prefix(quota)
        }
        return picked.sorted()
    }

    // MARK: - Scale and the constant rule

    /// A unit is constant on the sample when its σ is at most this: a
    /// millionth of its site's median σ, and never below 1e-12 (a site whose
    /// median σ is 0 still has a floor). A constant unit's change is reported
    /// as absolute |Δ|, never a ratio.
    static func constantThreshold(siteMedianSigma: Double) -> Double {
        max(1e-6 * siteMedianSigma, 1e-12)
    }

    /// How one downstream unit changed: relative to its σ, or absolute when
    /// the unit is constant on the sample.
    enum UnitChange: Equatable, Sendable {
        case relative(Double)
        case constant(absolute: Double)

        /// The number a view colours by: the ratio, or the absolute change.
        var magnitude: Double {
            switch self {
            case .relative(let value), .constant(let value): return value
            }
        }
    }

    static func change(meanAbsolute: Double, sigma: Double, siteMedianSigma: Double) -> UnitChange {
        sigma <= constantThreshold(siteMedianSigma: siteMedianSigma)
            ? .constant(absolute: meanAbsolute) : .relative(meanAbsolute / sigma)
    }

    /// A unit's reference σ from its R7 summary. A unit whose every
    /// observation was equal (minimum = maximum) has σ = 0 exactly: the
    /// stored σ (E[x²] − E[x]² in fp64) can keep ~1e-8 of rounding there,
    /// which a zero site median would turn into a huge ratio.
    static func referenceSigma(_ summary: ActivationStatistics.UnitSummary) -> Double {
        summary.exactStandardDeviation
    }

    /// A change is resolved above this multiple of its unit's null-pass
    /// floor (`Tap.nullPassMeanAbsolute`).
    static let floorMultiple = 2.0

    /// Whether a unit's mean |Δ| stands above the measurement floor.
    static func resolved(meanAbsolute: Double, floor: Double) -> Bool {
        meanAbsolute > floorMultiple * floor
    }

    /// The median of `values` (the mean of the two middle ones for an even
    /// count); nil for none, so an empty input is never reported as a
    /// median of 0 — every caller says "not available" or refuses.
    static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    }

    // MARK: - The product file

    /// One downstream site of the ablated site.
    struct Tap: Codable, Equatable, Sendable {
        let site: String
        let units: Int
        /// Rows per position: 64 on a channel site, 1 on a hidden-unit site.
        let squares: Int
        /// Each unit's reference σ: R7's statistics of the site over the
        /// map's reference sample (`AblationRunFolder.siteStatistics`), every
        /// (position, square) one observation.
        let sigma: [Double]
        let medianSigma: Double
        /// Σ over units of the intact mean x² per row, on the R8 sample: the
        /// denominator of the site's relative L2.
        let intactMeanSquareTotal: Double
        /// The largest per-unit mean |Δ| of a pass that keeps every unit
        /// (the network measured against its own intact tensors): 0 when the
        /// measurement is exact.
        let nullPassMaxMeanAbsolute: Double
        /// Each unit's mean |Δ| in that pass: the measurement's floor. On a
        /// bf16 network a site whose producer is fused with the subtraction
        /// (a BN + activation or layer-norm epilogue) is compared unrounded
        /// against the intact tensor, which the readback rounds to bf16, so
        /// a kept pass reads about half a bf16 ulp per element there
        /// (deterministic: two kept passes agree bit for bit). A change at or
        /// below `floorMultiple` × this is not resolved.
        let nullPassMeanAbsolute: [Double]

        enum CodingKeys: String, CodingKey {
            case site, units, squares, sigma
            case medianSigma = "median_sigma"
            case intactMeanSquareTotal = "intact_mean_square_total"
            case nullPassMaxMeanAbsolute = "null_pass_max_mean_absolute"
            case nullPassMeanAbsolute = "null_pass_mean_absolute"
        }
    }

    /// One unit's pass of the map, as measured.
    struct Pass: Codable, Equatable, Sendable {
        let unit: String
        let method: String
    }

    /// The network's intact outputs on the sample against production
    /// inference, under the map's intact rule.
    struct Agreement: Codable, Equatable, Sendable {
        let puzzles: Int
        let solveDifferences: Int
        let maxNLLDifference: Double
        let withinTolerance: Bool
        /// Outside the tolerance and allowed by name (the run's
        /// `--ablation-allow-readback-difference`).
        let differenceAllowed: Bool

        enum CodingKeys: String, CodingKey {
            case puzzles
            case solveDifferences = "solve_differences"
            case maxNLLDifference = "max_nll_difference"
            case withinTolerance = "within_tolerance"
            case differenceAllowed = "difference_allowed"
        }

        /// Refuses an agreement over another puzzle count than its file's,
        /// whose flags contradict its counts, or that neither agreed with
        /// production nor was allowed to differ within
        /// `maximumAllowedDifferenceFraction`: the rule the writer applied,
        /// re-checked on read so an edited or foreign file is never shown.
        func validate(puzzles expectedPuzzles: Int) throws {
            guard puzzles == expectedPuzzles, puzzles > 0, (0...puzzles).contains(solveDifferences),
                  maxNLLDifference.isFinite, maxNLLDifference >= 0 else {
                throw PropagationError.file("the network's agreement covers \(puzzles) puzzles with \(solveDifferences) "
                    + "changes, not the file's \(expectedPuzzles)")
            }
            let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: solveDifferences, puzzles: puzzles)
            let allowable = Double(solveDifferences) <= maximumAllowedDifferenceFraction * Double(puzzles)
            guard withinTolerance == within, !(within && differenceAllowed), within || (differenceAllowed && allowable) else {
                throw PropagationError.file("the network's agreement with production (\(solveDifferences) of \(puzzles) "
                    + "puzzles change solved) is neither within tolerance nor allowed")
            }
        }
    }

    struct Header: Codable, Equatable, Sendable {
        let schema: Int
        let site: String
        let build: Int
        let git: String
        let modelFileSHA256: String
        let sampleIndicesSHA256: String
        let puzzles: Int
        let chunkPositions: Int
        /// The network's agreement with production; nil for a site with
        /// nothing downstream, where no network ran.
        let agreement: Agreement?
        let taps: [Tap]
        let passes: [Pass]

        enum CodingKeys: String, CodingKey {
            case schema, site, build, git, puzzles, agreement, taps, passes
            case modelFileSHA256 = "model_file_sha256"
            case sampleIndicesSHA256 = "sample_indices_sha256"
            case chunkPositions = "chunk_positions"
        }

        /// Float32 values per pass: per tap, per unit, mean |Δ| then mean Δ².
        var valuesPerPass: Int { taps.reduce(0) { $0 + 2 * $1.units } }
    }

    /// One ablated site's propagation: `magic`, the header's byte count
    /// (UInt32 LE), the header as JSON, then per pass (header order) per tap
    /// per unit the mean |Δ| and mean Δ² as Float32 LE.
    struct File: Equatable, Sendable {
        static let magic = Data("DCMPROP1".utf8)
        let header: Header
        let values: [Float]

        /// Units per tap and passes per file a reader accepts: far above any
        /// model (R-mxrv: 128 units, 256 passes per site), and small enough
        /// that no size computed from them overflows.
        static let maximumUnits = 1 << 20
        static let maximumPasses = 1 << 24

        /// Refuses a header whose sizes are out of range or disagree, and any
        /// value that is not a finite, non-negative mean (|Δ| and Δ² are
        /// both), so a corrupted file is an error, never a clear cell or a
        /// NaN L2.
        init(header: Header, values: [Float]) throws {
            for tap in header.taps {
                guard (1...Self.maximumUnits).contains(tap.units), tap.squares == 1 || tap.squares == 64,
                      tap.sigma.count == tap.units, tap.sigma.allSatisfy({ $0.isFinite && $0 >= 0 }),
                      tap.nullPassMeanAbsolute.count == tap.units,
                      tap.nullPassMeanAbsolute.allSatisfy({ $0.isFinite && $0 >= 0 }),
                      tap.medianSigma.isFinite, tap.medianSigma >= 0, tap.intactMeanSquareTotal.isFinite,
                      tap.intactMeanSquareTotal >= 0, tap.nullPassMaxMeanAbsolute.isFinite else {
                    throw PropagationError.file("tap \(tap.site): \(tap.sigma.count) σ for \(tap.units) units × \(tap.squares), "
                        + "or a scale out of range")
                }
            }
            // A network ran exactly when there is something downstream.
            switch (header.agreement, header.taps.isEmpty) {
            case (nil, true):
                break
            case (let agreement?, false):
                try agreement.validate(puzzles: header.puzzles)
            case (nil, false):
                throw PropagationError.file("taps without the network's agreement with production")
            case (.some, true):
                throw PropagationError.file("an agreement without taps (no network runs for a site with none)")
            }
            guard header.taps.count <= 4_096, header.passes.count <= Self.maximumPasses,
                  values.count == header.passes.count * header.valuesPerPass else {
                throw PropagationError.file("\(values.count) values for \(header.passes.count) passes of \(header.taps.count) taps")
            }
            guard values.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                throw PropagationError.file("a mean |Δ| or Δ² is negative or not finite")
            }
            self.header = header
            self.values = values
        }

        func encoded() throws -> Data {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let json = try encoder.encode(header)
            var data = Self.magic
            withUnsafeBytes(of: UInt32(json.count).littleEndian) { data.append(contentsOf: $0) }
            data.append(json)
            data.reserveCapacity(data.count + values.count * 4)
            for value in values { withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
            return data
        }

        init(decoding data: Data) throws {
            let magicCount = Self.magic.count
            guard data.count >= magicCount + 4, data.prefix(magicCount) == Self.magic else {
                throw PropagationError.file("not a propagation file")
            }
            let length = data.subdata(in: magicCount..<(magicCount + 4)).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) }
            let jsonStart = magicCount + 4
            guard Int(length) <= data.count - jsonStart else { throw PropagationError.file("header runs past the end") }
            let header = try JSONDecoder().decode(Header.self, from: data.subdata(in: jsonStart..<(jsonStart + Int(length))))
            guard header.schema == AblationPropagation.schema else {
                throw PropagationError.file("schema \(header.schema), not \(AblationPropagation.schema)")
            }
            let body = data.subdata(in: (jsonStart + Int(length))..<data.count)
            guard body.count % 4 == 0 else { throw PropagationError.file("body of \(body.count) bytes is not Float32 values") }
            let values = body.withUnsafeBytes { raw in
                (0..<(body.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
            }
            try self.init(header: header, values: values)
        }

        /// Where tap `tapIndex`'s values of `passIndex` start.
        private func offset(pass passIndex: Int, tap tapIndex: Int) -> Int {
            passIndex * header.valuesPerPass + header.taps[..<tapIndex].reduce(0) { $0 + 2 * $1.units }
        }

        func meanAbsolute(pass: Int, tap: Int, unit: Int) -> Double {
            Double(values[offset(pass: pass, tap: tap) + 2 * unit])
        }

        func meanSquare(pass: Int, tap: Int, unit: Int) -> Double {
            Double(values[offset(pass: pass, tap: tap) + 2 * unit + 1])
        }

        /// Unit `unit` of tap `tap` in pass `pass`, relative to its σ or
        /// absolute when constant.
        func change(pass: Int, tap: Int, unit: Int) -> UnitChange {
            let description = header.taps[tap]
            return AblationPropagation.change(meanAbsolute: meanAbsolute(pass: pass, tap: tap, unit: unit),
                                              sigma: description.sigma[unit], siteMedianSigma: description.medianSigma)
        }

        /// The tap's relative L2 change ‖Δ‖ / ‖x₀‖ over the sample; nil when
        /// the intact tensor is all zero.
        func relativeL2(pass: Int, tap: Int) -> Double? {
            let description = header.taps[tap]
            guard description.intactMeanSquareTotal > 0 else { return nil }
            let change = (0..<description.units).reduce(0.0) { $0 + meanSquare(pass: pass, tap: tap, unit: $1) }
            return (change / description.intactMeanSquareTotal).squareRoot()
        }
    }

    /// Per tap, per unit: the pass's Σ|Δ| and ΣΔ² summed over chunks
    /// (Float64), turned into means over the sample's rows at the end.
    struct PassAccumulator: Sendable {
        private(set) var absoluteSums: [[Double]]
        private(set) var squaredSums: [[Double]]

        init(units: [Int]) {
            absoluteSums = units.map { [Double](repeating: 0, count: $0) }
            squaredSums = absoluteSums
        }

        mutating func add(tap: Int, absolute: [Float], squared: [Float]) throws {
            guard absoluteSums.indices.contains(tap), absolute.count == absoluteSums[tap].count,
                  squared.count == absolute.count else {
                throw PropagationError.file("a pass's sums do not match tap \(tap)")
            }
            for unit in absolute.indices {
                absoluteSums[tap][unit] += Double(absolute[unit])
                squaredSums[tap][unit] += Double(squared[unit])
            }
        }

        /// The file's values for this pass: per tap, per unit, mean |Δ| and
        /// mean Δ² over `rows[tap]` rows.
        func means(rows: [Int]) -> [Float] {
            var out: [Float] = []
            for (tap, sums) in absoluteSums.enumerated() {
                let n = Double(rows[tap])
                for unit in sums.indices {
                    out.append(Float(sums[unit] / n))
                    out.append(Float(squaredSums[tap][unit] / n))
                }
            }
            return out
        }
    }
}

extension AblationRunFolder {
    /// The propagation product's manifest payload: the sample and one file
    /// per ablated site.
    struct PropagationPayload: Codable, Equatable, Sendable {
        static let schema = 1

        struct SiteFile: Codable, Equatable, Sendable {
            let site: String
            let file: String
            let build: Int
            let passes: Int
            let taps: Int
            /// Positions per submission of this site's network (bf16 results
            /// can depend on the batch's shape).
            let chunkPositions: Int

            enum CodingKeys: String, CodingKey {
                case site, file, build, passes, taps
                case chunkPositions = "chunk_positions"
            }
        }

        let sample: AblationPropagation.Sample
        let sites: [SiteFile]

        /// `self` with `updates` replacing those sites' files; earlier files
        /// are kept only when they measured the same sample.
        func merging(_ updates: [SiteFile], sample: AblationPropagation.Sample) -> PropagationPayload {
            let replaced = Set(updates.map(\.site))
            let kept = self.sample == sample ? sites.filter { !replaced.contains($0.site) } : []
            return PropagationPayload(sample: sample, sites: (kept + updates).sorted { $0.site < $1.site })
        }
    }

    static func propagationFileName(site: String, build: Int, contents: Data) -> String {
        "\(site).b\(build).\(hex(SHA256.hash(data: contents)).prefix(12)).prop"
    }

    /// Every propagation file of the run, by site, all read under one
    /// manifest: the one reader (the browser's "what feeds this unit" and the
    /// 3D view read them all). Refuses a file of another model or sample
    /// than the manifest's.
    static func propagationFiles(runFolder: URL, run: StoredRun) throws -> [String: AblationPropagation.File] {
        guard let product = try analysisProduct(named: .propagation, schema: PropagationPayload.schema,
                                                payload: PropagationPayload.self, runFolder: runFolder, run: run) else {
            return [:]
        }
        var files: [String: AblationPropagation.File] = [:]
        for entry in product.payload.sites {
            files[entry.site] = try propagationFile(entry, product: product, runFolder: runFolder)
        }
        return files
    }

    /// One entry's file: its bytes must hash to the digest its name carries
    /// (the name is unique to its contents), and it must be the entry's site
    /// on the product's model and sample.
    private static func propagationFile(_ entry: PropagationPayload.SiteFile,
                                        product: AnalysisProduct<PropagationPayload>,
                                        runFolder: URL) throws -> AblationPropagation.File {
        let url = analysisFolderURL(runFolder, product: .propagation).appendingPathComponent(entry.file)
        let data = try Data(contentsOf: url)
        guard propagationFileName(site: entry.site, build: entry.build, contents: data) == entry.file else {
            throw FolderError.mismatch("\(url.path): its contents do not match the digest in its name")
        }
        let file = try AblationPropagation.File(decoding: data)
        // The manifest's indices must still hash to its digest (an edited
        // index list would otherwise attribute the files to another sample).
        guard AblationPropagation.Sample.digest(product.payload.sample.indices) == product.payload.sample.indicesSHA256 else {
            throw FolderError.mismatch("the propagation manifest's sample indices do not match their digest")
        }
        guard file.header.site == entry.site, file.header.modelFileSHA256 == product.modelFileSHA256,
              file.header.chunkPositions == entry.chunkPositions,
              file.header.sampleIndicesSHA256 == product.payload.sample.indicesSHA256,
              file.header.puzzles == product.payload.sample.indices.count else {
            throw FolderError.mismatch("\(url.path) is not \(entry.site)'s propagation on the product's model and sample")
        }
        return file
    }
}
