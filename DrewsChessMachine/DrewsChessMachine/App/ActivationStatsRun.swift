import Accelerate
import CryptoKit
import Foundation

/// What F3's statistics, R7's statistics per unit and A5's quiet matches
/// share (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F3, R7, A5):
/// the readback networks, their agreement with production, the chunked
/// readback over a sample, and the accumulators.
enum ActivationStatsRun {
    /// Positions per readback submission (the pilot ladder's rung within the
    /// plan's 512 MB per chunk: one 128-channel site is 16 MB at 512).
    static let defaultChunkPositions = 512
    /// Top activations kept per unit (A5's top boards).
    static let heapCapacity = 32
    /// Positions per Gram batch on (position, square) rows: 64 × 64 = 4,096
    /// rows, ≈ 95 MB feature-major at R-mxrv's ≈ 3,050 columns.
    static let gramPositionsPerBatch = 64

    /// The readback networks' agreement with production inference on a
    /// puzzle set, under the map's intact rule (at most one puzzle in a
    /// thousand changes solved): the graph that produced a site's values is
    /// the one whose outputs are compared.
    struct Agreement: Codable, Equatable, Sendable {
        /// The sites the checked network reads.
        let sites: [String]
        let set: String
        let setFingerprintSHA256: String
        let puzzles: Int
        let solveDifferences: Int
        let maxNLLDifference: Double
        let withinTolerance: Bool
        /// Outside the tolerance, and accepted by name
        /// (`--activation-allow-readback-difference`): a site whose own
        /// tensor production never materializes, so reading it changes how
        /// the op after it is computed (every `block<i>.branch` on R-mxrv:
        /// conv2's output, fused into the merge). Its values are still the
        /// site as computed up to its dtype's rounding of that one tensor;
        /// the network's outputs are what move. Never beyond
        /// `AblationPropagation.maximumAllowedDifferenceFraction` of the
        /// puzzles (the bound every named readback allowance shares): an
        /// allowance covers that fusion effect, never a broken graph.
        let differenceAllowed: Bool
        let chunkPositions: Int
        /// How the checked network read a `block<i>.branch` site
        /// (`AblationBranchReadback`): written only for a materialized copy.
        /// Absent means the branch tensor itself was read — the only reading
        /// before the option, and still the default — or a site that is not
        /// a branch.
        var branchReadback: AblationBranchReadback?

        /// Whether statistics taken through this network may be used.
        var accepted: Bool { withinTolerance || differenceAllowed }

        /// Whether a network moving `solveDifferences` of `puzzles` may be
        /// allowed to differ by name at all.
        static func allowable(solveDifferences: Int, puzzles: Int) -> Bool {
            Double(solveDifferences) <= AblationPropagation.maximumAllowedDifferenceFraction * Double(puzzles)
        }

        /// Refuses a stored agreement that is not `site`'s own, was measured
        /// on another set (fingerprint and size, when known), whose flags
        /// contradict its counts, or that is neither within tolerance nor
        /// allowed where an allowance may be read. Counts are range-checked
        /// before any arithmetic.
        func validate(site: String, puzzles expectedPuzzles: Int?, setFingerprintSHA256: String?,
                      allowsNamedDifference: Bool, source: String) throws {
            guard sites == [site], puzzles > 0, puzzles == expectedPuzzles ?? puzzles,
                  (0...puzzles).contains(solveDifferences), (1...8_192).contains(chunkPositions),
                  setFingerprintSHA256 == nil || self.setFingerprintSHA256 == setFingerprintSHA256 else {
                throw AblationRunFolder.FolderError.mismatch("\(source): the readback check is not \(site)'s on the run's set")
            }
            let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: solveDifferences, puzzles: puzzles)
            // The 1.31 % bound (`allowable`) is the writer's: files written
            // before it existed stay readable under their schema.
            guard withinTolerance == within, !(within && differenceAllowed),
                  within || (differenceAllowed && allowsNamedDifference) else {
                throw AblationRunFolder.FolderError.mismatch("\(source): \(site)'s readback network does not agree with "
                    + "production" + (allowsNamedDifference ? " and was not allowed to differ by name" : ""))
            }
        }

        enum CodingKeys: String, CodingKey {
            case sites, set, puzzles
            case differenceAllowed = "difference_allowed"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case solveDifferences = "solve_differences"
            case maxNLLDifference = "max_nll_difference"
            case withinTolerance = "within_tolerance"
            case chunkPositions = "chunk_positions"
            case branchReadback = "branch_readback"
        }
    }
}

/// One readback network per site (`ChessNetwork.ablationReadback`), each
/// holding the model's weights and reading only its own site, run on the
/// same boards one after another.
///
/// One network per site, as the ablation map builds one per site: a single
/// network reading all 26 of R-mxrv's sites moved 806 of 90,378 large-set
/// puzzles against production (max |ΔNLL| 0.30; pilot on DCM-3033), because
/// reading every intermediate in fp32 makes MPSGraph materialize tensors it
/// otherwise fuses in bf16; a one- or two-site network leaves production
/// bit-identical (phase 4's intact records). Every site's values for a chunk
/// come from the same positions, so cross-site products are unaffected.
///
/// `@unchecked Sendable`: every property is set in `init` and never changes;
/// each network serializes its own passes on its queue.
final class ActivationReadbackNetworks: @unchecked Sendable {
    /// The sites read, in build order, each with its network.
    let sites: [AblationReadbackSite]
    private let networks: [ChessNetwork]
    let file: ModelCheckpointFile
    /// How every `block<i>.branch` network reads its site.
    let branchReadback: AblationBranchReadback

    /// Networks for `names` (nil: every site of the model with a unit
    /// tensor), each loaded with `file`'s weights; branch sites read as
    /// `branchReadback` says (`AblationBranchReadback`).
    init(file: ModelCheckpointFile, sites names: [String]?, label: String,
         branchReadback: AblationBranchReadback = .direct) throws {
        self.file = file
        self.branchReadback = branchReadback
        // The site list without weights (never run).
        let catalog = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: names.map(Set.init), ablationReadback: true,
                                       ablationBranchReadback: branchReadback)
        var sites: [AblationReadbackSite] = []
        var networks: [ChessNetwork] = []
        for site in catalog.ablationReadbackSites {
            let network = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSiteFilter: [site.id.description], ablationReadback: true,
                                           ablationBranchReadback: branchReadback)
            network.commandQueue.label = "\(label).\(site.id)"
            let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
            guard file.weights.count >= baseCount else {
                throw AblationError.passFailed("the model holds \(file.weights.count) tensors, fewer than the network's \(baseCount)")
            }
            try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
            guard let read = network.ablationReadbackSites.first, network.ablationReadbackSites.count == 1 else {
                throw AblationError.passFailed("the readback network of \(site.id) reads \(network.ablationReadbackSites.count) sites")
            }
            sites.append(read)
            networks.append(network)
        }
        self.sites = sites
        self.networks = networks
    }

    /// Every site's values for `count` boards (`count × elementsPerPosition`
    /// each, position-major), one submission per site.
    func read(boards: [Float], count: Int) throws -> [AblationSiteID: [Float]] {
        var out: [AblationSiteID: [Float]] = [:]
        for (site, network) in zip(sites, networks) {
            let values: [Float] = try autoreleasepool {
                let result = try runBlocking { try await network.evaluateReadbackPass(boards: boards, count: count) }
                guard let values = result.sites[site.id] else { throw AblationError.passFailed("no readback of \(site.id)") }
                return values
            }
            out[site.id] = values
        }
        return out
    }

    /// One site's values for `count` boards (`count × elementsPerPosition`,
    /// position-major), from that site's network alone: a pass that walks
    /// the sites one after another (A3's second pass) runs one network per
    /// submission instead of all of them.
    func read(site id: AblationSiteID, boards: [Float], count: Int) throws -> [Float] {
        guard let index = sites.firstIndex(where: { $0.id == id }) else {
            throw AblationError.passFailed("no readback network of \(id)")
        }
        let network = networks[index]
        return try autoreleasepool {
            let result = try runBlocking { try await network.evaluateReadbackPass(boards: boards, count: count) }
            guard let values = result.sites[id] else { throw AblationError.passFailed("no readback of \(id)") }
            return values
        }
    }

    /// Each network's agreement with production on `battery` (production
    /// run once at the same `chunk` — bf16 results can depend on the
    /// batch's shape — or `production` when the caller has it at that
    /// chunk), site by site.
    /// `progress` hears each site's result.
    func agreements(battery: ProbeModelCLI.ProbeBattery, production: AblationPassRecord? = nil, chunk: Int,
                    allowingDifferenceAt allowed: Set<String> = [],
                    progress: (ActivationStatsRun.Agreement) -> Void) throws -> [ActivationStatsRun.Agreement] {
        let unknown = allowed.subtracting(sites.map(\.id.description))
        guard unknown.isEmpty else {
            throw AblationError.passFailed("a difference is allowed at \(unknown.sorted().joined(separator: ", ")), "
                + "which these networks do not read")
        }
        let probes = battery.testSet.probes
        let encoding = file.architecture.inputEncoding
        let classes = file.architecture.valueHeadClasses
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
        let reference = try production
            ?? AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes, chunk: chunk)
        var out: [ActivationStatsRun.Agreement] = []
        for (site, network) in zip(sites, networks) {
            var record = AblationPassRecord(classes: classes)
            var start = 0
            while start < probes.count {
                let end = min(start + chunk, probes.count)
                let planes = AblationMapCLI.concatenated(boards[start..<end])
                let count = end - start
                let result = try autoreleasepool {
                    try runBlocking { try await network.evaluateReadbackPass(boards: planes, count: count) }
                }
                _ = try record.append(probes: probes[start..<end], policy: result.policy, valueProbs: result.valueProbs,
                                      frozenRivals: nil)
                start = end
            }
            let differences = zip(record.solved, reference.solved).filter { $0 != $1 }.count
            let maxNLL = zip(record.nll, reference.nll).map { abs(Double($0) - Double($1)) }.max() ?? 0
            let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: differences, puzzles: probes.count)
            let agreement = ActivationStatsRun.Agreement(
                sites: [site.id.description], set: battery.label, setFingerprintSHA256: battery.testSet.fingerprintSHA256,
                puzzles: probes.count, solveDifferences: differences, maxNLLDifference: maxNLL, withinTolerance: within,
                differenceAllowed: !within && allowed.contains(site.id.description)
                    && ActivationStatsRun.Agreement.allowable(solveDifferences: differences, puzzles: probes.count),
                chunkPositions: chunk, branchReadback: copiesBranch(site.id) ? branchReadback : nil)
            progress(agreement)
            out.append(agreement)
        }
        return out
    }

    /// Whether `id`'s network reads a materialized copy (only branch sites
    /// have one).
    private func copiesBranch(_ id: AblationSiteID) -> Bool {
        guard branchReadback == .materializedCopy, case .blockBranch = id else { return false }
        return true
    }

    /// Each site's moments over `positions`, in chunks of `chunk`: R7's
    /// statistics per unit.
    func siteMoments(positions: [(state: GameState, history: [GameState])], chunk: Int) throws
        -> [AblationSiteID: ActivationStatistics] {
        let encoding = file.architecture.inputEncoding
        var moments: [AblationSiteID: ActivationStatistics] = [:]
        for site in sites {
            moments[site.id] = ActivationStatistics(units: site.unitCount, squares: site.squaresPerUnit)
        }
        var start = 0
        while start < positions.count {
            let end = min(start + chunk, positions.count)
            var planes: [Float] = []
            planes.reserveCapacity((end - start) * BoardEncoder.tensorLength(for: encoding))
            for position in positions[start..<end] {
                planes += BoardEncoder.encode(position.state, history: position.history, encoding: encoding)
            }
            let values = try read(boards: planes, count: end - start)
            for site in sites {
                guard let siteValues = values[site.id], var statistics = moments[site.id] else {
                    throw AblationError.passFailed("no readback of site \(site.id)")
                }
                try siteValues.withUnsafeBufferPointer { try statistics.accumulate($0, positions: end - start) }
                moments[site.id] = statistics
            }
            start = end
        }
        return moments
    }
}

/// F3's accumulators over a sample, fed one readback chunk at a time (every
/// chunk from one fold): per fold the moments of every site, a Gram matrix
/// over (position, square) rows and one over position rows (with the board
/// labels when `labels`), and over the whole sample each unit's top
/// activations. A paired pass (`--activation-pair-stats`) feeds two models'
/// sites under prefixed names and keeps only the Gram matrices.
final class ActivationStatsAccumulator {
    /// One site as the layouts name it.
    struct SiteSpec: Equatable, Sendable {
        /// The name in the layouts (`block2.state`, or `A:block2.state` in a
        /// paired pass).
        let name: String
        let units: Int
        let squares: Int
        var hasSquares: Bool { squares > 1 }
    }

    let sites: [SiteSpec]
    let withLabels: Bool
    let withMoments: Bool
    let squareLayout: ActivationFeatureLayout
    let positionLayout: ActivationFeatureLayout
    private(set) var moments: [ActivationSample.Fold: [String: ActivationStatistics]] = [:]
    private(set) var squareGrams: [ActivationSample.Fold: ActivationGram] = [:]
    private(set) var positionGrams: [ActivationSample.Fold: ActivationGram] = [:]
    private(set) var heaps: [String: ActivationTopActivations] = [:]

    init(sites: [SiteSpec], withLabels: Bool, withMoments: Bool) {
        self.sites = sites
        self.withLabels = withLabels
        self.withMoments = withMoments
        let described = sites.map { (name: $0.name, units: $0.units, hasSquares: $0.hasSquares) }
        squareLayout = ActivationFeatureLayout(rows: .positionSquare, sites: described,
                                               labels: withLabels ? ActivationConceptLabels.squareNames : [])
        positionLayout = ActivationFeatureLayout(rows: .position, sites: described,
                                                 labels: withLabels ? ActivationConceptLabels.globalNames : [])
        for fold in ActivationSample.Fold.allCases {
            squareGrams[fold] = ActivationGram(dimension: squareLayout.dimension)
            positionGrams[fold] = ActivationGram(dimension: positionLayout.dimension)
            if withMoments {
                moments[fold] = Dictionary(uniqueKeysWithValues: sites.map {
                    ($0.name, ActivationStatistics(units: $0.units, squares: $0.squares))
                })
            }
        }
        if withMoments {
            for site in sites {
                heaps[site.name] = ActivationTopActivations(units: site.units, squares: site.squares,
                                                            capacity: ActivationStatsRun.heapCapacity)
            }
        }
    }

    /// Adds one chunk of `count` positions, all of `fold`: `values[name]` is
    /// the site's readback (`count × units × squares`, position-major),
    /// `sampleIndices[j]` chunk position j's index in the sample,
    /// `squareLabels[j]` / `globalLabels[j]` its labels (when `withLabels`).
    func add(fold: ActivationSample.Fold, count: Int, values: [String: [Float]], sampleIndices: [Int],
             squareLabels: [[Double]], globalLabels: [[Double]]) throws {
        guard sampleIndices.count == count else {
            throw ActivationStatistics.StatisticsError.shape("\(sampleIndices.count) sample indices for \(count) positions")
        }
        if withLabels {
            guard squareLabels.count == count, globalLabels.count == count else {
                throw ActivationStatistics.StatisticsError.shape("labels for \(squareLabels.count) / \(globalLabels.count) "
                    + "of \(count) positions")
            }
        }
        // Every site checked before any accumulator changes: a refused chunk
        // leaves nothing half-added (the paired pass keeps no moments, so
        // this is its only finiteness check).
        for site in sites {
            guard let data = values[site.name], data.count == count * site.units * site.squares else {
                throw ActivationStatistics.StatisticsError.shape("site \(site.name): \(values[site.name]?.count ?? 0) values, "
                    + "expected \(count * site.units * site.squares)")
            }
            try data.withUnsafeBufferPointer { try ActivationStatistics.requireFinite($0, what: "site \(site.name)") }
        }
        for site in sites {
            guard let data = values[site.name] else { continue }
            if withMoments {
                guard var statistics = moments[fold]?[site.name], var heap = heaps[site.name] else {
                    throw ActivationStatistics.StatisticsError.shape("no accumulator for \(site.name)")
                }
                // Moments first: they refuse a non-finite chunk before any
                // heap or Gram matrix sees it.
                try data.withUnsafeBufferPointer { try statistics.accumulate($0, positions: count) }
                try data.withUnsafeBufferPointer { try heap.offer($0, positions: count, sampleIndices: sampleIndices) }
                moments[fold]?[site.name] = statistics
                heaps[site.name] = heap
            }
        }
        guard let squareGram = squareGrams[fold], let positionGram = positionGrams[fold] else {
            throw ActivationStatistics.StatisticsError.shape("no Gram matrix for fold \(fold.rawValue)")
        }
        var first = 0
        while first < count {
            let last = min(first + ActivationStatsRun.gramPositionsPerBatch, count)
            let rows = try squareRows(values: values, positions: first..<last, labels: squareLabels)
            try rows.withUnsafeBufferPointer { try squareGram.add(featureMajor: $0, rows: (last - first) * 64) }
            first = last
        }
        let rows = try positionRows(values: values, count: count, labels: globalLabels)
        try rows.withUnsafeBufferPointer { try positionGram.add(featureMajor: $0, rows: count) }
    }

    /// Feature-major (position, square) rows of `positions` (chunk indices):
    /// column (j, square) for chunk position `positions.lowerBound + j`.
    func squareRows(values: [String: [Float]], positions: Range<Int>, labels: [[Double]]) throws -> [Double] {
        let squares = ChessNetwork.boardSize * ChessNetwork.boardSize
        let n = positions.count * squares
        let layout = squareLayout
        var out = [Double](repeating: 0, count: layout.dimension * n)
        try out.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            // The constant column.
            var one = 1.0
            vDSP_vfillD(&one, base, 1, vDSP_Length(n))
            for site in sites where site.hasSquares {
                guard let block = layout.block(.site, site.name), let norm = layout.block(.norm, site.name),
                      let data = values[site.name] else {
                    throw ActivationStatistics.StatisticsError.shape("site \(site.name) missing from the layout or readback")
                }
                data.withUnsafeBufferPointer { source in
                    guard let from = source.baseAddress else { return }
                    for (j, p) in positions.enumerated() {
                        for unit in 0..<site.units {
                            vDSP_vspdp(from + (p * site.units + unit) * squares, 1,
                                       base + (block.offset + unit) * n + j * squares, 1, vDSP_Length(squares))
                        }
                    }
                }
                let normRow = base + norm.offset * n
                for unit in 0..<site.units {
                    let row = base + (block.offset + unit) * n
                    vDSP_vmaD(row, 1, row, 1, normRow, 1, normRow, 1, vDSP_Length(n))
                }
            }
            if withLabels {
                let count = ActivationConceptLabels.squareNames.count
                guard let first = layout.block(.label, ActivationConceptLabels.squareNames[0]) else {
                    throw ActivationStatistics.StatisticsError.shape("no label columns in the layout")
                }
                for (j, p) in positions.enumerated() {
                    let position = labels[p]
                    guard position.count == squares * count else {
                        throw ActivationStatistics.StatisticsError.shape("\(position.count) square label values")
                    }
                    for square in 0..<squares {
                        for label in 0..<count {
                            base[(first.offset + label) * n + j * squares + square] = position[square * count + label]
                        }
                    }
                }
            }
        }
        return out
    }

    /// Feature-major position rows of the chunk's `count` positions: a
    /// channel site's per-channel board mean, a hidden-unit site's units.
    func positionRows(values: [String: [Float]], count n: Int, labels: [[Double]]) throws -> [Double] {
        let layout = positionLayout
        var out = [Double](repeating: 0, count: layout.dimension * n)
        try out.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            var one = 1.0
            vDSP_vfillD(&one, base, 1, vDSP_Length(n))
            for site in sites {
                guard let block = layout.block(.site, site.name), let norm = layout.block(.norm, site.name),
                      let data = values[site.name] else {
                    throw ActivationStatistics.StatisticsError.shape("site \(site.name) missing from the layout or readback")
                }
                // Widened to Float64 before the board mean is summed.
                let perPosition = site.units * site.squares
                var wide = [Double](repeating: 0, count: perPosition)
                data.withUnsafeBufferPointer { source in
                    guard let from = source.baseAddress else { return }
                    for p in 0..<n {
                        vDSP_vspdp(from + p * perPosition, 1, &wide, 1, vDSP_Length(perPosition))
                        wide.withUnsafeBufferPointer { widened in
                            guard let start = widened.baseAddress else { return }
                            for unit in 0..<site.units {
                                var total = 0.0
                                vDSP_sveD(start + unit * site.squares, 1, &total, vDSP_Length(site.squares))
                                base[(block.offset + unit) * n + p] = total / Double(site.squares)
                            }
                        }
                    }
                }
                let normRow = base + norm.offset * n
                for unit in 0..<site.units {
                    let row = base + (block.offset + unit) * n
                    vDSP_vmaD(row, 1, row, 1, normRow, 1, normRow, 1, vDSP_Length(n))
                }
            }
            if withLabels {
                guard let first = layout.block(.label, ActivationConceptLabels.globalNames[0]) else {
                    throw ActivationStatistics.StatisticsError.shape("no label columns in the layout")
                }
                for p in 0..<n {
                    guard labels[p].count == ActivationConceptLabels.globalNames.count else {
                        throw ActivationStatistics.StatisticsError.shape("\(labels[p].count) global label values")
                    }
                    for (label, value) in labels[p].enumerated() { base[(first.offset + label) * n + p] = value }
                }
            }
        }
        return out
    }
}

/// F3's statistics output, one folder per model (or model pair):
/// `manifest.json` (what made it, what it read, where every block lies),
/// `stats.bin` (the Float64 blocks back to back, little-endian) and, for a
/// single model, `heaps.json` (each unit's top activations). The manifest is
/// written last, so a folder with a manifest is complete; `stats.bin`'s
/// SHA-256 is in it and checked on every read. Python reads a block with
/// `numpy.fromfile(path, '<f8', count, offset=8 * offset)`.
enum ActivationStatsFile {
    /// Schema 2 adds each site's centred sum of squares
    /// (`centred_sum_squares`, M2 = Σ(x − mean)² per unit and square over the
    /// fold), the input of every standard deviation
    /// (`ActivationStatistics.populationStandardDeviation`). Schema-1
    /// folders (phase 5's statistics of 782,000 and the twin, every folder
    /// before this) hold the raw sums only; their σ would be
    /// E[x²] − E[x]², which loses every digit of a unit whose spread is
    /// small beside its mean. No reader in the app takes a σ from a
    /// folder's moments (the probes, lenses and similarity read the Gram
    /// matrices), so schema-1 folders read as before, Gram matrices and all.
    static let schema = 2
    /// The schemas `read(folder:)` accepts.
    static let readableSchemas: ClosedRange<Int> = 1...2
    static let manifestName = "manifest.json"
    static let dataName = "stats.bin"
    static let heapsName = "heaps.json"

    struct ModelRef: Codable, Equatable, Sendable {
        /// `A` / `B` in a paired pass, `model` otherwise.
        let role: String
        let path: String
        let modelID: String
        let fileSHA256: String
        let encoding: String

        enum CodingKeys: String, CodingKey {
            case role, path, encoding
            case modelID = "model_id"
            case fileSHA256 = "file_sha256"
        }
    }

    struct SampleRef: Codable, Equatable, Sendable {
        let path: String
        let sha256: String
        let corpusID: String
        let positions: Int
        /// Per fold: positions and the digest of its game IDs
        /// (`ActivationSample.foldDigest`).
        let folds: [String: FoldRef]

        enum CodingKeys: String, CodingKey {
            case path, sha256, positions, folds
            case corpusID = "corpus_id"
        }
    }

    struct FoldRef: Codable, Equatable, Sendable {
        let positions: Int
        let digest: String
    }

    struct SiteRef: Codable, Equatable, Sendable {
        /// The name in the layouts (`A:` / `B:` prefixed in a paired pass).
        let name: String
        let site: String
        let role: String
        let units: Int
        let squares: Int
    }

    /// One Float64 block of `stats.bin`: `count` values from value `offset`.
    struct Block: Codable, Equatable, Sendable {
        /// `gram_square`, `gram_position`, or a moments block
        /// (`ActivationStatistics.blocks`: `sum`, `sum_squares`, …).
        let name: String
        let fold: String
        /// The site of a moments block; nil for a Gram matrix.
        let site: String?
        let offset: Int
        let count: Int
        /// A Gram matrix's rows (rows of the matrix, not of the data) and
        /// the observations behind it; a moments block's positions.
        let dimension: Int?
        let observations: Int
    }

    struct Manifest: Codable, Equatable, Sendable {
        let schema: Int
        let kind: String
        let build: Int
        let git: String
        let models: [ModelRef]
        let sample: SampleRef
        let chunkPositions: Int
        let sites: [SiteRef]
        let squareLabels: [String]
        let globalLabels: [String]
        let squareLayout: ActivationFeatureLayout
        let positionLayout: ActivationFeatureLayout
        /// Each model's readback network against production (`role`'s order).
        let agreements: [ActivationStatsRun.Agreement]
        let heapCapacity: Int?
        let blocks: [Block]
        let dataSHA256: String
        /// SHA-256 of `heaps.json` (nil when there is none: a paired pass).
        let heapsSHA256: String?
        let seconds: Double

        enum CodingKeys: String, CodingKey {
            case schema, kind, build, git, models, sample, sites, agreements, blocks, seconds
            case chunkPositions = "chunk_positions"
            case squareLabels = "square_labels"
            case globalLabels = "global_labels"
            case squareLayout = "square_layout"
            case positionLayout = "position_layout"
            case heapCapacity = "heap_capacity"
            case dataSHA256 = "data_sha256"
            case heapsSHA256 = "heaps_sha256"
        }
    }

    /// One unit's top activations as stored.
    struct HeapUnit: Codable, Equatable, Sendable {
        let unit: Int
        let entries: [ActivationTopActivations.Entry]
    }

    /// The accumulator's blocks in a fixed order (fold, Gram matrices, then
    /// each site's moments) and the bytes of `stats.bin`.
    static func encodeBlocks(_ accumulator: ActivationStatsAccumulator) throws -> (blocks: [Block], data: Data) {
        var blocks: [Block] = []
        var data = Data()
        var offset = 0
        func append(_ values: [Double], name: String, fold: ActivationSample.Fold, site: String?, dimension: Int?,
                    observations: Int) {
            blocks.append(Block(name: name, fold: fold.rawValue, site: site, offset: offset, count: values.count,
                                dimension: dimension, observations: observations))
            // Every Mac this app runs on is little-endian (Apple silicon), so
            // the values' own bytes are the file's.
            values.withUnsafeBytes { data.append(contentsOf: $0) }
            offset += values.count
        }
        for fold in ActivationSample.Fold.allCases {
            guard let square = accumulator.squareGrams[fold], let position = accumulator.positionGrams[fold] else {
                throw ActivationStatistics.StatisticsError.shape("no Gram matrices for fold \(fold.rawValue)")
            }
            append(square.matrix, name: "gram_square", fold: fold, site: nil, dimension: square.dimension,
                   observations: square.rows)
            append(position.matrix, name: "gram_position", fold: fold, site: nil, dimension: position.dimension,
                   observations: position.rows)
            for site in accumulator.sites {
                guard let moments = accumulator.moments[fold]?[site.name] else { continue }
                for block in moments.blocks {
                    append(block.values, name: block.name, fold: fold, site: site.name, dimension: nil,
                           observations: moments.positions)
                }
            }
        }
        return (blocks, data)
    }

    /// Writes a new statistics folder at `folder` (refused if anything is
    /// there): data, heaps, then the manifest naming the data's hash.
    static func write(folder: URL,
                      manifest: (_ blocks: [Block], _ dataSHA256: String, _ heapsSHA256: String?) -> Manifest,
                      accumulator: ActivationStatsAccumulator) throws {
        let (blocks, data) = try encodeBlocks(accumulator)
        let digest = AblationRunFolder.hex(SHA256.hash(data: data))
        _ = try FileSafety.createNewDirectory(at: folder)
        _ = try FileSafety.writeNewFile(data, at: folder.appendingPathComponent(dataName))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var heapsDigest: String?
        if accumulator.withMoments {
            var heaps: [String: [HeapUnit]] = [:]
            for site in accumulator.sites {
                guard let heap = accumulator.heaps[site.name] else { continue }
                heaps[site.name] = (0..<heap.units).map { HeapUnit(unit: $0, entries: heap.sorted(unit: $0)) }
            }
            let heapsData = try encoder.encode(heaps)
            heapsDigest = AblationRunFolder.hex(SHA256.hash(data: heapsData))
            _ = try FileSafety.writeNewFile(heapsData, at: folder.appendingPathComponent(heapsName))
        }
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        _ = try FileSafety.writeNewFile(try encoder.encode(manifest(blocks, digest, heapsDigest)),
                                        at: folder.appendingPathComponent(manifestName))
    }

    /// A written folder: its manifest, and its data checked against the
    /// manifest's hash.
    struct Stored {
        let folder: URL
        let manifest: Manifest
        let data: Data

        /// The values of the block named `name` (of `fold`, `site`).
        func block(_ name: String, fold: ActivationSample.Fold, site: String? = nil) throws -> [Double] {
            guard let block = manifest.blocks.first(where: { $0.name == name && $0.fold == fold.rawValue && $0.site == site }) else {
                throw ActivationStatistics.StatisticsError.shape("no block \(name) of fold \(fold.rawValue) site \(site ?? "-")")
            }
            let values = data.count / 8
            guard block.offset >= 0, block.count >= 0, block.offset <= values, block.count <= values - block.offset else {
                throw ActivationStatistics.StatisticsError.shape("block \(name) lies outside the data")
            }
            let start = block.offset * 8, end = (block.offset + block.count) * 8
            // Little-endian file, little-endian host (see `encodeBlocks`).
            return [Double](unsafeUninitializedCapacity: block.count) { target, initialized in
                data[(data.startIndex + start)..<(data.startIndex + end)].withUnsafeBytes { raw in
                    UnsafeMutableRawBufferPointer(target).copyMemory(from: raw)
                }
                initialized = block.count
            }
        }

        /// Each site's units' top activations, checked against the
        /// manifest's hash and against the sites and sample they describe
        /// (every unit once, at most the capacity, squares and positions in
        /// range, finite values), so a swapped or edited file is refused
        /// before any index is used.
        func heaps() throws -> [String: [HeapUnit]] {
            guard let expected = manifest.heapsSHA256, let capacity = manifest.heapCapacity else {
                throw ActivationStatistics.StatisticsError.shape("these statistics hold no top activations")
            }
            let data = try Data(contentsOf: folder.appendingPathComponent(heapsName))
            guard AblationRunFolder.hex(SHA256.hash(data: data)) == expected else {
                throw ActivationStatistics.StatisticsError.shape("\(heapsName) does not match its manifest's SHA-256")
            }
            let heaps = try JSONDecoder().decode([String: [HeapUnit]].self, from: data)
            let positions = manifest.sample.positions
            guard (1...4_096).contains(capacity), (1...100_000_000).contains(positions) else {
                throw ActivationStatistics.StatisticsError.shape("top activations with capacity \(capacity) over \(positions) positions")
            }
            for (name, units) in heaps {
                guard let site = manifest.sites.first(where: { $0.name == name }),
                      (1...1_000_000).contains(site.units), site.units == units.count,
                      site.squares == 1 || site.squares == 64 else {
                    throw ActivationStatistics.StatisticsError.shape("top activations of an unknown or malformed site \(name)")
                }
                // Every unit once, in order, each with the full ranked list
                // of distinct (position, square) observations.
                let expected = min(capacity, positions * site.squares)
                for (index, unit) in units.enumerated() {
                    let entries = unit.entries
                    // Ranges first; then distinct squares of distinct positions.
                    guard unit.unit == index, entries.count == expected,
                          entries.allSatisfy({ $0.value.isFinite && (0..<site.squares).contains($0.square)
                              && (0..<positions).contains($0.position) }),
                          Set(entries.map { $0.position * 64 + $0.square }).count == entries.count,
                          zip(entries, entries.dropFirst()).allSatisfy({ ActivationTopActivations.ranksBelow($1, $0) }) else {
                        throw ActivationStatistics.StatisticsError.shape("\(name) unit \(index): top activations malformed")
                    }
                }
            }
            return heaps
        }
    }

    /// The moments blocks of each site in a folder of `schema`, in the
    /// writer's order: the raw sums (schema 1), then the centred sum of
    /// squares (schema 2, `ActivationStatistics.blockNames`).
    static func momentBlockNames(schema: Int) throws -> [String] {
        switch schema {
        case 1: return ActivationStatistics.blockNames.filter { $0 != ActivationStatistics.centredSumSquaresBlockName }
        case 2: return ActivationStatistics.blockNames
        default: throw ActivationStatistics.StatisticsError.shape("statistics schema \(schema), not one of \(readableSchemas)")
        }
    }

    /// The blocks the writer (`encodeBlocks`) produces for `manifest`, in its
    /// order: per fold the two Gram matrices, then (statistics with moments,
    /// which are the ones with top activations) every site's moments.
    static func canonicalBlocks(_ manifest: Manifest) throws -> [(name: String, fold: String, site: String?)] {
        let momentNames = try momentBlockNames(schema: manifest.schema)
        var out: [(name: String, fold: String, site: String?)] = []
        for fold in ActivationSample.Fold.allCases {
            out += [("gram_square", fold.rawValue, nil), ("gram_position", fold.rawValue, nil)]
            guard manifest.heapCapacity != nil else { continue }
            for site in manifest.sites {
                out += momentNames.map { ($0, fold.rawValue, site.name) }
            }
        }
        return out
    }

    /// Refuses a manifest (unhashed, editable) that does not describe the
    /// bytes the writer wrote: the blocks in the writer's order, each starting
    /// where the last ended and the last ending at the file's end (so no
    /// edited offset can point one fold's block at another's bytes, nor swap
    /// two); each fold's count non-negative and the counts summing to the
    /// sample; each Gram block square, its observations the fold's rows; the
    /// layouts exactly the ones the site list and labels build (so no edited
    /// name can move a site's columns); before any consumer indexes by them.
    /// One readback check per site, in the site list's order, each valid
    /// (`Agreement.validate`). Every reader (concept probes, lenses,
    /// representation similarity, the microscope) relies on these checks, so
    /// they are made here, once: a site whose readback network neither agreed
    /// with production nor was allowed to differ by name is never read.
    static func validateAgreements(_ manifest: Manifest) throws {
        // One check per site (an extra check naming no site would vanish in
        // the flattened list and past the end of `zip`).
        guard manifest.agreements.count == manifest.sites.count,
              manifest.agreements.flatMap(\.sites) == manifest.sites.map(\.site) else {
            throw ActivationStatistics.StatisticsError.shape("the manifest's readback checks are not its sites in order")
        }
        for (agreement, site) in zip(manifest.agreements, manifest.sites) {
            try agreement.validate(site: site.site, puzzles: nil, setFingerprintSHA256: nil, allowsNamedDifference: true,
                                   source: "\(manifestName) of \(site.name)")
        }
    }

    static func validateBlocks(_ manifest: Manifest, values: Int) throws {
        let expected = try canonicalBlocks(manifest)
        guard manifest.blocks.count == expected.count,
              zip(manifest.blocks, expected).allSatisfy({ $0.name == $1.name && $0.fold == $1.fold && $0.site == $1.site }) else {
            throw ActivationStatistics.StatisticsError.shape("the manifest's blocks are not the writer's blocks in its order")
        }
        var next = 0
        for block in manifest.blocks {
            guard block.offset == next, block.count >= 0, block.count <= values - next else {
                throw ActivationStatistics.StatisticsError.shape("block \(block.name) of fold \(block.fold) does not continue "
                    + "\(dataName) at value \(next)")
            }
            next += block.count
        }
        guard next == values else {
            throw ActivationStatistics.StatisticsError.shape("\(dataName) holds \(values) values, its blocks \(next)")
        }
        // The site list first (its widths build the layouts): units in range,
        // 1 or 64 squares, the writer's names (`role:site` in a paired file,
        // the site itself otherwise), each (role, site) once, the roles the
        // models'.
        // The writer's models: one `model`, or `A` then `B`; and its readback
        // checks, one per site in the site list's order (when recorded).
        guard manifest.models.map(\.role) == (manifest.kind == "pair" ? ["A", "B"] : ["model"]) else {
            throw ActivationStatistics.StatisticsError.shape("the manifest's models are not the writer's (\(manifest.models.map(\.role)))")
        }
        try validateAgreements(manifest)
        let roles = Set(manifest.models.map(\.role))
        var seenSites = Set<String>()
        var columns = 0
        for site in manifest.sites {
            let expectedName = manifest.kind == "pair" ? "\(site.role):\(site.site)" : site.site
            guard (1...ActivationFeatureLayout.maximumDimension).contains(site.units), site.squares == 1 || site.squares == 64,
                  site.name == expectedName, roles.contains(site.role), seenSites.insert(site.name).inserted,
                  case let (sum, overflow) = columns.addingReportingOverflow(site.units), !overflow,
                  sum <= ActivationFeatureLayout.maximumDimension else {
                throw ActivationStatistics.StatisticsError.shape("site \(site.name) is malformed, repeated or too wide")
            }
            columns = sum
        }
        let described = manifest.sites.map { (name: $0.name, units: $0.units, hasSquares: $0.squares > 1) }
        guard manifest.squareLayout == ActivationFeatureLayout(rows: .positionSquare, sites: described, labels: manifest.squareLabels),
              manifest.positionLayout == ActivationFeatureLayout(rows: .position, sites: described, labels: manifest.globalLabels) else {
            throw ActivationStatistics.StatisticsError.shape("the manifest's layouts are not the ones its sites and labels build")
        }
        var total = 0
        for fold in ActivationSample.Fold.allCases {
            guard let positions = manifest.sample.folds[fold.rawValue]?.positions, positions >= 0,
                  case let (sum, overflow) = total.addingReportingOverflow(positions), !overflow else {
                throw ActivationStatistics.StatisticsError.shape("fold \(fold.rawValue)'s count is missing, negative or too large")
            }
            total = sum
            // Each site's moments: one value per unit and square, over the
            // fold's positions (the denominator every mean is read with).
            for block in manifest.blocks where block.fold == fold.rawValue && block.site != nil {
                guard let site = manifest.sites.first(where: { $0.name == block.site }),
                      block.count == site.units * site.squares, block.observations == positions else {
                    throw ActivationStatistics.StatisticsError.shape("moments block \(block.name) of \(block.site ?? "?") in fold "
                        + "\(fold.rawValue) is not the site's size or the fold's positions")
                }
            }
            for (name, layout, rowsPerPosition) in [("gram_square", manifest.squareLayout, 64),
                                                    ("gram_position", manifest.positionLayout, 1)] {
                guard let gram = manifest.blocks.first(where: { $0.name == name && $0.fold == fold.rawValue && $0.site == nil }),
                      let dimension = gram.dimension, (1...ActivationFeatureLayout.maximumDimension).contains(dimension),
                      gram.count == dimension * dimension,
                      case let (rows, overflow) = positions.multipliedReportingOverflow(by: rowsPerPosition), !overflow,
                      gram.observations == rows else {
                    throw ActivationStatistics.StatisticsError.shape("\(name) of fold \(fold.rawValue) is not square or not the "
                        + "fold's rows")
                }
                try layout.validate(dimension: dimension)
            }
        }
        guard total == manifest.sample.positions else {
            throw ActivationStatistics.StatisticsError.shape("the folds count \(total) positions, the sample \(manifest.sample.positions)")
        }
    }

    static func read(folder: URL) throws -> Stored {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: folder.appendingPathComponent(manifestName)))
        guard readableSchemas.contains(manifest.schema) else {
            throw ActivationStatistics.StatisticsError.shape("statistics schema \(manifest.schema), not one of \(readableSchemas)")
        }
        let data = try Data(contentsOf: folder.appendingPathComponent(dataName), options: .mappedIfSafe)
        guard AblationRunFolder.hex(SHA256.hash(data: data)) == manifest.dataSHA256 else {
            throw ActivationStatistics.StatisticsError.shape("\(dataName) does not match its manifest's SHA-256")
        }
        // The manifest (unhashed) says where every block and Gram column
        // lies. The blocks must tile `stats.bin` without overlap (an edited
        // offset cannot point one fold's block at another's bytes); each fold
        // has one Gram block of each kind, whose dimension is its layout's and
        // whose observations are the fold's rows; the layouts are the tiling
        // the accumulator writes. All before any consumer indexes by them.
        try validateBlocks(manifest, values: data.count / 8)
        return Stored(folder: folder, manifest: manifest, data: data)
    }
}
