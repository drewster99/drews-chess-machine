import Accelerate
import CryptoKit
import Foundation

/// What F3's statistics, R7's statistics per unit and A5's quiet matches
/// share (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F3, R7, A5):
/// the readback network, its agreement with production, the chunked
/// readback over a sample, and the accumulators.
enum ActivationStatsRun {
    /// Positions per readback submission: every site's fp32 readback at 512
    /// positions is 512 × 191,680 × 4 B = 374 MB on R-mxrv (the plan's
    /// ≤ 512 MB per chunk; the pilot ladder's only rung within it).
    static let defaultChunkPositions = 512
    /// Top activations kept per unit (A5's top boards).
    static let heapCapacity = 32
    /// Positions per Gram batch on (position, square) rows: 64 × 64 = 4,096
    /// rows, ≈ 95 MB feature-major at R-mxrv's ≈ 3,050 columns.
    static let gramPositionsPerBatch = 64

    // MARK: - Network

    /// A readback network (`ChessNetwork.ablationReadback`) holding `file`'s
    /// weights, reading `sites` (nil: every site with a unit tensor).
    static func readbackNetwork(file: ModelCheckpointFile, sites: Set<String>?, label: String) throws -> ChessNetwork {
        let network = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: sites, ablationReadback: true)
        network.commandQueue.label = label
        let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
        guard file.weights.count >= baseCount else {
            throw AblationError.passFailed("the model holds \(file.weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
        return network
    }

    /// The readback network's agreement with production inference on a
    /// puzzle set, under the map's intact rule (at most one puzzle in a
    /// thousand changes solved): the graph that produced the statistics is
    /// the one whose outputs are compared.
    struct Agreement: Codable, Equatable, Sendable {
        let set: String
        let setFingerprintSHA256: String
        let puzzles: Int
        let solveDifferences: Int
        let maxNLLDifference: Double
        let withinTolerance: Bool
        let chunkPositions: Int

        enum CodingKeys: String, CodingKey {
            case set, puzzles
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case solveDifferences = "solve_differences"
            case maxNLLDifference = "max_nll_difference"
            case withinTolerance = "within_tolerance"
            case chunkPositions = "chunk_positions"
        }
    }

    static func agreement(network: ChessNetwork, file: ModelCheckpointFile, battery: ProbeModelCLI.ProbeBattery,
                          production: AblationPassRecord? = nil, chunk: Int) throws -> Agreement {
        let probes = battery.testSet.probes
        let encoding = file.architecture.inputEncoding
        let classes = file.architecture.valueHeadClasses
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
        let reference = try production
            ?? AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes)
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
        return Agreement(set: battery.label, setFingerprintSHA256: battery.testSet.fingerprintSHA256, puzzles: probes.count,
                         solveDifferences: differences, maxNLLDifference: maxNLL,
                         withinTolerance: !AblationRunFolder.intactOutsideTolerance(solveDifferences: differences,
                                                                                   puzzles: probes.count),
                         chunkPositions: chunk)
    }

    // MARK: - Moments over a sample (R7)

    /// Each readback site's moments over `positions` (encoded with
    /// `encoding`), in chunks of `chunk`: R7's statistics per unit.
    static func siteMoments(network: ChessNetwork, positions: [(state: GameState, history: [GameState])],
                            encoding: InputEncoding, chunk: Int) throws -> [AblationSiteID: ActivationStatistics] {
        var moments: [AblationSiteID: ActivationStatistics] = [:]
        for site in network.ablationReadbackSites {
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
            let count = end - start
            let batch = planes
            try autoreleasepool {
                let result = try runBlocking { try await network.evaluateReadbackPass(boards: batch, count: count) }
                for site in network.ablationReadbackSites {
                    guard let values = result.sites[site.id], var statistics = moments[site.id] else {
                        throw AblationError.passFailed("no readback of site \(site.id)")
                    }
                    try values.withUnsafeBufferPointer { try statistics.accumulate($0, positions: count) }
                    moments[site.id] = statistics
                }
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
        for site in sites {
            guard let data = values[site.name], data.count == count * site.units * site.squares else {
                throw ActivationStatistics.StatisticsError.shape("site \(site.name): \(values[site.name]?.count ?? 0) values, "
                    + "expected \(count * site.units * site.squares)")
            }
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
                data.withUnsafeBufferPointer { source in
                    guard let from = source.baseAddress else { return }
                    for p in 0..<n {
                        for unit in 0..<site.units {
                            var mean = 0.0
                            if site.squares == 1 {
                                mean = Double(from[p * site.units + unit])
                            } else {
                                var total: Float = 0
                                vDSP_sve(from + (p * site.units + unit) * site.squares, 1, &total, vDSP_Length(site.squares))
                                mean = Double(total) / Double(site.squares)
                            }
                            base[(block.offset + unit) * n + p] = mean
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
    static let schema = 1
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
    static func write(folder: URL, manifest: (_ blocks: [Block], _ dataSHA256: String) -> Manifest,
                      accumulator: ActivationStatsAccumulator) throws {
        let (blocks, data) = try encodeBlocks(accumulator)
        let digest = AblationRunFolder.hex(SHA256.hash(data: data))
        _ = try FileSafety.createNewDirectory(at: folder)
        _ = try FileSafety.writeNewFile(data, at: folder.appendingPathComponent(dataName))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if accumulator.withMoments {
            var heaps: [String: [HeapUnit]] = [:]
            for site in accumulator.sites {
                guard let heap = accumulator.heaps[site.name] else { continue }
                heaps[site.name] = (0..<heap.units).map { HeapUnit(unit: $0, entries: heap.sorted(unit: $0)) }
            }
            _ = try FileSafety.writeNewFile(try encoder.encode(heaps), at: folder.appendingPathComponent(heapsName))
        }
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        _ = try FileSafety.writeNewFile(try encoder.encode(manifest(blocks, digest)),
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
            let start = block.offset * 8, end = (block.offset + block.count) * 8
            guard end <= data.count else { throw ActivationStatistics.StatisticsError.shape("block \(name) past the data's end") }
            // Little-endian file, little-endian host (see `encodeBlocks`).
            return [Double](unsafeUninitializedCapacity: block.count) { target, initialized in
                data[(data.startIndex + start)..<(data.startIndex + end)].withUnsafeBytes { raw in
                    UnsafeMutableRawBufferPointer(target).copyMemory(from: raw)
                }
                initialized = block.count
            }
        }

        /// The stored moments of `site` in `fold`.
        func moments(site: String, fold: ActivationSample.Fold) throws -> ActivationStatistics {
            guard let spec = manifest.sites.first(where: { $0.name == site }),
                  let first = manifest.blocks.first(where: { $0.fold == fold.rawValue && $0.site == site }) else {
                throw ActivationStatistics.StatisticsError.shape("no moments of \(site) in fold \(fold.rawValue)")
            }
            var named: [String: [Double]] = [:]
            for name in ["sum", "sum_squares", "sum_abs", "positive_count", "maximum", "minimum"] {
                named[name] = try block(name, fold: fold, site: site)
            }
            return try ActivationStatistics(units: spec.units, squares: spec.squares, positions: first.observations,
                                            blocks: named)
        }

        /// Each site's units' top activations.
        func heaps() throws -> [String: [HeapUnit]] {
            try JSONDecoder().decode([String: [HeapUnit]].self,
                                     from: Data(contentsOf: folder.appendingPathComponent(heapsName)))
        }
    }

    static func read(folder: URL) throws -> Stored {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: folder.appendingPathComponent(manifestName)))
        guard manifest.schema == schema else {
            throw ActivationStatistics.StatisticsError.shape("statistics schema \(manifest.schema), not \(schema)")
        }
        let data = try Data(contentsOf: folder.appendingPathComponent(dataName), options: .mappedIfSafe)
        guard AblationRunFolder.hex(SHA256.hash(data: data)) == manifest.dataSHA256 else {
            throw ActivationStatistics.StatisticsError.shape("\(dataName) does not match its manifest's SHA-256")
        }
        return Stored(folder: folder, manifest: manifest, data: data)
    }
}
