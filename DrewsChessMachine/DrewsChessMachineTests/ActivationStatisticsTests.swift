import Metal
import XCTest
@testable import DrewsChessMachine

/// F3's streamed statistics and R7's statistics per unit (plan validation
/// V-F3, V-R7): the readback network reads each site exactly as the forward
/// pass computes it and its outputs equal production; the moments, the Gram
/// matrices (ridge and CKA terms) and the paired pass's cross-model products
/// equal CPU computations from the raw readback; value.fc1's rows are
/// positions; a zero-only map asking for statistics needs (and then loads)
/// the reference sample; the top activations do not depend on chunk order;
/// the weight statistics read the tensors that make and read a unit.
final class ActivationStatisticsTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// The fixture's readback network over every site, holding `weights`.
    private func readbackNetwork(_ weights: [[Float]], sites: Set<String>? = nil) async throws -> ChessNetwork {
        let network = try ChessNetwork(arch: Fixtures.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: sites, ablationReadback: true)
        try await network.loadWeights(weights)
        return network
    }

    /// Protects: F3's rule that the readback network is the production
    /// forward pass (no select, no placeholder). Fails if the readback mode
    /// inserted a mask or read a different tensor than the heads consume.
    func testTheReadbackNetworkEqualsProduction() async throws {
        try Fixtures.requireMetal()
        let (weights, _) = try await Fixtures.seededWeights(Fixtures.architecture)
        let boards = try Fixtures.boards(Fixtures.architecture)
        let production = try await Fixtures.production(Fixtures.architecture, weights: weights, boards: boards)
        let network = try await readbackNetwork(weights)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(read.policy, production.policy), 1e-5)
        XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(read.valueProbs, production.probs), 1e-6)
        // Every site with a unit tensor is read, in build order.
        let ablation = try ChessNetwork(arch: Fixtures.architecture, bnMode: .inference,
                                        initialization: .overwrittenByLoad, ablationSites: true)
        XCTAssertEqual(network.ablationReadbackSites.map(\.id), ablation.ablationSites.map(\.id).filter(\.hasUnitTensor))
        XCTAssertTrue(network.ablationSites.isEmpty, "a readback network has no masks")
    }

    /// Protects: the readback reads the site the ablation map names, not a
    /// neighbouring tensor. The ablation network's own batch sum (the mean
    /// collector, an independent graph path) must equal the readback's sum
    /// over positions at every site; the input site must equal the encoded
    /// planes exactly. Fails if a readback were taken before or after the
    /// wrong op.
    func testTheReadbackReadsTheSitesTheMapNames() async throws {
        try Fixtures.requireMetal()
        let (weights, _) = try await Fixtures.seededWeights(Fixtures.architecture)
        let boards = try Fixtures.boards(Fixtures.architecture)
        let network = try await readbackNetwork(weights)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let ablation = try await Fixtures.network(Fixtures.architecture, weights: weights, sites: Set(
            network.ablationReadbackSites.map(\.id.description)), intervention: .channelSelect)
        let sums = try await ablation.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:],
                                                           readback: .siteSums).siteSums
        for site in network.ablationReadbackSites {
            let values = try XCTUnwrap(read.sites[site.id])
            let per = site.elementsPerPosition
            XCTAssertEqual(values.count, boards.count * per)
            let expected = try XCTUnwrap(sums[site.id], "\(site.id)")
            var largest: Float = 0
            for element in 0..<per {
                let total = (0..<boards.count).reduce(Float(0)) { $0 + values[$1 * per + element] }
                largest = max(largest, abs(total - expected[element]))
            }
            XCTAssertLessThanOrEqual(largest, 1e-3, "\(site.id)")
        }
        XCTAssertEqual(try XCTUnwrap(read.sites[.inputPlanes]), boards.planes, "the input site is the encoded planes")
    }

    /// Protects: R7 / F3 moments, including the zero-only input site the
    /// means pass skips. A CPU computation in Float64 from the raw readback
    /// must equal the accumulated moments, the readback split into two
    /// chunks. Fails on a wrong element order, a lost chunk or a wrong
    /// positive count.
    func testMomentsEqualACPUComputationFromTheRawReadback() async throws {
        try Fixtures.requireMetal()
        let (weights, _) = try await Fixtures.seededWeights(Fixtures.architecture)
        let boards = try Fixtures.boards(Fixtures.architecture)
        let network = try await readbackNetwork(weights)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        for site in network.ablationReadbackSites {
            let values = try XCTUnwrap(read.sites[site.id])
            let per = site.elementsPerPosition
            var statistics = ActivationStatistics(units: site.unitCount, squares: site.squaresPerUnit)
            let split = 2
            try values.withUnsafeBufferPointer { buffer in
                try statistics.accumulate(UnsafeBufferPointer(rebasing: buffer[0..<(split * per)]), positions: split)
                try statistics.accumulate(UnsafeBufferPointer(rebasing: buffer[(split * per)...]), positions: boards.count - split)
            }
            XCTAssertEqual(statistics.positions, boards.count)
            for element in 0..<per {
                let column = (0..<boards.count).map { Double(values[$0 * per + element]) }
                XCTAssertEqual(statistics.sum[element], column.reduce(0, +), accuracy: 1e-9, "\(site.id) \(element)")
                XCTAssertEqual(statistics.sumSquares[element], column.reduce(0) { $0 + $1 * $1 }, accuracy: 1e-9)
                XCTAssertEqual(statistics.sumAbs[element], column.reduce(0) { $0 + abs($1) }, accuracy: 1e-9)
                XCTAssertEqual(statistics.positiveCount[element], Double(column.filter { $0 > 0 }.count))
                XCTAssertEqual(statistics.maximum[element], column.max())
                XCTAssertEqual(statistics.minimum[element], column.min())
            }
            // The pooled summary of unit 0 against the same CPU numbers.
            let summary = try XCTUnwrap(statistics.summary(unit: 0))
            let squares = site.squaresPerUnit
            let pooled = (0..<boards.count).flatMap { p in (0..<squares).map { Double(values[p * per + $0]) } }
            let mean = pooled.reduce(0, +) / Double(pooled.count)
            XCTAssertEqual(summary.mean, mean, accuracy: 1e-9)
            XCTAssertEqual(summary.standardDeviation,
                           (pooled.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(pooled.count)).squareRoot(), accuracy: 1e-7)
            XCTAssertEqual(summary.fractionPositive, Double(pooled.filter { $0 > 0 }.count) / Double(pooled.count))
        }
    }

    /// Protects: F3's ridge and CKA statistics. Every entry of both Gram
    /// matrices (site features, squared norms, board labels, the constant
    /// column) must equal a CPU sum over the rows built by hand from the raw
    /// readback and the labels. Fails on a transposed site block, a square
    /// read from the wrong offset, a label in the wrong row or a norm summed
    /// over the wrong channels.
    func testGramMatricesEqualACPUComputationFromTheRawReadback() async throws {
        try Fixtures.requireMetal()
        let (weights, _) = try await Fixtures.seededWeights(Fixtures.architecture)
        let boards = try Fixtures.boards(Fixtures.architecture)
        let states = try Self.fixtureStates()
        XCTAssertEqual(states.count, boards.count)
        let network = try await readbackNetwork(weights)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let sites = network.ablationReadbackSites
        let accumulator = ActivationStatsAccumulator(
            sites: sites.map { .init(name: $0.id.description, units: $0.unitCount, squares: $0.squaresPerUnit) },
            withLabels: true, withMoments: true)
        var values: [String: [Float]] = [:]
        for site in sites { values[site.id.description] = read.sites[site.id] }
        let labels = try states.map { try BoardConceptLabels($0) }
        try accumulator.add(fold: .train, count: boards.count, values: values, sampleIndices: Array(0..<boards.count),
                            squareLabels: labels.map(ActivationConceptLabels.squareValues),
                            globalLabels: labels.map(ActivationConceptLabels.globalValues))

        // (position, square) rows by hand.
        var squareRows: [[Double]] = []
        for p in 0..<boards.count {
            let squareLabels = ActivationConceptLabels.squareValues(labels[p])
            for square in 0..<64 {
                var row = [1.0]
                var norms: [Double] = []
                for site in sites where site.layout == .channels {
                    let data = try XCTUnwrap(read.sites[site.id])
                    let features = (0..<site.unitCount).map { Double(data[(p * site.unitCount + $0) * 64 + square]) }
                    row += features
                    norms.append(features.reduce(0) { $0 + $1 * $1 })
                }
                row += norms
                let count = ActivationConceptLabels.squareNames.count
                row += (0..<count).map { squareLabels[square * count + $0] }
                squareRows.append(row)
            }
        }
        // Position rows by hand.
        var positionRows: [[Double]] = []
        for p in 0..<boards.count {
            var row = [1.0]
            var norms: [Double] = []
            for site in sites {
                let data = try XCTUnwrap(read.sites[site.id])
                let features: [Double] = (0..<site.unitCount).map { unit in
                    let squares = site.squaresPerUnit
                    let start = (p * site.unitCount + unit) * squares
                    return (start..<(start + squares)).reduce(0.0) { $0 + Double(data[$1]) } / Double(squares)
                }
                row += features
                norms.append(features.reduce(0) { $0 + $1 * $1 })
            }
            row += norms + ActivationConceptLabels.globalValues(labels[p])
            positionRows.append(row)
        }
        for (rows, gram, name) in [(squareRows, try XCTUnwrap(accumulator.squareGrams[.train]), "square"),
                                   (positionRows, try XCTUnwrap(accumulator.positionGrams[.train]), "position")] {
            XCTAssertEqual(rows[0].count, gram.dimension, name)
            XCTAssertEqual(gram.rows, rows.count, name)
            var largest = 0.0
            for i in 0..<gram.dimension {
                for j in 0..<gram.dimension {
                    let expected = rows.reduce(0.0) { $0 + $1[i] * $1[j] }
                    largest = max(largest, abs(gram.entry(i, j) - expected) / max(1, abs(expected)))
                }
            }
            XCTAssertLessThanOrEqual(largest, 1e-5, name)
            // The other folds saw nothing.
            XCTAssertEqual(accumulator.squareGrams[.test]?.rows, 0)
        }
    }

    /// Protects: value.fc1 has no square axis, so its rows are positions.
    /// The (position, square) layout has no value.fc1 block, and the
    /// position layout's fc1 column sums equal the raw units summed over
    /// positions once each. Fails if fc1 were spread over 64 square rows
    /// (sums 64 times too large) or its products taken per square.
    func testValueFC1RowsArePositions() async throws {
        try Fixtures.requireMetal()
        let (weights, _) = try await Fixtures.seededWeights(Fixtures.architecture)
        let boards = try Fixtures.boards(Fixtures.architecture)
        let network = try await readbackNetwork(weights, sites: ["value.fc1", "block1.state"])
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let accumulator = ActivationStatsAccumulator(
            sites: network.ablationReadbackSites.map { .init(name: $0.id.description, units: $0.unitCount, squares: $0.squaresPerUnit) },
            withLabels: false, withMoments: false)
        try accumulator.add(fold: .test, count: boards.count,
                            values: Dictionary(uniqueKeysWithValues: network.ablationReadbackSites.map {
                                ($0.id.description, read.sites[$0.id] ?? [])
                            }),
                            sampleIndices: Array(0..<boards.count), squareLabels: [], globalLabels: [])
        XCTAssertNil(accumulator.squareLayout.block(.site, "value.fc1"))
        let block = try XCTUnwrap(accumulator.positionLayout.block(.site, "value.fc1"))
        let gram = try XCTUnwrap(accumulator.positionGrams[.test])
        XCTAssertEqual(gram.entry(0, 0), Double(boards.count), "one row per position")
        let fc1 = try XCTUnwrap(read.sites[.valueFC1])
        for unit in 0..<block.width {
            let total = (0..<boards.count).reduce(0.0) { $0 + Double(fc1[$1 * block.width + unit]) }
            XCTAssertEqual(gram.entry(0, block.offset + unit), total, accuracy: 1e-6)
        }
        XCTAssertEqual(accumulator.squareGrams[.test]?.rows, boards.count * 64)
    }

    /// Protects: the paired pass (A8 across checkpoints) pairs the two
    /// models' rows. Its cross block equals the CPU product of two raw
    /// readbacks of the same chunk; the same pass with model B's positions
    /// in another order does not. Fails if cross-model products were built
    /// from two separate single-model passes or the pairing were ignored.
    func testThePairedPassEqualsACPUProductAndFailsOnAnotherChunkOrder() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weightsA, _) = try await Fixtures.seededWeights(arch)
        let seededB = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 52))
        let weightsB = try await seededB.exportWeights()
        let boards = try Fixtures.boards(arch)
        let networkA = try await readbackNetwork(weightsA, sites: ["block1.state"])
        let networkB = try await readbackNetwork(weightsB, sites: ["block1.state"])
        let passA = try await networkA.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let passB = try await networkB.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let readA = try XCTUnwrap(passA.sites[.blockState(block: 1)])
        let readB = try XCTUnwrap(passB.sites[.blockState(block: 1)])
        let units = arch.towerOutputChannels
        func pairedGram(_ b: [Float]) throws -> ActivationGram {
            let accumulator = ActivationStatsAccumulator(
                sites: [.init(name: "A:block1.state", units: units, squares: 64), .init(name: "B:block1.state", units: units, squares: 64)],
                withLabels: false, withMoments: false)
            try accumulator.add(fold: .validation, count: boards.count, values: ["A:block1.state": readA, "B:block1.state": b],
                                sampleIndices: Array(0..<boards.count), squareLabels: [], globalLabels: [])
            return try XCTUnwrap(accumulator.squareGrams[.validation])
        }
        let gram = try pairedGram(readB)
        let a = 1, b = 1 + units
        var largest = 0.0
        for i in 0..<units {
            for j in 0..<units {
                var expected = 0.0
                for p in 0..<boards.count {
                    for square in 0..<64 {
                        expected += Double(readA[(p * units + i) * 64 + square]) * Double(readB[(p * units + j) * 64 + square])
                    }
                }
                largest = max(largest, abs(gram.entry(a + i, b + j) - expected) / max(1, abs(expected)))
            }
        }
        XCTAssertLessThanOrEqual(largest, 1e-5)
        // B's positions rotated by one: the cross products change.
        let per = units * 64
        let rotated = Array(readB[per...]) + Array(readB[..<per])
        let shuffled = try pairedGram(rotated)
        var moved = 0.0
        for i in 0..<units {
            for j in 0..<units { moved = max(moved, abs(shuffled.entry(a + i, b + j) - gram.entry(a + i, b + j))) }
        }
        XCTAssertGreaterThan(moved, 1e-3, "a pass that ignored the pairing would not notice the reorder")
    }

    /// Protects: R7's sample rule. A zero-only map asking for statistics
    /// needs the reference corpus (refused without it) and then reads the
    /// reference sample; a zero-only map without statistics does not.
    /// Fails if the runner kept loading the sample only for mean ablation.
    func testAZeroOnlyRunWithStatisticsNeedsAndLoadsTheReferenceSample() throws {
        let base = ["--ablation-map", "/m.safetensors", "--ablation-out", "/out", "--ablation-units", "input"]
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(base + ["--ablation-stats"])) { error in
            XCTAssertTrue(error.localizedDescription.contains("--ablation-reference-corpus"), "\(error)")
        }
        let withCorpus = try AblationMapCLI.parseOptions(base + ["--ablation-stats", "--ablation-reference-corpus", "c"])
        XCTAssertEqual(withCorpus.methods, [.zero])
        XCTAssertTrue(withCorpus.stats)
        XCTAssertTrue(AblationMapCLI.needsReferenceSample(withCorpus))
        XCTAssertFalse(AblationMapCLI.needsReferenceSample(try AblationMapCLI.parseOptions(base)))
        XCTAssertThrowsError(try AblationMapCLI.parseOptions(
            ["--ablation-map", "/m", "--ablation-out", "/out", "--resume", "--ablation-summaries-only", "--ablation-stats"]))
    }

    /// Protects: the top activations do not depend on the order chunks
    /// arrive in (each fold is streamed separately), ties included: the
    /// earlier sample index ranks higher. Fails with a heap that keeps the
    /// first-seen of equal values.
    func testTopActivationsDoNotDependOnChunkOrder() throws {
        // 6 positions, 2 units, 4 squares: each unit's largest value occurs
        // more often than the heap holds, so which ties are kept matters.
        let values: [Float] = (0..<48).map { Float(($0 * 7) % 5) }
        func heap(order: [Int]) throws -> ActivationTopActivations {
            var heap = ActivationTopActivations(units: 2, squares: 4, capacity: 3)
            for position in order {
                let slice = Array(values[(position * 8)..<((position + 1) * 8)])
                try slice.withUnsafeBufferPointer { try heap.offer($0, positions: 1, sampleIndices: [position]) }
            }
            return heap
        }
        let forward = try heap(order: Array(0..<6))
        let backward = try heap(order: Array((0..<6).reversed()))
        for unit in 0..<2 {
            XCTAssertEqual(forward.sorted(unit: unit), backward.sorted(unit: unit))
            // The oracle: every (value, position, square), ranked, top 5.
            var all: [ActivationTopActivations.Entry] = []
            for position in 0..<6 {
                for square in 0..<4 {
                    all.append(.init(value: values[position * 8 + unit * 4 + square], position: position, square: square))
                }
            }
            let expected = Array(all.sorted { ActivationTopActivations.ranksBelow($1, $0) }.prefix(3))
            XCTAssertEqual(forward.sorted(unit: unit), expected)
        }
    }

    /// Protects: R7's weight statistics name the tensors that make and read
    /// a unit. On the pre-activation fixture, block0.mid's incoming norm is
    /// conv1's output channel, its norm bn2, its outgoing conv2's input
    /// channel; value.fc1's incoming norm is fc1's column. Fails if a site
    /// were mapped to the neighbouring convolution or the wrong axis.
    func testWeightStatisticsReadTheTensorsThatMakeAndReadAUnit() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, index) = try await Fixtures.seededWeights(arch)
        let named = Dictionary(uniqueKeysWithValues: index.map { ($0.key, weights[$0.value]) })
        let mid = try AblationUnitWeights.site(.blockMid(block: 0), units: arch.towerOutputChannels, arch: arch, weights: named)
        XCTAssertEqual(mid.incoming, "blocks.0.conv1.weight")
        XCTAssertEqual(mid.outgoing, ["blocks.0.conv2.weight"])
        XCTAssertEqual(mid.norm, "blocks.0.bn2.weight")
        let conv1 = try XCTUnwrap(named["blocks.0.conv1.weight"])
        let conv2 = try XCTUnwrap(named["blocks.0.conv2.weight"])
        let c = arch.towerOutputChannels, k = 9
        for unit in [0, 5] {
            let incoming = (0..<(c * k)).reduce(0.0) { $0 + Double(conv1[unit * c * k + $1]) * Double(conv1[unit * c * k + $1]) }
            XCTAssertEqual(try XCTUnwrap(mid.units[unit].incomingL2), incoming.squareRoot(), accuracy: 1e-9)
            var outgoing = 0.0
            for o in 0..<c {
                for t in 0..<k { outgoing += Double(conv2[(o * c + unit) * k + t]) * Double(conv2[(o * c + unit) * k + t]) }
            }
            XCTAssertEqual(try XCTUnwrap(mid.units[unit].outgoingL2), outgoing.squareRoot(), accuracy: 1e-9)
            XCTAssertEqual(mid.units[unit].normGamma, Double(try XCTUnwrap(named["blocks.0.bn2.weight"])[unit]))
        }
        let fc1 = try AblationUnitWeights.site(.valueFC1, units: arch.valueHeadHiddenUnits, arch: arch, weights: named)
        let fc1Weights = try XCTUnwrap(named["value.fc1.weight"])
        let rows = arch.valueHeadConvChannels * 64
        let column3 = (0..<rows).reduce(0.0) { $0 + Double(fc1Weights[$1 * arch.valueHeadHiddenUnits + 3]) * Double(fc1Weights[$1 * arch.valueHeadHiddenUnits + 3]) }
        XCTAssertEqual(try XCTUnwrap(fc1.units[3].incomingL2), column3.squareRoot(), accuracy: 1e-9)
        XCTAssertNil(fc1.units[3].normGamma)
        let skip = try AblationUnitWeights.site(.featureSkip, units: 4, arch: arch, weights: named)
        XCTAssertTrue(skip.units.isEmpty)
        XCTAssertNotNil(skip.note)
    }

    /// The fixture boards' states, in `AblationInterventionFixtures.boards` order.
    private static func fixtureStates() throws -> [GameState] {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var states: [GameState] = []
        for _ in 0..<6 {
            states.append(engine.state)
            let legal = MoveGenerator.legalMoves(for: engine.state)
            guard let move = legal.last else { break }
            _ = try engine.applyMoveAndAdvance(move)
        }
        return states
    }
}
