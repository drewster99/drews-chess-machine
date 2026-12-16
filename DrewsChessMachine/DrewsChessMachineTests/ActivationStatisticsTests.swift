import Metal
import MetalPerformanceShaders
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

    /// Protects: a unit that took one value has σ exactly 0, written by the statistics and read through
    /// `exactStandardDeviation` from files that stored E[x²] − E[x]² rounding, so R8, the browser and the cards
    /// agree it is constant.
    /// Fails if: a constant non-dyadic channel keeps a rounding σ (R8 would divide by it, a card show |mean| / σ in
    /// the millions), or the reader trusts an older file's stored rounding.
    func testAConstantUnitHasExactlyZeroStandardDeviation() throws {
        // A constant whose E[x²] − E[x]² keeps positive rounding, pooled and per square, under the formula without
        // the min = max rule (found among a few non-dyadic values, so the test cannot pass on a lucky zero).
        var found: (moments: ActivationStatistics, element: Int)?
        for constant in [Float(0.3), 0.1, 0.7, 1.1, 1.3, 2.9, 0.37, 5.3] where found == nil {
            for positions in [300, 1_000, 3_001] where found == nil {
                var moments = ActivationStatistics(units: 2, squares: 64)
                // Per position: unit 0's 64 squares all `constant`, then unit 1's varying.
                let elements = positions * 2 * 64
                var values = [Float](repeating: constant, count: elements)
                for index in 0..<elements where (index / 64) % 2 == 1 { values[index] = Float(index % 5) }
                try values.withUnsafeBufferPointer { try moments.accumulate($0, positions: positions) }
                let n = Double(positions * 64)
                let pooledMean = (0..<64).reduce(0.0) { $0 + moments.sum[$1] } / n
                let pooledRounding = (0..<64).reduce(0.0) { $0 + moments.sumSquares[$1] } / n - pooledMean * pooledMean
                let element = (0..<64).first { e in
                    let mean = moments.sum[e] / Double(positions)
                    return moments.sumSquares[e] / Double(positions) - mean * mean > 0
                }
                if pooledRounding > 0, let element { found = (moments, element) }
            }
        }
        let (moments, element) = try XCTUnwrap(found, "no candidate leaves positive rounding; the fixture proves nothing")
        let constant = try XCTUnwrap(moments.summary(unit: 0))
        XCTAssertEqual(constant.minimum, constant.maximum)
        XCTAssertEqual(constant.standardDeviation, 0)
        XCTAssertEqual(moments.standardDeviation(element), 0)
        XCTAssertGreaterThan(try XCTUnwrap(moments.summary(unit: 1)).standardDeviation, 0)
        // A summary as an older writer stored it: the rounding σ of a constant unit.
        let stored = ActivationStatistics.UnitSummary(mean: 0.3, standardDeviation: 1.2e-8, meanAbs: 0.3, fractionPositive: 1,
                                                      maximum: 0.3, minimum: 0.3, spatialStandardDeviation: 0)
        XCTAssertEqual(stored.exactStandardDeviation, 0)
        XCTAssertEqual(AblationPropagation.referenceSigma(stored), 0)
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

    /// Protects: the statistics read every site through its own network
    /// (`ActivationReadbackNetworks`, one per site, as the map builds them)
    /// and file each site's values under that site. On an fp32 model file
    /// the per-site values equal one all-site network's within fp32 rounding
    /// (another site's values are far off), every site
    /// is read, and each network agrees with production on a real puzzle set
    /// with no solve change. Fails if a site were skipped, read from another
    /// site's network or the per-site networks lost the model's weights.
    func testPerSiteNetworksReadEverySiteAndAgreeWithProduction() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let file = try modelFile(arch, weights: weights)
        let boards = try Fixtures.boards(arch)
        let all = try await readbackNetwork(weights)
        let expected = try await all.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let networks = try await runOffTheCooperativePool {
            try ActivationReadbackNetworks(file: file, sites: nil, label: "ActivationStatisticsTests")
        }
        XCTAssertEqual(networks.sites.map(\.id), all.ablationReadbackSites.map(\.id))
        let read = try await runOffTheCooperativePool { try networks.read(boards: boards.planes, count: boards.count) }
        XCTAssertEqual(Set(read.keys), Set(all.ablationReadbackSites.map(\.id)))
        // Within fp32 rounding, not bit for bit: which tensors a graph reads
        // back changes how MPSGraph fuses the rest (the reason for one
        // network per site), so last-place differences are expected.
        for site in all.ablationReadbackSites {
            let mine = try XCTUnwrap(read[site.id]), theirs = try XCTUnwrap(expected.sites[site.id])
            XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(mine, theirs), 1e-4, "\(site.id)")
        }
        let agreements = try await runOffTheCooperativePool {
            try networks.agreements(battery: try AblationMapCLI.openBattery(for: .set200), chunk: 64) { _ in }
        }
        XCTAssertEqual(agreements.map(\.sites), networks.sites.map { [$0.id.description] })
        XCTAssertTrue(agreements.allSatisfy { $0.solveDifferences == 0 && $0.withinTolerance && $0.puzzles == 200 })
        // An allowance changes nothing for a network within tolerance, and
        // one naming a site these networks do not read is refused.
        let allowed = try await runOffTheCooperativePool {
            try networks.agreements(battery: try AblationMapCLI.openBattery(for: .set200), chunk: 64,
                                    allowingDifferenceAt: ["block0.branch"]) { _ in }
        }
        XCTAssertFalse(allowed.contains { $0.differenceAllowed })
        XCTAssertTrue(allowed.allSatisfy(\.accepted))
        do {
            _ = try await runOffTheCooperativePool {
                try networks.agreements(battery: try AblationMapCLI.openBattery(for: .set200), chunk: 64,
                                        allowingDifferenceAt: ["block9.branch"]) { _ in }
            }
            XCTFail("an allowance for a site that is not read must be refused")
        } catch {}
    }

    /// Protects: a bf16 model's sites are read in their own dtype and widened
    /// exactly (no fp32 cast node, which changed the merge after
    /// `block<i>.branch` on R-mxrv). The input site of a bf16 network is the
    /// planes rounded to bf16, and the readback must return exactly that;
    /// the outputs equal production's. Fails if bf16 bytes were read as fp32
    /// or the readback rounded differently.
    func testABFloat16SiteIsReadInItsOwnDtype() async throws {
        try Fixtures.requireMetal()
        let arch = try Fixtures.architecture.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: ["input"], ablationReadback: true)
        try await network.loadWeights(weights)
        XCTAssertEqual(network.ablationReadbackSites.first?.dataType, .bFloat16)
        let read = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let rounded = boards.planes.map { ChessNetwork.bFloat16BitsToFloat32(ChessNetwork.float32ToBFloat16Bits($0)) }
        XCTAssertEqual(try XCTUnwrap(read.sites[.inputPlanes]), rounded)
        XCTAssertNotEqual(rounded, boards.planes, "the halfmove-clock plane does not survive bf16 unchanged")
        let production = try await Fixtures.production(arch, weights: weights, boards: boards)
        XCTAssertEqual(read.policy, production.policy)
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
                largest = Fixtures.largest(largest, abs(total - expected[element]))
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
                    largest = Fixtures.largest(largest, abs(gram.entry(i, j) - expected) / max(1, abs(expected)))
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
                largest = Fixtures.largest(largest, abs(gram.entry(a + i, b + j) - expected) / max(1, abs(expected)))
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
            // Written out by hand: value 4 at (position, square), earliest first.
            let expected: [ActivationTopActivations.Entry] = unit == 0
                ? [.init(value: 4, position: 0, square: 2), .init(value: 4, position: 2, square: 1), .init(value: 4, position: 3, square: 3)]
                : [.init(value: 4, position: 0, square: 3), .init(value: 4, position: 1, square: 0), .init(value: 4, position: 2, square: 2)]
            XCTAssertEqual(forward.sorted(unit: unit), expected)
            XCTAssertEqual(all.filter { $0.value == 4 }.count, 5, "more ties than the heap holds")
        }
    }

    /// Protects: F3's king-ring labels sit on the squares a person reads off
    /// the board, in the encoder frame. White king e1, Black rook d2: the
    /// rook attacks d1, e2 and f2 of the king's ring (not e1, f1 or its own
    /// d2), and d2 is the ring's only attacker. Written out by hand, not
    /// from the label code. Fails with a frame flip, a swapped side or a
    /// dropped column.
    func testKingRingLabelsSitOnTheSquaresReadOffTheBoard() throws {
        let labels = try BoardConceptLabels(try FENParser.parse("4k3/8/8/8/8/8/3r4/4K3 w - - 0 1"))
        let values = ActivationConceptLabels.squareValues(labels)
        let count = ActivationConceptLabels.squareNames.count
        func squares(_ name: String) throws -> Set<Int> {
            let column = try XCTUnwrap(ActivationConceptLabels.squareNames.firstIndex(of: name), name)
            return Set((0..<64).filter { values[$0 * count + column] == 1 })
        }
        // White to move: encoder row = board row (row 0 = rank 8); d1 59, e1 60, f1 61, d2 51, e2 52, f2 53.
        XCTAssertEqual(try squares("mover_king_ring"), [59, 60, 61, 51, 52, 53])
        XCTAssertEqual(try squares("mover_king_ring_attacked"), [59, 52, 53])
        XCTAssertEqual(try squares("mover_king_ring_attacker"), [51])
        XCTAssertEqual(try squares("opponent_king_ring_attacker"), [])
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

    /// A model file of `arch` holding `weights`, written and read back as
    /// the commands read one.
    private func modelFile(_ arch: NetworkArchitecture, weights: [[Float]]) throws -> ModelCheckpointFile {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ActivationStatisticsTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        let data = try SafetensorsModelIO.encode(
            modelID: "20261215-1-STAT", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "statistics"),
            weights: weights, architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = directory.appendingPathComponent("stats.safetensors")
        try data.write(to: url, options: .withoutOverwriting)
        return try AblationRunFolder.loadModel(at: url).file
    }

    /// Protects: the paired pass's chunk operation (the one the command
    /// runs) puts the same positions through both models, each in its own
    /// encoding, and the cross block of its Gram matrix equals the CPU
    /// product of two independent readbacks. Fails if model B were fed A's
    /// planes or another order of positions, or a model's values were filed
    /// under the other's name.
    func testThePairedChunkUsesEachModelsEncodingOnTheSamePositions() async throws {
        try Fixtures.requireMetal()
        let archA = Fixtures.architecture
        var archB = Fixtures.architecture
        archB.inputEncoding = .basic25
        try archB.validate()
        let (weightsA, _) = try await Fixtures.seededWeights(archA)
        let (weightsB, _) = try await Fixtures.seededWeights(archB)
        let fileA = try modelFile(archA, weights: weightsA)
        let fileB = try modelFile(archB, weights: weightsB)
        let positions = try Self.fixtureStates().map {
            ActivationSample.Position(state: $0, history: [], fold: .train)
        }
        let indices = [4, 0, 2, 5]
        let values = try await runOffTheCooperativePool { () -> [String: [Float]] in
            let networksA = try ActivationReadbackNetworks(file: fileA, sites: ["block1.state"], label: "A")
            let networksB = try ActivationReadbackNetworks(file: fileB, sites: ["block0.mid"], label: "B")
            return try ActivationStatsCLI.pairedValues(networksA, networksB, positions: positions, indices: indices)
        }
        // Independent readbacks of the same boards, each model encoding them itself.
        func independent(_ arch: NetworkArchitecture, _ weights: [[Float]], site: String) async throws -> [Float] {
            let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSiteFilter: [site], ablationReadback: true)
            try await network.loadWeights(weights)
            let boards = indices.flatMap { BoardEncoder.encode(positions[$0].state, encoding: arch.inputEncoding) }
            let read = try await network.evaluateReadbackPass(boards: boards, count: indices.count)
            return try XCTUnwrap(read.sites.values.first)
        }
        let expectedA = try await independent(archA, weightsA, site: "block1.state")
        let expectedB = try await independent(archB, weightsB, site: "block0.mid")
        XCTAssertEqual(values["A:block1.state"], expectedA)
        XCTAssertEqual(values["B:block0.mid"], expectedB)
        let units = archA.towerOutputChannels
        let accumulator = ActivationStatsAccumulator(
            sites: [.init(name: "A:block1.state", units: units, squares: 64), .init(name: "B:block0.mid", units: units, squares: 64)],
            withLabels: false, withMoments: false)
        try accumulator.add(fold: .train, count: indices.count, values: values, sampleIndices: indices,
                            squareLabels: [], globalLabels: [])
        let gram = try XCTUnwrap(accumulator.squareGrams[.train])
        var largest = 0.0
        for i in 0..<units {
            for j in 0..<units {
                var expected = 0.0
                for p in 0..<indices.count {
                    for square in 0..<64 {
                        expected += Double(expectedA[(p * units + i) * 64 + square]) * Double(expectedB[(p * units + j) * 64 + square])
                    }
                }
                largest = Fixtures.largest(largest, abs(gram.entry(1 + i, 1 + units + j) - expected) / max(1, abs(expected)))
            }
        }
        XCTAssertLessThanOrEqual(largest, 1e-5)
    }

    /// Protects: R7 on a zero-only site through the path the map and the
    /// analysis product run (`AblationSiteStatistics.make`): the input
    /// planes' statistics over a real corpus sample equal the moments of
    /// the encoded planes themselves, per square, with the sample's identity
    /// and the site's own agreement stored. Fails if the input site were
    /// skipped (as the means pass skips it), read from another site, or a
    /// per-square table dropped.
    func testZeroOnlyInputStatisticsComeFromTheSampleThroughTheStatisticsPath() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let file = try modelFile(arch, weights: weights)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ActivationStatisticsTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let corpus = try GameCorpus.create(name: "r7", comment: "ActivationStatisticsTests", shardSoftLimitBytes: 4096,
                                           parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        var lcg: UInt64 = 0x5EED_0000_0000_00B7
        for index in 0..<12 {
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < 10 + index {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                let move = legal[Int((lcg >> 33) % UInt64(legal.count))]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            try corpus.append(GameRecord(moves: moves, outcome: .draw, terminationReason: .maxPlies))
        }
        try corpus.seal()
        let sample = try EngramAnalysisPositions.corpus(directory: corpus.directory, requested: 12)
        let positions = sample.positions.map { (state: $0.state, history: $0.history) }
        let files = try await runOffTheCooperativePool { () -> [AblationSiteStatistics] in
            let networks = try ActivationReadbackNetworks(file: file, sites: ["input", "block0.mid"], label: "R7")
            let agreements = try networks.agreements(battery: try AblationMapCLI.openBattery(for: .set200), chunk: 64) { _ in }
            return try AblationSiteStatistics.make(
                networks: networks, modelFileSHA256: "fixture-sha",
                positions: positions, sample: .init(corpusID: "r7", positions: positions.count, positionsSHA256: "sample-sha"),
                agreements: agreements, chunk: 5)
        }
        XCTAssertEqual(files.map(\.site), ["input", "block0.mid"])
        let input = files[0]
        XCTAssertEqual(input.sample.positionsSHA256, "sample-sha")
        XCTAssertEqual(input.readback.sites, ["input"])
        XCTAssertEqual(input.units, arch.inputPlanes)
        let planes = positions.map { BoardEncoder.encode($0.state, history: $0.history, encoding: arch.inputEncoding) }
        for plane in [0, 6, 12, 17] {
            for square in [0, 12, 36, 63] {
                let column = planes.map { Double($0[plane * 64 + square]) }
                XCTAssertEqual(input.squareMeans[plane][square], column.reduce(0, +) / Double(column.count), accuracy: 1e-12)
                XCTAssertEqual(input.squareMaxima[plane][square], column.max())
                XCTAssertEqual(input.squareMinima[plane][square], column.min())
                XCTAssertEqual(input.squareFractionPositive[plane][square],
                               Double(column.filter { $0 > 0 }.count) / Double(column.count))
            }
        }
        XCTAssertEqual(input.weights.incoming, nil)
        XCTAssertEqual(input.weights.outgoing, ["stem.conv.weight"])
    }

    /// Protects: a readback difference allowed by name is honoured only in
    /// an analysis product, never in a map's own statistics (a new map's
    /// `--ablation-stats` allows none), and a file whose recorded agreement
    /// contradicts its own counts, names another site or another set, or was
    /// taken over another sample is refused everywhere. Fails if a resume or
    /// the browser accepted an allowed file as a map's own, trusted the
    /// recorded flag, or matched the sample by its size alone.
    func testAnAllowedDifferenceIsReadOnlyFromAProduct() throws {
        var moments = ActivationStatistics(units: 2, squares: 64)
        let values = (0..<256).map { Float($0 % 7) - 3 }
        try values.withUnsafeBufferPointer { try moments.accumulate($0, positions: 2) }
        func file(differences: Int, within: Bool, allowed: Bool, sites: [String] = ["block0.branch"],
                  set: String = "set-hash") throws -> URL {
            let agreement = ActivationStatsRun.Agreement(
                sites: sites, set: "lichess-large", setFingerprintSHA256: set, puzzles: 90_378, solveDifferences: differences,
                maxNLLDifference: 0.2, withinTolerance: within, differenceAllowed: allowed, chunkPositions: 512)
            let statistics = try AblationSiteStatistics(
                site: .blockBranch(block: 0), unitNames: ["block0.branch.ch000", "block0.branch.ch001"], moments: moments,
                weights: AblationUnitWeights.Site(incoming: nil, outgoing: [], norm: nil, units: [], note: "test"),
                modelFileSHA256: "model", sample: .init(corpusID: "c", positions: 2, positionsSHA256: "s"),
                readback: agreement)
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("stats-\(UUID().uuidString).json")
            try JSONEncoder().encode(statistics).write(to: url)
            addTeardownBlock { try FileManager.default.removeItem(at: url) }
            return url
        }
        func read(_ url: URL, product: Bool) throws -> AblationSiteStatistics {
            try AblationRunFolder.decodeStatistics(at: url, expected: .init(
                modelFileSHA256: "model", site: "block0.branch", units: 2, setFingerprintSHA256: "set-hash",
                puzzles: 90_378, samplePositions: 2, samplePositionsSHA256: "s", allowsNamedDifference: product))
        }
        // Every fixture is written before any assertion, so a failed write
        // can never pass for a refusal.
        let allowed = try file(differences: 591, within: false, allowed: true)
        let ordinary = try file(differences: 12, within: true, allowed: false)
        let claimsWithin = try file(differences: 591, within: true, allowed: false)
        let claimsOutside = try file(differences: 0, within: false, allowed: false)
        let allowedWithin = try file(differences: 0, within: true, allowed: true)
        let otherSite = try file(differences: 0, within: true, allowed: false, sites: ["block0.state"])
        let otherSet = try file(differences: 0, within: true, allowed: false, set: "other")
        XCTAssertNoThrow(try read(allowed, product: true))
        XCTAssertThrowsError(try read(allowed, product: false), "a map's own statistics allow no difference")
        XCTAssertNoThrow(try read(ordinary, product: false))
        XCTAssertThrowsError(try read(claimsWithin, product: true), "a within-tolerance flag its own counts contradict")
        XCTAssertThrowsError(try read(claimsOutside, product: true), "an outside-tolerance flag its own counts contradict")
        XCTAssertThrowsError(try read(allowedWithin, product: true), "an allowance on a network that agreed")
        XCTAssertThrowsError(try read(otherSite, product: true), "another site's agreement")
        XCTAssertThrowsError(try read(otherSet, product: true), "an agreement on another set")
        // Another sample of the same size (R8 would divide by its standard deviations) is refused.
        XCTAssertThrowsError(try AblationRunFolder.decodeStatistics(at: ordinary, expected: .init(
            modelFileSHA256: "model", site: "block0.branch", units: 2, setFingerprintSHA256: "set-hash",
            puzzles: 90_378, samplePositions: 2, samplePositionsSHA256: "another-sample", allowsNamedDifference: true)),
                             "statistics taken over another sample of the same size")
    }

    /// Protects: the browser's readers accept the products the phase-5 data
    /// run wrote into map 4 (schema 1, no file hash of its own): all 26
    /// sites' statistics, the five branch sites marked allowed and no other,
    /// and both quiet-match files. Fails if a reader required what a
    /// schema-1 map lacks or the strict checks rejected real files. Skipped
    /// where map 4 or its statistics product is not on the Mac.
    func testMap4ProductsReadThroughTheBrowsersReaders() throws {
        let folder = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Ablation/map4-782k-large")
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("analysis/stats/manifest.json").path) else {
            throw XCTSkip("map 4's statistics product is not on this Mac")
        }
        let run = try AblationRunFolder.readStoredRun(folder)
        XCTAssertEqual(run.siteNames.count, 26)
        for site in run.siteNames {
            let statistics = try XCTUnwrap(try AblationRunFolder.siteStatistics(runFolder: folder, run: run, site: site), site)
            XCTAssertEqual(statistics.readback.differenceAllowed, site.hasSuffix(".branch"), site)
        }
        for site in ["block0.state", "block2.state"] {
            let quiet = try XCTUnwrap(try AblationRunFolder.quietMatches(runFolder: folder, run: run, site: site), site)
            XCTAssertEqual(quiet.channels.count, 128)
            XCTAssertEqual(quiet.maxTopValueDifference, 0)
        }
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
