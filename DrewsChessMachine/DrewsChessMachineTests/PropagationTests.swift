import XCTest
@testable import DrewsChessMachine

/// R8's propagation (plan validation V-R8): the network's per-unit mean |Δ|
/// against a CPU computation from two production readbacks, the constant
/// rule, a parallel head measuring exactly no change, the product file's
/// layout and the stratified sample.
final class PropagationTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// One site's values for `boards` through a production-graph readback.
    private func readback(_ arch: NetworkArchitecture, weights: [[Float]], site: AblationSiteID,
                          boards: (planes: [Float], count: Int)) async throws -> [Float] {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: [site.description], ablationReadback: true)
        try await network.loadWeights(weights)
        let pass = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
        return try XCTUnwrap(pass.sites[site])
    }

    /// Protects: the propagation network's Σ|x − x₀| and Σ(x − x₀)² per
    /// downstream unit over (position, square) rows of the unit removed
    /// against intact, and the intact pass's Σx², equal a CPU computation
    /// from two production readbacks, on a unit whose changes have mixed
    /// signs (Σ|Δ| far above |ΣΔ|) too.
    /// Fails if: the change is taken from batch sums (|Σx − Σx₀|), the intact
    /// feed is matched to the wrong positions or sites, the squared sum
    /// reduces the absolute change, or a reduction runs over the wrong axes.
    func testMeanAbsoluteChangeEqualsTwoProductionReadbacks() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, index) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let channel = 3
        let taps: [AblationSiteID] = [.blockMid(block: 0), .blockState(block: 1), .policyIntermediate, .valueFC1]
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: ["stem"],
                                       ablationPropagationTaps: Set(taps.map(\.description)))
        try await network.loadWeights(weights)
        let site = try XCTUnwrap(network.ablationSites.first)
        var keep = [Float](repeating: 1, count: site.keepElementCount)
        keep[channel] = 0
        let intact = try await network.evaluatePropagationIntact(boards: boards.planes, count: boards.count)
        let removed = try await network.evaluatePropagationPass(
            boards: boards.planes, count: boards.count,
            feeds: [.stem: .init(keep: keep, fill: [Float](repeating: 0, count: site.fillElementCount))], intact: intact)
        // The same removal by hand: the stem's BN γ and β of the channel 0,
        // so BN gives 0 and ReLU(0) = 0 there.
        var edited = weights
        edited[try XCTUnwrap(index["stem.bn.weight"])][channel] = 0
        edited[try XCTUnwrap(index["stem.bn.bias"])][channel] = 0
        var sawMixedSigns = false
        for tap in network.ablationPropagationTaps {
            let before = try await readback(arch, weights: weights, site: tap.id, boards: boards)
            let after = try await readback(arch, weights: edited, site: tap.id, boards: boards)
            let squares = tap.elementsPerPosition / tap.unitCount
            let rows = Double(boards.count * squares)
            let absolute = try XCTUnwrap(removed.absoluteChangeSums[tap.id])
            let squared = try XCTUnwrap(removed.squaredChangeSums[tap.id])
            let intactSquares = try XCTUnwrap(intact.squareSums[tap.id])
            for unit in 0..<tap.unitCount {
                var sumAbs = 0.0, sum = 0.0, sumSquared = 0.0, sumIntactSquared = 0.0
                for position in 0..<boards.count {
                    for k in 0..<squares {
                        let i = (position * tap.unitCount + unit) * squares + k
                        let delta = Double(after[i]) - Double(before[i])
                        sumAbs += abs(delta)
                        sum += delta
                        sumSquared += delta * delta
                        sumIntactSquared += Double(before[i]) * Double(before[i])
                    }
                }
                let expected = sumAbs / rows
                XCTAssertEqual(Double(absolute[unit]) / rows, expected, accuracy: 1e-5 + 1e-4 * expected, "\(tap.id) unit \(unit)")
                XCTAssertEqual(Double(squared[unit]) / rows, sumSquared / rows, accuracy: 1e-5 + 1e-4 * sumSquared / rows,
                               "\(tap.id) unit \(unit) Δ²")
                XCTAssertEqual(Double(intactSquares[unit]), sumIntactSquared, accuracy: 1e-4 + 1e-4 * sumIntactSquared,
                               "\(tap.id) unit \(unit) x²")
                if sumAbs > 1e-3, abs(sum) < 0.5 * sumAbs { sawMixedSigns = true }
            }
        }
        XCTAssertTrue(sawMixedSigns, "the fixture must hold a unit with mixed-sign changes")
    }

    /// Protects: a pass that keeps every unit measures exactly no change (the
    /// intact tensors are the network's own, fed back resident), and a head
    /// not downstream of the removed site (policy.pre for value.conv) moves
    /// by exactly 0.
    /// Fails if: the intact activations came from another graph or another
    /// chunk, or the value head fed the policy head.
    func testAKeptPassAndAParallelHeadMeasureExactlyNoChange() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: ["value.conv"],
                                       ablationPropagationTaps: ["policy.pre", "value.fc1"])
        try await network.loadWeights(weights)
        let site = try XCTUnwrap(network.ablationSites.first)
        let intact = try await network.evaluatePropagationIntact(boards: boards.planes, count: boards.count)
        let kept = try await network.evaluatePropagationPass(boards: boards.planes, count: boards.count, feeds: [:], intact: intact)
        for sums in kept.absoluteChangeSums.values { XCTAssertTrue(sums.allSatisfy { $0 == 0 }, "every sum exactly 0, none NaN") }
        let removed = try await network.evaluatePropagationPass(
            boards: boards.planes, count: boards.count,
            feeds: [.valueConv: .init(keep: [Float](repeating: 0, count: site.keepElementCount),
                                      fill: [Float](repeating: 0, count: site.fillElementCount))], intact: intact)
        XCTAssertEqual(removed.absoluteChangeSums[.policyIntermediate]?.allSatisfy { $0 == 0 }, true)
        let changed = try XCTUnwrap(removed.absoluteChangeSums[.valueFC1])
        XCTAssertTrue(changed.allSatisfy(\.isFinite), "Array.max() can drop a NaN")
        XCTAssertGreaterThan(changed.max() ?? 0, 0)
    }

    /// Protects: the constant rule in its three cases: σ = 0 in a site whose
    /// median σ > 0; σ = 0 in a site whose median σ = 0 (the absolute
    /// floor); σ just above the threshold (not constant). None gives Inf or
    /// NaN.
    /// Fails if: the floor is dropped (a zero median makes σ = 0 relative,
    /// dividing by 0), or the comparison is strict on the wrong side.
    /// Protects: propagation taps only sites the run mapped. A spatial map never maps `value.fc1`, and the stats
    /// product refuses an unmapped site, so a tap there would demand statistics that cannot be made.
    /// Fails if: an unmapped downstream site is tapped, or a mapped one is dropped.
    func testPropagationTapsOnlyMappedSites() {
        let arch = Fixtures.architecture
        let catalog: [AblationSiteID] = [.stem, .blockState(block: 0), .blockState(block: 1), .policyIntermediate, .valueFC1]
        let all = Set(catalog.map(\.description))
        let everything = PropagationCLI.tapSites(of: .stem, catalog: catalog, mapped: all, architecture: arch)
        XCTAssertTrue(everything.contains(.valueFC1))
        let withoutHidden = PropagationCLI.tapSites(of: .stem, catalog: catalog, mapped: all.subtracting(["value.fc1"]),
                                                    architecture: arch)
        XCTAssertFalse(withoutHidden.contains(.valueFC1))
        XCTAssertEqual(Set(withoutHidden), Set(everything).subtracting([.valueFC1]))
    }

    func testTheConstantRuleInItsThreeCases() {
        XCTAssertEqual(AblationPropagation.change(meanAbsolute: 0.5, sigma: 0, siteMedianSigma: 2), .constant(absolute: 0.5))
        XCTAssertEqual(AblationPropagation.change(meanAbsolute: 0.5, sigma: 0, siteMedianSigma: 0), .constant(absolute: 0.5))
        let threshold = AblationPropagation.constantThreshold(siteMedianSigma: 2)
        XCTAssertEqual(threshold, 2e-6)
        let above = threshold.nextUp
        XCTAssertEqual(AblationPropagation.change(meanAbsolute: 1, sigma: above, siteMedianSigma: 2), .relative(1 / above))
        XCTAssertEqual(AblationPropagation.change(meanAbsolute: 1, sigma: threshold, siteMedianSigma: 2), .constant(absolute: 1))
        XCTAssertEqual(AblationPropagation.constantThreshold(siteMedianSigma: 0), 1e-12)
        for change in [AblationPropagation.change(meanAbsolute: 0, sigma: 0, siteMedianSigma: 0),
                       AblationPropagation.change(meanAbsolute: 3, sigma: 1e-13, siteMedianSigma: 0)] {
            XCTAssertTrue(change.magnitude.isFinite)
        }
    }

    /// Protects: a unit constant on the reference sample gets σ = 0, so the
    /// constant rule applies even where the stored σ kept rounding.
    /// Fails if: the stored σ (≈ 3e-8 for 65,536 equal Float32 values) is used
    /// as is, giving a relative change on a site whose median σ is 0.
    func testAConstantReferenceUnitHasZeroSigma() {
        func summary(std: Double, minimum: Double, maximum: Double) -> ActivationStatistics.UnitSummary {
            .init(mean: minimum, standardDeviation: std, meanAbs: abs(minimum), fractionPositive: 1, maximum: maximum,
                  minimum: minimum, spatialStandardDeviation: 0)
        }
        let constant = summary(std: 3.3e-8, minimum: 0.2209, maximum: 0.2209)
        XCTAssertEqual(AblationPropagation.referenceSigma(constant), 0)
        XCTAssertEqual(AblationPropagation.change(meanAbsolute: 0.1, sigma: AblationPropagation.referenceSigma(constant),
                                                  siteMedianSigma: 0), .constant(absolute: 0.1))
        XCTAssertEqual(AblationPropagation.referenceSigma(summary(std: 0.5, minimum: -1, maximum: 1)), 0.5)
    }

    /// Protects: a change is resolved only above twice its unit's null-pass
    /// floor, and a file whose floor list does not match its units is
    /// refused.
    /// Fails if: a change equal to the floor (the bf16 rounding of the intact
    /// tensor) is shown as an effect, or a floor list of another length is
    /// read against the wrong units.
    func testAChangeWithinTheFloorIsNotResolved() {
        XCTAssertFalse(AblationPropagation.resolved(meanAbsolute: 0.02, floor: 0.01))
        XCTAssertTrue(AblationPropagation.resolved(meanAbsolute: 0.0201, floor: 0.01))
        XCTAssertTrue(AblationPropagation.resolved(meanAbsolute: 1e-9, floor: 0))
        XCTAssertFalse(AblationPropagation.resolved(meanAbsolute: 0, floor: 0))
        let header = AblationPropagation.Header(
            schema: AblationPropagation.schema, site: "stem", build: 1, git: "x", modelFileSHA256: "m", sampleIndicesSHA256: "s",
            puzzles: 1, chunkPositions: 1,
            agreement: .init(puzzles: 1, solveDifferences: 0, maxNLLDifference: 0, withinTolerance: true, differenceAllowed: false),
            taps: [.init(site: "tower", units: 2, squares: 1, sigma: [1, 1], medianSigma: 1, intactMeanSquareTotal: 1,
                         nullPassMaxMeanAbsolute: 0, nullPassMeanAbsolute: [0])],
            passes: [])
        XCTAssertThrowsError(try AblationPropagation.File(header: header, values: []))
    }

    /// Protects: the shared median (σ medians, saliency and patching
    /// summaries) is the middle value, or the mean of the two middle ones,
    /// and has no value for an empty list.
    /// Fails if: an empty list reads as a median of 0 (a silent default a
    /// summary would print as a measurement), or an even count takes one
    /// middle value.
    func testTheMedianOfNothingIsNotAvailable() {
        XCTAssertNil(AblationPropagation.median([]))
        XCTAssertEqual(AblationPropagation.median([3]), 3)
        XCTAssertEqual(AblationPropagation.median([3, 1, 2]), 2)
        XCTAssertEqual(AblationPropagation.median([4, 1, 3, 2]), 2.5)
    }

    /// Protects: the product file's byte layout round-trips (header, then per
    /// pass per tap per unit mean |Δ| and mean Δ²), relative L2 is
    /// √(Σ mean Δ² / Σ intact mean x²), and a truncated body is refused.
    /// Fails if: the value order changes (a tap's values read as another's),
    /// or a short file is read with missing values.
    func testThePropagationFileRoundTripsAndRefusesATruncatedBody() throws {
        let taps = [
            AblationPropagation.Tap(site: "block0.mid", units: 2, squares: 64, sigma: [1, 0], medianSigma: 0.5,
                                    intactMeanSquareTotal: 4, nullPassMaxMeanAbsolute: 0,
                                    nullPassMeanAbsolute: [0, 0]),
            AblationPropagation.Tap(site: "value.fc1", units: 1, squares: 1, sigma: [2], medianSigma: 2,
                                    intactMeanSquareTotal: 9, nullPassMaxMeanAbsolute: 0,
                                    nullPassMeanAbsolute: [0]),
        ]
        let header = AblationPropagation.Header(
            schema: AblationPropagation.schema, site: "stem", build: 1, git: "x", modelFileSHA256: "m", sampleIndicesSHA256: "s",
            puzzles: 6, chunkPositions: 6,
            agreement: .init(puzzles: 6, solveDifferences: 0, maxNLLDifference: 0, withinTolerance: true, differenceAllowed: false),
            taps: taps, passes: [.init(unit: "stem.ch000", method: "zero"), .init(unit: "stem.ch001", method: "mean")])
        let values: [Float] = [0.5, 1, 0.25, 3, 4, 7, /* pass 1 */ 1, 1, 2, 4, 6, 9]
        let file = try AblationPropagation.File(header: header, values: values)
        let decoded = try AblationPropagation.File(decoding: try file.encoded())
        XCTAssertEqual(decoded, file)
        XCTAssertEqual(decoded.meanAbsolute(pass: 1, tap: 1, unit: 0), 6)
        XCTAssertEqual(decoded.meanSquare(pass: 0, tap: 0, unit: 1), 3)
        XCTAssertEqual(decoded.change(pass: 0, tap: 0, unit: 1), .constant(absolute: 0.25))
        XCTAssertEqual(decoded.change(pass: 1, tap: 1, unit: 0), .relative(3))
        XCTAssertEqual(try XCTUnwrap(decoded.relativeL2(pass: 0, tap: 0)), (4.0 / 4).squareRoot(), accuracy: 1e-12)
        let encoded = try file.encoded()
        XCTAssertThrowsError(try AblationPropagation.File(decoding: encoded.prefix(encoded.count - 4)))
        XCTAssertThrowsError(try AblationPropagation.File(header: header, values: Array(values.dropLast())))
    }

    /// Protects: a corrupted file is an error, never a trap or a silent
    /// value: a header whose unit count would overflow the size arithmetic,
    /// a negative mean square, a NaN mean |Δ|, a network agreement that is
    /// missing, contradicts its counts or failed beyond its allowance.
    /// Fails if: sizes are multiplied before they are bounded (an `Int.max`
    /// unit count traps), or values are accepted unchecked.
    func testACorruptedPropagationFileIsRefused() throws {
        func header(units: Int, agreement: AblationPropagation.Agreement? = .init(
            puzzles: 1, solveDifferences: 0, maxNLLDifference: 0, withinTolerance: true, differenceAllowed: false))
            -> AblationPropagation.Header {
            AblationPropagation.Header(
                schema: AblationPropagation.schema, site: "stem", build: 1, git: "x", modelFileSHA256: "m", sampleIndicesSHA256: "s",
                puzzles: 1, chunkPositions: 1, agreement: agreement,
                taps: [.init(site: "tower", units: units, squares: 1, sigma: [1], medianSigma: 1, intactMeanSquareTotal: 1,
                             nullPassMaxMeanAbsolute: 0, nullPassMeanAbsolute: [0])],
                passes: [.init(unit: "stem.ch000", method: "zero")])
        }
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: Int.max), values: []))
        XCTAssertNoThrow(try AblationPropagation.File(header: header(units: 1), values: [0.5, 0.25]))
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: 1), values: [0.5, -0.25]))
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: 1), values: [.nan, 0.25]))
        // The network's agreement is checked on read: missing, contradicting its counts, or failing unallowed.
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: 1, agreement: nil), values: [0.5, 0.25]))
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: 1, agreement: .init(
            puzzles: 1, solveDifferences: 1, maxNLLDifference: 0, withinTolerance: true, differenceAllowed: false)),
                                                          values: [0.5, 0.25]), "a within flag its counts contradict")
        XCTAssertThrowsError(try AblationPropagation.File(header: header(units: 1, agreement: .init(
            puzzles: 1, solveDifferences: 1, maxNLLDifference: 0, withinTolerance: false, differenceAllowed: true)),
                                                          values: [0.5, 0.25]), "an allowance beyond the bound")
    }

    /// Protects: the sample is stratified by category (each category's share
    /// by largest remainder), without repeats, ascending and the same on
    /// every call; a count above the set or below 1 is refused.
    /// Fails if: the draw ignores the strata, repeats a puzzle, or depends on
    /// anything but the seed.
    func testTheSampleIsStratifiedAndRepeatable() throws {
        let categories = Array(repeating: "a", count: 60) + Array(repeating: "b", count: 30) + Array(repeating: "c", count: 10)
        let sample = try AblationPropagation.stratifiedSample(categories: categories, count: 10)
        XCTAssertEqual(sample, try AblationPropagation.stratifiedSample(categories: categories, count: 10))
        XCTAssertEqual(sample, sample.sorted())
        XCTAssertEqual(Set(sample).count, 10)
        let counts = Dictionary(grouping: sample, by: { categories[$0] }).mapValues(\.count)
        XCTAssertEqual(counts, ["a": 6, "b": 3, "c": 1])
        // 7 of 3 equal categories: shares 2.33 each, the remainder to the first by name.
        let even = Array(repeating: "x", count: 5) + Array(repeating: "y", count: 5) + Array(repeating: "z", count: 5)
        let uneven = Dictionary(grouping: try AblationPropagation.stratifiedSample(categories: even, count: 7),
                                by: { even[$0] }).mapValues(\.count)
        XCTAssertEqual(uneven, ["x": 3, "y": 2, "z": 2])
        XCTAssertThrowsError(try AblationPropagation.stratifiedSample(categories: categories, count: 101))
        XCTAssertThrowsError(try AblationPropagation.stratifiedSample(categories: categories, count: 0))
    }
}
