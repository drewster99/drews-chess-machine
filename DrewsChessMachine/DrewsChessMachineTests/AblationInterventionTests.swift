import XCTest
@testable import DrewsChessMachine

/// F4a's interventions (`AblationIntervention`, `AblationSiteRecorder`):
/// the refusal table, the spatial keep and the affine kind against oracles
/// built without them (`NETWORK_INSIGHT_PLAN.md` V-F4a).
final class AblationInterventionTests: XCTestCase {
    private typealias F = AblationInterventionFixtures

    /// Protects: every refusal of the plan's table is declared, named, and only those.
    /// Fails if: a cell of the table changes (e.g. hidden units accept a spatial keep, an input plane an affine, the
    /// Engram gate an injection) or a refusal has no reason.
    func testTheRefusalTableIsDeclared() {
        let select: [AblationSiteID] = [.stem, .blockPreactivation(block: 0), .blockMid(block: 0), .blockBranch(block: 0),
                                        .blockSkipProjection(block: 1), .blockState(block: 0), .tower, .policyIntermediate,
                                        .valueConv, .featureSkip]
        for site in select {
            for kind in AblationIntervention.allCases {
                XCTAssertNil(site.interventionRefusal(kind), "\(site) \(kind)")
            }
        }
        let gate = AblationSiteID.engramGate(branch: "m", position: 0)
        let hidden: [AblationSiteID] = [.valueFC1, .blockSEFC1(block: 0)]
        let weightMasked: [AblationSiteID] = [.engramRows(branch: "m", position: 0), .engramContribution(branch: "m", position: 0)]
        // (site, kind) → refused?
        var expected: [(AblationSiteID, AblationIntervention, Bool)] = [
            (gate, .channelSelect, false), (gate, .spatialSelect, false), (gate, .affine, false), (gate, .inject, true),
            (.inputPlanes, .channelSelect, false), (.inputPlanes, .spatialSelect, false), (.inputPlanes, .affine, true),
            (.inputPlanes, .inject, true),
            (.blockSE(block: 0), .channelSelect, false), (.blockSE(block: 0), .spatialSelect, true),
            (.blockSE(block: 0), .affine, true), (.blockSE(block: 0), .inject, true),
            (weightMasked[0], .affine, true), (weightMasked[1], .affine, false),
        ]
        for site in hidden {
            expected += [(site, .channelSelect, false), (site, .spatialSelect, true), (site, .affine, false), (site, .inject, false)]
        }
        for site in weightMasked {
            expected += [(site, .channelSelect, false), (site, .spatialSelect, true), (site, .inject, true)]
        }
        for (site, kind, refused) in expected {
            let refusal = site.interventionRefusal(kind)
            XCTAssertEqual(refusal != nil, refused, "\(site) \(kind)")
            if let refusal { XCTAssertFalse(refusal.isEmpty) }
        }
        // Spatial units on the input planes: per-square planes only.
        let planes = InputEncoding.basic25.planes
        for (index, plane) in planes.enumerated() {
            let refusal = AblationIntervention.spatialSelect.unitRefusal(site: .inputPlanes, index: index, encoding: .basic25)
            XCTAssertEqual(refusal == nil, plane.fill == .perSquare, "plane \(index) \(plane.name)")
        }
        XCTAssertNotNil(AblationIntervention.spatialSelect.unitRefusal(site: .inputPlanes, index: nil, encoding: .basic25))
        XCTAssertTrue(planes.contains { $0.fill == .broadcast } && planes.contains { $0.fill == .constant },
                      "the fixture covers broadcast and constant planes")
    }

    /// Protects: a network asked for an intervention one of its sites refuses is never built, and the refusal names
    /// the site (an injection at the input planes included; injection itself is built since phase 8).
    /// Fails if: a refused site is silently left unmasked (the network built without it), or an injection network
    /// builds with a site that refuses injection.
    func testARefusedSiteRefusesTheWholeNetwork() throws {
        try F.requireMetal()
        let arch = F.architecture
        func refusals(_ sites: Set<String>, _ kind: AblationIntervention) -> [String] {
            do {
                _ = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad, ablationSites: true,
                                     ablationSiteFilter: sites, ablationIntervention: kind)
                return []
            } catch ChessNetworkError.ablationInterventionRefused(let list) {
                return list
            } catch {
                XCTFail("unexpected \(error)")
                return []
            }
        }
        XCTAssertTrue(refusals(["input", "stem"], .affine).contains { $0.hasPrefix("input:") })
        XCTAssertTrue(refusals(["value.fc1"], .spatialSelect).contains { $0.hasPrefix("value.fc1:") })
        XCTAssertTrue(refusals(["input", "stem"], .inject).contains { $0.hasPrefix("input:") })
        XCTAssertEqual(refusals(["stem", "value.fc1"], .affine), [])
    }

    /// Protects: the affine network at g = 1, b = 0 is the intact network; at g = 0 it is the select network's zero
    /// and mean ablation exactly.
    /// Fails if: the gain or offset placeholder is swapped, broadcast over the wrong axis, or the default feed is not
    /// g = 1, b = 0.
    func testAffineEndpointsEqualIntactAndTheSelectAblations() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let site = AblationSiteID.blockBranch(block: 1)
        let affine = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .affine)
        let select = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .channelSelect)
        let production = try await F.production(arch, weights: seeded.weights, boards: boards)
        let intact = try await F.pass(affine, boards, [:])
        XCTAssertLessThanOrEqual(F.maxAbsDifference(intact.policy, production.policy), 1e-5)
        let unitGain = try await F.pass(affine, boards, [site: .init(gain: [Float](repeating: 1, count: 16),
                                                                         offset: [Float](repeating: 0, count: 16 * 64))])
        XCTAssertEqual(unitGain.policy.map(\.bitPattern), intact.policy.map(\.bitPattern), "an explicit g = 1, b = 0 is intact")
        let channel = 6
        var gains = [Float](repeating: 1, count: 16)
        gains[channel] = 0
        var keep = [Float](repeating: 1, count: 16)
        keep[channel] = 0
        var fill = [Float](repeating: 0, count: 16 * 64)
        for square in 0..<64 { fill[channel * 64 + square] = 0.3 + Float(square % 5) * 0.1 }
        for offset in [[Float](repeating: 0, count: 16 * 64), fill] {
            let viaAffine = try await F.pass(affine, boards, [site: .init(gain: gains, offset: offset)])
            let viaSelect = try await F.pass(select, boards, [site: .init(keep: keep, fill: offset)])
            XCTAssertLessThanOrEqual(F.maxAbsDifference(viaAffine.policy, viaSelect.policy), 1e-6)
            XCTAssertLessThanOrEqual(F.maxAbsDifference(viaAffine.valueProbs, viaSelect.valueProbs), 1e-6)
            XCTAssertGreaterThan(F.maxAbsDifference(viaAffine.policy, intact.policy), 1e-4, "the removal changes the output")
        }
    }

    /// Protects: a spatial keep removes an input plane on chosen squares only, in NCHW square order.
    /// Fails if: the keep is broadcast per channel (all squares), transposed (files for ranks), or read per channel.
    func testASpatialKeepRemovesAPlaneOnChosenSquaresOnly() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let planes = arch.inputPlanes
        let plane = try XCTUnwrap(arch.inputEncoding.planes.firstIndex { $0.fill == .perSquare && $0.name == "My Pawns" })
        // The first encoder-frame row holding the mover's pawns in the first position.
        let rank = try XCTUnwrap((0..<8).first { row in
            (0..<8).contains { boards.planes[plane * 64 + row * 8 + $0] != 0 }
        })
        var keep = [Float](repeating: 1, count: planes * 64)
        for square in (rank * 8)..<(rank * 8 + 8) { keep[plane * 64 + square] = 0 }
        var edited = boards.planes
        for position in 0..<boards.count {
            for square in (rank * 8)..<(rank * 8 + 8) { edited[(position * planes + plane) * 64 + square] = 0 }
        }
        XCTAssertNotEqual(edited, boards.planes, "the fixture has pawns on that rank")
        let spatial = try await F.network(arch, weights: seeded.weights, sites: ["input"], intervention: .spatialSelect)
        let masked = try await F.pass(spatial, boards, [.inputPlanes: .init(keep: keep, fill: [Float](repeating: 0, count: planes * 64))])
        let oracle = try await F.production(arch, weights: seeded.weights, boards: (edited, boards.count))
        XCTAssertLessThanOrEqual(F.maxAbsDifference(masked.policy, oracle.policy), 1e-5)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(masked.valueProbs, oracle.probs), 1e-6)
        // A spatial keep removing every square of a channel equals the channel select.
        let site = AblationSiteID.blockState(block: 0)
        let spatialState = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .spatialSelect)
        let channelState = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .channelSelect)
        var everySquare = [Float](repeating: 1, count: 16 * 64)
        for square in 0..<64 { everySquare[3 * 64 + square] = 0 }
        var perChannel = [Float](repeating: 1, count: 16)
        perChannel[3] = 0
        let zeros = [Float](repeating: 0, count: 16 * 64)
        let a = try await F.pass(spatialState, boards, [site: .init(keep: everySquare, fill: zeros)])
        let b = try await F.pass(channelState, boards, [site: .init(keep: perChannel, fill: zeros)])
        XCTAssertEqual(a.policy.map(\.bitPattern), b.policy.map(\.bitPattern))
    }

    /// Protects: an Engram contribution takes the affine kind as a gain on its weights only; an offset is refused.
    /// Fails if: the gain is applied to the activation (splitting the fused projection) instead of the weights, or a
    /// non-zero offset is accepted.
    func testAnEngramContributionTakesAGainOnly() async throws {
        try F.requireMetal()
        var arch = F.architecture
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        let seeded = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 51))
        let weights = try await seeded.exportWeights()
        let boards = try F.boards(arch)
        let site = AblationSiteID.engramContribution(branch: "engram1", position: 0)
        let affine = try await F.network(arch, weights: weights, sites: [site.description], intervention: .affine)
        let select = try await F.network(arch, weights: weights, sites: [site.description], intervention: .channelSelect)
        let channels = try XCTUnwrap(affine.ablationSites.first { $0.id == site }).unitCount
        var keep = [Float](repeating: 1, count: channels)
        keep[2] = 0
        let zeros = [Float](repeating: 0, count: channels * 64)
        var gains = [Float](repeating: 1, count: channels)
        gains[2] = 0
        let viaGain = try await F.pass(affine, boards, [site: .init(gain: gains, offset: zeros)])
        let viaSelect = try await F.pass(select, boards, [site: .init(keep: keep, fill: zeros)])
        XCTAssertLessThanOrEqual(F.maxAbsDifference(viaGain.policy, viaSelect.policy), 1e-6)
        // A fractional gain is the production network with that output channel's projection weights scaled (a
        // Boolean weight mask could only keep or zero them).
        gains[2] = 0.4
        let valueName = try XCTUnwrap(arch.engram?.branches.first?.valueTensorName)
        let plan = arch.weightTensorPlan()
        let valueIndex = try XCTUnwrap(plan.firstIndex { $0.name == valueName })
        var scaled = weights
        let perOutput = scaled[valueIndex].count / channels
        for k in 0..<perOutput { scaled[valueIndex][2 * perOutput + k] *= 0.4 }
        let viaFraction = try await F.pass(affine, boards, [site: .init(gain: gains, offset: zeros)])
        let oracle = try await F.production(arch, weights: scaled, boards: boards)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(viaFraction.policy, oracle.policy), 1e-5)
        XCTAssertGreaterThan(F.maxAbsDifference(viaFraction.policy, viaGain.policy), 1e-6, "0.4 is not 0")
        var offset = zeros
        offset[2 * 64] = 0.5
        do {
            _ = try await F.pass(affine, boards, [site: .init(gain: gains, offset: offset)])
            XCTFail("an offset on a weight-masked site must be refused")
        } catch ChessNetworkError.ablationFeed(let detail) {
            XCTAssertTrue(detail.contains("gain only"), detail)
        }
    }

    /// Protects: a two-site network's intact pass equals production, and its two-unit feed removes both units.
    /// Fails if: the filter builds only one of the sites or one site's feed is dropped.
    func testATwoSiteNetworkRemovesBothUnits() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let sites = AblationSiteSet([.blockState(block: 0), .stem])
        let two = try await F.network(arch, weights: seeded.weights, sites: sites.filter, intervention: .channelSelect)
        XCTAssertEqual(Set(two.ablationSites.map(\.id)), Set(sites.sites))
        let production = try await F.production(arch, weights: seeded.weights, boards: boards)
        let intact = try await F.pass(two, boards, [:])
        XCTAssertLessThanOrEqual(F.maxAbsDifference(intact.policy, production.policy), 1e-5)
        var keep = [Float](repeating: 1, count: 16)
        keep[4] = 0
        let zeros = [Float](repeating: 0, count: 16 * 64)
        let both = try await F.pass(two, boards, [.stem: .init(keep: keep, fill: zeros), .blockState(block: 0): .init(keep: keep, fill: zeros)])
        let stemOnly = try await F.pass(two, boards, [.stem: .init(keep: keep, fill: zeros)])
        let stateOnly = try await F.pass(two, boards, [.blockState(block: 0): .init(keep: keep, fill: zeros)])
        XCTAssertGreaterThan(F.maxAbsDifference(both.policy, stemOnly.policy), 1e-5, "the state site's feed acts")
        XCTAssertGreaterThan(F.maxAbsDifference(both.policy, stateOnly.policy), 1e-5, "the stem site's feed acts")
    }

    /// Protects: a spatial feed never cuts a broadcast or constant input plane by square.
    /// Fails if: the network accepts a feed removing a castling (broadcast) plane on one square.
    func testASpatialFeedRefusesCuttingABroadcastPlane() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let planes = arch.inputPlanes
        let broadcast = try XCTUnwrap(arch.inputEncoding.planes.firstIndex { $0.fill == .broadcast })
        let spatial = try await F.network(arch, weights: seeded.weights, sites: ["input"], intervention: .spatialSelect)
        var keep = [Float](repeating: 1, count: planes * 64)
        keep[broadcast * 64 + 10] = 0
        let zeros = [Float](repeating: 0, count: planes * 64)
        do {
            _ = try await F.pass(spatial, boards, [.inputPlanes: .init(keep: keep, fill: zeros)])
            XCTFail("a broadcast plane cut on one square must be refused")
        } catch ChessNetworkError.ablationFeed(let detail) {
            XCTAssertTrue(detail.contains("never cut by square"), detail)
        }
        // The whole plane removed (all 64 squares) is a plane removal, not a cut.
        for square in 0..<64 { keep[broadcast * 64 + square] = 0 }
        _ = try await F.pass(spatial, boards, [.inputPlanes: .init(keep: keep, fill: zeros)])
    }
}
