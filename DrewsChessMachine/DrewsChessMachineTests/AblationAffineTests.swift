import XCTest
@testable import DrewsChessMachine

/// B3's dose-response settings (`AblationAffineSetting`) through F4a's
/// affine network (`NETWORK_INSIGHT_PLAN.md` V-B3).
final class AblationAffineTests: XCTestCase {
    private typealias F = AblationInterventionFixtures

    private static func unit(_ site: AblationSiteID, _ index: Int) -> AblationMapCLI.Unit {
        AblationMapCLI.Unit(name: "\(site).ch\(index)", site: site, index: index, members: nil, meanRefusal: nil)
    }

    /// Protects: a setting's feed puts g on the unit's gain and β·μ on its squares only, every other unit intact.
    /// Fails if: β·μ is written to another channel's squares, the gain to all units, or μ is required for β = 0.
    func testASettingsFeedTouchesOnlyItsUnit() async throws {
        try F.requireMetal()
        let site = AblationSiteID.blockBranch(block: 0)
        let network = try ChessNetwork(arch: F.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: [site.description], ablationIntervention: .affine)
        let record = try XCTUnwrap(network.ablationSites.first)
        let means = (0..<(16 * 64)).map { Float($0) / 100 }
        let feed = try AblationAffineSetting(gain: 0.25, meanCoefficient: 0.75).feed(for: Self.unit(site, 3), site: record, means: means)
        for c in 0..<16 { XCTAssertEqual(feed.keep[c], c == 3 ? 0.25 : 1) }
        for k in 0..<(16 * 64) { XCTAssertEqual(feed.fill[k], k / 64 == 3 ? 0.75 * means[k] : 0) }
        XCTAssertNoThrow(try AblationAffineSetting(gain: 0, meanCoefficient: 0).feed(for: Self.unit(site, 3), site: record, means: nil))
        XCTAssertThrowsError(try AblationAffineSetting(gain: 1, meanCoefficient: -1).feed(for: Self.unit(site, 3), site: record,
                                                                                         means: nil))
        XCTAssertEqual(AblationAffineSetting(gain: 1, meanCoefficient: -0.5).label, "g1_b-0.5")
        XCTAssertEqual(AblationAffineSetting(gain: 0.25, meanCoefficient: 0.75).label, "g0.25_b0.75")
    }

    /// Protects: the two B3 equations differ: on a unit whose value is x = μ + s, "remove the offset" (h = 1) leaves
    /// exactly s at the site and "toward the mean" at g = 0 leaves exactly μ.
    /// Fails if: β is applied as an absolute offset instead of a multiple of μ, its sign is flipped, or the gain
    /// is not applied to the activation.
    func testRemovingTheOffsetKeepsTheSignalAndGZeroKeepsTheMean() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let site = AblationSiteID.blockPreactivation(block: 1)
        let channel = 5
        let total: Float = 0.9, mean: Float = 0.35   // x = μ + s with s = 0.55 at every square
        // block 1's bn1 with γ = 0 and β = v at the channel: x = ReLU(v) = v everywhere.
        func withPreactivation(_ value: Float) throws -> [[Float]] {
            var weights = seeded.weights
            let gamma = try XCTUnwrap(seeded.index["blocks.1.bn1.weight"])
            let beta = try XCTUnwrap(seeded.index["blocks.1.bn1.bias"])
            weights[gamma][channel] = 0
            weights[beta][channel] = value
            return weights
        }
        let fixture = try withPreactivation(total)
        let network = try await F.network(arch, weights: fixture, sites: [site.description], intervention: .affine)
        let record = try XCTUnwrap(network.ablationSites.first)
        let means = [Float](repeating: mean, count: 16 * 64)
        let unit = Self.unit(site, channel)
        let removeOffset = try AblationAffineSetting(gain: 1, meanCoefficient: -1).feed(for: unit, site: record, means: means)
        let towardMean = try AblationAffineSetting(gain: 0, meanCoefficient: 1).feed(for: unit, site: record, means: means)
        let signal = try await F.pass(network, boards, [site: removeOffset])
        let offset = try await F.pass(network, boards, [site: towardMean])
        let signalOracle = try await F.production(arch, weights: try withPreactivation(total - mean), boards: boards)
        let meanOracle = try await F.production(arch, weights: try withPreactivation(mean), boards: boards)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(signal.policy, signalOracle.policy), 1e-5)
        XCTAssertLessThanOrEqual(F.maxAbsDifference(offset.policy, meanOracle.policy), 1e-5)
        XCTAssertGreaterThan(F.maxAbsDifference(signal.policy, offset.policy), 1e-4, "the two equations differ")
        // g = 1, β = 0 is intact.
        let intact = try await F.pass(network, boards, [:])
        let identity = try await F.pass(network, boards, [site: try AblationAffineSetting(gain: 1, meanCoefficient: 0)
            .feed(for: unit, site: record, means: means)])
        XCTAssertEqual(identity.policy.map(\.bitPattern), intact.policy.map(\.bitPattern))
    }

    /// Protects: through the map's records, a setting g = 0 with β = 1 is the mean ablation and β = 0 the zero
    /// ablation (the select network's feeds, `AblationMapCLI.feed`).
    /// Fails if: the affine feed and the map's mean fill disagree on μ's layout (per channel and square).
    func testGZeroSettingsEqualTheMapsZeroAndMeanPasses() async throws {
        try F.requireMetal()
        let arch = F.architecture
        let seeded = try await F.seededWeights(arch)
        let boards = try F.boards(arch)
        let site = AblationSiteID.blockState(block: 0)
        let affine = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .affine)
        let select = try await F.network(arch, weights: seeded.weights, sites: [site.description], intervention: .channelSelect)
        let affineSite = try XCTUnwrap(affine.ablationSites.first), selectSite = try XCTUnwrap(select.ablationSites.first)
        let means = (0..<(16 * 64)).map { Float(($0 * 37) % 101) / 50 - 1 }
        let unit = Self.unit(site, 11)
        for (method, coefficient) in [(AblationMapCLI.Method.zero, Float(0)), (.mean, 1)] {
            let viaMap = try await F.pass(select, boards, [site: try AblationMapCLI.feed(for: unit, method: method, site: selectSite,
                                                                                         means: means)])
            let viaSetting = try await F.pass(affine, boards, [site: try AblationAffineSetting(gain: 0, meanCoefficient: coefficient)
                .feed(for: unit, site: affineSite, means: means)])
            XCTAssertLessThanOrEqual(F.maxAbsDifference(viaMap.policy, viaSetting.policy), 1e-6, "\(method)")
            XCTAssertLessThanOrEqual(F.maxAbsDifference(viaMap.valueProbs, viaSetting.valueProbs), 1e-6, "\(method)")
        }
    }

    /// Protects: `--eval-affine <unit> <g> <b>` takes three values (b may be negative), repeats, and needs the
    /// affine run's means; a malformed or repeated arm is refused.
    /// Fails if: a negative b is read as a flag, the arm's values are swapped, or arms run without means.
    func testEvalAffineArgumentsParse() throws {
        let base = ["--eval-corpus", "c", "--eval-model", "m.safetensors"]
        let options = try EvalCorpusCLI.parseOptions(base + ["--eval-affine", "block1.branch.ch011", "1", "-0.5",
                                                             "--eval-affine", "block1.branch.ch011", "0.25", "0.75",
                                                             "--eval-affine-means", "/runs/affine"])
        XCTAssertEqual(options.affine, [
            .init(unit: "block1.branch.ch011", setting: AblationAffineSetting(gain: 1, meanCoefficient: -0.5)),
            .init(unit: "block1.branch.ch011", setting: AblationAffineSetting(gain: 0.25, meanCoefficient: 0.75)),
        ])
        XCTAssertEqual(options.affineMeansRun, "/runs/affine")
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(base + ["--eval-affine", "u", "1", "0"]), "no means")
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(base + ["--eval-affine-means", "/r"]), "means without an arm")
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(base + ["--eval-affine", "u", "x", "0", "--eval-affine-means", "/r"]))
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(base + ["--eval-affine", "u", "1", "--eval-affine-means", "/r"]))
        XCTAssertThrowsError(try EvalCorpusCLI.parseOptions(base + ["--eval-affine", "u", "1", "0", "--eval-affine", "u", "1", "0",
                                                                    "--eval-affine-means", "/r"]), "an arm twice")
    }
}
