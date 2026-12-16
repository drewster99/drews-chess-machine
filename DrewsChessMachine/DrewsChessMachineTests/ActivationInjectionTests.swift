import XCTest
@testable import DrewsChessMachine

/// F4b's activation injection (plan validation V-F4b) on small fp32 fixtures
/// without later Engram branches: a full patch reproduces the donor's
/// outputs, a self-patch is intact, a zero injection is zero ablation, and on
/// a feature-skip model a full patch needs the skip patched too.
final class ActivationInjectionTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// The positions of `boards` (all `count` of them) at `sites`, read by
    /// F3's readback networks on `weights`.
    private func activations(_ arch: NetworkArchitecture, weights: [[Float]], sites: [AblationSiteID],
                             boards: (planes: [Float], count: Int)) async throws -> [AblationSiteID: [Float]] {
        var out: [AblationSiteID: [Float]] = [:]
        for site in sites {
            let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSiteFilter: [site.description], ablationReadback: true)
            try await network.loadWeights(weights)
            let pass = try await network.evaluateReadbackPass(boards: boards.planes, count: boards.count)
            out[site] = pass.sites[site]
        }
        return out
    }

    /// `boards` with the positions in another order (the donors of a patch).
    private func permuted(_ boards: (planes: [Float], count: Int), arch: NetworkArchitecture) -> (planes: [Float], count: Int) {
        let size = arch.inputPlanes * 64
        let order = (0..<boards.count).map { ($0 + 1) % boards.count }
        return (order.flatMap { boards.planes[($0 * size)..<(($0 + 1) * size)] }, boards.count)
    }

    private func inject(_ network: ChessNetwork, boards: (planes: [Float], count: Int), patchedSites: Set<AblationSiteID>,
                        donors: [AblationSiteID: [Float]]) async throws -> ChessNetwork.InjectionPassResult {
        var keeps: [AblationSiteID: [Float]] = [:]
        var fills: [AblationSiteID: ChessNetwork.ResidentInjectionFill] = [:]
        for site in network.ablationSites {
            let values = try XCTUnwrap(donors[site.id])
            fills[site.id] = try network.makeResidentInjectionFill(site: site.id, values: values, count: boards.count)
            if patchedSites.contains(site.id) { keeps[site.id] = [Float](repeating: 0, count: site.keepElementCount) }
        }
        let result = try await network.evaluateInjectionPass(boards: boards.planes, count: boards.count, keeps: keeps, fills: fills)
        // The shared difference helper's running max passes over a NaN.
        XCTAssertTrue(result.policy.allSatisfy(\.isFinite) && result.valueProbs.allSatisfy(\.isFinite))
        return result
    }

    /// Protects: a full patch from donor Q into recipient P at block k makes
    /// P's pass compute Q's outputs (the positive control), and a patch with
    /// P's own activations leaves P intact.
    /// Fails if: the injection's fill is ignored (the patched outputs would be
    /// P's), the fill is read for the wrong positions (another donor's), or
    /// the select keeps the wrong side.
    func testAFullPatchReproducesTheDonorAndASelfPatchIsIntact() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let recipients = try Fixtures.boards(arch)
        let donorsBoards = permuted(recipients, arch: arch)
        let production = try await Fixtures.production(arch, weights: weights, boards: recipients)
        let donorProduction = try await Fixtures.production(arch, weights: weights, boards: donorsBoards)
        XCTAssertGreaterThan(Fixtures.maxAbsDifference(production.policy, donorProduction.policy), 1e-3,
                             "the donors must differ from the recipients for the test to mean anything")
        for block in 0..<arch.numBlocks {
            let site = AblationSiteID.blockState(block: block)
            let network = try await Fixtures.network(arch, weights: weights, sites: [site.description], intervention: .inject)
            let donors = try await activations(arch, weights: weights, sites: [site], boards: donorsBoards)
            let patched = try await inject(network, boards: recipients, patchedSites: [site], donors: donors)
            XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(patched.policy, donorProduction.policy), 1e-4, "block \(block)")
            XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(patched.valueProbs, donorProduction.probs), 1e-5, "block \(block)")
            let own = try await activations(arch, weights: weights, sites: [site], boards: recipients)
            let selfPatched = try await inject(network, boards: recipients, patchedSites: [site], donors: own)
            XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(selfPatched.policy, production.policy), 1e-5, "block \(block)")
        }
    }

    /// Protects: on a bf16 network, a self-patch with the injection
    /// network's own site values (`PatchingCLI.ownActivations`, the donors'
    /// source) reproduces the intact pass bit for bit, at every block.
    /// Fails if: donors are read from another graph (a separate readback
    /// network's bf16 tensor differs in the last bits: 455 of 90,378 puzzles
    /// moved on R-mxrv's pilot), or the pass reading the values compiles a
    /// different graph than the patch.
    func testABF16SelfPatchWithTheNetworksOwnValuesIsExact() throws {
        try Fixtures.requireMetal()
        let arch = try Fixtures.architecture.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        let (weights, _) = try runBlocking { try await Fixtures.seededWeights(arch) }
        let boards = try Fixtures.boards(arch)
        let size = arch.inputPlanes * 64
        let rows = (0..<boards.count).map { Array(boards.planes[($0 * size)..<(($0 + 1) * size)]) }
        for block in 0..<arch.numBlocks {
            let site = AblationSiteID.blockState(block: block)
            let network = try runBlocking {
                try await Fixtures.network(arch, weights: weights, sites: [site.description], intervention: .inject)
            }
            let own = try PatchingCLI.ownActivations(network, boards: rows, chunk: boards.count)
            let siteRecord = try XCTUnwrap(network.ablationSites.first)
            let fill = try network.makeResidentInjectionFill(site: site, values: try XCTUnwrap(own[site]), count: boards.count)
            let intact = try PatchingCLI.inject(network, boards: boards.planes, count: boards.count, keeps: [:], fills: [site: fill])
            let patched = try PatchingCLI.inject(network, boards: boards.planes, count: boards.count,
                                                 keeps: [site: [Float](repeating: 0, count: siteRecord.keepElementCount)],
                                                 fills: [site: fill])
            XCTAssertTrue(patched.policy.allSatisfy(\.isFinite) && patched.valueProbs.allSatisfy(\.isFinite))
            XCTAssertEqual(patched.policy.map(\.bitPattern), intact.policy.map(\.bitPattern), "block \(block)")
            XCTAssertEqual(patched.valueProbs.map(\.bitPattern), intact.valueProbs.map(\.bitPattern), "block \(block)")
            // The fill is read: other positions' values (rows rotated) change the outputs.
            let values = try XCTUnwrap(own[site])
            let perPosition = siteRecord.fillElementCount
            let rotated = Array(values[perPosition...] + values[..<perPosition])
            let other = try network.makeResidentInjectionFill(site: site, values: rotated, count: boards.count)
            let moved = try PatchingCLI.inject(network, boards: boards.planes, count: boards.count,
                                               keeps: [site: [Float](repeating: 0, count: siteRecord.keepElementCount)],
                                               fills: [site: other])
            XCTAssertGreaterThan(PatchingCLI.maxAbsDifference(moved.policy, intact.policy), 1e-3, "block \(block)")
        }
    }

    /// Protects: an injection of zeros everywhere on one channel equals the
    /// zero ablation of that channel (both are the same select).
    /// Fails if: the injection keep is per position instead of per unit and
    /// square, or the fill feeds land on another channel.
    func testAZeroInjectionEqualsZeroAblation() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let site = AblationSiteID.blockState(block: 0)
        let channel = 5
        let injection = try await Fixtures.network(arch, weights: weights, sites: [site.description], intervention: .inject)
        let select = try await Fixtures.network(arch, weights: weights, sites: [site.description], intervention: .channelSelect)
        let siteRecord = try XCTUnwrap(injection.ablationSites.first)
        var keep = [Float](repeating: 1, count: siteRecord.keepElementCount)
        for square in 0..<64 { keep[channel * 64 + square] = 0 }
        let zeros = try injection.makeResidentInjectionFill(
            site: site, values: [Float](repeating: 0, count: boards.count * siteRecord.fillElementCount), count: boards.count)
        let injected = try await injection.evaluateInjectionPass(boards: boards.planes, count: boards.count,
                                                                 keeps: [site: keep], fills: [site: zeros])
        XCTAssertTrue(injected.policy.allSatisfy(\.isFinite) && injected.valueProbs.allSatisfy(\.isFinite))
        let selectSite = try XCTUnwrap(select.ablationSites.first)
        var selectKeep = [Float](repeating: 1, count: selectSite.keepElementCount)
        selectKeep[channel] = 0
        let ablated = try await Fixtures.pass(select, boards, [site: .init(
            keep: selectKeep, fill: [Float](repeating: 0, count: selectSite.fillElementCount))])
        let intact = try await Fixtures.pass(select, boards, [:])
        XCTAssertGreaterThan(Fixtures.maxAbsDifference(ablated.policy, intact.policy), 1e-4, "the channel must matter")
        XCTAssertEqual(Fixtures.maxAbsDifference(injected.policy, ablated.policy), 0)
        XCTAssertEqual(Fixtures.maxAbsDifference(injected.valueProbs, ablated.valueProbs), 0)
    }

    /// Protects: on a model whose stem feeds the heads through the routed
    /// feature skip, a full patch is the block's state and the
    /// `.featureSkip` site together (F4b "every downstream input path").
    /// Fails if: the state alone counted as a full patch (it reproduces
    /// nothing of the donor's skip), or the feature skip took no injection.
    func testAFeatureSkipModelNeedsTheSkipPatchedToReproduceTheDonor() async throws {
        try Fixtures.requireMetal()
        var arch = Fixtures.architecture
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .compressConvBNReLU
        arch.featureSkipToPolicyHead = true
        arch.featureSkipToValueHead = true
        try arch.setActivation(.relu, at: .featureSkip)
        try arch.validate()
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let recipients = try Fixtures.boards(arch)
        let donorBoards = permuted(recipients, arch: arch)
        let donorProduction = try await Fixtures.production(arch, weights: weights, boards: donorBoards)
        let sites = ActivationPatching.patchSites(block: 1, architecture: arch)
        XCTAssertEqual(sites, [.blockState(block: 1), .featureSkip])
        let network = try await Fixtures.network(arch, weights: weights, sites: Set(sites.map(\.description)), intervention: .inject)
        let donors = try await activations(arch, weights: weights, sites: sites, boards: donorBoards)
        let stateOnly = try await inject(network, boards: recipients, patchedSites: [.blockState(block: 1)], donors: donors)
        XCTAssertGreaterThan(Fixtures.maxAbsDifference(stateOnly.policy, donorProduction.policy), 1e-3)
        let both = try await inject(network, boards: recipients, patchedSites: Set(sites), donors: donors)
        XCTAssertLessThanOrEqual(Fixtures.maxAbsDifference(both.policy, donorProduction.policy), 1e-4)
        XCTAssertEqual(ActivationPatching.completeness(afterBlock: 1, architecture: arch), "full")
    }

    /// Protects: a patch on a model with an Engram branch after a later block
    /// (or the final-block feature skip) is labelled partial and names what
    /// still reads the recipient.
    /// Fails if: a later Engram branch is ignored (labelled "full").
    func testAPatchBeforeALaterEngramBranchIsLabelledPartial() throws {
        var arch = Fixtures.architecture
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "late", insertion: .afterBlock(index: 1), gate: .keyValueDot, seed: 9),
        ])
        try arch.validate()
        let label = ActivationPatching.completeness(afterBlock: 0, architecture: arch)
        XCTAssertTrue(label.hasPrefix("partial patch: "), label)
        XCTAssertTrue(label.contains("late"), label)
        XCTAssertEqual(ActivationPatching.completeness(afterBlock: 1, architecture: arch), "full")
    }

    /// Protects: an injection network names its target sites (per-position
    /// fills on every site would size a batch feed for sites never patched),
    /// and a propagation tap is never combined with an injection.
    /// Fails if: either network is built.
    func testInjectionNetworksNameTheirSitesAndTakeNoPropagationTaps() throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        XCTAssertThrowsError(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                              ablationSites: true, ablationIntervention: .inject))
        XCTAssertThrowsError(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                              ablationSites: true, ablationSiteFilter: ["stem"], ablationIntervention: .inject,
                                              ablationPropagationTaps: ["tower"]))
    }
}
