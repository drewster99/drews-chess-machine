import Metal
import XCTest
@testable import DrewsChessMachine

/// The ablation map's unit selection grammar (`AblationMapCLI.selectUnits`),
/// on a hand-made list and on the units a real network's sites offer
/// (`AblationMapCLI.allUnits(of:)`), and the option parser's unit list.
final class AblationUnitSelectionTests: XCTestCase {

    /// A small unit list: 2 input planes, 2 stem channels, block 0's branch
    /// (whole + 4 channels) and mid (4 channels), 2 value fc1 units.
    private static let all: [AblationMapCLI.Unit] = {
        var units: [AblationMapCLI.Unit] = []
        func add(_ site: AblationSiteID, _ count: Int, whole: Bool = false) {
            if whole {
                units.append(.init(name: site.description, site: site, index: nil, members: nil, meanRefusal: site.meanRefusal))
            }
            for i in 0..<count {
                units.append(.init(name: "\(site).\(site.unitPrefix)\(String(format: "%03d", i))", site: site, index: i,
                                   members: nil, meanRefusal: site.meanRefusal))
            }
        }
        add(.inputPlanes, 2)
        add(.stem, 2)
        add(.blockMid(block: 0), 4)
        add(.blockBranch(block: 0), 4, whole: true)
        add(.valueFC1, 2)
        return units.sorted { $0.site < $1.site }
    }()

    private func names(_ items: [String]) throws -> [String] {
        try AblationMapCLI.selectUnits(items, from: Self.all).map(\.name)
    }

    func testExactNamesWholeSitesAndWildcards() throws {
        XCTAssertEqual(try names(["block0.branch.ch002"]), ["block0.branch.ch002"])
        XCTAssertEqual(try names(["block0.branch"]), ["block0.branch"])
        XCTAssertEqual(try names(["block0.mid.*"]),
                       ["block0.mid.ch000", "block0.mid.ch001", "block0.mid.ch002", "block0.mid.ch003"])
    }

    func testRangesAreInclusiveAndRefusedOutsideTheSite() throws {
        XCTAssertEqual(try names(["block0.branch.ch001-002"]), ["block0.branch.ch001", "block0.branch.ch002"])
        XCTAssertThrowsError(try names(["block0.branch.ch002-009"]))
        XCTAssertThrowsError(try names(["block0.branch.ch003-001"]))
    }

    func testLevelKeywords() throws {
        XCTAssertEqual(try names(["inputs"]), ["input.plane000", "input.plane001"])
        XCTAssertEqual(try names(["stem"]), ["stem.ch000", "stem.ch001"])
        XCTAssertEqual(try names(["heads"]), ["value.fc1.u000", "value.fc1.u001"])
        XCTAssertEqual(try names(["blocks"]).count, 9, "4 mid + whole branch + 4 branch channels")
        XCTAssertEqual(try names(["channels"]).count, 10, "stem 2 + mid 4 + branch 4; not planes, not fc units")
    }

    func testRemovalsApplyLeftToRightAndAStartingRemovalStartsFromEverything() throws {
        XCTAssertEqual(try names(["block0.mid.*", "-block0.mid.ch001-002"]), ["block0.mid.ch000", "block0.mid.ch003"])
        XCTAssertEqual(try names(["-blocks", "-inputs"]), ["stem.ch000", "stem.ch001", "value.fc1.u000", "value.fc1.u001"])
        XCTAssertEqual(try names(["stem", "stem.ch000"]), ["stem.ch000", "stem.ch001"], "duplicates collapse")
    }

    func testAnEmptyResultOrAnUnknownItemIsRefused() {
        XCTAssertThrowsError(try names(["stem", "-stem"]))
        XCTAssertThrowsError(try names(["block7.branch"]))
        XCTAssertThrowsError(try names([]))
    }

    // MARK: - The option parser

    private func parse(_ extra: [String]) throws -> AblationMapCLI.Options {
        try AblationMapCLI.parseOptions(["--ablation-map", "m.safetensors", "--ablation-out", "out"] + extra)
    }

    /// An empty item (`stem,,heads,`) is refused, not dropped.
    func testAnEmptyUnitItemIsRefused() {
        XCTAssertThrowsError(try parse(["--ablation-units", "stem,,heads"]))
        XCTAssertThrowsError(try parse(["--ablation-units", "stem,heads,"]))
        XCTAssertThrowsError(try parse(["--ablation-units", ",stem"]))
        XCTAssertEqual(try parse(["--ablation-units", "stem, heads"]).units, ["stem", "heads"])
    }

    /// A summary rebuild takes the run's own selection and methods: nothing
    /// that would change them is accepted with it.
    func testASummaryRebuildTakesNoSelectionOrMethod() throws {
        XCTAssertNoThrow(try parse(["--resume", "--ablation-summaries-only"]))
        XCTAssertThrowsError(try parse(["--resume", "--ablation-summaries-only", "--ablation-units", "stem"]))
        XCTAssertThrowsError(try parse(["--resume", "--ablation-summaries-only", "--ablation-method", "both"]))
        XCTAssertThrowsError(try parse(["--ablation-summaries-only"]), "requires --resume")
    }

    // MARK: - Units of a real network

    /// A small fp32 pre-activation tower with SE, a compress feature skip
    /// routed to both heads, an ungated Engram branch after the stem, a
    /// gated one after block 0, and a 1,000-unit value fc1 (four-digit names).
    static func catalogArchitecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture(
            inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .relu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .attenuateOnly, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 1000,
            computeDataType: .float32)
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .compressConvBNReLU
        arch.featureSkipToPolicyHead = true
        arch.featureSkipToValueHead = true
        try arch.setActivation(.relu, at: .featureSkip)
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram0", insertion: .afterStem, gate: .none, seed: 3),
            AblationSitesTests.engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        return arch
    }

    /// Whole sites, groups, padding and per-unit method rules as the
    /// network's registry gives them, and the grammar over them.
    func testTheUnitsOfARealNetwork() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        let network = try ChessNetwork(arch: try Self.catalogArchitecture(), bnMode: .inference,
                                       initialization: .overwrittenByLoad, ablationSites: true)
        let all = AblationMapCLI.allUnits(of: network.ablationSites)
        let byName = Dictionary(uniqueKeysWithValues: all.map { ($0.name, $0) })
        func unit(_ name: String) throws -> AblationMapCLI.Unit { try XCTUnwrap(byName[name], "no unit \(name)") }

        // SE: the whole module (zero only, bypassed) and its fc1 units; no
        // per-unit form of the whole module.
        XCTAssertNotNil(try unit("block0.se").meanRefusal)
        XCTAssertNil(byName["block0.se.all000"])
        XCTAssertNil(try unit("block0.se.fc1.u003").meanRefusal)
        XCTAssertNil(byName["block0.se.fc1.u004"], "16 / 4 SE hidden units")
        // Feature skip: the whole routed edge and its channels.
        XCTAssertNil(try unit("feature_skip").index)
        XCTAssertEqual(try unit("feature_skip.ch015").index, 15)
        // Engram: the gated branch's whole unit is zero only (its mean would
        // be gate · mean(value)); the ungated one's whole mean is the
        // contribution's mean; channels keep mean ablation.
        XCTAssertNotNil(try unit("engram.engram1").meanRefusal)
        XCTAssertEqual(try unit("engram.engram1").methods([.zero, .mean]), [.zero])
        XCTAssertNil(try unit("engram.engram0").meanRefusal)
        XCTAssertNil(try unit("engram.engram1.ch000").meanRefusal)
        XCTAssertNil(byName["engram.engram0.gate"], "an ungated branch has no gate site")
        XCTAssertNil(try unit("engram.engram1.gate").meanRefusal)
        XCTAssertNil(byName["engram.engram1.gate.g000"])
        XCTAssertEqual(try unit("engram.engram1.rows.head0").members, 0..<8)
        XCTAssertEqual(try unit("engram.engram1.rows.head1").members, 8..<16)
        XCTAssertEqual(try unit("engram.engram1.rows.set.patch3x3_square").members, 0..<16)
        XCTAssertNotNil(try unit("engram.engram1.rows.e015").meanRefusal)
        // Names pad to the site's width.
        XCTAssertEqual(try unit("value.fc1.u0000").index, 0)
        XCTAssertEqual(try unit("value.fc1.u0999").index, 999)
        XCTAssertNil(byName["value.fc1.u000"])

        let names = { (items: [String]) in try AblationMapCLI.selectUnits(items, from: all).map(\.name) }
        let engram = try names(["engram"])
        XCTAssertFalse(engram.isEmpty)
        XCTAssertTrue(engram.allSatisfy { $0.hasPrefix("engram.") })
        XCTAssertEqual(Set(engram), Set(all.filter { $0.name.hasPrefix("engram.") }.map(\.name)))
        XCTAssertEqual(try names(["value.fc1.u0998-999"]), ["value.fc1.u0998", "value.fc1.u0999"])
        XCTAssertTrue(try names(["blocks"]).contains("block1.se"))
        XCTAssertFalse(try names(["heads"]).contains { $0.hasPrefix("feature_skip") })
        // Run order is the build order of the sites.
        let siteOrder = all.map(\.site).reduce(into: [AblationSiteID]()) { if $0.last != $1 { $0.append($1) } }
        XCTAssertEqual(siteOrder, siteOrder.sorted())
    }
}
