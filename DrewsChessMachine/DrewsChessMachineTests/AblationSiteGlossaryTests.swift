import Metal
import XCTest
@testable import DrewsChessMachine

/// The site glossary (`AblationSiteGlossary`, plan R5) and the sites' dataflow
/// (`AblationSiteDataflow`, used by R8 and F4b), each checked against what
/// `ChessNetwork` actually builds: the glossary's sites, shapes and unit counts
/// against the recorded sites, and "downstream" against which intact site
/// tensors change when a site is removed.
final class AblationSiteGlossaryTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// A small fp32 pre-activation tower, two blocks, no SE, W/D/L value
    /// head, intermediate policy head.
    private static func plain(valueHead: ValueHeadStyle = .wdlSoftmax) -> NetworkArchitecture {
        NetworkArchitecture(
            inputEncoding: .basic25, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .silu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .none, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: valueHead, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
            computeDataType: .float32)
    }

    /// `plain` with a compress-node feature skip into both heads.
    private static func featureSkip() throws -> NetworkArchitecture {
        var arch = plain()
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .compressConvBNReLU
        arch.featureSkipToPolicyHead = true
        arch.featureSkipToValueHead = true
        try arch.setActivation(.relu, at: .featureSkip)
        try arch.validate()
        return arch
    }

    /// `plain` with an ungated Engram branch after the stem and a gated one
    /// after block 0.
    private static func engram() throws -> NetworkArchitecture {
        var arch = plain()
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram0", insertion: .afterStem, gate: .none, seed: 3),
            AblationSitesTests.engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        return arch
    }

    /// Every fixture the plan names: SE with a width staircase (post
    /// activation, a skip projection), Engram, feature skip, scalar value
    /// head, and the plain tower.
    private static func fixtures() throws -> [(name: String, arch: NetworkArchitecture)] {
        [("plain", plain()), ("se-staircase", InitNeutralOptionsTests.architecture()), ("engram", try engram()),
         ("feature-skip", try featureSkip()), ("scalar-head", plain(valueHead: .scalarTanh))]
    }

    // MARK: - Glossary

    /// Protects: every site a network records has a glossary entry, and the
    /// entry's shape and unit count (worked out from the architecture, not
    /// read from the network) are the built site's.
    /// Fails if: the glossary misses a site kind (an SE module, a skip
    /// projection, an Engram gate), lists one the builder does not record,
    /// or sizes one wrongly (a pre-activation site at the block's output
    /// width instead of its input width).
    func testEveryBuiltSiteHasAnEntryWithItsShape() throws {
        try requireMetal()
        for (name, arch) in try Self.fixtures() {
            let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 1),
                                           ablationSites: true)
            let built = network.ablationSites
            XCTAssertEqual(AblationSiteGlossary.sites(of: arch), built.map(\.id), name)
            let entries = try AblationSiteGlossary.entries(for: built.map(\.id), architecture: arch)
            for (entry, site) in zip(entries, built) {
                XCTAssertEqual(entry.site, site.id, name)
                XCTAssertEqual(entry.unitCount, site.unitCount, "\(name) \(site.id)")
                XCTAssertEqual(entry.shape.count, site.layout == .channels ? 3 : 1, "\(name) \(site.id)")
                XCTAssertFalse(entry.placement.isEmpty, "\(name) \(site.id)")
            }
        }
    }

    /// Protects: the glossary refuses sites the architecture cannot hold, like the builder: a pre-activation site on
    /// a post-activation block, a gate on an ungated Engram branch.
    /// Fails if: either gets a made-up entry instead of `siteNotInArchitecture`.
    func testSitesTheArchitectureLacksHaveNoEntry() throws {
        let postActivation = InitNeutralOptionsTests.architecture()
        XCTAssertTrue(postActivation.expandedBlocks.allSatisfy { $0.activationStyle == .post }, "the fixture's blocks are post")
        XCTAssertThrowsError(try AblationSiteGlossary.entries(for: [.blockPreactivation(block: 0)], architecture: postActivation))
        let engram = try Self.engram()
        XCTAssertThrowsError(try AblationSiteGlossary.entries(for: [.engramGate(branch: "engram0", position: -1)],
                                                              architecture: engram))
        XCTAssertNoThrow(try AblationSiteGlossary.entries(for: [.engramGate(branch: "engram1", position: 0)],
                                                          architecture: engram))
        XCTAssertNoThrow(try AblationSiteGlossary.entries(for: [.blockPreactivation(block: 0)], architecture: Self.plain()))
    }

    /// Protects: a block site's section is the group part holding its
    /// block, and a skip projection's is its projection marker
    /// (`ArchitectureDescription.Section.blocks`).
    /// Fails if: sections are matched by position in the list or by title,
    /// so a second group's block lands in the first group's box.
    func testBlockSitesNameTheirGroupSection() throws {
        let arch = InitNeutralOptionsTests.architecture()
        let entries = try AblationSiteGlossary.entries(
            for: [.blockMid(block: 0), .blockMid(block: 2), .blockSkipProjection(block: 1), .valueFC1], architecture: arch)
        XCTAssertEqual(entries.map(\.sectionID), ["group0.part0", "group1.part0", "projection1.part0", "value"])
        XCTAssertTrue(entries[1].placement.contains("group 1, block 2 of 2"), entries[1].placement)
        XCTAssertThrowsError(try AblationSiteGlossary.entries(for: [.blockSkipProjection(block: 0)], architecture: arch))
        XCTAssertThrowsError(try AblationSiteGlossary.entries(for: [.blockMid(block: 3)], architecture: arch))
    }

    // MARK: - Dataflow

    /// A few distinct positions, encoded.
    private static func boards(_ arch: NetworkArchitecture) throws -> (planes: [Float], count: Int) {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var planes: [Float] = []
        var count = 0
        for _ in 0..<6 {
            planes += BoardEncoder.encode(engine.state, history: engine.recentStates, encoding: arch.inputEncoding)
            count += 1
            guard let move = MoveGenerator.legalMoves(for: engine.state).last else { break }
            _ = try engine.applyMoveAndAdvance(move)
        }
        return (planes, count)
    }

    /// Protects: `downstreamSites(of:)` is the built graph's dataflow.
    /// Removing every unit of a site changes the intact tensor of exactly the
    /// sites it names (a whole-SE site's recorded sum is a constant and is
    /// not observed).
    /// Fails if: downstream is read as "later in the site list" (the policy
    /// head would follow the value head, a skip projection its block's mid,
    /// the Engram value its gate), or the walk misses an edge (the feature
    /// skip into the heads, the trunk into a gate).
    func testDownstreamSitesAreExactlyTheSitesARemovalChanges() async throws {
        try requireMetal()
        for (name, arch) in [("se-staircase", InitNeutralOptionsTests.architecture()), ("engram", try Self.engram()),
                             ("feature-skip", try Self.featureSkip())] {
            let seeded = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 7))
            let weights = try await seeded.exportWeights()
            let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                           ablationSites: true)
            try await network.loadWeights(weights)
            let boards = try Self.boards(arch)
            let intact = try await network.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:],
                                                                readback: .siteSums).siteSums
            let ids = network.ablationSites.map(\.id)
            func observed(_ id: AblationSiteID) -> Bool {
                if case .blockSE = id { return false }
                return true
            }
            for site in network.ablationSites {
                let removed = try await network.evaluateAblationPass(
                    boards: boards.planes, count: boards.count,
                    feeds: [site.id: .init(keep: [Float](repeating: 0, count: site.keepElementCount),
                                           fill: [Float](repeating: 0, count: site.fillElementCount))],
                    readback: .siteSums).siteSums
                let changed = Set(ids.filter { id in
                    id != site.id && observed(id) && removed[id]?.map(\.bitPattern) != intact[id]?.map(\.bitPattern)
                })
                let expected = Set(AblationSiteDataflow.downstreamSites(of: site.id, among: ids, architecture: arch)
                    .filter(observed))
                XCTAssertEqual(changed, expected, "\(name): removing \(site.id)")
            }
        }
    }

    /// Protects: the two heads are parallel, and an Engram branch's rows and
    /// value read only its tables.
    /// Fails if: a head site is downstream of the other head, or the input
    /// planes reach the Engram rows (their indices are hashed on the CPU).
    func testHeadsAreParallelAndEngramRowsReadOnlyTheirTables() throws {
        let arch = try Self.engram()
        let ids = AblationSiteGlossary.sites(of: arch)
        let fromValueConv = AblationSiteDataflow.downstreamSites(of: .valueConv, among: ids, architecture: arch)
        XCTAssertEqual(fromValueConv, [.valueFC1])
        XCTAssertEqual(AblationSiteDataflow.downstreamSites(of: .policyIntermediate, among: ids, architecture: arch), [])
        XCTAssertEqual(AblationSiteDataflow.downstreamSites(of: .valueFC1, among: ids, architecture: arch), [])
        let fromInput = Set(AblationSiteDataflow.downstreamSites(of: .inputPlanes, among: ids, architecture: arch))
        XCTAssertFalse(fromInput.contains(.engramRows(branch: "engram0", position: -1)))
        XCTAssertFalse(fromInput.contains(.engramContribution(branch: "engram1", position: 0)))
        XCTAssertTrue(fromInput.contains(.engramGate(branch: "engram1", position: 0)))
        XCTAssertEqual(fromInput.count, ids.count - 1 - 4, "every site but itself and the branches' rows and values")
    }

    /// Protects: the input paths a patch of block k's stream would not
    /// reach (F4b): the feature skip into the heads and the final block,
    /// and Engram branches inserted after a later block.
    /// Fails if: a path is missed (a "full" patch that is not), or an
    /// Engram branch at or before block k is listed.
    func testDownstreamInputPathsNameTheSkipAndLaterEngramBranches() throws {
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 0, architecture: Self.plain()), [])
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 1, architecture: try Self.featureSkip()),
                       [.featureSkip(destinations: ["policy", "value"])])
        var finalBlock = Self.plain()
        finalBlock.featureSkipSource = .stemOutput
        finalBlock.featureSkipFusion = .concatDirect
        finalBlock.featureSkipToFinalBlock = true
        try finalBlock.validate()
        // The final block reads the stem directly, past the `.featureSkip`
        // site (which masks only the heads' route): its own path.
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 0, architecture: finalBlock),
                       [.finalBlockSkip])
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 1, architecture: finalBlock), [])
        var later = Self.plain()
        later.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "late", insertion: .afterBlock(index: 1), gate: .keyValueDot, seed: 9),
        ])
        try later.validate()
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 0, architecture: later),
                       [.engramBranch(name: "late", afterBlock: 1)])
        XCTAssertEqual(AblationSiteDataflow.downstreamInputPaths(afterBlock: 1, architecture: later), [])
    }
}
