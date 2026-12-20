import Foundation
import XCTest
@testable import DrewsChessMachine

/// The materialized-copy reading of `block<i>.branch`
/// (`AblationBranchReadback.materializedCopy`, `AblationSiteRecorder`,
/// `ChessNetwork.residualBlock`) on the F4a fixture tower (fp32,
/// pre-activation, no SE or ReZero). Uses MPSGraph and the GPU.
final class AblationBranchCopyReadbackTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    private func readback(_ arch: NetworkArchitecture, weights: [[Float]], site: String,
                          reading: AblationBranchReadback) async throws -> ChessNetwork {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSiteFilter: [site], ablationReadback: true, ablationBranchReadback: reading)
        try await network.loadWeights(weights)
        return network
    }

    /// Protects: the copy reads conv2's output — the values the direct
    /// reading returns — and the network's outputs stay production's (the
    /// production branch keeps the merge as its only consumer).
    /// Fails if: the copy is built from the wrong tensor (the block input,
    /// the pre-activation, a later block's conv2), with other weights, or the
    /// copy is wired into the merge instead of beside it.
    func testCopyReadsTheBranchAndLeavesProductionAlone() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let boards = try Fixtures.boards(arch)
        let site = AblationSiteID.blockBranch(block: 1)
        let direct = try await readback(arch, weights: weights, site: site.description, reading: .direct)
            .evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let copy = try await readback(arch, weights: weights, site: site.description, reading: .materializedCopy)
            .evaluateReadbackPass(boards: boards.planes, count: boards.count)
        let directValues = try XCTUnwrap(direct.sites[site])
        let copyValues = try XCTUnwrap(copy.sites[site])
        XCTAssertEqual(copyValues.count, directValues.count)
        XCTAssertGreaterThan(directValues.map { abs($0) }.max() ?? 0, 0, "the branch is not all zeros")
        for (a, b) in zip(copyValues, directValues) {
            XCTAssertEqual(a, b, accuracy: 1e-5 * max(1, abs(b)))
        }
        let production = try await Fixtures.production(arch, weights: weights, boards: boards)
        XCTAssertEqual(copy.policy, production.policy)
        XCTAssertEqual(copy.valueProbs, production.probs, "the value head is production's too")
        // That `.materializedCopy` is honoured, not ignored in favour of the
        // direct reading (which would also pass the checks above), is pinned
        // by `testCopyIsRefusedWhereTheBranchIsNotConv2Alone`: only the copy
        // path refuses a ReZero block.
    }

    /// Protects: a block whose branch is not conv2 alone (ReZero here) is
    /// refused rather than read from a copy that would miss the scale, and a
    /// copy outside a readback network is refused.
    /// Fails if: the copy silently reads the unscaled convolution, or the
    /// option is accepted on a production or masking network.
    func testCopyIsRefusedWhereTheBranchIsNotConv2Alone() throws {
        try Fixtures.requireMetal()
        let rezero = NetworkArchitecture(
            inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .relu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: true, rezeroAlphaInit: 1,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .none, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
            computeDataType: .float32)
        XCTAssertThrowsError(try ChessNetwork(arch: rezero, bnMode: .inference, initialization: .overwrittenByLoad,
                                              ablationSiteFilter: ["block0.branch"], ablationReadback: true,
                                              ablationBranchReadback: .materializedCopy))
        XCTAssertThrowsError(try ChessNetwork(arch: Fixtures.architecture, bnMode: .inference,
                                              initialization: .overwrittenByLoad,
                                              ablationBranchReadback: .materializedCopy))
        // A copy network that reads no branch builds normally.
        XCTAssertNoThrow(try ChessNetwork(arch: rezero, bnMode: .inference, initialization: .overwrittenByLoad,
                                          ablationSiteFilter: ["block0.state"], ablationReadback: true,
                                          ablationBranchReadback: .materializedCopy))
    }
}
