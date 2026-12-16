import Metal
import os
import XCTest
@testable import DrewsChessMachine

/// What the F4a intervention tests share: a small fp32 pre-activation tower
/// (so the oracles are exact), seeded weights by tensor name, a few encoded
/// positions, and production / instrumented networks over them.
enum AblationInterventionFixtures {
    static func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    static let architecture = NetworkArchitecture(
        inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
        activationFunction: .relu, blockActivationStyle: .pre,
        blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
        blockConv1KernelSize: 3, blockConv2KernelSize: 3,
        blockSeStyle: .none, blockSeReductionRatio: 4,
        policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
        valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
        computeDataType: .float32
    )

    /// A few distinct positions, encoded.
    static func boards(_ arch: NetworkArchitecture) throws -> (planes: [Float], count: Int) {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var planes: [Float] = []
        var count = 0
        for _ in 0..<6 {
            planes += BoardEncoder.encode(engine.state, encoding: arch.inputEncoding)
            count += 1
            let legal = MoveGenerator.legalMoves(for: engine.state)
            guard let move = legal.last else { break }
            _ = try engine.applyMoveAndAdvance(move)
        }
        return (planes, count)
    }

    /// Seeded weights, with the index of each plan tensor by name.
    static func seededWeights(_ arch: NetworkArchitecture) async throws -> (weights: [[Float]], index: [String: Int]) {
        let seeded = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 51))
        let weights = try await seeded.exportWeights()
        let plan = arch.weightTensorPlan()
        return (weights, Dictionary(uniqueKeysWithValues: plan.enumerated().map { ($1.name, $0) }))
    }

    /// An instrumented network (`sites`, `intervention`) holding `weights`.
    static func network(_ arch: NetworkArchitecture, weights: [[Float]], sites: Set<String>,
                        intervention: AblationIntervention) async throws -> ChessNetwork {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true, ablationSiteFilter: sites, ablationIntervention: intervention)
        try await network.loadWeights(weights)
        return network
    }

    /// Production inference's policy and value probabilities.
    static func production(_ arch: NetworkArchitecture, weights: [[Float]], boards: (planes: [Float], count: Int))
        async throws -> (policy: [Float], probs: [Float]) {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad)
        try await network.loadWeights(weights)
        let box = OSAllocatedUnfairLock<([Float], [Float])>(initialState: ([], []))
        try await network.evaluateBatched(batchBoards: boards.planes, count: boards.count) { policy, _, probs in
            let copied = (Array(policy), Array(probs))
            box.withLock { $0 = copied }
        }
        return box.withLock { (policy: $0.0, probs: $0.1) }
    }

    static func pass(_ network: ChessNetwork, _ boards: (planes: [Float], count: Int),
                     _ feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed]) async throws -> ChessNetwork.AblationPassResult {
        try await network.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: feeds, readback: .outputs)
    }

    /// The largest |a − b|, NaN when any difference is NaN (the production
    /// helper, `PatchingCLI.maxAbsDifference`): `Swift.max(0, .nan)` is 0, so
    /// a fold through `max` would pass a network whose outputs are NaN.
    static func maxAbsDifference(_ a: [Float], _ b: [Float]) -> Float {
        precondition(!a.isEmpty)
        return PatchingCLI.maxAbsDifference(a, b)
    }

    /// `max(current, next)` that keeps a NaN on either side instead of
    /// dropping it, for tests folding their own largest error.
    static func largest<T: FloatingPoint>(_ current: T, _ next: T) -> T {
        current.isNaN || next.isNaN ? .nan : max(current, next)
    }
}
