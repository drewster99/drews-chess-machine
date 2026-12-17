import MetalPerformanceShadersGraph

/// Collects named intermediate tensors while a `ChessNetwork` graph is being
/// built, for the numerics audit (`NumericsAudit`). Only audit networks create
/// one; production networks pass nil to every builder, so recording costs
/// nothing and adds no graph nodes there.
///
/// `record` only remembers a tensor the builder made for the forward pass
/// itself; a tap never builds an op of its own. That is what keeps the audit's
/// cost inside the audit run (owner requirement): training, inference,
/// self-play, arena, UCI and the bot build exactly the graph they would without
/// taps, and an audit network's forward graph is the same graph plus its fp32
/// readback casts. `AnalysisTapCoverageTests` checks every architecture
/// feature has its taps and that recording adds no forward op.
///
/// Used only on the thread building the graph, during `ChessNetwork.init`,
/// and then read once; it is never shared.
final class AnalysisTapRecorder {
    private(set) var taps: [(name: String, tensor: MPSGraphTensor)] = []
    /// Names recorded more than once, in order (an Engram branch's taps can
    /// take another site's name); `ChessNetwork` refuses the build.
    private(set) var duplicateNames: [String] = []
    private var names: Set<String> = []

    func record(_ name: String, _ tensor: MPSGraphTensor) {
        if !names.insert(name).inserted { duplicateNames.append(name) }
        taps.append((name: name, tensor: tensor))
    }
}
