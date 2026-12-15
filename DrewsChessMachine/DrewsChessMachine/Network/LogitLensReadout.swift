import Foundation

/// A4's lens (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "A3 / A4 /
/// A8"): an inference network whose heads read block `block`'s state in place
/// of the last block's, so the production tail runs once on it.
///
/// **Where the tail starts.** The `.tower` site is recorded after the
/// tower-end BN and its activation, so a lens fed `.tower`'s values would run
/// them twice. The lens replaces the tensor the tower-end BN reads — the last
/// block's state (`block<n−1>.state`, after any Engram branch at that block) —
/// and everything after it is production's own graph, built by the same
/// builder calls: tower-end BN and activation (when the architecture has
/// them), the feature-skip fusion (which still reads the stem's output), the
/// policy and value heads. The blocks after `block` are still built (their
/// weights load as in production) but nothing reads them.
///
/// - **Raw lens** (`map == nil`): L = block `block`'s state; refused where the
///   block's width differs from the last block's.
/// - **Tuned lens**: L = W · state + b, a 1×1 map (block width → last width)
///   plus a bias, computed in fp32 and cast back to the compute dtype; W and b
///   come from a ridge fit (`LogitLensCLI`) predicting the last block's state
///   from block `block`'s on F3's train fold.
struct LogitLensReadout: Sendable, Equatable {
    struct Map: Sendable, Equatable {
        /// `outputs × inputs`, row-major (a 1×1 convolution's `[out, in]`).
        let weight: [Float]
        let bias: [Float]
        let inputs: Int
        let outputs: Int
    }

    let block: Int
    let map: Map?

    /// The site the tuned lens is fitted to predict: the last block's state,
    /// the tensor the tower-end BN reads (never `.tower`, which is after it).
    static func targetSite(for arch: NetworkArchitecture) -> AblationSiteID {
        .blockState(block: arch.expandedBlocks.count - 1)
    }

    /// Why `arch` cannot read this lens, or nil.
    func refusal(for arch: NetworkArchitecture) -> String? {
        let blocks = arch.expandedBlocks
        guard let last = blocks.last else { return "the architecture has no residual block" }
        guard blocks.indices.contains(block) else {
            return "block \(block) is outside the tower's \(blocks.count) blocks"
        }
        let width = blocks[block].channels
        guard let map else {
            return width == last.channels ? nil
                : "the raw lens needs block \(block)'s width (\(width)) to equal the last block's (\(last.channels)); "
                    + "use the tuned lens"
        }
        guard map.inputs == width, map.outputs == last.channels, map.weight.count == map.inputs * map.outputs,
              map.bias.count == map.outputs, map.weight.allSatisfy(\.isFinite), map.bias.allSatisfy(\.isFinite) else {
            return "the tuned lens of block \(block) needs a finite \(last.channels)×\(width) map and \(last.channels) biases"
        }
        return nil
    }
}
