import Foundation
import MetalPerformanceShadersGraph

/// Where in the forward graph an ablation mask acts
/// (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`, "Where each site
/// is"). The graph builder records each site while it builds
/// (`AblationSiteRecorder`); the unit list, the mean collector, the CLI's unit
/// listing and the run manifest read that registry, never a second derivation.
enum AblationSiteID: Hashable, Sendable, Comparable, CustomStringConvertible {
    /// A residual block's branch immediately before the merge: after SE (both
    /// styles) and the bounded ReZero scale, before the skip add. The skip
    /// path, a gated merge's activation and the output norm still run.
    case blockBranch(block: Int)
    /// A pre-activation block's bn1 + act1 output: the input of conv1 (and of
    /// a width-change skip projection, which sees the masked copy).
    case blockPreactivation(block: Int)
    /// The value head's hidden units: after fc1's bias and activation.
    case valueFC1

    /// The site's name, the prefix of its units' names (`block3.branch`).
    var description: String {
        switch self {
        case .blockBranch(let block): return "block\(block).branch"
        case .blockPreactivation(let block): return "block\(block).preact"
        case .valueFC1: return "value.fc1"
        }
    }

    /// A unit of the site is named `<site>.<unitPrefix><index>`.
    var unitPrefix: String {
        switch self {
        case .blockBranch, .blockPreactivation: return "ch"
        case .valueFC1: return "u"
        }
    }

    /// Build order: the order sites (and so units) are listed and run.
    private var order: (Int, Int) {
        switch self {
        case .blockPreactivation(let block): return (block, 0)
        case .blockBranch(let block): return (block, 1)
        case .valueFC1: return (Int.max, 0)
        }
    }

    static func < (lhs: AblationSiteID, rhs: AblationSiteID) -> Bool { lhs.order < rhs.order }
}

/// One recorded site: its tensors in the graph and its shape.
struct AblationSite: @unchecked Sendable {
    /// What one unit is.
    enum Layout: Sendable, Equatable {
        /// `[batch, units, 8, 8]`: a unit is a channel at every square.
        case channels
        /// `[batch, units]`: a unit is a hidden unit.
        case hiddenUnits
    }

    let id: AblationSiteID
    let layout: Layout
    let unitCount: Int
    /// The site tensor's dtype; masks and fills are fed in it.
    let dataType: MPSDataType
    /// `[1, units, 1, 1]` (channels) / `[1, units]` (hidden units): a unit is
    /// kept where its entry is non-zero.
    let keepPlaceholder: MPSGraphTensor
    /// `[1, units, 8, 8]` / `[1, units]`: the value a removed unit takes.
    let fillPlaceholder: MPSGraphTensor
    /// fp32 sum over the batch of the intact (pre-mask) site tensor, shaped
    /// like the fill: what the mean collector reads (`AblationRunner`).
    let batchSum: MPSGraphTensor

    /// Elements of one keep feed.
    var keepElementCount: Int { unitCount }
    /// Elements of one fill feed (and of the batch sum).
    var fillElementCount: Int {
        switch layout {
        case .channels: return unitCount * ChessNetwork.boardSize * ChessNetwork.boardSize
        case .hiddenUnits: return unitCount
        }
    }

    /// Unit `index`'s name, zero-padded to the site's width (`ch042`;
    /// `ch0042` at 1,000 units or more).
    func unitName(_ index: Int) -> String {
        let width = max(3, String(unitCount - 1).count)
        let digits = String(index)
        return "\(id).\(id.unitPrefix)\(String(repeating: "0", count: max(0, width - digits.count)))\(digits)"
    }
}

/// Collects the ablation sites while `ChessNetwork` builds. Passed to the
/// builders like `AnalysisTapRecorder`; a production network passes nil and
/// builds no site nodes, so every production graph is unchanged.
///
/// Not thread-safe: used only on the building thread, inside `ChessNetwork.init`.
final class AblationSiteRecorder {
    private(set) var sites: [AblationSite] = []

    /// Mask `x` (a `[batch, units, 8, 8]` or `[batch, units]` tensor) at site
    /// `id`: returns `select(keep ≠ 0, x, fill)`. Records the site with its
    /// placeholders and the fp32 batch sum of the intact `x`.
    func mask(_ x: MPSGraphTensor, at id: AblationSiteID, layout: AblationSite.Layout, units: Int,
              ops: ForwardGraphOps) -> MPSGraphTensor {
        precondition(!sites.contains { $0.id == id }, "ablation site \(id) recorded twice")
        let units = NSNumber(value: units)
        let keepShape: [NSNumber]
        let fillShape: [NSNumber]
        switch layout {
        case .channels:
            keepShape = [1, units, 1, 1]
            fillShape = [1, units, NSNumber(value: ChessNetwork.boardSize), NSNumber(value: ChessNetwork.boardSize)]
        case .hiddenUnits:
            keepShape = [1, units]
            fillShape = [1, units]
        }
        let name = "ablation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        // Raw placeholders: the site's own inputs, not the network's board
        // input (an ablation network refuses recorders anyway).
        let keep = ops.graph.placeholder(shape: keepShape, dataType: x.dataType, name: "\(name)_keep_feed")
        let fill = ops.graph.placeholder(shape: fillShape, dataType: x.dataType, name: "\(name)_fill_feed")
        // Analysis readback (like the numerics taps): the intact tensor's sum
        // over the batch, accumulated in fp32.
        let wide = x.dataType == .float32 ? x : ops.graph.cast(x, to: .float32, name: "\(name)_sum_input")
        let sum = ops.graph.reductionSum(with: wide, axis: 0, name: "\(name)_batch_sum")
        sites.append(AblationSite(
            id: id, layout: layout, unitCount: units.intValue, dataType: x.dataType,
            keepPlaceholder: keep, fillPlaceholder: fill, batchSum: sum))
        return ops.ablationSelect(x, keep: keep, fill: fill, name: name)
    }
}
