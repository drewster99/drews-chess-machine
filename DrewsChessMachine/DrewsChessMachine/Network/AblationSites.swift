import Foundation
import MetalPerformanceShadersGraph

/// How an instrumented network changes a site's units
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F4a). One network is
/// built for one kind: its sites' placeholders take that kind's feeds
/// (`ChessNetwork.AblationSiteFeed`). A site that cannot honour the kind
/// refuses it by name (`AblationSiteID.interventionRefusal(_:)`); nothing is
/// approximated.
enum AblationIntervention: String, CaseIterable, Sendable {
    /// `select(keep ≠ 0, x, fill)` with one keep value per unit: the
    /// ablation map's mask (zero and mean ablation).
    case channelSelect = "channel_select"
    /// The same select with a keep value per unit and square (`[1, C, 8, 8]`):
    /// a unit removed on chosen squares only (R6).
    case spatialSelect = "spatial_select"
    /// `g·x + b`, g per unit, b per unit and square (B3's dose-response).
    /// g = 1, b = 0 is intact; g = 0 is a select with fill b.
    case affine
    /// Another position's activations put in (F4b): `select(keep ≠ 0, x,
    /// fill)` with the keep per unit and square (`[1, C, 8, 8]`, or `[1,
    /// units]` on hidden units: where the patch acts, the same for every
    /// position of a submission) and the fill per position (`[B, C, 8, 8]`
    /// / `[B, units]`: each position's donor activations). Only the target
    /// sites carry the per-position fill (`ablationSiteFilter`), so no other
    /// site needs a batch-sized feed.
    case inject
}

extension AblationIntervention {
    /// Why one unit (`index`; nil for the whole site) cannot take this kind
    /// although its site does, or nil. A spatial select acts only on a
    /// `.perSquare` input plane: a broadcast or constant plane carries one
    /// number for the board, and removing it on some squares describes no
    /// position (`InputPlane.Fill`).
    func unitRefusal(site: AblationSiteID, index: Int?, encoding: InputEncoding) -> String? {
        guard self == .spatialSelect, site == .inputPlanes else { return nil }
        let planes = encoding.planes
        guard let index else {
            return "the whole input site holds broadcast and constant planes, which are never cut by square"
        }
        guard planes.indices.contains(index) else { return "input plane \(index) is not a plane of \(encoding.rawValue)" }
        let plane = planes[index]
        guard plane.fill == .perSquare else {
            return "input plane \(index) (\(plane.name)) is a \(plane.fill.rawValue) plane: one value for the whole board, "
                + "never cut by square"
        }
        return nil
    }
}

/// Where in the forward graph an ablation mask acts
/// (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`, "Where each site
/// is"). The graph builder records each site while it builds
/// (`AblationSiteRecorder`); the unit list, the mean collector, the CLI's unit
/// listing and the run manifest read that registry, never a second derivation.
enum AblationSiteID: Hashable, Sendable, Comparable, CustomStringConvertible {
    /// The encoded input planes, before the stem. Zero ablation only (a
    /// fractional mean plane is no chess position). On an Engram model the
    /// CPU-computed Engram indices still see the original pieces.
    case inputPlanes
    /// The stem's output after its BN (and activation, post-activation
    /// towers), before the feature skip captures it and before an after-stem
    /// Engram branch: the channel is gone from the trunk and every skip.
    case stem
    /// A block's conv2 input, in both activation styles (pre-activation:
    /// after bn2 + act2; post-activation: after bn1 + act1).
    case blockMid(block: Int)
    /// A width-change block's projected skip.
    case blockSkipProjection(block: Int)
    /// The residual stream after block i (after the merge, the output norm
    /// and any Engram insertion).
    case blockState(block: Int)
    /// The tower's output after the tower-end BN / activation, before any
    /// feature-skip fusion.
    case tower
    /// The policy head's K intermediate channels (`intermediate_conv`,
    /// `fc_bottleneck`), after their activation.
    case policyIntermediate
    /// The value head's conv output after its BN and activation, before the
    /// flatten.
    case valueConv
    /// A residual block's branch immediately before the merge: after SE (both
    /// styles) and the bounded ReZero scale, before the skip add. The skip
    /// path, a gated merge's activation and the output norm still run.
    case blockBranch(block: Int)
    /// A pre-activation block's bn1 + act1 output: the input of conv1 (and of
    /// a width-change skip projection, which sees the masked copy).
    case blockPreactivation(block: Int)
    /// The value head's hidden units: after fc1's bias and activation.
    case valueFC1
    /// A block's whole SE module, bypassed (its output replaced by its
    /// input: gate 1, bias 0). Zero method only: "removed" means bypassed.
    case blockSE(block: Int)
    /// A block's SE excitation fc1 hidden units, after their activation.
    case blockSEFC1(block: Int)
    /// The stem's output as the routed feature skip reads it (into the heads'
    /// concat or the compress node); the trunk and the final-block skip keep
    /// it.
    case featureSkip
    /// An Engram branch's value projection output, before the gate
    /// multiplies it (`position`: -1 after the stem, i after block i):
    /// removing a channel removes it from the contribution (gate · 0 = 0);
    /// the whole site is the memory off. Masking the gated product itself
    /// would split a fused multiply-add (`ChessNetwork.engramBranch`).
    case engramContribution(branch: String, position: Int)
    /// An Engram branch's gathered rows (every head's coordinates, joined),
    /// before both the key and the value projection, so a removed coordinate
    /// is gone from the value and the gate alike. Heads and feature sets are
    /// unit groups (`AblationSite.unitGroups`).
    case engramRows(branch: String, position: Int)
    /// An Engram branch's gate α (`key_value_dot` branches): zero closes the
    /// memory; mean fixes α at its reference mean.
    case engramGate(branch: String, position: Int)

    /// The site's name, the prefix of its units' names (`block3.branch`).
    var description: String {
        switch self {
        case .inputPlanes: return "input"
        case .stem: return "stem"
        case .blockPreactivation(let block): return "block\(block).preact"
        case .blockMid(let block): return "block\(block).mid"
        case .blockBranch(let block): return "block\(block).branch"
        case .blockSkipProjection(let block): return "block\(block).skip_proj"
        case .blockState(let block): return "block\(block).state"
        case .tower: return "tower"
        case .policyIntermediate: return "policy.pre"
        case .valueConv: return "value.conv"
        case .valueFC1: return "value.fc1"
        case .blockSE(let block): return "block\(block).se"
        case .blockSEFC1(let block): return "block\(block).se.fc1"
        case .featureSkip: return "feature_skip"
        case .engramContribution(let branch, _): return "engram.\(branch)"
        case .engramRows(let branch, _): return "engram.\(branch).rows"
        case .engramGate(let branch, _): return "engram.\(branch).gate"
        }
    }

    /// A unit of the site is named `<site>.<unitPrefix><index>`.
    var unitPrefix: String {
        switch self {
        case .inputPlanes: return "plane"
        case .valueFC1, .blockSEFC1: return "u"
        case .blockSE: return "all"
        case .featureSkip: return "ch"
        case .engramRows: return "e"
        case .engramGate: return "g"
        case .engramContribution: return "ch"
        case .stem, .blockPreactivation, .blockMid, .blockBranch, .blockSkipProjection, .blockState, .tower,
             .policyIntermediate, .valueConv:
            return "ch"
        }
    }

    /// Unit `index`'s name in a site of `unitCount` units, zero-padded to
    /// the site's width (`block3.branch.ch042`; `ch0042` at 1,000 units or
    /// more): the one spelling maps, statistics and cards share.
    func unitName(_ index: Int, unitCount: Int) -> String {
        let width = max(3, String(unitCount).count)
        let digits = String(index)
        return "\(self).\(unitPrefix)\(String(repeating: "0", count: max(0, width - digits.count)))\(digits)"
    }

    /// Build order: the order sites (and so units) are listed and run.
    private var order: (Int, Int) {
        switch self {
        case .inputPlanes: return (-2, 0)
        case .stem: return (-1, 0)
        case .blockPreactivation(let block): return (block, 0)
        case .blockMid(let block): return (block, 1)
        case .blockBranch(let block): return (block, 4)
        case .blockSkipProjection(let block): return (block, 5)
        // After an Engram branch at the same point: the state site masks the
        // trunk after the branch's add (`ChessNetwork` builds it last).
        case .blockState(let block): return (block, 9)
        case .tower: return (Int.max - 1, 0)
        case .policyIntermediate: return (Int.max - 1, 2)
        case .valueConv: return (Int.max, 0)
        case .valueFC1: return (Int.max, 1)
        case .blockSEFC1(let block): return (block, 2)
        case .blockSE(let block): return (block, 3)
        case .featureSkip: return (Int.max - 1, 1)
        // After its insertion point's block sites (the stem's, or block i's
        // skip projection) and before block i's state, in the order the
        // branch builds them: rows, value projection, gate.
        case .engramRows(_, let position): return (position, 6)
        case .engramContribution(_, let position): return (position, 7)
        case .engramGate(_, let position): return (position, 8)
        }
    }

    /// Why mean ablation does not apply to any unit of the site, or nil
    /// when it does (a unit may still refuse it:
    /// `AblationSite.wholeSiteMeanRefusal`).
    var meanRefusal: String? {
        switch self {
        case .inputPlanes: return "an input plane is zero ablation only (a fractional plane is no chess position)"
        case .engramRows: return "Engram rows are removed through the projections' weights (zero ablation only)"
        case .blockSE: return "a whole SE module is bypassed, not filled (zero ablation only)"
        default: return nil
        }
    }

    /// Whether the site has a tensor of its units a readback network can
    /// read (F3): every site but a whole-SE bypass, which replaces a module.
    var hasUnitTensor: Bool {
        if case .blockSE = self { return false }
        return true
    }

    /// Whether mean ablation applies to the site's units.
    var allowsMeanAblation: Bool { meanRefusal == nil }

    /// Why the site cannot take intervention `kind` (the table of
    /// `NETWORK_INSIGHT_PLAN.md` F4a), or nil when it can. A unit may still
    /// refuse a kind its site takes (`AblationIntervention.unitRefusal`), and
    /// a weight-masked Engram contribution takes the affine kind as a gain
    /// only (its offset feed must be 0; `ChessNetwork` checks the feed).
    func interventionRefusal(_ kind: AblationIntervention) -> String? {
        switch kind {
        case .channelSelect:
            return nil
        case .spatialSelect:
            switch self {
            case .valueFC1, .blockSEFC1:
                return "\(self) holds hidden units, which have no squares"
            case .engramRows, .engramContribution:
                return "\(self) is masked through a convolution's weights, and a shared weight cannot touch one square"
            case .blockSE:
                return "\(self) is a whole SE module, bypassed as a whole"
            default:
                return nil
            }
        case .affine:
            switch self {
            case .inputPlanes:
                return "a scaled or shifted input plane describes no chess position"
            case .engramRows:
                return "\(self) is removed through the projections' input weights (zero ablation only)"
            case .blockSE:
                return "\(self) is a whole SE module, bypassed, never scaled"
            default:
                return nil
            }
        case .inject:
            switch self {
            case .inputPlanes:
                return "an injected input plane is another board, not a patched activation"
            case .engramRows, .engramContribution:
                return "\(self) is masked through a convolution's weights; it has no activation to replace"
            case .engramGate:
                return "\(self) has no consumer for an injection: a patch carries a position's trunk, and the gate is "
                    + "recomputed from the trunk it gates"
            case .blockSE:
                return "\(self) is a whole SE module, bypassed as a whole"
            default:
                return nil
            }
        }
    }

    /// Build order, then the name: a total order, so the run order never
    /// depends on sort stability (two sites share a build position only if
    /// two Engram branches shared an insertion point, which `validate()`
    /// refuses).
    static func < (lhs: AblationSiteID, rhs: AblationSiteID) -> Bool {
        if lhs.order != rhs.order { return lhs.order < rhs.order }
        return lhs.description < rhs.description
    }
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
    /// Named groups of units removed together (an Engram branch's heads and
    /// feature sets), each a range of unit indices.
    let unitGroups: [AblationUnitGroup]
    /// The site tensor's dtype; masks and fills are fed in it.
    let dataType: MPSDataType
    /// `[1, units, 1, 1]` (channels) / `[1, units]` (hidden units): a unit is
    /// kept where its entry is non-zero. A spatial select's and an
    /// injection's is `[1, units, 8, 8]` (per unit and square); an affine
    /// network's holds the gain g instead.
    let keepPlaceholder: MPSGraphTensor
    /// `[1, units, 8, 8]` / `[1, units]`: the value a removed unit takes; an
    /// affine network's holds the offset b instead; an injection's is
    /// `[-1, units, 8, 8]` / `[-1, units]`, one donor per position.
    let fillPlaceholder: MPSGraphTensor
    /// fp32 sum over the batch of the intact (pre-mask) site tensor, shaped
    /// like the fill: what the mean collector reads (`AblationRunner`).
    let batchSum: MPSGraphTensor
    /// The fill is added to the site's output instead of selected (a site
    /// masked through its convolution's weights, `maskConvolutionOutputChannels`):
    /// the feed holds the fill on removed units and 0 on kept ones.
    var fillIsAdditive = false
    /// Why mean ablation of the whole site is not the whole site's mean, or
    /// nil when it is. A gated Engram branch's site is its value projection
    /// (before the gate): removing every channel with its mean leaves
    /// gate(position) · mean(value), not the contribution's mean
    /// mean(gate · value) that "the branch replaced by its mean" means, so
    /// the whole-branch unit is zero ablation only. Its single channels keep
    /// mean ablation: a value channel replaced by its own mean, still gated.
    var wholeSiteMeanRefusal: String?

    /// The kind of network the site was built in (`AblationIntervention`):
    /// what its keep and fill feeds mean.
    var intervention: AblationIntervention = .channelSelect
    /// An injection site's tensor before the select: what this very network
    /// computes there. Donor activations are read from it, never from another
    /// graph: a separate readback network's bf16 tensor at the same site
    /// differs from this one in the last bits (a pilot self-patch with
    /// readback-network values moved 455 of 90,378 puzzles, max |Δ| 0.41 on
    /// R-mxrv), so only this network's own values make a self-patch exact.
    var unmasked: MPSGraphTensor?

    /// Elements of one keep feed (one per unit; per unit and square in a
    /// spatial select or an injection).
    var keepElementCount: Int {
        switch (intervention, layout) {
        case (.spatialSelect, .channels), (.inject, .channels):
            return unitCount * ChessNetwork.boardSize * ChessNetwork.boardSize
        default: return unitCount
        }
    }
    /// Whether the fill feed holds one fill per position of the submission
    /// (`fillElementCount` values each, position-major): an injection's
    /// donor activations. Every other kind's fill is one for the whole batch.
    var fillIsPerPosition: Bool { intervention == .inject }
    /// Elements of one fill (per position for an injection) and of the
    /// batch sum.
    var fillElementCount: Int {
        switch layout {
        case .channels: return unitCount * ChessNetwork.boardSize * ChessNetwork.boardSize
        case .hiddenUnits: return unitCount
        }
    }

    /// Unit `index`'s name, zero-padded to the site's width (`ch042`;
    /// `ch0042` at 1,000 units or more).
    func unitName(_ index: Int) -> String { id.unitName(index, unitCount: unitCount) }
}

/// A named range of a site's units removed together (`engram.mem.rows.head1`).
struct AblationUnitGroup: Sendable, Equatable {
    /// The group's name after the site's (`head1`, `set.patch3x3_square`).
    let name: String
    let members: Range<Int>
}

/// How a readback network reads `block<i>.branch` (insight phase 5 decision 3,
/// completion C3 16b). The branch is conv2's output (pre-activation blocks
/// without SE or ReZero), which production never materializes: it is fused
/// into the merge.
///
/// - `direct`: the readback reads the branch tensor itself. That gives the
///   tensor a second consumer, which stops the fusion and changes how the
///   merge is computed, so the network's outputs move (309-591 of 90,378
///   large-set puzzles on R-mxrv) — the readback allowance.
/// - `materializedCopy`: the readback reads a second convolution of the same
///   input with the same weights, built beside the production one; the
///   production branch keeps the merge as its only consumer, so the fusion is
///   untouched. The copy's values are conv2's output computed on its own —
///   what `direct` reads too. Only pre-activation blocks without SE or ReZero
///   (R-mxrv's and file-every-block's) have a branch that is one convolution;
///   any other block's copy is refused (it would need a second BN, SE or α
///   reading the same variables).
///
/// Recomputing the branch from the block's input and output states
/// (branch = state − skip) is not offered: the state is after the output norm
/// (LayerNorm on R-mxrv and file-every-block), which cannot be inverted.
/// Whether MPSGraph merges the copy with the production convolution (undoing
/// the point) is not assumed: the copy network's agreement with production
/// is measured like any readback network's.
enum AblationBranchReadback: String, CaseIterable, Codable, Sendable {
    case direct
    case materializedCopy = "materialized_copy"
}

/// One site a readback network reads (`AblationSiteRecorder` in readback
/// mode; `documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F3): the site
/// tensor exactly as the forward pass computes it, with no select, gain or
/// placeholder in the graph, named by the one site registry
/// (`AblationSiteID`) so statistics, ablations and cards all name a unit the
/// same way.
struct AblationReadbackSite: @unchecked Sendable {
    let id: AblationSiteID
    let layout: AblationSite.Layout
    let unitCount: Int
    let unitGroups: [AblationUnitGroup]
    /// The site's dtype in the forward pass (bf16 on a bf16 model): the
    /// dtype the readback returns, widened to Float32 on the CPU (exact).
    let dataType: MPSDataType
    /// The site tensor itself, `[batch, units, 8, 8]` (channels) or
    /// `[batch, units]` (hidden units), read in its own dtype: no cast node
    /// is added to the graph. Reading a tensor production never
    /// materializes still changes the graph: `block<i>.branch` (conv2's
    /// output, fused into the merge) moved 309-591 of 90,378 large-set
    /// puzzles on R-mxrv with or without a cast (DCM-3038, DCM-3042 pilots),
    /// while every other site stayed bit-identical
    /// (`ActivationStatsRun.Agreement.differenceAllowed`).
    let tensor: MPSGraphTensor

    /// Values one position contributes (units × 64 on a channel site).
    var elementsPerPosition: Int {
        switch layout {
        case .channels: return unitCount * ChessNetwork.boardSize * ChessNetwork.boardSize
        case .hiddenUnits: return unitCount
        }
    }

    /// Squares per unit: 64 on a channel site, 1 on a hidden-unit site.
    var squaresPerUnit: Int { elementsPerPosition / unitCount }
}

/// One site downstream of an ablated one whose change a propagation network
/// measures (R8, `documentation/plans-active/NETWORK_INSIGHT_PLAN.md`): the
/// site tensor exactly as the forward pass computes it (never masked), a
/// placeholder holding the same site's intact activations for each position
/// of the submission, and the per-unit sums over the batch (and squares) of
/// |x − x₀| and (x − x₀)², reduced in fp32 inside the graph.
///
/// Why the intact activations are fed rather than summed: batch sums of the
/// two passes cannot give |Δ| (Σa − Σa₀ loses the per-position pairing), and
/// a twin graph computing x₀ beside x would double every pass. The intact
/// tensors are produced once per chunk by the same network with every unit
/// kept (`ChessNetwork.evaluatePropagationIntact`) and fed back as the very
/// tensor data the GPU wrote, resident, to every unit's pass: they never
/// cross to the CPU.
struct AblationPropagationTap: @unchecked Sendable {
    let id: AblationSiteID
    let layout: AblationSite.Layout
    let unitCount: Int
    /// The site's dtype in the forward pass; the intact feed is in it too.
    let dataType: MPSDataType
    /// The site tensor, `[batch, units, 8, 8]` or `[batch, units]`.
    let tensor: MPSGraphTensor
    /// `[-1, units, 8, 8]` / `[-1, units]`: each position's intact values.
    let intactPlaceholder: MPSGraphTensor
    /// fp32 Σ|x − x₀| per unit over positions (and squares), shaped
    /// `[1, units, 1, 1]` / `[1, units]`.
    let absoluteChangeSum: MPSGraphTensor
    /// fp32 Σ(x − x₀)² per unit, same shape.
    let squaredChangeSum: MPSGraphTensor
    /// fp32 Σx² per unit of the tensor itself (read on the intact pass: the
    /// denominator of the site's relative L2).
    let squareSum: MPSGraphTensor

    /// Values one position contributes (units × 64 on a channel site).
    var elementsPerPosition: Int {
        switch layout {
        case .channels: return unitCount * ChessNetwork.boardSize * ChessNetwork.boardSize
        case .hiddenUnits: return unitCount
        }
    }
}

/// Collects the ablation sites while `ChessNetwork` builds. Passed to the
/// builders like `AnalysisTapRecorder`; a production network passes nil and
/// builds no site nodes, so every production graph is unchanged.
///
/// In readback mode (`readsBackOnly`) it inserts no mask at all: each built
/// site's tensor is only read back (`readbacks`) in its own dtype, so the
/// forward pass is the production one with one more output. A whole-SE
/// bypass site has no unit tensor to read: it is never a readback site
/// (named explicitly in `only`, it is refused).
///
/// Not thread-safe: used only on the building thread, inside `ChessNetwork.init`.
final class AblationSiteRecorder {
    /// How a readback network reads `block<i>.branch` (`AblationBranchReadback`).
    let branchReadback: AblationBranchReadback
    private(set) var sites: [AblationSite] = []
    /// The sites read back, in build order (readback mode only).
    private(set) var readbacks: [AblationReadbackSite] = []
    /// Read the sites back instead of masking them (F3).
    let readsBackOnly: Bool
    /// The sites to build, by name (`AblationSiteID.description`); nil builds
    /// every site. A run builds only the sites its units use, so its intact
    /// pass carries no other site's mask (a mask can move bf16 results even
    /// with every unit kept where it splits fused work; the intact check then
    /// names the run's own sites).
    let only: Set<String>?
    /// The kind of intervention every built site takes.
    let intervention: AblationIntervention
    /// The sites a propagation network measures (`AblationPropagationTap`),
    /// by name: never masked, never among `only`.
    let propagationTapNames: Set<String>
    /// The taps built, in build order.
    private(set) var propagationTaps: [AblationPropagationTap] = []
    /// Each site to build that refused `intervention`, with its reason
    /// (`AblationSiteID.interventionRefusal`). The site is left unbuilt and
    /// `ChessNetwork.init` throws naming every one: a network never runs with
    /// a site silently missing.
    private(set) var refusals: [String] = []

    init(only: Set<String>? = nil, intervention: AblationIntervention = .channelSelect, readsBackOnly: Bool = false,
         propagationTaps: Set<String> = [], branchReadback: AblationBranchReadback = .direct) {
        self.branchReadback = branchReadback
        self.only = only
        self.intervention = intervention
        self.readsBackOnly = readsBackOnly
        self.propagationTapNames = propagationTaps
    }

    /// When site `id` is a propagation tap: records its tap on `x` and
    /// returns true, so the caller leaves `x` untouched (a tapped site is
    /// never masked).
    private func tapForPropagation(_ x: MPSGraphTensor, at id: AblationSiteID, layout: AblationSite.Layout, units: Int,
                                   ops: ForwardGraphOps) -> Bool {
        guard propagationTapNames.contains(id.description) else { return false }
        precondition(!propagationTaps.contains { $0.id == id }, "propagation tap \(id) recorded twice")
        let name = "propagation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        let unitNumber = NSNumber(value: units)
        let board = NSNumber(value: ChessNetwork.boardSize)
        let shape: [NSNumber]
        let axes: [NSNumber]
        switch layout {
        case .channels:
            shape = [-1, unitNumber, board, board]
            axes = [0, 2, 3]
        case .hiddenUnits:
            shape = [-1, unitNumber]
            axes = [0]
        }
        let graph = ops.graph
        // Raw nodes, like the batch sums: analysis readback outside the
        // forward pass (a propagation network refuses recorders).
        let intact = graph.placeholder(shape: shape, dataType: x.dataType, name: "\(name)_intact_feed")
        let wide = x.dataType == .float32 ? x : graph.cast(x, to: .float32, name: "\(name)_wide")
        let wideIntact = intact.dataType == .float32 ? intact : graph.cast(intact, to: .float32, name: "\(name)_intact_wide")
        let delta = graph.subtraction(wide, wideIntact, name: "\(name)_delta")
        let absoluteSum = graph.reductionSum(with: graph.absolute(with: delta, name: "\(name)_abs"), axes: axes,
                                             name: "\(name)_abs_sum")
        let squaredSum = graph.reductionSum(with: graph.square(with: delta, name: "\(name)_square"), axes: axes,
                                            name: "\(name)_square_sum")
        let squareSum = graph.reductionSum(with: graph.square(with: wide, name: "\(name)_x_square"), axes: axes,
                                           name: "\(name)_x_square_sum")
        propagationTaps.append(AblationPropagationTap(
            id: id, layout: layout, unitCount: units, dataType: x.dataType, tensor: x, intactPlaceholder: intact,
            absoluteChangeSum: absoluteSum, squaredChangeSum: squaredSum, squareSum: squareSum))
        return true
    }

    /// Whether site `id` is built.
    func builds(_ id: AblationSiteID) -> Bool { only?.contains(id.description) ?? true }

    /// Whether block `block`'s branch site is read from a materialized copy
    /// (`AblationBranchReadback.materializedCopy`): a readback network that
    /// builds that site. The caller then leaves the production branch alone
    /// and hands the copy to `recordBranchCopy`, or names why it cannot build
    /// one (`refuseBranchCopy`).
    func readsBranchFromCopy(block: Int) -> Bool {
        readsBackOnly && branchReadback == .materializedCopy && builds(.blockBranch(block: block))
    }

    /// Records `copy` (`[batch, units, 8, 8]`, the branch recomputed from the
    /// same input and weights) as block `block`'s branch readback.
    func recordBranchCopy(_ copy: MPSGraphTensor, block: Int, units: Int) {
        let id = AblationSiteID.blockBranch(block: block)
        precondition(readsBranchFromCopy(block: block), "a branch copy recorded where none is read")
        precondition(!readbacks.contains { $0.id == id }, "readback site \(id) recorded twice")
        readbacks.append(AblationReadbackSite(id: id, layout: .channels, unitCount: units, unitGroups: [],
                                              dataType: copy.dataType, tensor: copy))
    }

    /// Block `block`'s branch cannot be copied (`reason`): the site is left
    /// unread and `ChessNetwork.init` throws naming it, as for any refusal.
    func refuseBranchCopy(block: Int, reason: String) {
        refusals.append("\(AblationSiteID.blockBranch(block: block)): \(AblationBranchReadback.materializedCopy.rawValue) "
                        + "readback refused (\(reason))")
    }

    /// In readback mode: records `x` as site `id`'s readback (when the site
    /// is built) and returns true, so the caller leaves `x` untouched.
    private func readBack(_ x: MPSGraphTensor, at id: AblationSiteID, layout: AblationSite.Layout, units: Int,
                          groups: [AblationUnitGroup], ops: ForwardGraphOps) -> Bool {
        guard readsBackOnly else { return false }
        guard builds(id) else { return true }
        precondition(!readbacks.contains { $0.id == id }, "readback site \(id) recorded twice")
        readbacks.append(AblationReadbackSite(id: id, layout: layout, unitCount: units, unitGroups: groups,
                                              dataType: x.dataType, tensor: x))
        return true
    }

    /// Whether site `id` is built with this recorder's intervention; a site
    /// to build that refuses it is recorded in `refusals` and not built.
    private func accepts(_ id: AblationSiteID) -> Bool {
        guard builds(id) else { return false }
        precondition(!sites.contains { $0.id == id }, "ablation site \(id) recorded twice")
        if let refusal = id.interventionRefusal(intervention) {
            refusals.append("\(id): \(intervention.rawValue) refused (\(refusal))")
            return false
        }
        return true
    }

    /// Mask `x` (a `[batch, units, 8, 8]` or `[batch, units]` tensor) at site
    /// `id` by the recorder's intervention: `select(keep ≠ 0, x, fill)` (keep
    /// per unit, or per unit and square for a spatial select), or `g·x + b`
    /// (affine). Records the site with its placeholders and the fp32 batch
    /// sum of the intact `x`.
    func mask(_ x: MPSGraphTensor, at id: AblationSiteID, layout: AblationSite.Layout, units: Int,
              groups: [AblationUnitGroup] = [], ops: ForwardGraphOps) -> MPSGraphTensor {
        if readBack(x, at: id, layout: layout, units: units, groups: groups, ops: ops) { return x }
        if tapForPropagation(x, at: id, layout: layout, units: units, ops: ops) { return x }
        guard accepts(id) else { return x }
        let units = NSNumber(value: units)
        let board = NSNumber(value: ChessNetwork.boardSize)
        var keepShape: [NSNumber]
        var fillShape: [NSNumber]
        switch layout {
        case .channels:
            keepShape = [1, units, 1, 1]
            fillShape = [1, units, board, board]
        case .hiddenUnits:
            keepShape = [1, units]
            fillShape = [1, units]
        }
        if intervention == .spatialSelect || intervention == .inject { keepShape = fillShape }
        // An injection's fill holds each position's donor activations.
        if intervention == .inject { fillShape[0] = -1 }
        let name = "ablation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        // Raw placeholders: the site's own inputs, not the network's board
        // input (an ablation network refuses recorders anyway).
        let keep = ops.graph.placeholder(shape: keepShape, dataType: x.dataType, name: "\(name)_keep_feed")
        let fill = ops.graph.placeholder(shape: fillShape, dataType: x.dataType, name: "\(name)_fill_feed")
        // Analysis readback (like the numerics taps): the intact tensor's sum
        // over the batch, accumulated in fp32.
        let wide = x.dataType == .float32 ? x : ops.graph.cast(x, to: .float32, name: "\(name)_sum_input")
        let sum = ops.graph.reductionSum(with: wide, axis: 0, name: "\(name)_batch_sum")
        var site = AblationSite(
            id: id, layout: layout, unitCount: units.intValue, unitGroups: groups, dataType: x.dataType,
            keepPlaceholder: keep, fillPlaceholder: fill, batchSum: sum)
        site.intervention = intervention
        if intervention == .inject { site.unmasked = x }
        sites.append(site)
        switch intervention {
        case .affine:
            return ops.ablationAffine(x, gain: keep, offset: fill, name: name)
        case .channelSelect, .spatialSelect, .inject:
            // An injection is the same select with a per-position fill.
            return ops.ablationSelect(x, keep: keep, fill: fill, name: name)
        }
    }

    /// A whole-module site (`blockSE`): `select(keep ≠ 0, x, alternative)`
    /// with one keep value, so removing it puts `alternative` (the module's
    /// input) in its place. Records a fill placeholder that is fed like every
    /// site's and never read.
    func bypass(_ x: MPSGraphTensor, with alternative: MPSGraphTensor, at id: AblationSiteID,
                ops: ForwardGraphOps) -> MPSGraphTensor {
        if readsBackOnly {
            // No unit tensor to read: refused only when named explicitly.
            if only?.contains(id.description) == true {
                refusals.append("\(id): a whole-SE bypass site has no unit tensor to read back")
            }
            return x
        }
        if propagationTapNames.contains(id.description) {
            refusals.append("\(id): a whole-SE bypass site has no unit tensor to measure")
            return x
        }
        guard accepts(id) else { return x }
        let name = "ablation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        let keep = ops.graph.placeholder(shape: [1, 1, 1, 1], dataType: x.dataType, name: "\(name)_keep_feed")
        let fill = ops.graph.placeholder(shape: [1, 1], dataType: x.dataType, name: "\(name)_fill_feed")
        let sum = ops.graph.constant(0, shape: [1, 1], dataType: .float32)
        sites.append(AblationSite(
            id: id, layout: .hiddenUnits, unitCount: 1, unitGroups: [], dataType: x.dataType,
            keepPlaceholder: keep, fillPlaceholder: fill, batchSum: sum))
        return ops.ablationSelect(x, keep: keep, fill: alternative, name: name)
    }

    /// A site whose units are the input channels of one or more bias-free
    /// convolutions (an Engram branch's joined row coordinates, read by the
    /// value and the key projection): returns the keep tensor, `[1, units,
    /// 1, 1]`, for `maskInputChannels` to apply to each convolution's
    /// weights. Zeroing an input channel's weights removes exactly that
    /// channel from every projection while the activations stay unselected
    /// (a select on the rows moved NLL by up to 0.05 with every unit kept on
    /// POC-G). Zero ablation only (`AblationSiteID.allowsMeanAblation`).
    func inputChannelKeep(at id: AblationSiteID, units: Int, groups: [AblationUnitGroup], sumOf input: MPSGraphTensor,
                          dataType: MPSDataType, ops: ForwardGraphOps) -> MPSGraphTensor? {
        // Readback: the joined rows as gathered; the projections' weights stay unmasked.
        if readBack(input, at: id, layout: .channels, units: units, groups: groups, ops: ops) { return nil }
        if tapForPropagation(input, at: id, layout: .channels, units: units, ops: ops) { return nil }
        guard accepts(id) else { return nil }
        let name = "ablation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        let unitNumber = NSNumber(value: units)
        let keep = ops.graph.placeholder(shape: [1, unitNumber, 1, 1], dataType: dataType, name: "\(name)_keep_feed")
        // Never read in the graph (zero ablation only); fed like every site's.
        let fillShape: [NSNumber] = [1, unitNumber, NSNumber(value: ChessNetwork.boardSize), NSNumber(value: ChessNetwork.boardSize)]
        let fill = ops.graph.placeholder(shape: fillShape, dataType: dataType, name: "\(name)_fill_feed")
        let wide = input.dataType == .float32 ? input : ops.graph.cast(input, to: .float32, name: "\(name)_sum_input")
        let sum = ops.graph.reductionSum(with: wide, axis: 0, name: "\(name)_batch_sum")
        sites.append(AblationSite(
            id: id, layout: .channels, unitCount: units, unitGroups: groups, dataType: dataType,
            keepPlaceholder: keep, fillPlaceholder: fill, batchSum: sum))
        return keep
    }

    /// `weights` (`[out, in, kH, kW]`) with input channel i zeroed where
    /// `keep` (`[1, in, 1, 1]`) is zero.
    func maskInputChannels(_ weights: MPSGraphTensor, keep: MPSGraphTensor, name: String,
                           ops: ForwardGraphOps) -> MPSGraphTensor {
        ops.ablationSelect(weights, keep: keep, fill: ops.graph.constant(0, dataType: weights.dataType), name: name)
    }

    /// A site whose units are a convolution's output channels, removed
    /// through the convolution's weights: `convolve` is called with the
    /// weights masked per output channel (`select(keep ≠ 0, W, 0)`), and the
    /// fill is then added (fed as the fill on removed channels and 0 on kept
    /// ones). The convolution's output is never selected, so a fused
    /// convolution epilogue stays fused: a select on the Engram value
    /// projection's output moved 41 of 4,435 bf16 puzzles with every unit
    /// kept (POC-G 44,432). Zeroing a bias-free convolution's output-channel
    /// weights removes exactly that channel.
    ///
    /// `wholeSiteMeanRefusal`: why the whole site's mean ablation is not its
    /// mean (`AblationSite.wholeSiteMeanRefusal`), or nil.
    func maskConvolutionOutputChannels(
        weights: MPSGraphTensor, at id: AblationSiteID, units: Int, wholeSiteMeanRefusal: String?,
        ops: ForwardGraphOps, convolve: (MPSGraphTensor) throws -> MPSGraphTensor
    ) rethrows -> MPSGraphTensor {
        if readsBackOnly || propagationTapNames.contains(id.description) {
            let output = try convolve(weights)
            if readsBackOnly {
                _ = readBack(output, at: id, layout: .channels, units: units, groups: [], ops: ops)
            } else {
                _ = tapForPropagation(output, at: id, layout: .channels, units: units, ops: ops)
            }
            return output
        }
        guard accepts(id) else { return try convolve(weights) }
        let name = "ablation_\(id.description.replacingOccurrences(of: ".", with: "_"))"
        let unitNumber = NSNumber(value: units)
        let keep = ops.graph.placeholder(shape: [unitNumber, 1, 1, 1], dataType: weights.dataType, name: "\(name)_keep_feed")
        let masked: MPSGraphTensor
        switch intervention {
        case .affine:
            // The gain scales each output channel's weights: exactly g times
            // the channel for a bias-free convolution. The offset feed must
            // stay 0 (`ChessNetwork` checks it): the plan's gain-only rule.
            masked = ops.ablationAffine(weights, gain: keep, offset: ops.graph.constant(0, dataType: weights.dataType),
                                        name: "\(name)_weights")
        case .channelSelect, .spatialSelect, .inject:
            // Spatial and inject were refused by `accepts`.
            masked = ops.ablationSelect(weights, keep: keep, fill: ops.graph.constant(0, dataType: weights.dataType),
                                        name: "\(name)_weights")
        }
        let output = try convolve(masked)
        let fillShape: [NSNumber] = [1, unitNumber, NSNumber(value: ChessNetwork.boardSize), NSNumber(value: ChessNetwork.boardSize)]
        let fill = ops.graph.placeholder(shape: fillShape, dataType: output.dataType, name: "\(name)_fill_feed")
        let wide = output.dataType == .float32 ? output : ops.graph.cast(output, to: .float32, name: "\(name)_sum_input")
        let sum = ops.graph.reductionSum(with: wide, axis: 0, name: "\(name)_batch_sum")
        var site = AblationSite(
            id: id, layout: .channels, unitCount: units, unitGroups: [], dataType: output.dataType,
            keepPlaceholder: keep, fillPlaceholder: fill, batchSum: sum)
        site.fillIsAdditive = true
        site.wholeSiteMeanRefusal = wholeSiteMeanRefusal
        site.intervention = intervention
        sites.append(site)
        return ops.addition(output, fill, name: "\(name)_fill_add")
    }
}

/// Which sites an intervention at one site can reach, from the forward
/// graph's dataflow (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R8
/// and F4b). "Downstream" means reachable through the graph, not later in the
/// site list: the policy and value heads are parallel, a block's skip
/// projection does not read its mid or branch, and an Engram branch's rows and
/// value projection read only the tables (their indices are hashed from the
/// board on the CPU, outside the graph).
///
/// The graph is walked from the architecture exactly as `ChessNetwork` builds
/// it (stem, per block: pre-activation, mid, SE, branch, skip projection,
/// merge, Engram branch, state; tower; feature skip; heads), so it holds for
/// every architecture the builder accepts. `AblationSiteGlossaryTests` checks
/// it against a built network: removing every unit of a site changes exactly
/// the downstream sites' intact tensors.
enum AblationSiteDataflow {
    /// A node of the dataflow: a site, or a junction between sites that is
    /// not itself a site (a block's merge, the trunk entering a block, a
    /// head's input).
    private enum Node: Hashable {
        case site(AblationSiteID)
        case merge(block: Int)
        case blockInput(block: Int)
        case policyInput
        case valueInput
        case compressNode
        /// A gated Engram branch's gate · value, before the add.
        case gatedValue(position: Int)
    }

    /// How a position's information reaches the heads besides the residual
    /// stream after a block (`downstreamInputPaths(afterBlock:architecture:)`).
    enum InputPath: Equatable, Sendable, CustomStringConvertible {
        /// The stem's routed feature skip into the heads (`policy`,
        /// `value`): the `.featureSkip` site, which a patch can reach.
        case featureSkip(destinations: [String])
        /// The final-block feature skip: the last block reads the stem's own
        /// output directly, past every site (the `.featureSkip` site masks
        /// only the heads' route), so a patch never reaches it.
        case finalBlockSkip
        /// A later Engram branch, whose rows are hashed from the board
        /// planes: a patched trunk does not reach them.
        case engramBranch(name: String, afterBlock: Int)

        var description: String {
            switch self {
            case .featureSkip(let destinations): return "feature_skip → \(destinations.joined(separator: ", "))"
            case .finalBlockSkip: return "stem → final block (direct, no site)"
            case .engramBranch(let name, let block): return "engram \(name) (after block \(block)) reads the board"
            }
        }
    }

    /// The sites of `built` reachable from `site`, in build order (`site`
    /// itself excluded).
    static func downstreamSites(of site: AblationSiteID, among built: [AblationSiteID],
                                architecture: NetworkArchitecture) -> [AblationSiteID] {
        let edges = graph(architecture)
        var seen: Set<Node> = [.site(site)]
        var frontier: [Node] = [.site(site)]
        while let node = frontier.popLast() {
            for next in edges[node] ?? [] where seen.insert(next).inserted {
                frontier.append(next)
            }
        }
        return built.filter { $0 != site && seen.contains(.site($0)) }.sorted()
    }

    /// Every way the board reaches the heads other than through the
    /// residual stream after block `block`: a patch of that stream alone
    /// leaves these reading the original position (F4b "every downstream
    /// input path").
    static func downstreamInputPaths(afterBlock block: Int, architecture arch: NetworkArchitecture) -> [InputPath] {
        var paths: [InputPath] = []
        if arch.featureSkipEnabled {
            var destinations: [String] = []
            if arch.featureSkipToPolicyHead { destinations.append("policy") }
            if arch.featureSkipToValueHead { destinations.append("value") }
            if !destinations.isEmpty { paths.append(.featureSkip(destinations: destinations)) }
            if arch.finalBlockSkipExtraInputChannels > 0, block < arch.numBlocks - 1 { paths.append(.finalBlockSkip) }
        }
        for branch in arch.engram?.branches ?? [] {
            if case .afterBlock(let index) = branch.insertion, index > block {
                paths.append(.engramBranch(name: branch.name, afterBlock: index))
            }
        }
        return paths
    }

    /// The residual-coordinate group of `site`'s channels, or nil when its
    /// channel numbers are not residual-stream coordinates (R2's "channels
    /// like ch015 across blocks"): the stem, each block's pre-activation (a
    /// per-channel function of the block's input), branch (added into the
    /// state's channels), state, and the tower share coordinates until a
    /// width change re-projects the skip, which starts a new group. A
    /// block's mid, skip projection, the heads and the value sites have
    /// unrelated channel numbers (nil).
    static func residualCoordinateGroup(of site: AblationSiteID, architecture arch: NetworkArchitecture) -> Int? {
        let blocks = arch.expandedBlocks
        // groupAfter[i]: the group of block i's output; the stem is group 0.
        var groupAfter: [Int] = []
        var group = 0
        for (index, spec) in blocks.enumerated() {
            let inChannels = (index == 0 ? arch.stemOutputChannels : blocks[index - 1].channels)
                + arch.blockSkipExtraInputChannels(blockIndex: index)
            if inChannels != spec.channels { group += 1 }
            groupAfter.append(group)
        }
        func groupBefore(_ block: Int) -> Int { block == 0 ? 0 : groupAfter[block - 1] }
        switch site {
        case .stem: return 0
        case .blockPreactivation(let block): return blocks.indices.contains(block) ? groupBefore(block) : nil
        case .blockBranch(let block), .blockState(let block): return groupAfter.indices.contains(block) ? groupAfter[block] : nil
        case .tower: return groupAfter.last ?? 0
        default: return nil
        }
    }

    /// The forward graph's edges between sites and junctions, as
    /// `ChessNetwork` wires them. Edges to sites the architecture lacks are
    /// harmless (no built site matches them).
    private static func graph(_ arch: NetworkArchitecture) -> [Node: [Node]] {
        var edges: [Node: [Node]] = [:]
        func link(_ from: Node, _ to: Node) { edges[from, default: []].append(to) }
        let blocks = arch.expandedBlocks
        let branches = arch.engram?.branches ?? []

        /// An Engram branch reading `trunk` and adding to it: returns the
        /// nodes whose sum is the trunk after the add.
        func engram(at position: Int, trunk: Node) -> [Node] {
            let insertion: EngramInsertion = position < 0 ? .afterStem : .afterBlock(index: position)
            guard let branch = branches.first(where: { $0.insertion == insertion }) else { return [trunk] }
            let rows = Node.site(.engramRows(branch: branch.name, position: position))
            let value = Node.site(.engramContribution(branch: branch.name, position: position))
            link(rows, value)
            guard branch.gate != .none else { return [trunk, value] }
            let gate = Node.site(.engramGate(branch: branch.name, position: position))
            link(rows, gate)
            link(trunk, gate)
            // The gate multiplies the value; the gate itself never reads it.
            let product = Node.gatedValue(position: position)
            link(gate, product)
            link(value, product)
            return [trunk, product]
        }

        let stem = Node.site(.stem)
        link(.site(.inputPlanes), stem)
        for node in engram(at: -1, trunk: stem) { link(node, .blockInput(block: 0)) }
        if arch.featureSkipEnabled {
            link(stem, .site(.featureSkip))
        }
        for (index, spec) in blocks.enumerated() {
            let input = Node.blockInput(block: index)
            if arch.blockSkipExtraInputChannels(blockIndex: index) > 0 {
                // The final-block feature skip reads the stem's own output.
                link(stem, input)
            }
            let inChannels = (index == 0 ? arch.stemOutputChannels : blocks[index - 1].channels)
                + arch.blockSkipExtraInputChannels(blockIndex: index)
            let mid = Node.site(.blockMid(block: index))
            var skipSource = input
            switch spec.activationStyle {
            case .pre:
                let preactivation = Node.site(.blockPreactivation(block: index))
                link(input, preactivation)
                link(preactivation, mid)
                skipSource = preactivation
            case .post:
                link(input, mid)
            }
            let branch = Node.site(.blockBranch(block: index))
            if spec.hasSEFC1 {
                let fc1 = Node.site(.blockSEFC1(block: index))
                let se = Node.site(.blockSE(block: index))
                link(mid, fc1)
                link(fc1, se)
                link(mid, se)
                link(se, branch)
            } else {
                link(mid, branch)
            }
            let merge = Node.merge(block: index)
            link(branch, merge)
            if inChannels != spec.channels {
                let projection = Node.site(.blockSkipProjection(block: index))
                link(skipSource, projection)
                link(projection, merge)
            } else {
                // Identity skip: the block's raw input (both styles).
                link(input, merge)
            }
            let state = Node.site(.blockState(block: index))
            for node in engram(at: index, trunk: merge) { link(node, state) }
            link(state, index + 1 < blocks.count ? .blockInput(block: index + 1) : .site(.tower))
        }
        let tower = Node.site(.tower)
        let skip = Node.site(.featureSkip)
        if arch.featureSkipUsesCompressNode {
            link(tower, .compressNode)
            link(skip, .compressNode)
            link(arch.featureSkipToPolicyHead ? .compressNode : tower, .policyInput)
            link(arch.featureSkipToValueHead ? .compressNode : tower, .valueInput)
        } else {
            link(tower, .policyInput)
            link(tower, .valueInput)
            if arch.featureSkipEnabled, arch.featureSkipFusion == .concatDirect {
                if arch.featureSkipToPolicyHead { link(skip, .policyInput) }
                if arch.featureSkipToValueHead { link(skip, .valueInput) }
            }
        }
        link(.policyInput, .site(.policyIntermediate))
        link(.valueInput, .site(.valueConv))
        link(.site(.valueConv), .site(.valueFC1))
        return edges
    }
}
