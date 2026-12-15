import Foundation

/// R7's weight statistics per unit (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// R7 "Storage"): the L2 norm of the weights that make a unit (the producing
/// convolution's output channel), of the weights that read it (every
/// convolution or fully connected layer that reads the site tensor
/// directly, per input channel), and the γ / β of the normalization that
/// produces it, with β/|γ|. Written into the statistics files so the browser
/// never loads the model.
///
/// The tensors come from the architecture's weight plan by name
/// (`NetworkArchitecture.weightTensorPlan`), as `ChessNetwork` builds them:
/// - pre-activation block i: `preact` = act(bn1(state)), read by conv1 (and a
///   width change's skip projection); `mid` = act(bn2(conv1)), read by conv2;
///   `branch` = conv2's output (then SE / ReZero when present); `state` =
///   the merge, normed by `res_ln` when the block has an output LayerNorm;
/// - post-activation block i: `mid` = act(bn1(conv1)), read by conv2;
///   `branch` = bn2(conv2) (then SE / ReZero); the stem and each `state` are
///   read by the next block's conv1 (and skip projection);
/// - `tower` = the tower-end BN (pre-activation towers), read by the heads'
///   first convolutions when no feature skip widens them;
/// - `policy.pre` = act(pre_bn(pre_conv)), read by the policy conv or FC;
///   `value.conv` = act(value.bn(value.conv)), read by value.fc1 (NCHW flatten:
///   channel c is rows c·64 … c·64 + 63); `value.fc1`'s unit u is column u
///   of fc1, read by row u of fc2.
///
/// A site this build does not map (an SE, skip projection, feature skip or
/// Engram site, or a branch with SE / ReZero between conv2 and the site) has
/// no weight statistics and says why (`note`); nothing is guessed.
enum AblationUnitWeights {
    struct Unit: Codable, Equatable, Sendable {
        let incomingL2: Double?
        let outgoingL2: Double?
        let normGamma: Double?
        let normBeta: Double?
        /// β/|γ|: how far the normalization's offset pushes the unit in units
        /// of its scale (nil without a norm, or at γ = 0).
        let betaOverAbsGamma: Double?

        enum CodingKeys: String, CodingKey {
            case incomingL2 = "incoming_l2"
            case outgoingL2 = "outgoing_l2"
            case normGamma = "norm_gamma"
            case normBeta = "norm_beta"
            case betaOverAbsGamma = "beta_over_abs_gamma"
        }
    }

    struct Site: Codable, Equatable, Sendable {
        /// The producing tensor (a convolution's or fc1's weight), or nil.
        let incoming: String?
        /// The tensors reading the site.
        let outgoing: [String]
        /// The normalization's γ tensor, or nil.
        let norm: String?
        /// One per unit; empty when the site is not mapped.
        let units: [Unit]
        /// Why the site has no or partial weight statistics, or nil.
        let note: String?
    }

    enum WeightError: Error, LocalizedError, Equatable {
        case missing(String)
        case shape(String)

        var errorDescription: String? {
            switch self {
            case .missing(let name): return "weight tensor \(name) is not in the model"
            case .shape(let detail): return "weight statistics: \(detail)"
            }
        }
    }

    /// Where site `id`'s weights are: (producer, readers, norm prefix), or a
    /// note when the site is not mapped.
    private static func plan(_ id: AblationSiteID, arch: NetworkArchitecture)
        -> (incoming: Incoming?, outgoing: [Outgoing], norm: String?, note: String?) {
        let blocks = arch.expandedBlocks
        // A feature skip widens or replaces what the last block's conv1 and
        // the heads read (a concatenated or compressed stem copy), so their
        // weights are not this site's readers by channel index.
        let skipNote = arch.featureSkipEnabled ? "a feature skip feeds the tensors that read this site; readers not mapped" : nil
        func nextBlockReaders(after block: Int) -> [Outgoing] {
            guard skipNote == nil else { return [] }
            let next = block + 1
            guard next < blocks.count else {
                return towerReaders()
            }
            guard blocks[next].activationStyle == .post else { return [] }
            var readers = [Outgoing.convInput("blocks.\(next).conv1.weight")]
            if arch.weightTensorPlan().contains(where: { $0.name == "blocks.\(next).skip_proj.weight" }) {
                readers.append(.convInput("blocks.\(next).skip_proj.weight"))
            }
            return readers
        }
        func towerReaders() -> [Outgoing] {
            // The tower's output feeds the heads directly only in a
            // post-activation tower (no tower-end BN) without a widening skip.
            guard !arch.hasTowerEndBN else { return [] }
            return headReaders()
        }
        func headReaders() -> [Outgoing] {
            guard skipNote == nil else { return [] }
            var readers: [Outgoing] = []
            if arch.policyHeadInputChannels == arch.towerOutputChannels {
                switch arch.policyHeadStyle {
                case .simpleConv: readers.append(.convInput("policy.conv.weight"))
                case .intermediateConv, .fcBottleneck: readers.append(.convInput("policy.pre_conv.weight"))
                }
            }
            if arch.valueHeadInputChannels == arch.towerOutputChannels {
                readers.append(.convInput("value.conv.weight"))
            }
            return readers
        }
        switch id {
        case .inputPlanes:
            return (nil, [.convInput("stem.conv.weight")], nil, nil)
        case .stem:
            let readers = blocks.isEmpty ? towerReaders() : nextBlockReaders(after: -1)
            return (.convOutput("stem.conv.weight"), readers, "stem.bn", skipNote)
        case .blockPreactivation(let block):
            guard arch.blockSkipExtraInputChannels(blockIndex: block) == 0 else {
                return (nil, [], nil, skipNote)
            }
            var readers = [Outgoing.convInput("blocks.\(block).conv1.weight")]
            if arch.weightTensorPlan().contains(where: { $0.name == "blocks.\(block).skip_proj.weight" }) {
                readers.append(.convInput("blocks.\(block).skip_proj.weight"))
            }
            return (nil, readers, "blocks.\(block).bn1", nil)
        case .blockMid(let block):
            let norm = blocks[block].activationStyle == .pre ? "blocks.\(block).bn2" : "blocks.\(block).bn1"
            return (.convOutput("blocks.\(block).conv1.weight"), [.convInput("blocks.\(block).conv2.weight")], norm, nil)
        case .blockBranch(let block):
            let spec = blocks[block]
            guard spec.seStyle == .none, !spec.useRezero else {
                return (nil, [], nil, "SE or ReZero sits between conv2 and the branch site")
            }
            return (.convOutput("blocks.\(block).conv2.weight"), [],
                    spec.activationStyle == .post ? "blocks.\(block).bn2" : nil, nil)
        case .blockState(let block):
            let norm = blocks[block].resolvedOutputNorm == .layerNorm ? "blocks.\(block).res_ln" : nil
            return (nil, nextBlockReaders(after: block), norm, skipNote)
        case .tower:
            return (nil, headReaders(), arch.hasTowerEndBN ? "tower_final_bn" : nil, skipNote)
        case .policyIntermediate:
            switch arch.policyHeadStyle {
            case .simpleConv:
                return (nil, [], nil, "a simple policy head has no intermediate channels")
            case .intermediateConv:
                return (.convOutput("policy.pre_conv.weight"), [.convInput("policy.conv.weight")], "policy.pre_bn", nil)
            case .fcBottleneck:
                return (.convOutput("policy.pre_conv.weight"), [.flattenedRows("policy.fc.weight")], "policy.pre_bn", nil)
            }
        case .valueConv:
            return (.convOutput("value.conv.weight"), [.flattenedRows("value.fc1.weight")], "value.bn", nil)
        case .valueFC1:
            let fc2 = arch.valueHeadStyle == .wdlSoftmax ? "value.wdl_fc2.weight" : "value.scalar_fc2.weight"
            return (.linearColumn("value.fc1.weight"), [.linearRow(fc2)], nil, nil)
        case .blockSE, .blockSEFC1, .blockSkipProjection, .featureSkip, .engramContribution, .engramRows, .engramGate:
            return (nil, [], nil, "\(id) is not mapped to its weights by this build")
        }
    }

    private enum Incoming {
        /// Output channel u of a `[out, in, kH, kW]` convolution.
        case convOutput(String)
        /// Column u of a `[in, out]` fully connected weight.
        case linearColumn(String)

        var name: String {
            switch self {
            case .convOutput(let name), .linearColumn(let name): return name
            }
        }
    }

    private enum Outgoing {
        /// Input channel u of a `[out, in, kH, kW]` convolution.
        case convInput(String)
        /// Rows u·64 … u·64 + 63 of a `[units · 64, out]` weight (a flattened
        /// channel site).
        case flattenedRows(String)
        /// Row u of a `[in, out]` fully connected weight.
        case linearRow(String)

        var name: String {
            switch self {
            case .convInput(let name), .flattenedRows(let name), .linearRow(let name): return name
            }
        }
    }

    /// A tensor by plan name with its plan shape, checked to match.
    private struct Tensors {
        let shapes: [String: [Int]]
        let weights: [String: [Float]]

        func tensor(_ name: String) throws -> (values: [Float], shape: [Int]) {
            guard let values = weights[name], let shape = shapes[name] else { throw WeightError.missing(name) }
            guard values.count == shape.reduce(1, *) else {
                throw WeightError.shape("\(name) holds \(values.count) values, its shape \(shape)")
            }
            return (values, shape)
        }
    }

    /// Site `id`'s weight statistics for `units` units, from `weights` (plan
    /// name → values).
    static func site(_ id: AblationSiteID, units: Int, arch: NetworkArchitecture,
                     weights: [String: [Float]]) throws -> Site {
        let tensors = Tensors(shapes: Dictionary(uniqueKeysWithValues: arch.weightTensorPlan().map { ($0.name, $0.shape) }),
                              weights: weights)
        let plan = plan(id, arch: arch)
        if let note = plan.note, plan.incoming == nil, plan.outgoing.isEmpty, plan.norm == nil {
            return Site(incoming: nil, outgoing: [], norm: nil, units: [], note: note)
        }
        let incoming = try plan.incoming.map { try incomingNorms($0, units: units, tensors: tensors) }
        var outgoingSquares = [Double](repeating: 0, count: units)
        for reader in plan.outgoing {
            try addOutgoingSquares(reader, units: units, tensors: tensors, into: &outgoingSquares)
        }
        var gamma: [Float]?
        var beta: [Float]?
        if let norm = plan.norm {
            let g = try tensors.tensor("\(norm).weight").values
            let b = try tensors.tensor("\(norm).bias").values
            guard g.count == units, b.count == units else { throw WeightError.shape("\(norm) holds \(g.count) γ for \(units) units") }
            gamma = g
            beta = b
        }
        var unitStats: [Unit] = []
        for u in 0..<units {
            unitStats.append(unit(u, incoming: incoming, outgoingSquares: plan.outgoing.isEmpty ? nil : outgoingSquares,
                                  gamma: gamma, beta: beta))
        }
        return Site(incoming: plan.incoming?.name, outgoing: plan.outgoing.map(\.name),
                    norm: plan.norm.map { "\($0).weight" }, units: unitStats, note: plan.note)
    }

    private static func incomingNorms(_ source: Incoming, units: Int, tensors: Tensors) throws -> [Double] {
        let (values, shape) = try tensors.tensor(source.name)
        switch source {
        case .convOutput:
            guard shape.count == 4, shape[0] == units else { throw WeightError.shape("\(source.name) \(shape) for \(units) units") }
            let per = shape[1] * shape[2] * shape[3]
            return (0..<units).map { u in squareRootOfSumOfSquares(values, (u * per)..<((u + 1) * per)) }
        case .linearColumn:
            guard shape.count == 2, shape[1] == units else { throw WeightError.shape("\(source.name) \(shape) for \(units) units") }
            return (0..<units).map { u in columnNorm(values, rows: shape[0], columns: shape[1], column: u) }
        }
    }

    private static func addOutgoingSquares(_ reader: Outgoing, units: Int, tensors: Tensors,
                                           into squares: inout [Double]) throws {
        let (values, shape) = try tensors.tensor(reader.name)
        switch reader {
        case .convInput:
            guard shape.count == 4, shape[1] == units else { throw WeightError.shape("\(reader.name) \(shape) reads \(units) units") }
            let kernel = shape[2] * shape[3]
            for o in 0..<shape[0] {
                for u in 0..<units {
                    let start = (o * shape[1] + u) * kernel
                    for k in 0..<kernel { squares[u] += Double(values[start + k]) * Double(values[start + k]) }
                }
            }
        case .flattenedRows:
            let board = ChessNetwork.boardSize * ChessNetwork.boardSize
            guard shape.count == 2, shape[0] == units * board else {
                throw WeightError.shape("\(reader.name) \(shape) reads \(units) flattened channels")
            }
            for u in 0..<units {
                let norm = squareRootOfSumOfSquares(values, (u * board * shape[1])..<((u + 1) * board * shape[1]))
                squares[u] += norm * norm
            }
        case .linearRow:
            guard shape.count == 2, shape[0] == units else { throw WeightError.shape("\(reader.name) \(shape) reads \(units) units") }
            for u in 0..<units {
                let norm = squareRootOfSumOfSquares(values, (u * shape[1])..<((u + 1) * shape[1]))
                squares[u] += norm * norm
            }
        }
    }

    private static func unit(_ u: Int, incoming: [Double]?, outgoingSquares: [Double]?, gamma: [Float]?,
                             beta: [Float]?) -> Unit {
        var g: Double?
        var b: Double?
        var ratio: Double?
        if let gamma, let beta {
            g = Double(gamma[u])
            b = Double(beta[u])
            if gamma[u] != 0 { ratio = Double(beta[u]) / abs(Double(gamma[u])) }
        }
        return Unit(incomingL2: incoming?[u], outgoingL2: outgoingSquares?[u].squareRoot(), normGamma: g, normBeta: b,
                    betaOverAbsGamma: ratio)
    }

    private static func squareRootOfSumOfSquares(_ values: [Float], _ range: Range<Int>) -> Double {
        var total = 0.0
        for i in range { total += Double(values[i]) * Double(values[i]) }
        return total.squareRoot()
    }

    private static func columnNorm(_ values: [Float], rows: Int, columns: Int, column: Int) -> Double {
        var total = 0.0
        for r in 0..<rows { total += Double(values[r * columns + column]) * Double(values[r * columns + column]) }
        return total.squareRoot()
    }
}
