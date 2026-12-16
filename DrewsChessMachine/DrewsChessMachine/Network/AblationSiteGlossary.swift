import Foundation

/// What each ablation site is, for people reading a map
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R5): the tensor, where
/// it sits in this model, what one unit is, and what each intervention means
/// there. Shown by the Ablation Browser's glossary and its tooltips.
///
/// An entry is built from the site's kind and the architecture alone, never
/// from a built network, so its stated shape and unit count are an
/// independent statement that `AblationSiteGlossaryTests` checks against the
/// sites a network records (`AblationSiteRecorder`). The architecture's own
/// description (`ArchitectureDescription`) supplies only the section a site
/// belongs to; the glossary never re-describes a section.
struct AblationSiteGlossaryEntry: Equatable, Sendable {
    let site: AblationSiteID
    /// The site kind's name (`Block branch`).
    let title: String
    /// What the tensor is.
    let tensor: String
    /// Where it sits in this model: block, group, and the operations either
    /// side.
    let placement: String
    /// The `ArchitectureDescription` section holding the site, or nil for
    /// one no section covers (the tower's output on a post-activation tower
    /// without a tower-end BN).
    let sectionID: String?
    let sectionTitle: String?
    /// What one unit is.
    let unit: String
    /// Per position: `[units, 8, 8]` (channels) or `[units]` (hidden units).
    let shape: [Int]
    var unitCount: Int { shape[0] }
    /// What each intervention does at the site, or why it does not apply.
    let zero: String
    let mean: String
    let spatial: String
    let affine: String
}

enum AblationSiteGlossary {
    enum GlossaryError: Error, LocalizedError, Equatable {
        /// The site names a block, branch or head the architecture does not
        /// have.
        case siteNotInArchitecture(String)

        var errorDescription: String? {
            switch self {
            case .siteNotInArchitecture(let site): return "site \(site) is not part of this architecture"
            }
        }
    }

    /// Every site an ablation network of `arch` records, in build order,
    /// derived from the architecture (the glossary's own list; the tests hold
    /// it to the sites `ChessNetwork` actually records).
    static func sites(of arch: NetworkArchitecture) -> [AblationSiteID] {
        var sites: [AblationSiteID] = [.inputPlanes, .stem]
        let blocks = arch.expandedBlocks
        func engram(at position: Int) {
            let insertion = insertion(atAblationPosition: position)
            for branch in arch.engram?.branches ?? [] where branch.insertion == insertion {
                sites.append(.engramRows(branch: branch.name, position: position))
                sites.append(.engramContribution(branch: branch.name, position: position))
                if branch.gate != .none { sites.append(.engramGate(branch: branch.name, position: position)) }
            }
        }
        engram(at: -1)
        for (index, spec) in blocks.enumerated() {
            if spec.activationStyle == .pre { sites.append(.blockPreactivation(block: index)) }
            sites.append(.blockMid(block: index))
            if spec.hasSEFC1 {
                sites.append(.blockSEFC1(block: index))
                sites.append(.blockSE(block: index))
            }
            sites.append(.blockBranch(block: index))
            let inChannels = (index == 0 ? arch.stemOutputChannels : blocks[index - 1].channels)
                + arch.blockSkipExtraInputChannels(blockIndex: index)
            if inChannels != spec.channels { sites.append(.blockSkipProjection(block: index)) }
            engram(at: index)
            sites.append(.blockState(block: index))
        }
        sites.append(.tower)
        if arch.featureSkipEnabled, arch.featureSkipToPolicyHead || arch.featureSkipToValueHead {
            sites.append(.featureSkip)
        }
        if arch.policyHeadStyle != .simpleConv { sites.append(.policyIntermediate) }
        sites.append(.valueConv)
        sites.append(.valueFC1)
        return sites.sorted()
    }

    /// The entry for every site of `sites` (in that order).
    static func entries(for sites: [AblationSiteID], architecture: NetworkArchitecture) throws -> [AblationSiteGlossaryEntry] {
        let description = try ArchitectureDescription.make(for: architecture)
        return try sites.map { try entry(for: $0, architecture: architecture, description: description) }
    }

    /// One site's entry. Throws for a site the architecture cannot hold.
    static func entry(for site: AblationSiteID, architecture arch: NetworkArchitecture,
                      description: ArchitectureDescription) throws -> AblationSiteGlossaryEntry {
        let context = Context(site: site, arch: arch, description: description, blocks: arch.expandedBlocks)
        switch site {
        case .inputPlanes, .stem, .tower, .featureSkip:
            return try trunkEntry(context)
        case .blockPreactivation, .blockMid, .blockSEFC1, .blockSE, .blockBranch, .blockSkipProjection, .blockState:
            return try blockEntry(context)
        case .policyIntermediate, .valueConv, .valueFC1:
            return try headEntry(context)
        case .engramRows, .engramContribution, .engramGate:
            return try engramEntry(context)
        }
    }

    /// What a select site's interventions mean, shared by every channel site.
    private static let selectSpatial = "a channel removed on chosen squares only (a rank, a file, a square), the rest of the "
        + "board kept; mean fills each removed square with that channel's mean there"
    private static let selectAffine = "out = g·x + b per channel (b per channel or per channel and square); "
        + "g = 1, b = 0 is the intact network"
    private static let selectZero = "the channel is set to 0 on every square"
    private static let selectMean = "the channel is replaced by its reference mean at each square (over the reference sample), "
        + "so it carries no position-specific information"

    /// The site being described and the architecture's facts every kind
    /// reads.
    private struct Context {
        let site: AblationSiteID
        let arch: NetworkArchitecture
        let description: ArchitectureDescription
        let blocks: [BlockGroup]

        func block(_ index: Int) throws -> BlockGroup {
            guard blocks.indices.contains(index) else { throw GlossaryError.siteNotInArchitecture(site.description) }
            return blocks[index]
        }

        func inputChannels(ofBlock index: Int) -> Int {
            (index == 0 ? arch.stemOutputChannels : blocks[index - 1].channels)
                + arch.blockSkipExtraInputChannels(blockIndex: index)
        }

        func section(_ id: String) -> (String, String)? {
            description.allSections.first { $0.id == id }.map { ($0.id, $0.title) }
        }

        func blockSection(_ index: Int, role: ArchitectureDescription.SectionRole) -> (String, String)? {
            description.trunk.first { $0.role == role && ($0.blocks?.contains(index) ?? false) }.map { ($0.id, $0.title) }
        }

        func blockPlace(_ index: Int) -> String {
            let ranges = arch.groupBlockRanges
            guard let group = ranges.firstIndex(where: { $0.contains(index) }) else { return "block \(index)" }
            let range = ranges[group]
            return "block \(index) (group \(group), block \(index - range.lowerBound + 1) of \(range.count))"
        }

        func channelShape(_ units: Int) -> [Int] { [units, ChessNetwork.boardSize, ChessNetwork.boardSize] }
    }

    /// The input planes, the stem, the tower output and the feature skip.
    private static func trunkEntry(_ c: Context) throws -> AblationSiteGlossaryEntry {
        let site = c.site
        let arch = c.arch
        switch site {
        case .inputPlanes:
            let planes = arch.inputEncoding.planes
            let perSquare = planes.filter { $0.fill == .perSquare }.count
            return AblationSiteGlossaryEntry(
                site: site, title: "Input planes",
                tensor: "The encoded board the stem reads: \(planes.count) planes of \(arch.inputEncoding.rawValue), "
                    + "always from the side to move (the board is flipped for Black).",
                placement: "before the stem convolution",
                sectionID: c.section("input")?.0, sectionTitle: c.section("input")?.1,
                unit: "one input plane (its meaning is in the input-plane table)",
                shape: c.channelShape(planes.count),
                zero: "the plane is 0 on every square: the network sees the position without that feature. "
                    + (arch.engram == nil ? "" : "Engram rows are hashed from the original planes on the CPU and still see it."),
                mean: AblationSiteID.inputPlanes.meanRefusal ?? "",
                spatial: "only the \(perSquare) per-square planes (pieces, en passant), zeroed on chosen squares; "
                    + "broadcast and constant planes carry one value for the board and are never cut by square",
                affine: "does not apply: a scaled or shifted plane describes no chess position")
        case .stem:
            let s = c.section("stem")
            return AblationSiteGlossaryEntry(
                site: site, title: "Stem output",
                tensor: "The stem convolution's output after its batch norm"
                    + (arch.hasStemActivation ? " and activation" : " (a pre-activation tower defers the activation to block 0)") + ".",
                placement: "after the stem; before block 0"
                    + (arch.featureSkipEnabled ? ", before the feature skip captures it" : "")
                    + (arch.engram?.branches.contains { $0.insertion == .afterStem } == true ? ", before the after-stem Engram branch" : ""),
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one stem channel at every square",
                shape: c.channelShape(arch.stemOutputChannels),
                zero: Self.selectZero + ": it is gone from the trunk and from every skip that reads the stem",
                mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .tower:
            let s = arch.hasTowerEndBN ? c.section("tower_end_bn") : nil
            return AblationSiteGlossaryEntry(
                site: site, title: "Tower output",
                tensor: "What the heads read from the tower"
                    + (arch.hasTowerEndBN ? ", after the tower-end batch norm and \(arch.towerEndActivation.rawValue)." : "."),
                placement: "after the last block" + (arch.hasTowerEndBN ? " and the tower-end BN" : "")
                    + (arch.featureSkipEnabled ? ", before the feature skip joins" : "") + ", before both heads",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one channel at every square",
                shape: c.channelShape(arch.towerOutputChannels),
                zero: Self.selectZero + " for both heads", mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .featureSkip:
            guard arch.featureSkipEnabled, arch.featureSkipToPolicyHead || arch.featureSkipToValueHead else {
                throw GlossaryError.siteNotInArchitecture(site.description)
            }
            let s = c.section("feature_skip")
            let heads = [arch.featureSkipToPolicyHead ? "policy" : nil, arch.featureSkipToValueHead ? "value" : nil]
                .compactMap { $0 }.joined(separator: " and ")
            return AblationSiteGlossaryEntry(
                site: site, title: "Feature skip",
                tensor: "The stem's output as the feature skip carries it to the \(heads) head"
                    + (arch.featureSkipUsesCompressNode ? " (through the compress node)." : "."),
                placement: "from the stem to the heads; the trunk and any final-block skip keep the original",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one stem channel as the skip carries it, at every square",
                shape: c.channelShape(arch.stemOutputChannels),
                zero: Self.selectZero + " in the skip only", mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        default:
            throw GlossaryError.siteNotInArchitecture(site.description)
        }
    }

    /// A residual block's sites.
    private static func blockEntry(_ c: Context) throws -> AblationSiteGlossaryEntry {
        let site = c.site
        let arch = c.arch
        switch site {
        case .blockPreactivation(let index):
            let spec = try c.block(index)
            // Only a pre-activation block has a bn1 + act1 before conv1.
            guard spec.activationStyle == .pre else { throw GlossaryError.siteNotInArchitecture(site.description) }
            let s = c.blockSection(index, role: .blockGroup)
            return AblationSiteGlossaryEntry(
                site: site, title: "Block pre-activation",
                tensor: "A pre-activation block's first batch norm and \(spec.activationFunction.rawValue): the input of conv1"
                    + (c.inputChannels(ofBlock: index) != spec.channels ? " and of the width-change skip projection" : "") + ".",
                placement: "\(c.blockPlace(index)): after bn1 + act1, before conv1",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one block-input channel at every square",
                shape: c.channelShape(c.inputChannels(ofBlock: index)),
                zero: Self.selectZero + " in what the block's residual branch reads; "
                    + (c.inputChannels(ofBlock: index) != spec.channels
                        ? "the width-change skip projection reads the same masked tensor"
                        : "the identity skip keeps the original"),
                mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .blockMid(let index):
            let spec = try c.block(index)
            let s = c.blockSection(index, role: .blockGroup)
            let ops = spec.activationStyle == .pre ? "after bn2 + act2" : "after conv1 + bn1 + act1"
            return AblationSiteGlossaryEntry(
                site: site, title: "Block mid",
                tensor: "The residual branch between its two convolutions: conv2's input.",
                placement: "\(c.blockPlace(index)): \(ops), before conv2",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one hidden channel of the branch at every square",
                shape: c.channelShape(spec.channels),
                zero: Self.selectZero + " before conv2", mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .blockSEFC1(let index):
            let spec = try c.block(index)
            guard spec.hasSEFC1 else { throw GlossaryError.siteNotInArchitecture(site.description) }
            let s = c.blockSection(index, role: .blockGroup)
            return AblationSiteGlossaryEntry(
                site: site, title: "SE excitation hidden units",
                tensor: "The squeeze-and-excitation module's first fully connected layer after its "
                    + "\(spec.seActivation.rawValue): a per-position summary of the whole board's channels.",
                placement: "\(c.blockPlace(index)): inside SE, after fc1 + activation, before fc2",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one hidden unit (no squares)",
                shape: [spec.channels / spec.seReductionRatio],
                zero: "the unit is set to 0", mean: "the unit is replaced by its reference mean",
                spatial: "does not apply: a hidden unit has no squares",
                affine: "out = g·x + b per unit; g = 1, b = 0 is the intact network")
        case .blockSE(let index):
            let spec = try c.block(index)
            guard spec.hasSEFC1 else { throw GlossaryError.siteNotInArchitecture(site.description) }
            let s = c.blockSection(index, role: .blockGroup)
            return AblationSiteGlossaryEntry(
                site: site, title: "Whole SE module",
                tensor: "The squeeze-and-excitation module of the block (\(spec.seStyle.rawValue)), as one switch.",
                placement: "\(c.blockPlace(index)): after conv2, before the merge with the skip",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "the whole module (one unit)",
                shape: [1],
                zero: "the module is bypassed: its output is replaced by its input (gate 1, bias 0)",
                mean: AblationSiteID.blockSE(block: index).meanRefusal ?? "",
                spatial: "does not apply: the module is removed as a whole",
                affine: "does not apply: the module is removed as a whole")
        case .blockBranch(let index):
            let spec = try c.block(index)
            let s = c.blockSection(index, role: .blockGroup)
            let before = (spec.hasSEFC1 ? "after SE" : "after conv2") + (spec.useRezero ? " and the bounded ReZero scale" : "")
            return AblationSiteGlossaryEntry(
                site: site, title: "Block branch",
                tensor: "The residual branch's contribution, about to be added to the skip.",
                placement: "\(c.blockPlace(index)): \(before), before the \(spec.skipMerge.rawValue) merge",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one channel of what the block adds to the trunk, at every square",
                shape: c.channelShape(spec.channels),
                zero: Self.selectZero + ": the block adds nothing in that channel (the skip and any output norm still run)",
                mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .blockSkipProjection(let index):
            let spec = try c.block(index)
            guard c.inputChannels(ofBlock: index) != spec.channels else {
                throw GlossaryError.siteNotInArchitecture(site.description)
            }
            let s = c.blockSection(index, role: .projection)
            return AblationSiteGlossaryEntry(
                site: site, title: "Skip projection",
                tensor: "The bias-free 1×1 projection carrying the skip across a width change "
                    + "(\(c.inputChannels(ofBlock: index)) → \(spec.channels)).",
                placement: "\(c.blockPlace(index)): the skip path, before the merge with the branch",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one projected skip channel at every square",
                shape: c.channelShape(spec.channels),
                zero: Self.selectZero + " on the skip path", mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        case .blockState(let index):
            let spec = try c.block(index)
            let s = c.blockSection(index, role: .blockGroup)
            let engram = arch.engram?.branches.first { $0.insertion == .afterBlock(index: index) }
            return AblationSiteGlossaryEntry(
                site: site, title: "Residual stream",
                tensor: "The trunk after the block: everything every later block and both heads read.",
                placement: "\(c.blockPlace(index)): after the merge"
                    + (spec.resolvedOutputNorm == .none ? "" : " and the \(spec.resolvedOutputNorm.rawValue) output norm")
                    + (engram.map { " and Engram branch \($0.name)'s add" } ?? "")
                    + (index == c.blocks.count - 1 ? ", before the tower end" : ", before block \(index + 1)"),
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one trunk channel at every square",
                shape: c.channelShape(spec.channels),
                zero: Self.selectZero + " for everything downstream", mean: Self.selectMean, spatial: Self.selectSpatial, affine: Self.selectAffine)
        default:
            throw GlossaryError.siteNotInArchitecture(site.description)
        }
    }

    /// The policy and value heads' sites.
    private static func headEntry(_ c: Context) throws -> AblationSiteGlossaryEntry {
        let site = c.site
        let arch = c.arch
        switch site {
        case .policyIntermediate:
            guard arch.policyHeadStyle != .simpleConv else { throw GlossaryError.siteNotInArchitecture(site.description) }
            let s = c.section("policy")
            return AblationSiteGlossaryEntry(
                site: site, title: "Policy intermediate",
                tensor: "The policy head's \(arch.policyPreConvChannels) intermediate channels after their batch norm and "
                    + "\(arch.policyHeadActivation.rawValue) (\(arch.policyHeadStyle.rawValue)).",
                placement: "policy head: after the 1×1 conv + BN + activation, before the final projection to 4864 logits",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one policy channel at every square",
                shape: c.channelShape(arch.policyPreConvChannels),
                zero: Self.selectZero + " (the value head is unaffected)", mean: Self.selectMean, spatial: Self.selectSpatial,
                affine: Self.selectAffine)
        case .valueConv:
            let s = c.section("value")
            return AblationSiteGlossaryEntry(
                site: site, title: "Value conv",
                tensor: "The value head's convolution output after its batch norm and \(arch.valueHeadConvActivation.rawValue).",
                placement: "value head: after the 1×1 conv + BN + activation, before the flatten and fc1",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one value channel at every square",
                shape: c.channelShape(arch.valueHeadConvChannels),
                zero: Self.selectZero + " (the policy head is unaffected)", mean: Self.selectMean, spatial: Self.selectSpatial,
                affine: Self.selectAffine)
        case .valueFC1:
            let s = c.section("value")
            return AblationSiteGlossaryEntry(
                site: site, title: "Value hidden units",
                tensor: "The value head's fc1 after its bias and \(arch.valueHeadFC1HiddenActivation.rawValue).",
                placement: "value head: after fc1, before the output layer",
                sectionID: s?.0, sectionTitle: s?.1,
                unit: "one hidden unit (no squares)",
                shape: [arch.valueHeadHiddenUnits],
                zero: "the unit is set to 0 (only the value changes)", mean: "the unit is replaced by its reference mean",
                spatial: "does not apply: a hidden unit has no squares",
                affine: "out = g·x + b per unit; g = 1, b = 0 is the intact network")
        default:
            throw GlossaryError.siteNotInArchitecture(site.description)
        }
    }

    /// An Engram branch's rows, value and gate.
    private static func engramEntry(_ c: Context) throws -> AblationSiteGlossaryEntry {
        let site = c.site
        let arch = c.arch
        switch site {
        case .engramRows(let name, let position), .engramContribution(let name, let position),
             .engramGate(let name, let position):
            guard let branch = arch.engram?.branches.first(where: { $0.name == name }),
                  branch.insertion == Self.insertion(atAblationPosition: position) else {
                throw GlossaryError.siteNotInArchitecture(site.description)
            }
            let s = c.section("engram.\(name)")
            let place = position < 0 ? "after the stem" : "after \(c.blockPlace(position))"
            let trunkChannels = position < 0 ? arch.stemOutputChannels : try c.block(position).channels
            // An ungated branch (gate `none`, α = 1) has no gate to remove.
            if case .engramGate = site, branch.gate == .none {
                throw GlossaryError.siteNotInArchitecture(site.description)
            }
            switch site {
            case .engramRows:
                let width = branch.heads.reduce(0) { $0 + $1.width }
                return AblationSiteGlossaryEntry(
                    site: site, title: "Engram rows",
                    tensor: "Engram branch \(name)'s table rows for each square, every head's coordinates joined "
                        + "(\(branch.heads.count) heads, \(branch.featureSets.count) feature set(s)).",
                    placement: "\(place): gathered by hashed board keys, before the value and key projections",
                    sectionID: s?.0, sectionTitle: s?.1,
                    unit: "one row coordinate (heads and feature sets are unit groups)",
                    shape: c.channelShape(width),
                    zero: "the coordinate's input columns of both projections are zeroed, so it is gone from the value and the gate",
                    mean: site.meanRefusal ?? "",
                    spatial: "does not apply: a shared projection weight cannot remove one square",
                    affine: "does not apply: rows are removed through the projections' weights")
            case .engramContribution:
                return AblationSiteGlossaryEntry(
                    site: site, title: "Engram value",
                    tensor: "Engram branch \(name)'s value projection output"
                        + (branch.gate == .none ? ", added to the trunk." : ", before the gate multiplies it."),
                    placement: "\(place): the value projection, before the add into the trunk",
                    sectionID: s?.0, sectionTitle: s?.1,
                    unit: "one value channel at every square (the whole site is the memory off)",
                    shape: c.channelShape(trunkChannels),
                    zero: "the channel's output weights are zeroed: it adds nothing to the trunk",
                    mean: "the channel is replaced by its reference mean, still gated"
                        + (branch.gate == .none ? "" : "; the whole branch is zero only (gate · mean(value) is not the contribution's mean)"),
                    spatial: "does not apply: a shared projection weight cannot remove one square",
                    affine: "g only (b = 0), by scaling the channel's output weights")
            default:
                return AblationSiteGlossaryEntry(
                    site: site, title: "Engram gate",
                    tensor: "Engram branch \(name)'s gate α per square: how much of the memory's value reaches the trunk.",
                    placement: "\(place): from the trunk and the key projection, before it multiplies the value",
                    sectionID: s?.0, sectionTitle: s?.1,
                    unit: "the gate (one unit)",
                    shape: c.channelShape(1),
                    zero: "α = 0: the memory is closed",
                    mean: "α is fixed at its reference mean at each square",
                    spatial: "α removed on chosen squares only",
                    affine: "α' = g·α + b")
            }
        default:
            throw GlossaryError.siteNotInArchitecture(site.description)
        }
    }

    /// The insertion an Engram site's position names (-1: after the stem).
    static func insertion(atAblationPosition position: Int) -> EngramInsertion {
        position < 0 ? .afterStem : .afterBlock(index: position)
    }
}
