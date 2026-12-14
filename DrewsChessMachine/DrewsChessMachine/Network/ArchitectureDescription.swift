//
//  ArchitectureDescription.swift
//  DrewsChessMachine
//
//  What a network's structure diagram says, before anything is drawn
//  (`documentation/plans-active/MODEL_STRUCTURE_VIEW_PLAN.md`). The one
//  source of every line of text and every parameter count the structure
//  views show: the Build New Model / About diagram (SwiftUI), the
//  `--model-structure` text and the `--model-structure-html` page all render
//  this value (the two drawn forms through `ArchitectureLayout`), so they
//  cannot disagree about what a network is.
//

import Foundation

/// The structure of one validated `NetworkArchitecture`, section by section:
/// the trunk in flow order (input, stem, Engram add points, 1×1 projection
/// markers, block groups — split where an Engram branch joins inside one —
/// tower-end BN, feature skip), the two heads, and each Engram branch with
/// its feature sets, heads, projections and gate.
///
/// Every count comes from the architecture's own formulas
/// (`checkedParameterCountBreakdown()`, `checkedGroupBlocksParameterCount`,
/// `checkedEngramParameterCount(branch:)`), so the sections add up to
/// `parameterCount` exactly; every hash bit field from `EngramHash.layout()`,
/// the indexer's own layout.
struct ArchitectureDescription: Equatable, Sendable {

    /// What a section is, which decides how a renderer styles and places it.
    enum SectionRole: Equatable, Sendable {
        /// Input, stem, tower-end BN: an ordinary trunk box.
        case plain
        /// One block group, or one part of a group an Engram branch splits.
        case blockGroup
        /// A 1×1 skip projection where adjacent widths differ (a marker).
        case projection
        /// The optional stem → heads feature skip (a marker).
        case featureSkip
        /// The point where an Engram branch's gated value is added to the
        /// trunk (a marker).
        case engramAdd
        /// An Engram branch: drawn beside the trunk, joined at its add point.
        case engramBranch
        /// The policy or value head.
        case head
    }

    /// One line of a section.
    struct Line: Equatable, Sendable {
        enum Style: Equatable, Sendable {
            /// The section's first line.
            case title
            case body
            /// An init option that differs from the standard init (drawn
            /// with the editor's diamond marker, never by color alone).
            case nonStandardInit
            /// The section's parameter count.
            case parameters
        }

        let text: String
        let style: Style
    }

    struct Section: Equatable, Sendable {
        /// Stable within one description: `input`, `stem`, `group<g>.part<p>`,
        /// `projection<g>.part<p>`, `engram.<name>`, `engram.<name>.add`, `tower_end_bn`,
        /// `feature_skip`, `policy`, `value`.
        let id: String
        let role: SectionRole
        /// The title first; a `.parameters` line last when the section owns
        /// tensors.
        let lines: [Line]
        /// The persistent-tensor element count the section owns; nil for a
        /// section that owns none (input, markers without tensors).
        let parameterCount: Int?
        /// The trunk width the section runs at, which sizes its box; nil for
        /// markers, heads and Engram branches.
        let channels: Int?
        /// The expanded-block indices a block-group part covers (a
        /// projection marker: the one block whose skip it projects); nil for
        /// every other section. Lets a reader place a block's tensors (the
        /// ablation glossary's section of a block site) without parsing the
        /// title.
        let blocks: ClosedRange<Int>?

        var title: String { lines.first?.text ?? "" }
    }

    /// One hash head of an Engram branch: its table and where its row index
    /// comes from.
    struct EngramHeadRow: Equatable, Sendable {
        let featureSet: EngramBranchFeatureSet
        /// The feature set's position in the branch.
        let featureSetIndex: Int
        /// The branch-global head index: the `h` of `<name>.table<h>.weight`.
        let globalHead: Int
        /// The head's position within its feature set's hash.
        let headInFeatureSet: Int
        let rows: Int
        let width: Int
        /// `rows × width`.
        let tableElements: Int
        /// The head's bit field in its feature set's hash words
        /// (`EngramHashLayout`).
        let hashWord: Int
        let bitOffset: Int
        let bitCount: Int
    }

    /// One Engram branch: its section (drawn beside the trunk) and the
    /// figures the text and the page tabulate.
    struct EngramBranchDescription: Equatable, Sendable {
        let branchIndex: Int
        let name: String
        let section: Section
        /// The id of the trunk's `.engramAdd` section this branch joins at.
        let addSectionID: String
        /// The trunk channels its projections map to.
        let trunkChannels: Int
        /// Σ of every head's width: the joined row the projections read.
        let joinedWidth: Int
        let counts: NetworkArchitecture.EngramParameterCount
        let heads: [EngramHeadRow]
        /// Whether the gate reads the trunk through a key projection
        /// (`EngramGate.hasKeyProjection`).
        let gateReadsTrunk: Bool
    }

    let trunk: [Section]
    /// Policy, then value.
    let heads: [Section]
    /// In branch order (the architecture's).
    let engramBranches: [EngramBranchDescription]
    /// `parameterCount`.
    let total: Int
    /// `Σ <total> params · <dtype><policy tail>`.
    let totalLine: String
    /// The widest thing on the channel axis anywhere in the trunk: the scale
    /// a renderer sizes trunk boxes by.
    let channelScale: Int

    /// Every section, trunk first, then heads, then the Engram branches.
    var allSections: [Section] { trunk + heads + engramBranches.map(\.section) }

    /// The description of `architecture`, which must pass `validate()`: its
    /// error is thrown otherwise, so nothing is described that could not be
    /// built.
    static func make(for architecture: NetworkArchitecture) throws -> ArchitectureDescription {
        try architecture.validate()
        return try Builder(architecture).build()
    }
}

// MARK: - Building

private struct Builder {
    typealias Section = ArchitectureDescription.Section
    typealias Line = ArchitectureDescription.Line

    let arch: NetworkArchitecture
    let breakdown: NetworkArchitecture.ParameterCountBreakdown
    let groupRanges: [Range<Int>]

    init(_ architecture: NetworkArchitecture) throws {
        arch = architecture
        breakdown = try architecture.checkedParameterCountBreakdown()
        groupRanges = architecture.groupBlockRanges
    }

    func build() throws -> ArchitectureDescription {
        let branches = try engramBranches()
        var trunk: [Section] = [inputSection(), stemSection()]
        trunk.append(contentsOf: addSections(after: .afterStem))
        for groupIndex in arch.blockGroups.indices {
            trunk.append(contentsOf: try groupSections(groupIndex))
        }
        if arch.hasTowerEndBN {
            trunk.append(Self.section(
                id: "tower_end_bn", role: .plain,
                lines: [Line(text: "tower-end BN · \(arch.towerEndActivation.rawValue)", style: .title)],
                parameterCount: breakdown.towerEndBN, channels: arch.towerOutputChannels, blocks: nil))
        }
        if arch.featureSkipEnabled {
            trunk.append(featureSkipSection())
        }
        return ArchitectureDescription(
            trunk: trunk, heads: [policySection(), valueSection()], engramBranches: branches,
            total: breakdown.total,
            totalLine: "Σ \(breakdown.total.formatted(.number)) params · \(arch.computeDataType.rawValue)\(arch.policyTailClause)",
            channelScale: max(arch.maxBlockChannels, arch.inputPlanes))
    }

    /// A section with its parameter line appended when it owns tensors.
    static func section(id: String, role: ArchitectureDescription.SectionRole, lines: [Line],
                        parameterCount: Int?, channels: Int?, blocks: ClosedRange<Int>?) -> Section {
        var all = lines
        if let parameterCount {
            all.append(Line(text: "\(parameterCount.formatted(.number)) params", style: .parameters))
        }
        return Section(id: id, role: role, lines: all, parameterCount: parameterCount, channels: channels, blocks: blocks)
    }

    // MARK: Trunk

    func inputSection() -> Section {
        Self.section(
            id: "input", role: .plain,
            lines: [Line(text: "input · \(arch.inputEncoding.rawValue)", style: .title),
                    Line(text: "\(arch.inputPlanes) planes · 8×8", style: .body)],
            parameterCount: nil, channels: arch.inputPlanes, blocks: nil)
    }

    func stemSection() -> Section {
        let k = arch.stemConvKernelSize
        let activation = arch.hasActivationSite(.stem) ? " · \(arch.stemActivation.rawValue)" : ""
        return Self.section(
            id: "stem", role: .plain,
            lines: [Line(text: "stem \(k)×\(k) conv", style: .title),
                    Line(text: "\(arch.inputPlanes) → \(arch.stemOutputChannels)ch · BN\(activation)", style: .body)],
            parameterCount: breakdown.stem, channels: arch.stemOutputChannels, blocks: nil)
    }

    /// The group's boxes — one per part — each preceded by the 1×1
    /// projection marker of a block whose input width differs from its
    /// output (`groupsWithSkipProjection`'s rule: a group's first block reads
    /// the previous group's width, the tower's last block also reads the
    /// final-block feature skip) and followed by the add markers of the
    /// branches joining after its last block. A group splits after every
    /// block a branch joins after (inside it), and before the tower's last
    /// block when that block alone has a projection.
    func groupSections(_ groupIndex: Int) throws -> [Section] {
        let group = arch.blockGroups[groupIndex]
        let range = groupRanges[groupIndex]
        let lastBlock = range.upperBound - 1
        let extraOnLast = groupIndex == arch.blockGroups.count - 1 ? arch.finalBlockSkipExtraInputChannels : 0
        let groupInput = groupIndex == 0 ? arch.stemOutputChannels : arch.blockGroups[groupIndex - 1].channels
        /// The input width of expanded block `block` of this group.
        func input(of block: Int) -> Int {
            (block == range.lowerBound ? groupInput : group.channels) + (block == lastBlock ? extraOnLast : 0)
        }
        var splitAfter = Set(insertedBlocks.filter { $0 >= range.lowerBound && $0 < lastBlock })
        if lastBlock > range.lowerBound, input(of: lastBlock) != group.channels {
            splitAfter.insert(lastBlock - 1)
        }
        var sections: [Section] = []
        var partStart = range.lowerBound
        for (partIndex, partEnd) in (splitAfter.sorted() + [lastBlock]).enumerated() {
            if input(of: partStart) != group.channels {
                sections.append(Section(
                    id: "projection\(groupIndex).part\(partIndex)", role: .projection,
                    lines: [Line(text: "1×1 proj \(input(of: partStart)) → \(group.channels)", style: .title)],
                    parameterCount: nil, channels: nil, blocks: partStart...partStart))
            }
            let local = (partStart - range.lowerBound)..<(partEnd + 1 - range.lowerBound)
            let count = try arch.checkedGroupBlocksParameterCount(groupIndex: groupIndex, localBlocks: local)
            sections.append(groupPartSection(groupIndex: groupIndex, partIndex: partIndex,
                                             blocks: partStart...partEnd, parameterCount: count))
            sections.append(contentsOf: addSections(after: .afterBlock(index: partEnd)))
            partStart = partEnd + 1
        }
        return sections
    }

    /// The expanded-block indices after which a branch joins.
    var insertedBlocks: Set<Int> {
        Set((arch.engram?.branches ?? []).compactMap { branch in
            if case .afterBlock(let index) = branch.insertion { return index }
            return nil
        })
    }

    /// The group's box text (the full recipe, no silent defaults, as
    /// `architectureSummary`), titled with the blocks it covers.
    func groupPartSection(groupIndex: Int, partIndex: Int, blocks: ClosedRange<Int>, parameterCount: Int) -> Section {
        let g = arch.blockGroups[groupIndex]
        let blockText = blocks.count == 1 ? "block \(blocks.lowerBound)" : "blocks \(blocks.lowerBound)–\(blocks.upperBound)"
        var lines: [Line] = [
            Line(text: "×\(blocks.count) · @\(g.channels)ch · \(blockText)", style: .title),
            Line(text: "conv \(g.conv1KernelSize)×\(g.conv1KernelSize) + \(g.conv2KernelSize)×\(g.conv2KernelSize)",
                 style: .body),
            Line(text: "\(Self.seLabel(g)) · \(g.activationFunction.rawValue)/\(g.activationStyle.rawValue)", style: .body),
            Line(text: "\(g.skipMerge.rawValue) · \(NetworkArchitecture.rezeroDescription(g))", style: .body),
        ]
        if g.resolvedOutputNorm != .none {
            lines.append(Line(text: "out: \(g.resolvedOutputNorm.rawValue)", style: .body))
        }
        lines.append(Line(text: "drop×\(String(format: "%g", g.dropoutMultiplier))", style: .body))
        let initMarker = NetworkArchitecture.groupInitMarker(g)
        if !initMarker.isEmpty {
            lines.append(Line(text: "◆\(initMarker)", style: .nonStandardInit))
        }
        return Self.section(id: "group\(groupIndex).part\(partIndex)", role: .blockGroup, lines: lines,
                            parameterCount: parameterCount, channels: g.channels, blocks: blocks)
    }

    /// Same β0 and FC1-activation markers as `NetworkArchitecture.groupSummary`.
    static func seLabel(_ g: BlockGroup) -> String {
        let markers = (g.seBetaInit == .zero ? " β0" : "") + NetworkArchitecture.seActivationMarker(g)
        switch g.seStyle {
        case .none: return "no-SE" + markers
        case .attenuateOnly: return "SE/\(g.seReductionRatio)" + markers
        case .scaleAndBias: return "SE+/\(g.seReductionRatio)" + markers
        }
    }

    /// The add marker of every branch joining at `insertion` (at most one:
    /// `validate()` refuses a shared insertion point).
    func addSections(after insertion: EngramInsertion) -> [Section] {
        (arch.engram?.branches ?? []).filter { $0.insertion == insertion }.map { branch in
            Section(id: Self.addSectionID(branch.name), role: .engramAdd,
                    lines: [Line(text: "⊕ \(branch.name): h + α·W_V e", style: .title)],
                    parameterCount: nil, channels: nil, blocks: nil)
        }
    }

    static func addSectionID(_ name: String) -> String { "engram.\(name).add" }

    func featureSkipSection() -> Section {
        let destinations = [
            arch.featureSkipToPolicyHead ? "policy" : nil,
            arch.featureSkipToValueHead ? "value" : nil,
            arch.featureSkipToFinalBlock ? "finalBlock" : nil,
        ].compactMap { $0 }.joined(separator: ",")
        // compress_conv_bn_relu adds a real fusion node (its params);
        // concat_direct adds none (the routed consumers widen in place).
        let compress = breakdown.featureSkip
        let detail = compress > 0 ? "\(compress.formatted(.number)) params" : "+\(arch.featureSkipSourceChannels)ch"
        let fusionActivation = arch.hasActivationSite(.featureSkip) ? " · \(arch.featureSkipActivation.rawValue)" : ""
        return Section(
            id: "feature_skip", role: .featureSkip,
            lines: [Line(text: "⤳ skip \(arch.featureSkipSource.rawValue) → [\(destinations)] · "
                         + "\(arch.featureSkipFusion.rawValue)\(fusionActivation) (\(detail))", style: .title)],
            parameterCount: compress > 0 ? compress : nil, channels: nil, blocks: nil)
    }

    // MARK: Heads

    func policySection() -> Section {
        var lines = [Line(text: "policy · \(arch.policyHeadStyle.rawValue)", style: .title)]
        if arch.hasActivationSite(.policyHead) {
            lines.append(Line(text: "\(arch.policyHeadInputChannels) → K=\(arch.policyPreConvChannels) · "
                              + "\(arch.policyHeadActivation.rawValue)", style: .body))
        }
        lines.append(Line(text: "→ \(arch.policySize) logits", style: .body))
        if arch.policyHeadFinalInit != .he {
            lines.append(Line(text: "◆ init: final \(arch.policyHeadFinalInit.rawValue)", style: .nonStandardInit))
        }
        return Self.section(id: "policy", role: .head, lines: lines, parameterCount: breakdown.policy, channels: nil, blocks: nil)
    }

    func valueSection() -> Section {
        var lines = [
            Line(text: "value · \(arch.valueHeadStyle.rawValue)", style: .title),
            Line(text: "\(arch.valueHeadInputChannels) → \(arch.valueHeadConvChannels)ch · "
                 + "\(arch.valueHeadConvActivation.rawValue)", style: .body),
            Line(text: "→ FC\(arch.valueHeadHiddenUnits) · \(arch.valueHeadFC1HiddenActivation.rawValue)", style: .body),
            Line(text: "→ \(arch.valueHeadClasses) \(arch.valueHeadClasses == 3 ? "(W/D/L)" : "(scalar)")", style: .body),
        ]
        if arch.valueHeadFinalInit != .he {
            lines.append(Line(text: "◆ init: final \(arch.valueHeadFinalInit.rawValue)", style: .nonStandardInit))
        }
        if arch.valueHeadDrawPrior != NetworkArchitecture.standardValueHeadDrawPrior {
            lines.append(Line(text: "◆ init: draw p \(String(format: "%.3g", arch.valueHeadDrawPrior))",
                              style: .nonStandardInit))
        }
        return Self.section(id: "value", role: .head, lines: lines, parameterCount: breakdown.value, channels: nil, blocks: nil)
    }

    // MARK: Engram

    func engramBranches() throws -> [ArchitectureDescription.EngramBranchDescription] {
        guard let engram = arch.engram else { return [] }
        return try engram.branches.enumerated().map { index, branch in
            try engramBranch(index: index, branch: branch)
        }
    }

    func engramBranch(index: Int, branch: EngramBranch) throws -> ArchitectureDescription.EngramBranchDescription {
        let channels = try arch.engramTrunkChannels(at: branch.insertion, branch: index, name: branch.name)
        let counts = try arch.checkedEngramParameterCount(branch: index)
        let joinedWidth = try NetworkArchitecture.checkedSum(branch.heads.map(\.width), quantity: "the parameter count")
        var heads: [ArchitectureDescription.EngramHeadRow] = []
        var lines = [
            Line(text: "engram \(branch.name) · \(insertionText(branch.insertion))", style: .title),
            Line(text: "trunk \(channels)ch · \(branch.placement.rawValue)", style: .body),
        ]
        for (setIndex, entry) in branch.featureSets.enumerated() {
            let layout = try entry.hash.layout()
            lines.append(Line(text: "set \(setIndex): \(entry.featureSet.rawValue)", style: .body))
            lines.append(Line(text: "  hash \(entry.hash.algorithm.rawValue) · seed \(entry.hash.seed)", style: .body))
            for (headInSet, head) in entry.hash.heads.enumerated() {
                let elements = try NetworkArchitecture.checkedProduct([head.rows, head.width], quantity: "the parameter count")
                let field = layout.heads[headInSet]
                let row = ArchitectureDescription.EngramHeadRow(
                    featureSet: entry.featureSet, featureSetIndex: setIndex, globalHead: heads.count,
                    headInFeatureSet: headInSet, rows: head.rows, width: head.width, tableElements: elements,
                    hashWord: field.word, bitOffset: field.bitOffset, bitCount: field.bitCount)
                lines.append(Line(text: "  table\(row.globalHead): \(head.rows.formatted(.number)) × \(head.width)",
                                  style: .body))
                heads.append(row)
            }
        }
        lines.append(Line(text: "tables \(tableInitText(branch.tableInit)) · \(storageText(branch.storage))", style: .body))
        lines.append(Line(text: "W_V \(joinedWidth) → \(channels) · init \(branch.valueInit.logToken)", style: .body))
        if branch.gate.hasKeyProjection {
            lines.append(Line(text: "W_K \(joinedWidth) → \(channels) · init \(branch.keyInit.rawValue)", style: .body))
            lines.append(Line(text: "gate \(branch.gate.rawValue)", style: .body))
            lines.append(Line(text: "α = σ(RMSNorm(h)·RMSNorm(k)/√C)", style: .body))
        } else {
            lines.append(Line(text: "gate \(branch.gate.rawValue): α = 1 (no W_K)", style: .body))
        }
        lines.append(Line(text: "tables \(counts.tables.formatted(.number)) · W_V \(counts.value.formatted(.number))"
                          + (branch.gate.hasKeyProjection ? " · W_K \(counts.key.formatted(.number))" : ""),
                          style: .body))
        let section = Self.section(id: "engram.\(branch.name)", role: .engramBranch, lines: lines,
                                   parameterCount: counts.total, channels: nil, blocks: nil)
        return ArchitectureDescription.EngramBranchDescription(
            branchIndex: index, name: branch.name, section: section, addSectionID: Self.addSectionID(branch.name),
            trunkChannels: channels, joinedWidth: joinedWidth, counts: counts, heads: heads,
            gateReadsTrunk: branch.gate.hasKeyProjection)
    }

    /// `after stem` / `after block k (group g)`: k 0-based (the file's
    /// `block_index`), g 1-based as Build New Model numbers its groups.
    func insertionText(_ insertion: EngramInsertion) -> String {
        switch insertion {
        case .afterStem:
            return "after stem"
        case .afterBlock(let block):
            let group = groupRanges.firstIndex { $0.contains(block) }.map { " (group \($0 + 1))" } ?? ""
            return "after block \(block)\(group)"
        }
    }

    func tableInitText(_ tableInit: EngramTableInit) -> String {
        switch tableInit {
        case .normal(let std): return "normal(std=\(std))"
        case .zero: return "zero"
        }
    }

    /// The storage token with the dtype the tables take in the graph.
    func storageText(_ storage: EngramStorage) -> String {
        "\(storage.rawValue) (\(storage.tableDataType(modelComputeDataType: arch.computeDataType).rawValue))"
    }
}
