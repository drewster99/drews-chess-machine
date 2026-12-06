//
//  ArchitectureDescriptionTests.swift
//  DrewsChessMachineTests
//
//  `ArchitectureDescription` (MODEL_STRUCTURE_VIEW_PLAN.md phase 1): the
//  sections add up to the parameter count, group parts split exactly where
//  an Engram branch joins inside a group (with the shared per-block-range
//  formula), and Engram branches carry their feature sets, heads, bit
//  fields, projections and gate.
//

import XCTest
@testable import DrewsChessMachine

final class ArchitectureDescriptionTests: XCTestCase {

    private typealias F = StructureViewFixtures

    private func sectionIDs(_ description: ArchitectureDescription) -> [String] {
        description.trunk.map(\.id)
    }

    // MARK: Counts

    func testEveryPresetsSectionsAddUpToItsParameterCount() throws {
        for preset in NetworkArchitecture.Preset.allCases {
            let arch = NetworkArchitecture.preset(preset)
            let description = try ArchitectureDescription.make(for: arch)
            XCTAssertEqual(description.total, arch.parameterCount, "\(preset)")
            let sum = description.allSections.compactMap(\.parameterCount).reduce(0, +)
            XCTAssertEqual(sum, arch.parameterCount, "\(preset)")
            XCTAssertTrue(description.engramBranches.isEmpty, "\(preset)")
        }
    }

    func testEngramSectionsAddUpToTheParameterCount() throws {
        let arch = F.staircase(with: [F.branch(name: "a", insertion: .afterStem),
                                      F.twoSetBranch(name: "b", insertion: .afterBlock(index: 4))])
        let description = try ArchitectureDescription.make(for: arch)
        XCTAssertEqual(description.allSections.compactMap(\.parameterCount).reduce(0, +), arch.parameterCount)
        let breakdown = arch.parameterCountBreakdown
        XCTAssertEqual(description.engramBranches.map(\.counts.tables).reduce(0, +), breakdown.engram.tables)
        XCTAssertEqual(description.engramBranches.map(\.counts.value).reduce(0, +), breakdown.engram.value)
        XCTAssertEqual(description.engramBranches.map(\.counts.key).reduce(0, +), breakdown.engram.key)
    }

    /// Every split of every group of a width staircase whose last block
    /// also reads the final-block feature skip: the parts add up to the
    /// group's count in the breakdown.
    func testGroupPartsAddUpToTheGroupForEverySplit() throws {
        var arch = F.staircase()
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .concatDirect
        arch.featureSkipToFinalBlock = true
        try arch.validate()
        let perGroup = arch.parameterCountBreakdown.perGroup
        for (groupIndex, group) in arch.blockGroups.enumerated() {
            XCTAssertEqual(try arch.checkedGroupBlocksParameterCount(groupIndex: groupIndex, localBlocks: 0..<group.count),
                           perGroup[groupIndex])
            for split in 1..<group.count {
                let head = try arch.checkedGroupBlocksParameterCount(groupIndex: groupIndex, localBlocks: 0..<split)
                let tail = try arch.checkedGroupBlocksParameterCount(groupIndex: groupIndex, localBlocks: split..<group.count)
                XCTAssertEqual(head + tail, perGroup[groupIndex], "group \(groupIndex) split at \(split)")
            }
            XCTAssertEqual(try arch.checkedGroupBlocksParameterCount(groupIndex: groupIndex, localBlocks: 1..<1), 0)
        }
    }

    // MARK: Trunk order

    func testNoEngramGroupTitleStatesItsBlocks() throws {
        let arch = NetworkArchitecture.preset(.v4_5block_7x7)
        let description = try ArchitectureDescription.make(for: arch)
        let expected = ["input", "stem", "group0.part0"] + (arch.hasTowerEndBN ? ["tower_end_bn"] : [])
        XCTAssertEqual(sectionIDs(description), expected)
        let group = arch.blockGroups[0]
        let part = try XCTUnwrap(description.trunk.first { $0.id == "group0.part0" })
        XCTAssertEqual(part.title, "×\(group.count) · @\(group.channels)ch · blocks 0–\(group.count - 1)")
        XCTAssertEqual(part.parameterCount, arch.parameterCountBreakdown.perGroup[0])
        XCTAssertEqual(part.lines.last?.style, .parameters)
    }

    func testBranchInsideAGroupSplitsIt() throws {
        let arch = F.currentPreset(with: [F.branch(insertion: .afterBlock(index: 2))])
        let description = try ArchitectureDescription.make(for: arch)
        let ids = sectionIDs(description)
        let first = try XCTUnwrap(ids.firstIndex(of: "group0.part0"))
        XCTAssertEqual(Array(ids[first...(first + 2)]), ["group0.part0", "engram.engram0.add", "group0.part1"])
        let parts = description.trunk.filter { $0.role == .blockGroup }
        XCTAssertEqual(parts.map(\.title).map { $0.components(separatedBy: " · ").last }, ["blocks 0–2", "blocks 3–4"])
        XCTAssertEqual(parts.compactMap(\.parameterCount).reduce(0, +), arch.parameterCountBreakdown.perGroup[0])
    }

    func testBranchAfterAGroupsLastBlockComesBeforeTheNextProjection() throws {
        let arch = F.staircase(with: [F.branch(insertion: .afterBlock(index: 2))])
        let ids = sectionIDs(try ArchitectureDescription.make(for: arch))
        let first = try XCTUnwrap(ids.firstIndex(of: "group0.part0"))
        XCTAssertEqual(Array(ids[first...(first + 3)]),
                       ["group0.part0", "engram.engram0.add", "projection1.part0", "group1.part0"])
    }

    /// The final-block feature skip widens the tower's last block: in a
    /// uniform tower that block alone gets a projection (its group splits
    /// before it); where it makes the block's input equal its width, the
    /// width change has no projection.
    func testFinalBlockFeatureSkipDecidesTheLastBlocksProjection() throws {
        var uniform = NetworkArchitecture.preset(.v4_5block_7x7)
        uniform.featureSkipSource = .stemOutput
        uniform.featureSkipFusion = .concatDirect
        uniform.featureSkipToFinalBlock = true
        let c = uniform.stemOutputChannels
        let uniformTrunk = try ArchitectureDescription.make(for: uniform).trunk
        let projections = uniformTrunk.filter { $0.role == .projection }
        XCTAssertEqual(projections.map(\.title), ["1×1 proj \(2 * c) → \(c)"])
        let parts = uniformTrunk.filter { $0.role == .blockGroup }
        XCTAssertEqual(parts.map { $0.title.components(separatedBy: " · ").last }, ["blocks 0–3", "block 4"])
        let projectionIndex = try XCTUnwrap(uniformTrunk.firstIndex { $0.role == .projection })
        XCTAssertEqual(uniformTrunk[projectionIndex + 1].id, "group0.part1")

        // Blocks 0–2 at 64 channels (so a 64-wide stem), then one final
        // block at 128 reading 64 + the 64-wide stem skip = 128: its input
        // equals its width, so the 64 → 128 step has no projection.
        var staircase = F.staircase()
        staircase.blockGroups[1].count = 1
        staircase.featureSkipSource = .stemOutput
        staircase.featureSkipFusion = .concatDirect
        staircase.featureSkipToFinalBlock = true
        let staircaseTrunk = try ArchitectureDescription.make(for: staircase).trunk
        XCTAssertTrue(staircaseTrunk.filter { $0.role == .projection }.isEmpty)
        XCTAssertEqual(try ArchitectureDescription.make(for: staircase).allSections.compactMap(\.parameterCount).reduce(0, +),
                       staircase.parameterCount)
    }

    func testBranchAfterTheStemComesBeforeTheFirstGroup() throws {
        let arch = F.currentPreset(with: [F.branch(insertion: .afterStem)])
        let description = try ArchitectureDescription.make(for: arch)
        XCTAssertEqual(Array(sectionIDs(description).prefix(4)), ["input", "stem", "engram.engram0.add", "group0.part0"])
        let branch = try XCTUnwrap(description.engramBranches.first)
        XCTAssertEqual(branch.section.title, "engram engram0 · after stem")
        XCTAssertEqual(branch.trunkChannels, arch.stemOutputChannels)
    }

    // MARK: Engram detail

    func testFeatureSetsHeadsAndBitFieldsMatchTheHashLayout() throws {
        let branch = F.twoSetBranch()
        let arch = F.currentPreset(with: [branch])
        let described = try XCTUnwrap(try ArchitectureDescription.make(for: arch).engramBranches.first)
        XCTAssertEqual(described.heads.map(\.globalHead), [0, 1, 2])
        XCTAssertEqual(described.heads.map(\.featureSetIndex), [0, 0, 1])
        XCTAssertEqual(described.heads.map(\.headInFeatureSet), [0, 1, 0])
        XCTAssertEqual(described.joinedWidth, 10)
        var expected: [EngramHashLayout.HeadField] = []
        for entry in branch.featureSets {
            expected.append(contentsOf: try entry.hash.layout().heads)
        }
        XCTAssertEqual(described.heads.map(\.hashWord), expected.map(\.word))
        XCTAssertEqual(described.heads.map(\.bitOffset), expected.map(\.bitOffset))
        XCTAssertEqual(described.heads.map(\.bitCount), expected.map(\.bitCount))
        XCTAssertEqual(described.heads.map(\.tableElements), [(1 << 12) * 4, (1 << 11) * 4, (1 << 8) * 2])
        let text = described.section.lines.map(\.text)
        XCTAssertTrue(text.contains("set 1: patch3x3_knight_squares"), "\(text)")
        XCTAssertTrue(text.contains("  table2: 256 × 2"), "\(text)")
        XCTAssertTrue(text.contains { $0.hasPrefix("W_K 10 → ") }, "\(text)")
        XCTAssertTrue(described.gateReadsTrunk)
    }

    func testGateNoneHasNoKeyProjection() throws {
        let arch = F.currentPreset(with: [F.branch(gate: .none)])
        let described = try XCTUnwrap(try ArchitectureDescription.make(for: arch).engramBranches.first)
        XCTAssertEqual(described.counts.key, 0)
        XCTAssertFalse(described.gateReadsTrunk)
        XCTAssertFalse(described.section.lines.contains { $0.text.hasPrefix("W_K") })
        XCTAssertTrue(described.section.lines.contains { $0.text == "gate none: α = 1 (no W_K)" })
    }

    func testDerivedSeedIsShownAsFromInitSeed() throws {
        let arch = F.currentPreset(with: [F.branch(seed: .derivedFromModelInitSeed)])
        let described = try XCTUnwrap(try ArchitectureDescription.make(for: arch).engramBranches.first)
        XCTAssertTrue(described.section.lines.contains { $0.text.hasSuffix("seed from-init-seed") })
    }

    func testNormalValueInitIsStated() throws {
        let arch = F.currentPreset(with: [F.branch(valueInit: .normal(std: 0.02))])
        let described = try XCTUnwrap(try ArchitectureDescription.make(for: arch).engramBranches.first)
        XCTAssertTrue(described.section.lines.contains { $0.text.hasSuffix("init normal(std=0.02)") })
    }

    // MARK: Refusal

    func testAnArchitectureValidateRefusesIsNotDescribed() {
        let arch = F.currentPreset(with: [F.branch(insertion: .afterBlock(index: 99))])
        XCTAssertThrowsError(try ArchitectureDescription.make(for: arch)) { error in
            XCTAssertTrue(error is NetworkArchitectureError, "\(error)")
        }
    }
}
