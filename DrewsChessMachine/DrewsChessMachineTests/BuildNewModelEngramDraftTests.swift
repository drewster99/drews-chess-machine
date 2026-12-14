//
//  BuildNewModelEngramDraftTests.swift
//  DrewsChessMachineTests
//
//  The Build New Model Engram editor's model (MODEL_STRUCTURE_VIEW_PLAN.md
//  phase 5): loaded branches round-trip through the drafts, a new branch is
//  the documented first-experiment branch at a free insertion point, a seed
//  that does not parse blocks Build, an insertion the tower lost is kept and
//  named, and the feature-set / head lists keep at least one entry.
//

import XCTest
@testable import DrewsChessMachine

@MainActor
final class BuildNewModelEngramDraftTests: XCTestCase {

    private typealias F = StructureViewFixtures

    private func model(_ arch: NetworkArchitecture) -> BuildNewModelModel {
        BuildNewModelModel(NamedArchitecture(label: "test", architecture: arch))
    }

    func testLoadedBranchesRoundTripThroughTheDrafts() {
        let arch = F.currentPreset(with: [
            F.branch(name: "a", insertion: .afterStem, valueInit: .normal(std: 0.02), seed: .derivedFromModelInitSeed),
            F.twoSetBranch(name: "b", insertion: .afterBlock(index: 3)),
            F.branch(name: "c", insertion: .afterBlock(index: 4), gate: .none, valueInit: .standard),
        ])
        let built = model(arch)
        XCTAssertEqual(built.architecture.engram, arch.engram)
        XCTAssertNil(built.validationError)
        let reloaded = model(.preset(.v4_5block_7x7))
        XCTAssertNil(reloaded.architecture.engram)
        reloaded.load(NamedArchitecture(label: "again", architecture: arch))
        XCTAssertEqual(reloaded.architecture.engram, arch.engram)
    }

    func testATableInitOfZeroRoundTrips() {
        var branch = F.branch()
        branch.tableInit = .zero
        let arch = F.currentPreset(with: [branch])
        XCTAssertEqual(model(arch).architecture.engram, arch.engram)
    }

    func testANewBranchIsTheDocumentedBranchAtAFreeInsertionPoint() throws {
        let built = model(.preset(.v4_5block_7x7))
        built.appendEngramBranch()
        built.appendEngramBranch()
        let branches = try XCTUnwrap(built.architecture.engram?.branches)
        XCTAssertEqual(branches.map(\.name), ["engram0", "engram1"])
        XCTAssertEqual(branches.map(\.insertion), [.afterBlock(index: 0), .afterBlock(index: 1)])
        XCTAssertEqual(branches[0], EngramBranchDraft.documentedFirstBranch(name: "engram0", insertion: .afterBlock(index: 0)))
        let first = branches[0]
        XCTAssertEqual(first.featureSets.map(\.featureSet), [.patch3x3Square])
        XCTAssertEqual(first.heads, Array(repeating: EngramHead(rows: 1 << 20, width: 32), count: 3))
        XCTAssertEqual(first.featureSets[0].hash.seed, .derivedFromModelInitSeed)
        XCTAssertEqual(first.tableInit, .normal(std: 1 / Float(32).squareRoot()))
        XCTAssertEqual(first.valueInit, .zero)
        XCTAssertEqual(first.gate, .keyValueDot)
        XCTAssertNil(built.validationError)
        XCTAssertNotNil(built.buildRequest)
    }

    /// With every insertion point taken (each block and the stem), Add
    /// adds nothing rather than a branch sharing a point.
    func testAddIsRefusedWhenEveryInsertionPointIsTaken() {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        let built = model(arch)
        for _ in 0..<3 {
            built.appendEngramBranch()
        }
        XCTAssertEqual(built.engramBranchDrafts.map(\.insertion), [.afterBlock(index: 0), .afterBlock(index: 1), .afterStem])
        XCTAssertNil(built.freeEngramInsertion)
        built.appendEngramBranch()
        XCTAssertEqual(built.engramBranchDrafts.count, 3)
    }

    func testRemovingTheLastBranchLeavesNoEngram() {
        let built = model(.preset(.v4_5block_7x7))
        built.appendEngramBranch()
        built.removeEngramBranch(built.engramBranchDrafts[0])
        XCTAssertNil(built.architecture.engram)
        XCTAssertNil(built.validationError)
    }

    func testASeedThatDoesNotParseBlocksBuildAndKeepsTheLastValidSeed() throws {
        let built = model(.preset(.v4_5block_7x7))
        built.appendEngramBranch()
        let featureSet = built.engramBranchDrafts[0].featureSets[0]
        featureSet.seedMode = .stated
        featureSet.seedText = "-5"
        XCTAssertEqual(featureSet.seedEntry.isInvalid, true)
        XCTAssertTrue(try XCTUnwrap(built.validationError).contains("seed"))
        XCTAssertNil(built.buildRequest)
        XCTAssertEqual(built.architecture.engram?.branches[0].featureSets[0].hash.seed, .derivedFromModelInitSeed)
        featureSet.seedText = "18446744073709551615"
        XCTAssertEqual(built.architecture.engram?.branches[0].featureSets[0].hash.seed, .stated(UInt64.max))
        XCTAssertNil(built.validationError)
        featureSet.seedMode = .derivedFromInitSeed
        XCTAssertEqual(built.architecture.engram?.branches[0].featureSets[0].hash.seed, .derivedFromModelInitSeed)
    }

    func testAnInsertionTheTowerLostIsKeptAndNamed() throws {
        let built = model(F.currentPreset(with: [F.branch(insertion: .afterBlock(index: 4))]))
        XCTAssertNil(built.validationError)
        XCTAssertEqual(built.engramInsertionCaption(.afterBlock(index: 4)), "block 4 is in group 1")
        built.blockGroupDrafts[0].group.count = 3
        XCTAssertEqual(built.architecture.engram?.branches[0].insertion, .afterBlock(index: 4))
        XCTAssertNotNil(built.validationError)
        XCTAssertEqual(built.engramInsertionCaption(.afterBlock(index: 4)), "out of range: the tower has 3 blocks")
        XCTAssertEqual(built.engramInsertionCaption(.afterStem), "the stem's output")
    }

    func testFeatureSetsAndHeadsKeepAtLeastOne() {
        let draft = EngramBranchDraft(F.branch())
        // Appending adds the unused sets in declaration order until none is
        // left; one more append changes nothing.
        let allSets = EngramBranchFeatureSet.allCases
        for _ in 1..<allSets.count {
            draft.appendFeatureSet()
        }
        XCTAssertEqual(draft.featureSets.map(\.featureSet), allSets)
        XCTAssertEqual(draft.featureSets[1].seedEntry, .derivedFromInitSeed)
        XCTAssertEqual(draft.featureSets[1].heads.map(\.head), draft.featureSets[0].heads.map(\.head))
        XCTAssertTrue(draft.unusedFeatureSets.isEmpty)
        draft.appendFeatureSet()
        XCTAssertEqual(draft.featureSets.count, allSets.count)
        for featureSet in draft.featureSets {
            draft.removeFeatureSet(featureSet)
        }
        XCTAssertEqual(draft.featureSets.count, 1)

        let heads = draft.featureSets[0]
        heads.appendHead()
        XCTAssertEqual(heads.heads.count, 3)
        for head in heads.heads {
            heads.removeHead(head)
        }
        XCTAssertEqual(heads.heads.count, 1)
    }

    func testValueAndTableInitsComposeTheirStds() {
        let draft = EngramBranchDraft(F.branch())
        draft.valueInitKind = .normal
        draft.valueInitStd = 0.02
        draft.tableInitStyle = .zero
        XCTAssertEqual(draft.branch.valueInit, .normal(std: 0.02))
        XCTAssertEqual(draft.branch.tableInit, .zero)
        draft.tableInitStyle = .normal
        XCTAssertEqual(draft.branch.tableInit, .normal(std: 0.25))
    }

    func testRowChoicesAreEveryIndexablePowerOfTwo() {
        let choices = EngramHeadDraft.rowChoices(for: .splitmix64BitSlice, including: 1 << 20)
        XCTAssertEqual(choices.first, 2)
        XCTAssertEqual(choices.last, 1 << 31)
        XCTAssertEqual(choices.count, 31)
        XCTAssertEqual(EngramHeadDraft.rowChoices(for: .splitmix64BitSlice, including: 3).last, 3)
        XCTAssertEqual(EngramHeadDraft.rowsLabel(1 << 20), "2^20 = \((1 << 20).formatted(.number))")
    }
}
