//
//  BuildNewModelEngramRenderTests.swift
//  DrewsChessMachineTests
//
//  The Engram editor under the live Build New Model screen
//  (MODEL_STRUCTURE_VIEW_PLAN.md phase 5): removing a branch, a feature set
//  or a head redraws without trapping, and leaves exactly the others —
//  SwiftUI evaluates a removed row's views once more after its draft has
//  left the model (see `BuildNewModelGroupRemovalRenderTests`).
//

import AppKit
import SwiftUI
import XCTest
@testable import DrewsChessMachine

@MainActor
final class BuildNewModelEngramRenderTests: XCTestCase {

    private typealias F = StructureViewFixtures

    private func settle(_ host: NSView) {
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        host.layoutSubtreeIfNeeded()
    }

    /// Hosts the screen on `model`, runs `edit`, lets the screen redraw.
    private func host(_ model: BuildNewModelModel, edit: (BuildNewModelModel) -> Void) {
        let view = BuildNewModelView(model: model, onBuild: { _ in }, onCancel: {})
        let host = NSHostingView(rootView: view.frame(width: 1000, height: 8000))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1000, height: 8000),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.orderFrontRegardless()
        defer {
            window.orderOut(nil)
            window.contentView = nil
        }
        settle(host)
        edit(model)
        settle(host)
    }

    private func twoBranchModel() -> BuildNewModelModel {
        BuildNewModelModel(NamedArchitecture(label: "test", architecture: F.currentPreset(with: [
            F.twoSetBranch(name: "a", insertion: .afterBlock(index: 0)),
            F.branch(name: "b", insertion: .afterBlock(index: 2)),
        ])))
    }

    func testRemovingTheFirstBranchKeepsTheSecond() {
        let model = twoBranchModel()
        host(model) { $0.removeEngramBranch($0.engramBranchDrafts[0]) }
        XCTAssertEqual(model.architecture.engram?.branches.map(\.name), ["b"])
    }

    func testRemovingAFeatureSetKeepsTheOther() {
        let model = twoBranchModel()
        host(model) { model in
            let branch = model.engramBranchDrafts[0]
            branch.removeFeatureSet(branch.featureSets[0])
        }
        XCTAssertEqual(model.architecture.engram?.branches.first?.featureSets.map(\.featureSet), [.patch3x3KnightSquares])
    }

    /// The first head of a two-head set is removed under the screen; the
    /// second (a distinct width) is the one left.
    func testRemovingAHeadKeepsTheOtherHead() {
        let model = twoBranchModel()
        host(model) { model in
            let featureSet = model.engramBranchDrafts[0].featureSets[0]
            featureSet.removeHead(featureSet.heads[0])
        }
        XCTAssertEqual(model.architecture.engram?.branches.first?.featureSets.first?.hash.heads,
                       [EngramHead(rows: 1 << 11, width: 4)])
    }

    /// A removed branch's draft, written after the screen redrew (as a
    /// retained binding would), changes nothing in the model.
    func testWritingARemovedBranchsDraftChangesNothing() {
        let model = twoBranchModel()
        let removed = model.engramBranchDrafts[0]
        host(model) { $0.removeEngramBranch(removed) }
        let before = model.architecture
        removed.name = "orphan"
        removed.insertionBlockIndex = 99
        removed.featureSets[0].heads[0].width = 1
        XCTAssertEqual(model.architecture, before)
    }

    func testAddingABranchUnderTheScreenGivesAValidModel() {
        let model = BuildNewModelModel(NamedArchitecture(label: "test", architecture: .preset(.v4_5block_7x7)))
        host(model) { $0.appendEngramBranch() }
        XCTAssertEqual(model.architecture.engram?.branches.count, 1)
        XCTAssertNil(model.validationError)
    }
}
