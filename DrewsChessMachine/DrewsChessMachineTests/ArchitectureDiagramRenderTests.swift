//
//  ArchitectureDiagramRenderTests.swift
//  DrewsChessMachineTests
//
//  The SwiftUI structure diagram (MODEL_STRUCTURE_VIEW_PLAN.md phase 2)
//  hosted for real: it takes exactly the size its `ArchitectureLayout`
//  states — for a plain preset and for an architecture with Engram branches
//  in their own column — and an architecture `validate()` refuses shows the
//  refusal instead of a drawing.
//

import AppKit
import SwiftUI
import XCTest
@testable import DrewsChessMachine

@MainActor
final class ArchitectureDiagramRenderTests: XCTestCase {

    private typealias F = StructureViewFixtures

    /// The hosted view's fitting size after a layout pass.
    private func fittingSize(of architecture: NetworkArchitecture) -> NSSize {
        let host = NSHostingView(rootView: ArchitectureDiagramView(architecture: architecture))
        host.layoutSubtreeIfNeeded()
        return host.fittingSize
    }

    private func assertDrawnAtLayoutSize(_ architecture: NetworkArchitecture, _ name: String) throws {
        let layout = try ArchitectureLayout.make(for: architecture)
        let size = fittingSize(of: architecture)
        XCTAssertEqual(size.width, layout.size.width, accuracy: 1, name)
        XCTAssertEqual(size.height, layout.size.height, accuracy: 1, name)
    }

    func testEveryPresetIsDrawnAtItsLayoutSize() throws {
        for preset in NetworkArchitecture.Preset.allCases {
            try assertDrawnAtLayoutSize(.preset(preset), preset.rawValue)
        }
    }

    func testEngramBranchesWidenTheDrawing() throws {
        let arch = F.staircase(with: [F.branch(name: "a", insertion: .afterStem),
                                      F.twoSetBranch(name: "b", insertion: .afterBlock(index: 4))])
        try assertDrawnAtLayoutSize(arch, "engram")
        XCTAssertGreaterThan(fittingSize(of: arch).width,
                             fittingSize(of: .preset(.v4_5block_7x7)).width + ArchitectureLayout.Metrics.engramWidth)
    }

    func testARefusedArchitectureIsNotDrawn() throws {
        let refused = F.currentPreset(with: [F.branch(insertion: .afterBlock(index: 99))])
        XCTAssertThrowsError(try ArchitectureLayout.make(for: refused))
        // Drawn, the refusal is one line of text, far shorter than any
        // layout.
        XCTAssertLessThan(fittingSize(of: refused).height, ArchitectureLayout.Metrics.lineHeight * 4)
    }
}
