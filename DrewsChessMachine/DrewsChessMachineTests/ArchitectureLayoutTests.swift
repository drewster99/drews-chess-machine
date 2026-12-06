//
//  ArchitectureLayoutTests.swift
//  DrewsChessMachineTests
//
//  `ArchitectureLayout` (MODEL_STRUCTURE_VIEW_PLAN.md phase 1), the geometry
//  the SwiftUI diagram and the HTML page both draw: no box overlaps another,
//  connectors start and end on what they join, Engram branches sit in their
//  own column in trunk order without overlapping, and the canvas holds
//  everything.
//

import CoreGraphics
import XCTest
@testable import DrewsChessMachine

final class ArchitectureLayoutTests: XCTestCase {

    private typealias F = StructureViewFixtures
    private typealias M = ArchitectureLayout.Metrics

    private func layouts() throws -> [(String, ArchitectureLayout)] {
        var result: [(String, ArchitectureLayout)] = try NetworkArchitecture.Preset.allCases.map { preset in
            (preset.rawValue, try ArchitectureLayout.make(for: .preset(preset)))
        }
        result.append(("after stem + mid group", try ArchitectureLayout.make(for: F.staircase(with: [
            F.branch(name: "a", insertion: .afterStem), F.twoSetBranch(name: "b", insertion: .afterBlock(index: 4)),
        ]))))
        result.append(("adjacent blocks", try ArchitectureLayout.make(for: F.currentPreset(with: [
            F.twoSetBranch(name: "a", insertion: .afterBlock(index: 0)),
            F.twoSetBranch(name: "b", insertion: .afterBlock(index: 1)),
            F.branch(name: "c", insertion: .afterBlock(index: 2), gate: .none),
        ]))))
        return result
    }

    /// True when `point` lies on `rect`'s outline.
    private func isOnEdge(_ point: CGPoint, of rect: CGRect) -> Bool {
        let tolerance: CGFloat = 0.001
        let withinX = point.x >= rect.minX - tolerance && point.x <= rect.maxX + tolerance
        let withinY = point.y >= rect.minY - tolerance && point.y <= rect.maxY + tolerance
        let onVertical = abs(point.x - rect.minX) < tolerance || abs(point.x - rect.maxX) < tolerance
        let onHorizontal = abs(point.y - rect.minY) < tolerance || abs(point.y - rect.maxY) < tolerance
        return withinX && withinY && (onVertical || onHorizontal)
    }

    func testNoTwoBoxesOverlap() throws {
        for (name, layout) in try layouts() {
            for (i, a) in layout.boxes.enumerated() {
                for b in layout.boxes[(i + 1)...] {
                    let overlap = a.frame.intersection(b.frame)
                    XCTAssertTrue(overlap.isNull || overlap.width < 0.001 || overlap.height < 0.001,
                                  "\(name): \(a.id) overlaps \(b.id)")
                }
            }
        }
    }

    func testTheCanvasHoldsEveryBoxAndConnector() throws {
        for (name, layout) in try layouts() {
            let canvas = CGRect(origin: .zero, size: layout.size)
            for box in layout.boxes {
                XCTAssertTrue(canvas.insetBy(dx: -0.001, dy: -0.001).contains(box.frame), "\(name): \(box.id)")
            }
            for connector in layout.connectors {
                XCTAssertGreaterThanOrEqual(connector.points.count, 2)
                for point in connector.points {
                    XCTAssertTrue(canvas.insetBy(dx: -0.001, dy: -0.001).contains(point), "\(name): \(connector.role)")
                }
            }
        }
    }

    /// Trunk and head connectors start and end on box outlines; a value
    /// connector runs from its branch's left edge to its add marker; a gate
    /// connector ends on its branch's left edge.
    func testConnectorsJoinWhatTheyConnect() throws {
        for (name, layout) in try layouts() {
            let frames = layout.boxes.map(\.frame)
            for connector in layout.connectors {
                guard let first = connector.points.first, let last = connector.points.last else { continue }
                switch connector.role {
                case .trunk, .head, .engramValue:
                    XCTAssertTrue(frames.contains { isOnEdge(first, of: $0) }, "\(name): \(connector.role) start")
                    XCTAssertTrue(frames.contains { isOnEdge(last, of: $0) }, "\(name): \(connector.role) end")
                case .engramGateInput:
                    XCTAssertEqual(first.x, M.trunkColumnWidth / 2, accuracy: 0.001)
                    let branches = layout.boxes.filter { $0.role == .engramBranch }.map(\.frame)
                    XCTAssertTrue(branches.contains { isOnEdge(last, of: $0) }, "\(name): gate end")
                }
            }
        }
    }

    func testEngramBranchesSitInTheirColumnInTrunkOrder() throws {
        let arch = F.currentPreset(with: [
            F.branch(name: "late", insertion: .afterBlock(index: 3)),
            F.twoSetBranch(name: "early", insertion: .afterBlock(index: 0)),
            F.twoSetBranch(name: "middle", insertion: .afterBlock(index: 1)),
        ])
        let layout = try ArchitectureLayout.make(for: arch)
        let branches = layout.boxes.filter { $0.role == .engramBranch }
        XCTAssertEqual(branches.map(\.id), ["engram.early", "engram.middle", "engram.late"])
        for box in branches {
            XCTAssertEqual(box.frame.minX, M.trunkColumnWidth + M.engramColumnGap, accuracy: 0.001)
            XCTAssertEqual(box.frame.width, M.engramWidth, accuracy: 0.001)
        }
        for (upper, lower) in zip(branches, branches.dropFirst()) {
            XCTAssertGreaterThanOrEqual(lower.frame.minY, upper.frame.maxY + M.engramBranchGap - 0.001)
        }
        XCTAssertEqual(layout.size.width, M.trunkColumnWidth + M.engramColumnGap + M.engramWidth, accuracy: 0.001)
        // One value connector per branch; gate connectors only for gates
        // that read the trunk (all three here).
        XCTAssertEqual(layout.connectors.filter { $0.role == .engramValue }.count, 3)
        XCTAssertEqual(layout.connectors.filter { $0.role == .engramGateInput }.count, 3)
    }

    /// Branches whose boxes are pushed below their add markers still never
    /// share a vertical connector segment.
    func testBranchConnectorsTurnAtDistinctPositions() throws {
        let arch = F.currentPreset(with: [
            F.twoSetBranch(name: "a", insertion: .afterBlock(index: 0)),
            F.twoSetBranch(name: "b", insertion: .afterBlock(index: 1)),
            F.twoSetBranch(name: "c", insertion: .afterBlock(index: 2)),
        ])
        let layout = try ArchitectureLayout.make(for: arch)
        let engramConnectors = layout.connectors.filter { $0.role == .engramValue || $0.role == .engramGateInput }
        let turnXs = engramConnectors.map { $0.points[1].x }
        XCTAssertEqual(Set(turnXs).count, turnXs.count, "\(turnXs)")
        for x in turnXs {
            XCTAssertGreaterThan(x, M.trunkColumnWidth)
            XCTAssertLessThan(x, M.trunkColumnWidth + M.engramColumnGap)
        }
    }

    /// Arrowed connectors carry a three-corner arrowhead whose tip is their
    /// last point; the others carry none.
    func testArrowheadsSitOnArrowedConnectorsOnly() throws {
        for (name, layout) in try layouts() {
            for connector in layout.connectors {
                if connector.role.endsWithArrow {
                    XCTAssertEqual(connector.arrowhead.count, 3, name)
                    XCTAssertEqual(connector.arrowhead.first, connector.points.last, name)
                } else {
                    XCTAssertTrue(connector.arrowhead.isEmpty, name)
                }
            }
        }
    }

    func testWithoutEngramTheCanvasIsTheTrunkColumn() throws {
        let layout = try ArchitectureLayout.make(for: .preset(.v4_5block_7x7))
        XCTAssertEqual(layout.size.width, M.trunkColumnWidth, accuracy: 0.001)
        XCTAssertFalse(layout.connectors.contains { $0.role == .engramValue || $0.role == .engramGateInput })
        XCTAssertEqual(layout.boxes.last?.role, .total)
    }

    func testTrunkBoxesScaleWithChannelsAndMarkersFitTheirText() throws {
        let layout = try ArchitectureLayout.make(for: F.staircase(with: [F.branch(insertion: .afterBlock(index: 1))]))
        let narrow = try XCTUnwrap(layout.boxes.first { $0.id == "group0.part0" })
        let wide = try XCTUnwrap(layout.boxes.first { $0.id == "group1.part0" })
        XCTAssertLessThan(narrow.frame.width, wide.frame.width)
        for marker in layout.boxes where marker.role.isMarker {
            let text = marker.lines.map { ArchitectureLayout.estimatedWidth(of: $0.text) }.max() ?? 0
            XCTAssertGreaterThanOrEqual(marker.frame.width + 0.001, min(text, M.trunkColumnWidth - 2 * M.horizontalPadding))
            XCTAssertEqual(marker.frame.midX, M.trunkColumnWidth / 2, accuracy: 0.001)
        }
    }
}
