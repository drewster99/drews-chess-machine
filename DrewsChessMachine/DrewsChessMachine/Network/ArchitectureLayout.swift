//
//  ArchitectureLayout.swift
//  DrewsChessMachine
//
//  Where everything in a structure diagram goes
//  (`documentation/plans-active/MODEL_STRUCTURE_VIEW_PLAN.md`): the geometry
//  of an `ArchitectureDescription`, shared by the SwiftUI diagram
//  (`ArchitectureDiagramView`) and the HTML page's SVG
//  (`ModelStructureHTML`). Renderers map roles to colors and fonts and draw
//  the frames and polylines given here; neither decides a position, so the
//  two drawings are the same drawing.
//

import CoreGraphics
import Foundation

/// The diagram of one architecture: boxes (each with its text lines) and
/// connectors, in a canvas of `size` points, origin top-left.
///
/// Columns: the trunk (input → stem → groups → tower-end BN → feature skip)
/// runs down a central column with boxes as wide as their channel count
/// (so a width staircase is visible), the policy and value heads sit side by
/// side under it, and each Engram branch sits in a column to the right,
/// vertically centred on its add marker unless that would overlap the branch
/// above (then pushed down), joined to the marker by an arrowed elbow and,
/// when its gate reads the trunk, fed by a dashed connector from the trunk
/// just above the marker. The total line sits under everything.
struct ArchitectureLayout: Equatable, Sendable {

    /// How a box is drawn.
    enum BoxRole: Equatable, Sendable {
        case plain
        case blockGroup
        case projection
        case featureSkip
        case engramAdd
        case engramBranch
        case head
        /// The Σ line: text only, no outline.
        case total

        init(_ role: ArchitectureDescription.SectionRole) {
            switch role {
            case .plain: self = .plain
            case .blockGroup: self = .blockGroup
            case .projection: self = .projection
            case .featureSkip: self = .featureSkip
            case .engramAdd: self = .engramAdd
            case .engramBranch: self = .engramBranch
            case .head: self = .head
            }
        }

        /// A one-line marker drawn as a capsule.
        var isMarker: Bool {
            switch self {
            case .projection, .featureSkip, .engramAdd: return true
            case .plain, .blockGroup, .engramBranch, .head, .total: return false
            }
        }
    }

    struct Box: Equatable, Sendable {
        /// The section's id (`ArchitectureDescription.Section.id`), or
        /// `total`.
        let id: String
        let role: BoxRole
        let frame: CGRect
        let lines: [ArchitectureDescription.Line]
    }

    enum ConnectorRole: Equatable, Sendable {
        /// Between consecutive trunk boxes.
        case trunk
        /// From the trunk's last box to a head.
        case head
        /// From an Engram branch to its add marker (arrowed).
        case engramValue
        /// From the trunk above an add marker into the branch whose gate
        /// reads it (dashed, arrowed).
        case engramGateInput

        var endsWithArrow: Bool {
            switch self {
            case .engramValue, .engramGateInput: return true
            case .trunk, .head: return false
            }
        }

        var isDashed: Bool { self == .engramGateInput }
    }

    struct Connector: Equatable, Sendable {
        let role: ConnectorRole
        /// At least two points; drawn as straight segments.
        let points: [CGPoint]
        /// The filled triangle at the last point, pointing along the last
        /// segment (`Metrics.arrowLength`), when the role ends with an arrow;
        /// empty otherwise.
        let arrowhead: [CGPoint]

        init(role: ConnectorRole, points: [CGPoint]) {
            self.role = role
            self.points = points
            if role.endsWithArrow, points.count >= 2 {
                arrowhead = Self.arrowhead(from: points[points.count - 2], tip: points[points.count - 1])
            } else {
                arrowhead = []
            }
        }

        /// The triangle's three corners: the tip, then the two barbs.
        static func arrowhead(from: CGPoint, tip: CGPoint) -> [CGPoint] {
            let length = Metrics.arrowLength
            let angle = atan2(tip.y - from.y, tip.x - from.x)
            return [tip] + [angle - Metrics.arrowSpread, angle + Metrics.arrowSpread].map { barb in
                CGPoint(x: tip.x - length * cos(barb), y: tip.y - length * sin(barb))
            }
        }
    }

    /// The fixed metrics every renderer draws with (monospaced text, so a
    /// line's width is estimated from its length).
    enum Metrics {
        static let lineHeight: CGFloat = 13
        /// Above and below a box's lines.
        static let verticalPadding: CGFloat = 5
        /// Left and right of a box's lines.
        static let horizontalPadding: CGFloat = 8
        /// A marker's padding above and below its line.
        static let markerVerticalPadding: CGFloat = 2.5
        /// The gap a trunk connector spans.
        static let connectorLength: CGFloat = 10
        /// A trunk box's width: `minimum + channels / scale × scaled`.
        static let trunkMinimumWidth: CGFloat = 90
        static let trunkScaledWidth: CGFloat = 230
        static let headWidth: CGFloat = 175
        static let headGap: CGFloat = 16
        /// Between the trunk column and the Engram column.
        static let engramColumnGap: CGFloat = 56
        static let engramWidth: CGFloat = 320
        /// Between two Engram branch boxes.
        static let engramBranchGap: CGFloat = 12
        /// Above the total line.
        static let totalGap: CGFloat = 14
        /// The estimated width of one monospaced character at the diagram's
        /// font size; used to size markers and to tell a renderer when a
        /// line must be compressed to fit its box.
        static let characterWidth: CGFloat = 6.3
        /// A box's corner radius; a marker's is half its height (a capsule).
        static let boxCornerRadius: CGFloat = 6
        static let markerCornerRadius: CGFloat = (lineHeight + 2 * markerVerticalPadding) / 2
        /// Above a box's first line (and below its last): a marker's and the
        /// total line's padding, or a box's. Every renderer places lines
        /// with this.
        static func verticalPadding(for role: BoxRole) -> CGFloat {
            role.isMarker || role == .total ? markerVerticalPadding : verticalPadding
        }
        /// An arrowhead's length and the half-angle of its barbs.
        static let arrowLength: CGFloat = 6
        static let arrowSpread: CGFloat = .pi / 7
        /// The trunk column: wide enough for the widest trunk box and for
        /// the two heads side by side.
        static let trunkColumnWidth: CGFloat = max(trunkMinimumWidth + trunkScaledWidth, 2 * headWidth + headGap)
    }

    let size: CGSize
    let boxes: [Box]
    let connectors: [Connector]

    /// The estimated drawn width of `text` (`Metrics.characterWidth` per
    /// character).
    static func estimatedWidth(of text: String) -> CGFloat {
        CGFloat(text.count) * Metrics.characterWidth
    }

    /// The layout of `architecture`, which must pass `validate()`.
    static func make(for architecture: NetworkArchitecture) throws -> ArchitectureLayout {
        make(for: try ArchitectureDescription.make(for: architecture))
    }

    static func make(for description: ArchitectureDescription) -> ArchitectureLayout {
        typealias M = Metrics
        let centerX = M.trunkColumnWidth / 2
        var boxes: [Box] = []
        var connectors: [Connector] = []

        // Trunk.
        var y: CGFloat = 0
        var trunkFrames: [String: CGRect] = [:]
        var previous: CGRect?
        for section in description.trunk {
            let role = BoxRole(section.role)
            if let previous {
                y += M.connectorLength
                connectors.append(Connector(role: .trunk, points: [CGPoint(x: centerX, y: previous.maxY),
                                                                   CGPoint(x: centerX, y: y)]))
            }
            let width = trunkWidth(section, role: role, scale: description.channelScale)
            let frame = CGRect(x: centerX - width / 2, y: y, width: width, height: height(of: section.lines, role: role))
            boxes.append(Box(id: section.id, role: role, frame: frame, lines: section.lines))
            trunkFrames[section.id] = frame
            previous = frame
            y = frame.maxY
        }

        // Heads, side by side under the trunk, joined by an elbow each.
        let trunkBottom = y
        let headTop = trunkBottom + 2 * M.connectorLength
        let headsWidth = CGFloat(description.heads.count) * M.headWidth
            + CGFloat(max(0, description.heads.count - 1)) * M.headGap
        var headX = centerX - headsWidth / 2
        var contentBottom = trunkBottom
        for section in description.heads {
            let frame = CGRect(x: headX, y: headTop, width: M.headWidth, height: height(of: section.lines, role: .head))
            boxes.append(Box(id: section.id, role: .head, frame: frame, lines: section.lines))
            connectors.append(Connector(role: .head, points: [
                CGPoint(x: centerX, y: trunkBottom),
                CGPoint(x: centerX, y: trunkBottom + M.connectorLength),
                CGPoint(x: frame.midX, y: trunkBottom + M.connectorLength),
                CGPoint(x: frame.midX, y: headTop),
            ]))
            headX += M.headWidth + M.headGap
            contentBottom = max(contentBottom, frame.maxY)
        }

        // Engram branches, in the order their add markers come down the
        // trunk, each below the one before.
        let columnX = M.trunkColumnWidth + M.engramColumnGap
        var nextFreeY: CGFloat = 0
        let ordered = description.engramBranches.compactMap { branch -> (ArchitectureDescription.EngramBranchDescription, CGRect)? in
            guard let add = trunkFrames[branch.addSectionID] else { return nil }
            return (branch, add)
        }.sorted { $0.1.minY < $1.1.minY }
        // Each branch's connectors turn at their own x (gate connectors in
        // the gutter's left half, value connectors in its right half, the
        // first branch nearest the trunk), so two branches never share a
        // vertical segment.
        let lanes = CGFloat(ordered.count + 1)
        for (order, (branch, add)) in ordered.enumerated() {
            let lane = CGFloat(order + 1) / lanes
            let gateElbowX = M.trunkColumnWidth + M.engramColumnGap / 2 * lane
            let valueElbowX = M.trunkColumnWidth + M.engramColumnGap / 2 * (1 + lane)
            let height = height(of: branch.section.lines, role: .engramBranch)
            let top = max(add.midY - height / 2, nextFreeY, 0)
            let frame = CGRect(x: columnX, y: top, width: M.engramWidth, height: height)
            boxes.append(Box(id: branch.section.id, role: .engramBranch, frame: frame, lines: branch.section.lines))
            // The value arrow leaves the branch at the marker's height when
            // the box spans it, else as close as the box allows.
            let exitY = min(max(add.midY, frame.minY + M.lineHeight), frame.maxY - M.lineHeight)
            connectors.append(Connector(role: .engramValue, points: [
                CGPoint(x: frame.minX, y: exitY),
                CGPoint(x: valueElbowX, y: exitY),
                CGPoint(x: valueElbowX, y: add.midY),
                CGPoint(x: add.maxX, y: add.midY),
            ]))
            if branch.gateReadsTrunk {
                // From the middle of the trunk connector above the marker.
                let tapY = add.minY - M.connectorLength / 2
                let entryY = frame.minY + M.lineHeight / 2 + M.verticalPadding
                connectors.append(Connector(role: .engramGateInput, points: [
                    CGPoint(x: centerX, y: tapY),
                    CGPoint(x: gateElbowX, y: tapY),
                    CGPoint(x: gateElbowX, y: entryY),
                    CGPoint(x: frame.minX, y: entryY),
                ]))
            }
            nextFreeY = frame.maxY + M.engramBranchGap
            contentBottom = max(contentBottom, frame.maxY)
        }

        // The total, under everything.
        let totalLine = ArchitectureDescription.Line(text: description.totalLine, style: .title)
        let totalFrame = CGRect(x: 0, y: contentBottom + M.totalGap, width: M.trunkColumnWidth,
                                height: M.lineHeight + 2 * M.verticalPadding(for: .total))
        boxes.append(Box(id: "total", role: .total, frame: totalFrame, lines: [totalLine]))

        let width = ordered.isEmpty ? M.trunkColumnWidth : columnX + M.engramWidth
        return ArchitectureLayout(size: CGSize(width: width, height: totalFrame.maxY), boxes: boxes,
                                  connectors: connectors)
    }

    /// A trunk box's width: proportional to its channels; a marker as wide
    /// as its text (within the column).
    private static func trunkWidth(_ section: ArchitectureDescription.Section, role: BoxRole, scale: Int) -> CGFloat {
        typealias M = Metrics
        if role.isMarker {
            let text = section.lines.map { estimatedWidth(of: $0.text) }.max() ?? 0
            return min(text + 2 * M.horizontalPadding, M.trunkColumnWidth)
        }
        // Every trunk section that is not a marker states its width
        // (`ArchitectureDescription`'s builder): a missing one is a defect.
        guard let channels = section.channels else {
            preconditionFailure("ArchitectureLayout: trunk section \(section.id) states no channels")
        }
        return M.trunkMinimumWidth + CGFloat(channels) / CGFloat(max(1, scale)) * M.trunkScaledWidth
    }

    private static func height(of lines: [ArchitectureDescription.Line], role: BoxRole) -> CGFloat {
        CGFloat(lines.count) * Metrics.lineHeight + 2 * Metrics.verticalPadding(for: role)
    }
}
