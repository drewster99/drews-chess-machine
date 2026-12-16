import Foundation
import simd

/// The 3D view's scene (`NETWORK_INSIGHT_PLAN.md` R9): one instance per
/// activation element of every site the network has a tensor for, placed in
/// space, and the mapping between an instance and the unit it belongs to.
/// Pure: no Metal, no SwiftUI, so the layout and the picking rules are
/// tested without a GPU (`Network3DSceneModelTests`).
///
/// Layout. The forward path runs along +x, one slot per trunk site in build
/// order. A channel site is a card standing across the path: its channels
/// are 8×8 tiles in a grid (tile columns along z, tile rows down y), each
/// tile one channel's board in the encoder frame (tensor row 0 at the top,
/// so row 7, the mover's back rank, is the tile's bottom row). A hidden-unit
/// site is one row of units along z. An Engram site is a side slab: a card
/// laid beside the trunk card of the slot it was inserted at (the branch's
/// rows, value projection and gate side by side along +z), so the branch
/// reads as leaving the trunk there.
///
/// Instance order is the readback's: sites in build order, then unit, then
/// square (`unit × squares + square`, `ActivationStatistics`), so per-element
/// statistics map onto instances without a second layout. Instance IDs in
/// the renderer's ID buffer are these indices, so a pick is an index lookup.
struct Network3DSceneModel: Sendable {
    /// What one site's instances are drawn as.
    enum SlabKind: Sendable, Equatable {
        /// `[units, 8, 8]` on the trunk or a head: a card of 8×8 tiles.
        case channels
        /// `[units]`: a row of units.
        case hiddenUnits
        /// An Engram branch's site: a card beside the trunk.
        case engramSide
    }

    /// One site's block of instances.
    struct Slab: Sendable, Equatable {
        let site: AblationSiteID
        let kind: SlabKind
        let units: Int
        /// 64 on a channel or Engram site, 1 on a hidden-unit site.
        let squaresPerUnit: Int
        /// The index of the site's first instance.
        let firstInstance: Int
        /// Tiles per row of the card (units per row on a hidden-unit site).
        let tileColumns: Int
        /// The card's centre.
        let centre: SIMD3<Float>

        var instanceCount: Int { units * squaresPerUnit }
        var instances: Range<Int> { firstInstance..<(firstInstance + instanceCount) }
    }

    /// One activation element: a unit of a site, at an encoder-frame square
    /// (tensor row × 8 + column) on a site with squares.
    struct Element: Sendable, Equatable, Hashable {
        let slab: Int
        let unit: Int
        /// nil on a hidden-unit site.
        let square: Int?
    }

    /// What a click selects: the unit the shown quantity is defined on
    /// (R9: "clicking selects the unit that quantity is defined on").
    enum Pick: Sendable, Equatable {
        /// One unit (a channel, a hidden unit) of a site.
        case unit(site: AblationSiteID, index: Int)
        /// One square of a site, across all its channels (R6's square units).
        case square(site: AblationSiteID, encoderSquare: Int)
    }

    /// What one value of a quantity covers.
    enum Granularity: Sendable, Equatable {
        /// One value per unit, shared by every square of a channel.
        case unit
        /// One value per square of a site, shared by all its channels.
        case squareAcrossChannels
        /// One value per unit and square.
        case element
    }

    /// Which instances are shown.
    enum Slice: Sendable, Equatable, Hashable {
        case everything
        /// Unit `index` of every site (a site with fewer units shows none).
        case channel(Int)
        /// Encoder-frame square `index` of every site with squares; hidden
        /// units have no square and are hidden.
        case square(Int)

        /// Whether the slice shows `unit`'s element at `square` (nil on a
        /// hidden-unit site): the one slice rule.
        func shows(unit: Int, square: Int?) -> Bool {
            switch self {
            case .everything: return true
            case .channel(let channel): return unit == channel
            case .square(let only): return square == only
            }
        }
    }

    enum SceneError: Error, LocalizedError, Equatable {
        case shape(site: String, shape: [Int])
        case engramBeforeTrunk(String)
        case empty

        var errorDescription: String? {
            switch self {
            case .shape(let site, let shape):
                return "site \(site) has shape \(shape), neither [units, 8, 8] nor [units]"
            case .engramBeforeTrunk(let site):
                return "Engram site \(site) comes before any trunk site, so it has no slot to sit beside"
            case .empty:
                return "the network has no site with a tensor to draw"
            }
        }
    }

    /// Distance between neighbouring squares, and between tiles (8 squares
    /// and a one-square gap).
    static let tilePitch = 9
    /// Distance between neighbouring trunk slots along the path: wide
    /// enough to see between the cards from an oblique view.
    static let slotPitch: Float = 20
    /// Gap between a trunk card and the side slabs beside it.
    static let sideGap: Float = 12

    let slabs: [Slab]
    let instanceCount: Int
    /// Sites of the network that have no tensor of their own (a whole SE
    /// module, `AblationSiteID.hasUnitTensor`), named in the caption.
    let undrawnSites: [AblationSiteID]
    /// Every instance's centre, in instance order.
    let positions: [SIMD3<Float>]
    let boundsMinimum: SIMD3<Float>
    let boundsMaximum: SIMD3<Float>
    /// The model's input planes: which of them a square cut removes.
    let inputPlanes: [InputPlane]

    var boundsRadius: Float { simd_length(boundsMaximum - boundsMinimum) / 2 }

    /// The scene of `entries` (a model's sites in build order, the glossary's
    /// `networkEntries`): every site with a tensor, sized by the entry's
    /// shape; `inputPlanes` are the model's (`InputEncoding.planes`).
    init(entries: [AblationSiteGlossaryEntry], inputPlanes: [InputPlane]) throws {
        try self.init(sites: entries.map { ($0.site, $0.shape) }, inputPlanes: inputPlanes)
    }

    init(sites: [(id: AblationSiteID, shape: [Int])], inputPlanes: [InputPlane]) throws {
        var slabs: [Slab] = []
        var undrawn: [AblationSiteID] = []
        var next = 0
        var slot = -1
        // The z extent already taken beside the current slot's trunk card.
        var sideEdge: Float = 0
        for (site, shape) in sites {
            guard site.hasUnitTensor else {
                undrawn.append(site)
                continue
            }
            let board = ChessNetwork.boardSize
            let kind: SlabKind
            let squares: Int
            switch shape.count {
            case 3 where shape[1] == board && shape[2] == board && shape[0] > 0:
                kind = site.isEngram ? .engramSide : .channels
                squares = board * board
            case 1 where shape[0] > 0:
                kind = .hiddenUnits
                squares = 1
            default:
                throw SceneError.shape(site: site.description, shape: shape)
            }
            let units = shape[0]
            let columns = kind == .hiddenUnits ? units : Self.tileColumns(units: units)
            let size = Self.extent(kind: kind, units: units, columns: columns)
            let centre: SIMD3<Float>
            if kind == .engramSide {
                guard slot >= 0 else { throw SceneError.engramBeforeTrunk(site.description) }
                centre = SIMD3(Float(slot) * Self.slotPitch, 0, sideEdge + Self.sideGap + size.z / 2)
                sideEdge += Self.sideGap + size.z
            } else {
                slot += 1
                centre = SIMD3(Float(slot) * Self.slotPitch, 0, 0)
                sideEdge = size.z / 2
            }
            slabs.append(Slab(site: site, kind: kind, units: units, squaresPerUnit: squares, firstInstance: next,
                              tileColumns: columns, centre: centre))
            next += units * squares
        }
        guard !slabs.isEmpty else { throw SceneError.empty }
        var positions: [SIMD3<Float>] = []
        positions.reserveCapacity(next)
        for slab in slabs {
            for unit in 0..<slab.units {
                for square in 0..<slab.squaresPerUnit {
                    positions.append(Self.position(slab: slab, unit: unit, square: slab.squaresPerUnit == 1 ? nil : square))
                }
            }
        }
        var low = positions[0], high = positions[0]
        for position in positions {
            low = simd_min(low, position)
            high = simd_max(high, position)
        }
        self.slabs = slabs
        self.instanceCount = next
        self.undrawnSites = undrawn
        self.positions = positions
        self.inputPlanes = inputPlanes
        // Half a cube beyond the outermost centres.
        boundsMinimum = low - SIMD3(repeating: 0.5)
        boundsMaximum = high + SIMD3(repeating: 0.5)
    }

    /// Tiles per row of a card: about twice as wide as tall (16 × 8 for 128
    /// channels), never more than the units.
    static func tileColumns(units: Int) -> Int {
        min(units, Int((Double(2 * units)).squareRoot().rounded(.up)))
    }

    /// A slab's size (y: height, z: width; x: one cube).
    private static func extent(kind: SlabKind, units: Int, columns: Int) -> SIMD3<Float> {
        guard kind != .hiddenUnits else { return SIMD3(1, 1, Float(units)) }
        let rows = (units + columns - 1) / columns
        return SIMD3(1, Float(rows * tilePitch - 1), Float(columns * tilePitch - 1))
    }

    /// The centre of `unit`'s element at `square` (nil on a hidden-unit
    /// site) in `slab`.
    ///
    /// Columns run toward −z: the overview looks at the cards' +x faces
    /// (`Network3DCamera.overview`, eye on the +x, +z side), where −z is to
    /// the viewer's right. So a tile reads as the Board tab draws a board —
    /// file a (tensor column 0) on the left — and channels and hidden units
    /// count left to right.
    static func position(slab: Slab, unit: Int, square: Int?) -> SIMD3<Float> {
        guard let square else {
            return slab.centre + SIMD3(0, 0, Float(slab.units - 1) / 2 - Float(unit))
        }
        let size = extent(kind: slab.kind, units: slab.units, columns: slab.tileColumns)
        let board = ChessNetwork.boardSize
        let z = (size.z - 1) / 2 - Float((unit % slab.tileColumns) * tilePitch + square % board)
        let y = (size.y - 1) / 2 - Float((unit / slab.tileColumns) * tilePitch + square / board)
        return slab.centre + SIMD3(0, y, z)
    }

    // MARK: - Instances and elements

    /// The element instance `index` draws, or nil outside the scene (the
    /// ID buffer's background).
    func element(atInstance index: Int) -> Element? {
        guard index >= 0, index < instanceCount else { return nil }
        // Binary search for the last slab starting at or before `index`.
        var low = 0, high = slabs.count - 1
        while low < high {
            let middle = (low + high + 1) / 2
            if slabs[middle].firstInstance <= index { low = middle } else { high = middle - 1 }
        }
        let slab = slabs[low]
        let offset = index - slab.firstInstance
        return Element(slab: low, unit: offset / slab.squaresPerUnit,
                       square: slab.squaresPerUnit == 1 ? nil : offset % slab.squaresPerUnit)
    }

    /// The instance drawing `element`, or nil for an element the scene does
    /// not have.
    func instance(of element: Element) -> Int? {
        guard slabs.indices.contains(element.slab) else { return nil }
        let slab = slabs[element.slab]
        guard (0..<slab.units).contains(element.unit) else { return nil }
        switch element.square {
        case nil:
            guard slab.squaresPerUnit == 1 else { return nil }
            return slab.firstInstance + element.unit
        case let square?:
            guard slab.squaresPerUnit > 1, (0..<slab.squaresPerUnit).contains(square) else { return nil }
            return slab.firstInstance + element.unit * slab.squaresPerUnit + square
        }
    }

    /// The slab of `site` (its `description`), or nil when the scene has none.
    func slabIndex(site: String) -> Int? {
        slabs.firstIndex { $0.site.description == site }
    }

    /// What a click on instance `index` selects under `granularity`: the
    /// unit for per-unit and per-element quantities, the square for R6's
    /// per-square cost; nil for the background and for a site without
    /// squares under a per-square quantity.
    func pick(instance index: Int, granularity: Granularity) -> Pick? {
        guard let element = element(atInstance: index) else { return nil }
        let site = slabs[element.slab].site
        switch granularity {
        case .unit, .element:
            return .unit(site: site, index: element.unit)
        case .squareAcrossChannels:
            guard let square = element.square, unitsCutOnEveryChannel(slab: element.slab).contains(element.unit) else { return nil }
            return .square(site: site, encoderSquare: square)
        }
    }

    /// The units of slab `slab` a square cut without a channel removes
    /// (`AblationSpatialUnits.unitsCutOnEveryChannel`, the mask's own rule).
    func unitsCutOnEveryChannel(slab: Int) -> [Int] {
        AblationSpatialUnits.unitsCutOnEveryChannel(site: slabs[slab].site, unitCount: slabs[slab].units, planes: inputPlanes)
    }
}

extension AblationSiteID {
    /// Whether the site belongs to an Engram branch (drawn beside the trunk).
    var isEngram: Bool {
        switch self {
        case .engramRows, .engramContribution, .engramGate: return true
        default: return false
        }
    }
}
