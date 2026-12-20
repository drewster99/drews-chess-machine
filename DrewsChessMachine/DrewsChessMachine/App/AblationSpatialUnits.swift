import Darwin
import Foundation

/// Which squares of a site an R6 spatial unit removes
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R6): one rank, one
/// file or one square, of every channel or of one channel.
///
/// Ranks are mover-relative: rank 1 is the side to move's back rank. The
/// encoder flips the board vertically for Black (`BoardEncoder.encoderSquare`),
/// so a fixed tensor row is a fixed mover-relative rank for both sides; an
/// absolute rank would be two different tensor rows, one per side, and could
/// not be cut by one mask. Files are never mirrored, so a file is the same for
/// both sides. A square is named in the mover's frame as White sees it
/// (`sqe1` is file e of the mover's back rank). One pass mixes both sides to
/// move; the summary's `side_to_move` cells split it (`AblationSummary.Kind`).
struct AblationSpatialCut: Hashable, Sendable, Codable {
    enum Squares: Hashable, Sendable {
        /// Mover-relative rank 1…8.
        case rank(Int)
        /// File 0…7 (a…h).
        case file(Int)
        /// File 0…7 and mover-relative rank 1…8.
        case square(file: Int, rank: Int)
    }

    let squares: Squares
    /// The one channel removed on those squares; nil removes every channel
    /// (at the input site: every per-square plane, `InputPlane.Fill`).
    let channel: Int?

    static let fileLetters: [Character] = Array("abcdefgh")

    /// The cut's own name: `rank1`, `filea`, `sqe1`.
    var squaresName: String {
        switch squares {
        case .rank(let rank): return "rank\(rank)"
        case .file(let file): return "file\(Self.fileLetters[file])"
        case .square(let file, let rank): return "sq\(Self.fileLetters[file])\(rank)"
        }
    }

    /// The encoder-frame squares (tensor row × 8 + column) the cut removes,
    /// in increasing order. Mover-relative rank m is White's absolute row
    /// 8 − m, mapped through the encoder's own square mapping with White's
    /// perspective (the mover's frame "as White sees it"), so the unit's
    /// squares can never be converted differently from the board planes.
    var encoderSquares: [Int] {
        func square(file: Int, rank: Int) -> Int {
            let mapped = BoardEncoder.encoderSquare(row: 8 - rank, col: file, perspective: .white)
            return mapped.row * ChessNetwork.boardSize + mapped.col
        }
        let all = 0..<ChessNetwork.boardSize
        switch squares {
        case .rank(let rank): return all.map { square(file: $0, rank: rank) }.sorted()
        case .file(let file): return all.map { square(file: file, rank: $0 + 1) }.sorted()
        case .square(let file, let rank): return [square(file: file, rank: rank)]
        }
    }

    // MARK: Codable (`units.jsonl`'s `spatial`, read back by the browser)

    private enum CodingKeys: String, CodingKey {
        case cut, rank, file, channel
    }

    enum DecodeError: Error, LocalizedError {
        case invalid(String)
        var errorDescription: String? {
            switch self {
            case .invalid(let detail): return "spatial unit: \(detail)"
            }
        }
    }

    init(squares: Squares, channel: Int?) {
        self.squares = squares
        self.channel = channel
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let cut = try container.decode(String.self, forKey: .cut)
        channel = try container.decodeIfPresent(Int.self, forKey: .channel)
        func rank() throws -> Int {
            let value = try container.decode(Int.self, forKey: .rank)
            guard (1...8).contains(value) else { throw DecodeError.invalid("rank \(value) is not 1-8") }
            return value
        }
        func file() throws -> Int {
            let letter = try container.decode(String.self, forKey: .file)
            guard letter.count == 1, let first = letter.first, let index = Self.fileLetters.firstIndex(of: first) else {
                throw DecodeError.invalid("file '\(letter)' is not a-h")
            }
            return index
        }
        switch cut {
        case "rank": squares = .rank(try rank())
        case "file": squares = .file(try file())
        case "square": squares = .square(file: try file(), rank: try rank())
        default: throw DecodeError.invalid("cut '\(cut)' is not rank, file or square")
        }
        if let channel, channel < 0 { throw DecodeError.invalid("channel \(channel) is negative") }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch squares {
        case .rank(let rank):
            try container.encode("rank", forKey: .cut)
            try container.encode(rank, forKey: .rank)
        case .file(let file):
            try container.encode("file", forKey: .cut)
            try container.encode(String(Self.fileLetters[file]), forKey: .file)
        case .square(let file, let rank):
            try container.encode("square", forKey: .cut)
            try container.encode(String(Self.fileLetters[file]), forKey: .file)
            try container.encode(rank, forKey: .rank)
        }
        if let channel { try container.encode(channel, forKey: .channel) } else { try container.encodeNil(forKey: .channel) }
    }
}

/// R6's units and their selection grammar
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R6). Per site that
/// takes a spatial select (`AblationSiteID.interventionRefusal(.spatialSelect)`
/// is nil, channel layout): `<site>.rank<1-8>`, `<site>.file<a-h>`,
/// `<site>.sq<a1-h8>` (every channel), and on a channel site (`ch` units)
/// `<site>.ch<c>.rank<m>` / `.file<f>` (one channel). A map holds channel
/// units or spatial units, never both: a spatial map's networks take a keep
/// per unit and square (`AblationIntervention.spatialSelect`), and each site's
/// intact pass is that network's.
enum AblationSpatialUnits {
    /// Every spatial unit of `sites`, in run order: per site (build order),
    /// ranks 1-8, files a-h, squares by rank then file, then (channel sites)
    /// each channel's ranks and files.
    static func units(of sites: [AblationSite]) -> [AblationMapCLI.Unit] {
        var units: [AblationMapCLI.Unit] = []
        for site in sites.sorted(by: { $0.id < $1.id })
        where site.layout == .channels && site.id.interventionRefusal(.spatialSelect) == nil {
            let refusal = site.id.meanRefusal
            func add(_ squares: AblationSpatialCut.Squares, channel: Int?) {
                let cut = AblationSpatialCut(squares: squares, channel: channel)
                let channelPart = channel.map { "\(site.unitName($0).dropFirst(site.id.description.count + 1))." } ?? ""
                units.append(AblationMapCLI.Unit(spatial: cut, site: site.id,
                                                 name: "\(site.id).\(channelPart)\(cut.squaresName)", meanRefusal: refusal))
            }
            for rank in 1...8 { add(.rank(rank), channel: nil) }
            for file in 0..<8 { add(.file(file), channel: nil) }
            for rank in 1...8 { for file in 0..<8 { add(.square(file: file, rank: rank), channel: nil) } }
            // Channel cuts on channel sites only: an input plane's own cut
            // (`input.plane005.rank1`) is never offered — the whole-board
            // planes cannot take one, and the per-square planes are cut
            // together by the every-channel units.
            guard site.id.unitPrefix == "ch", site.id != .inputPlanes else { continue }
            for channel in 0..<site.unitCount {
                for rank in 1...8 { add(.rank(rank), channel: channel) }
                for file in 0..<8 { add(.file(file), channel: channel) }
            }
        }
        return units
    }

    /// The keyword for every spatial unit without a channel (the R6 map).
    static let keyword = "spatial"

    /// The last component naming a site's channel cuts: `<site>.channelcuts`
    /// (every channel's ranks and files) and `<site>.channelcuts<k>` (the k
    /// costliest channels' by a channel map, expanded before the grammar
    /// runs: `AblationChannelCutSelection`).
    static let channelCutsKeyword = "channelcuts"

    /// The site `item` names every channel's cuts of (`<site>.channelcuts`),
    /// or nil.
    static func channelCutsSite(_ item: String) -> String? {
        guard let dot = item.lastIndex(of: "."), item[item.index(after: dot)...] == channelCutsKeyword else { return nil }
        let site = String(item[..<dot])
        return site.isEmpty ? nil : site
    }

    /// Whether a selection item (without its `-`) names spatial units: the
    /// keyword, an item whose last component is a rank, file or square
    /// cut (`rank1`, `rank*`, `filee`, `sqe*`, …), or a site's channel cuts
    /// (`channelcuts`, `channelcuts16`). No channel unit's name ends that way
    /// (their last components are `ch042`, `u007`, `plane03`, `e0012`,
    /// Engram group names; an Engram group of one of these names stays the
    /// group, `AblationMapCLI.namesSpatialUnits`), so the two grammars never
    /// overlap.
    static func isSpatialItem(_ item: String) -> Bool {
        if item == keyword || channelCutsSite(item) != nil || AblationChannelCutSelection.costliestItem(item) != nil {
            return true
        }
        guard let last = item.split(separator: ".", omittingEmptySubsequences: false).last else { return false }
        func rest(after prefix: String, in allowed: String) -> Bool {
            guard last.hasPrefix(prefix) else { return false }
            let tail = last.dropFirst(prefix.count)
            return !tail.isEmpty && tail.allSatisfy { allowed.contains($0) }
        }
        return rest(after: "rank", in: "12345678*") || rest(after: "file", in: "abcdefgh*")
            || rest(after: "sq", in: "abcdefgh12345678*")
    }

    /// The spatial units of `spatial` one item names: the keyword (every
    /// unit without a channel), a site's every channel cut
    /// (`block2.state.channelcuts`), an exact name, or a pattern whose `*`
    /// matches within one name component (`block2.state.rank*`,
    /// `block2.state.ch*.file*`); a pattern matches a name with the same
    /// number of components. A `channelcuts<k>` item names nothing here (it
    /// is expanded first, `AblationChannelCutSelection.expand`).
    static func units(named item: String, in spatial: [AblationMapCLI.Unit]) -> [AblationMapCLI.Unit] {
        if item == keyword { return spatial.filter { $0.spatial?.channel == nil } }
        if let site = channelCutsSite(item) {
            return spatial.filter { $0.site.description == site && $0.spatial?.channel != nil }
        }
        guard item.contains("*") else { return spatial.filter { $0.name == item } }
        let pattern = item.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        return spatial.filter { unit in
            let parts = unit.name.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
            guard parts.count == pattern.count else { return false }
            return zip(pattern, parts).allSatisfy { fnmatch($0.0, $0.1, 0) == 0 }
        }
    }

    /// The units a cut without a channel removes at its squares: every unit,
    /// except at the input site, where only the `.perSquare` planes are cut
    /// (a broadcast or constant plane is one value for the whole board,
    /// `InputPlane.Fill`). The one rule the mask and the 3D view's colouring,
    /// selection and picking share. `planes` is the model's input planes
    /// (read only at the input site).
    static func unitsCutOnEveryChannel(site: AblationSiteID, unitCount: Int, planes: [InputPlane]) -> [Int] {
        guard site == .inputPlanes else { return Array(0..<unitCount) }
        return planes.indices.filter { $0 < unitCount && planes[$0].fill == .perSquare }
    }

    /// The keep feed of a spatial select (`[units, 8, 8]`, 1 kept, 0
    /// removed) that removes every unit of `units` (all of `site`'s, all
    /// spatial). A cut of every channel at the input site removes only the
    /// `.perSquare` planes on its squares: a broadcast or constant plane
    /// holds one number for the whole board and is left whole (F1; the
    /// network refuses a keep that cuts one, `ChessNetwork.addAblationFeeds`).
    static func keep(removing units: [AblationMapCLI.Unit], site: AblationSite,
                     encoding: InputEncoding) throws -> [Float] {
        let squaresPerUnit = ChessNetwork.boardSize * ChessNetwork.boardSize
        guard site.intervention == .spatialSelect, site.layout == .channels,
              site.keepElementCount == site.unitCount * squaresPerUnit else {
            throw AblationError.passFailed("site \(site.id) is not a spatial select over channels")
        }
        var keep = [Float](repeating: 1, count: site.keepElementCount)
        for unit in units {
            guard unit.site == site.id, let cut = unit.spatial else {
                throw AblationError.passFailed("\(unit.name) is not a spatial unit of \(site.id)")
            }
            let channels: [Int]
            if let channel = cut.channel {
                guard channel < site.unitCount, site.id != .inputPlanes else {
                    throw AblationError.passFailed("\(unit.name): channel \(channel) is not a channel of \(site.id)")
                }
                channels = [channel]
            } else {
                guard site.id != .inputPlanes || encoding.planes.count == site.unitCount else {
                    throw AblationError.passFailed("the input site has \(site.unitCount) planes, \(encoding.rawValue) \(encoding.planes.count)")
                }
                channels = unitsCutOnEveryChannel(site: site.id, unitCount: site.unitCount, planes: encoding.planes)
            }
            for channel in channels {
                for square in cut.encoderSquares { keep[channel * squaresPerUnit + square] = 0 }
            }
        }
        return keep
    }
}
