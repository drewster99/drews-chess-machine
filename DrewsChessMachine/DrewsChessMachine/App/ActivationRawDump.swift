import Accelerate
import CryptoKit
import Foundation
import MetalPerformanceShaders

/// F3's optional raw dump (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F3 "Raw dump"): the residual-stream sites' raw activations (stem, every
/// block's state, the tower) for the first N positions of the statistics
/// sample, for ad hoc work outside the app.
///
/// Each site is stored in its own dtype (bf16 on a bf16 model): the readback
/// returns the site's values widened to Float32 on the CPU, which is exact,
/// so narrowing them back is exact too, and the writer refuses any value
/// that would not survive the trip (a broken pass, never a rounding). A
/// dump in Float32 would double the size for no information; fp16 storage
/// only arises on an fp16 model, whose sites already hold fp16 values.
///
/// Layout of a dump folder:
/// - `<site>.bin`: rows × units × 8 × 8 values (a hidden-unit site never
///   appears: the residual stream is channels), little-endian, in the
///   readback's order: row-major over (row, unit, encoder-frame square), the
///   square index `rank × 8 + file` in the side-to-move frame. bf16 values are
///   the high 16 bits of the Float32 (NumPy:
///   `(np.fromfile(p, '<u2').astype('<u4') << 16).view('<f4')`), fp16 IEEE
///   half (`'<f2'`), fp32 `'<f4'`.
/// - `manifest.json` (written last, so a folder with one is complete): the
///   model and its SHA-256, the sample file and its SHA-256, the rows (the
///   sample's positions 0..<rows in its order), each site's dtype, shape,
///   byte count and SHA-256, the readback checks and the build.
enum ActivationRawDump {
    static let schema = 1
    static let manifestName = "manifest.json"
    /// The most positions one dump holds. Every site's values are kept in
    /// memory until written, as Float32 while reading (R-mxrv's 7 residual
    /// sites × 8,192 values × 4 B = 229,376 B per position) and then in their
    /// own dtype (114,688 B per position in bf16): this many is 2.1 GB +
    /// 1.1 GB at the peak. The plan's example, 2,000 positions, stores
    /// 219 MB.
    static let maximumPositions = 10_000

    enum DumpError: Error, LocalizedError, Equatable {
        case unsupportedDataType(String)
        case notExactlyRepresentable(site: String, index: Int, value: Float, elementType: String)
        case shape(String)

        var errorDescription: String? {
            switch self {
            case .unsupportedDataType(let detail): return "raw dump: unsupported site dtype \(detail)"
            case .notExactlyRepresentable(let site, let index, let value, let elementType):
                return "raw dump: \(site) value \(index) (\(value)) is not exactly a \(elementType); the readback is broken"
            case .shape(let detail): return "raw dump: \(detail)"
            }
        }
    }

    /// A site's stored dtype.
    enum ElementType: String, Codable, Sendable {
        case float32
        case bfloat16
        case float16

        /// The dtype a readback site is computed in.
        init(_ dataType: MPSDataType) throws {
            switch dataType {
            case .float32: self = .float32
            case .bFloat16: self = .bfloat16
            case .float16: self = .float16
            default: throw DumpError.unsupportedDataType("\(dataType.rawValue)")
            }
        }

        var bytesPerElement: Int {
            switch self {
            case .float32: return 4
            case .bfloat16, .float16: return 2
            }
        }
    }

    /// Whether `site` is in the residual stream the dump holds: the stem,
    /// a block's state, the tower (the plan's list; preact is a per-channel
    /// function of a state, so it is left out).
    static func isResidualStream(_ site: AblationSiteID) -> Bool {
        switch site {
        case .stem, .blockState, .tower: return true
        default: return false
        }
    }

    /// One site's file.
    struct SiteEntry: Codable, Equatable, Sendable {
        let site: String
        let file: String
        let elementType: ElementType
        /// `[rows, units, 8, 8]`.
        let shape: [Int]
        let bytes: Int
        let sha256: String

        enum CodingKeys: String, CodingKey {
            case site, file, shape, bytes, sha256
            case elementType = "element_type"
        }
    }

    /// The positions dumped.
    struct Rows: Codable, Equatable, Sendable {
        let samplePath: String
        let sampleSHA256: String
        let corpusID: String
        /// Positions in the sample file.
        let samplePositions: Int
        /// Rows dumped: the sample's positions 0..<count, in its order.
        let count: Int

        enum CodingKeys: String, CodingKey {
            case count
            case samplePath = "sample_path"
            case sampleSHA256 = "sample_sha256"
            case corpusID = "corpus_id"
            case samplePositions = "sample_positions"
        }
    }

    struct Manifest: Codable, Equatable, Sendable {
        let schema: Int
        let build: Int
        let git: String
        let model: ActivationStatsFile.ModelRef
        let rows: Rows
        let chunkPositions: Int
        let sites: [SiteEntry]
        /// Each site's readback network against production, in `sites`' order.
        let agreements: [ActivationStatsRun.Agreement]
        let seconds: Double

        enum CodingKeys: String, CodingKey {
            case schema, build, git, model, rows, sites, agreements, seconds
            case chunkPositions = "chunk_positions"
        }
    }

    /// One site's values to write: `rows × units × 64` Float32 values in the
    /// readback's order, and the dtype they were computed in.
    struct SiteValues {
        let site: AblationSiteID
        let units: Int
        let elementType: ElementType
        let values: [Float]
    }

    /// The file name of `site`'s values.
    static func fileName(site: String) -> String { "\(site).bin" }

    /// `values` as `elementType`'s little-endian bytes, exactly: throws when
    /// a value does not narrow to the type and back unchanged (bit for bit,
    /// so a −0 stays −0) or is not finite.
    static func encode(_ values: [Float], as elementType: ElementType, site: String) throws -> Data {
        try values.withUnsafeBufferPointer { try ActivationStatistics.requireFinite($0, what: "\(site) raw dump") }
        switch elementType {
        case .float32:
            return values.withUnsafeBytes { Data($0) }
        case .bfloat16:
            var narrowed = [UInt16](repeating: 0, count: values.count)
            for (index, value) in values.enumerated() {
                let bits = ChessNetwork.float32ToBFloat16Bits(value)
                guard ChessNetwork.bFloat16BitsToFloat32(bits).bitPattern == value.bitPattern else {
                    throw DumpError.notExactlyRepresentable(site: site, index: index, value: value,
                                                            elementType: elementType.rawValue)
                }
                narrowed[index] = bits
            }
            return narrowed.withUnsafeBytes { Data($0) }
        case .float16:
            var narrowed = [UInt16](repeating: 0, count: values.count)
            var widened = [Float](repeating: 0, count: values.count)
            try convertHalf(values, into: &narrowed, back: &widened)
            for index in values.indices where widened[index].bitPattern != values[index].bitPattern {
                throw DumpError.notExactlyRepresentable(site: site, index: index, value: values[index],
                                                        elementType: elementType.rawValue)
            }
            return narrowed.withUnsafeBytes { Data($0) }
        }
    }

    /// IEEE half narrowing and widening through vImage (the app's fp16
    /// conversion, `ChessNetwork.readFloats`).
    private static func convertHalf(_ values: [Float], into narrowed: inout [UInt16], back widened: inout [Float]) throws {
        guard !values.isEmpty else { return }
        var sourceValues = values
        let count = vImagePixelCount(values.count)
        var status = kvImageNoError
        sourceValues.withUnsafeMutableBufferPointer { source in
            narrowed.withUnsafeMutableBufferPointer { half in
                widened.withUnsafeMutableBufferPointer { wide in
                    var floats = vImage_Buffer(data: source.baseAddress, height: 1, width: count,
                                               rowBytes: values.count * MemoryLayout<Float>.size)
                    var halves = vImage_Buffer(data: half.baseAddress, height: 1, width: count,
                                               rowBytes: values.count * MemoryLayout<UInt16>.size)
                    var back = vImage_Buffer(data: wide.baseAddress, height: 1, width: count,
                                             rowBytes: values.count * MemoryLayout<Float>.size)
                    status = vImageConvert_PlanarFtoPlanar16F(&floats, &halves, vImage_Flags(kvImageNoFlags))
                    guard status == kvImageNoError else { return }
                    status = vImageConvert_Planar16FtoPlanarF(&halves, &back, vImage_Flags(kvImageNoFlags))
                }
            }
        }
        guard status == kvImageNoError else { throw DumpError.shape("vImage half conversion failed (\(status))") }
    }

    /// Writes a new dump folder at `folder` (refused if anything is there):
    /// each site's file, then the manifest `manifest` builds from the site
    /// entries. `rows` positions per site.
    static func write(folder: URL, sites: [SiteValues], rows: Int,
                      manifest: (_ entries: [SiteEntry]) -> Manifest) throws {
        let squares = ChessNetwork.boardSize * ChessNetwork.boardSize
        var encoded: [(SiteEntry, Data)] = []
        for site in sites {
            let name = site.site.description
            guard rows > 0, site.units > 0, site.values.count == rows * site.units * squares else {
                throw DumpError.shape("\(name): \(site.values.count) values for \(rows) rows of \(site.units) channels")
            }
            let data = try encode(site.values, as: site.elementType, site: name)
            encoded.append((SiteEntry(site: name, file: fileName(site: name), elementType: site.elementType,
                                      shape: [rows, site.units, ChessNetwork.boardSize, ChessNetwork.boardSize],
                                      bytes: data.count, sha256: AblationRunFolder.hex(SHA256.hash(data: data))), data))
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        let manifestData = try encoder.encode(manifest(encoded.map(\.0)))
        // Refuse an occupied destination before staging anything, then build
        // the whole folder under a hidden temporary sibling and move it into
        // place in one exclusive rename: a dump interrupted part way (a full
        // disk, a crash) never occupies the requested path, so a retry is
        // not refused and a folder at that path is always complete.
        if let existing = try FileSafety.existingItem(at: folder) {
            throw FileSafetyError.alreadyExists(path: folder.path, kind: existing.kind)
        }
        let staging = FileSafety.temporarySibling(of: folder)
        _ = try FileSafety.createNewDirectory(at: staging)
        for (entry, data) in encoded {
            _ = try FileSafety.writeNewFile(data, at: staging.appendingPathComponent(entry.file))
        }
        _ = try FileSafety.writeNewFile(manifestData, at: staging.appendingPathComponent(manifestName))
        try FileSafety.renameWithoutReplacing(from: staging, to: folder)
    }
}
