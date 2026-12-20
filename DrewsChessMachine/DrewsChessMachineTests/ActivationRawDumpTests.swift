import CryptoKit
import XCTest
@testable import DrewsChessMachine

/// F3's optional raw dump (completion phase C2, item 10a): the folder the
/// writer leaves holds each residual-stream site in its own dtype, in the
/// documented layout, bit for bit, and nothing is written for a value its
/// dtype cannot hold. CPU only (no MPSGraph).
final class ActivationRawDumpTests: XCTestCase {
    private func newFolderURL() -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ActivationRawDump-\(UUID().uuidString)")
        addTeardownBlock {
            if FileManager.default.fileExists(atPath: folder.path) { try FileManager.default.removeItem(at: folder) }
        }
        return folder
    }

    private static func manifest(_ entries: [ActivationRawDump.SiteEntry], rows: Int) -> ActivationRawDump.Manifest {
        ActivationRawDump.Manifest(
            schema: ActivationRawDump.schema, build: 0, git: "test",
            model: .init(role: "model", path: "model", modelID: "model", fileSHA256: "model-sha", encoding: "basic30"),
            rows: .init(samplePath: "sample", sampleSHA256: "sample-sha", corpusID: "corpus", samplePositions: 10, count: rows),
            chunkPositions: 2, sites: entries, agreements: [], seconds: 0)
    }

    /// Values a bf16 tensor can hold exactly (the high 16 bits of a Float32),
    /// of both signs, zero and −0 included.
    private static func bFloat16Values(_ count: Int) -> [Float] {
        (0..<count).map { index in
            let wide: Float = index % 97 == 48 ? (index % 2 == 0 ? 0 : -0.0) : Float(index % 97 - 48) * 0.37
            return ChessNetwork.bFloat16BitsToFloat32(ChessNetwork.float32ToBFloat16Bits(wide))
        }
    }

    /// Protects: the raw dump's layout as the manifest and the type doc
    /// describe it, which Python reads without the app: one `<site>.bin` per
    /// site, rows × channels × 64 squares in the readback's order, bf16 as
    /// the high 16 bits of each Float32, fp16 IEEE half, fp32 as is, each
    /// file's size and SHA-256 in the manifest. Fails if the writer widened,
    /// rounded or reordered a site, or the manifest described other bytes.
    func testTheDumpRoundTripsEverySiteInItsOwnDtype() throws {
        let rows = 3
        let stem = Self.bFloat16Values(rows * 4 * 64)
        let state = Self.bFloat16Values(rows * 2 * 64).map { -$0 }
        let tower = (0..<(rows * 2 * 64)).map { Float($0) * 0.125 - 7 }
        let half = (0..<(rows * 1 * 64)).map { Float($0 % 41) / 8 - 2 }
        let sites = [
            ActivationRawDump.SiteValues(site: .stem, units: 4, elementType: .bfloat16, values: stem),
            ActivationRawDump.SiteValues(site: .blockState(block: 0), units: 2, elementType: .bfloat16, values: state),
            ActivationRawDump.SiteValues(site: .tower, units: 2, elementType: .float32, values: tower),
            ActivationRawDump.SiteValues(site: .blockState(block: 1), units: 1, elementType: .float16, values: half),
        ]
        let folder = newFolderURL()
        try ActivationRawDump.write(folder: folder, sites: sites, rows: rows) { Self.manifest($0, rows: rows) }
        let manifest = try JSONDecoder().decode(ActivationRawDump.Manifest.self, from: Data(
            contentsOf: folder.appendingPathComponent(ActivationRawDump.manifestName)))
        XCTAssertEqual(manifest.sites.map(\.site), ["stem", "block0.state", "tower", "block1.state"])
        for (site, entry) in zip(sites, manifest.sites) {
            let data = try Data(contentsOf: folder.appendingPathComponent(entry.file))
            XCTAssertEqual(entry.file, "\(entry.site).bin")
            XCTAssertEqual(entry.shape, [rows, site.units, 8, 8])
            XCTAssertEqual(entry.bytes, data.count)
            XCTAssertEqual(data.count, rows * site.units * 64 * entry.elementType.bytesPerElement)
            XCTAssertEqual(entry.sha256, AblationRunFolder.hex(SHA256.hash(data: data)))
            XCTAssertEqual(entry.elementType, site.elementType)
            // Read back as the type doc tells an outside reader to.
            let read: [Float]
            switch entry.elementType {
            case .float32:
                read = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            case .bfloat16:
                read = data.withUnsafeBytes { raw in raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) } }
            case .float16:
                read = data.withUnsafeBytes { raw in raw.bindMemory(to: UInt16.self).map { Self.halfToFloat($0) } }
            }
            XCTAssertEqual(read.map(\.bitPattern), site.values.map(\.bitPattern), entry.site)
        }
    }

    /// IEEE half to Float32 by its bit fields (independent of the writer's
    /// vImage conversion): sign, 5-bit exponent, 10-bit mantissa.
    private static func halfToFloat(_ bits: UInt16) -> Float {
        let sign: Float = bits & 0x8000 == 0 ? 1 : -1
        let exponent = Int((bits >> 10) & 0x1F)
        let mantissa = Float(bits & 0x3FF)
        if exponent == 0 { return sign * mantissa * Float(pow(2.0, -24.0)) }
        return sign * (1 + mantissa / 1024) * Float(pow(2.0, Double(exponent - 15)))
    }

    /// Protects: the writer never rounds — a value its site's dtype cannot
    /// hold exactly, or a non-finite value, or values that do not fill
    /// rows × channels × 64, refuse the dump before the folder exists, and an
    /// existing folder is never written into. Fails if a broken readback
    /// were narrowed silently or a partial folder left behind.
    func testAValueTheDtypeCannotHoldRefusesTheWholeDump() throws {
        let rows = 2
        var values = Self.bFloat16Values(rows * 64)
        let good = ActivationRawDump.SiteValues(site: .stem, units: 1, elementType: .bfloat16, values: values)
        values[5] = 1 + Float.ulpOfOne
        let inexact = ActivationRawDump.SiteValues(site: .tower, units: 1, elementType: .bfloat16, values: values)
        let halfInexact = ActivationRawDump.SiteValues(site: .tower, units: 1, elementType: .float16,
                                                       values: [Float](repeating: 70_000, count: rows * 64))
        var infinite = Self.bFloat16Values(rows * 64)
        infinite[0] = .infinity
        let nonFinite = ActivationRawDump.SiteValues(site: .tower, units: 1, elementType: .float32, values: infinite)
        let short = ActivationRawDump.SiteValues(site: .tower, units: 1, elementType: .float32,
                                                 values: [Float](repeating: 0, count: rows * 64 - 1))
        for bad in [inexact, halfInexact, nonFinite, short] {
            let folder = newFolderURL()
            XCTAssertThrowsError(try ActivationRawDump.write(folder: folder, sites: [good, bad], rows: rows) {
                Self.manifest($0, rows: rows)
            })
            XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path), "nothing written for \(bad.elementType)")
        }
        let existing = newFolderURL()
        try FileManager.default.createDirectory(at: existing, withIntermediateDirectories: false)
        XCTAssertThrowsError(try ActivationRawDump.write(folder: existing, sites: [good], rows: rows) { Self.manifest($0, rows: rows) })
    }

    /// Protects: the dump holds the plan's residual stream only — the stem,
    /// every block's state and the tower — and no other site. Fails if a
    /// preact (a per-channel function of a state), mid, branch or head site
    /// were dumped, or a residual site left out.
    func testOnlyResidualStreamSitesAreDumped() {
        let residual: [AblationSiteID] = [.stem, .blockState(block: 0), .blockState(block: 4), .tower]
        let other: [AblationSiteID] = [.inputPlanes, .blockMid(block: 0), .blockPreactivation(block: 1), .blockBranch(block: 2),
                                       .valueConv, .valueFC1, .policyIntermediate, .featureSkip]
        XCTAssertTrue(residual.allSatisfy(ActivationRawDump.isResidualStream))
        XCTAssertFalse(other.contains(where: ActivationRawDump.isResidualStream))
    }
}
