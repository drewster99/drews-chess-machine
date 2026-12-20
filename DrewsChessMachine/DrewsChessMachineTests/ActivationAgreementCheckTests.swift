import Foundation
import XCTest
@testable import DrewsChessMachine

/// `--activation-check-agreements`' pure half (`ActivationAgreementCheck`,
/// `ActivationAgreementCheckCLI.Options`) and the stored agreement's
/// `branch_readback` field. Pure: no Metal, no files.
final class ActivationAgreementCheckTests: XCTestCase {

    private func agreement(site: String = "block0.branch", fingerprint: String = "set", puzzles: Int = 1_000,
                           differences: Int, reading: AblationBranchReadback? = nil) -> ActivationStatsRun.Agreement {
        let within = !AblationRunFolder.intactOutsideTolerance(solveDifferences: differences, puzzles: puzzles)
        return ActivationStatsRun.Agreement(
            sites: [site], set: "large", setFingerprintSHA256: fingerprint, puzzles: puzzles,
            solveDifferences: differences, maxNLLDifference: 0.1, withinTolerance: within, differenceAllowed: false,
            chunkPositions: 512, branchReadback: reading)
    }

    /// Protects: an agreement written before `branch_readback` existed (every
    /// statistics folder and R7 product so far) still decodes, as a reading
    /// of the tensor itself; a copy's reading round-trips; a direct reading
    /// writes no key, so files from the existing writers keep their bytes.
    /// Fails if: the key becomes required, or nil is encoded as `null`.
    func testBranchReadbackFieldIsOptionalAndBackwardReadable() throws {
        let old = Data("""
            {"sites":["block0.branch"],"set":"large","set_fingerprint_sha256":"f","puzzles":90378,
             "solve_differences":591,"max_nll_difference":0.27,"within_tolerance":false,
             "difference_allowed":true,"chunk_positions":512}
            """.utf8)
        let decoded = try JSONDecoder().decode(ActivationStatsRun.Agreement.self, from: old)
        XCTAssertNil(decoded.branchReadback)
        XCTAssertEqual(ActivationAgreementCheck.reading(of: decoded), .direct)
        let direct = String(decoding: try JSONEncoder().encode(agreement(differences: 0)), as: UTF8.self)
        XCTAssertFalse(direct.contains("branch_readback"))
        let copy = agreement(differences: 0, reading: .materializedCopy)
        let encoded = try JSONEncoder().encode(copy)
        XCTAssertTrue(String(decoding: encoded, as: UTF8.self).contains("\"branch_readback\":\"materialized_copy\""))
        XCTAssertEqual(try JSONDecoder().decode(ActivationStatsRun.Agreement.self, from: encoded), copy)
        XCTAssertEqual(ActivationAgreementCheck.reading(of: copy), .materializedCopy)
    }

    /// Protects: the re-check is refused on a set other than the stored
    /// agreements' (fingerprint or size), and accepted on the same one.
    /// Fails if: agreements measured on different puzzles are compared.
    func testRecheckNeedsTheStoredSet() throws {
        let stored = [agreement(differences: 0), agreement(site: "block0.state", differences: 0)]
        XCTAssertNoThrow(try ActivationAgreementCheck.requireSameSet(stored, label: "large", fingerprintSHA256: "set",
                                                                     puzzles: 1_000))
        XCTAssertThrowsError(try ActivationAgreementCheck.requireSameSet(stored, label: "wide", fingerprintSHA256: "other",
                                                                         puzzles: 1_000))
        XCTAssertThrowsError(try ActivationAgreementCheck.requireSameSet(stored, label: "large", fingerprintSHA256: "set",
                                                                         puzzles: 999))
    }

    /// Protects: a site check states the change in solve differences and
    /// whether the stored verdict holds, from the two agreements alone.
    /// Fails if: the change is signed the wrong way, or the verdict compares
    /// counts instead of the tolerance decision.
    func testSiteCheckComparesStoredAndRechecked() {
        let stored = agreement(differences: 591)
        let unchanged = ActivationAgreementCheck.SiteCheck(
            role: "model", site: "block0.branch", stored: stored, rechecked: agreement(differences: 560),
            otherReading: nil, readingValueComparison: nil)
        XCTAssertEqual(unchanged.solveDifferencesChange, -31)
        XCTAssertTrue(unchanged.verdictUnchanged)
        let flipped = ActivationAgreementCheck.SiteCheck(
            role: "model", site: "block0.branch", stored: stored, rechecked: agreement(differences: 0),
            otherReading: agreement(differences: 0, reading: .materializedCopy), readingValueComparison: nil)
        XCTAssertEqual(flipped.solveDifferencesChange, -591)
        XCTAssertFalse(flipped.verdictUnchanged)
    }

    /// Protects: the two readings' value comparison counts every element over
    /// every chunk, counts bit differences (−0 vs +0 included), keeps the
    /// largest gap, propagates a NaN, and refuses chunks of unequal length.
    /// Fails if: a chunk resets the totals, a NaN gap is dropped by `max`, or
    /// mismatched readbacks are zipped short.
    func testValueComparisonAccumulatesAcrossChunks() throws {
        var comparison = ActivationAgreementCheck.ValueComparison()
        try comparison.add([1, 2, 0], [1, 2.5, -0.0])
        try comparison.add([4], [3])
        XCTAssertEqual(comparison.elements, 4)
        XCTAssertEqual(comparison.differingElements, 3)
        XCTAssertEqual(comparison.maxAbsoluteDifference, 1)
        XCTAssertThrowsError(try comparison.add([1, 2], [1]))
        try comparison.add([.nan], [1])
        XCTAssertTrue(comparison.maxAbsoluteDifference.isNaN)
        // A finite gap after the NaN, in the same chunk or a later one, must
        // not hide it.
        try comparison.add([.nan, 0], [1, 0])
        try comparison.add([5], [1])
        XCTAssertTrue(comparison.maxAbsoluteDifference.isNaN, "a NaN gap must survive later finite gaps")
    }

    /// Protects: a manifest whose chunk differs from its agreements' chunk is
    /// refused, never re-checked at the edited chunk.
    /// Fails if: the manifest's chunk is used without comparing it with the
    /// stored agreements'.
    func testAManifestChunkOtherThanTheAgreementsIsRefused() {
        let stored = [agreement(differences: 0)]
        XCTAssertNoThrow(try ActivationAgreementCheck.requireSameChunk(stored, manifestChunk: 512))
        XCTAssertThrowsError(try ActivationAgreementCheck.requireSameChunk(stored, manifestChunk: -4))
        XCTAssertThrowsError(try ActivationAgreementCheck.requireSameChunk(stored, manifestChunk: 8_192))
    }

    /// Protects: readings pair up and only branch sites have one to switch.
    /// Fails if: the other reading of a copy is a copy, or a state site is
    /// sent to the copy networks.
    func testReadingsAndBranchSites() {
        XCTAssertEqual(ActivationAgreementCheck.otherReading(than: .direct), .materializedCopy)
        XCTAssertEqual(ActivationAgreementCheck.otherReading(than: .materializedCopy), .direct)
        XCTAssertTrue(ActivationAgreementCheck.isBranch(.blockBranch(block: 3)))
        XCTAssertFalse(ActivationAgreementCheck.isBranch(.blockState(block: 3)))
    }

    /// Protects: the command's flags: the large set by default, a bundled
    /// set or a set file but never both, the branch-copy switch, both paths
    /// required.
    /// Fails if: an exclusive pair is accepted or a missing output is
    /// silently allowed.
    func testOptionsParse() throws {
        let base = [ActivationAgreementCheckCLI.flag, "/tmp/stats", ActivationAgreementCheckCLI.outFlag, "/tmp/report.json"]
        let plain = try ActivationAgreementCheckCLI.Options.parse(base)
        XCTAssertEqual(plain.set, .large)
        XCTAssertFalse(plain.measuresBranchCopy)
        XCTAssertEqual(plain.folderURL.path, "/tmp/stats")
        XCTAssertTrue(try ActivationAgreementCheckCLI.Options.parse(base + [ActivationAgreementCheckCLI.branchCopyFlag])
            .measuresBranchCopy)
        XCTAssertThrowsError(try ActivationAgreementCheckCLI.Options.parse(
            base + [AblationMapCLI.setFlag, "wide", ProbeModelCLI.setFileFlag, "/tmp/set.json"]))
        XCTAssertThrowsError(try ActivationAgreementCheckCLI.Options.parse([ActivationAgreementCheckCLI.flag, "/tmp/stats"]))
    }
}
