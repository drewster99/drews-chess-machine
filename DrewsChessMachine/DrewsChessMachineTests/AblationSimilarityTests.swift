import XCTest
@testable import DrewsChessMachine

/// R2's unit similarity (`AblationSimilarity`): Spearman correlation through
/// standardized ranks and a blocked Gram matrix, the residualization on the
/// first principal component, the file, neighbours and clusters
/// (`NETWORK_INSIGHT_PLAN.md` V-R2).
final class AblationSimilarityTests: XCTestCase {
    /// Spearman's rho by hand: average ranks, then Pearson.
    private static func spearman(_ x: [Float], _ y: [Float]) -> Double {
        func ranks(_ v: [Float]) -> [Double] {
            v.map { value in
                let below = v.filter { $0 < value }.count, equal = v.filter { $0 == value }.count
                return Double(below) + Double(equal + 1) / 2
            }
        }
        let rx = ranks(x), ry = ranks(y)
        let mx = rx.reduce(0, +) / Double(rx.count), my = ry.reduce(0, +) / Double(ry.count)
        var sxy = 0.0, sxx = 0.0, syy = 0.0
        for i in rx.indices {
            sxy += (rx[i] - mx) * (ry[i] - my)
            sxx += (rx[i] - mx) * (rx[i] - mx)
            syy += (ry[i] - my) * (ry[i] - my)
        }
        return sxy / (sxx * syy).squareRoot()
    }

    private func scratch() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("SimilarityTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func compute(_ vectors: [[Float]], spaces: [AblationSimilarity.Space]? = nil, blockSize: Int) throws
        -> AblationSimilarity.Matrices {
        let units = vectors.indices.map {
            AblationSimilarity.UnitInput(name: "u\($0)", site: .stem, space: spaces?[$0] ?? .policy)
        }
        return try AblationSimilarity.compute(units: units, length: vectors[0].count, blockSize: blockSize,
                                              scratchFolder: try scratch()) { i in
            AblationSimilarity.UnitEffect(values: vectors[i], lost: 0, gained: 0)
        }
    }

    private static func random(_ seed: UInt64, count: Int) -> [Float] {
        var generator = SplitMix64(seed: seed)
        return (0..<count).map { _ in Float(generator.next() % 10_000) / 1_000 - 5 }
    }

    /// Protects: raw correlations are Spearman's rho, ties averaged; a constant vector is undefined.
    /// Fails if: ranks are not centred / normalized, ties take distinct ranks, a constant vector reads as 0 or 1, or a
    /// value-space unit is correlated with a policy-space one.
    func testCorrelationsEqualAScalarSpearmanOracle() throws {
        let base = Self.random(1, count: 300)
        var tied = base
        for i in stride(from: 0, to: tied.count, by: 3) { tied[i] = 0 }
        let vectors: [[Float]] = [
            base,
            base.map { $0 * 2 + Self.random(2, count: 1)[0] },
            base.map { -$0 },
            tied,
            Self.random(3, count: 300),
            [Float](repeating: 0.25, count: 300),
            Self.random(4, count: 300),
        ]
        let spaces: [AblationSimilarity.Space] = [.policy, .policy, .policy, .policy, .policy, .policy, .value]
        let m = try compute(vectors, spaces: spaces, blockSize: 256)
        let n = vectors.count
        for a in 0..<5 {
            for b in 0..<5 {
                XCTAssertEqual(Double(m.raw[a * n + b]), a == b ? 1 : Self.spearman(vectors[a], vectors[b]), accuracy: 1e-5,
                               "\(a), \(b)")
            }
        }
        XCTAssertEqual(m.raw[0 * n + 2], -1, accuracy: 1e-6, "a reversed vector is perfectly anticorrelated")
        XCTAssertFalse(m.defined[5], "a constant vector has no rank correlation")
        for b in 0..<n { XCTAssertTrue(m.raw[5 * n + b].isNaN, "constant row \(b)") }
        XCTAssertTrue(m.raw[0 * n + 6].isNaN, "different spaces have no similarity")
    }

    /// Protects: the blocked Gram matrix equals one block within 1e-5 (Accelerate's sums vary with block size).
    /// Fails if: a block's rows or columns are misplaced, the transposed copy is off by one, or a block pair is skipped.
    func testBlockedEqualsSingleBlock() throws {
        let vectors = (0..<23).map { Self.random(UInt64(100 + $0), count: 9_000) }
        let blocked = try compute(vectors, blockSize: 4)
        let single = try compute(vectors, blockSize: 1_000)
        for k in single.raw.indices {
            XCTAssertEqual(blocked.raw[k], single.raw[k], accuracy: 1e-5)
            XCTAssertEqual(blocked.residual[k], single.residual[k], accuracy: 1e-5)
        }
    }

    /// Protects: residualizing on the first component separates a shared specific effect from shared damage.
    /// Fails if: the residual uses the raw Gram (no projection removed), the projection's scale is wrong (√λ), or the
    /// component is computed on centred-across-units vectors that keep the common direction.
    func testResidualizationPairsTheUnitsSharingASpecificEffect() throws {
        let length = 4_000
        let common = Self.random(7, count: length)
        let specific = Self.random(8, count: length)
        var vectors: [[Float]] = []
        // Units 0, 1, 2: common damage; 0 and 1 also share `specific`.
        for unit in 0..<3 {
            let noise = Self.random(UInt64(20 + unit), count: length)
            vectors.append((0..<length).map { i in
                3 * common[i] + (unit < 2 ? 1.2 * specific[i] : 0) + 0.8 * noise[i]
            })
        }
        // Background units: the same common damage and their own noise.
        for unit in 0..<20 {
            let noise = Self.random(UInt64(50 + unit), count: length)
            vectors.append((0..<length).map { i in 3 * common[i] + 0.8 * noise[i] })
        }
        let m = try compute(vectors, blockSize: 8)
        let n = vectors.count
        let raw01 = m.raw[0 * n + 1], raw02 = m.raw[0 * n + 2], raw12 = m.raw[1 * n + 2]
        XCTAssertGreaterThan(raw01, 0.5)
        XCTAssertGreaterThan(raw02, 0.5)
        XCTAssertGreaterThan(raw12, 0.5)
        XCTAssertLessThan(raw01 - raw02, 0.25, "raw correlations rank all three alike")
        let res01 = m.residual[0 * n + 1], res02 = m.residual[0 * n + 2], res12 = m.residual[1 * n + 2]
        XCTAssertGreaterThan(res01, 0.3, "the residual keeps the shared specific effect")
        XCTAssertLessThan(abs(res02), 0.15)
        XCTAssertLessThan(abs(res12), 0.15)
    }

    /// Protects: the file round-trips, neighbours come strongest first with the baseline percentile, and the same
    /// channel is listed only within its residual-coordinate group.
    /// Fails if: matrices are written transposed or the header misnames units, neighbours include the unit itself or
    /// undefined entries, or a site of another coordinate group (a mid) is listed as the same channel.
    func testFileNeighboursAndSameChannel() throws {
        let names = ["stem.ch000", "block0.state.ch000", "block0.mid.ch000", "stem.ch001"]
        let sites = ["stem", "block0.state", "block0.mid", "stem"]
        let raw: [Float] = [1, 0.5, 0.9, -0.2,
                            0.5, 1, 0.1, .nan,
                            0.9, 0.1, 1, 0.3,
                            -0.2, .nan, 0.3, 1]
        let header = AblationSimilarity.Header(
            schema: AblationSimilarity.schema, method: "zero", subset: .all, puzzles: 10, puzzleRowsSHA256: "x",
            setFingerprintSHA256: "f", modelFileSHA256: "m", build: 1, git: "g",
            units: names.indices.map {
                .init(name: names[$0], site: sites[$0], space: .policy, defined: true, residualDefined: true,
                      index: $0 == 3 ? 1 : 0, lost: $0, gained: 0)
            },
            sites: [.init(site: "stem", coordinateGroup: 0), .init(site: "block0.state", coordinateGroup: 0),
                    .init(site: "block0.mid", coordinateGroup: nil)],
            components: [.init(space: .policy, eigenvalue: 2, share: 0.5, iterations: 3, converged: true)],
            baselines: [.init(space: .policy, raw: [-0.5, 0, 0.5, 0.95], residual: [0, 0.1, 0.2, 0.3])],
            clusters: [.init(site: "stem", order: ["stem.ch001", "stem.ch000"])], records: [])
        let matrices = AblationSimilarity.Matrices(
            units: [], lost: [], gained: [], defined: [], residualDefined: [], raw: raw, residual: raw.map { $0 / 2 },
            components: [:])
        let url = try scratch().appendingPathComponent("zero.bin")
        try AblationSimilarity.encode(header: header, matrices: matrices).write(to: url)
        let file = try AblationSimilarity.read(at: url)
        XCTAssertEqual(file.header, header)
        XCTAssertEqual(file.raw.map(\.bitPattern), raw.map(\.bitPattern))
        let neighbours = AblationSimilarity.neighbours(of: 0, in: file, residualized: false, limit: 5)
        XCTAssertEqual(neighbours.map(\.unit), [2, 1, 3])
        XCTAssertEqual(neighbours[0].percentile, 75, accuracy: 1e-9, "0.9 is above 3 of 4 baseline values")
        XCTAssertEqual(AblationSimilarity.sameChannelAcrossBlocks(0, in: file), [1], "the mid is in no coordinate group")
        var corrupted = try Data(contentsOf: url)
        corrupted[corrupted.count / 2] ^= 1
        try corrupted.write(to: url)
        XCTAssertThrowsError(try AblationSimilarity.read(at: url), "a corrupted file is refused by its checksum")
    }

    /// Protects: the cluster order is average linkage on 1 − r, deterministic.
    /// Fails if: single or complete linkage is used (this fixture orders differently under each: single
    /// [0, 2, 4, 1, 3], complete [0, 2, 1, 3, 4]), merged distances are not size-weighted, or merges are not ordered
    /// by smallest member.
    func testAverageLinkageOrder() {
        let r: [Float] = [1, 0.5, 0.9, 0.4, 0.1,
                          0.5, 1, 0.5, 0.1, 0.2,
                          0.9, 0.5, 1, 0.2, 0.9,
                          0.4, 0.1, 0.2, 1, 0.1,
                          0.1, 0.2, 0.9, 0.1, 1]
        XCTAssertEqual(AblationSimilarity.averageLinkageOrder(r, n: 5, members: [0, 1, 2, 3, 4]), [0, 2, 1, 4, 3])
        XCTAssertEqual(AblationSimilarity.percentile(0.5, in: [0, 0.5, 1]), 50, accuracy: 1e-9, "a tie counts half")
    }

    /// Protects: residual-coordinate groups follow the skip: stem, preact, branch, state and tower share coordinates
    /// until a width change re-projects them; mids and heads have none.
    /// Fails if: a width change keeps the group, a pre-activation (reading the block input) takes the new group, or a
    /// mid is given a group.
    func testResidualCoordinateGroupsBreakAtWidthChanges() throws {
        var arch = NetworkArchitecture(
            inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .relu, blockActivationStyle: .pre, blockSkipMerge: .cleanAdd, blockUseRezero: false,
            rezeroAlphaInit: 1, blockConv1KernelSize: 3, blockConv2KernelSize: 3, blockSeStyle: .none,
            blockSeReductionRatio: 4, policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16, computeDataType: .float32)
        var wider = arch.blockGroups[0]
        wider.channels = 24
        wider.count = 1
        arch.blockGroups.append(wider)
        try arch.validate()
        func group(_ site: AblationSiteID) -> Int? { AblationSiteDataflow.residualCoordinateGroup(of: site, architecture: arch) }
        XCTAssertEqual(group(.stem), 0)
        XCTAssertEqual(group(.blockState(block: 1)), 0)
        XCTAssertEqual(group(.blockPreactivation(block: 2)), 0, "the width-change block reads the old coordinates")
        XCTAssertEqual(group(.blockBranch(block: 2)), 1)
        XCTAssertEqual(group(.blockState(block: 2)), 1)
        XCTAssertEqual(group(.tower), 1)
        XCTAssertNil(group(.blockMid(block: 0)))
        XCTAssertNil(group(.policyIntermediate))
    }

    /// Protects: the first component is found when the all-ones direction is orthogonal to it (regression).
    /// Fails if: power iteration starts from the uniform vector: two exactly reverse-ranked units give the Gram
    /// matrix [[1, −1], [−1, 1]], whose product with all-ones is zero, so the eigenvalue reads 0 (it is 2) and both
    /// residuals read −1 (they are undefined: each unit lies on the component).
    func testFirstComponentOfReverseRankedUnits() throws {
        let base = Self.random(31, count: 500)
        let m = try compute([base, base.map { -$0 }], blockSize: 256)
        let component = try XCTUnwrap(m.components[.policy])
        XCTAssertEqual(component.eigenvalue, 2, accuracy: 1e-6, "the Float32-staged ranks make the Gram exact to ~1e-7")
        XCTAssertFalse(m.residualDefined[0])
        XCTAssertFalse(m.residualDefined[1])
        XCTAssertTrue(m.residual[1].isNaN)
    }

    // MARK: - A run's file

    /// A two-unit header of `method` on `subset` over `rows`, set "f",
    /// model "m", naming `records`.
    private func header(method: String = "zero", subset: AblationSimilarity.PuzzleSubset = .all, rows: [Int] = Array(0..<10),
                        model: String? = "m", records: [AblationSimilarity.Header.Record] = []) -> AblationSimilarity.Header {
        AblationSimilarity.Header(
            schema: AblationSimilarity.schema, method: method, subset: subset, puzzles: rows.count,
            puzzleRowsSHA256: AblationSimilarity.rowsDigest(rows), setFingerprintSHA256: "f", modelFileSHA256: model, build: 1,
            git: "g", units: ["stem.ch000", "stem.ch001"].enumerated().map {
                .init(name: $1, site: "stem", space: .policy, defined: true, residualDefined: true, index: $0, lost: 0, gained: 0)
            }, sites: [.init(site: "stem", coordinateGroup: nil)], components: [], baselines: [], clusters: [], records: records)
    }

    private func write(_ header: AblationSimilarity.Header, to url: URL) throws {
        let matrices = AblationSimilarity.Matrices(units: [], lost: [], gained: [], defined: [], residualDefined: [],
                                                   raw: [1, 0.5, 0.5, 1], residual: [1, 0.5, 0.5, 1], components: [:])
        try AblationSimilarity.encode(header: header, matrices: matrices).write(to: url)
    }

    /// Protects: a run's similarity file is read only when its header is the
    /// file its name says on this run — method, subset, set, puzzle rows and
    /// model — so an internally valid file restored under another name is
    /// never shown beside the run's own profiles.
    /// Fails if: any of the five is not compared.
    func testAFileOfAnotherMethodSubsetOrModelIsNotTheRunsFile() {
        let expected = AblationSimilarity.Expectation(method: "zero", subset: .all, setFingerprintSHA256: "f",
                                                      puzzleRows: Array(0..<10), modelFileSHA256: "m")
        XCTAssertNil(AblationSimilarity.mismatch(of: header(), expected: expected))
        let otherSet = AblationSimilarity.Expectation(method: "zero", subset: .all, setFingerprintSHA256: "g",
                                                      puzzleRows: Array(0..<10), modelFileSHA256: "m")
        XCTAssertEqual(AblationSimilarity.mismatch(of: header(), expected: otherSet), "another puzzle set")
        let others: [(AblationSimilarity.Header, String)] = [
            (header(method: "mean"), "method mean"), (header(subset: .selection), "puzzle subset selection"),
            (header(rows: Array(0..<5)), "other puzzle rows"), (header(rows: Array(1..<11)), "other puzzle rows"),
            (header(model: "other"), "model file other"), (header(model: nil), "model file unrecorded"),
        ]
        for (other, named) in others {
            let mismatch = AblationSimilarity.mismatch(of: other, expected: expected)
            XCTAssertTrue(mismatch?.contains(named) == true, "\(named): \(mismatch ?? "accepted")")
        }
    }

    /// Protects: the browser refuses its run's similarity file when it is
    /// another method's (restored under `zero.bin`), another size's, or was
    /// computed from records that changed since, are gone, or leave out a
    /// unit recorded since (a widened map), naming why.
    /// Fails if: the browser reads any internally valid file at the name, or
    /// checks only the records the file lists.
    func testTheBrowserReadsOnlyTheRunsOwnCurrentFile() throws {
        let run = try scratch()
        try JSONSerialization.data(withJSONObject: [
            "schema": 2, "model_id": "m", "model_path": "/nonexistent.safetensors", "model_file_sha256": "m", "architecture": "a",
            "build": 1, "methods": ["zero"], "set": ["id": "s", "puzzles": 10, "fingerprint_sha256": "f"],
            "sites": [["id": "stem", "units": 2]], "units": ["stem.ch000", "stem.ch001"]] as [String: Any])
            .write(to: run.appendingPathComponent("manifest.json"))
        let passes = run.appendingPathComponent("passes")
        try FileManager.default.createDirectory(at: passes, withIntermediateDirectories: false)
        // Each unit's record (any bytes: the trailer is the last 32) and the
        // site's intact record.
        var records: [AblationSimilarity.Header.Record] = []
        for (k, file) in ["stem.ch000.zero.bin", "stem.ch001.zero.bin", "intact.stem.bin"].enumerated() {
            let url = passes.appendingPathComponent(file)
            try Data((0..<64).map { UInt8(($0 + k) % 256) }).write(to: url)
            records.append(.init(file: file, sha256: try AblationRunIndex.trailer(ofRecordAt: url)))
        }
        let recordURL = passes.appendingPathComponent("stem.ch000.zero.bin")
        let folder = run.appendingPathComponent("similarity")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let url = AblationSimilarity.fileURL(runFolder: run, method: .zero, subset: .all)

        try write(header(records: records), to: url)
        XCTAssertEqual(try AblationSimilarityModel.read(runFolder: run, method: .zero).header.method, "zero")

        try write(header(rows: Array(0..<5), records: records), to: url)
        XCTAssertThrowsError(try AblationSimilarityModel.read(runFolder: run, method: .zero)) { error in
            XCTAssertTrue(error.localizedDescription.contains("covers 5 puzzles"), error.localizedDescription)
        }

        try write(header(method: "mean", records: records), to: url)
        XCTAssertThrowsError(try AblationSimilarityModel.read(runFolder: run, method: .zero)) { error in
            XCTAssertTrue(error.localizedDescription.contains("method mean, not zero"), error.localizedDescription)
        }

        try write(header(records: records), to: url)
        let widened = passes.appendingPathComponent("stem.ch002.zero.bin")
        try Data(repeating: 7, count: 64).write(to: widened)
        XCTAssertThrowsError(try AblationSimilarityModel.read(runFolder: run, method: .zero)) { error in
            XCTAssertTrue(error.localizedDescription.contains("stem.ch002.zero.bin (recorded since)"), error.localizedDescription)
        }
        try FileManager.default.removeItem(at: widened)
        try Data(repeating: 9, count: 64).write(to: passes.appendingPathComponent("stem.ch002.mean.bin"))
        let noModelForZero: () throws -> Set<String> = {
            XCTFail("zero ablation is never left out: no model is needed")
            return []
        }
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: header(records: records), method: .zero, passesFolder: passes,
                                                           recordFilesLeftOut: noModelForZero), [],
                       "another method's record is not this file's")
        // A mean record the writer leaves out (a unit refusing mean
        // ablation) is not recorded since; any other unlisted one is.
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: header(method: "mean", records: records), method: .mean,
                                                           passesFolder: passes,
                                                           recordFilesLeftOut: { ["stem.ch002.mean.bin"] }), [])
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: header(method: "mean", records: records), method: .mean,
                                                           passesFolder: passes, recordFilesLeftOut: { [] }),
                       ["stem.ch002.mean.bin (recorded since)"])
        try Data((0..<64).map { UInt8(63 - $0) }).write(to: recordURL)
        XCTAssertThrowsError(try AblationSimilarityModel.read(runFolder: run, method: .zero)) { error in
            XCTAssertTrue(error.localizedDescription.contains("stem.ch000.zero.bin (changed)"), error.localizedDescription)
        }
        try FileManager.default.removeItem(at: recordURL)
        XCTAssertEqual(try AblationSimilarity.staleRecords(of: header(records: records), method: .zero, passesFolder: passes,
                                                           recordFilesLeftOut: noModelForZero),
                       ["stem.ch000.zero.bin (gone)"])
    }

    /// Protects: publishing a map's similarity file refuses a `similarity`
    /// that is not a folder (a link into another run's folder), so a
    /// recompute holding this run's lock never replaces another run's file.
    /// Fails if: any existing parent is accepted.
    func testPublishingRefusesASimilarityFolderThatIsALink() throws {
        let runA = try scratch(), runB = try scratch()
        let target = runB.appendingPathComponent("similarity")
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false)
        try write(header(), to: target.appendingPathComponent("zero.bin"))
        let before = try Data(contentsOf: target.appendingPathComponent("zero.bin"))
        try FileManager.default.createSymbolicLink(at: runA.appendingPathComponent("similarity"), withDestinationURL: target)
        XCTAssertThrowsError(try AblationSimilarityCLI.publish(Data([1, 2, 3]),
                                                               at: AblationSimilarity.fileURL(runFolder: runA, method: .zero, subset: .all))) { error in
            XCTAssertTrue(error.localizedDescription.contains("not a folder"), error.localizedDescription)
        }
        XCTAssertEqual(try Data(contentsOf: target.appendingPathComponent("zero.bin")), before, "run B's file is untouched")
    }
}

