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
}
