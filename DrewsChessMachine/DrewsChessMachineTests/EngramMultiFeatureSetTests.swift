import XCTest
import Foundation
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// An Engram branch that reads several feature sets, and the two joint keys
/// (owner decisions 2026-12-05; plan
/// `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`, "Multi-feature-set
/// branch and joint keys"): one insertion, one value and key projection and
/// one gate over the rows of every head of every set; format v14's
/// `feature_sets`; per-set seeds; v13 files read unchanged.
final class EngramMultiFeatureSetTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// The current preset cut to 3 blocks of 32 channels.
    private static func plainArchitecture(dataType: ComputeDataType = .float32) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if dataType != arch.computeDataType {
            arch = try arch.withComputeDataType(dataType, tail: dataType == .float32 ? nil : .mixedFinalProjection)
        }
        try arch.validate()
        return arch
    }

    /// Per set: rows and widths chosen to differ, so a wrong head order or a
    /// wrong set boundary moves a width or a row count.
    private static let setHeads: [(EngramBranchFeatureSet, [EngramHead])] = [
        (.patch3x3Square, [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 4)]),
        (.patch3x3PawnWindow5x5, [EngramHead(rows: 1 << 11, width: 4), EngramHead(rows: 1 << 10, width: 2)]),
        (.patch3x3KnightSquares, [EngramHead(rows: 1 << 9, width: 6)]),
    ]
    /// Σwidth over every head of every set.
    private static let joinedWidth = 8 + 4 + 4 + 2 + 6
    private static let totalHeads = 5

    private static func threeSetBranch(
        name: String = "engram0", insertion: EngramInsertion = .afterBlock(index: 0),
        seeds: [EngramHashSeed] = [.stated(7), .stated(11), .stated(13)],
        valueInit: EngramValueInit = .standard, gate: EngramGate = .keyValueDot
    ) -> EngramBranch {
        EngramBranch(
            name: name,
            featureSets: zip(setHeads, seeds).map { entry, seed in
                EngramFeatureSetHash(featureSet: entry.0,
                                     hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: entry.1))
            },
            insertion: insertion, placement: .afterOutputNorm, tableInit: .normal(std: 0.35), valueInit: valueInit,
            keyInit: .standard, gate: gate, storage: .modelComputeDtype)
    }

    private static func oneSetBranch(name: String = "engram0", insertion: EngramInsertion = .afterBlock(index: 0),
                                     seed: UInt64 = 7, valueInit: EngramValueInit = .standard) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: setHeads[0].1),
            tableInit: .normal(std: 0.35), valueInit: valueInit, keyInit: .standard, gate: .keyValueDot,
            storage: .modelComputeDtype)
    }

    private static func architecture(_ branches: [EngramBranch], dataType: ComputeDataType = .float32) throws
        -> NetworkArchitecture {
        var arch = try plainArchitecture(dataType: dataType)
        arch.engram = EngramConfiguration(branches: branches)
        try arch.validate()
        return arch
    }

    /// Real encoded positions (the large probe set).
    private static func boards(_ count: Int, encoding: InputEncoding) -> [Float] {
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: encoding)
        }
        return boards
    }

    private static func indices(_ arch: NetworkArchitecture, boards: [Float], count: Int) throws -> [Int32] {
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }
        return indices
    }

    private static func planIndex(_ name: String, in arch: NetworkArchitecture) throws -> Int {
        try XCTUnwrap(arch.weightTensorPlan().firstIndex { $0.name == name }, "plan has no \(name)")
    }

    private static func bitIdentical(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    private static func outputs(_ network: ChessNetwork, count: Int = 8) async throws -> [Float] {
        let boards = boards(count, encoding: network.arch.inputEncoding)
        let out = try await CoreMLParity.networkOutputs(network: network, boards: boards, count: count)
        return out.policy + out.value + out.valueProbabilities
    }

    /// `work` on a GCD queue, resumed through a continuation: building a
    /// network, reading or decoding a model file and grafting are long
    /// synchronous work that must not hold a cooperative-pool thread.
    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try work() })
            }
        }
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("engram-multi-set-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private static func jsonObject(_ text: String) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    private static func jsonText(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
    }

    private static func object(_ arch: NetworkArchitecture) throws -> [String: Any] {
        try jsonObject(try jsonText(arch))
    }

    /// The square codes of one encoded position.
    private static func squareCodes(_ planes: [Float]) throws -> EngramSquareCodes {
        try planes.withUnsafeBufferPointer { buffer in
            EngramSquareCodes(encodedPosition: try XCTUnwrap(buffer.baseAddress))
        }
    }

    private static func jsonText(_ arch: NetworkArchitecture) throws -> String {
        String(decoding: try JSONEncoder().encode(arch), as: UTF8.self)
    }

    /// `object` (a current encode) with every Engram branch rewritten in
    /// format v13's one-set form: its one `feature_sets` entry's
    /// `feature_set` and `hash` moved up to the branch.
    private static func inV13Form(_ object: [String: Any]) throws -> [String: Any] {
        var top = object
        var engram = try XCTUnwrap(top["engram"] as? [String: Any])
        var branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        for index in branches.indices {
            let sets = try XCTUnwrap(branches[index].removeValue(forKey: "feature_sets") as? [[String: Any]])
            XCTAssertEqual(sets.count, 1, "the v13 form holds one feature set")
            branches[index]["feature_set"] = sets[0]["feature_set"]
            branches[index]["hash"] = sets[0]["hash"]
        }
        engram["branches"] = branches
        top["engram"] = engram
        return top
    }

    private static func decode(_ object: [String: Any], version: Int)
        throws -> (NetworkArchitecture, ArchitectureFormat.DecodeFormat) {
        let format = ArchitectureFormat.DecodeFormat(formatVersion: version, source: "fixture.json")
        let data = try JSONSerialization.data(withJSONObject: object)
        return (try ArchitectureFormat.makeDecoder(format: format).decode(NetworkArchitecture.self, from: data), format)
    }

    // MARK: - Keys

    /// Protects: the network's keys are the frequency tool's: each square's
    /// `patch3x3_square` key is `EngramFeatureVariant.patch3x3Square`'s, and
    /// each joint key is SplitMix64(patch without the square) XOR the other
    /// set's own key (`EngramFeatureSet.pawnWindowKey` / `knightKey`), the
    /// pair `EngramJointKeys` counted — in the encoder's square order.
    /// Fails if: the indexer reads another patch (with the square, another
    /// slot order), another partner key, folds the pair differently, or
    /// writes keys in plan rather than encoder square order.
    func testEveryFeatureSetsKeyIsTheFrequencyToolsKey() throws {
        let arch = try Self.architecture([Self.threeSetBranch()])
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        XCTAssertEqual(indexer.keySources, [.patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3KnightSquares])
        let count = 40
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let stride = boards.count / count
        var distinctJoint = Set<UInt64>()
        for position in 0..<count {
            let slice = Array(boards[position * stride ..< (position + 1) * stride])
            let codes = try Self.squareCodes(slice)
            let keys = try slice.withUnsafeBufferPointer { planes in
                try EngramBranchFeatureSet.allCases.map { try indexer.squareKeys(ofPosition: planes, featureSet: $0) }
            }
            for row in 0..<8 {
                for col in 0..<8 {
                    let plan = (7 - row) * 8 + col
                    let encoder = row * 8 + col
                    let patch = EngramFeatureVariant.patch3x3.key(codes, square: plan)
                    XCTAssertEqual(keys[0][encoder], EngramFeatureVariant.patch3x3Square.key(codes, square: plan))
                    XCTAssertEqual(keys[1][encoder],
                                   DCMSplitMix64.mix(patch) ^ EngramFeatureSet.pawnWindowKey(codes, centre: plan))
                    XCTAssertEqual(keys[2][encoder],
                                   DCMSplitMix64.mix(patch) ^ EngramFeatureSet.knightKey(codes, centre: plan))
                    XCTAssertEqual(EngramJointKeys.components(of: .pawnWindow5x5, codes, square: plan),
                                   EngramJointKeys.Pair(patch: patch, other: EngramFeatureSet.pawnWindowKey(codes, centre: plan)))
                    distinctJoint.insert(keys[1][encoder])
                }
            }
        }
        XCTAssertGreaterThan(distinctJoint.count, 200, "real positions give many joint keys")
    }

    /// Protects: the fold's bit definition and that a joint key carries no
    /// square (decision M-K1): two squares whose 3×3 window and partner
    /// window agree share the key, where `patch3x3_square` keys differ.
    /// Fails if: the fold changes (a hash of the pair, a shift, the square
    /// added), or the fold is not a function of the pair alone.
    func testTheJointFoldIsSplitMixOfThePatchXorTheOtherKeyWithoutTheSquare() throws {
        XCTAssertEqual(EngramJointKeys.trainingKey(.init(patch: 0, other: 0)), DCMSplitMix64.mix(0))
        let patch: UInt64 = 123_456_789
        let other: UInt64 = (1 << 49) | 5
        XCTAssertEqual(EngramJointKeys.trainingKey(.init(patch: patch, other: other)), DCMSplitMix64.mix(patch) ^ other)
        XCTAssertNotEqual(EngramJointKeys.trainingKey(.init(patch: patch, other: other)),
                          EngramJointKeys.trainingKey(.init(patch: patch, other: other ^ 1)),
                          "one patch, two partner keys: two keys")

        // Kings on a1 (mine) and h8 (theirs), nothing else: d4 and e4 see an
        // empty 3×3 window, an empty 5×5 pawn window and empty knight squares.
        var codes = [UInt8](repeating: 0, count: 64)
        codes[0] = 6
        codes[63] = 12
        let board = EngramSquareCodes(codes: codes)
        let d4 = 3 * 8 + 3, e4 = 3 * 8 + 4
        for featureSet in [EngramBranchFeatureSet.patch3x3PawnWindow5x5, .patch3x3KnightSquares] {
            XCTAssertEqual(featureSet.key(board, square: d4), featureSet.key(board, square: e4), featureSet.rawValue)
        }
        XCTAssertNotEqual(EngramBranchFeatureSet.patch3x3Square.key(board, square: d4),
                          EngramBranchFeatureSet.patch3x3Square.key(board, square: e4))
        XCTAssertEqual(EngramBranchFeatureSet.patch3x3PawnWindow5x5.distinctKeysPerPosition, 1)
        XCTAssertEqual(EngramBranchFeatureSet.patch3x3Square.distinctKeysPerPosition, 64)
    }

    // MARK: - Seeds

    /// Protects: each feature set's seed derives from the init seed, the
    /// branch name and the set name, and `patch3x3_square` keeps the seed a
    /// one-set branch always derived (decision M3); a stated seed is kept.
    /// Fails if: a set's seed ignores its set name (two sets with one seed),
    /// or `patch3x3_square`'s derivation changes (every existing branch
    /// would read other rows).
    func testEachFeatureSetDerivesItsOwnSeed() throws {
        let initSeed: UInt64 = 20_261_205
        XCTAssertEqual(EngramBranchHasher.hashSeed(initSeed: initSeed, branchName: "engram0", featureSet: .patch3x3Square),
                       DCMRandomStreams.childSeed(parent: initSeed, name: "engram/engram0/hash"))
        XCTAssertEqual(EngramBranchHasher.hashSeed(initSeed: initSeed, branchName: "engram0", featureSet: .patch3x3Square),
                       EngramBranchHasher.branchSeed(initSeed: initSeed, branchName: "engram0"))
        for featureSet in [EngramBranchFeatureSet.patch3x3PawnWindow5x5, .patch3x3KnightSquares] {
            XCTAssertEqual(EngramBranchHasher.hashSeed(initSeed: initSeed, branchName: "engram0", featureSet: featureSet),
                           DCMRandomStreams.childSeed(parent: initSeed, name: "engram/engram0/\(featureSet.rawValue)/hash"))
        }
        let left = try Self.architecture([Self.threeSetBranch(seeds: [.derivedFromModelInitSeed, .stated(0),
                                                                       .derivedFromModelInitSeed])])
        let resolved = left.resolvingEngramHashSeeds(initSeed: initSeed)
        let seeds = try XCTUnwrap(resolved.engram?.branches.first).featureSets.map(\.hash.seed)
        let expectedSeeds: [EngramHashSeed] = [
            .stated(EngramBranchHasher.branchSeed(initSeed: initSeed, branchName: "engram0")),
            .stated(0),
            .stated(EngramBranchHasher.hashSeed(initSeed: initSeed, branchName: "engram0", featureSet: .patch3x3KnightSquares)),
        ]
        XCTAssertEqual(seeds, expectedSeeds)
        XCTAssertEqual(Set(seeds).count, 3)
        XCTAssertNoThrow(try resolved.requireEngramHashSeedsStated())
        XCTAssertThrowsError(try left.requireEngramHashSeedsStated())
    }

    // MARK: - Indices

    /// Protects: `engram_indices` lists branches, then each branch's sets,
    /// then each set's heads; each plane holds its set's hasher's row of its
    /// set's key; a one-set branch indexes exactly as it does alone.
    /// Fails if: sets are interleaved or reordered, a set hashes another
    /// set's key or seed, or a head reads another word or bit field.
    func testIndicesListBranchesThenFeatureSetsThenHeads() throws {
        let late = Self.oneSetBranch(name: "late", insertion: .afterBlock(index: 2), seed: 99)
        let arch = try Self.architecture([Self.threeSetBranch(), late])
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        XCTAssertEqual(indexer.totalHeads, Self.totalHeads + 2)
        XCTAssertEqual(indexer.branches.map(\.firstHead), [0, Self.totalHeads])
        XCTAssertEqual(indexer.branches[0].featureSets.map(\.firstHead), [0, 2, 4])
        XCTAssertEqual(indexer.branches[0].featureSets.map(\.featureSet),
                       [.patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3KnightSquares])
        let count = 6
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let indices = try Self.indices(arch, boards: boards, count: count)
        let stride = boards.count / count
        for position in 0..<count {
            let slice = Array(boards[position * stride ..< (position + 1) * stride])
            for branch in indexer.branches {
                for entry in branch.featureSets {
                    let keys = try slice.withUnsafeBufferPointer {
                        try indexer.squareKeys(ofPosition: $0, featureSet: entry.featureSet)
                    }
                    for square in 0..<64 {
                        let rows = entry.hasher.rows(ofKey: keys[square])
                        for (h, row) in rows.enumerated() {
                            let plane = entry.firstHead + h
                            XCTAssertEqual(Int(indices[(position * indexer.totalHeads + plane) * 64 + square]), row,
                                           "position \(position) \(branch.name) \(entry.featureSet.rawValue) head \(h)")
                        }
                    }
                }
            }
        }
        // The one-set branch alone indexes exactly as it does beside the other.
        let alone = try Self.architecture([late])
        let aloneIndices = try Self.indices(alone, boards: boards, count: count)
        for position in 0..<count {
            for plane in 0..<2 {
                for square in 0..<64 {
                    XCTAssertEqual(aloneIndices[(position * 2 + plane) * 64 + square],
                                   indices[(position * indexer.totalHeads + Self.totalHeads + plane) * 64 + square])
                }
            }
        }
    }

    // MARK: - validate()

    /// Protects: a branch reads at least one feature set, each at most once,
    /// each with at least one head of supported rows and positive width; a
    /// head's error names its branch-global index (its table's `h`).
    /// Fails if: an empty or duplicated set list, an empty set or a bad head
    /// in a later set validates.
    func testValidateRefusesMalformedFeatureSetLists() throws {
        func assertInvalid(_ branch: EngramBranch, _ expected: NetworkArchitectureError,
                           file: StaticString = #filePath, line: UInt = #line) throws {
            var arch = try Self.plainArchitecture()
            arch.engram = EngramConfiguration(branches: [branch])
            XCTAssertThrowsError(try arch.validate(), file: file, line: line) { error in
                XCTAssertEqual(error as? NetworkArchitectureError, expected, file: file, line: line)
            }
        }
        var none = Self.threeSetBranch()
        none.featureSets = []
        try assertInvalid(none, .engramBranchWithoutFeatureSets(branch: 0, name: "engram0"))
        var twice = Self.threeSetBranch()
        twice.featureSets[2].featureSet = .patch3x3Square
        try assertInvalid(twice, .engramFeatureSetDuplicated(branch: 0, name: "engram0", featureSet: .patch3x3Square))
        var empty = Self.threeSetBranch()
        empty.featureSets[1].hash.heads = []
        try assertInvalid(empty, .engramBranchWithoutHeads(branch: 0, name: "engram0"))
        var rows = Self.threeSetBranch()
        rows.featureSets[1].hash.heads[1] = EngramHead(rows: 1000, width: 2)
        try assertInvalid(rows, .engramHeadRowsUnsupported(branch: 0, name: "engram0", head: 3, rows: 1000,
                                                           algorithm: .splitmix64BitSlice))
        var width = Self.threeSetBranch()
        width.featureSets[2].hash.heads[0] = EngramHead(rows: 1 << 9, width: 0)
        try assertInvalid(width, .engramHeadWidthNonPositive(branch: 0, name: "engram0", head: 4, width: 0))
        XCTAssertNoThrow(try Self.architecture([Self.threeSetBranch()]))
    }

    // MARK: - Format v14

    /// Protects: format v14 writes `feature_sets` (each `{feature_set,
    /// hash}`) and never the branch-level keys, and reads it back equal; a
    /// v13 branch reads as a one-entry list, logged; a v13 carrier stating
    /// `feature_sets` or a joint set is refused; a v14 branch stating the
    /// branch-level keys or missing `feature_sets` is refused.
    /// Fails if: an old file stops reading, a new form leaks into an old
    /// version, or a retired key is silently ignored.
    func testFormatV14StatesFeatureSetsAndV13ReadsAsOneEntry() throws {
        // The current version itself is pinned in EngramConfigurationTests;
        // this test is about the v13 -> v14 change, which every later
        // format keeps.
        XCTAssertGreaterThanOrEqual(ArchitectureFormat.currentVersion, 14)
        let multi = try Self.architecture([Self.threeSetBranch()])
        let multiObject = try Self.object(multi)
        let branch = try XCTUnwrap(((multiObject["engram"] as? [String: Any])?["branches"] as? [[String: Any]])?.first)
        XCTAssertNil(branch["feature_set"])
        XCTAssertNil(branch["hash"])
        let sets = try XCTUnwrap(branch["feature_sets"] as? [[String: Any]])
        XCTAssertEqual(sets.compactMap { $0["feature_set"] as? String },
                       ["patch3x3_square", "patch3x3_pawn_window5x5", "patch3x3_knight_squares"])
        XCTAssertEqual(try Self.decode(multiObject, version: 14).0, multi)

        // v13: the one-set form reads as a one-entry list, recorded.
        let single = try Self.architecture([Self.oneSetBranch()])
        let v13Object = try Self.inV13Form(try Self.object(single))
        let (fromV13, v13Format) = try Self.decode(v13Object, version: 13)
        XCTAssertEqual(fromV13, single)
        XCTAssertTrue(v13Format.legacyLog.resolutions.contains { $0.contains("feature_sets := [feature_set + hash]") },
                      "\(v13Format.legacyLog.resolutions)")
        // ...and a v13 carrier may not state the list, nor a joint set.
        XCTAssertThrowsError(try Self.decode(try Self.object(single), version: 13)) { error in
            guard case .fieldNewerThanFormat(let field, let introduced, _, let version, _)?
                    = error as? ArchitectureFormat.FormatError else { return XCTFail("\(error)") }
            XCTAssertEqual(field, "feature_sets")
            XCTAssertEqual(introduced, 14)
            XCTAssertEqual(version, 13)
        }
        var jointAtV13 = v13Object
        var engram = try XCTUnwrap(jointAtV13["engram"] as? [String: Any])
        var branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        branches[0]["feature_set"] = "patch3x3_pawn_window5x5"
        engram["branches"] = branches
        jointAtV13["engram"] = engram
        XCTAssertThrowsError(try Self.decode(jointAtV13, version: 13)) { error in
            guard case .fieldNewerThanFormat(let field, let introduced, _, _, _)?
                    = error as? ArchitectureFormat.FormatError else { return XCTFail("\(error)") }
            XCTAssertEqual(field, "feature_set patch3x3_pawn_window5x5")
            XCTAssertEqual(introduced, 14)
        }

        // v14: the branch-level keys are retired; the list is required.
        XCTAssertThrowsError(try Self.decode(v13Object, version: 14)) { error in
            guard case .retiredField(let field, let retiredIn, _, _, _, let replacedBy)?
                    = error as? ArchitectureFormat.FormatError else { return XCTFail("\(error)") }
            XCTAssertTrue(["feature_set", "hash"].contains(field), field)
            XCTAssertEqual(retiredIn, 14)
            XCTAssertEqual(replacedBy, ["feature_sets"])
        }
        var missing = try Self.object(single)
        engram = try XCTUnwrap(missing["engram"] as? [String: Any])
        branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        branches[0].removeValue(forKey: "feature_sets")
        engram["branches"] = branches
        missing["engram"] = engram
        XCTAssertThrowsError(try Self.decode(missing, version: 14)) { error in
            guard case .missingRequiredField(let field, _, _, _)? = error as? ArchitectureFormat.FormatError else {
                return XCTFail("\(error)")
            }
            XCTAssertEqual(field, "feature_sets")
        }
    }

    /// Protects: a format-v13 Engram model file (one feature set) loads as
    /// the same architecture with its weights bit for bit, and a network
    /// built from it computes exactly what the original computed — the same
    /// indices, the same outputs.
    /// Fails if: the v14 reader refuses or reshapes an existing v13 Engram
    /// file, or reads its branch into other tables or rows.
    func testAV13EngramModelFileLoadsBuildsAndIndexesAsBefore() async throws {
        try requireMetal()
        let arch = try Self.architecture([Self.oneSetBranch()])
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 8)) }
        let weights = try await network.exportWeights()
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "v13")
        let current = try await Self.offThePool {
            try SafetensorsModelIO.encode(
                modelID: "20261205-1-VTHR", createdAtUnix: 1_790_000_000, metadata: meta, weights: weights,
                architecture: arch, includesVelocity: false,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        }
        let (tensors, decodedMetadata) = try await Self.offThePool { try SafetensorsFile.decode(current) }
        var metadata = decodedMetadata
        metadata.removeValue(forKey: SafetensorsFile.contentHashKey)
        metadata[SafetensorsModelIO.Key.formatVersion] = "13"
        let archText = try XCTUnwrap(metadata[SafetensorsModelIO.Key.architecture])
        metadata[SafetensorsModelIO.Key.architecture] = try Self.jsonText(try Self.inV13Form(try Self.jsonObject(archText)))
        let v13Metadata = metadata
        let v13 = try await Self.offThePool { try SafetensorsFile.encode(tensors: tensors, metadata: v13Metadata) }

        let decoded = try await Self.offThePool {
            try SafetensorsModelIO.decode(v13, valueHead: .asStored, source: "v13.safetensors")
        }
        XCTAssertEqual(decoded.architectureFormat.formatVersion, 13)
        XCTAssertEqual(decoded.architecture, arch)
        XCTAssertTrue(decoded.architectureFormat.legacyLog.resolutions.contains { $0.contains("feature_sets := ") })
        XCTAssertEqual(decoded.file.weights.count, weights.count)
        for (a, b) in zip(weights, decoded.file.weights) { XCTAssertTrue(Self.bitIdentical(a, b)) }
        let decodedArchitecture = decoded.architecture
        let count = 8
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        XCTAssertEqual(try Self.indices(decodedArchitecture, boards: boards, count: count),
                       try Self.indices(arch, boards: boards, count: count))
        let reloaded = try await Self.offThePool {
            try ChessNetwork(arch: decodedArchitecture, initialization: .overwrittenByLoad)
        }
        try await reloaded.loadWeights(decoded.file.weights)
        let expected = try await Self.outputs(network)
        let actual = try await Self.outputs(reloaded)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "v13 outputs")
    }

    // MARK: - Graph

    /// Protects: a 3-set branch is one branch: its plan holds every set's
    /// tables in global head order and one value and one key projection over
    /// Σwidth of every head; per square, v = W_V·e and k = W_K·e with e the
    /// rows of every head of every set joined in that order, and one gate.
    /// Fails if: a set gets its own projection, sets are joined in another
    /// order, or a set's head reads another set's index plane.
    func testAThreeSetBranchProjectsTheJoinedRowsOfEverySet() async throws {
        try requireMetal()
        let arch = try Self.architecture([Self.threeSetBranch(insertion: .afterBlock(index: 1))])
        let plan = arch.weightTensorPlan().filter { $0.name.hasPrefix("engram0.") }
        let heads = Self.setHeads.flatMap(\.1)
        XCTAssertEqual(plan.map(\.name), (0..<Self.totalHeads).map { "engram0.table\($0).weight" }
                       + ["engram0.value.weight", "engram0.key.weight"])
        XCTAssertEqual(plan.prefix(Self.totalHeads).map(\.shape), heads.map { [$0.rows, $0.width] })
        XCTAssertEqual(plan[Self.totalHeads].shape, [32, Self.joinedWidth, 1, 1])
        XCTAssertEqual(plan[Self.totalHeads + 1].shape, [32, Self.joinedWidth, 1, 1])

        let network = try await Self.offThePool {
            try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 3), analysisTaps: true)
        }
        let count = 4
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let taps = try await network.evaluateAnalysisTaps(boards: boards, count: count)
        let value = try XCTUnwrap(taps.first { $0.name == "engram0_value" })
        let key = try XCTUnwrap(taps.first { $0.name == "engram0_key" })
        let gate = try XCTUnwrap(taps.first { $0.name == "engram0_gate" })
        let channels = 32
        XCTAssertEqual(value.shape, [count, channels, 8, 8])
        XCTAssertEqual(key.shape, [count, channels, 8, 8])
        XCTAssertEqual(gate.shape, [count, 1, 8, 8])

        let weights = try await network.exportWeights()
        let tables = try (0..<Self.totalHeads).map { weights[try Self.planIndex("engram0.table\($0).weight", in: arch)] }
        let valueWeights = weights[try Self.planIndex("engram0.value.weight", in: arch)]
        let keyWeights = weights[try Self.planIndex("engram0.key.weight", in: arch)]
        let indices = try Self.indices(arch, boards: boards, count: count)
        var worst = 0.0, scale = 0.0
        for b in 0..<count {
            for square in 0..<64 {
                var joined: [Double] = []
                for (h, head) in heads.enumerated() {
                    let row = Int(indices[(b * Self.totalHeads + h) * 64 + square])
                    joined += (0..<head.width).map { Double(tables[h][row * head.width + $0]) }
                }
                XCTAssertEqual(joined.count, Self.joinedWidth)
                for c in 0..<channels {
                    var expectedValue = 0.0, expectedKey = 0.0
                    for w in 0..<Self.joinedWidth {
                        expectedValue += Double(valueWeights[c * Self.joinedWidth + w]) * joined[w]
                        expectedKey += Double(keyWeights[c * Self.joinedWidth + w]) * joined[w]
                    }
                    let tapIndex = (b * channels + c) * 64 + square
                    worst = max(worst, abs(Double(value.values[tapIndex]) - expectedValue),
                                abs(Double(key.values[tapIndex]) - expectedKey))
                    scale = max(scale, abs(expectedValue), abs(expectedKey))
                }
            }
        }
        XCTAssertGreaterThan(scale, 0.1, "a non-trivial projection")
        XCTAssertLessThan(worst, 1e-4 * scale, "largest error \(worst) at scale \(scale)")
        XCTAssertTrue(gate.values.allSatisfy { $0 > 0 && $0 < 1 })
    }

    // MARK: - Training

    /// Protects: one training step moves every set's tables, and only rows
    /// the batch looked up through that set's own index planes.
    /// Fails if: a set's tables get no gradient (left out of the joined
    /// rows or the trainables), or a set's gradient lands at another set's
    /// rows.
    func testOneTrainingStepMovesEveryFeatureSetsTables() async throws {
        try requireMetal()
        let arch = try Self.architecture([Self.threeSetBranch()])
        let trainer = try await Self.offThePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.1, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
                momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch,
                initialization: .seeded(initSeed: 3))
        }
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let names = arch.weightTensorPlan().map(\.name)
        let before = Dictionary(uniqueKeysWithValues: zip(names, try await trainer.network.exportWeights()))
        let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
        XCTAssertNotNil(timing)
        let after = Dictionary(uniqueKeysWithValues: zip(names, try await trainer.network.exportWeights()))
        let captured = try await trainer.captureLastBatch()
        let batch = try XCTUnwrap(captured)
        let indices = try Self.indices(arch, boards: batch.boards, count: batch.batchSize)
        for (h, head) in Self.setHeads.flatMap(\.1).enumerated() {
            let name = "engram0.table\(h).weight"
            var looked = Set<Int>()
            for position in 0..<batch.batchSize {
                for square in 0..<64 { looked.insert(Int(indices[(position * Self.totalHeads + h) * 64 + square])) }
            }
            let a = try XCTUnwrap(after[name]), b = try XCTUnwrap(before[name])
            var moved = Set<Int>()
            for row in 0..<head.rows where (0..<head.width).contains(where: { a[row * head.width + $0] != b[row * head.width + $0] }) {
                moved.insert(row)
            }
            XCTAssertGreaterThan(moved.count, 0, name)
            XCTAssertTrue(moved.isSubset(of: looked), "\(name): moved rows the batch never looked up")
        }
    }

    // MARK: - Persistence and graft

    /// Protects: a multi-set model file round-trips bit for bit — the
    /// architecture with every set and seed, every table, the outputs.
    /// Fails if: a set, a seed or a table is dropped or reordered on write
    /// or read.
    func testAMultiSetModelFileRoundTripsBitExact() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture([Self.threeSetBranch()], dataType: .bFloat16)
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 21)) }
        let weights = try await network.exportWeights()
        let url = try await CheckpointManager.saveModel(
            weights: weights, modelID: "20261205-2-MSET", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "multi-set"),
            architecture: arch, lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest", modelsDirectory: directory)
        let loaded = try await Self.offThePool { try CheckpointManager.loadModelFile(at: url) }
        XCTAssertEqual(loaded.architecture, arch)
        XCTAssertEqual(loaded.weights.count, weights.count)
        for (a, b) in zip(weights, loaded.weights) { XCTAssertTrue(Self.bitIdentical(a, b)) }
        let reloaded = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
        try await reloaded.loadWeights(loaded.weights)
        let expected = try await Self.outputs(network)
        let actual = try await Self.outputs(reloaded)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "outputs")

        let description = try await Self.offThePool { try ModelDescription.describe(fileAt: url) }
        let layout = try XCTUnwrap(try description.jsonObject()["engram_layout"] as? [[String: Any]])
        let sets = try XCTUnwrap(layout.first?["feature_sets"] as? [[String: Any]])
        XCTAssertEqual(sets.compactMap { $0["first_head"] as? Int }, [0, 2, 4])
        XCTAssertEqual(sets.compactMap { $0["hash_seed"] as? String }, ["7", "11", "13"])
        XCTAssertTrue(layout.first?["hash_seed"] is NSNull, "several sets: no branch-level seed")
        let heads = try XCTUnwrap(layout.first?["heads"] as? [[String: Any]])
        XCTAssertEqual(heads.compactMap { $0["feature_set"] as? String },
                       ["patch3x3_square", "patch3x3_square", "patch3x3_pawn_window5x5", "patch3x3_pawn_window5x5",
                        "patch3x3_knight_squares"])
        XCTAssertEqual(heads.compactMap { $0["bit_offset"] as? Int }, [0, 10, 0, 11, 0], "each set's own words")
    }

    /// Protects: a graft adds a multi-set branch to a step-0 plain model
    /// (the shape of an Engram POC on R-mxrv's architecture): every set's
    /// left-out seed is derived per set from the graft's init seed, the
    /// zero value projection keeps the outputs exactly, and a regraft that
    /// copies the branch keeps each set's seed from its source.
    /// Fails if: the graft derives one seed for every set, a set's seed
    /// ignores its copied source, or the branch changes the outputs.
    func testAGraftAddsAMultiSetBranchToAStepZeroPlainModel() async throws {
        try requireMetal()
        let sourceArch = try Self.plainArchitecture()
        let target = try Self.architecture([Self.threeSetBranch(
            seeds: [.derivedFromModelInitSeed, .derivedFromModelInitSeed, .derivedFromModelInitSeed], valueInit: .zero)])
        let sourceNetwork = try await Self.offThePool {
            try ChessNetwork(arch: sourceArch, initialization: .seeded(initSeed: 17))
        }
        let sourceWeights = try await sourceNetwork.exportWeights()
        let sourceData = try await Self.offThePool {
            try SafetensorsModelIO.encode(
                modelID: "20261205-3-SRCE", createdAtUnix: 1_790_000_000,
                metadata: ModelCheckpointMetadata(creator: "test", trainingStep: 0, parentModelID: "", notes: "step 0"),
                weights: sourceWeights,
                architecture: sourceArch, includesVelocity: false,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        }
        func graft(_ data: Data, initSeed: UInt64, modelID: String) async throws -> ModelDerivation.GraftResult {
            try await Self.offThePool {
                let fresh = try GraftFreshTarget.build(architecture: target, initSeed: initSeed)
                return try ModelDerivation.graft(
                    sourceData: data, sourceName: "source.safetensors", fresh: fresh, targetLabel: "multi-set target",
                    targetPreset: nil, map: .empty, initSeedOrigin: .entered, newModelID: modelID,
                    createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)
            }
        }
        let graftInitSeed: UInt64 = 99
        let grafted = try await graft(sourceData, initSeed: graftInitSeed, modelID: "20261205-4-GRFT")
        let decoded = try await Self.offThePool {
            try SafetensorsModelIO.decode(grafted.data, valueHead: .asStored, source: "graft")
        }
        let seeds = try XCTUnwrap(decoded.architecture.engram?.branches.first).featureSets.map(\.hash.seed)
        let expectedSeeds: [EngramHashSeed] = Self.setHeads.map {
            EngramHashSeed.stated(EngramBranchHasher.hashSeed(initSeed: graftInitSeed, branchName: "engram0", featureSet: $0.0))
        }
        XCTAssertEqual(seeds, expectedSeeds)
        XCTAssertEqual(Set(grafted.initialized), Set(target.weightTensorPlan().map(\.name).filter { $0.hasPrefix("engram0.") }))
        let decodedArchitecture = decoded.architecture
        let network = try await Self.offThePool {
            try ChessNetwork(arch: decodedArchitecture, initialization: .overwrittenByLoad)
        }
        try await network.loadWeights(decoded.file.weights)
        let expected = try await Self.outputs(sourceNetwork)
        let actual = try await Self.outputs(network)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "a zero value projection adds nothing")

        // A regraft copies every table, so each set keeps its source's seed.
        let regrafted = try await graft(grafted.data, initSeed: 5, modelID: "20261205-5-RGFT")
        let regraftedArchitecture = try await Self.offThePool {
            try SafetensorsModelIO.decode(regrafted.data, valueHead: .asStored, source: "regraft").architecture
        }
        XCTAssertEqual(try XCTUnwrap(regraftedArchitecture.engram?.branches.first).featureSets.map(\.hash.seed), seeds)
        XCTAssertTrue(Set(regrafted.copied).isSuperset(of: (0..<Self.totalHeads).map { "engram0.table\($0).weight" }))
    }

    // MARK: - Logs, summary, analyzer

    /// Protects: a multi-set branch's `[ENGRAM] config` line names every
    /// set, seed and word count and how the heads split among the sets, and
    /// the reader gets them back (with each head's key floor); a one-set
    /// line keeps format v13's fields (no `set_heads=`); the `[ARCH]` clause
    /// lists each set's seed.
    /// Fails if: the writer drops a set or the split, or the reader assigns
    /// heads to the wrong set.
    func testConfigLineSummaryAndReaderNameEverySet() throws {
        let arch = try Self.architecture([Self.threeSetBranch()])
        let line = try XCTUnwrap(try EngramLog.configLines(architecture: arch, event: .networkBuild(bnMode: "inference")).first)
        XCTAssertTrue(line.contains(" feature_set=patch3x3_square+patch3x3_pawn_window5x5+patch3x3_knight_squares "), line)
        XCTAssertTrue(line.contains(" seed=7+11+13 "), line)
        XCTAssertTrue(line.contains(" words=1+1+1 "), line)
        XCTAssertTrue(line.contains(" set_heads=2+2+1 "), line)
        XCTAssertTrue(line.contains(" heads=1024x8@w0:0+10,512x4@w0:10+9,2048x4@w0:0+11,1024x2@w0:11+10,512x6@w0:0+9 "), line)
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let parsed = try EngramLog.parseConfigLine(Substring(line), malformed: malformed)
        XCTAssertEqual(parsed.featureSets.map(\.featureSet), [.patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3KnightSquares])
        XCTAssertEqual(parsed.featureSets.map(\.heads), [2, 2, 1])
        XCTAssertEqual(parsed.heads, Self.setHeads.flatMap(\.1))
        XCTAssertEqual(parsed.distinctKeysPerPositionByHead, [64, 64, 1, 1, 1])

        let single = try Self.architecture([Self.oneSetBranch()])
        let singleLine = try XCTUnwrap(try EngramLog.configLines(architecture: single, event: .networkBuild(bnMode: "inference")).first)
        XCTAssertFalse(singleLine.contains("set_heads="), singleLine)
        XCTAssertTrue(singleLine.contains(" feature_set=patch3x3_square insertion="), singleLine)
        XCTAssertEqual(try EngramLog.parseConfigLine(Substring(singleLine), malformed: malformed).distinctKeysPerPositionByHead,
                       [64, 64])

        XCTAssertTrue(single.engramClause.contains("engram0(patch3x3_square after_block 0, hash splitmix64_bit_slice seed 7, heads "),
                      single.engramClause)
        XCTAssertTrue(arch.engramClause.contains("engram0(after_block 0, feature sets patch3x3_square{hash splitmix64_bit_slice "
                                                 + "seed 7, heads 1x1024x8+1x512x4} patch3x3_pawn_window5x5{"), arch.engramClause)
        XCTAssertEqual(EngramLog.provenanceField(arch.engram), "engram=1[engram0:1x1024x8+1x512x4/1x2048x4+1x1024x2/1x512x6]")
    }

    /// Protects: `--analyze-engram` reads a multi-set file: one report head
    /// per table, each with its feature set, collisions counted on that
    /// set's keys, joint-key patterns shown as their key (the fold cannot be
    /// undone), and the JSON naming each head's set.
    /// Fails if: the analyzer assumes one set (decoding a joint key as a
    /// 3×3 window traps), or counts a head's collisions on another set's keys.
    func testTheAnalyzerReportsEachHeadWithItsFeatureSet() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture([Self.threeSetBranch()])
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 17)) }
        let date = Date(timeIntervalSince1970: 1_790_000_000)
        let lineage = try LineageTracker.mintRecord(
            pathKind: .newModel, argv: ["DrewsChessMachine", "--test"],
            initialization: ModelInitRecord(initSeed: 17, scheme: WeightInitScheme.current, seedSource: .recorded(.entered),
                                            runningStatisticsStart: .unrecorded,
                                            computeDataType: .recorded(arch.computeDataType)),
            naming: .unnamedWithoutPreset, at: date)
        let url = try await CheckpointManager.saveModel(
            weights: try await network.exportWeights(), modelID: "20261205-6-ANLZ", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "analyzer"),
            architecture: arch, lineage: lineage, testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest",
            at: date, modelsDirectory: directory)
        let file = try await Self.offThePool { try CheckpointManager.loadModelFile(at: url) }
        let testSets: [ProbeTestSet] = LichessProbeData.modelFileTestSets.map {
            ProbeTestSet(id: "\($0.id)-16", title: $0.title, description: $0.description,
                         fingerprintSHA256: "test subset", probes: Array($0.probes.prefix(16)))
        }
        let positions = EngramAnalysisPositions.testSets(testSets, requested: 32)
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: file, path: url.path, positions: positions, testSets: testSets)
        // Each set's distinct keys over the sample, counted apart from the
        // analyzer: the collision picture of a head must count its own set's.
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        let planes = positions.encoded(0..<positions.count, arch.inputEncoding)
        let stride = try indexer.inputCount(positions: 1)
        var distinctKeys: [EngramBranchFeatureSet: Set<UInt64>] = [:]
        for position in 0..<positions.count {
            let slice = Array(planes[position * stride ..< (position + 1) * stride])
            for featureSet in EngramBranchFeatureSet.allCases {
                let keys = try slice.withUnsafeBufferPointer { try indexer.squareKeys(ofPosition: $0, featureSet: featureSet) }
                distinctKeys[featureSet, default: []].formUnion(keys)
            }
        }
        let branch = try XCTUnwrap(report.branches.first)
        XCTAssertEqual(branch.heads.map(\.head), Array(0..<Self.totalHeads))
        XCTAssertEqual(branch.heads.map(\.featureSet),
                       [.patch3x3Square, .patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3PawnWindow5x5,
                        .patch3x3KnightSquares])
        for head in branch.heads {
            XCTAssertEqual(head.collisions.lookups, 32 * 64, "head \(head.head)")
            XCTAssertEqual(head.table.drift?.neverMovedRows, head.table.rows, "head \(head.head): fresh tables")
        }
        for head in branch.heads {
            XCTAssertEqual(head.collisions.distinctPatterns, distinctKeys[head.featureSet]?.count,
                           "head \(head.head) (\(head.featureSet.rawValue))")
        }
        XCTAssertNotEqual(distinctKeys[.patch3x3Square]?.count, distinctKeys[.patch3x3PawnWindow5x5]?.count,
                          "the sets' keys differ, so a head counting another set's keys is caught")
        let jointPattern = try XCTUnwrap(branch.heads[2].collisions.mostShared.first?.topPatterns.first)
        XCTAssertTrue(jointPattern.text(featureSet: .patch3x3PawnWindow5x5).window.hasPrefix("joint:"))
        let lines = report.textLines.joined(separator: "\n")
        XCTAssertTrue(lines.contains("joint:"), lines)
        let heads = try XCTUnwrap((report.jsonObject["branches"] as? [[String: Any]])?.first?["heads"] as? [[String: Any]])
        XCTAssertEqual(heads.compactMap { $0["feature_set"] as? String }.count, Self.totalHeads)
    }


    // MARK: - The indexer's flat key forms

    /// Random square codes on every square — pieces on the edges and the
    /// back ranks included, pawns anywhere — as encoded planes, `count`
    /// positions of `planeCount` planes. Not chess positions: the keys read
    /// codes, not legality, and the edges are where the flat forms' border
    /// reads matter.
    private static func randomCodePlanes(_ count: Int, planeCount: Int, seed: UInt64) -> [Float] {
        var generator = DCMRandom(seed: seed)
        var planes = [Float](repeating: 0, count: count * planeCount * 64)
        for position in 0..<count {
            for square in 0..<64 {
                let code = generator.nextBounded(25)          // about half the squares empty
                guard code >= 1, code <= 12 else { continue }
                planes[(position * planeCount + Int(code) - 1) * 64 + square] = 1
            }
        }
        return planes
    }

    /// Protects: the indexer's flat, allocation-free key forms (a 2-square
    /// grid border, the joint keys built from the `patch3x3_square` key's
    /// patch) equal the one definition — `EngramBranchFeatureSet.key`, that is
    /// `EngramJointKeys.trainingKey(EngramJointKeys.components(…))` — bit for
    /// bit on every square, edges and corners included; and `computeIndices`
    /// hashes them right whatever the order of the sets, with or without a
    /// `patch3x3_square` set to take the patch from.
    /// Fails if: a window slot, knight jump, pawn code or border read is
    /// wrong in the flat form, or the patch is taken from another slot.
    func testTheIndexersFlatKeysEqualTheAnalysisDefinitionOnEveryEdge() throws {
        let arch = try Self.architecture([Self.threeSetBranch()])
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        let planeCount = arch.inputEncoding.planeCount
        let count = 300
        let planes = Self.randomCodePlanes(count, planeCount: planeCount, seed: 20_261_206)
        let stride = planeCount * 64
        var compared = 0
        for position in 0..<count {
            let slice = Array(planes[position * stride ..< (position + 1) * stride])
            let codes = try Self.squareCodes(slice)
            // The three patch-based sets this test covers (the directional rays,
            // added later, have their own: EngramDirectionalRayTests).
            for featureSet in [EngramBranchFeatureSet.patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3KnightSquares] {
                let keys = try slice.withUnsafeBufferPointer { try indexer.squareKeys(ofPosition: $0, featureSet: featureSet) }
                for row in 0..<8 {
                    for col in 0..<8 {
                        let plan = (7 - row) * 8 + col
                        let expected: UInt64
                        switch featureSet {
                        case .patch3x3Square:
                            expected = EngramFeatureVariant.patch3x3Square.key(codes, square: plan)
                        case .patch3x3PawnWindow5x5:
                            expected = EngramJointKeys.trainingKey(EngramJointKeys.components(of: .pawnWindow5x5, codes, square: plan))
                        case .patch3x3KnightSquares:
                            expected = EngramJointKeys.trainingKey(EngramJointKeys.components(of: .knightSquares, codes, square: plan))
                        case .rayRank, .rayFile, .rayDiagonal, .rayAntidiagonal:
                            preconditionFailure("not one of this test's sets")
                        }
                        XCTAssertEqual(keys[row * 8 + col], expected, "\(featureSet.rawValue) position \(position) square \(plan)")
                        XCTAssertEqual(featureSet.key(codes, square: plan), expected)
                        compared += 1
                    }
                }
            }
        }
        XCTAssertEqual(compared, count * 64 * 3)

        // computeIndices with the sets in other orders, and without a
        // `patch3x3_square` set (the patch then comes from the spare slot).
        let orders: [[EngramBranchFeatureSet]] = [
            [.patch3x3KnightSquares, .patch3x3PawnWindow5x5],
            [.patch3x3PawnWindow5x5, .patch3x3Square, .patch3x3KnightSquares],
        ]
        let indexed = 40
        let boards = Array(planes.prefix(indexed * stride))
        for order in orders {
            let branch = EngramBranch(
                name: "engram0",
                featureSets: order.enumerated().map { index, featureSet in
                    EngramFeatureSetHash(featureSet: featureSet, hash: EngramHash(
                        algorithm: .splitmix64BitSlice, seed: UInt64(31 + index),
                        heads: [EngramHead(rows: 1 << 10, width: 4), EngramHead(rows: 1 << 9, width: 4)]))
                },
                insertion: .afterBlock(index: 0), placement: .afterOutputNorm, tableInit: .normal(std: 0.35),
                valueInit: .standard, keyInit: .standard, gate: .keyValueDot, storage: .modelComputeDtype)
            let ordered = try Self.architecture([branch])
            let orderedIndexer = try XCTUnwrap(try EngramIndexer.make(for: ordered))
            let indices = try Self.indices(ordered, boards: boards, count: indexed)
            for position in 0..<indexed {
                let slice = Array(boards[position * stride ..< (position + 1) * stride])
                let codes = try Self.squareCodes(slice)
                for entry in orderedIndexer.branches[0].featureSets {
                    for row in 0..<8 {
                        for col in 0..<8 {
                            let rows = entry.hasher.rows(ofKey: entry.featureSet.key(codes, square: (7 - row) * 8 + col))
                            for (h, expected) in rows.enumerated() {
                                let actual = indices[(position * orderedIndexer.totalHeads + entry.firstHead + h) * 64 + row * 8 + col]
                                XCTAssertEqual(Int(actual), expected, "\(order.map(\.rawValue)) \(entry.featureSet.rawValue) head \(h)")
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - A v13 file written by a pre-v14 build

    private final class BundleMarker {}

    private static func resourceURL(_ name: String, _ fileExtension: String) throws -> URL {
        try XCTUnwrap(Bundle(for: BundleMarker.self).url(forResource: name, withExtension: fileExtension),
                      "test bundle resource \(name).\(fileExtension)")
    }

    /// Whether two JSON values agree: integers (counts, rows, keys), strings,
    /// booleans and nulls exactly; floating-point numbers to 1e-5 relative —
    /// a few fp32 roundings of GPU outputs and the statistics over them, far
    /// below what a changed row, index or forward pass moves; objects key
    /// for key, arrays element for element. Returns the first difference's
    /// path, or nil.
    private static func jsonDifference(_ a: Any, _ b: Any, path: String = "") -> String? {
        switch (a, b) {
        case (let x as [String: Any], let y as [String: Any]):
            guard Set(x.keys) == Set(y.keys) else {
                return "\(path): keys \(x.keys.sorted()) vs \(y.keys.sorted())"
            }
            for key in x.keys.sorted() {
                if let difference = jsonDifference(x[key] as Any, y[key] as Any, path: "\(path).\(key)") { return difference }
            }
            return nil
        case (let x as [Any], let y as [Any]):
            guard x.count == y.count else { return "\(path): \(x.count) vs \(y.count) elements" }
            for (index, (u, v)) in zip(x, y).enumerated() {
                if let difference = jsonDifference(u, v, path: "\(path)[\(index)]") { return difference }
            }
            return nil
        case (let x as NSNumber, let y as NSNumber):
            let xBool = CFGetTypeID(x) == CFBooleanGetTypeID(), yBool = CFGetTypeID(y) == CFBooleanGetTypeID()
            guard xBool == yBool else { return "\(path): a boolean and a number, \(x) vs \(y)" }
            if xBool { return x.boolValue == y.boolValue ? nil : "\(path): \(x) vs \(y)" }
            let xFloat = CFNumberIsFloatType(x), yFloat = CFNumberIsFloatType(y)
            if !xFloat && !yFloat { return x == y ? nil : "\(path): \(x) vs \(y)" }
            let u = x.doubleValue, v = y.doubleValue
            if u == v { return nil }
            return abs(u - v) <= 1e-5 * max(1, abs(u), abs(v)) ? nil : "\(path): \(u) vs \(v)"
        case (let x as String, let y as String):
            return x == y ? nil : "\(path): \(x) vs \(y)"
        case (is NSNull, is NSNull):
            return nil
        default:
            return "\(path): \(type(of: a)) \(a) vs \(type(of: b)) \(b)"
        }
    }

    /// Protects: a format-v13 Engram model file written by the build before
    /// v14 (DCM-2861-c700f54f, frozen; `Resources/EngramV13/`, minted by its
    /// `--new-model` from `engram-v13-dcm2861-architecture.json`, init seed 1)
    /// loads as its one-feature-set branch with its stated hash seed, and this
    /// build's `--analyze-engram` of it reproduces what that build's printed
    /// (`engram-v13-dcm2861-analysis.json`, `--positions 512`): every head's
    /// collision picture (rows the sample's indices select: rows touched,
    /// distinct patterns, the most-shared rows and their patterns), row
    /// norms and drift from the rebuilt initial rows, the projections'
    /// spectra, the gate α from the forward pass, and both test sets scored
    /// with the branch on and off. The reference is that build's output, not
    /// this build's, so a change in how this build reads a v13 file, hashes
    /// its keys or computes the branch fails here.
    /// Fails if: the v13 branch reads differently, a key, seed, row or bit
    /// field moves, or the forward pass changes.
    func testAV13FileFromThePreV14BuildReproducesThatBuildsAnalysis() async throws {
        try requireMetal()
        let url = try Self.resourceURL("engram-v13-dcm2861", "safetensors")
        let data = try await Self.offThePool { try Data(contentsOf: url) }
        let decoded = try await Self.offThePool {
            try SafetensorsModelIO.decode(data, valueHead: .asStored, source: "engram-v13-dcm2861.safetensors")
        }
        XCTAssertEqual(decoded.architectureFormat.formatVersion, 13)
        let branch = try XCTUnwrap(decoded.architecture.engram?.branches.first)
        XCTAssertEqual(branch.featureSets.map(\.featureSet), [.patch3x3Square])
        XCTAssertEqual(branch.featureSets.first?.hash.seed, .stated(639_904_576_997_009_260))
        XCTAssertEqual(branch.heads, [EngramHead(rows: 256, width: 4), EngramHead(rows: 128, width: 2)])

        let file = try await Self.offThePool { try CheckpointManager.loadModelFile(at: url) }
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: file, path: "engram-v13-dcm2861.safetensors",
            positions: .testSets(LichessProbeData.modelFileTestSets, requested: 512),
            testSets: LichessProbeData.modelFileTestSets)
        var actual = try XCTUnwrap(JSONSerialization.jsonObject(
            with: JSONSerialization.data(withJSONObject: report.jsonObject)) as? [String: Any])
        // The fields this build adds: each head's feature set, and its
        // drift's `moved_rows_distance` (build 2917, analyzer coverage: the
        // distance over moved rows only).
        var branches = try XCTUnwrap(actual["branches"] as? [[String: Any]])
        var heads = try XCTUnwrap(branches.first?["heads"] as? [[String: Any]])
        for index in heads.indices {
            XCTAssertEqual(heads[index].removeValue(forKey: "feature_set") as? String, "patch3x3_square")
            // Lineage schema 8: this fp32 file's record predates the minting
            // precision, and an fp32 file may hold a narrower mint's rounded
            // draw (Load as Float32), so each head's initial rows — and with
            // them its drift — are unrecorded, with that reason; DCM-2861
            // compared against an fp32 draw. Checked here, then left out of
            // the comparison on both sides.
            let initial = try XCTUnwrap(heads[index].removeValue(forKey: "initial_values") as? [String: Any])
            XCTAssertEqual(initial["recorded"] as? Bool, false, "head \(index)")
            XCTAssertTrue((initial["reason"] as? String)?.contains("lineage schema 8") ?? false, "head \(index): \(initial)")
            XCTAssertTrue(heads[index].removeValue(forKey: "drift") is NSNull, "head \(index): drift is unrecorded")
        }
        branches[0]["heads"] = heads
        actual["branches"] = branches

        let goldenData = try Data(contentsOf: try Self.resourceURL("engram-v13-dcm2861-analysis", "json"))
        let golden = try XCTUnwrap(JSONSerialization.jsonObject(with: goldenData) as? [String: Any])
        XCTAssertEqual(golden["build"] as? Int, 2861)
        var expected = try XCTUnwrap(golden["file"] as? [String: Any])
        var expectedBranches = try XCTUnwrap(expected["branches"] as? [[String: Any]])
        var expectedHeads = try XCTUnwrap(expectedBranches.first?["heads"] as? [[String: Any]])
        XCTAssertEqual(expectedHeads.count, heads.count)
        for index in expectedHeads.indices {
            XCTAssertNotNil(expectedHeads[index].removeValue(forKey: "initial_values"), "golden head \(index)")
            XCTAssertNotNil(expectedHeads[index].removeValue(forKey: "drift"), "golden head \(index)")
        }
        expectedBranches[0]["heads"] = expectedHeads
        expected["branches"] = expectedBranches
        XCTAssertNil(Self.jsonDifference(actual, expected), "this build's analysis differs from DCM-2861's")
    }

    // MARK: - Graft refusals

    private static func sourceModel(_ arch: NetworkArchitecture) async throws -> Data {
        let network = try await offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 17)) }
        let weights = try await network.exportWeights()
        return try await offThePool {
            try SafetensorsModelIO.encode(
                modelID: "20261206-1-SRCE", createdAtUnix: 1_790_000_000,
                metadata: ModelCheckpointMetadata(creator: "test", trainingStep: 1000, parentModelID: "", notes: "source"),
                weights: weights, architecture: arch, includesVelocity: false,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        }
    }

    private static func assertGraftRefusedAsIndexedDifferently(
        _ source: Data, onto target: NetworkArchitecture, map: GraftMap, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        do {
            _ = try await offThePool {
                let fresh = try GraftFreshTarget.build(architecture: target, initSeed: 9)
                return try ModelDerivation.graft(
                    sourceData: source, sourceName: "source.safetensors", fresh: fresh, targetLabel: "target",
                    targetPreset: nil, map: map, initSeedOrigin: .entered, newModelID: "20261206-2-GRFT",
                    createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)
            }
            XCTFail("\(message): the graft was accepted", file: file, line: line)
        } catch {
            guard case ModelDerivation.GraftError.copiedTableIndexedDifferently(let branch, let detail)?
                    = error as? ModelDerivation.GraftError else {
                return XCTFail("\(message): expected copiedTableIndexedDifferently, got \(error)", file: file, line: line)
            }
            XCTAssertEqual(branch, "engram0", message, file: file, line: line)
            XCTAssertTrue(detail.contains("feature set"), "\(message): \(detail)", file: file, line: line)
        }
    }

    /// A branch of `sets` in order, each with `heads`, every seed left out.
    private static func branch(sets: [EngramBranchFeatureSet], heads: [EngramHead]) -> EngramBranch {
        EngramBranch(
            name: "engram0",
            featureSets: sets.map {
                EngramFeatureSetHash(featureSet: $0, hash: EngramHash(algorithm: .splitmix64BitSlice,
                                                                      seed: .derivedFromModelInitSeed, heads: heads))
            },
            insertion: .afterBlock(index: 0), placement: .afterOutputNorm, tableInit: .normal(std: 0.35),
            valueInit: .standard, keyInit: .standard, gate: .keyValueDot, storage: .modelComputeDtype)
    }

    /// Protects: a copied table must come from a head of the same feature
    /// set, even when its bit field, shape and algorithm match: a
    /// `--graft-map` that moves a `patch3x3_square` table onto a joint set's
    /// head, and a target that lists the same sets in another order (its
    /// table h then belongs to another set than the source's table h), are
    /// both refused.
    /// Fails if: the copy is judged by bit field and shape alone, so trained
    /// rows are read by another feature set's keys.
    func testAGraftRefusesATableCopiedOntoAnotherFeatureSetsHead() async throws {
        try requireMetal()
        let heads = [EngramHead(rows: 1 << 10, width: 4), EngramHead(rows: 1 << 9, width: 4)]
        let projectionsDropped = "engram0.value.weight=,engram0.key.weight="

        // A one-set source; its table 0 mapped onto the pawn-window set's
        // head 0 (table 2), same shape and same bit field (word 0, bits 0–9).
        let oneSet = try await Self.sourceModel(
            try Self.architecture([Self.branch(sets: [.patch3x3Square], heads: heads)]).resolvingEngramHashSeeds(initSeed: 1))
        let threeSets = try Self.architecture([Self.branch(
            sets: [.patch3x3Square, .patch3x3PawnWindow5x5, .patch3x3KnightSquares], heads: heads)])
        try await Self.assertGraftRefusedAsIndexedDifferently(
            oneSet, onto: threeSets,
            map: try GraftMap.parse("engram0.table0.weight=engram0.table2.weight,engram0.table1.weight=,"
                                    + projectionsDropped),
            "patch3x3_square table mapped onto a joint set's head")

        // A three-set source grafted onto the same sets in another order: the
        // tables copy by name (same shapes), so the target's pawn-window
        // head 0 would get the source's patch3x3_square table 0.
        let source = try await Self.sourceModel(threeSets.resolvingEngramHashSeeds(initSeed: 1))
        let reordered = try Self.architecture([Self.branch(
            sets: [.patch3x3PawnWindow5x5, .patch3x3Square, .patch3x3KnightSquares], heads: heads)])
        try await Self.assertGraftRefusedAsIndexedDifferently(source, onto: reordered, map: .empty, "reordered sets")
    }
}
