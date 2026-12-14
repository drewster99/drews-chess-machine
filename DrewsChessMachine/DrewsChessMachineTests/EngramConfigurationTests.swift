//
//  EngramConfigurationTests.swift
//  DrewsChessMachineTests
//
//  The Engram data model and format v13 (`ENGRAM_MEMORY_PLAN.md` phase 1):
//  `EngramConfiguration` JSON, the v13 gate on `engram`, `validate()`'s
//  Engram rules, the hash bit layout, the weight plan and parameter count,
//  size guidance's table term, the summary clause, the table init, and the
//  refusal to build an Engram network before the graph builder exists.
//

import XCTest
@testable import DrewsChessMachine

final class EngramConfigurationTests: XCTestCase {

    // MARK: - Fixtures

    private static let engramKey = NetworkArchitecture.CodingKeys.engram.rawValue

    private static func branch(
        name: String = "engram0",
        insertion: EngramInsertion = .afterBlock(index: 0),
        heads: [EngramHead] = Array(repeating: EngramHead(rows: 1 << 20, width: 32), count: 3),
        seed: UInt64 = 0,
        tableInit: EngramTableInit = .normal(std: 0.125),
        gate: EngramGate = .keyValueDot,
        storage: EngramStorage = .modelComputeDtype
    ) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: heads),
            tableInit: tableInit, valueInit: .zero, keyInit: .standard, gate: gate, storage: storage)
    }

    /// The current preset (5 blocks of 128 channels, bf16) with `branches`.
    private static func architecture(_ branches: [EngramBranch]) -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.engram = EngramConfiguration(branches: branches)
        return arch
    }

    /// A two-width tower: stem and blocks 0–1 at 64 channels, blocks 2–4 at
    /// 128, so the trunk width depends on the insertion point.
    private static func twoWidthArchitecture(_ branches: [EngramBranch]) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        var narrow = arch.blockGroups[0]
        narrow.count = 2
        narrow.channels = 64
        var wide = arch.blockGroups[0]
        wide.count = 3
        arch.blockGroups = [narrow, wide]
        arch.engram = EngramConfiguration(branches: branches)
        try arch.validate()
        return arch
    }

    private func object(_ arch: NetworkArchitecture) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(arch)) as? [String: Any])
    }

    /// The architecture JSON of `arch` with its first branch's object edited.
    private func objectEditingFirstBranch(
        _ arch: NetworkArchitecture, _ edit: (inout [String: Any]) throws -> Void
    ) throws -> [String: Any] {
        var top = try object(arch)
        var engram = try XCTUnwrap(top[Self.engramKey] as? [String: Any])
        var branches = try XCTUnwrap(engram["branches"] as? [[String: Any]])
        try edit(&branches[0])
        engram["branches"] = branches
        top[Self.engramKey] = engram
        return top
    }

    /// The architecture JSON of `arch` with its first branch's first
    /// `feature_sets` entry edited (format v14: `{feature_set, hash}`).
    private func objectEditingFirstFeatureSet(
        _ arch: NetworkArchitecture, _ edit: (inout [String: Any]) throws -> Void
    ) throws -> [String: Any] {
        try objectEditingFirstBranch(arch) { branch in
            var featureSets = try XCTUnwrap(branch["feature_sets"] as? [[String: Any]])
            try edit(&featureSets[0])
            branch["feature_sets"] = featureSets
        }
    }

    /// `object` decoded as a file of `version` states it.
    private func decode(_ object: [String: Any], version: Int)
        throws -> (NetworkArchitecture, ArchitectureFormat.DecodeFormat) {
        let format = ArchitectureFormat.DecodeFormat(formatVersion: version, source: "fixture.json")
        let data = try JSONSerialization.data(withJSONObject: object)
        return (try ArchitectureFormat.makeDecoder(format: format).decode(NetworkArchitecture.self, from: data), format)
    }

    /// `object` decoded with no format: strict current.
    private func decodeStrict(_ object: [String: Any]) throws -> NetworkArchitecture {
        try JSONDecoder().decode(NetworkArchitecture.self, from: try JSONSerialization.data(withJSONObject: object))
    }

    private func assertDataCorrupted(_ object: [String: Any], mentioning text: String,
                                     file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try decodeStrict(object), file: file, line: line) { error in
            guard case DecodingError.dataCorrupted(let context) = error else {
                return XCTFail("expected dataCorrupted, got \(error)", file: file, line: line)
            }
            XCTAssertTrue(context.debugDescription.contains(text), context.debugDescription, file: file, line: line)
        }
    }

    private func assertInvalid(_ arch: NetworkArchitecture, _ expected: NetworkArchitectureError,
                               file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try arch.validate(), file: file, line: line) { error in
            XCTAssertEqual(error as? NetworkArchitectureError, expected, file: file, line: line)
        }
    }

    // MARK: - JSON

    /// Protects: an Engram architecture survives encode → decode exactly,
    /// strict current and through a versioned `architecture.json`.
    /// Fails if: a field is dropped, renamed one way only, or decoded to a
    /// default.
    func testAnEngramArchitectureRoundTrips() throws {
        let arch = Self.architecture([
            Self.branch(name: "early", insertion: .afterStem,
                        heads: [EngramHead(rows: 1 << 22, width: 32), EngramHead(rows: 1 << 21, width: 16)],
                        seed: 77, tableInit: .zero, gate: .none, storage: .fp32),
            Self.branch(name: "late", insertion: .afterBlock(index: 4), seed: .max,
                        tableInit: .normal(std: 1 / Float(32).squareRoot())),
        ])
        try arch.validate()
        let data = try JSONEncoder().encode(arch)
        XCTAssertEqual(try JSONDecoder().decode(NetworkArchitecture.self, from: data), arch)
        let file = try JSONEncoder().encode(VersionedArchitectureFile(architecture: arch))
        XCTAssertEqual(try JSONDecoder().decode(VersionedArchitectureFile.self, from: file).architecture, arch)
    }

    /// Protects: the JSON form is snake_case and explicit, and a network
    /// without Engram states `"engram": null` rather than omitting the key.
    /// Fails if: a key is camelCase, the insertion or table init loses its
    /// discriminator, or a nil `engram` is left out of the encoding.
    func testTheJSONFormIsSnakeCaseAndExplicit() throws {
        let plain = try object(.preset(.v4_5block_7x7))
        XCTAssertTrue(plain[Self.engramKey] is NSNull, "no Engram is written as null")

        let top = try object(Self.architecture([Self.branch()]))
        let engram = try XCTUnwrap(top[Self.engramKey] as? [String: Any])
        XCTAssertEqual(Set(engram.keys), ["branches"])
        let branch = try XCTUnwrap((engram["branches"] as? [[String: Any]])?.first)
        XCTAssertEqual(Set(branch.keys), ["name", "feature_sets", "insertion", "placement", "table_init",
                                          "value_init", "key_init", "gate", "storage"])
        let featureSet = try XCTUnwrap((branch["feature_sets"] as? [[String: Any]])?.first)
        XCTAssertEqual(Set(featureSet.keys), ["feature_set", "hash"])
        XCTAssertEqual(featureSet["feature_set"] as? String, "patch3x3_square")
        XCTAssertEqual(branch["placement"] as? String, "after_output_norm")
        XCTAssertEqual(branch["value_init"] as? String, "zero")
        XCTAssertEqual(branch["key_init"] as? String, "standard")
        XCTAssertEqual(branch["gate"] as? String, "key_value_dot")
        XCTAssertEqual(branch["storage"] as? String, "model_compute_dtype")
        let insertion = try XCTUnwrap(branch["insertion"] as? [String: Any])
        XCTAssertEqual(insertion["point"] as? String, "after_block")
        XCTAssertEqual(insertion["block_index"] as? Int, 0)
        let hash = try XCTUnwrap(featureSet["hash"] as? [String: Any])
        XCTAssertEqual(Set(hash.keys), ["algorithm", "seed", "heads"])
        XCTAssertEqual(hash["algorithm"] as? String, "splitmix64_bit_slice")
        let head = try XCTUnwrap((hash["heads"] as? [[String: Any]])?.first)
        XCTAssertEqual(head["rows"] as? Int, 1 << 20)
        XCTAssertEqual(head["width"] as? Int, 32)
        let tableInit = try XCTUnwrap(branch["table_init"] as? [String: Any])
        XCTAssertEqual(tableInit["style"] as? String, "normal")
        XCTAssertEqual(tableInit["std"] as? Double, 0.125)

        let stemTop = try object(Self.architecture([Self.branch(insertion: .afterStem, tableInit: .zero)]))
        let stem = try XCTUnwrap((stemTop[Self.engramKey] as? [String: Any])?["branches"] as? [[String: Any]])
        XCTAssertEqual(stem[0]["insertion"] as? [String: String], ["point": "after_stem"])
        XCTAssertEqual(stem[0]["table_init"] as? [String: String], ["style": "zero"])
    }

    /// Protects: the hash seed is a decimal string in JSON, exact for every
    /// UInt64, including values a JSON number would round (above 2⁵³).
    /// Fails if: the seed is written as a number, or read through Double.
    func testTheSeedIsADecimalStringExactAboveTwoToThe53() throws {
        for seed: UInt64 in [0, (1 << 53) + 1, .max] {
            let arch = Self.architecture([Self.branch(seed: seed)])
            let branch = try XCTUnwrap(((try object(arch)[Self.engramKey] as? [String: Any])?["branches"]
                as? [[String: Any]])?.first)
            let featureSet = try XCTUnwrap((branch["feature_sets"] as? [[String: Any]])?.first)
            let hash = try XCTUnwrap(featureSet["hash"] as? [String: Any])
            XCTAssertEqual(hash["seed"] as? String, String(seed))
            XCTAssertEqual(try decodeStrict(try object(arch)).engram?.branches.first?.featureSets.first?.hash.seed, .stated(seed))
        }
    }

    /// Protects: a seed that is not a plain decimal string is refused, never
    /// coerced.
    /// Fails if: a JSON number, a sign or a non-digit is accepted.
    func testASeedThatIsNotAStrictDecimalStringIsRefused() throws {
        let arch = Self.architecture([Self.branch()])
        let badSeeds: [Any] = [5, "+5", "-0", "5x", "", "18446744073709551616"]
        for bad in badSeeds {
            let edited = try objectEditingFirstFeatureSet(arch) { entry in
                var hash = try XCTUnwrap(entry["hash"] as? [String: Any])
                hash["seed"] = bad
                entry["hash"] = hash
            }
            assertDataCorrupted(edited, mentioning: "seed")
        }
    }

    /// Protects: every token field refuses a value this build does not know,
    /// naming what it supports — never a default.
    /// Fails if: an unknown feature set, placement, algorithm, init, gate,
    /// storage, insertion point or table-init style decodes.
    func testUnknownTokensAreRefusedNamingTheSupportedValues() throws {
        let arch = Self.architecture([Self.branch()])
        for key in ["placement", "value_init", "key_init", "gate", "storage"] {
            let edited = try objectEditingFirstBranch(arch) { $0[key] = "bogus" }
            assertDataCorrupted(edited, mentioning: "supported")
        }
        assertDataCorrupted(try objectEditingFirstFeatureSet(arch) { $0["feature_set"] = "bogus" }, mentioning: "supported")
        assertDataCorrupted(try objectEditingFirstFeatureSet(arch) { entry in
            var hash = try XCTUnwrap(entry["hash"] as? [String: Any])
            hash["algorithm"] = "bogus"
            entry["hash"] = hash
        }, mentioning: "supported")
        for (nestedObject, key) in [("insertion", "point"), ("table_init", "style")] {
            let edited = try objectEditingFirstBranch(arch) { branch in
                var nested = try XCTUnwrap(branch[nestedObject] as? [String: Any])
                nested[key] = "bogus"
                branch[nestedObject] = nested
            }
            assertDataCorrupted(edited, mentioning: "supported")
        }
    }

    /// Protects: the insertion and table-init objects state exactly the keys
    /// their kind has.
    /// Fails if: `after_stem` accepts a block index, `after_block` decodes
    /// without one, `zero` accepts a std or `normal` decodes without one.
    func testInsertionAndTableInitStateExactlyTheirKeys() throws {
        let arch = Self.architecture([Self.branch()])
        assertDataCorrupted(try objectEditingFirstBranch(arch) {
            $0["insertion"] = ["point": "after_stem", "block_index": 0] as [String: Any]
        }, mentioning: "block_index")
        XCTAssertThrowsError(try decodeStrict(try objectEditingFirstBranch(arch) {
            $0["insertion"] = ["point": "after_block"]
        }))
        assertDataCorrupted(try objectEditingFirstBranch(arch) {
            $0["table_init"] = ["style": "zero", "std": 0.5] as [String: Any]
        }, mentioning: "std")
        XCTAssertThrowsError(try decodeStrict(try objectEditingFirstBranch(arch) {
            $0["table_init"] = ["style": "normal"]
        }))
    }

    // MARK: - Format v13

    /// Protects: the version constants of the gate.
    /// Fails if: the current version or the gate moves without this test.
    func testFormatV13IsCurrentAndGatesEngram() {
        XCTAssertEqual(ArchitectureFormat.currentVersion, 15)
        XCTAssertEqual(ArchitectureFormat.engramRequiredFromVersion, 13)
        XCTAssertEqual(ArchitectureFormat.engramFeatureSetsRequiredFromVersion, 14)
        XCTAssertEqual(ArchitectureFormat.directionalRaysFromVersion, 15)
        XCTAssertEqual(SafetensorsModelIO.formatVersion, "15")
    }

    /// Protects: a file older than v13 has no `engram` key and reads as no
    /// Engram, with the resolution on the legacy log (the `[ARCH] legacy
    /// file` line), in architecture JSON and a versioned `architecture.json`.
    /// Fails if: the old file is refused, resolves to something else, or
    /// resolves silently.
    func testAFileOlderThanV13WithoutEngramReadsAsNoEngramAndIsLogged() throws {
        let arch = NetworkArchitecture.preset(.v4_5block_7x7)
        var object = try object(arch)
        object.removeValue(forKey: Self.engramKey)
        for version in [3, 11, 12] {
            let (decoded, format) = try decode(object, version: version)
            XCTAssertEqual(decoded, arch, "v\(version)")
            XCTAssertNil(decoded.engram)
            XCTAssertTrue(format.legacyLog.resolutions.contains("engram := null (no Engram before format v13)"),
                          "v\(version): \(format.legacyLog.resolutions)")
            XCTAssertTrue(try XCTUnwrap(format.legacyLogLine).contains("engram := null"))
        }
        var file = object
        file[ArchitectureFormat.jsonVersionKey] = 12
        let format = ArchitectureFormat.DecodeFormat(formatVersion: ArchitectureFormat.currentVersion, source: "a.json")
        let decoded = try ArchitectureFormat.makeDecoder(format: format)
            .decode(VersionedArchitectureFile.self, from: try JSONSerialization.data(withJSONObject: file))
        XCTAssertNil(decoded.architecture.engram)
        XCTAssertTrue(format.legacyLog.resolutions.contains("engram := null (no Engram before format v13)"))
    }

    /// Protects: a v13 file must state `engram`; leaving it out is a load
    /// error naming the field and the file, never "no Engram".
    /// Fails if: a current file without the key decodes.
    func testAV13FileWithoutEngramIsRefused() throws {
        var object = try object(.preset(.v4_5block_7x7))
        object.removeValue(forKey: Self.engramKey)
        XCTAssertThrowsError(try decode(object, version: 13)) { error in
            XCTAssertEqual(error as? ArchitectureFormat.FormatError,
                           .missingRequiredField(field: Self.engramKey, location: "the top level",
                                                 formatVersion: 13, source: "fixture.json"))
        }
        XCTAssertThrowsError(try decodeStrict(object), "a decode handed no format is strict current")
    }

    /// Protects: `"engram": null` is the explicit no-Engram statement at any
    /// version, read without a legacy resolution; a stated configuration is
    /// read in a v13 file and refused in an older one, naming the field and
    /// both versions (a v12 build ignores the key and would build a plain
    /// network from the same file).
    /// Fails if: a stated null is logged as a resolution or refused, a v13
    /// configuration is refused, or an older file's configuration is read.
    func testAStatedValueIsReadWithoutAResolutionAtAnyVersion() throws {
        let plain = NetworkArchitecture.preset(.v4_5block_7x7)
        for version in [3, 12, 13] {
            let (decoded, format) = try decode(try object(plain), version: version)
            XCTAssertEqual(decoded, plain, "v\(version)")
            XCTAssertFalse(format.legacyLog.resolutions.contains { $0.hasPrefix(Self.engramKey) }, "v\(version)")
        }
        let withEngram = Self.architecture([Self.branch()])
        let (decoded, format) = try decode(try object(withEngram), version: ArchitectureFormat.currentVersion)
        XCTAssertEqual(decoded, withEngram)
        XCTAssertFalse(format.legacyLog.resolutions.contains { $0.hasPrefix(Self.engramKey) })
        for version in [3, 12] {
            XCTAssertThrowsError(try decode(try object(withEngram), version: version), "v\(version)") { error in
                XCTAssertEqual(error as? ArchitectureFormat.FormatError,
                               .fieldNewerThanFormat(field: Self.engramKey, introducedInVersion: 13,
                                                     location: "the top level", formatVersion: version,
                                                     source: "fixture.json"), "v\(version)")
            }
        }
        var file = try object(withEngram)
        file[ArchitectureFormat.jsonVersionKey] = 12
        let carrier = ArchitectureFormat.DecodeFormat(formatVersion: ArchitectureFormat.currentVersion, source: "a.json")
        XCTAssertThrowsError(try ArchitectureFormat.makeDecoder(format: carrier)
            .decode(VersionedArchitectureFile.self, from: try JSONSerialization.data(withJSONObject: file))) { error in
            XCTAssertEqual(error as? ArchitectureFormat.FormatError,
                           .fieldNewerThanFormat(field: Self.engramKey, introducedInVersion: 13,
                                                 location: "the top level", formatVersion: 12, source: "a.json"),
                           "an architecture.json stamped v12")
        }
    }

    /// Protects: the v13 gate on omitting `engram` follows the carrier's
    /// version in both tower forms. The uniform-tower keys lift the gates of
    /// fields older than block groups, but `engram` is newer than every
    /// uniform-tower writer, so a v13 carrier in that form must state it too.
    /// Fails if: a v13 carrier in either form decodes without `engram`, or
    /// refuses an explicit `"engram": null`.
    func testAV13CarrierMustStateEngramInBothTowerForms() throws {
        let uniformJSON = """
        {"input_encoding":"basic30","channels":32,"num_blocks":2,"stem_conv_kernel_size":3,
         "activation_function":"relu","block_activation_style":"pre","block_skip_merge":"clean_add",
         "block_use_rezero":true,"rezero_alpha_init":0.5,"block_conv1_kernel_size":3,"block_conv2_kernel_size":3,
         "block_se_style":"scale_and_bias","block_se_reduction_ratio":4,"policy_head_style":"intermediate_conv",
         "policy_pre_conv_channels":32,"value_head_style":"wdl_softmax","value_head_conv_channels":4,
         "value_head_hidden_units":16,"compute_data_type":"bfloat16"}
        """
        let uniform = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(uniformJSON.utf8)) as? [String: Any])
        var blockGroups = try object(.preset(.v4_5block_7x7))
        blockGroups.removeValue(forKey: Self.engramKey)
        for (form, omitted) in [("uniform tower", uniform), ("block groups", blockGroups)] {
            XCTAssertNil(omitted[Self.engramKey], form)
            XCTAssertThrowsError(try decode(omitted, version: 13), form) { error in
                XCTAssertEqual(error as? ArchitectureFormat.FormatError,
                               .missingRequiredField(field: Self.engramKey, location: "the top level",
                                                     formatVersion: 13, source: "fixture.json"), form)
            }
            XCTAssertThrowsError(try decodeStrict(omitted), "\(form): a decode handed no format is strict current")
            var stated = omitted
            stated[Self.engramKey] = NSNull()
            let (decoded, format) = try decode(stated, version: 13)
            XCTAssertNil(decoded.engram, form)
            XCTAssertFalse(format.legacyLog.resolutions.contains { $0.hasPrefix(Self.engramKey) }, form)
            let (older, olderFormat) = try decode(omitted, version: 12)
            XCTAssertNil(older.engram, form)
            XCTAssertTrue(olderFormat.legacyLog.resolutions.contains("engram := null (no Engram before format v13)"),
                          "\(form): \(olderFormat.legacyLog.resolutions)")
        }
    }

    // MARK: - validate()

    /// Protects: the defaults of the plan (3 × 2²⁰ × 32 after block 0) and
    /// every insertion point of the tower are valid.
    /// Fails if: a valid configuration is refused.
    func testValidConfigurationsPass() throws {
        try Self.architecture([Self.branch()]).validate()
        try Self.architecture([Self.branch(insertion: .afterStem)]).validate()
        try Self.architecture([Self.branch(insertion: .afterBlock(index: 4))]).validate()
        try Self.architecture([
            Self.branch(name: "a", insertion: .afterStem, heads: [EngramHead(rows: 2, width: 1)]),
            Self.branch(name: "b_2", insertion: .afterBlock(index: 2), heads: [EngramHead(rows: 1 << 31, width: 1)],
                        tableInit: .zero, gate: .none, storage: .fp32),
        ]).validate()
    }

    /// Protects: `engram` with no branches is refused (no Engram is `nil`).
    /// Fails if: an empty branch list validates.
    func testNoBranchesIsRefused() {
        assertInvalid(Self.architecture([]), .engramWithoutBranches)
    }

    /// Protects: branch names are tensor-name prefixes: well formed, not a
    /// family the plan already uses, unique.
    /// Fails if: a malformed, reserved or duplicated name validates.
    func testBranchNamesAreWellFormedUnreservedAndUnique() {
        for bad in ["", "Engram0", "a-b", "a.b", "a b", "é"] {
            assertInvalid(Self.architecture([Self.branch(name: bad)]), .engramBranchNameMalformed(branch: 0, name: bad))
        }
        for reserved in ["stem", "blocks", "tower_final_bn", "feature_skip", "policy", "value", "opt"] {
            assertInvalid(Self.architecture([Self.branch(name: reserved)]),
                          .engramBranchNameReserved(branch: 0, name: reserved))
        }
        assertInvalid(Self.architecture([Self.branch(name: "m", insertion: .afterStem),
                                         Self.branch(name: "m", insertion: .afterBlock(index: 1))]),
                      .engramBranchNameDuplicated(branch: 1, name: "m", firstBranch: 0))
    }

    /// Protects: an `after_block` index must name a block of the tower.
    /// Fails if: an index past the last block, or a negative one, validates.
    func testAnInsertionOutsideTheTowerIsRefused() {
        for index in [5, 6, -1] {
            assertInvalid(Self.architecture([Self.branch(insertion: .afterBlock(index: index))]),
                          .engramInsertionBlockOutOfRange(branch: 0, name: "engram0", blockIndex: index, blockCount: 5))
        }
    }

    /// Protects: at most one branch per insertion point.
    /// Fails if: two branches at one point validate.
    func testTwoBranchesAtOneInsertionPointAreRefused() {
        assertInvalid(Self.architecture([Self.branch(name: "a", insertion: .afterBlock(index: 3)),
                                         Self.branch(name: "b", insertion: .afterBlock(index: 3))]),
                      .engramInsertionPointShared(branch: 1, name: "b", firstBranch: 0, insertion: .afterBlock(index: 3)))
    }

    /// Protects: a branch needs at least one head.
    /// Fails if: a branch with no heads validates.
    func testABranchWithoutHeadsIsRefused() {
        assertInvalid(Self.architecture([Self.branch(heads: [])]), .engramBranchWithoutHeads(branch: 0, name: "engram0"))
    }

    /// Protects: bit slicing indexes only power-of-two row counts from 2 to
    /// 2³¹ (Int32 gather indices).
    /// Fails if: a row count that is not a power of two, below 2 or above
    /// 2³¹ validates.
    func testRowCountsMustBePowersOfTwoFromTwoToTwoToThe31() {
        for rows in [0, 1, 3, -4, 1_000_000, 1 << 32, Int.min] {
            assertInvalid(
                Self.architecture([Self.branch(heads: [EngramHead(rows: 1 << 20, width: 8), EngramHead(rows: rows, width: 8)])]),
                .engramHeadRowsUnsupported(branch: 0, name: "engram0", head: 1, rows: rows, algorithm: .splitmix64BitSlice))
        }
    }

    /// Protects: a head's width is positive.
    /// Fails if: a zero or negative width validates.
    func testAHeadWidthMustBePositive() {
        for width in [0, -1] {
            assertInvalid(Self.architecture([Self.branch(heads: [EngramHead(rows: 1 << 10, width: width)])]),
                          .engramHeadWidthNonPositive(branch: 0, name: "engram0", head: 0, width: width))
        }
    }

    /// Protects: a normal table init needs a finite std > 0.
    /// Fails if: NaN, an infinity, zero or a negative std validates.
    func testANormalTableInitNeedsAFinitePositiveStd() throws {
        for std: Float in [.infinity, -.infinity, 0, -0.5] {
            assertInvalid(Self.architecture([Self.branch(tableInit: .normal(std: std))]),
                          .engramTableInitStdInvalid(branch: 0, name: "engram0", std: std))
        }
        // NaN never equals itself, so the case is matched, not compared.
        XCTAssertThrowsError(try Self.architecture([Self.branch(tableInit: .normal(std: .nan))]).validate()) { error in
            guard case NetworkArchitectureError.engramTableInitStdInvalid(0, "engram0", let std) = error, std.isNaN else {
                return XCTFail("unexpected error \(error)")
            }
        }
    }

    /// Protects: the Engram sizes are counted with overflow checks, like the
    /// rest of the architecture.
    /// Fails if: a table too large to count traps or validates.
    func testATableTooLargeToCountIsAnOverflowError() {
        assertInvalid(Self.architecture([Self.branch(heads: [EngramHead(rows: 1 << 31, width: Int.max / 2)])]),
                      .arithmeticOverflow(quantity: "the parameter count"))
    }

    // MARK: - Hash layout

    /// Protects: the packing examples of the plan.
    /// Fails if: heads are packed out of order, straddle words, or a word
    /// is opened before the current one is full.
    func testHashLayoutPacking() throws {
        typealias Field = EngramHashLayout.HeadField
        let threeBy21 = try EngramHashLayout(rowCounts: [1 << 21, 1 << 21, 1 << 21])
        XCTAssertEqual(threeBy21.heads, [Field(word: 0, bitOffset: 0, bitCount: 21),
                                         Field(word: 0, bitOffset: 21, bitCount: 21),
                                         Field(word: 0, bitOffset: 42, bitCount: 21)])
        XCTAssertEqual(threeBy21.wordCount, 1)

        let fourBy16 = try EngramHashLayout(rowCounts: Array(repeating: 1 << 16, count: 4))
        XCTAssertEqual(fourBy16.heads.map(\.bitOffset), [0, 16, 32, 48])
        XCTAssertEqual(fourBy16.heads.map(\.word), [0, 0, 0, 0])
        XCTAssertEqual(fourBy16.wordCount, 1)

        let spill = try EngramHashLayout(rowCounts: [1 << 22, 1 << 22, 1 << 21])
        XCTAssertEqual(spill.heads, [Field(word: 0, bitOffset: 0, bitCount: 22),
                                     Field(word: 0, bitOffset: 22, bitCount: 22),
                                     Field(word: 1, bitOffset: 0, bitCount: 21)])
        XCTAssertEqual(spill.wordCount, 2)

        // Two 31-bit heads fill 62 bits of word 0; the third does not fit in
        // the 2 bits left and starts word 1.
        let threeBy31 = try EngramHashLayout(rowCounts: [1 << 31, 1 << 31, 1 << 31])
        XCTAssertEqual(threeBy31.heads, [Field(word: 0, bitOffset: 0, bitCount: 31),
                                         Field(word: 0, bitOffset: 31, bitCount: 31),
                                         Field(word: 1, bitOffset: 0, bitCount: 31)])
        XCTAssertEqual(threeBy31.wordCount, 2)

        // A later small head goes into the current word's leftover bits.
        let refill = try EngramHashLayout(rowCounts: [1 << 31, 1 << 31, 1 << 2])
        XCTAssertEqual(refill.heads[2], Field(word: 0, bitOffset: 62, bitCount: 2))
        XCTAssertEqual(refill.wordCount, 1)
    }

    /// Protects: the layout refuses what has no bit field.
    /// Fails if: no heads, or a row count that is not a power of two of at
    /// least 2, lays out.
    func testHashLayoutRefusesWhatHasNoBitField() {
        XCTAssertThrowsError(try EngramHashLayout(rowCounts: [])) { error in
            XCTAssertEqual(error as? EngramHashLayout.LayoutError, .noHeads)
        }
        for rows in [0, 1, 3, -8] {
            XCTAssertThrowsError(try EngramHashLayout(rowCounts: [4, rows])) { error in
                XCTAssertEqual(error as? EngramHashLayout.LayoutError, .rowCountNotABitField(head: 1, rows: rows))
            }
        }
    }

    // MARK: - Weight plan and parameter count

    /// Protects: an Engram architecture's parameter count equals its weight
    /// plan's element sum, with the Engram section counted by part.
    /// Fails if: the count and the plan disagree, or a part is miscounted.
    func testParameterCountEqualsThePlanAndCountsEachPart() throws {
        let plain = NetworkArchitecture.preset(.v4_5block_7x7)
        let keyed = Self.architecture([Self.branch()])
        let unkeyed = try Self.twoWidthArchitecture([
            Self.branch(name: "a", insertion: .afterStem, heads: [EngramHead(rows: 1 << 10, width: 8)], gate: .none),
            Self.branch(name: "b", insertion: .afterBlock(index: 3), heads: [EngramHead(rows: 1 << 12, width: 4),
                                                                              EngramHead(rows: 1 << 11, width: 4)]),
        ])
        for arch in [keyed, unkeyed] {
            try arch.validate()
            XCTAssertEqual(arch.weightTensorPlan().reduce(0) { $0 + $1.elementCount }, arch.parameterCount)
        }
        let tables = 3 * (1 << 20) * 32
        XCTAssertEqual(keyed.parameterCountBreakdown.engram, .init(
            tables: tables, value: 128 * 96, key: 128 * 96, total: tables + 2 * 128 * 96))
        XCTAssertEqual(keyed.parameterCount, plain.parameterCount + tables + 2 * 128 * 96)
        // Branch a: after the stem (64 wide), no key. Branch b: after block 3 (128 wide).
        XCTAssertEqual(unkeyed.parameterCountBreakdown.engram, .init(
            tables: (1 << 10) * 8 + (1 << 12) * 4 + (1 << 11) * 4,
            value: 64 * 8 + 128 * 8, key: 128 * 8,
            total: (1 << 10) * 8 + (1 << 12) * 4 + (1 << 11) * 4 + 64 * 8 + 128 * 8 + 128 * 8))
        XCTAssertEqual(plain.parameterCountBreakdown.engram, .noEngram)
    }

    /// Protects: the trunk width a branch projects to is the stem's after the
    /// stem and block k's own width after block k.
    /// Fails if: the width is read from the wrong side of a width change.
    func testTheTrunkWidthAtEachInsertionPoint() throws {
        let arch = try Self.twoWidthArchitecture([Self.branch()])
        XCTAssertEqual(try arch.engramTrunkChannels(at: .afterStem, branch: 0, name: "x"), 64)
        XCTAssertEqual(try arch.engramTrunkChannels(at: .afterBlock(index: 1), branch: 0, name: "x"), 64)
        XCTAssertEqual(try arch.engramTrunkChannels(at: .afterBlock(index: 2), branch: 0, name: "x"), 128)
        XCTAssertEqual(try arch.engramTrunkChannels(at: .afterBlock(index: 4), branch: 0, name: "x"), 128)
    }

    /// Protects: a branch's tensors sit in the plan at its insertion point,
    /// in build order — tables, value, then key — trainables only, named from
    /// the branch, shaped for the trunk width there; a gate without a key has
    /// no key tensor.
    /// Fails if: the entries move, reorder, change name or shape, or land
    /// among the running statistics.
    func testPlanEntriesSitAtTheInsertionPointInBuildOrder() throws {
        let arch = try Self.twoWidthArchitecture([
            Self.branch(name: "s", insertion: .afterStem, heads: [EngramHead(rows: 1 << 10, width: 8)], gate: .none),
            Self.branch(name: "k", insertion: .afterBlock(index: 1),
                        heads: [EngramHead(rows: 1 << 12, width: 4), EngramHead(rows: 1 << 11, width: 6)]),
        ])
        let plan = arch.weightTensorPlan()
        let names = plan.map(\.name)

        let stemBias = try XCTUnwrap(names.firstIndex(of: "stem.bn.bias"))
        XCTAssertEqual(Array(plan[(stemBias + 1)...(stemBias + 2)]), [
            WeightTensorSpec(name: "s.table0.weight", shape: [1 << 10, 8], kind: .embeddingTable),
            WeightTensorSpec(name: "s.value.weight", shape: [64, 8, 1, 1], kind: .conv),
        ])
        XCTAssertTrue(names[stemBias + 3].hasPrefix("blocks.0."), names[stemBias + 3])
        XCTAssertFalse(names.contains("s.key.weight"))

        let firstOfBlock2 = try XCTUnwrap(names.firstIndex { $0.hasPrefix("blocks.2.") })
        XCTAssertEqual(Array(plan[(firstOfBlock2 - 4)..<firstOfBlock2]), [
            WeightTensorSpec(name: "k.table0.weight", shape: [1 << 12, 4], kind: .embeddingTable),
            WeightTensorSpec(name: "k.table1.weight", shape: [1 << 11, 6], kind: .embeddingTable),
            WeightTensorSpec(name: "k.value.weight", shape: [64, 10, 1, 1], kind: .conv),
            WeightTensorSpec(name: "k.key.weight", shape: [64, 10, 1, 1], kind: .conv),
        ])
        XCTAssertTrue(names[firstOfBlock2 - 5].hasPrefix("blocks.1."), names[firstOfBlock2 - 5])

        // The Engram tensors are trainable: none sits after the first running statistic.
        let firstRunning = try XCTUnwrap(plan.firstIndex { $0.kind == .bnRunningStat })
        let engramIndices = plan.indices.filter { plan[$0].name.hasPrefix("s.") || plan[$0].name.hasPrefix("k.") }
        XCTAssertEqual(engramIndices.count, 6)
        XCTAssertTrue(engramIndices.allSatisfy { $0 < firstRunning })
        XCTAssertEqual(arch.trainableTensorPlan().filter { $0.kind == .embeddingTable }.count, 3)

        // Without Engram the plan is the preset's own.
        var plain = arch
        plain.engram = nil
        XCTAssertEqual(plain.weightTensorPlan(), plan.filter { !$0.name.hasPrefix("s.") && !$0.name.hasPrefix("k.") })
    }

    // MARK: - Summary and label

    /// Protects: every preset's summary and short label are unchanged (no
    /// Engram text without Engram), and presets have no Engram.
    /// Fails if: the clause or marker renders for a network without Engram.
    func testPresetSummariesAndLabelsHaveNoEngramText() {
        for preset in NetworkArchitecture.Preset.allCases {
            let arch = NetworkArchitecture.preset(preset)
            XCTAssertNil(arch.engram, preset.rawValue)
            XCTAssertEqual(arch.engramClause, "", preset.rawValue)
            XCTAssertFalse(arch.architectureSummary.contains("engram"), preset.rawValue)
            XCTAssertFalse(arch.shortLabel.contains("engram"), preset.rawValue)
        }
    }

    /// Protects: the Engram clause names each branch's feature set,
    /// insertion, heads (runs of identical heads), gate and storage, before
    /// the dtype; the short label carries the marker.
    /// Fails if: the clause drops a field or lands elsewhere.
    func testTheEngramClauseAndMarker() throws {
        let arch = Self.architecture([
            Self.branch(name: "mem0", insertion: .afterStem,
                        heads: [EngramHead(rows: 1 << 22, width: 32), EngramHead(rows: 1 << 22, width: 32),
                                EngramHead(rows: 1 << 21, width: 16)],
                        gate: .none, storage: .fp32),
            Self.branch(name: "mem1"),
        ])
        try arch.validate()
        let clause = " . engram mem0(patch3x3_square after_stem, hash splitmix64_bit_slice seed 0, "
            + "heads 2x4194304x32+1x2097152x16, gate none, storage fp32); "
            + "mem1(patch3x3_square after_block 0, hash splitmix64_bit_slice seed 0, heads 3x1048576x32, "
            + "gate key_value_dot, storage model_compute_dtype)"
        XCTAssertEqual(arch.engramClause, clause)
        XCTAssertTrue(arch.architectureSummary.contains(clause + " . bfloat16"), arch.architectureSummary)
        XCTAssertTrue(arch.shortLabel.hasSuffix(" params + engram"), arch.shortLabel)
    }

    /// Protects: the clause carries each branch's hash algorithm and seed, so
    /// two models differing only in the seed (different row layouts, so
    /// different networks) get different `[ARCH]` summaries.
    /// Fails if: the seed or algorithm is dropped from the clause.
    func testTheEngramClauseDistinguishesHashSeeds() throws {
        let unseeded = Self.architecture([Self.branch(seed: 0)])
        let seeded = Self.architecture([Self.branch(seed: 77)])
        try unseeded.validate()
        try seeded.validate()
        XCTAssertEqual(unseeded.engramClause, " . engram engram0(patch3x3_square after_block 0, "
            + "hash splitmix64_bit_slice seed 0, heads 3x1048576x32, gate key_value_dot, storage model_compute_dtype)")
        XCTAssertEqual(seeded.engramClause, " . engram engram0(patch3x3_square after_block 0, "
            + "hash splitmix64_bit_slice seed 77, heads 3x1048576x32, gate key_value_dot, storage model_compute_dtype)")
        XCTAssertNotEqual(unseeded.architectureSummary, seeded.architectureSummary)
    }

    // MARK: - Size guidance

    /// Protects: tables count toward the training-state refusal but not the
    /// batch thresholds, and the log line reports dense and table counts; a
    /// network without tables gets exactly the guidance it got before.
    /// Fails if: tables push a small dense network to "likely too large", a
    /// table too large for memory is not refused, or the plain line changes.
    func testSizeGuidanceCountsTablesOnlyTowardMemory() throws {
        let memory: UInt64 = 64 << 30
        let arch = Self.architecture([Self.branch()])
        let tables = 3 * (1 << 20) * 32
        let guidance = ModelSizeGuidance(architecture: arch, physicalMemoryBytes: memory)
        XCTAssertEqual(guidance.tableParameterCount, tables)
        XCTAssertEqual(guidance.denseParameterCount, arch.parameterCount - tables)
        XCTAssertEqual(guidance.verdict, .withinRecommendedSize)
        XCTAssertEqual(ModelSizeGuidance(parameterCount: arch.parameterCount, physicalMemoryBytes: memory).verdict,
                       .likelyTooLargeToTrain, "the same total as dense parameters")
        let line = guidance.logLine(event: "test")
        XCTAssertTrue(line.contains("parameters=\(arch.parameterCount) dense_parameters=\(arch.parameterCount - tables) "
                                    + "table_parameters=\(tables) "), line)
        XCTAssertTrue(guidance.readout.contains("Engram tables"), guidance.readout)

        let huge = Self.architecture([Self.branch(heads: [EngramHead(rows: 1 << 30, width: 1)])])
        let refused = ModelSizeGuidance(architecture: huge, physicalMemoryBytes: 8 << 30)
        XCTAssertEqual(refused.verdict, .trainingStateExceedsPhysicalMemory)
        XCTAssertThrowsError(try refused.requireTrainingStateFitsInPhysicalMemory())

        let plain = NetworkArchitecture.preset(.v4_5block_7x7)
        let plainGuidance = ModelSizeGuidance(architecture: plain, physicalMemoryBytes: memory)
        XCTAssertEqual(plainGuidance, ModelSizeGuidance(parameterCount: plain.parameterCount, physicalMemoryBytes: memory))
        XCTAssertFalse(plainGuidance.logLine(event: "test").contains("dense_parameters"))
        XCTAssertFalse(plainGuidance.readout.contains("Engram"))
    }

    // MARK: - Tensors

    /// Protects: a table's initial values are the scheme's per-tensor normals
    /// at the branch's std (keyed by name, so adding a table changes no other
    /// tensor), or zeros; and nothing else is initialized as a table.
    /// Fails if: the draw uses another stream, ignores the std, or a fan-based
    /// std is computed for a table.
    func testTableInitDrawsTheTensorsOwnStreamAtTheConfiguredStd() throws {
        let spec = WeightTensorSpec(name: "engram0.table1.weight", shape: [8, 3], kind: .embeddingTable)
        let normals = WeightInitScheme.standardNormals(
            seed: WeightInitScheme.tensorSeed(initSeed: 9, tensorName: spec.name), count: 24)
        XCTAssertEqual(try WeightInitScheme.engramTableStoredValues(initSeed: 9, spec: spec, tableInit: .normal(std: 0.5)),
                       normals.map { 0.5 * $0 })
        XCTAssertEqual(try WeightInitScheme.engramTableStoredValues(initSeed: 9, spec: spec, tableInit: .zero),
                       [Float](repeating: 0, count: 24))
        let conv = WeightTensorSpec(name: "engram0.value.weight", shape: [4, 3, 1, 1], kind: .conv)
        XCTAssertThrowsError(try WeightInitScheme.engramTableStoredValues(initSeed: 9, spec: conv, tableInit: .zero)) { error in
            XCTAssertEqual(error as? WeightInitError, .engramTableInitOnOtherTensor(name: conv.name, kind: .conv))
        }
        XCTAssertThrowsError(try WeightInitScheme.fans(of: spec)) { error in
            XCTAssertEqual(error as? WeightInitError, .noFanBasedDistribution(name: spec.name, kind: .embeddingTable))
        }
    }

    /// Protects: a table is stored on disk exactly as in the graph
    /// (`[rows, width]`, like `nn.Embedding.weight`), and sharpness groups it
    /// with the other tables.
    /// Fails if: a transpose or reshape is applied to a table.
    func testATableHasTheSameLayoutOnDiskAndItsOwnSharpnessGroup() throws {
        let values: [Float] = (0..<12).map(Float.init)
        XCTAssertEqual(SafetensorsModelIO.torchShape(kind: .embeddingTable, nativeShape: [4, 3]), [4, 3])
        let torch = SafetensorsModelIO.toTorchLayout(kind: .embeddingTable, nativeShape: [4, 3], data: values)
        XCTAssertEqual(torch.shape, [4, 3])
        XCTAssertEqual(torch.data, values)
        XCTAssertEqual(SafetensorsModelIO.fromTorchLayout(kind: .embeddingTable, nativeShape: [4, 3], torchData: values),
                       values)
        XCTAssertEqual(try SharpnessParameterGroup.group(
            of: WeightTensorSpec(name: "engram0.table0.weight", shape: [4, 3], kind: .embeddingTable)), .engramTables)
    }
}
