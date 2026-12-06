import XCTest
import Metal
@testable import DrewsChessMachine

/// `value_init: normal(std)` (owner request 2026-12-05): the Engram value
/// projection drawn at a small std from the init seed, beside `zero` and
/// `standard`.
final class EngramValueInitTests: XCTestCase {

    private static func architecture(valueInit: EngramValueInit) -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 16
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7,
                             heads: [EngramHead(rows: 256, width: 4), EngramHead(rows: 128, width: 2)]),
            tableInit: .normal(std: 0.5), valueInit: valueInit, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        return arch
    }

    private static func branchJSON(_ valueInit: String) -> Data {
        Data("""
        {"name": "engram0",
         "feature_sets": [{"feature_set": "patch3x3_square",
                           "hash": {"algorithm": "splitmix64_bit_slice", "seed": "7", "heads": [{"rows": 256, "width": 4}]}}],
         "insertion": {"point": "after_block", "block_index": 0}, "placement": "after_output_norm",
         "table_init": {"style": "normal", "std": 0.5}, "value_init": \(valueInit),
         "key_init": "standard", "gate": "key_value_dot", "storage": "model_compute_dtype"}
        """.utf8)
    }

    /// Protects: the two string forms decode exactly as before (every
    /// existing file reads unchanged) and encode back as strings; the object
    /// form decodes and round-trips; an unknown string or style is refused.
    /// The object form is what makes an older build (which decodes the field
    /// as a string token) refuse a `normal` file rather than misread it.
    func testCodecReadsOldFormsAndTheNewObject() throws {
        let decoder = JSONDecoder()
        XCTAssertEqual(try decoder.decode(EngramBranch.self, from: Self.branchJSON(#""zero""#)).valueInit, .zero)
        XCTAssertEqual(try decoder.decode(EngramBranch.self, from: Self.branchJSON(#""standard""#)).valueInit, .standard)
        let normal = try decoder.decode(EngramBranch.self, from: Self.branchJSON(#"{"style": "normal", "std": 0.015}"#))
        XCTAssertEqual(normal.valueInit, .normal(std: 0.015))
        for value in [EngramValueInit.zero, .standard, .normal(std: 0.02)] {
            var branch = normal
            branch.valueInit = value
            let encoded = try JSONEncoder().encode(branch)
            XCTAssertEqual(try decoder.decode(EngramBranch.self, from: encoded).valueInit, value)
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
            switch value {
            case .zero, .standard:
                XCTAssertEqual(object["value_init"] as? String, value.logToken, "a string, as before")
            case .normal:
                XCTAssertNotNil(object["value_init"] as? [String: Any], "an object, which older builds refuse")
            }
        }
        XCTAssertThrowsError(try decoder.decode(EngramBranch.self, from: Self.branchJSON(#""small""#)))
        XCTAssertThrowsError(try decoder.decode(EngramBranch.self, from: Self.branchJSON(#"{"style": "uniform", "std": 0.1}"#)))
        XCTAssertThrowsError(try decoder.decode(EngramBranch.self, from: Self.branchJSON(#"{"style": "normal"}"#)))
        // What a build that knows only the string tokens does with the object.
        XCTAssertThrowsError(try decoder.decode(String.self, from: Data(#"{"style": "normal", "std": 0.015}"#.utf8)))
    }

    /// Protects: a std that is zero, negative or non-finite is refused by
    /// `validate()`.
    func testValidationRefusesABadStd() throws {
        XCTAssertNoThrow(try Self.architecture(valueInit: .normal(std: 0.015)).validate())
        for std: Float in [0, -0.01, .nan, .infinity] {
            XCTAssertThrowsError(try Self.architecture(valueInit: .normal(std: std)).validate(), "std \(std)") { error in
                guard case NetworkArchitectureError.engramValueInitStdInvalid = error else {
                    return XCTFail("unexpected \(error)")
                }
            }
        }
    }

    /// Protects: the drawn values are `std` × the tensor's own standard
    /// normals from `childSeed(initSeed, "init/<name>")` (an independent
    /// re-implementation of the draw here), and choosing this init changes no
    /// other tensor's values; the summaries state it.
    func testTheDrawMatchesAnIndependentDrawAndTouchesNothingElse() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
        var arch = Self.architecture(valueInit: .normal(std: 0.015))
        if arch.computeDataType != .float32 {
            arch = try arch.withComputeDataType(.float32, tail: nil)
        }
        try arch.validate()
        var standardArch = arch
        standardArch.engram?.branches[0].valueInit = .standard
        let initSeed: UInt64 = 4242
        let normalNet = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: initSeed))
        let standardNet = try ChessNetwork(arch: standardArch, initialization: .seeded(initSeed: initSeed))
        let plan = arch.weightTensorPlan()
        let drawn = try await normalNet.exportWeights()
        let reference = try await standardNet.exportWeights()
        let valueIndex = try XCTUnwrap(plan.firstIndex { $0.name == "engram0.value.weight" })
        XCTAssertEqual(normalNet.randomTensorRoles["engram0.value.weight"], .engramValueNormal)

        var generator = DCMRandom(seed: DCMRandomStreams.childSeed(parent: initSeed, name: "init/engram0.value.weight"))
        let count = plan[valueIndex].elementCount
        var expected: [Float] = []
        while expected.count < count {
            let (a, b) = generator.nextStandardNormalPair()
            expected.append(0.015 * a)
            if expected.count < count { expected.append(0.015 * b) }
        }
        // A 1×1 conv's on-disk (OIHW) and native layouts are the same.
        XCTAssertEqual(drawn[valueIndex].count, count)
        XCTAssertTrue(zip(drawn[valueIndex], expected).allSatisfy { $0.bitPattern == $1.bitPattern })
        for index in plan.indices where index != valueIndex {
            XCTAssertTrue(zip(drawn[index], reference[index]).allSatisfy { $0.bitPattern == $1.bitPattern }, plan[index].name)
        }

        XCTAssertTrue(arch.engramClause.contains("value_init normal(std=0.015)"), arch.engramClause)
        XCTAssertFalse(standardArch.engramClause.contains("value_init"), standardArch.engramClause)
        let config = try XCTUnwrap(EngramLog.configLines(architecture: arch, event: .networkBuild(bnMode: "inference")).first)
        XCTAssertTrue(config.contains(" value_init=normal(std=0.015) "), config)
    }
}
