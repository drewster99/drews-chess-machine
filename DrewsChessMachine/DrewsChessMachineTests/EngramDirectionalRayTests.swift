import XCTest
@testable import DrewsChessMachine

final class EngramDirectionalRayTests: XCTestCase {
    /// Protects the training tensor's head and square order for a rays-only branch.
    /// Fails if two directions share a table, a diagonal is reversed, or a line is scattered in the wrong frame.
    func testTwelveHeadsIndexTheirOwnAnalysisLineForEverySquare() throws {
        let directions: [EngramBranchFeatureSet] = [.rayRank, .rayFile, .rayDiagonal, .rayAntidiagonal]
        let sets = directions.map { direction in
            EngramFeatureSetHash(featureSet: direction, hash: EngramHash(
                algorithm: .splitmix64BitSlice,
                seed: EngramBranchHasher.hashSeed(initSeed: 17, branchName: "engram0", featureSet: direction),
                heads: Array(repeating: EngramHead(rows: 32768, width: 16), count: 3)))
        }
        var architecture = NetworkArchitecture.preset(.v4_5block_7x7)
        architecture.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSets: sets, insertion: .afterBlock(index: 4), placement: .afterOutputNorm,
            tableInit: .normal(std: 0.5), valueInit: .zero, keyInit: .standard, gate: .keyValueDot,
            storage: .modelComputeDtype)])
        try architecture.validate()
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: architecture))
        XCTAssertEqual(indexer.totalHeads, 12)
        XCTAssertEqual(Set(sets.map { $0.hash.seed }).count, 4)
        for probe in LichessProbeData.largeSet.prefix(8) {
            let planes = BoardEncoder.encode(probe.state, encoding: architecture.inputEncoding)
            try planes.withUnsafeBufferPointer { buffer in
                let codes = EngramSquareCodes(encodedPosition: try XCTUnwrap(buffer.baseAddress))
                var rows = [Int32](repeating: -1, count: try indexer.outputCount(positions: 1))
                try rows.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: 1, planes: buffer, into: $0) }
                for square in 0..<64 {
                    let rank = square / 8, file = square % 8
                    let lineIndices = [rank, 8 + file, 16 + rank - file + 7, 31 + rank + file]
                    for (direction, line) in lineIndices.enumerated() {
                        let key = EngramFeatureSet.rayKey(codes, line: line)
                        let hasher = indexer.branches[0].featureSets[direction].hasher
                        for (head, expectedRow) in hasher.rows(ofKey: key).enumerated() {
                            let encoderSquare = (7 - rank) * 8 + file
                            XCTAssertEqual(Int(rows[(direction * 3 + head) * 64 + encoderSquare]), expectedRow)
                        }
                    }
                }
            }
        }
    }

    /// Protects the model-file contract for each directional key.
    /// Fails if an older carrier accepts an unreadable key or a current file loses the direction.
    func testRayDirectionsRoundTripAtVersion15AndAreRejectedAt14() throws {
        for direction in [EngramBranchFeatureSet.rayRank, .rayFile, .rayDiagonal, .rayAntidiagonal] {
            var architecture = NetworkArchitecture.preset(.v4_5block_7x7)
            architecture.engram = EngramConfiguration(branches: [EngramBranch(
                name: "engram0", featureSet: direction, insertion: .afterBlock(index: 0), placement: .afterOutputNorm,
                hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 11, heads: [EngramHead(rows: 32768, width: 16)]),
                tableInit: .normal(std: 0.5), valueInit: .zero, keyInit: .standard, gate: .keyValueDot,
                storage: .modelComputeDtype)])
            let data = try JSONEncoder().encode(architecture)
            func decode(version: Int) throws -> NetworkArchitecture {
                let format = ArchitectureFormat.DecodeFormat(formatVersion: version, source: "ray-test")
                return try ArchitectureFormat.makeDecoder(format: format).decode(NetworkArchitecture.self, from: data)
            }
            XCTAssertEqual(try decode(version: 15), architecture)
            XCTAssertThrowsError(try decode(version: 14)) { error in
                guard case .fieldNewerThanFormat(let field, let introduced, _, let version, _)?
                        = error as? ArchitectureFormat.FormatError else { return XCTFail("\(error)") }
                XCTAssertEqual(field, "feature_set \(direction.rawValue)")
                XCTAssertEqual(introduced, 15)
                XCTAssertEqual(version, 14)
            }
        }
    }
}
