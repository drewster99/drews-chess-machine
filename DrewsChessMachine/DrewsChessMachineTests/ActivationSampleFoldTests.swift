import XCTest
@testable import DrewsChessMachine

/// F3's fixed sample (plan validation V-F3, folds; V-A3, folds share no
/// `PositionKey`): drawn from a real corpus file the app writes, one
/// position per game, deduplicated by position, with folds from the game
/// ID's hash that are identical for every run that reads the file.
final class ActivationSampleFoldTests: XCTestCase {

    /// A sealed corpus of `games` random games of 20-39 plies; several games
    /// start with the same moves, so their early positions repeat.
    private func corpus(games: Int) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ActivationSampleFoldTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        var records: [GameRecord] = []
        var lcg: UInt64 = 0x5EED_0000_0000_0011
        for index in 0..<games {
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < 20 + index % 20 {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                // The first two plies come from few choices: repeated openings.
                let choice = moves.count < 2 ? Int((lcg >> 33) % 2) : Int((lcg >> 33) % UInt64(legal.count))
                let move = legal[choice]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            records.append(GameRecord(moves: moves, outcome: .draw, terminationReason: .maxPlies))
        }
        let corpus = try GameCorpus.create(name: "activation-sample", comment: "ActivationSampleFoldTests",
                                           shardSoftLimitBytes: 2048, parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        for record in records { try corpus.append(record) }
        try corpus.seal()
        return corpus.directory
    }

    /// Protects: every checkpoint's run splits the sample the same way, and
    /// no position (`PositionKey`) is in two folds (nor twice in one). Two
    /// reads of the same file, as two checkpoints' runs make them, give the
    /// same fold of every position and the same fold digests; a redrawn
    /// sample under the same seed is byte-identical. Fails if folds came
    /// from a per-run draw, or duplicates were kept.
    func testFoldsAreIdenticalAcrossRunsAndNoPositionIsInTwoFolds() throws {
        let directory = try corpus(games: 120)
        let sample = try ActivationSample.draw(corpusDirectory: directory, count: 90, seed: 7)
        XCTAssertEqual(sample.entries.count, 90)
        XCTAssertEqual(try sample.encoded(), try ActivationSample.draw(corpusDirectory: directory, count: 90, seed: 7).encoded())
        let file = directory.deletingLastPathComponent().appendingPathComponent("sample.json")
        _ = try FileSafety.writeNewFile(try sample.encoded(), at: file)
        let (first, firstSHA) = try ActivationSample.read(at: file)
        let (second, secondSHA) = try ActivationSample.read(at: file)
        XCTAssertEqual(firstSHA, secondSHA)
        let firstPositions = try first.positions()
        let secondPositions = try second.positions()
        XCTAssertEqual(firstPositions.map(\.fold), secondPositions.map(\.fold))
        for fold in ActivationSample.Fold.allCases { XCTAssertEqual(first.foldDigest(fold), second.foldDigest(fold)) }
        XCTAssertEqual(ActivationStatsCLI.foldChunks(firstPositions, chunk: 16).map(\.indices),
                       ActivationStatsCLI.foldChunks(secondPositions, chunk: 16).map(\.indices))
        // No position in two folds, or twice at all; every fold present.
        var foldOfKey: [PositionKey: ActivationSample.Fold] = [:]
        for position in firstPositions {
            XCTAssertNil(foldOfKey.updateValue(position.fold, forKey: PositionKey(from: position.state)), "a repeated position")
        }
        XCTAssertEqual(Set(firstPositions.map(\.fold)), Set(ActivationSample.Fold.allCases))
        // Folds follow the game ID's hash, and every chunk stays in one fold.
        for entry in first.entries { XCTAssertEqual(entry.fold, ActivationSample.fold(game: entry.game)) }
        for chunk in ActivationStatsCLI.foldChunks(firstPositions, chunk: 16) {
            XCTAssertTrue(chunk.indices.allSatisfy { firstPositions[$0].fold == chunk.fold })
        }
    }

    /// Protects: the duplicates rule. The corpus repeats early positions
    /// (games share their first plies), and drawing many positions must
    /// still return distinct ones; asking for more than the corpus has
    /// distinct is refused, never padded. Fails if the draw kept repeats.
    func testRepeatedPositionsAreSkippedAndAShortSampleRefused() throws {
        let directory = try corpus(games: 60)
        let sample = try ActivationSample.draw(corpusDirectory: directory, count: 50, seed: 3)
        let keys = try sample.positions().map { PositionKey(from: $0.state) }
        XCTAssertEqual(Set(keys).count, keys.count)
        XCTAssertThrowsError(try ActivationSample.draw(corpusDirectory: directory, count: 61, seed: 3))
    }

    /// Protects: a sample file whose fold disagrees with its game's hash,
    /// or whose moves do not replay to its FEN, is refused when read: a
    /// hand-edited split would silently leak positions between folds.
    func testATamperedSampleIsRefused() throws {
        let directory = try corpus(games: 40)
        let sample = try ActivationSample.draw(corpusDirectory: directory, count: 30, seed: 5)
        let index = try XCTUnwrap(sample.entries.firstIndex { !$0.moves.isEmpty })
        let entry = sample.entries[index]
        let otherFold = try XCTUnwrap(ActivationSample.Fold.allCases.first { $0 != entry.fold })
        func replacing(_ replacement: ActivationSample.Entry) -> ActivationSample {
            var entries = sample.entries
            entries[index] = replacement
            return ActivationSample(schema: sample.schema, corpusID: sample.corpusID, seed: sample.seed,
                                    streamName: sample.streamName, streamDerivation: sample.streamDerivation,
                                    requested: sample.requested, entries: entries)
        }
        XCTAssertNoThrow(try replacing(entry).positions())
        XCTAssertThrowsError(try replacing(ActivationSample.Entry(
            game: entry.game, fen: entry.fen, startFEN: entry.startFEN, moves: entry.moves, fold: otherFold)).positions())
        // The start position's FEN with the entry's (non-empty) moves.
        XCTAssertThrowsError(try replacing(ActivationSample.Entry(
            game: entry.game, fen: FENParser.fen(from: .starting), startFEN: entry.startFEN, moves: entry.moves,
            fold: entry.fold)).positions())
        XCTAssertNotEqual(try ActivationSample.draw(corpusDirectory: directory, count: 30, seed: 6).encoded(),
                          try sample.encoded(), "another seed draws another sample")
    }
}
