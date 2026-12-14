import CryptoKit
import Foundation
import os

/// Stockfish centipawn loss of the network's move against the right move
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, B1). Pure rules
/// here; `StockfishLossCLI` drives the engines and writes the results.
///
/// **Perspective.** Each child position (after a move) is evaluated with the
/// opponent to move, and its score is negated into the puzzle mover's view.
/// Loss = max(0, value(right child) − value(played child)), the right move
/// being the best-valued accepted move, so the right move's own loss is 0.
///
/// **Mates and terminals.** A child that is checkmate is worth +100,000 to the
/// mover, a stalemate 0, without asking the engine. An engine's `mate n` is
/// ±(100,000 − 100·|n|) for the side to move. Losses are capped at 2,000 cp for
/// averages, and the rows where the right move forces mate and the played
/// move does not are counted apart ("mate missed"), uncapped.
enum StockfishLoss {
    static let mateValue = 100_000
    static let mateStep = 100
    /// A value at or above this is a forced mate for the mover.
    static let mateThreshold = 50_000
    static let lossCap = 2_000

    /// What a child position is worth, before perspective.
    enum ChildEvaluation: Sendable, Equatable {
        /// The mover's move ended the game.
        case checkmate
        case stalemate
        /// The engine's score for the side to move in the child (the opponent).
        case engine(UCIScore)
    }

    /// The child's value from the puzzle mover's view.
    static func moverValue(_ child: ChildEvaluation) -> Int {
        switch child {
        case .checkmate: return mateValue
        case .stalemate: return 0
        case .engine(let score): return -sideToMoveValue(score)
        }
    }

    /// An engine score as a value for the side to move.
    static func sideToMoveValue(_ score: UCIScore) -> Int {
        switch score {
        case .centipawns(let cp): return cp
        case .mate(let n) where n > 0: return mateValue - mateStep * n
        case .mate(let n): return -(mateValue - mateStep * abs(n))
        }
    }

    static func loss(rightValue: Int, playedValue: Int) -> Int { max(0, rightValue - playedValue) }
    static func cappedLoss(_ loss: Int) -> Int { min(loss, lossCap) }
    static func isMateMissed(rightValue: Int, playedValue: Int) -> Bool {
        rightValue >= mateThreshold && playedValue < mateThreshold
    }

    // MARK: - Engine identity and cache

    /// Everything a cached evaluation depends on besides the position and
    /// move: a row made under any other identity is never reused.
    struct EngineIdentity: Sendable, Equatable, Codable, Hashable {
        let binarySHA256: String
        let idName: String
        let depth: Int
        let threads: Int
        let hashMB: Int
        let multiPV: Int

        enum CodingKeys: String, CodingKey {
            case binarySHA256 = "binary_sha256", idName = "id_name", depth, threads, hashMB = "hash_mb"
            case multiPV = "multipv"
        }
    }

    /// One cached child evaluation, keyed by the parent FEN and the move.
    struct CacheRow: Sendable, Equatable, Codable {
        let fen: String
        let move: String
        let engine: EngineIdentity
        let score: UCIScore
    }

    /// Cache rows in `folder` (every `cache-*.jsonl` part, never rewritten:
    /// each run publishes its new rows as new parts), keyed by FEN and move,
    /// for `engine` only.
    static func loadCache(folder: URL, engine: EngineIdentity) throws -> [String: UCIScore] {
        guard FileManager.default.fileExists(atPath: folder.path) else { return [:] }
        var cache: [String: UCIScore] = [:]
        let decoder = JSONDecoder()
        for url in try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        where url.lastPathComponent.hasPrefix("cache-") && url.pathExtension == "jsonl" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for line in text.split(separator: "\n") where !line.isEmpty {
                let row = try decoder.decode(CacheRow.self, from: Data(line.utf8))
                if row.engine == engine { cache[cacheKey(fen: row.fen, move: row.move)] = row.score }
            }
        }
        return cache
    }

    static func cacheKey(fen: String, move: String) -> String { fen + "|" + move }

    /// Publishes `rows` as a new cache part (`cache-<run>-<part>.jsonl`).
    static func publishCachePart(_ rows: [CacheRow], folder: URL, run: String, part: Int) throws {
        guard !rows.isEmpty else { return }
        var data = Data()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for row in rows {
            data.append(try encoder.encode(row))
            data.append(Data("\n".utf8))
        }
        _ = try FileSafety.publishNewFile(data, to: folder.appendingPathComponent(String(format: "cache-%@-%05d.jsonl", run, part)))
    }
}
