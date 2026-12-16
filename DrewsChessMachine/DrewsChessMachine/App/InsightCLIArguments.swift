import Foundation

/// The flags of one network-insight command (`--freeze-checkpoint-list`,
/// `--checkpoint-history`, `--stockfish-loss`, `--average-checkpoints`,
/// `--engram-geometry`): every token must be one of the command's flags,
/// each given once, value flags followed by a value. One parser, so every such
/// command refuses an unknown flag the same way instead of ignoring it.
struct InsightCLIArguments {
    struct UsageError: Error, LocalizedError, Equatable {
        let message: String
        var errorDescription: String? { message }
    }

    private(set) var values: [String: String] = [:]
    private(set) var switches: Set<String> = []

    init(_ rawArgs: [String], command: String, valueFlags: Set<String>, switchFlags: Set<String> = []) throws {
        var index = 0
        while index < rawArgs.count {
            let token = rawArgs[index]
            if switchFlags.contains(token) {
                guard switches.insert(token).inserted else { throw UsageError(message: "\(token) given more than once") }
                index += 1
                continue
            }
            guard valueFlags.contains(token) else { throw UsageError(message: "\(command) does not accept '\(token)'") }
            guard values[token] == nil else { throw UsageError(message: "\(token) given more than once") }
            guard index + 1 < rawArgs.count, !rawArgs[index + 1].hasPrefix("--") else {
                throw UsageError(message: "\(token) requires a value")
            }
            values[token] = rawArgs[index + 1]
            index += 2
        }
    }

    func required(_ flag: String) throws -> String {
        guard let value = values[flag] else { throw UsageError(message: "\(flag) is required") }
        return value
    }

    func url(_ flag: String) throws -> URL {
        URL(fileURLWithPath: (try required(flag) as NSString).expandingTildeInPath)
    }

    func optionalURL(_ flag: String) -> URL? {
        values[flag].map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
    }

    /// A positive whole number, or `defaultValue` when the flag is absent.
    func positiveInt(_ flag: String, defaultValue: Int) throws -> Int {
        guard let raw = values[flag] else { return defaultValue }
        guard let value = Int(raw), value > 0 else {
            throw UsageError(message: "\(flag) requires a positive whole number, got '\(raw)'")
        }
        return value
    }

    /// Positions per GPU submission: 1…`ProbeModelCLI.forwardChunkPositions`,
    /// or `defaultValue` when the flag is absent. Checked here, with the other
    /// usage errors, so an out-of-range chunk exits with the command's usage
    /// status rather than after its inputs are loaded.
    func chunkPositions(_ flag: String, defaultValue: Int) throws -> Int {
        let value = try positiveInt(flag, defaultValue: defaultValue)
        guard value <= ProbeModelCLI.forwardChunkPositions else {
            throw UsageError(message: "\(flag) takes 1…\(ProbeModelCLI.forwardChunkPositions), got \(value)")
        }
        return value
    }

    /// A comma-separated list of whole numbers.
    func intList(_ flag: String) throws -> [Int] {
        let raw = try required(flag)
        return try raw.split(separator: ",", omittingEmptySubsequences: false).map { item in
            guard let value = Int(item.trimmingCharacters(in: .whitespaces)) else {
                throw UsageError(message: "\(flag): '\(item)' is not a whole number")
            }
            return value
        }
    }
}
