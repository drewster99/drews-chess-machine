import CryptoKit
import Foundation

/// A frozen, ordered list of one lineage's checkpoints
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, A1 / A2): each file's
/// path, SHA-256, `model_id` and trainer step, sorted by trainer step.
///
/// Model ID and step come from the file's header through `ModelDescription`
/// (the lineage record and `ModelFileStepReading`, what `--describe-model`
/// prints), never from the file name: a name's step can be a segment's own
/// step, and a resumed segment's files carry another writer's model ID. Sorting
/// by trainer step keeps the off-grid segment ends (765, 106,140, …) in place,
/// where a sort by name (`step1000` before `step765`) or modification time
/// would not. Two files at one trainer step are refused, naming both: a
/// history can only have one state per step.
///
/// The list is written once (`--freeze-checkpoint-list`), and every later
/// output names the list file's own SHA-256, so the probe records, histories,
/// losses and averages built from it say which list they used; a record of a
/// file missing from the list is refused (`entry(forModelFileSHA256:)`).
struct CheckpointList: Sendable, Equatable {
    static let schema = 1

    struct Entry: Codable, Sendable, Equatable {
        let path: String
        let sha256: String
        let modelID: String
        let trainerStep: Int

        enum CodingKeys: String, CodingKey {
            case path, sha256
            case modelID = "model_id"
            case trainerStep = "trainer_step"
        }
    }

    enum ListError: Error, LocalizedError, Equatable {
        case empty
        case duplicateStep(step: Int, first: String, second: String)
        case noTrainerStep(path: String)
        case unreadable(String)
        case notSorted(String)
        case fileChanged(path: String, listed: String, actual: String)
        case notListed(String)

        var errorDescription: String? {
            switch self {
            case .empty: return "the checkpoint list is empty"
            case let .duplicateStep(step, first, second):
                return "trainer step \(step) is held by two files: \(first) and \(second)"
            case .noTrainerStep(let path): return "\(path) records no trainer step"
            case .unreadable(let detail): return "checkpoint list unreadable: \(detail)"
            case .notSorted(let detail): return "checkpoint list is not in trainer-step order: \(detail)"
            case let .fileChanged(path, listed, actual):
                return "\(path) has SHA-256 \(actual), not the listed \(listed)"
            case .notListed(let detail): return "not in the checkpoint list: \(detail)"
            }
        }
    }

    /// What the list was built from (recorded; informational).
    let source: String
    let entries: [Entry]

    /// The list `described` checkpoints make, sorted by trainer step.
    /// Refuses an empty list, a file without a trainer step and two files at
    /// one step.
    static func make(source: String, described: [Entry]) throws -> CheckpointList {
        guard !described.isEmpty else { throw ListError.empty }
        let sorted = described.sorted { $0.trainerStep < $1.trainerStep }
        for (a, b) in zip(sorted, sorted.dropFirst()) where a.trainerStep == b.trainerStep {
            throw ListError.duplicateStep(step: a.trainerStep, first: a.path, second: b.path)
        }
        return CheckpointList(source: source, entries: sorted)
    }

    /// One file's entry, from its header and its bytes.
    static func describe(fileAt url: URL) throws -> Entry {
        let description = try ModelDescription.describe(fileAt: url)
        guard let step = description.stepReading.trainerStep else { throw ListError.noTrainerStep(path: url.path) }
        return Entry(path: url.path, sha256: try AblationRunFolder.fileSHA256(at: url),
                     modelID: description.modelID, trainerStep: step)
    }

    var modelIDs: Set<String> { Set(entries.map(\.modelID)) }

    func encoded() throws -> Data {
        let object: [String: Any] = [
            "schema": Self.schema,
            "source": source,
            "build": BuildInfo.buildNumber,
            "git": BuildInfo.gitHash,
            "count": entries.count,
            "model_ids": modelIDs.sorted(),
            "entries": try entries.map { entry -> Any in
                try JSONSerialization.jsonObject(with: JSONEncoder().encode(entry))
            },
        ]
        return try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .prettyPrinted])
    }

    /// The list at `url` and the SHA-256 of its bytes (what every output
    /// built from it names). Refuses a list out of trainer-step order or with
    /// a repeated step: a list is only ever written sorted.
    static func read(at url: URL) throws -> (list: CheckpointList, sha256: String) {
        let data = try Data(contentsOf: url)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ListError.unreadable("\(url.path) is not a JSON object")
        }
        guard object["schema"] as? Int == schema else {
            throw ListError.unreadable("\(url.path): schema \(String(describing: object["schema"])), expected \(schema)")
        }
        guard let source = object["source"] as? String, let raw = object["entries"] else {
            throw ListError.unreadable("\(url.path) has no source or entries")
        }
        let entries = try JSONDecoder().decode([Entry].self, from: JSONSerialization.data(withJSONObject: raw))
        guard !entries.isEmpty else { throw ListError.empty }
        for (a, b) in zip(entries, entries.dropFirst()) where a.trainerStep >= b.trainerStep {
            throw ListError.notSorted("\(a.path) (\(a.trainerStep)) before \(b.path) (\(b.trainerStep))")
        }
        return (CheckpointList(source: source, entries: entries), AblationRunFolder.hex(SHA256.hash(data: data)))
    }

    /// The entry at `trainerStep`, or a refusal naming it.
    func entry(atStep trainerStep: Int) throws -> Entry {
        guard let entry = entries.first(where: { $0.trainerStep == trainerStep }) else {
            throw ListError.notListed("trainer step \(trainerStep)")
        }
        return entry
    }

    /// The entry whose file has this SHA-256, or a refusal naming it.
    func entry(forModelFileSHA256 sha256: String) throws -> Entry {
        guard let entry = entries.first(where: { $0.sha256 == sha256 }) else {
            throw ListError.notListed("model file SHA-256 \(sha256)")
        }
        return entry
    }

    /// Refuses `entry`'s file when its bytes are no longer the listed ones.
    static func requireUnchanged(_ entry: Entry, actualSHA256: String) throws {
        guard actualSHA256 == entry.sha256 else {
            throw ListError.fileChanged(path: entry.path, listed: entry.sha256, actual: actualSHA256)
        }
    }
}
