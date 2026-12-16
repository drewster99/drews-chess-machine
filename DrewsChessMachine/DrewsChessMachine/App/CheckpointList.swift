import CryptoKit
import Foundation

/// A frozen, ordered list of one lineage's checkpoints
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, A1 / A2): each file's
/// path, SHA-256, `model_id`, trainer step and lineage run ID, sorted by
/// trainer step.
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
/// Every file must carry the same lineage run ID (`LineageRecord.Run`, minted
/// when a run starts and inherited by every exact resume). Steps alone cannot
/// tell two runs apart: a probe log holding run A at 100,000 and run B at
/// 101,000 would otherwise freeze into one list, the history would count their
/// differences as learning and forgetting, and averaging would treat them as
/// consecutive states of one training line. A file without a lineage record is
/// refused for the same reason (its run is unknowable). Schema 1 lists, written
/// before the run ID was recorded, still read; their entries carry no run ID
/// (`lineageRunID == nil`), so the history and averaging read each listed
/// file's own header instead. Every list must also be one line of training
/// (`requireOneLine`), checked when it is frozen.
///
/// The list is written once (`--freeze-checkpoint-list`), and every later
/// output names the list file's own SHA-256, so the probe records, histories,
/// losses and averages built from it say which list they used; a record of a
/// file missing from the list is refused (`entry(forModelFileSHA256:)`).
struct CheckpointList: Sendable, Equatable {
    /// The schema this build writes. Schema 1 (no run IDs) is still read.
    static let schema = 2
    static let readableSchemas: Set<Int> = [1, 2]

    struct Entry: Codable, Sendable, Equatable {
        let path: String
        let sha256: String
        let modelID: String
        let trainerStep: Int
        /// The file's lineage run ID; nil only in a schema-1 list, which did
        /// not record it.
        let lineageRunID: String?

        enum CodingKeys: String, CodingKey {
            case path, sha256
            case modelID = "model_id"
            case trainerStep = "trainer_step"
            case lineageRunID = "lineage_run_id"
        }
    }

    enum ListError: Error, LocalizedError, Equatable {
        case empty
        case duplicateStep(step: Int, first: String, second: String)
        case noTrainerStep(path: String)
        case noLineageRunID(path: String)
        case mixedRuns(firstPath: String, firstRun: String, secondPath: String, secondRun: String)
        case notOneLine(earlier: String, later: String)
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
            case .noLineageRunID(let path):
                return "\(path) records no lineage run ID; a list can only hold one run's checkpoints"
            case let .mixedRuns(firstPath, firstRun, secondPath, secondRun):
                return "\(firstPath) is from run \(firstRun) and \(secondPath) from run \(secondRun); "
                    + "a list can only hold one run's checkpoints"
            case let .notOneLine(earlier, later):
                return "\(later) does not continue \(earlier)'s training (a sibling resume or branch of the same run); "
                    + "a list holds one line of checkpoints"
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
    /// Refuses an empty list, a file without a trainer step, a file without a
    /// lineage run ID, files of two runs and two files at one step.
    static func make(source: String, described: [Entry]) throws -> CheckpointList {
        guard !described.isEmpty else { throw ListError.empty }
        try requireOneRun(described)
        let sorted = described.sorted { $0.trainerStep < $1.trainerStep }
        for (a, b) in zip(sorted, sorted.dropFirst()) where a.trainerStep == b.trainerStep {
            throw ListError.duplicateStep(step: a.trainerStep, first: a.path, second: b.path)
        }
        return CheckpointList(source: source, entries: sorted)
    }

    /// One file's entry, from its header and its bytes, with its lineage
    /// record (for `requireOneLine`).
    static func describe(fileAt url: URL) throws -> (entry: Entry, record: LineageRecord) {
        let description = try ModelDescription.describe(fileAt: url)
        guard let step = description.stepReading.trainerStep else { throw ListError.noTrainerStep(path: url.path) }
        guard case .recorded(let record) = description.lineage else { throw ListError.noLineageRunID(path: url.path) }
        let entry = Entry(path: url.path, sha256: try AblationRunFolder.fileSHA256(at: url),
                          modelID: description.modelID, trainerStep: step, lineageRunID: record.run.lineageRunID)
        return (entry, record)
    }

    /// The lineage record in the header of `url` (a listed file), or a
    /// refusal naming it.
    static func lineageRecord(fileAt url: URL) throws -> LineageRecord {
        guard case .recorded(let record) = try ModelDescription.describe(fileAt: url).lineage else {
            throw ListError.noLineageRunID(path: url.path)
        }
        return record
    }

    /// Refuses checkpoints that are not one line of training: each, in
    /// trainer-step order, must continue the one before it
    /// (`NegativeAdvantageAuditCLI.continues`, the one rule: the same
    /// segment, or a later segment whose recorded history includes the
    /// earlier file's segment at or past its step). One run ID is not enough:
    /// two resumes from one file share the run ID but neither descends from
    /// the other, and a history or average across them would mix two
    /// trainings.
    static func requireOneLine(_ files: [(path: String, step: Int, record: LineageRecord)]) throws {
        let ordered = files.sorted { $0.step < $1.step }
        for (earlier, later) in zip(ordered, ordered.dropFirst()) {
            guard later.record.run.lineageRunID == earlier.record.run.lineageRunID else {
                throw ListError.mixedRuns(firstPath: earlier.path, firstRun: earlier.record.run.lineageRunID,
                                          secondPath: later.path, secondRun: later.record.run.lineageRunID)
            }
            guard NegativeAdvantageAuditCLI.continues(later.record, snapshot: earlier.record, snapshotStep: earlier.step,
                                                      candidateStep: later.step) else {
                throw ListError.notOneLine(earlier: earlier.path, later: later.path)
            }
        }
    }

    /// Refuses entries without a run ID or from more than one run, naming the
    /// first offending file.
    private static func requireOneRun(_ entries: [Entry]) throws {
        guard let first = entries.first else { throw ListError.empty }
        guard let run = first.lineageRunID else { throw ListError.noLineageRunID(path: first.path) }
        for entry in entries {
            guard let entryRun = entry.lineageRunID else { throw ListError.noLineageRunID(path: entry.path) }
            guard entryRun == run else {
                throw ListError.mixedRuns(firstPath: first.path, firstRun: run, secondPath: entry.path, secondRun: entryRun)
            }
        }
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
        guard let listSchema = object["schema"] as? Int, readableSchemas.contains(listSchema) else {
            throw ListError.unreadable("\(url.path): schema \(String(describing: object["schema"])), "
                                       + "expected one of \(readableSchemas.sorted())")
        }
        guard let source = object["source"] as? String, let raw = object["entries"] else {
            throw ListError.unreadable("\(url.path) has no source or entries")
        }
        let entries = try JSONDecoder().decode([Entry].self, from: JSONSerialization.data(withJSONObject: raw))
        guard !entries.isEmpty else { throw ListError.empty }
        if listSchema == 1 {
            if let recorded = entries.first(where: { $0.lineageRunID != nil }) {
                throw ListError.unreadable("\(url.path): a schema-1 list records no run IDs, but \(recorded.path) has one")
            }
        } else {
            // A schema-2 list is only ever written by `make`, one run throughout.
            try requireOneRun(entries)
        }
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
