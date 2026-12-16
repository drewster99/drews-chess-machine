import CryptoKit
import Foundation

/// The per-checkpoint puzzle records `--probe-model --probe-records-out
/// <folder>` writes (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F2):
/// one `AblationPassRecord` (schema 2, margin and top-moves blocks) per
/// checkpoint × set, named by the file's `model_id` and trainer step, and a
/// JSON companion beside it naming the model file's SHA-256, the set, the
/// build and the battery's summary.
///
/// The record is published first and the companion last, so a companion on
/// disk always has its record; a reader takes a record only through its
/// companion and checks the record's checksum against the one the companion
/// names. A record whose companion names another model file (a different file
/// at the same model ID and step) is refused, never read as this one's.
enum ProbeRecordStore {
    static let companionSchema = 1

    /// `<model_id>-step<trainer step>.<set>` — the record is `.bin`, its
    /// companion `.json`.
    static func baseName(modelID: String, trainerStep: Int, setLabel: String) -> String {
        "\(modelID)-step\(trainerStep).\(setLabel)"
    }

    static func recordURL(folder: URL, modelID: String, trainerStep: Int, setLabel: String) -> URL {
        folder.appendingPathComponent(baseName(modelID: modelID, trainerStep: trainerStep, setLabel: setLabel) + ".bin")
    }

    static func companionURL(folder: URL, modelID: String, trainerStep: Int, setLabel: String) -> URL {
        folder.appendingPathComponent(baseName(modelID: modelID, trainerStep: trainerStep, setLabel: setLabel) + ".json")
    }

    /// What a companion states.
    struct Companion: Codable, Sendable, Equatable {
        let schema: Int
        let modelPath: String
        let modelFileSHA256: String
        let modelID: String
        let trainerStep: Int
        let setID: String
        let setFingerprintSHA256: String
        let puzzles: Int
        let setFile: String?
        let build: Int
        let git: String
        let recordSHA256: String
        let recordSchema: Int
        /// The checkpoint list the probe was run from, when it was.
        let checkpointListSHA256: String?
        /// The battery's summary line (the same object `--probe-out` prints),
        /// so totals can be checked against a probe log without the record.
        let solved: Int
        let top5Correct: Int
        let pElo: Double?

        enum CodingKeys: String, CodingKey {
            case schema
            case modelPath = "model_path"
            case modelFileSHA256 = "model_file_sha256"
            case modelID = "model_id"
            case trainerStep = "trainer_step"
            case setID = "set_id"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
            case puzzles
            case setFile = "set_file"
            case build, git
            case recordSHA256 = "record_sha256"
            case recordSchema = "record_schema"
            case checkpointListSHA256 = "checkpoint_list_sha256"
            case solved
            case top5Correct = "top5_correct"
            case pElo = "pelo"
        }
    }

    enum StoreError: Error, LocalizedError, Equatable {
        case missing(String)
        case mismatch(String)

        var errorDescription: String? {
            switch self {
            case .missing(let detail): return "probe record missing: \(detail)"
            case .mismatch(let detail): return "probe record does not match: \(detail)"
            }
        }
    }

    /// Whether a complete record of `companion`'s probe (same model file, set,
    /// build and checkpoint list) is already in `folder`; throws when
    /// something else is there under its names. A record without its
    /// companion (a write interrupted between the two) is not complete:
    /// `publish` finishes it when the new record's bytes are the same.
    static func existing(_ companion: Companion, setLabel: String, in folder: URL) throws -> Bool {
        let companionURL = companionURL(folder: folder, modelID: companion.modelID, trainerStep: companion.trainerStep,
                                        setLabel: setLabel)
        guard FileManager.default.fileExists(atPath: companionURL.path) else { return false }
        let stored = try JSONDecoder().decode(Companion.self, from: Data(contentsOf: companionURL))
        guard stored.modelFileSHA256 == companion.modelFileSHA256, stored.setFingerprintSHA256 == companion.setFingerprintSHA256,
              stored.build == companion.build, stored.checkpointListSHA256 == companion.checkpointListSHA256 else {
            throw StoreError.mismatch("\(companionURL.path) is of model file \(stored.modelFileSHA256), set "
                + "\(stored.setFingerprintSHA256), build \(stored.build), list \(stored.checkpointListSHA256 ?? "none"); "
                + "this probe is \(companion.modelFileSHA256), \(companion.setFingerprintSHA256), build \(companion.build), "
                + "list \(companion.checkpointListSHA256 ?? "none")")
        }
        _ = try readRecord(companionAt: companionURL, folder: folder)
        return true
    }

    /// Publishes `record` and then its companion (the companion's
    /// `recordSHA256` is the record's checksum trailer). A record already
    /// there with exactly these bytes (its companion's write was interrupted)
    /// is kept and only the companion is written; any other record there is
    /// refused. The whole bytes are compared, not the stored trailer: an
    /// orphan whose payload was damaged but whose trailer survived would
    /// otherwise be certified by a new companion, and only a later reader
    /// recomputing the checksum would refuse it.
    static func publish(_ record: AblationPassRecord, companion: Companion, setLabel: String, in folder: URL) throws {
        let data = record.encoded()
        guard AblationRunFolder.hex(data.suffix(SHA256.byteCount)) == companion.recordSHA256 else {
            throw StoreError.mismatch("the companion names another record checksum")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        let companionData = try encoder.encode(companion)
        let url = recordURL(folder: folder, modelID: companion.modelID, trainerStep: companion.trainerStep, setLabel: setLabel)
        if FileManager.default.fileExists(atPath: url.path) {
            let existing = try Data(contentsOf: url)
            guard existing == data else {
                throw StoreError.mismatch("\(url.path) holds other bytes than this record and has no companion; "
                                          + "remove it to rewrite")
            }
        } else {
            _ = try FileSafety.publishNewFile(data, to: url)
        }
        _ = try FileSafety.publishNewFile(companionData,
                                          to: companionURL(folder: folder, modelID: companion.modelID,
                                                           trainerStep: companion.trainerStep, setLabel: setLabel))
    }

    /// The record a companion names, checked against it (checksum, rows).
    static func readRecord(companionAt url: URL, folder: URL) throws -> (companion: Companion, record: AblationPassRecord) {
        let companion = try JSONDecoder().decode(Companion.self, from: Data(contentsOf: url))
        guard companion.schema == companionSchema, companion.recordSchema == Int(AblationPassRecord.schema) else {
            throw StoreError.mismatch("\(url.path): companion schema \(companion.schema), record schema \(companion.recordSchema)")
        }
        let recordURL = url.deletingPathExtension().appendingPathExtension("bin")
        guard FileManager.default.fileExists(atPath: recordURL.path) else {
            throw StoreError.missing(recordURL.path)
        }
        let data = try Data(contentsOf: recordURL)
        guard AblationRunFolder.hex(data.suffix(SHA256.byteCount)) == companion.recordSHA256 else {
            throw StoreError.mismatch("\(recordURL.path)'s checksum is not the one \(url.lastPathComponent) names")
        }
        let record = try AblationPassRecord(decoding: data)
        guard record.schemaVersion == AblationPassRecord.schema, record.hasMarginBlock, record.topMoves != nil else {
            throw StoreError.mismatch("\(recordURL.path) lacks the schema-2 margin or top-moves block")
        }
        guard record.solved.count == companion.puzzles else {
            throw StoreError.mismatch("\(recordURL.path) holds \(record.solved.count) rows; its companion says \(companion.puzzles)")
        }
        return (companion, record)
    }

    /// The record of `entry` (a checkpoint-list entry) on `setLabel`, refused
    /// unless its companion names the entry's model file and the expected set.
    static func record(for entry: CheckpointList.Entry, setLabel: String, setFingerprintSHA256: String,
                       in folder: URL) throws -> (companion: Companion, record: AblationPassRecord) {
        let companionURL = companionURL(folder: folder, modelID: entry.modelID, trainerStep: entry.trainerStep, setLabel: setLabel)
        guard FileManager.default.fileExists(atPath: companionURL.path) else {
            throw StoreError.missing("\(companionURL.path) (step \(entry.trainerStep), \(entry.modelID))")
        }
        let read = try readRecord(companionAt: companionURL, folder: folder)
        guard read.companion.modelFileSHA256 == entry.sha256 else {
            throw StoreError.mismatch("\(companionURL.path) is of model file \(read.companion.modelFileSHA256), "
                + "the list's step \(entry.trainerStep) is \(entry.sha256)")
        }
        guard read.companion.setFingerprintSHA256 == setFingerprintSHA256 else {
            throw StoreError.mismatch("\(companionURL.path) is of set \(read.companion.setFingerprintSHA256), not \(setFingerprintSHA256)")
        }
        return read
    }
}
