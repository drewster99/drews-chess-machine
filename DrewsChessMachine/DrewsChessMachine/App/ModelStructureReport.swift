//
//  ModelStructureReport.swift
//  DrewsChessMachine
//
//  What `--model-structure` and `--model-structure-html` describe
//  (`MODEL_STRUCTURE_VIEW_PLAN.md`): a model file read through
//  `ModelDescription` (the one header reader every tool uses; no second
//  parser), or an architecture from a preset name or an architecture JSON
//  file (`ArchitecturePresetStore.resolveArchitecture`), plus the
//  architecture's `ArchitectureDescription`.
//

import Foundation

struct ModelStructureReport {

    enum Source {
        /// A model file (`.safetensors`, or a legacy `.dcmmodel`) at `path`.
        case modelFile(path: String, ModelDescription)
        /// A built-in or user preset, or a `NamedArchitecture` JSON file.
        case architecture(ArchitecturePresetStore.ResolvedArchitecture)
    }

    /// One labelled fact about the source, in display order.
    struct Fact: Equatable {
        let label: String
        let value: String
    }

    let source: Source
    let architecture: NetworkArchitecture
    let description: ArchitectureDescription

    /// The report of `value`: a model file when it names an existing regular
    /// file whose extension is not `.json` (decision D4), else a preset name
    /// or an architecture JSON path. Throws the reader's own error for a
    /// source it refuses (an unreadable model file, an unknown preset, an
    /// architecture `validate()` refuses).
    static func load(_ value: String) throws -> ModelStructureReport {
        let url = URL(fileURLWithPath: (value as NSString).expandingTildeInPath)
        if try namesModelFile(url) {
            let described = try ModelDescription.describe(fileAt: url)
            return try ModelStructureReport(source: .modelFile(path: value, described), architecture: described.architecture)
        }
        let resolved = try ArchitecturePresetStore.resolveArchitecture(nameOrPath: value)
        return try ModelStructureReport(source: .architecture(resolved), architecture: resolved.named.architecture)
    }

    init(source: Source, architecture: NetworkArchitecture) throws {
        self.source = source
        self.architecture = architecture
        self.description = try ArchitectureDescription.make(for: architecture)
    }

    /// Whether `url` is read as a model file: an existing regular file
    /// (following symbolic links, as the read does) whose extension is not
    /// `json`. Nothing at the path, or a folder, is not (the value is then
    /// tried as a preset name or architecture file). Anything else at the
    /// path — a FIFO, a socket, a device — is refused here, before any read
    /// could block on it.
    static func namesModelFile(_ url: URL) throws -> Bool {
        guard let item = try FileSafety.resolvedItem(at: url) else { return false }
        switch item.kind {
        case .regularFile:
            return url.pathExtension.lowercased() != "json"
        case .directory:
            return false
        case .symbolicLink, .fifo, .socket, .characterDevice, .blockDevice, .unknown:
            throw SourceError.notARegularFile(path: url.path, kind: item.kind)
        }
    }

    enum SourceError: LocalizedError, Equatable {
        case notARegularFile(path: String, kind: FileSafety.ItemKind)

        var errorDescription: String? {
            switch self {
            case .notARegularFile(let path, let kind):
                return "\(path) is a \(kind), not a model file or an architecture file"
            }
        }
    }

    /// The source's name as a heading shows it.
    var sourceName: String {
        switch source {
        case .modelFile(let path, _): return (path as NSString).lastPathComponent
        case .architecture(let resolved): return resolved.sourceName
        }
    }

    /// Everything known about the source besides its structure, in display
    /// order. A model file's facts come only from `ModelDescription`.
    var facts: [Fact] {
        var facts: [Fact]
        switch source {
        case .modelFile(let path, let described):
            facts = Self.modelFileFacts(path: path, described)
        case .architecture(let resolved):
            facts = [
                Fact(label: "source", value: "architecture \(resolved.sourceName)"),
                Fact(label: "label", value: resolved.named.label),
                Fact(label: "preset", value: resolved.presetName ?? "none (architecture file)"),
            ]
        }
        facts.append(Fact(label: "architecture", value: architecture.shortLabel))
        facts.append(Fact(label: "summary", value: architecture.architectureSummary))
        if let engram = architecture.engram, !engram.statesEveryHashSeed {
            facts.append(Fact(label: "hash seeds", value: "from-init-seed: derived from the init seed when a model is made"))
        }
        return facts
    }

    private static func modelFileFacts(path: String, _ described: ModelDescription) -> [Fact] {
        let reading = described.stepReading
        var facts = [
            Fact(label: "source", value: "model file \(path)"),
            Fact(label: "model ID", value: described.modelID),
            Fact(label: "creator", value: described.creator),
            Fact(label: "format", value: "v\(described.formatVersion)"),
            Fact(label: "legacy resolutions", value: described.legacyResolutions.isEmpty
                 ? "none" : described.legacyResolutions.joined(separator: "; ")),
            Fact(label: "step", value: "basis \(reading.basis.rawValue) · trainer step \(text(reading.trainerStep))"
                 + " · segment step \(text(reading.segmentStep))"),
            Fact(label: "optimizer velocity", value: described.includesOptimizerVelocity ? "included" : "not included"),
        ]
        facts.append(contentsOf: lineageFacts(described.lineage))
        facts.append(Fact(label: "test sets", value: ModelTestSetSummary(described.testSetResults).line))
        return facts
    }

    private static func lineageFacts(_ lineage: LineageRecord.Presence) -> [Fact] {
        switch lineage {
        case .unrecorded(let formatVersion):
            return [Fact(label: "lineage", value: "not recorded (format v\(formatVersion) predates lineage)")]
        case .recorded(let record):
            let parent = record.parent.map { "\($0.modelID)" } ?? "none"
            return [
                Fact(label: "lineage", value: "run \(record.run.lineageRunID) · segment \(record.run.segmentIndex)"
                     + " (\(record.run.start.rawValue)) · parent \(parent)"),
                Fact(label: "cum trainer step", value: text(record.steps.cumTrainerStep)),
                Fact(label: "naming", value: ModelNaming.compactText(record.modelNaming)),
            ]
        }
    }

    /// A count, or `unrecorded`.
    private static func text(_ value: Int?) -> String {
        value.map { $0.formatted(.number) } ?? "unrecorded"
    }
}
