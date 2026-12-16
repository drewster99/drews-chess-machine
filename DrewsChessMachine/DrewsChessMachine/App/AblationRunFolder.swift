import CryptoKit
import Foundation

/// An `--ablation-map` run folder as this build reads it: its manifest, the
/// identity checks a resume or a summary rebuild makes against it, the names
/// of its files, and which passes its records hold
/// (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`, "Resume").
///
/// Manifest schemas:
/// - **1** (builds before resume validation): the model is named by
///   `model_content_sha256`, the safetensors data-region hash (absent on a
///   hashless file, and blind to a change in the header's architecture); no
///   selection is recorded, only the sites; the intact pass is one
///   `passes/intact.bin` for every site (manifest key `intact_vs_production`,
///   maps 1–3) or one per site (key `intact`). Only a summary rebuild reads a
///   schema-1 run; a resume that runs passes is refused (its build differs
///   from this one's in any case).
/// - **2**: the model by the SHA-256 of the whole file; the resolved
///   selection, the union of every invocation's; the set's breakdown
///   fingerprint; the reference sample's identity with its positions' digest;
///   per-site intact passes.
///
/// A pass counts as done only when all its files exist: the exemplars are
/// published before the record and a site's agreement before its intact
/// record, so a record on disk always has its companion (a crash between the
/// two leaves only the companion, which the rerun replaces).
enum AblationRunFolder {
    static let currentSchema = 2

    enum FolderError: Error, LocalizedError, Equatable {
        /// The manifest cannot be read as a run's.
        case manifest(String)
        /// The run and this invocation differ (model, set, build, methods,
        /// reference sample, selection, intact pass).
        case mismatch(String)
        /// A file the run needs is missing.
        case missing(String)
        /// Another process holds the run folder's `.lock` (a map writing it,
        /// or another index or analysis).
        case inUse(String)

        var errorDescription: String? {
            switch self {
            case .manifest(let detail): return "manifest: \(detail)"
            case .mismatch(let detail): return detail
            case .missing(let detail): return detail
            case .inUse(let folder): return "\(folder) is in use by another run (its .lock is held)"
            }
        }
    }

    // MARK: - Lock

    /// Takes the run folder's `.lock` without waiting, for a command that
    /// adds to an existing run (`--ablation-index`, `--ablation-analysis`);
    /// held until the returned handle closes (at the latest, process exit).
    /// Refuses a folder whose lock another process holds (a map writing it)
    /// and a folder with no `.lock` (no ablation run).
    static func lockExistingRun(_ folder: URL) throws -> FileHandle {
        switch try FileSafety.openExistingRegularFileWithExclusiveLock(at: folder.appendingPathComponent(".lock")) {
        case .locked(let handle, _): return handle
        case .heldByAnotherOpenFile: throw FolderError.inUse(folder.path)
        case .gone: throw FolderError.missing("\(folder.path) holds no ablation run (no .lock)")
        }
    }

    // MARK: - File names

    static func recordURL(_ passesURL: URL, unit: String, method: AblationMapCLI.Method) -> URL {
        passesURL.appendingPathComponent("\(unit).\(method.rawValue).bin")
    }

    static func exemplarsURL(_ exemplarsFolder: URL, unit: String, method: AblationMapCLI.Method) -> URL {
        exemplarsFolder.appendingPathComponent("\(unit).\(method.rawValue).json")
    }

    static func intactRecordURL(_ passesURL: URL, site: String) -> URL {
        passesURL.appendingPathComponent(intactRecordFile(layout: .perSite, site: site))
    }

    /// The file name of the intact record a pass of `site` pairs with.
    static func intactRecordFile(layout: StoredRun.IntactLayout, site: String) -> String {
        switch layout {
        case .single: return "intact.bin"
        case .perSite: return "intact.\(site).bin"
        }
    }

    static func intactAgreementURL(_ passesURL: URL, site: String) -> URL {
        passesURL.appendingPathComponent("intact.\(site).json")
    }

    static func meansURL(_ passesURL: URL, site: String) -> URL {
        passesURL.appendingPathComponent("means.\(site).json")
    }

    /// Schema 1's one intact pass for every site (one network for the run).
    static func singleIntactRecordURL(_ passesURL: URL) -> URL {
        passesURL.appendingPathComponent(intactRecordFile(layout: .single, site: ""))
    }

    /// The run folder's manifest, parsed.
    static func readStoredRun(_ runFolder: URL) throws -> StoredRun {
        let url = runFolder.appendingPathComponent("manifest.json")
        guard let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw FolderError.manifest("\(url.path) is not an object")
        }
        return try StoredRun(manifest: manifest)
    }

    /// One puzzle in a thousand: beyond it a site's mask moves results with
    /// every unit kept (it splits fused bf16 work), so its passes would
    /// measure a slightly different network.
    static func intactOutsideTolerance(solveDifferences: Int, puzzles: Int) -> Bool {
        // A count whose thousandfold overflows (only a corrupted record holds
        // one) is outside every tolerance, never a trap.
        let (scaled, overflow) = solveDifferences.multipliedReportingOverflow(by: 1000)
        return overflow || scaled > puzzles
    }

    // MARK: - Identities

    /// What identifies the model a run maps.
    struct ModelIdentity: Equatable {
        /// SHA-256 of the whole file (header and data): any change to the
        /// architecture, the weights or the metadata changes it.
        let fileSHA256: String
        /// The safetensors data-region hash the file records, or nil.
        let contentSHA256: String?
        let modelID: String
    }

    /// The puzzle set: the set's own fingerprint (positions and answers)
    /// and the breakdown fingerprint (category, rating and tags per
    /// puzzle), which the set fingerprint leaves out.
    struct SetIdentity: Equatable {
        let id: String
        let fingerprintSHA256: String
        let puzzles: Int
        let breakdownFingerprintSHA256: String

        var jsonObject: [String: Any] {
            ["id": id, "fingerprint_sha256": fingerprintSHA256, "puzzles": puzzles,
             "breakdown_fingerprint_sha256": breakdownFingerprintSHA256]
        }
    }

    /// The model file at `url` and its identity, both from one read of its
    /// bytes, so the hash checked against a run always names the weights and
    /// architecture loaded (a file replaced between a hash and a load could
    /// otherwise pair one file's hash with another's weights).
    static func loadModel(at url: URL) throws -> (file: ModelCheckpointFile, identity: ModelIdentity) {
        let data = try CheckpointManager.readModelFileBytes(at: url)
        let file = try CheckpointManager.loadModelFile(fromBytes: data, source: url.lastPathComponent)
        return (file, ModelIdentity(fileSHA256: hex(SHA256.hash(data: data)),
                                    contentSHA256: file.safetensorsProvenance?.contentSHA256, modelID: file.modelID))
    }

    /// SHA-256 of the file at `url`, read in 8 MiB pieces.
    static func fileSHA256(at url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        var hasher = SHA256()
        do {
            while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty {
                hasher.update(data: chunk)
            }
        } catch {
            do {
                try handle.close()
            } catch let closeError {
                SessionLogger.shared.log("[ABLATION] closing \(url.path) after a failed read: \(closeError.localizedDescription)")
            }
            throw error
        }
        try handle.close()
        return hex(hasher.finalize())
    }

    /// Each puzzle's breakdown keys in set order (category, rating or `-`,
    /// its distinct tags sorted), hashed.
    static func breakdownFingerprint(_ puzzles: [AblationSummary.Puzzle]) -> String {
        var hasher = SHA256()
        for puzzle in puzzles {
            let rating = puzzle.rating.map(String.init) ?? "-"
            let tags = Set(puzzle.tags).sorted().joined(separator: " ")
            hasher.update(data: Data("\(puzzle.category)\t\(rating)\t\(tags)\n".utf8))
        }
        return hex(hasher.finalize())
    }

    /// The reference sample's identity: where it came from and a digest of
    /// the input planes the network reads for it (every position, in order,
    /// in `encoding`, as Float32 bit patterns, little-endian like every
    /// Apple platform).
    static func referenceIdentity(_ sample: EngramAnalysisPositions, encoding: InputEncoding,
                                  chunkPositions: Int) -> (object: [String: Any], positionsSHA256: String) {
        var hasher = SHA256()
        var start = 0
        while start < sample.count {
            let end = min(start + chunkPositions, sample.count)
            let planes = sample.encoded(start..<end, encoding)
            planes.withUnsafeBytes { hasher.update(bufferPointer: $0) }
            start = end
        }
        let digest = hex(hasher.finalize())
        var object = sample.jsonObject
        object["positions_sha256"] = digest
        object["encoding"] = encoding.rawValue
        return (object, digest)
    }

    static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - The stored run

    /// A run folder's manifest, parsed.
    struct StoredRun {
        enum IntactLayout: Equatable {
            /// `passes/intact.bin` for every site (schema 1, one network).
            case single
            /// `passes/intact.<site>.bin` and `.json` per site.
            case perSite
        }

        let manifest: [String: Any]
        let schema: Int
        let intactLayout: IntactLayout
        let methods: [AblationMapCLI.Method]
        let siteNames: [String]
        /// The resolved selection (schema 2); nil for schema 1.
        let unitNames: [String]?
        /// The kind of network every site ran on: a channel select, or a
        /// spatial select (an R6 map of spatial units). A run made before the
        /// key existed is a channel-select map.
        let intervention: AblationIntervention
        /// Positions per submission (`chunk_positions`, 1-8,192). A map
        /// made before the intervention was recorded and without the key ran
        /// at the map's then-fixed chunk (`AblationMapCLI.chunkPositions`);
        /// any other manifest must state it.
        let chunkPositions: Int
        /// Positions per site-sum submission of the means
        /// (`means_chunk_positions`): recorded from phase 6 on; a manifest
        /// without it took them at the map's then-fixed 2,048
        /// (`AblationMapCLI.referenceChunkPositions`).
        let meansChunkPositions: Int

        init(manifest: [String: Any]) throws {
            self.manifest = manifest
            // An intervention run (`--ablation-pairs`, `--ablation-affine`)
            // keeps its records per instrumented network: never read as a map.
            if let kind = manifest[AblationInterventionRun.kindKey] {
                throw FolderError.manifest("a \(kind) run (records keyed by their network's site set), not an ablation map")
            }
            guard let schema = manifest["schema"] as? Int else { throw FolderError.manifest("no schema") }
            guard schema == 1 || schema == AblationRunFolder.currentSchema else {
                throw FolderError.manifest("schema \(schema) is not one this build reads (1, \(AblationRunFolder.currentSchema))")
            }
            self.schema = schema
            guard let methodNames = manifest["methods"] as? [String] else { throw FolderError.manifest("no methods") }
            methods = try methodNames.map { name in
                guard let method = AblationMapCLI.Method(rawValue: name) else {
                    throw FolderError.manifest("unknown method '\(name)'")
                }
                return method
            }
            switch manifest["intervention"] {
            case nil:
                intervention = .channelSelect
            case let name as String:
                guard let kind = AblationIntervention(rawValue: name), kind == .channelSelect || kind == .spatialSelect else {
                    throw FolderError.manifest("intervention '\(name)' is not a map's (channel_select, spatial_select)")
                }
                intervention = kind
            case let other?:
                throw FolderError.manifest("intervention is \(other), not a name")
            }
            switch manifest["chunk_positions"] {
            case nil:
                guard manifest["intervention"] == nil else {
                    throw FolderError.manifest("no chunk_positions beside an intervention (every such map records it)")
                }
                chunkPositions = AblationMapCLI.chunkPositions
            case let number as NSNumber where CFGetTypeID(number) != CFBooleanGetTypeID()
                && (1...AblationMapCLI.chunkPositions).contains(number.intValue) && Double(number.intValue) == number.doubleValue:
                chunkPositions = number.intValue
            case let other?:
                throw FolderError.manifest("chunk_positions is \(other), not a whole number 1-\(AblationMapCLI.chunkPositions)")
            }
            switch manifest["means_chunk_positions"] {
            case nil:
                meansChunkPositions = AblationMapCLI.referenceChunkPositions
            case let number as NSNumber where CFGetTypeID(number) != CFBooleanGetTypeID()
                && (1...AblationMapCLI.referenceChunkPositions).contains(number.intValue) && Double(number.intValue) == number.doubleValue:
                meansChunkPositions = number.intValue
            case let other?:
                throw FolderError.manifest("means_chunk_positions is \(other), not a whole number 1-\(AblationMapCLI.referenceChunkPositions)")
            }
            guard let sites = manifest["sites"] as? [[String: Any]] else { throw FolderError.manifest("no sites") }
            siteNames = try sites.map { site in
                guard let id = site["id"] as? String else { throw FolderError.manifest("a site without an id") }
                return id
            }
            if schema == 1 {
                if manifest["intact_vs_production"] != nil {
                    intactLayout = .single
                } else if manifest["intact"] is String {
                    intactLayout = .perSite
                } else {
                    throw FolderError.manifest("schema 1 without intact_vs_production or intact")
                }
                unitNames = nil
            } else {
                intactLayout = .perSite
                guard let units = manifest["units"] as? [String] else { throw FolderError.manifest("no units") }
                unitNames = units
            }
        }

        /// Refuses a model other than the run's.
        func requireSameModel(_ current: ModelIdentity) throws {
            if schema == 1 {
                // Schema 1 recorded only the data-region hash: equal non-null
                // hashes and model IDs are the best it can say.
                guard let stored = manifest["model_content_sha256"] as? String else {
                    throw FolderError.mismatch("the run recorded no model hash (a hashless model file): its model cannot be identified")
                }
                guard stored == current.contentSHA256, manifest["model_id"] as? String == current.modelID else {
                    throw FolderError.mismatch("the run's model (\(manifest["model_id"] ?? "?"), content \(stored)) differs from "
                        + "this one (\(current.modelID), content \(current.contentSHA256 ?? "none"))")
                }
            } else {
                guard let stored = manifest["model_file_sha256"] as? String else {
                    throw FolderError.manifest("no model_file_sha256")
                }
                guard stored == current.fileSHA256 else {
                    throw FolderError.mismatch("the run's model file (SHA-256 \(stored)) differs from this one (\(current.fileSHA256))")
                }
            }
        }

        /// Refuses a set other than the run's. Returns notes for what a
        /// schema-1 run cannot check.
        func requireSameSet(_ current: SetIdentity) throws -> [String] {
            guard let stored = manifest["set"] as? [String: Any] else { throw FolderError.manifest("no set") }
            guard stored["id"] as? String == current.id,
                  stored["fingerprint_sha256"] as? String == current.fingerprintSHA256,
                  stored["puzzles"] as? Int == current.puzzles else {
                throw FolderError.mismatch("the run's puzzle set (\(stored["id"] ?? "?"), \(stored["puzzles"] ?? "?") puzzles) "
                    + "differs from this one (\(current.id), \(current.puzzles) puzzles)")
            }
            if schema == 1 {
                return ["the run (schema 1) recorded no breakdown fingerprint: categories, ratings and tags are read from the set as it is now"]
            }
            guard stored["breakdown_fingerprint_sha256"] as? String == current.breakdownFingerprintSHA256 else {
                throw FolderError.mismatch("the set's categories, ratings or tags differ from the run's (breakdown fingerprint)")
            }
            return []
        }

        /// The selection a resume runs: the run's units plus `requested`, in
        /// run order. A selection that leaves out a unit the run holds is
        /// refused (the union is what the run records).
        func resumedSelection(requested: [AblationMapCLI.Unit],
                              all: [AblationMapCLI.Unit]) throws -> (units: [AblationMapCLI.Unit], widened: Bool) {
            guard let stored = unitNames else {
                throw FolderError.mismatch("the run was made before resume validation (manifest schema 1): only "
                    + "\(AblationMapCLI.summariesOnlyFlag) reads it")
            }
            let known = Set(all.map(\.name))
            if let unknown = stored.first(where: { !known.contains($0) }) {
                throw FolderError.mismatch("the run's unit \(unknown) is not a unit of this model")
            }
            let requestedNames = Set(requested.map(\.name))
            let left = stored.filter { !requestedNames.contains($0) }
            guard left.isEmpty else {
                throw FolderError.mismatch("the selection leaves out \(left.count) of the run's units ("
                    + left.prefix(5).joined(separator: ", ") + (left.count > 5 ? ", …" : "")
                    + "); a resume may widen the run's selection, never narrow it")
            }
            let union = Set(stored).union(requestedNames)
            return (all.filter { union.contains($0.name) }, union.count > stored.count)
        }
    }

    // MARK: - The recorded passes

    /// What a summary rebuild summarizes: the units the run selected and
    /// recorded, each site's intact pass, the sites skipped for their intact
    /// pass, and notes.
    struct RecordedPasses {
        let units: [AblationMapCLI.Unit]
        let intactBySite: [AblationSiteID: AblationPassRecord]
        let skippedSites: [String]
        let notes: [String]
    }

    /// The passes `run`'s records hold, every one validated (header, rows,
    /// classes, checksum). Schema 2: the recorded selection; schema 1 (no
    /// selection recorded): every unit of the run's sites with a record for
    /// any of its methods. A selected unit missing one of its records, a
    /// site without its intact pass, and a record the folder does not
    /// hold are errors naming them, never a smaller rebuild. A per-site run's
    /// site whose intact pass was outside tolerance and that holds no
    /// record was skipped by the run and is named.
    static func recordedPasses(of run: StoredRun, all: [AblationMapCLI.Unit], passesURL: URL,
                               rows: Int, classes: Int) throws -> RecordedPasses {
        var notes: [String] = []
        let fileManager = FileManager.default
        func hasRecord(_ unit: AblationMapCLI.Unit, _ method: AblationMapCLI.Method) -> Bool {
            fileManager.fileExists(atPath: recordURL(passesURL, unit: unit.name, method: method).path)
        }
        var candidates: [AblationMapCLI.Unit]
        // A map's units are all of its networks' kind: spatial units on a
        // spatial select, every other unit on a channel select.
        let spatialRun = run.intervention == .spatialSelect
        if let names = run.unitNames.map(Set.init),
           let other = all.first(where: { $0.isSpatial != spatialRun && names.contains($0.name) }) {
            throw FolderError.mismatch("the run's unit \(other.name) is \(other.isSpatial ? "a spatial unit" : "not a spatial unit"), "
                + "but the run's networks are \(run.intervention.rawValue)")
        }
        let all = all.filter { $0.isSpatial == spatialRun }
        if let names = run.unitNames {
            let known = Set(all.map(\.name))
            if let unknown = names.first(where: { !known.contains($0) }) {
                throw FolderError.mismatch("the run's unit \(unknown) is not a unit of this model")
            }
            let selected = Set(names)
            candidates = all.filter { selected.contains($0.name) }
        } else {
            let sites = Set(run.siteNames)
            candidates = all.filter { unit in
                sites.contains(unit.site.description) && run.methods.contains { hasRecord(unit, $0) }
            }
        }
        // Records of a method this build refuses for the unit (a gated Engram
        // branch's whole-branch mean) are left out, and named.
        for unit in candidates {
            guard let refusal = unit.meanRefusal, run.methods.contains(.mean), hasRecord(unit, .mean) else { continue }
            notes.append("\(unit.name).mean: recorded, left out (\(refusal))")
        }

        // Each site's intact pass.
        var intactBySite: [AblationSiteID: AblationPassRecord] = [:]
        var skippedSites: [String] = []
        var siteOrder: [AblationSiteID] = []
        for unit in candidates where !siteOrder.contains(unit.site) { siteOrder.append(unit.site) }
        switch run.intactLayout {
        case .single:
            let record = try AblationPassRecord.read(at: singleIntactRecordURL(passesURL), rows: rows, classes: classes)
            for site in siteOrder { intactBySite[site] = record }
        case .perSite:
            for site in siteOrder {
                let record = try AblationPassRecord.read(at: intactRecordURL(passesURL, site: site.description),
                                                         rows: rows, classes: classes)
                let agreementURL = intactAgreementURL(passesURL, site: site.description)
                guard fileManager.fileExists(atPath: agreementURL.path) else {
                    throw FolderError.missing("\(agreementURL.path) is missing (the site's intact agreement)")
                }
                guard let agreement = try JSONSerialization.jsonObject(with: Data(contentsOf: agreementURL)) as? [String: Any],
                      let differences = agreement["solve_differences"] as? Int else {
                    throw FolderError.manifest("\(agreementURL.path) is not an intact agreement")
                }
                let siteUnits = candidates.filter { $0.site == site }
                let anyRecord = siteUnits.contains { unit in unit.methods(run.methods).contains { hasRecord(unit, $0) } }
                if intactOutsideTolerance(solveDifferences: differences, puzzles: rows), !anyRecord {
                    skippedSites.append("\(site) (intact differs from production on \(differences) puzzles)")
                    continue
                }
                intactBySite[site] = record
            }
            // Schema 1 lists no selection: a skipped site has no candidate
            // unit; name it from its agreement file.
            if run.unitNames == nil {
                for name in run.siteNames where !siteOrder.contains(where: { $0.description == name }) {
                    let agreementURL = intactAgreementURL(passesURL, site: name)
                    guard fileManager.fileExists(atPath: agreementURL.path),
                          let agreement = try JSONSerialization.jsonObject(with: Data(contentsOf: agreementURL)) as? [String: Any],
                          let differences = agreement["solve_differences"] as? Int,
                          intactOutsideTolerance(solveDifferences: differences, puzzles: rows) else {
                        notes.append("site \(name): no record")
                        continue
                    }
                    skippedSites.append("\(name) (intact differs from production on \(differences) puzzles)")
                }
            }
        }

        // Every selected unit's every record.
        let units = candidates.filter { intactBySite[$0.site] != nil }
        var missing: [String] = []
        for unit in units {
            for method in unit.methods(run.methods) where !hasRecord(unit, method) {
                missing.append("\(unit.name).\(method.rawValue)")
            }
        }
        guard missing.isEmpty else {
            throw FolderError.missing("\(missing.count) pass record(s) missing from \(passesURL.path): "
                + missing.prefix(10).joined(separator: ", ") + (missing.count > 10 ? ", …" : "")
                + " (resume the run to finish them)")
        }
        return RecordedPasses(units: units, intactBySite: intactBySite, skippedSites: skippedSites, notes: notes)
    }

    // MARK: - Means

    /// A site's reference means (`passes/means.<site>.json`), tied to the
    /// sample and model they were reduced from, with a digest of the values.
    struct SiteMeans: Codable, Equatable {
        let site: String
        let referencePositionsSHA256: String
        let modelFileSHA256: String
        let values: [Float]
        /// SHA-256 of the values' Float32 bit patterns, little-endian.
        let valuesSHA256: String

        enum CodingKeys: String, CodingKey {
            case site, values
            case referencePositionsSHA256 = "reference_positions_sha256"
            case modelFileSHA256 = "model_file_sha256"
            case valuesSHA256 = "values_sha256"
        }

        init(site: String, referencePositionsSHA256: String, modelFileSHA256: String, values: [Float]) {
            self.site = site
            self.referencePositionsSHA256 = referencePositionsSHA256
            self.modelFileSHA256 = modelFileSHA256
            self.values = values
            valuesSHA256 = Self.digest(values)
        }

        static func digest(_ values: [Float]) -> String {
            var hasher = SHA256()
            for value in values {
                withUnsafeBytes(of: value.bitPattern.littleEndian) { hasher.update(bufferPointer: $0) }
            }
            return AblationRunFolder.hex(hasher.finalize())
        }

        /// Reads `url` and refuses means of another site, sample or model,
        /// or values that do not match their digest.
        static func read(at url: URL, site: String, referencePositionsSHA256: String,
                         modelFileSHA256: String) throws -> SiteMeans {
            let means = try JSONDecoder().decode(SiteMeans.self, from: Data(contentsOf: url))
            guard means.site == site else {
                throw FolderError.mismatch("\(url.path) holds the means of \(means.site), not \(site)")
            }
            guard means.referencePositionsSHA256 == referencePositionsSHA256 else {
                throw FolderError.mismatch("\(url.path) was reduced over another reference sample")
            }
            guard means.modelFileSHA256 == modelFileSHA256 else {
                throw FolderError.mismatch("\(url.path) was reduced on another model file")
            }
            guard digest(means.values) == means.valuesSHA256 else {
                throw FolderError.mismatch("\(url.path): its values do not match their digest")
            }
            return means
        }
    }

    // MARK: - Intact passes

    /// The first difference between two records of the same puzzles, or nil
    /// when they are equal.
    static func firstDifference(_ a: AblationPassRecord, _ b: AblationPassRecord) -> String? {
        guard a.classes == b.classes else { return "value classes \(a.classes) vs \(b.classes)" }
        guard a.solved.count == b.solved.count else { return "rows \(a.solved.count) vs \(b.solved.count)" }
        for i in a.solved.indices {
            if a.solved[i] != b.solved[i] { return "puzzle \(i): solved \(a.solved[i]) vs \(b.solved[i])" }
            if a.rank[i] != b.rank[i] { return "puzzle \(i): rank \(a.rank[i]) vs \(b.rank[i])" }
            if a.nll[i].bitPattern != b.nll[i].bitPattern { return "puzzle \(i): NLL \(a.nll[i]) vs \(b.nll[i])" }
            for c in 0..<a.classes where a.value[i * a.classes + c].bitPattern != b.value[i * b.classes + c].bitPattern {
                return "puzzle \(i): value \(c) \(a.value[i * a.classes + c]) vs \(b.value[i * b.classes + c])"
            }
            // The margin block, where both records carry it (a schema-1
            // record has none to compare).
            if let rivalA = a.rival, let rivalB = b.rival, let marginA = a.margin, let marginB = b.margin,
               let frozenA = a.frozenMargin, let frozenB = b.frozenMargin {
                if rivalA[i] != rivalB[i] { return "puzzle \(i): rival \(rivalA[i]) vs \(rivalB[i])" }
                if marginA[i].bitPattern != marginB[i].bitPattern { return "puzzle \(i): margin \(marginA[i]) vs \(marginB[i])" }
                if frozenA[i].bitPattern != frozenB[i].bitPattern {
                    return "puzzle \(i): frozen margin \(frozenA[i]) vs \(frozenB[i])"
                }
            }
            if let topA = a.topMoves, let topB = b.topMoves,
               topA[i].policyIndices != topB[i].policyIndices
                || topA[i].probabilities.map(\.bitPattern) != topB[i].probabilities.map(\.bitPattern) {
                return "puzzle \(i): top moves differ"
            }
        }
        return nil
    }

    /// A site's intact agreement with production inference
    /// (`passes/intact.<site>.json`).
    static func agreement(site: String, intact: AblationPassRecord, production: AblationPassRecord) -> [String: Any] {
        let solveDifferences = zip(intact.solved, production.solved).filter { $0 != $1 }.count
        let maxNLLDifference = zip(intact.nll, production.nll).map { abs(Double($0) - Double($1)) }.max() ?? 0
        return ["site": site, "solve_differences": solveDifferences, "max_nll_difference": maxNLLDifference,
                "intact_solved": intact.solvedCount, "production_solved": production.solvedCount]
    }

    /// Publishes `data` at `url`, replacing a file left there by an
    /// interrupted pass: a companion written before its record, whose record
    /// never landed (the rerun writes the same pass again).
    static func publishReplacingLeftover(_ data: Data, at url: URL) throws {
        let leftover = try FileSafety.existingItem(at: url)
        if leftover != nil {
            SessionLogger.shared.log("[ABLATION] replacing \(url.path), left by an interrupted pass")
        }
        // Exactly the file inspected, or a new one when there was none: a
        // file that appeared since is refused, never overwritten.
        _ = try FileSafety.publishOrReplace(data, at: url, inspectedIdentity: leftover?.identity)
    }
}
