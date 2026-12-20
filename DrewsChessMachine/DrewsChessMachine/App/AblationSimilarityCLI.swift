import CryptoKit
import Foundation

/// `--ablation-similarity <run folder> [--ablation-method zero|mean|both]
/// [--ablation-puzzle-subset all|selection]`: R2's similarity of an ablation
/// map's units (`AblationSimilarity`), written into the run folder as
/// `similarity/<method>.bin` (or `<method>.selection.bin`, A10's selection
/// half). CPU and disk only. Reads `puzzles.json` (the run's index, checked
/// against the manifest's set fingerprint), the model file the manifest names
/// (identity checked; the architecture lists the units), and every record of
/// the run's selection for the method (`AblationRunFolder.recordedPasses`).
/// Holds the run's `.lock`. An existing similarity file is replaced only
/// when it is a similarity file (read and checked first).
///
/// Exit status: 0 done; 210 usage; 211 run folder unusable; 212 model
/// unusable; 213 a record unusable or the computation failed; 214 output
/// unusable.
enum AblationSimilarityCLI {
    static let flag = "--ablation-similarity"
    static let subsetFlag = "--ablation-puzzle-subset"

    private enum ExitCode: Int32 {
        case usage = 210
        case folderUnusable = 211
        case modelUnusable = 212
        case computeFailed = 213
        case outputUnusable = 214
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[SIMILARITY] " + message + "\n").utf8))
        SessionLogger.shared.log("[SIMILARITY] " + message)
    }

    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let runURL: URL
        let methods: [AblationMapCLI.Method]
        let subset: AblationSimilarity.PuzzleSubset
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: flag,
                                                    valueFlags: [flag, AblationMapCLI.methodFlag, subsetFlag])
            runURL = try arguments.url(flag)
            switch arguments.values[AblationMapCLI.methodFlag] ?? "both" {
            case "zero": methods = [.zero]
            case "mean": methods = [.mean]
            case "both": methods = [.zero, .mean]
            case let other: throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.methodFlag) zero|mean|both, not '\(other)'")
            }
            let rawSubset = arguments.values[subsetFlag] ?? AblationSimilarity.PuzzleSubset.all.rawValue
            guard let parsed = AblationSimilarity.PuzzleSubset(rawValue: rawSubset) else {
                throw InsightCLIArguments.UsageError(message: "\(subsetFlag) all|selection, not '\(rawSubset)'")
            }
            subset = parsed
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let lock: FileHandle
        let opened: OpenedMap
        do {
            lock = try AblationRunFolder.lockExistingRun(runURL)
            opened = try OpenedMap.open(runURL)
        } catch {
            fail("error: \(runURL.path): \(error.localizedDescription)", code: .folderUnusable)
        }
        let model: OpenedMap.Model
        do {
            model = try opened.loadModel()
        } catch {
            fail("error: the run's model: \(error.localizedDescription)", code: .modelUnusable)
        }
        let puzzleRows = subset == .all
            ? Array(opened.puzzles.puzzles.indices)
            : AblationPuzzleHalf.rows(of: .selection, in: opened.puzzles.puzzles)
        for method in methods {
            let start = Date()
            do {
                let header: AblationSimilarity.Header
                let matrices: AblationSimilarity.Matrices
                (header, matrices) = try compute(opened: opened, model: model, method: method, subset: subset,
                                                 puzzleRows: puzzleRows)
                let url = AblationSimilarity.fileURL(runFolder: runURL, method: method, subset: subset)
                let data = try AblationSimilarity.encode(header: header, matrices: matrices)
                do {
                    try publish(data, at: url)
                } catch {
                    fail("error: \(url.path): \(error.localizedDescription)", code: .outputUnusable)
                }
                let defined = header.units.filter(\.defined).count
                say("\(method.rawValue) (\(subset.rawValue), \(puzzleRows.count) puzzles): \(header.units.count) units, "
                    + "\(defined) defined, first component share "
                    + header.components.map {
                        "\($0.space.rawValue) \(String(format: "%.3f", $0.share))"
                            + ($0.converged ? "" : " (NOT converged after \($0.iterations) iterations)")
                    }.joined(separator: ", ")
                    + String(format: "; %.1f s; ", Date().timeIntervalSince(start)) + "\(url.path) (\(data.count) bytes)")
            } catch {
                fail("error: \(method.rawValue): \(error.localizedDescription)", code: .computeFailed)
            }
        }
        withExtendedLifetime(lock) {}
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// Publishes `data` at `url` (folder created when missing); an existing
    /// file is replaced only when it reads as a similarity file. An existing
    /// `similarity` that is not a folder (a symbolic link into another run's
    /// folder) is refused: the run's lock covers this run only.
    static func publish(_ data: Data, at url: URL) throws {
        let folder = url.deletingLastPathComponent()
        if let existing = try FileSafety.existingItem(at: folder) {
            guard existing.kind == .directory else {
                throw AblationRunFolder.FolderError.mismatch("\(folder.path) is a \(existing.kind), not a folder")
            }
        } else {
            _ = try FileSafety.createNewDirectory(at: folder)
        }
        let existing = try FileSafety.existingItem(at: url)
        if existing != nil { _ = try AblationSimilarity.read(at: url) }
        try FileSafety.publishOrReplace(data, at: url, inspectedIdentity: existing?.identity)
    }

    /// The similarity of every recorded unit of `method` on `puzzleRows`.
    static func compute(opened: OpenedMap, model: OpenedMap.Model, method: AblationMapCLI.Method,
                        subset: AblationSimilarity.PuzzleSubset, puzzleRows: [Int])
        throws -> (AblationSimilarity.Header, AblationSimilarity.Matrices) {
        let recorded = try opened.recordedPasses(model: model)
        let units = AblationSimilarity.writerUnits(of: recorded, runMethods: opened.stored.methods, method: method)
        guard !units.isEmpty else { throw AblationSimilarity.SimilarityError.invalid("no unit holds a \(method.rawValue) record") }
        let passesURL = opened.folder.appendingPathComponent("passes")
        let rows = opened.puzzles.puzzles.count
        let intact = recorded.intactBySite
        let inputs = units.map {
            AblationSimilarity.UnitInput(name: $0.name, site: $0.site, space: AblationSimilarity.space(of: $0.site))
        }
        let matrices = try AblationSimilarity.compute(
            units: inputs, length: puzzleRows.count, scratchFolder: FileManager.default.temporaryDirectory) { i in
            // Each record's bytes are released as soon as its vector is made
            // (worker threads would otherwise hold them until their pools drain).
            try autoreleasepool {
                let unit = units[i]
                guard let baseline = intact[unit.site] else {
                    throw AblationSimilarity.SimilarityError.invalid("no intact pass for \(unit.site)")
                }
                let record = try AblationPassRecord.read(at: AblationRunFolder.recordURL(passesURL, unit: unit.name, method: method),
                                                         rows: rows, classes: model.file.architecture.valueHeadClasses)
                return try AblationSimilarity.effect(record: record, intact: baseline, space: inputs[i].space, puzzles: puzzleRows)
            }
        }
        // Records read, with their trailers (pass records, then each site's
        // intact record): the list the freshness rule compares a file with
        // (`AblationSimilarity.writerRecordFiles`).
        let records = try AblationSimilarity.writerRecordFiles(
            units: units, method: method, intactLayout: opened.stored.intactLayout, passesURL: passesURL
        ).map { file in
            AblationSimilarity.Header.Record(
                file: file, sha256: try AblationRunIndex.trailer(ofRecordAt: passesURL.appendingPathComponent(file)))
        }
        var sites: [AblationSiteID] = []
        for unit in units where !sites.contains(unit.site) { sites.append(unit.site) }
        let n = units.count
        var baselines: [AblationSimilarity.Header.Baseline] = []
        for space in AblationSimilarity.Space.allCases {
            let members = (0..<n).filter { inputs[$0].space == space && matrices.defined[$0] }
            guard members.count >= 2 else { continue }
            let residualMembers = members.filter { matrices.residualDefined[$0] }
            baselines.append(.init(
                space: space,
                raw: AblationSimilarity.baseline(matrices.raw, n: n, members: members, pairs: AblationSimilarity.baselinePairs,
                                                 seed: AblationSimilarity.baselineSeed),
                residual: AblationSimilarity.baseline(matrices.residual, n: n, members: residualMembers,
                                                      pairs: AblationSimilarity.baselinePairs,
                                                      seed: AblationSimilarity.baselineSeed)))
        }
        var clusters: [AblationSimilarity.Header.Cluster] = []
        for site in sites {
            let members = (0..<n).filter { units[$0].site == site && units[$0].index != nil }
            guard members.count >= 2 else { continue }
            let order = AblationSimilarity.averageLinkageOrder(matrices.residual, n: n, members: members)
            clusters.append(.init(site: site.description, order: order.map { units[$0].name }))
        }
        let header = AblationSimilarity.Header(
            schema: AblationSimilarity.schema, method: method.rawValue, subset: subset, puzzles: puzzleRows.count,
            puzzleRowsSHA256: AblationSimilarity.rowsDigest(puzzleRows),
            setFingerprintSHA256: opened.puzzles.setFingerprintSHA256,
            modelFileSHA256: model.identity.fileSHA256, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
            units: units.enumerated().map { i, unit in
                .init(name: unit.name, site: unit.site.description, space: inputs[i].space, defined: matrices.defined[i],
                      residualDefined: matrices.residualDefined[i], index: unit.index, lost: matrices.lost[i],
                      gained: matrices.gained[i])
            },
            sites: sites.map {
                .init(site: $0.description,
                      coordinateGroup: AblationSiteDataflow.residualCoordinateGroup(of: $0, architecture: model.file.architecture))
            },
            components: AblationSimilarity.Space.allCases.compactMap { space in
                matrices.components[space].map {
                    .init(space: space, eigenvalue: $0.eigenvalue, share: $0.share, iterations: $0.iterations,
                          converged: $0.converged)
                }
            },
            baselines: baselines, clusters: clusters, records: records)
        return (header, matrices)
    }
}

/// An ablation map's run folder opened for an analysis that reads it and adds
/// a product (similarity, pair choice): manifest, `puzzles.json` checked
/// against the manifest's set, and the model the manifest names.
struct OpenedMap {
    let folder: URL
    let stored: AblationRunFolder.StoredRun
    let puzzles: AblationRunFolder.PuzzleIndex

    struct Model {
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity
        let units: [AblationMapCLI.Unit]
    }

    static func open(_ folder: URL) throws -> OpenedMap {
        let stored = try AblationRunFolder.readStoredRun(folder)
        let puzzles = try AblationRunFolder.PuzzleIndex.read(at: AblationRunFolder.puzzlesURL(folder))
        guard let set = stored.manifest["set"] as? [String: Any],
              set["fingerprint_sha256"] as? String == puzzles.setFingerprintSHA256,
              set["puzzles"] as? Int == puzzles.puzzles.count else {
            throw AblationRunFolder.FolderError.mismatch("puzzles.json is not the index of the run's set (run --ablation-index)")
        }
        return OpenedMap(folder: folder, stored: stored, puzzles: puzzles)
    }

    func loadModel() throws -> Model {
        guard let path = stored.manifest["model_path"] as? String else {
            throw AblationRunFolder.FolderError.manifest("no model_path")
        }
        let (file, identity) = try AblationRunFolder.loadModel(at: URL(fileURLWithPath: path))
        try stored.requireSameModel(identity)
        let catalog = try ChessNetwork(arch: file.architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: true)
        return Model(file: file, identity: identity, units: AblationMapCLI.everyUnit(of: catalog.ablationSites))
    }

    func recordedPasses(model: Model) throws -> AblationRunFolder.RecordedPasses {
        try AblationRunFolder.recordedPasses(of: stored, all: model.units, passesURL: folder.appendingPathComponent("passes"),
                                             rows: puzzles.puzzles.count, classes: model.file.architecture.valueHeadClasses)
    }

    /// The record files `--ablation-similarity` would read for `method` on
    /// this run now (`AblationSimilarity.writerRecordFiles`): what a
    /// similarity file's header must list to be current.
    func writerRecordFiles(model: Model, method: AblationMapCLI.Method) throws -> [String] {
        let units = AblationSimilarity.writerUnits(of: try recordedPasses(model: model), runMethods: stored.methods,
                                                   method: method)
        return AblationSimilarity.writerRecordFiles(units: units, method: method, intactLayout: stored.intactLayout,
                                                    passesURL: folder.appendingPathComponent("passes"))
    }
}
