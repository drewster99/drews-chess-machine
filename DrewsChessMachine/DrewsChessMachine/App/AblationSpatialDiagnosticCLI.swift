import Foundation

/// `--ablation-spatial-diagnostic <spatial map run folder> [--ablation-sites <s1,s2,…>] [--json-out <new file>]`:
/// the file / rank asymmetry diagnostic (`AblationSpatialDiagnostic`) over an
/// R6 spatial map's records. CPU and disk only: it reads the manifest,
/// `puzzles.json`, the puzzle set the manifest records (for each puzzle's
/// position and right moves, checked against the run's fingerprint), the
/// model file the manifest names (identity checked; the site catalog is built
/// as `--ablation-similarity` builds it, never run) and the records of every
/// rank, file and square unit of every channel. Holds the run's `.lock`.
///
/// Sites: the named ones, each of which must hold every one of its 80
/// every-channel cuts; without `--ablation-sites`, every site of the run that
/// does (the others are named). Methods: every method the run holds that the
/// site's units take (the input site is zero only). The text tables go to
/// stdout; `--json-out` writes the whole report to a new file.
///
/// Exit status: 0 done; 215 usage; 216 run folder unusable; 217 model or set
/// unusable; 218 a record unusable or a site incomplete; 219 output unusable.
enum AblationSpatialDiagnosticCLI {
    static let flag = "--ablation-spatial-diagnostic"
    static let jsonOutFlag = "--json-out"

    private enum ExitCode: Int32 {
        case usage = 215
        case folderUnusable = 216
        case inputsUnusable = 217
        case computeFailed = 218
        case outputUnusable = 219
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[SPATIAL-DIAGNOSTIC] " + message + "\n").utf8))
        SessionLogger.shared.log("[SPATIAL-DIAGNOSTIC] " + message)
    }

    /// Every-channel cuts a complete site holds: 8 ranks, 8 files, 64 squares.
    static let cutsPerSite = 80

    /// Never returns when `--ablation-spatial-diagnostic` is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let runURL: URL
        let requestedSites: [String]?
        let jsonURL: URL?
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: flag,
                                                    valueFlags: [flag, AblationIndexCLI.sitesFlag, jsonOutFlag])
            runURL = try arguments.url(flag)
            jsonURL = arguments.optionalURL(jsonOutFlag)
            if let text = arguments.values[AblationIndexCLI.sitesFlag] {
                let sites = text.split(separator: ",", omittingEmptySubsequences: false)
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                guard !sites.contains(where: \.isEmpty), Set(sites).count == sites.count else {
                    throw InsightCLIArguments.UsageError(message: "\(AblationIndexCLI.sitesFlag) holds an empty or repeated site")
                }
                requestedSites = sites
            } else {
                requestedSites = nil
            }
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
        guard opened.stored.intervention == .spatialSelect else {
            fail("error: \(runURL.path) is a \(opened.stored.intervention.rawValue) map; the diagnostic reads a spatial map",
                 code: .folderUnusable)
        }
        let model: OpenedMap.Model
        let probes: [TacticalProbe]
        do {
            model = try opened.loadModel()
            probes = try puzzles(of: opened)
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputsUnusable)
        }

        let reports: [AblationSpatialDiagnostic.SiteReport]
        do {
            reports = try analyze(opened: opened, model: model, probes: probes, requestedSites: requestedSites)
        } catch {
            fail("error: \(error.localizedDescription)", code: .computeFailed)
        }
        print(AblationSpatialDiagnostic.text(reports))
        if let jsonURL {
            let report = AblationSpatialDiagnostic.Report(
                schema: AblationSpatialDiagnostic.schema, runFolder: runURL.path,
                modelID: opened.stored.manifest["model_id"] as? String, build: BuildInfo.buildNumber,
                git: BuildInfo.gitHash, sites: reports)
            do {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
                _ = try FileSafety.writeNewFile(try encoder.encode(report), at: jsonURL)
                say("wrote \(jsonURL.path)")
            } catch {
                fail("error: \(jsonURL.path): \(error.localizedDescription)", code: .outputUnusable)
            }
        }
        withExtendedLifetime(lock) {}
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// The run's puzzles in record order: the set the manifest records, read
    /// and checked against the run's index (fingerprint and count).
    static func puzzles(of opened: OpenedMap) throws -> [TacticalProbe] {
        guard let recordedSet = opened.stored.manifest["set"] as? [String: Any],
              let source = try AblationRunFolder.SetSource.recorded(in: recordedSet) else {
            throw AblationRunFolder.FolderError.manifest("the run recorded no set source (made before it was recorded)")
        }
        let battery = try AblationMapCLI.openBattery(for: try AblationIndexCLI.puzzleSet(recorded: source))
        guard battery.testSet.fingerprintSHA256 == opened.puzzles.setFingerprintSHA256,
              battery.testSet.probes.count == opened.puzzles.puzzles.count else {
            throw AblationRunFolder.FolderError.mismatch("the set file \(battery.label) is not the run's set "
                + "(fingerprint or puzzle count differs)")
        }
        return battery.testSet.probes
    }

    /// The report of every chosen site and method.
    static func analyze(opened: OpenedMap, model: OpenedMap.Model, probes: [TacticalProbe],
                        requestedSites: [String]?) throws -> [AblationSpatialDiagnostic.SiteReport] {
        let recorded = try opened.recordedPasses(model: model)
        // Each site's every-channel cuts, keyed by their squares.
        var cutsBySite: [String: [AblationSpatialCut.Squares: AblationMapCLI.Unit]] = [:]
        var siteOrder: [String] = []
        for unit in recorded.units {
            guard let cut = unit.spatial, cut.channel == nil else { continue }
            let site = unit.site.description
            if cutsBySite[site] == nil { siteOrder.append(site) }
            cutsBySite[site, default: [:]][cut.squares] = unit
        }
        let sites: [String]
        if let requestedSites {
            for site in requestedSites where (cutsBySite[site]?.count ?? 0) != cutsPerSite {
                throw AblationSpatialDiagnostic.DiagnosticError.invalid(
                    "\(site) holds \(cutsBySite[site]?.count ?? 0) of its \(cutsPerSite) every-channel cuts in the run")
            }
            sites = requestedSites
        } else {
            sites = siteOrder.filter { cutsBySite[$0]?.count == cutsPerSite }
            let partial = siteOrder.filter { cutsBySite[$0]?.count != cutsPerSite }
            if !partial.isEmpty { say("note: left out (not every rank, file and square recorded): \(partial.joined(separator: ", "))") }
        }
        guard !sites.isEmpty else {
            throw AblationSpatialDiagnostic.DiagnosticError.invalid("the run holds no site with all \(cutsPerSite) every-channel cuts")
        }
        let puzzles = probes.map(AblationSpatialDiagnostic.PuzzleSquares.init(probe:))
        let passesURL = opened.folder.appendingPathComponent("passes")
        let rows = probes.count
        let classes = model.file.architecture.valueHeadClasses
        var reports: [AblationSpatialDiagnostic.SiteReport] = []
        for site in sites {
            guard let cuts = cutsBySite[site], let siteID = cuts.values.first?.site,
                  let intact = recorded.intactBySite[siteID] else {
                throw AblationSpatialDiagnostic.DiagnosticError.invalid("\(site): no intact pass")
            }
            for method in opened.stored.methods {
                guard cuts.values.allSatisfy({ $0.methods(opened.stored.methods).contains(method) }) else {
                    say("note: \(site) takes no \(method.rawValue) ablation; left out")
                    continue
                }
                var passes: [AblationSpatialCut.Squares: [UInt8]] = [:]
                for (squares, unit) in cuts {
                    passes[squares] = try AblationPassRecord.read(
                        at: AblationRunFolder.recordURL(passesURL, unit: unit.name, method: method), rows: rows,
                        classes: classes).solved
                }
                reports.append(try AblationSpatialDiagnostic.analyze(site: site, method: method.rawValue, intact: intact.solved,
                                                                     passes: passes, puzzles: puzzles))
                say("\(site) \(method.rawValue): \(cuts.count) cuts read")
            }
        }
        return reports
    }
}
