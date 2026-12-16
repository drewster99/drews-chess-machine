import CryptoKit
import Foundation

/// One dose of B3's dose-response (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// B3, through F4a's affine kind): a unit becomes `g·x + β·μ`, μ its
/// reference mean at each square (per hidden unit on a hidden site), every
/// other unit untouched. The plan's two equations are both this form:
/// - toward the mean, `g·x + (1 − g)·μ`: β = 1 − g (g = 0 is mean ablation,
///   g = 1 intact);
/// - remove the offset, `x − h·μ`: g = 1, β = −h (h = 1 keeps only the
///   variation x − μ).
/// g = 0, β = 0 is zero ablation.
struct AblationAffineSetting: Codable, Equatable, Hashable, Sendable {
    /// g, the unit's gain.
    let gain: Float
    /// β, the offset's multiple of the unit's reference mean.
    let meanCoefficient: Float

    enum CodingKeys: String, CodingKey {
        case gain = "g"
        case meanCoefficient = "b"
    }

    /// The arm label (`g0.25_b0.75`, `g1_b-0.5`), a file-name component.
    /// Unique per setting only for settings whose label reads back as the
    /// same values (`requireExactLabel`), which every command checks.
    var label: String { "g\(Self.format(gain))_b\(Self.format(meanCoefficient))" }

    private static func format(_ value: Float) -> String { String(format: "%g", Double(value)) }

    /// Refuses a setting whose label does not read back as its exact values
    /// (`%g` keeps six significant digits: 1.000001 and 1.000002 would share
    /// `g1` and so one record).
    func requireExactLabel() throws {
        for value in [gain, meanCoefficient] where Float(Self.format(value)) != value {
            throw AblationError.passFailed("setting value \(value) does not survive its label (\(label)); use at most six "
                + "significant digits")
        }
    }

    /// The affine feed for `unit` at `site` (an affine network's site):
    /// gain g and offset β·μ on the unit's members, gain 1 and offset 0 on
    /// every other unit. `means` is the site's reference means
    /// (`fillElementCount` values); needed unless β = 0.
    func feed(for unit: AblationMapCLI.Unit, site: AblationSite, means: [Float]?) throws -> ChessNetwork.AblationSiteFeed {
        guard site.intervention == .affine else {
            throw AblationError.passFailed("site \(site.id) is a \(site.intervention.rawValue) site, not an affine one")
        }
        guard unit.site == site.id else { throw AblationError.passFailed("\(unit.name) is not a unit of \(site.id)") }
        guard gain.isFinite, meanCoefficient.isFinite else { throw AblationError.passFailed("a non-finite setting \(label)") }
        let members: [Int]
        if let index = unit.index {
            members = [index]
        } else if let group = unit.members {
            members = Array(group)
        } else {
            members = Array(0..<site.unitCount)
        }
        var gains = [Float](repeating: 1, count: site.keepElementCount)
        var offsets = [Float](repeating: 0, count: site.fillElementCount)
        let perUnit = site.fillElementCount / site.unitCount
        if meanCoefficient != 0 {
            guard let means else { throw AblationError.passFailed("\(label) needs the reference means of \(site.id)") }
            guard means.count == site.fillElementCount else {
                throw AblationError.passFailed("site \(site.id)'s means hold \(means.count) values, not \(site.fillElementCount)")
            }
            for member in members {
                for k in 0..<perUnit { offsets[member * perUnit + k] = meanCoefficient * means[member * perUnit + k] }
            }
        }
        for member in members { gains[member] = gain }
        return ChessNetwork.AblationSiteFeed(gain: gains, offset: offsets)
    }
}

/// `--ablation-affine <model file> --ablation-affine-settings <settings.json>
/// --ablation-out <folder> --ablation-reference-corpus <id or folder>
/// [--ablation-reference-positions <n>] [--ablation-set large|wide|200 |
/// --probe-set-file <set.json>] [--resume]`: B3's dose-response on the
/// puzzles. The settings file names the units and the settings:
/// `{"units": ["block1.branch.ch011", …], "settings": [{"g": 0.25, "b": 0.75}, …]}`
/// (b is β, the multiple of the unit's reference mean). Each unit's site gets
/// one affine network (`AblationInterventionRun`, kind `affine`) with its
/// own intact pass against production and its reference means; each unit ×
/// setting is one arm (`affine/<site>/<unit>.<label>.bin`). `summary.jsonl`
/// lists every arm's solve and loss changes against its network's intact
/// pass. The same means drive `--eval-corpus --eval-affine` on ordinary
/// positions (`--eval-affine-means <this folder>`).
///
/// Exit status: 0 done; 230 usage; 231 settings unusable; 232 model or set
/// unusable; 233 output folder unusable; 234 a pass failed; 235 a network
/// skipped (intact outside tolerance).
enum AblationAffineCLI {
    static let flag = "--ablation-affine"
    static let settingsFlag = "--ablation-affine-settings"

    private enum ExitCode: Int32 {
        case usage = 230
        case settingsUnusable = 231
        case inputUnusable = 232
        case outputUnusable = 233
        case passFailed = 234
        case networkSkipped = 235
    }

    /// The settings file.
    struct Settings: Codable, Equatable, Sendable {
        let units: [String]
        let settings: [AblationAffineSetting]
    }

    /// What identifies a `summary.jsonl` line as this command's (a resume
    /// replaces only its own summary).
    struct SummaryLine: Decodable {
        let unit: String
        let label: String
        let g: Double
        let b: Double
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[AFFINE] " + message + "\n").utf8))
        SessionLogger.shared.log("[AFFINE] " + message)
    }

    /// The puzzle set `--ablation-set` / `--probe-set-file` names (large by
    /// default, as the map's).
    static func puzzleSet(_ arguments: InsightCLIArguments) throws -> AblationMapCLI.PuzzleSet {
        switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
        case (nil, nil): return .large
        case (_?, _?):
            throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
        case (nil, let path?): return .file(path)
        case (let name?, nil): return try AblationIndexCLI.bundledOrLarge(name)
        }
    }

    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let modelURL: URL
        let settingsURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let referenceCorpus: String
        let referencePositions: Int
        let resume: Bool
        let chunkPositions: Int
        do {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, settingsFlag, AblationMapCLI.outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag,
                             AblationMapCLI.referenceCorpusFlag, AblationMapCLI.referencePositionsFlag,
                             AblationInterventionRun.chunkFlag],
                switchFlags: [AblationMapCLI.resumeFlag])
            modelURL = try arguments.url(flag)
            settingsURL = try arguments.url(settingsFlag)
            outURL = try arguments.url(AblationMapCLI.outFlag)
            set = try puzzleSet(arguments)
            referenceCorpus = try arguments.required(AblationMapCLI.referenceCorpusFlag)
            referencePositions = try arguments.positiveInt(AblationMapCLI.referencePositionsFlag,
                                                           defaultValue: AblationMapCLI.defaultReferencePositions)
            resume = arguments.switches.contains(AblationMapCLI.resumeFlag)
            chunkPositions = try arguments.chunkPositions(AblationInterventionRun.chunkFlag,
                                                       defaultValue: ProbeModelCLI.forwardChunkPositions)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let settingsData: Data
        let settings: Settings
        do {
            settingsData = try Data(contentsOf: settingsURL)
            settings = try JSONDecoder().decode(Settings.self, from: settingsData)
            guard !settings.units.isEmpty, !settings.settings.isEmpty,
                  Set(settings.units).count == settings.units.count,
                  Set(settings.settings.map(\.label)).count == settings.settings.count else {
                throw AblationError.passFailed("the settings name no unit or setting, or one twice")
            }
            for setting in settings.settings { try setting.requireExactLabel() }
        } catch {
            fail("error: \(settingsURL.path): \(error.localizedDescription)", code: .settingsUnusable)
        }
        let made: (inputs: AblationInterventionRun.Inputs, battery: ProbeModelCLI.ProbeBattery, reference: [String: Any]?)
        let unitsByName: [String: AblationMapCLI.Unit]
        do {
            made = try AblationInterventionRun.makeInputs(modelURL: modelURL, set: set, referenceCorpus: referenceCorpus,
                                                          referencePositions: referencePositions,
                                                          chunkPositions: chunkPositions)
            unitsByName = try AblationInterventionRun.unitsByName(made.inputs.file.architecture)
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        let inputs = made.inputs
        let units: [AblationMapCLI.Unit]
        do {
            units = try settings.units.map { name in
                guard let unit = unitsByName[name] else { throw AblationError.passFailed("no unit \(name) in this model") }
                if let refusal = unit.site.interventionRefusal(.affine) { throw AblationError.passFailed("\(name): \(refusal)") }
                return unit
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .settingsUnusable)
        }
        let manifest: [String: Any] = [
            AblationInterventionRun.kindKey: AblationInterventionRun.Kind.affine.rawValue,
            "model_path": modelURL.path, "model_file_sha256": inputs.modelFileSHA256,
            "settings_sha256": AblationRunFolder.hex(SHA256.hash(data: settingsData)),
            "set": ["id": made.battery.label, "fingerprint_sha256": made.battery.testSet.fingerprintSHA256,
                    "puzzles": inputs.probes.count],
            "reference_sample": AblationMapCLI.json(made.reference),
            "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "record_schema": Int(AblationPassRecord.schema),
            "chunk_positions": chunkPositions,
            "settings": ["units": settings.units, "settings": settings.settings.map { ["g": $0.gain, "b": $0.meanCoefficient] }],
        ]
        let lock: FileHandle
        do {
            lock = try AblationInterventionRun.openFolder(
                outURL, resume: resume, manifest: manifest,
                identityKeys: ["model_file_sha256", "settings_sha256", "set", "reference_sample", "build", "chunk_positions"])
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        var lines: [[String: Any]] = []
        var skipped: [String] = []
        var sites: [AblationSiteID] = []
        for unit in units where !sites.contains(unit.site) { sites.append(unit.site) }
        for site in sites {
            let siteSet = AblationSiteSet([site])
            let network: AblationInterventionRun.Network
            do {
                network = try AblationInterventionRun.openNetwork(run: outURL, kind: .affine, siteSet: siteSet,
                                                                   intervention: .affine, inputs: inputs, needsMeans: true)
            } catch {
                fail("error: \(site): \(error.localizedDescription)", code: .passFailed)
            }
            guard network.intactWithinTolerance else {
                say("SKIPPED \(site): its intact pass differs from production on \(network.solveDifferences) puzzles")
                skipped.append(site.description)
                continue
            }
            say("\(site): intact = production (\(network.solveDifferences) puzzles differ)")
            for unit in units where unit.site == site {
                for setting in settings.settings {
                    do {
                        let feed = try setting.feed(for: unit, site: try network.site(site), means: network.means[site])
                        let result = try AblationInterventionRun.runArm(
                            network, arm: unit.name, label: setting.label, feeds: [site: feed],
                            companion: ["unit": unit.name, "g": Double(setting.gain), "b": Double(setting.meanCoefficient)],
                            inputs: inputs)
                        let line = summaryLine(unit: unit.name, setting: setting, record: result.record, intact: network.intact)
                        lines.append(line)
                        if result.ran {
                            say("\(unit.name) \(setting.label): solved \(result.record.solvedCount) "
                                + "(\(result.record.solvedCount - network.intact.solvedCount >= 0 ? "+" : "")"
                                + "\(result.record.solvedCount - network.intact.solvedCount))")
                        }
                    } catch {
                        fail("error: \(unit.name) \(setting.label): \(error.localizedDescription)", code: .passFailed)
                    }
                }
            }
        }
        do {
            var data = Data()
            for line in lines {
                data.append(try JSONSerialization.data(withJSONObject: line, options: [.sortedKeys]))
                data.append(0x0A)
            }
            try AblationInterventionRun.publishProduct(data, at: outURL.appendingPathComponent("summary.jsonl")) {
                AblationInterventionRun.isJSONLines($0, of: SummaryLine.self)
            }
        } catch {
            fail("error: summary.jsonl: \(error.localizedDescription)", code: .outputUnusable)
        }
        withExtendedLifetime(lock) {}
        guard skipped.isEmpty else {
            fail("done with \(skipped.count) site(s) skipped (intact outside tolerance): \(skipped.joined(separator: ", "))",
                 code: .networkSkipped)
        }
        say("done: \(outURL.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// One arm's summary against its network's intact pass: solve changes,
    /// mean NLL change of the right move, and mean value change (v = p_win −
    /// p_loss).
    static func summaryLine(unit: String, setting: AblationAffineSetting, record: AblationPassRecord,
                            intact: AblationPassRecord) -> [String: Any] {
        let rows = record.solved.count
        var lost = 0, gained = 0
        var nll = 0.0, value = 0.0
        for i in 0..<rows {
            if intact.solved[i] != 0 && record.solved[i] == 0 { lost += 1 }
            if intact.solved[i] == 0 && record.solved[i] != 0 { gained += 1 }
            nll += Double(record.nll[i]) - Double(intact.nll[i])
            let v = Double(record.value[i * 3]) - Double(record.value[i * 3 + 2])
            let v0 = Double(intact.value[i * 3]) - Double(intact.value[i * 3 + 2])
            value += v - v0
        }
        return [
            "unit": unit, "label": setting.label, "g": Double(setting.gain), "b": Double(setting.meanCoefficient),
            "puzzles": rows, "solved": record.solvedCount, "intact_solved": intact.solvedCount, "lost": lost, "gained": gained,
            "solve_rate_change": rows > 0 ? Double(record.solvedCount - intact.solvedCount) / Double(rows) : 0,
            "mean_nll_change": rows > 0 ? nll / Double(rows) : 0, "mean_value_change": rows > 0 ? value / Double(rows) : 0,
        ]
    }
}
