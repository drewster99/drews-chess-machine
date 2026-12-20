import Foundation

/// `--activation-check-agreements <statistics folder> --activation-check-out <new file>
/// [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--activation-check-branch-copy]`:
/// re-measures a stored statistics folder's readback agreements against
/// production at the folder's own chunk, without recomputing any statistic,
/// and writes a report comparing them with the stored ones
/// (`documentation/plans-active/insight-plan-notes.md`, phase 6 decision 7;
/// insight completion C2 item 14 and C3 item 16b).
///
/// Why: phase 5's products compared each readback network (at the statistics'
/// chunk, 512) with production run at 8,192; phase 6 made every agreement run
/// production at the readback chunk (bf16 results can depend on the batch's
/// shape) but did not re-run phase 5's. Re-running `--activation-stats` would
/// recompute 782,000 positions of statistics to get 26 numbers; the
/// agreement depends only on the model, the sites, the set and the chunk,
/// all recorded in the folder's manifest. The readback networks and their
/// agreement are the writers' own (`ActivationReadbackNetworks.agreements`),
/// so the re-check is the check a writer would make today.
///
/// Every site is re-checked with the reading its stored agreement records
/// (`branch_readback`, absent = the tensor itself). With
/// `--activation-check-branch-copy`, every `block<i>.branch` site is also
/// measured with the other reading (`AblationBranchReadback`: the tensor
/// itself, which stops production's fusion, vs a materialized copy, which
/// does not), and the two readings' site values are compared on the set's
/// boards — the readback allowance measured both ways.
///
/// Read-only for the folder and the models, which must still be the files
/// the manifest names (SHA-256). Refuses nothing because of what it measures:
/// a changed or failed agreement is reported, not an error.
///
/// Exit status: 0 report written; 195 usage; 196 folder, model or set
/// unusable; 197 output unusable; 198 a pass failed.
enum ActivationAgreementCheckCLI {
    static let flag = "--activation-check-agreements"
    static let outFlag = "--activation-check-out"
    static let branchCopyFlag = "--activation-check-branch-copy"

    private enum ExitCode: Int32 {
        case usage = 195
        case inputUnusable = 196
        case outputUnusable = 197
        case passFailed = 198
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[AGREEMENT-CHECK] " + message + "\n").utf8))
        SessionLogger.shared.log("[AGREEMENT-CHECK] " + message)
    }

    struct Options: Equatable {
        let folderURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let measuresBranchCopy: Bool

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag],
                switchFlags: [branchCopyFlag])
            let set: AblationMapCLI.PuzzleSet
            switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
            case (nil, nil): set = .large
            case (let name?, nil): set = try AblationIndexCLI.bundledOrLarge(name)
            case (nil, let path?): set = .file(path)
            case (.some, .some):
                throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
            }
            return Options(folderURL: try arguments.url(flag), outURL: try arguments.url(outFlag), set: set,
                           measuresBranchCopy: arguments.switches.contains(branchCopyFlag))
        }
    }

    /// Never returns when `--activation-check-agreements` is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let options: Options
        do {
            options = try Options.parse(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        guard !FileManager.default.fileExists(atPath: options.outURL.path) else {
            fail("error: \(outFlag) \(options.outURL.path) exists; refusing to overwrite", code: .outputUnusable)
        }
        let started = Date()
        let stored: ActivationStatsFile.Stored
        let battery: ProbeModelCLI.ProbeBattery
        do {
            stored = try ActivationStatsFile.read(folder: options.folderURL)
            battery = try AblationMapCLI.openBattery(for: options.set)
            try ActivationAgreementCheck.requireSameSet(stored.manifest.agreements, label: battery.label,
                                                        fingerprintSHA256: battery.testSet.fingerprintSHA256,
                                                        puzzles: battery.testSet.probes.count)
            try ActivationAgreementCheck.requireSameChunk(stored.manifest.agreements, manifestChunk: stored.manifest.chunkPositions)
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        let manifest = stored.manifest
        let chunk = manifest.chunkPositions
        var checks: [ActivationAgreementCheck.SiteCheck] = []
        for model in manifest.models {
            let file: ModelCheckpointFile
            do {
                let (loaded, identity) = try AblationRunFolder.loadModel(at: URL(fileURLWithPath: model.path))
                guard identity.fileSHA256 == model.fileSHA256 else {
                    throw AblationRunFolder.FolderError.mismatch("\(model.path) is no longer the file the statistics were "
                        + "made from (SHA-256 \(identity.fileSHA256), recorded \(model.fileSHA256))")
                }
                file = loaded
            } catch {
                fail("error: model \(model.role): \(error.localizedDescription)", code: .inputUnusable)
            }
            let siteRefs = manifest.sites.filter { $0.role == model.role }
            // `validateAgreements` (run by `read`) pairs each site with its
            // own agreement in the site list's order.
            let storedBySite = zip(manifest.sites, manifest.agreements).filter { $0.0.role == model.role }.map { $0.1 }
            do {
                checks += try check(file: file, role: model.role, sites: siteRefs.map(\.site), stored: storedBySite,
                                    battery: battery, chunk: chunk, measuresBranchCopy: options.measuresBranchCopy)
            } catch {
                fail("error: model \(model.role): \(error.localizedDescription)", code: .passFailed)
            }
        }
        writeReport(checks: checks, manifest: manifest, battery: battery, options: options, started: started)
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// Writes the report and logs its one-line verdict; exits on a failed
    /// write. Split from `handleIfRequested` to keep each body under the
    /// build's type-check time limit.
    private static func writeReport(checks: [ActivationAgreementCheck.SiteCheck], manifest: ActivationStatsFile.Manifest,
                                    battery: ProbeModelCLI.ProbeBattery, options: Options, started: Date) {
        let chunk = manifest.chunkPositions
        let report = ActivationAgreementCheck.Report(
            schema: ActivationAgreementCheck.Report.currentSchema, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
            folder: options.folderURL.path, statisticsKind: manifest.kind, statisticsBuild: manifest.build,
            chunkPositions: chunk, set: battery.label, setFingerprintSHA256: battery.testSet.fingerprintSHA256,
            puzzles: battery.testSet.probes.count, sites: checks, seconds: Date().timeIntervalSince(started))
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
            _ = try FileSafety.writeNewFile(try encoder.encode(report), at: options.outURL)
        } catch {
            fail("error: \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let changed = checks.filter { $0.solveDifferencesChange != 0 }.map { "\($0.role):\($0.site)" }
        say(String(format: "%d site(s) re-checked at chunk %d in %.0f s; %d changed solve differences%@: %@",
                   checks.count, chunk, report.seconds, changed.count,
                   changed.isEmpty ? "" : " (" + changed.joined(separator: ", ") + ")", options.outURL.path))
    }

    /// One model's sites re-checked (and, with `measuresBranchCopy`, its
    /// branch sites measured with the other reading), in `sites` order.
    private static func check(file: ModelCheckpointFile, role: String, sites: [String],
                              stored: [ActivationStatsRun.Agreement], battery: ProbeModelCLI.ProbeBattery, chunk: Int,
                              measuresBranchCopy: Bool) throws -> [ActivationAgreementCheck.SiteCheck] {
        let probes = battery.testSet.probes
        let encoding = file.architecture.inputEncoding
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
        // Production once, at the readback chunk, for every reading.
        let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards,
                                                             classes: file.architecture.valueHeadClasses, chunk: chunk)
        say("\(role): production at chunk \(chunk) on \(probes.count) puzzles")

        /// Each site's agreement and networks under `reading`, for `names`.
        func measure(_ names: [String], reading: AblationBranchReadback)
            throws -> (networks: ActivationReadbackNetworks, agreements: [String: ActivationStatsRun.Agreement]) {
            let networks = try ActivationReadbackNetworks(file: file, sites: names,
                                                          label: "ActivationAgreementCheck.\(role).\(reading.rawValue)",
                                                          branchReadback: reading)
            let agreements = try networks.agreements(battery: battery, production: production, chunk: chunk,
                                                     allowingDifferenceAt: []) { agreement in
                say(String(format: "%@ %@ (%@): %d of %d puzzles change solved against production, max |ΔNLL| %.3g",
                           role, agreement.sites.joined(separator: ","), reading.rawValue, agreement.solveDifferences,
                           agreement.puzzles, agreement.maxNLLDifference))
            }
            var bySite: [String: ActivationStatsRun.Agreement] = [:]
            for agreement in agreements {
                for site in agreement.sites { bySite[site] = agreement }
            }
            return (networks, bySite)
        }

        // The stored readings, each measured as stored.
        var rechecked: [String: ActivationStatsRun.Agreement] = [:]
        var networksByReading: [AblationBranchReadback: ActivationReadbackNetworks] = [:]
        for reading in AblationBranchReadback.allCases {
            let names = zip(sites, stored).filter { ActivationAgreementCheck.reading(of: $0.1) == reading }.map { $0.0 }
            guard !names.isEmpty else { continue }
            let measured = try measure(names, reading: reading)
            networksByReading[reading] = measured.networks
            rechecked.merge(measured.agreements) { _, new in new }
        }

        // The other reading of every branch site, and the two readings' values.
        var otherReadings: [String: ActivationStatsRun.Agreement] = [:]
        var comparisons: [String: ActivationAgreementCheck.ValueComparison] = [:]
        if measuresBranchCopy {
            for reading in AblationBranchReadback.allCases {
                guard let storedNetworks = networksByReading[reading] else { continue }
                let branchIDs = storedNetworks.sites.map(\.id).filter(ActivationAgreementCheck.isBranch)
                guard !branchIDs.isEmpty else { continue }
                let other = ActivationAgreementCheck.otherReading(than: reading)
                let measured = try measure(branchIDs.map(\.description), reading: other)
                otherReadings.merge(measured.agreements) { _, new in new }
                for id in branchIDs {
                    var comparison = ActivationAgreementCheck.ValueComparison()
                    var start = 0
                    while start < boards.count {
                        let end = min(start + chunk, boards.count)
                        let planes = AblationMapCLI.concatenated(boards[start..<end])
                        let count = end - start
                        try autoreleasepool {
                            try comparison.add(storedNetworks.read(site: id, boards: planes, count: count),
                                               measured.networks.read(site: id, boards: planes, count: count))
                        }
                        start = end
                    }
                    comparisons[id.description] = comparison
                    say(String(format: "%@ %@: %d of %d values differ between the readings, max |Δ| %.3g", role,
                               id.description, comparison.differingElements, comparison.elements,
                               comparison.maxAbsoluteDifference))
                }
            }
        }

        return try zip(sites, stored).map { pair -> ActivationAgreementCheck.SiteCheck in
            let (site, storedAgreement) = pair
            guard let recheck = rechecked[site] else {
                throw AblationError.passFailed("no re-check of \(site)")
            }
            return ActivationAgreementCheck.SiteCheck(
                role: role, site: site, stored: storedAgreement, rechecked: recheck,
                otherReading: otherReadings[site], readingValueComparison: comparisons[site])
        }
    }
}

/// The pure half of `--activation-check-agreements`: the report's records and
/// the rules that fill them.
enum ActivationAgreementCheck {

    enum CheckError: LocalizedError, Equatable {
        case otherSet(storedSet: String, storedFingerprint: String, storedPuzzles: Int,
                      openedSet: String, openedFingerprint: String, openedPuzzles: Int)
        case lengthMismatch(Int, Int)
        case otherChunk(manifest: Int, agreement: Int, site: String)

        var errorDescription: String? {
            switch self {
            case let .otherChunk(manifest, agreement, site):
                return "the statistics' manifest says chunk \(manifest) but \(site)'s agreement was measured at chunk \(agreement)"
            case let .otherSet(storedSet, storedFingerprint, storedPuzzles, openedSet, openedFingerprint, openedPuzzles):
                return "the statistics' agreements were measured on \(storedSet) (\(storedPuzzles) puzzles, fingerprint "
                    + "\(storedFingerprint)); the set given is \(openedSet) (\(openedPuzzles) puzzles, fingerprint "
                    + "\(openedFingerprint))"
            case let .lengthMismatch(first, second):
                return "the two readings returned \(first) and \(second) values"
            }
        }
    }

    /// Refuses a set other than the one every stored agreement was measured
    /// on (fingerprint and size): agreements on another set compare nothing.
    static func requireSameSet(_ stored: [ActivationStatsRun.Agreement], label: String, fingerprintSHA256: String,
                               puzzles: Int) throws {
        for agreement in stored where agreement.setFingerprintSHA256 != fingerprintSHA256 || agreement.puzzles != puzzles {
            throw CheckError.otherSet(storedSet: agreement.set, storedFingerprint: agreement.setFingerprintSHA256,
                                      storedPuzzles: agreement.puzzles, openedSet: label,
                                      openedFingerprint: fingerprintSHA256, openedPuzzles: puzzles)
        }
    }

    /// Refuses a manifest whose chunk is not the one every stored agreement
    /// was measured at: the agreements' chunks are validated (1-8,192) on
    /// read, the manifest's own field is not, and a re-check at another
    /// chunk would report batch-shape changes as agreement changes.
    static func requireSameChunk(_ stored: [ActivationStatsRun.Agreement], manifestChunk: Int) throws {
        for agreement in stored where agreement.chunkPositions != manifestChunk {
            throw CheckError.otherChunk(manifest: manifestChunk, agreement: agreement.chunkPositions, site: agreement.sites.joined(separator: ","))
        }
    }

    /// The reading a stored agreement's network used: the one it records, or
    /// the tensor itself when it records none (`Agreement.branchReadback`).
    static func reading(of agreement: ActivationStatsRun.Agreement) -> AblationBranchReadback {
        agreement.branchReadback ?? .direct
    }

    static func otherReading(than reading: AblationBranchReadback) -> AblationBranchReadback {
        switch reading {
        case .direct: return .materializedCopy
        case .materializedCopy: return .direct
        }
    }

    static func isBranch(_ id: AblationSiteID) -> Bool {
        guard case .blockBranch = id else { return false }
        return true
    }

    /// Two readings' values of one site over the same boards, accumulated
    /// chunk by chunk.
    struct ValueComparison: Codable, Equatable, Sendable {
        private(set) var elements = 0
        /// Elements whose bits differ (`-0` and `+0` differ).
        private(set) var differingElements = 0
        /// The largest |a − b|; NaN when either reading held a NaN.
        private(set) var maxAbsoluteDifference = 0.0

        init() {}

        mutating func add(_ first: [Float], _ second: [Float]) throws {
            guard first.count == second.count else { throw CheckError.lengthMismatch(first.count, second.count) }
            for (a, b) in zip(first, second) {
                elements += 1
                if a.bitPattern != b.bitPattern { differingElements += 1 }
                let gap = abs(Double(a) - Double(b))
                // Once NaN, the maximum stays NaN: every ordered comparison
                // with NaN is false, so a later finite gap would replace it.
                if !maxAbsoluteDifference.isNaN, !(gap <= maxAbsoluteDifference) { maxAbsoluteDifference = gap }
            }
        }

        enum CodingKeys: String, CodingKey {
            case elements
            case differingElements = "differing_elements"
            case maxAbsoluteDifference = "max_abs_difference"
        }
    }

    /// One site's stored agreement beside its re-check.
    struct SiteCheck: Codable, Equatable, Sendable {
        let role: String
        let site: String
        let stored: ActivationStatsRun.Agreement
        /// Measured today with the stored reading, production at the
        /// folder's chunk.
        let rechecked: ActivationStatsRun.Agreement
        /// The re-check's solve differences minus the stored ones.
        let solveDifferencesChange: Int
        /// The re-check gives the stored verdict (within tolerance or not).
        let verdictUnchanged: Bool
        /// A branch site measured with the other reading
        /// (`--activation-check-branch-copy`); nil otherwise.
        let otherReading: ActivationStatsRun.Agreement?
        /// The stored reading's site values against the other reading's,
        /// on the set's boards; nil when `otherReading` is.
        let readingValueComparison: ValueComparison?

        init(role: String, site: String, stored: ActivationStatsRun.Agreement, rechecked: ActivationStatsRun.Agreement,
             otherReading: ActivationStatsRun.Agreement?, readingValueComparison: ValueComparison?) {
            self.role = role
            self.site = site
            self.stored = stored
            self.rechecked = rechecked
            self.solveDifferencesChange = rechecked.solveDifferences - stored.solveDifferences
            self.verdictUnchanged = rechecked.withinTolerance == stored.withinTolerance
            self.otherReading = otherReading
            self.readingValueComparison = readingValueComparison
        }

        enum CodingKeys: String, CodingKey {
            case role, site, stored, rechecked
            case solveDifferencesChange = "solve_differences_change"
            case verdictUnchanged = "verdict_unchanged"
            case otherReading = "other_reading"
            case readingValueComparison = "reading_value_comparison"
        }
    }

    /// The report file.
    struct Report: Codable, Equatable, Sendable {
        static let currentSchema = 1
        let schema: Int
        let build: Int
        let git: String
        let folder: String
        /// The statistics folder's `kind` (`single` / `pair`) and writer build.
        let statisticsKind: String
        let statisticsBuild: Int
        let chunkPositions: Int
        let set: String
        let setFingerprintSHA256: String
        let puzzles: Int
        let sites: [SiteCheck]
        let seconds: Double

        enum CodingKeys: String, CodingKey {
            case schema, build, git, folder, set, puzzles, sites, seconds
            case statisticsKind = "statistics_kind"
            case statisticsBuild = "statistics_build"
            case chunkPositions = "chunk_positions"
            case setFingerprintSHA256 = "set_fingerprint_sha256"
        }
    }
}
