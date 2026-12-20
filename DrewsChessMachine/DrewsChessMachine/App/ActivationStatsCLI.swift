import CryptoKit
import Foundation

/// F3's streamed activation statistics and A5's quiet matches
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F3, A5):
///
/// ```
/// --activation-sample <corpus id or folder> --activation-count <n> --activation-seed <n> --activation-out <new file>
/// --activation-stats <model> --activation-sample-file <file> --activation-out <new folder>
///     [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--activation-chunk-positions <n>]
/// --activation-stats <model> --activation-sample-file <file> --quiet-matches <site>
///     --activation-stats-folder <statistics folder> [--ablation-run <map folder>]
///     [--ablation-set … | --probe-set-file …] [--activation-chunk-positions <n>]
/// --activation-pair-stats <model A> --activation-pair-with <model B> --activation-sample-file <file>
///     --activation-sites <a1,a2,…>:<b1,b2,…> --activation-out <new folder>
///     [--ablation-set … | --probe-set-file …] [--activation-chunk-positions <n>]
/// --activation-stats <model> --activation-sample-file <file> --activation-raw-dump <count> --activation-out <new folder>
///     [--ablation-set … | --probe-set-file …] [--activation-chunk-positions <n>]
/// ```
///
/// `--activation-sample` draws the fixed sample (`ActivationSample`).
/// `--activation-stats` streams the sample through a readback network per
/// site (no mask; `ActivationReadbackNetworks`) whose outputs must first
/// agree with production on the puzzle set under the map's intact rule,
/// and writes a statistics folder (`ActivationStatsFile`): per fold every
/// site's moments, the (position, square) and position Gram matrices with the
/// board labels, and each unit's top 32 activations. With `--quiet-matches`
/// it reads such a folder's heaps and writes the site's quiet matches
/// (`ActivationQuietMatches`) beside it, or with `--ablation-run` into the
/// map's `analysis/stats/` (same model file; the site's replay check accepted
/// on this build). `--activation-pair-stats` accumulates two models' listed
/// sites' Gram matrices over the same chunks (A8's cross-model products).
/// With `--activation-raw-dump` it writes the residual-stream sites' raw
/// values of the sample's first positions instead (`ActivationRawDump`).
///
/// Exit status: 0 done; 240 usage; 241 sample, corpus, model or statistics
/// unusable; 242 output unusable; 243 puzzle set unusable; 244 a pass
/// failed; 245 the readback network disagrees with production; 246 the map's
/// replay check has not accepted the site on this build.
enum ActivationStatsCLI {
    static let sampleFlag = "--activation-sample"
    static let statsFlag = "--activation-stats"
    static let pairFlag = "--activation-pair-stats"
    static let pairWithFlag = "--activation-pair-with"
    static let quietFlag = "--quiet-matches"
    static let countFlag = "--activation-count"
    static let seedFlag = "--activation-seed"
    static let outFlag = "--activation-out"
    static let sampleFileFlag = "--activation-sample-file"
    static let chunkFlag = "--activation-chunk-positions"
    static let statsFolderFlag = "--activation-stats-folder"
    static let runFlag = "--ablation-run"
    static let sitesFlag = "--activation-sites"
    /// Sites whose readback network may differ from production, by name
    /// (`ActivationStatsRun.Agreement.differenceAllowed`).
    static let allowDifferenceFlag = "--activation-allow-readback-difference"
    /// With `--activation-stats`: dump the residual-stream sites' raw values
    /// of the sample's first `<count>` positions instead of the statistics
    /// (`ActivationRawDump`).
    static let rawDumpFlag = "--activation-raw-dump"

    private enum ExitCode: Int32 {
        case usage = 240
        case inputUnusable = 241
        case outputUnusable = 242
        case setUnusable = 243
        case passFailed = 244
        case readbackDisagrees = 245
        case replayMissing = 246
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[ACTIVATION] " + message + "\n").utf8))
        SessionLogger.shared.log("[ACTIVATION] " + message)
    }

    /// Never returns when one of the commands is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        let commands = [sampleFlag, statsFlag, pairFlag].filter(rawArgs.contains)
        guard !commands.isEmpty else { return }
        SessionLogger.shared.start()
        guard commands.count == 1 else { fail("error: \(commands.joined(separator: ", ")) are exclusive", code: .usage) }
        switch commands[0] {
        case sampleFlag: drawSample(rawArgs)
        case pairFlag: pairStatistics(rawArgs)
        default:
            if rawArgs.contains(quietFlag) {
                quietMatches(rawArgs)
            } else if rawArgs.contains(rawDumpFlag) {
                rawDump(rawArgs)
            } else {
                statistics(rawArgs)
            }
        }
    }

    private static func done() -> Never {
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - Sample

    @MainActor
    private static func drawSample(_ rawArgs: [String]) -> Never {
        let corpusArgument: String
        let count: Int
        let seed: UInt64
        let outURL: URL
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: sampleFlag,
                                                    valueFlags: [sampleFlag, countFlag, seedFlag, outFlag])
            corpusArgument = try arguments.required(sampleFlag)
            count = try arguments.positiveInt(countFlag, defaultValue: 0)
            guard count > 0 else { throw InsightCLIArguments.UsageError(message: "\(countFlag) is required") }
            let seedText = try arguments.required(seedFlag)
            guard let parsed = UInt64(strictDecimal: seedText) else {
                throw InsightCLIArguments.UsageError(message: "\(seedFlag) is a decimal UInt64, not '\(seedText)'")
            }
            seed = parsed
            outURL = try arguments.url(outFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        guard let directory = DrewsChessMachineApp.resolveCorpusDirectory(corpusArgument) else {
            fail("error: no corpus.json at '\(corpusArgument)' or under \(CorpusPaths.corporaDir.path)", code: .inputUnusable)
        }
        let start = Date()
        let sample: ActivationSample
        do {
            sample = try ActivationSample.draw(corpusDirectory: directory, count: count, seed: seed)
        } catch {
            fail("error: drawing the sample: \(error.localizedDescription)", code: .inputUnusable)
        }
        do {
            let data = try sample.encoded()
            _ = try FileSafety.writeNewFile(data, at: outURL)
            say("\(sample.entries.count) positions from \(sample.corpusID) (\(foldCounts(sample))) in "
                + seconds(since: start) + ": \(outURL.path) (SHA-256 \(AblationRunFolder.hex(SHA256.hash(data: data))))")
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        done()
    }

    private static func foldCounts(_ sample: ActivationSample) -> String {
        var parts: [String] = []
        for fold in ActivationSample.Fold.allCases {
            let count = sample.entries.filter { $0.fold == fold }.count
            parts.append("\(fold.rawValue) \(count)")
        }
        return parts.joined(separator: ", ")
    }

    private static func seconds(since start: Date) -> String {
        String(format: "%.1f s", Date().timeIntervalSince(start))
    }

    // MARK: - Shared opening

    /// The sample file, read, replayed and checked.
    struct OpenedSample {
        let url: URL
        let sample: ActivationSample
        let sha256: String
        let positions: [ActivationSample.Position]

        var reference: ActivationStatsFile.SampleRef {
            ActivationStatsFile.SampleRef(
                path: url.path, sha256: sha256, corpusID: sample.corpusID, positions: positions.count,
                folds: Dictionary(uniqueKeysWithValues: ActivationSample.Fold.allCases.map { fold in
                    (fold.rawValue, ActivationStatsFile.FoldRef(positions: positions.filter { $0.fold == fold }.count,
                                                                digest: sample.foldDigest(fold)))
                }))
        }
    }

    private static func openSample(_ url: URL) -> OpenedSample {
        do {
            let (sample, sha256) = try ActivationSample.read(at: url)
            let positions = try sample.positions()
            return OpenedSample(url: url, sample: sample, sha256: sha256, positions: positions)
        } catch {
            fail("error: \(url.path): \(error.localizedDescription)", code: .inputUnusable)
        }
    }

    /// A model file, loaded with its identity.
    struct OpenedModel {
        let url: URL
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity

        func reference(role: String) -> ActivationStatsFile.ModelRef {
            ActivationStatsFile.ModelRef(role: role, path: url.path, modelID: identity.modelID,
                                         fileSHA256: identity.fileSHA256, encoding: file.architecture.inputEncoding.rawValue)
        }
    }

    private static func openModel(_ url: URL) -> OpenedModel {
        do {
            let (file, identity) = try AblationRunFolder.loadModel(at: url)
            return OpenedModel(url: url, file: file, identity: identity)
        } catch {
            fail("error: \(url.path): \(error.localizedDescription)", code: .inputUnusable)
        }
    }

    /// The puzzle set the readback check runs on (default: large).
    private static func openBattery(_ arguments: InsightCLIArguments) -> ProbeModelCLI.ProbeBattery {
        let set: AblationMapCLI.PuzzleSet
        switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
        case (nil, nil): set = .large
        case (let name?, nil):
            // A set name that is not one is a usage error, not an unusable set.
            do {
                set = try AblationIndexCLI.bundledOrLarge(name)
            } catch {
                fail("error: \(error.localizedDescription)", code: .usage)
            }
        case (nil, let path?): set = .file(path)
        case (.some, .some):
            fail("error: \(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive", code: .usage)
        }
        do {
            return try AblationMapCLI.openBattery(for: set)
        } catch {
            fail("error: puzzle set: \(error.localizedDescription)", code: .setUnusable)
        }
    }

    /// The readback networks of `sites` (nil: every site) for `model`, one
    /// per site, each checked against production on `battery`; exits when
    /// any disagrees.
    private static func checkedNetworks(_ model: OpenedModel, sites: [String]?, battery: ProbeModelCLI.ProbeBattery,
                                        chunk: Int, allowed: Set<String>, label: String)
        -> (ActivationReadbackNetworks, [ActivationStatsRun.Agreement]) {
        do {
            let networks = try ActivationReadbackNetworks(file: model.file, sites: sites, label: label)
            // An allowance naming no site this command reads (a typo) would
            // silently allow nothing; refuse it.
            let unknown = allowed.subtracting(networks.sites.map(\.id.description))
            guard unknown.isEmpty else {
                fail("error: \(allowDifferenceFlag) names \(unknown.sorted().joined(separator: ", ")), not a site this command "
                     + "reads", code: .usage)
            }
            let start = Date()
            let agreements = try networks.agreements(battery: battery, chunk: chunk, allowingDifferenceAt: allowed) { agreement in
                say(String(format: "%@ readback network %@ (chunk %d): %d of %d puzzles change solved against production, "
                           + "max |ΔNLL| %.3g (%.0f s so far)", model.identity.modelID, agreement.sites.joined(separator: ","),
                           chunk, agreement.solveDifferences, agreement.puzzles, agreement.maxNLLDifference,
                           Date().timeIntervalSince(start))
                    + (agreement.differenceAllowed ? " (outside tolerance; allowed by name)" : ""))
            }
            let refused = agreements.filter { !$0.accepted }.flatMap(\.sites)
            guard refused.isEmpty else {
                fail("error: the readback networks of \(refused.joined(separator: ", ")) differ from production on more "
                     + "than one puzzle in a thousand, not allowed by name or beyond the "
                     + "\(AblationPropagation.maximumAllowedDifferenceFraction) an allowance may cover; nothing was written",
                     code: .readbackDisagrees)
            }
            return (networks, agreements)
        } catch {
            fail("error: \(model.url.path): readback networks: \(error.localizedDescription)", code: .passFailed)
        }
    }

    private static let chunkLimit = 8_192

    /// `--activation-allow-readback-difference`'s sites (none when absent).
    private static func allowedSites(_ arguments: InsightCLIArguments) -> Set<String> {
        guard let text = arguments.values[allowDifferenceFlag] else { return [] }
        return Set(text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
    }

    private static func chunkPositions(_ arguments: InsightCLIArguments) throws -> Int {
        let chunk = try arguments.positiveInt(chunkFlag, defaultValue: ActivationStatsRun.defaultChunkPositions)
        guard chunk <= chunkLimit else {
            throw InsightCLIArguments.UsageError(message: "\(chunkFlag) is at most \(chunkLimit), got \(chunk)")
        }
        return chunk
    }

    /// Each fold's sample indices in chunks of at most `chunk` (every chunk
    /// within one fold, so each feeds one fold's accumulators).
    static func foldChunks(_ positions: [ActivationSample.Position], chunk: Int)
        -> [(fold: ActivationSample.Fold, indices: [Int])] {
        var out: [(ActivationSample.Fold, [Int])] = []
        for fold in ActivationSample.Fold.allCases {
            let indices = positions.indices.filter { positions[$0].fold == fold }
            var start = 0
            while start < indices.count {
                let end = min(start + chunk, indices.count)
                out.append((fold, Array(indices[start..<end])))
                start = end
            }
        }
        return out
    }

    static func planes(_ positions: [ActivationSample.Position], _ indices: [Int], encoding: InputEncoding) -> [Float] {
        var planes: [Float] = []
        planes.reserveCapacity(indices.count * BoardEncoder.tensorLength(for: encoding))
        for index in indices {
            planes += BoardEncoder.encode(positions[index].state, history: positions[index].history, encoding: encoding)
        }
        return planes
    }

    // MARK: - Statistics (F3)

    @MainActor
    private static func statistics(_ rawArgs: [String]) -> Never {
        let arguments: InsightCLIArguments
        let chunk: Int
        let modelURL: URL, sampleURL: URL, outURL: URL
        do {
            arguments = try InsightCLIArguments(rawArgs, command: statsFlag, valueFlags: [
                statsFlag, sampleFileFlag, outFlag, chunkFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag, allowDifferenceFlag])
            chunk = try chunkPositions(arguments)
            modelURL = try arguments.url(statsFlag)
            sampleURL = try arguments.url(sampleFileFlag)
            outURL = try arguments.url(outFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            guard try FileSafety.existingItem(at: outURL) == nil else {
                fail("error: \(outURL.path) exists; statistics are written to a new folder", code: .outputUnusable)
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let started = Date()
        let opened = openSample(sampleURL)
        let model = openModel(modelURL)
        let battery = openBattery(arguments)
        let (networks, agreements) = checkedNetworks(model, sites: nil, battery: battery, chunk: chunk,
                                                     allowed: allowedSites(arguments), label: "ActivationStatsCLI.readback")
        let accumulator: ActivationStatsAccumulator
        do {
            accumulator = try accumulateStatistics(networks: networks, positions: opened.positions,
                                                   encoding: model.file.architecture.inputEncoding, chunk: chunk, started: started)
        } catch {
            fail("error: statistics pass: \(error.localizedDescription)", code: .passFailed)
        }
        do {
            try writeStatistics(accumulator, networks: networks, agreements: agreements, model: model, sample: opened,
                                chunk: chunk, outURL: outURL, started: started)
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s: %@", Date().timeIntervalSince(started), outURL.path))
        done()
    }

    /// F3's pass: every site of `networks` read over `positions` in the
    /// sample's fold chunks, with each position's board labels, into one
    /// accumulator (Gram matrices, moments and heaps). `--activation-stats`
    /// runs it; so do the tests that need a real statistics folder. Blocks
    /// on the GPU: call it from a thread outside Swift concurrency.
    static func accumulateStatistics(networks: ActivationReadbackNetworks, positions: [ActivationSample.Position],
                                     encoding: InputEncoding, chunk: Int, started: Date) throws -> ActivationStatsAccumulator {
        let sites = networks.sites
        let accumulator = ActivationStatsAccumulator(
            sites: sites.map { .init(name: $0.id.description, units: $0.unitCount, squares: $0.squaresPerUnit) },
            withLabels: true, withMoments: true)
        say("\(positions.count) positions, \(sites.count) sites; Gram columns \(accumulator.squareLayout.dimension) "
            + "(position, square) and \(accumulator.positionLayout.dimension) (position)")
        var processed = 0
        for (fold, indices) in foldChunks(positions, chunk: chunk) {
            try autoreleasepool {
                let result = try networks.read(boards: planes(positions, indices, encoding: encoding), count: indices.count)
                var squareLabels: [[Double]] = []
                var globalLabels: [[Double]] = []
                for index in indices {
                    let labels = try BoardConceptLabels(positions[index].state)
                    squareLabels.append(ActivationConceptLabels.squareValues(labels))
                    globalLabels.append(ActivationConceptLabels.globalValues(labels))
                }
                var values: [String: [Float]] = [:]
                for site in sites { values[site.id.description] = result[site.id] }
                try accumulator.add(fold: fold, count: indices.count, values: values, sampleIndices: indices,
                                    squareLabels: squareLabels, globalLabels: globalLabels)
            }
            processed += indices.count
            say(String(format: "%d / %d positions (%.0f s)", processed, positions.count, Date().timeIntervalSince(started)))
        }
        return accumulator
    }

    /// Writes F3's statistics folder (`kind` single) at `outURL` from
    /// `accumulator`, with the model, sample, sites and readback agreements
    /// it was taken with.
    static func writeStatistics(_ accumulator: ActivationStatsAccumulator, networks: ActivationReadbackNetworks,
                                agreements: [ActivationStatsRun.Agreement], model: OpenedModel, sample: OpenedSample,
                                chunk: Int, outURL: URL, started: Date) throws {
        let sites = networks.sites
        try ActivationStatsFile.write(folder: outURL, manifest: { blocks, digest, heapsDigest in
            ActivationStatsFile.Manifest(
                schema: ActivationStatsFile.schema, kind: "single", build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
                models: [model.reference(role: "model")], sample: sample.reference, chunkPositions: chunk,
                sites: sites.map { .init(name: $0.id.description, site: $0.id.description, role: "model",
                                         units: $0.unitCount, squares: $0.squaresPerUnit) },
                squareLabels: ActivationConceptLabels.squareNames, globalLabels: ActivationConceptLabels.globalNames,
                squareLayout: accumulator.squareLayout, positionLayout: accumulator.positionLayout,
                agreements: agreements, heapCapacity: ActivationStatsRun.heapCapacity, blocks: blocks,
                dataSHA256: digest, heapsSHA256: heapsDigest, seconds: Date().timeIntervalSince(started))
        }, accumulator: accumulator)
    }

    // MARK: - Paired pass (A8)

    /// `<a1,a2>:<b1,b2>` into the two site lists.
    static func pairedSites(_ text: String) throws -> (a: [String], b: [String]) {
        let halves = text.split(separator: ":", omittingEmptySubsequences: false)
        guard halves.count == 2 else {
            throw InsightCLIArguments.UsageError(message: "\(sitesFlag) is <a-sites>:<b-sites>, got '\(text)'")
        }
        func list(_ half: Substring) throws -> [String] {
            let items = half.split(separator: ",", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            guard !items.isEmpty, !items.contains(where: \.isEmpty), Set(items).count == items.count else {
                throw InsightCLIArguments.UsageError(message: "\(sitesFlag) holds an empty or repeated site")
            }
            return items
        }
        return (try list(halves[0]), try list(halves[1]))
    }

    /// One chunk of the paired pass: the same positions (`indices`, in
    /// order) through both models, each encoding them with its own
    /// encoding, filed as `A:<site>` / `B:<site>`.
    static func pairedValues(_ networksA: ActivationReadbackNetworks, _ networksB: ActivationReadbackNetworks,
                             positions: [ActivationSample.Position], indices: [Int]) throws -> [String: [Float]] {
        let resultA = try networksA.read(boards: planes(positions, indices, encoding: networksA.file.architecture.inputEncoding),
                                         count: indices.count)
        let resultB = try networksB.read(boards: planes(positions, indices, encoding: networksB.file.architecture.inputEncoding),
                                         count: indices.count)
        var values: [String: [Float]] = [:]
        for site in networksA.sites { values["A:\(site.id)"] = resultA[site.id] }
        for site in networksB.sites { values["B:\(site.id)"] = resultB[site.id] }
        return values
    }

    @MainActor
    private static func pairStatistics(_ rawArgs: [String]) -> Never {
        let arguments: InsightCLIArguments
        let chunk: Int
        let urlA: URL, urlB: URL, sampleURL: URL, outURL: URL
        let sitesA: [String], sitesB: [String]
        do {
            arguments = try InsightCLIArguments(rawArgs, command: pairFlag, valueFlags: [
                pairFlag, pairWithFlag, sampleFileFlag, sitesFlag, outFlag, chunkFlag, AblationMapCLI.setFlag,
                ProbeModelCLI.setFileFlag, allowDifferenceFlag])
            chunk = try chunkPositions(arguments)
            urlA = try arguments.url(pairFlag)
            urlB = try arguments.url(pairWithFlag)
            sampleURL = try arguments.url(sampleFileFlag)
            outURL = try arguments.url(outFlag)
            (sitesA, sitesB) = try pairedSites(try arguments.required(sitesFlag))
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            guard try FileSafety.existingItem(at: outURL) == nil else {
                fail("error: \(outURL.path) exists; statistics are written to a new folder", code: .outputUnusable)
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let started = Date()
        let opened = openSample(sampleURL)
        let modelA = openModel(urlA), modelB = openModel(urlB)
        let battery = openBattery(arguments)
        guard allowedSites(arguments).isSubset(of: Set(sitesA + sitesB)) else {
            fail("error: \(allowDifferenceFlag) names a site in neither list of \(sitesFlag)", code: .usage)
        }
        let (networksA, agreementsA) = checkedNetworks(modelA, sites: sitesA, battery: battery, chunk: chunk,
                                                       allowed: allowedSites(arguments).intersection(sitesA),
                                                       label: "ActivationStatsCLI.readbackA")
        let (networksB, agreementsB) = checkedNetworks(modelB, sites: sitesB, battery: battery, chunk: chunk,
                                                       allowed: allowedSites(arguments).intersection(sitesB),
                                                       label: "ActivationStatsCLI.readbackB")
        let readA = networksA.sites, readB = networksB.sites
        let specs = readA.map { ActivationStatsAccumulator.SiteSpec(name: "A:\($0.id)", units: $0.unitCount, squares: $0.squaresPerUnit) }
            + readB.map { ActivationStatsAccumulator.SiteSpec(name: "B:\($0.id)", units: $0.unitCount, squares: $0.squaresPerUnit) }
        let accumulator = ActivationStatsAccumulator(sites: specs, withLabels: false, withMoments: false)
        var processed = 0
        do {
            for (fold, indices) in foldChunks(opened.positions, chunk: chunk) {
                try autoreleasepool {
                    let values = try pairedValues(networksA, networksB, positions: opened.positions, indices: indices)
                    try accumulator.add(fold: fold, count: indices.count, values: values, sampleIndices: indices,
                                        squareLabels: [], globalLabels: [])
                }
                processed += indices.count
                say(String(format: "%d / %d positions (%.0f s)", processed, opened.positions.count, Date().timeIntervalSince(started)))
            }
        } catch {
            fail("error: paired pass: \(error.localizedDescription)", code: .passFailed)
        }
        do {
            try ActivationStatsFile.write(folder: outURL, manifest: { blocks, digest, heapsDigest in
                ActivationStatsFile.Manifest(
                    schema: ActivationStatsFile.schema, kind: "pair", build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
                    models: [modelA.reference(role: "A"), modelB.reference(role: "B")], sample: opened.reference,
                    chunkPositions: chunk,
                    sites: readA.map { .init(name: "A:\($0.id)", site: $0.id.description, role: "A", units: $0.unitCount,
                                             squares: $0.squaresPerUnit) }
                        + readB.map { .init(name: "B:\($0.id)", site: $0.id.description, role: "B", units: $0.unitCount,
                                            squares: $0.squaresPerUnit) },
                    squareLabels: [], globalLabels: [], squareLayout: accumulator.squareLayout,
                    positionLayout: accumulator.positionLayout, agreements: agreementsA + agreementsB, heapCapacity: nil,
                    blocks: blocks, dataSHA256: digest, heapsSHA256: heapsDigest, seconds: Date().timeIntervalSince(started))
            }, accumulator: accumulator)
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s: %@", Date().timeIntervalSince(started), outURL.path))
        done()
    }

    // MARK: - Raw dump (F3, optional)

    /// The residual-stream sites (`ActivationRawDump.isResidualStream`) of
    /// the sample's first `--activation-raw-dump` positions, each site read
    /// by its own readback network checked against production first (as
    /// the statistics are), written in its own dtype (`ActivationRawDump`).
    @MainActor
    private static func rawDump(_ rawArgs: [String]) -> Never {
        let arguments: InsightCLIArguments
        let chunk: Int, count: Int
        let modelURL: URL, sampleURL: URL, outURL: URL
        do {
            arguments = try InsightCLIArguments(rawArgs, command: "\(statsFlag) \(rawDumpFlag)", valueFlags: [
                statsFlag, rawDumpFlag, sampleFileFlag, outFlag, chunkFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag,
                allowDifferenceFlag])
            chunk = try chunkPositions(arguments)
            count = try arguments.positiveInt(rawDumpFlag, defaultValue: 0)
            guard (1...ActivationRawDump.maximumPositions).contains(count) else {
                throw InsightCLIArguments.UsageError(message: "\(rawDumpFlag) takes 1-\(ActivationRawDump.maximumPositions) "
                    + "positions, got \(count)")
            }
            modelURL = try arguments.url(statsFlag)
            sampleURL = try arguments.url(sampleFileFlag)
            outURL = try arguments.url(outFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            guard try FileSafety.existingItem(at: outURL) == nil else {
                fail("error: \(outURL.path) exists; a raw dump is written to a new folder", code: .outputUnusable)
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let started = Date()
        let opened = openSample(sampleURL)
        guard count <= opened.positions.count else {
            fail("error: \(rawDumpFlag) \(count) exceeds the sample's \(opened.positions.count) positions", code: .usage)
        }
        let model = openModel(modelURL)
        let battery = openBattery(arguments)
        let residual: [String]
        do {
            let catalog = try ChessNetwork(arch: model.file.architecture, bnMode: .inference,
                                           initialization: .overwrittenByLoad, ablationReadback: true)
            residual = catalog.ablationReadbackSites.filter { ActivationRawDump.isResidualStream($0.id) }.map(\.id.description)
        } catch {
            fail("error: \(model.url.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        guard !residual.isEmpty else { fail("error: the model has no residual-stream site", code: .inputUnusable) }
        let (networks, agreements) = checkedNetworks(model, sites: residual, battery: battery, chunk: chunk,
                                                     allowed: allowedSites(arguments), label: "ActivationStatsCLI.rawDump")
        let values: [AblationSiteID: [Float]]
        do {
            values = try readRawDumpValues(networks, positions: opened.positions, count: count, chunk: chunk,
                                           encoding: model.file.architecture.inputEncoding, started: started)
        } catch {
            fail("error: raw dump pass: \(error.localizedDescription)", code: .passFailed)
        }
        do {
            try writeRawDump(values, networks: networks, agreements: agreements, model: model, sample: opened, count: count,
                             chunk: chunk, outURL: outURL, started: started)
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "raw dump of %d sites × %d positions done in %.0f s: %@", networks.sites.count, count,
                   Date().timeIntervalSince(started), outURL.path))
        done()
    }

    /// Writes the raw dump folder at `outURL` from each site's values, with
    /// the model, sample rows and readback checks they were read with.
    private static func writeRawDump(_ values: [AblationSiteID: [Float]], networks: ActivationReadbackNetworks,
                                     agreements: [ActivationStatsRun.Agreement], model: OpenedModel, sample: OpenedSample,
                                     count: Int, chunk: Int, outURL: URL, started: Date) throws {
        var sites: [ActivationRawDump.SiteValues] = []
        for site in networks.sites {
            guard let siteValues = values[site.id] else { throw AblationError.passFailed("no readback of \(site.id)") }
            sites.append(ActivationRawDump.SiteValues(site: site.id, units: site.unitCount,
                                                      elementType: try ActivationRawDump.ElementType(site.dataType),
                                                      values: siteValues))
        }
        let rows = ActivationRawDump.Rows(samplePath: sample.url.path, sampleSHA256: sample.sha256, corpusID: sample.sample.corpusID,
                                          samplePositions: sample.positions.count, count: count)
        let reference = model.reference(role: "model")
        try ActivationRawDump.write(folder: outURL, sites: sites, rows: count) { entries in
            ActivationRawDump.Manifest(schema: ActivationRawDump.schema, build: BuildInfo.buildNumber, git: BuildInfo.gitHash,
                                       model: reference, rows: rows, chunkPositions: chunk, sites: entries,
                                       agreements: agreements, seconds: Date().timeIntervalSince(started))
        }
    }

    /// Every site of `networks` read over the sample's positions 0..<`count`
    /// in chunks of `chunk`, concatenated per site in row order.
    private static func readRawDumpValues(_ networks: ActivationReadbackNetworks, positions: [ActivationSample.Position],
                                          count: Int, chunk: Int, encoding: InputEncoding,
                                          started: Date) throws -> [AblationSiteID: [Float]] {
        var values: [AblationSiteID: [Float]] = [:]
        var start = 0
        while start < count {
            let end = min(start + chunk, count)
            let indices = Array(start..<end)
            try autoreleasepool {
                let result = try networks.read(boards: planes(positions, indices, encoding: encoding), count: indices.count)
                for site in networks.sites {
                    guard let siteValues = result[site.id] else { throw AblationError.passFailed("no readback of \(site.id)") }
                    values[site.id, default: []] += siteValues
                }
            }
            start = end
            say(String(format: "%d / %d positions (%.0f s)", end, count, Date().timeIntervalSince(started)))
        }
        return values
    }

    // MARK: - Quiet matches (A5)

    @MainActor
    private static func quietMatches(_ rawArgs: [String]) -> Never {
        let arguments: InsightCLIArguments
        let modelURL: URL, sampleURL: URL, statsURL: URL
        let siteName: String
        let runURL: URL?
        do {
            // No chunk flag: the pass replays the statistics' own chunking.
            arguments = try InsightCLIArguments(rawArgs, command: "\(statsFlag) \(quietFlag)", valueFlags: [
                statsFlag, quietFlag, sampleFileFlag, statsFolderFlag, runFlag, AblationMapCLI.setFlag,
                ProbeModelCLI.setFileFlag, allowDifferenceFlag])
            modelURL = try arguments.url(statsFlag)
            sampleURL = try arguments.url(sampleFileFlag)
            statsURL = try arguments.url(statsFolderFlag)
            siteName = try arguments.required(quietFlag)
            runURL = arguments.optionalURL(runFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let started = Date()
        let opened = openSample(sampleURL)
        let model = openModel(modelURL)
        let stored: ActivationStatsFile.Stored
        let heaps: [ActivationStatsFile.HeapUnit]
        do {
            stored = try ActivationStatsFile.read(folder: statsURL)
            guard stored.manifest.kind == "single", stored.manifest.models.first?.fileSHA256 == model.identity.fileSHA256 else {
                fail("error: \(statsURL.path) holds statistics of another model", code: .inputUnusable)
            }
            guard stored.manifest.sample.sha256 == opened.sha256 else {
                fail("error: \(statsURL.path) was taken over another sample", code: .inputUnusable)
            }
            guard let siteHeaps = try stored.heaps()[siteName] else {
                fail("error: \(statsURL.path) holds no top activations of \(siteName)", code: .inputUnusable)
            }
            heaps = siteHeaps
        } catch {
            fail("error: \(statsURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        // The same build, positions and submissions as the statistics, so
        // each top board's activation is read again exactly and no other
        // board can have risen above the kept ones.
        let chunk = stored.manifest.chunkPositions
        guard (1...chunkLimit).contains(chunk) else {
            fail("error: \(statsURL.path) records chunk \(chunk), outside 1-\(chunkLimit)", code: .inputUnusable)
        }
        guard stored.manifest.build == BuildInfo.buildNumber, stored.manifest.git == BuildInfo.gitHash else {
            fail("error: \(statsURL.path) was made by build \(stored.manifest.build) (\(stored.manifest.git)); quiet matches "
                 + "replay its values exactly, so they run on that build", code: .inputUnusable)
        }
        guard stored.manifest.sample.positions == opened.positions.count else {
            fail("error: \(statsURL.path) counts \(stored.manifest.sample.positions) sample positions, the sample "
                 + "\(opened.positions.count)", code: .inputUnusable)
        }
        // The map the matches go into: same model file, and the site's
        // replay accepted on this build (F0b: a new GPU product only from a
        // build that reproduces the map).
        var runLock: FileHandle?
        var run: AblationRunFolder.StoredRun?
        if let runURL {
            do {
                runLock = try AblationRunFolder.lockExistingRun(runURL)
                let stored = try AblationRunFolder.readStoredRun(runURL)
                try stored.requireSameModel(model.identity)
                guard let replay = try AblationRunFolder.analysisProduct(
                    named: .replay, schema: AblationRunFolder.ReplayPayload.schema,
                    payload: AblationRunFolder.ReplayPayload.self, runFolder: runURL, run: stored),
                      replay.payload.accepts(site: siteName, build: BuildInfo.buildNumber) else {
                    fail("error: \(runURL.path): the replay check has not accepted \(siteName) on build "
                         + "\(BuildInfo.buildNumber); run --ablation-analysis --ablation-product replay first",
                         code: .replayMissing)
                }
                run = stored
            } catch {
                fail("error: \(runURL.path): \(error.localizedDescription)", code: .inputUnusable)
            }
        }
        let battery = openBattery(arguments)
        if let run {
            guard (run.manifest["set"] as? [String: Any])?["fingerprint_sha256"] as? String
                    == battery.testSet.fingerprintSHA256 else {
                fail("error: the readback check's puzzle set is not the map's; give the map's set", code: .setUnusable)
            }
        }
        do {
            // The site must be one of the model's channel sites before its network is built and checked.
            let catalog = try ChessNetwork(arch: model.file.architecture, bnMode: .inference,
                                           initialization: .overwrittenByLoad, ablationReadback: true)
            guard catalog.ablationReadbackSites.contains(where: { $0.id.description == siteName && $0.layout == .channels }) else {
                fail("error: \(quietFlag): '\(siteName)' is not a channel site of this model", code: .usage)
            }
        } catch {
            fail("error: \(model.url.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        let (networks, agreements) = checkedNetworks(model, sites: [siteName], battery: battery, chunk: chunk,
                                                     allowed: allowedSites(arguments), label: "ActivationStatsCLI.quiet")
        guard let site = networks.sites.first, let agreement = agreements.first else {
            fail("error: no readback network of \(siteName)", code: .passFailed)
        }
        guard let recorded = stored.manifest.sites.first(where: { $0.name == siteName }),
              recorded.units == site.unitCount, recorded.squares == site.squaresPerUnit else {
            fail("error: \(statsURL.path) describes \(siteName) with other dimensions than the model's", code: .inputUnusable)
        }
        // The heaps came from a network checked on this set; this pass's
        // network is checked again on the same set.
        let sources = stored.manifest.agreements.filter { $0.sites == [siteName] }
        do {
            guard sources.count == 1, let source = sources.first, source.chunkPositions == chunk,
                  source.solveDifferences == agreement.solveDifferences else {
                throw AblationRunFolder.FolderError.mismatch("\(statsURL.path): \(siteName)'s recorded readback check is "
                    + "missing, repeated or differs from this pass's")
            }
            try source.validate(site: siteName, puzzles: agreement.puzzles, setFingerprintSHA256: agreement.setFingerprintSHA256,
                                allowsNamedDifference: true, source: statsURL.path)
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        let squares = ActivationQuietMatches.squares(of: heaps)
        let collector = ActivationQuietMatches.Collector(units: site.unitCount, squares: squares,
                                                          positions: opened.positions.count)
        let encoding = model.file.architecture.inputEncoding
        do {
            for (_, indices) in foldChunks(opened.positions, chunk: chunk) {
                try autoreleasepool {
                    let result = try networks.read(boards: planes(opened.positions, indices, encoding: encoding),
                                                   count: indices.count)
                    guard let values = result[site.id] else { throw AblationError.passFailed("no readback of \(siteName)") }
                    try collector.add(values, sampleIndices: indices)
                }
            }
        } catch {
            fail("error: quiet-match pass: \(error.localizedDescription)", code: .passFailed)
        }
        let file: ActivationQuietMatches.File
        do {
            file = try matchFile(site: site, heaps: heaps, squares: squares, collector: collector, opened: opened,
                                 model: model, stored: stored, agreement: agreement)
        } catch {
            fail("error: matching: \(error.localizedDescription)", code: .passFailed)
        }
        do {
            try publish(file, site: siteName, run: run.flatMap { stored in runURL.map { ($0, stored) } }, model: model,
                        statsURL: statsURL)
        } catch {
            fail("error: writing the quiet matches: \(error.localizedDescription)", code: .outputUnusable)
        }
        withExtendedLifetime(runLock) {}
        say(String(format: "done in %.0f s", Date().timeIntervalSince(started)))
        done()
    }

    /// The quiet-match file of `site` from the collected values.
    private static func matchFile(site: AblationReadbackSite, heaps: [ActivationStatsFile.HeapUnit], squares: [Int: [Int]],
                                  collector: ActivationQuietMatches.Collector, opened: OpenedSample, model: OpenedModel,
                                  stored: ActivationStatsFile.Stored,
                                  agreement: ActivationStatsRun.Agreement) throws -> ActivationQuietMatches.File {
        let codesStart = Date()
        let states = opened.positions.map { ActivationNeighbourhood.encoderFrameStates($0.state) }
        let codesBySquare = (0..<64).map { square in states.map { ActivationNeighbourhood.code(states: $0, square: square) } }
        // One position per game: a game's index is its first position's.
        var gameIndex: [String: Int] = [:]
        var games: [Int] = []
        for entry in opened.sample.entries {
            let index = gameIndex[entry.game] ?? gameIndex.count
            gameIndex[entry.game] = index
            games.append(index)
        }
        var maxDifference = 0.0
        var channels: [ActivationQuietMatches.Channel] = []
        for heap in heaps {
            guard let unitSquares = squares[heap.unit] else { continue }
            let values = collector.values[heap.unit]
            for entry in heap.entries {
                guard let k = unitSquares.firstIndex(of: entry.square) else { continue }
                maxDifference = max(maxDifference, abs(Double(values[k][entry.position]) - Double(entry.value)))
            }
            channels.append(try ActivationQuietMatches.channel(
                unit: heap.unit, name: site.id.unitName(heap.unit, unitCount: site.unitCount), heap: heap.entries,
                squares: unitSquares, values: values, codesBySquare: codesBySquare, games: games
            ) { position, square, activation in
                board(opened: opened, position: position, square: square, activation: activation)
            })
        }
        // The heaps chose the top boards from these very values: a difference
        // means another build or graph, whose "top" boards may not be top.
        guard maxDifference == 0 else {
            throw AblationError.passFailed("the top boards' activations differ from the statistics' by up to \(maxDifference); "
                + "take the statistics again on this build")
        }
        let cards = channels.flatMap(\.cards)
        let exact = cards.filter { $0.hammingDistance == 0 }.count
        let unmatched = cards.filter { $0.match == nil }.count
        say("\(site.id): \(channels.count) channels, \(cards.count) cards (\(exact) exact neighbourhood matches, "
            + "\(unmatched) without a match), max top-value difference \(maxDifference), matching " + seconds(since: codesStart))
        return ActivationQuietMatches.File(
            schema: ActivationQuietMatches.schema, site: site.id.description, build: BuildInfo.buildNumber,
            git: BuildInfo.gitHash, modelFileSHA256: model.identity.fileSHA256, sampleSHA256: opened.sha256,
            statsDataSHA256: stored.manifest.dataSHA256, agreement: agreement, maxTopValueDifference: maxDifference,
            channels: channels)
    }

    private static func board(opened: OpenedSample, position: Int, square: Int, activation: Float) -> ActivationQuietMatches.Board {
        let entry = opened.sample.entries[position]
        let displayed = ActivationQuietMatches.boardSquare(encoderSquare: square, mover: opened.positions[position].state.currentPlayer)
        return ActivationQuietMatches.Board(position: position, game: entry.game, fen: entry.fen, encoderSquare: square,
                                            boardSquare: displayed.index, algebraic: displayed.algebraic, activation: activation)
    }

    /// Writes the quiet matches into the map (`run`: its folder and stored
    /// manifest; listed in the `stats` product), else beside the statistics.
    private static func publish(_ file: ActivationQuietMatches.File, site: String, run: (url: URL, stored: AblationRunFolder.StoredRun)?,
                                model: OpenedModel, statsURL: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(file)
        // Named by its own bytes' SHA-256 (`StatsChildName`, which every
        // reader checks): an earlier generation's file stays until the
        // manifest stops naming it.
        let name = AblationRunFolder.StatsChildName.fileName(site: site, kind: .quietMatches, contents: data)
        guard let run else {
            let url = statsURL.appendingPathComponent(name)
            _ = try FileSafety.publishNewFile(data, to: url)
            say("wrote \(url.path)")
            return
        }
        let manifestURL = AblationRunFolder.analysisManifestURL(run.url, product: .stats)
        let previousIdentity = try FileSafety.existingItem(at: manifestURL)?.identity
        let previous = try AblationRunFolder.analysisProduct(
            named: .stats, schema: AblationRunFolder.StatsPayload.schema, payload: AblationRunFolder.StatsPayload.self,
            runFolder: run.url, run: run.stored)
        try AblationRunFolder.publishAnalysisFolder(run.url, product: .stats)
        let url = AblationRunFolder.analysisFolderURL(run.url, product: .stats).appendingPathComponent(name)
        try AblationRunFolder.publishImmutableChild(data, at: url)
        // A product made from another file of the same schema-1 identity
        // (same model ID and data-region hash) is not extended.
        let kept = previous.flatMap { $0.modelFileSHA256 == model.identity.fileSHA256 ? $0.payload : nil }
        let base = kept ?? AblationRunFolder.StatsPayload(sample: nil, sites: [], quietMatches: [])
        let payload = base.merging(quiet: .init(site: site, file: name, build: BuildInfo.buildNumber))
        let dropped = AblationRunFolder.droppedSites(previous: previous?.payload.allSites ?? [], next: payload.allSites)
        if !dropped.isEmpty {
            say("note: the stats product no longer lists \(dropped.joined(separator: ", ")): made from another model file "
                + "than this one")
        }
        guard let setFingerprint = (run.stored.manifest["set"] as? [String: Any])?["fingerprint_sha256"] as? String else {
            throw AblationRunFolder.FolderError.manifest("the run records no set fingerprint")
        }
        try AblationRunFolder.publishAnalysisProduct(
            AblationRunFolder.AnalysisProduct(
                product: AblationRunFolder.AnalysisProductName.stats.rawValue, schema: AblationRunFolder.StatsPayload.schema,
                build: BuildInfo.buildNumber, git: BuildInfo.gitHash, modelID: model.identity.modelID,
                modelFileSHA256: model.identity.fileSHA256, modelContentSHA256: model.identity.contentSHA256,
                setFingerprintSHA256: setFingerprint, sites: payload.allSites, payload: payload),
            name: .stats, runFolder: run.url, previousIdentity: previousIdentity)
        say("wrote \(url.path)")
    }
}
