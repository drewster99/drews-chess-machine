import CryptoKit
import Foundation

/// `--logit-lens <model> --lens-out <new folder> [--activation-stats-folder <F3 folder of the model>]
/// [--ablation-set large|wide|200 | --probe-set-file <set.json>] [--lens-chunk-positions <n>]`: A4, the
/// logit lens and the tuned lens on puzzles
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "A3 / A4 / A8"; the
/// network is `LogitLensReadout`'s).
///
/// For every block i, a lens network whose heads read block i's state
/// (`ChessNetwork(logitLens:)`) is scored on the puzzle set by the one puzzle
/// scorer, as production is: per puzzle the accepted move's rank, solved, NLL
/// and margin, in one `AblationPassRecord` per lens (`<kind>.block<i>.bin`,
/// beside `production.bin`).
///
/// - The raw lens exists where block i's width equals the last block's.
/// - The tuned lens (with `--activation-stats-folder`) maps block i's state
///   to the last block's by a ridge fit on F3's train fold ((position,
///   square) rows of the two `block<i>.state` sites), one λ for the whole map
///   chosen on the validation fold by the summed error. The target is the
///   last block's state, never `.tower` (which is after the tower-end BN and
///   activation the tail applies).
///
/// `summary.json`: per lens the solved count, median and mean rank, the
/// fraction of puzzles at rank 1, the solve differences of the raw lens at the
/// last block against production (must be none: it is production's graph),
/// and per theme the first depth whose median rank is 1.
///
/// Exit status: 0 done; 270 usage; 271 model, set or statistics unusable;
/// 272 output unusable; 273 a pass failed; 274 the last block's raw lens
/// differs from production.
enum LogitLensCLI {
    static let flag = "--logit-lens"
    static let outFlag = "--lens-out"
    /// Positions per submission (1-8,192; default the map's 8,192): the
    /// pilot ladder's rungs (plan "Cost and contention").
    static let chunkFlag = "--lens-chunk-positions"
    static let schema = 1

    private enum ExitCode: Int32 {
        case usage = 270
        case inputUnusable = 271
        case outputUnusable = 272
        case passFailed = 273
        case lastBlockDiffers = 274
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[LENS] " + message + "\n").utf8))
        SessionLogger.shared.log("[LENS] " + message)
    }

    /// The command line, parsed.
    struct Options {
        let modelURL: URL
        let outURL: URL
        let statsURL: URL?
        let set: AblationMapCLI.PuzzleSet
        let chunk: Int

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(rawArgs, command: flag, valueFlags: [
                flag, outFlag, ActivationStatsCLI.statsFolderFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag, chunkFlag])
            let chunk = try arguments.positiveInt(chunkFlag, defaultValue: AblationMapCLI.chunkPositions)
            guard chunk <= AblationMapCLI.chunkPositions else {
                throw InsightCLIArguments.UsageError(message: "\(chunkFlag) is at most \(AblationMapCLI.chunkPositions), got \(chunk)")
            }
            let set: AblationMapCLI.PuzzleSet
            switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
            case (nil, nil): set = .large
            case (let name?, nil): set = try AblationIndexCLI.bundledOrLarge(name)
            case (nil, let path?): set = .file(path)
            case (.some, .some):
                throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
            }
            return Options(modelURL: try arguments.url(flag), outURL: try arguments.url(outFlag),
                           statsURL: arguments.optionalURL(ActivationStatsCLI.statsFolderFlag), set: set, chunk: chunk)
        }
    }

    /// A tuned lens's fit: the map, the λ chosen and the validation fit.
    struct TunedFit: Sendable {
        let map: LogitLensReadout.Map
        let lambda: Double
        let lambdaRelative: Double
        /// 1 − Σ validation SSE / Σ validation SST over the target channels;
        /// nil when the targets are constant on the validation rows.
        let validationR2: Double?
        let validationErrorsByLambda: [Double]
    }

    /// Fits the tuned lens of `featureColumns` (block i's state) onto
    /// `targetColumns` (the last block's state): every penalty of
    /// `RidgeFit.relativeLambdaGrid` on `train`, the one with the least
    /// summed error on `validation` kept for the whole map.
    static func fitTunedLens(train: GramSums, validation: GramSums, features featureColumns: [Int],
                             targets targetColumns: [Int]) throws -> TunedFit {
        guard validation.rows > 0 else {
            throw InsightLinearAlgebra.AlgebraError.tooFewRows("no validation rows to choose the penalty on")
        }
        let scale = RidgeFit.penaltyScale(train, features: featureColumns)
        var best: (fit: RidgeFit, error: Double, alpha: Double)?
        var errors: [Double] = []
        for alpha in RidgeFit.relativeLambdaGrid {
            let fit = try RidgeFit.fit(train, features: featureColumns, targets: targetColumns, lambda: alpha * scale)
            let error = targetColumns.indices.reduce(0.0) {
                $0 + fit.squaredError(target: $1, on: validation, features: featureColumns, targetColumn: targetColumns[$1])
            }
            errors.append(error)
            // Ties keep the larger penalty.
            if best == nil || error <= (best?.error ?? .infinity) { best = (fit, error, alpha) }
        }
        guard let best else { throw InsightLinearAlgebra.AlgebraError.shape("no penalty was tried") }
        let total = targetColumns.reduce(0.0) { $0 + RidgeFit.totalSquares(validation, targetColumn: $1) }
        let p = featureColumns.count, q = targetColumns.count
        // `[out, in]`: the fit's weights are `features × targets`.
        var weight = [Float](repeating: 0, count: q * p)
        for f in 0..<p { for t in 0..<q { weight[t * p + f] = Float(best.fit.weights[f * q + t]) } }
        return TunedFit(map: LogitLensReadout.Map(weight: weight, bias: best.fit.intercepts.map(Float.init), inputs: p, outputs: q),
                        lambda: best.fit.lambda, lambdaRelative: best.alpha,
                        validationR2: total > 0 ? 1 - best.error / total : nil, validationErrorsByLambda: errors)
    }

    /// Never returns when the command is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let options: Options
        do {
            options = try Options.parse(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let modelURL = options.modelURL, outURL = options.outURL, statsURL = options.statsURL
        let set = options.set, chunk = options.chunk
        do {
            guard try FileSafety.existingItem(at: outURL) == nil else {
                fail("error: \(outURL.path) exists; the lens is written to a new folder", code: .outputUnusable)
            }
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let started = Date()
        let file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity
        let battery: ProbeModelCLI.ProbeBattery
        do {
            (file, identity) = try AblationRunFolder.loadModel(at: modelURL)
            battery = try AblationMapCLI.openBattery(for: set)
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        let arch = file.architecture
        let blocks = arch.expandedBlocks.count
        // The tuned lenses, fitted first so a bad statistics folder fails
        // before any GPU work.
        var tuned: [Int: TunedFit] = [:]
        var statsReference: [String: Any] = [:]
        if let statsURL {
            do {
                (tuned, statsReference) = try tunedLenses(statsURL: statsURL, fileSHA256: identity.fileSHA256, arch: arch)
            } catch {
                fail("error: \(statsURL.path): tuned lens: \(error.localizedDescription)", code: .inputUnusable)
            }
        }
        let probes = battery.testSet.probes
        let classes = arch.valueHeadClasses
        let boards = probes.map { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
        do {
            _ = try FileSafety.createNewDirectory(at: outURL)
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        let production: AblationPassRecord
        do {
            production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes, chunk: chunk)
            try AblationMapCLI.writeRecord(production, to: outURL.appendingPathComponent("production.bin"))
        } catch {
            fail("error: production pass: \(error.localizedDescription)", code: .passFailed)
        }
        let lenses: [ScoredLens]
        do {
            lenses = try scoreLenses(file: file, tuned: tuned, probes: probes, boards: boards, classes: classes, chunk: chunk,
                                     outURL: outURL, started: started)
        } catch {
            fail("error: \(error.localizedDescription)", code: .passFailed)
        }
        // The raw lens at the last block is production's graph exactly.
        guard let last = lenses.first(where: { $0.kind == "raw" && $0.block == blocks - 1 }) else {
            fail("error: no raw lens at the last block", code: .passFailed)
        }
        let lastDifferences = zip(last.record.solved, production.solved).filter { $0 != $1 }.count
        // The map's intact rule (at most one puzzle in a thousand changes
        // solved); the summary is published only when it holds.
        let lastWithinTolerance = !AblationRunFolder.intactOutsideTolerance(solveDifferences: lastDifferences,
                                                                            puzzles: probes.count)
        let lastMaxNLL = zip(last.record.nll, production.nll).map { abs(Double($0) - Double($1)) }.max() ?? 0
        var summary = summaryHeader(modelURL: modelURL, identity: identity, battery: battery, arch: arch,
                                    production: production, lastDifferences: lastDifferences, lastMaxNLL: lastMaxNLL,
                                    lastWithinTolerance: lastWithinTolerance)
        addLenses(lenses, to: &summary, battery: battery, lastBlock: blocks - 1)
        summary["chunk_positions"] = chunk
        summary["seconds"] = Date().timeIntervalSince(started)
        if !statsReference.isEmpty { summary["statistics"] = statsReference }
        guard lastWithinTolerance else {
            fail("error: the raw lens at the last block changes \(lastDifferences) of \(probes.count) puzzles against "
                 + "production, outside the intact rule; the lens network is not production's graph (no summary written; "
                 + "the records are in \(outURL.path))", code: .lastBlockDiffers)
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys, .prettyPrinted])
            _ = try FileSafety.writeNewFile(data, at: outURL.appendingPathComponent("summary.json"))
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s: %@", Date().timeIntervalSince(started), outURL.path))
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    struct ScoredLens {
        let name: String
        let kind: String
        let block: Int
        let record: AblationPassRecord
        let fit: TunedFit?
    }

    /// Every lens network (raw where the widths allow, tuned where fitted),
    /// scored on `probes` and written as `<kind>.block<i>.bin` into `outURL`.
    static func scoreLenses(file: ModelCheckpointFile, tuned: [Int: TunedFit], probes: [TacticalProbe], boards: [[Float]],
                            classes: Int, chunk: Int, outURL: URL, started: Date) throws -> [ScoredLens] {
        let arch = file.architecture
        var lenses: [ScoredLens] = []
        for block in arch.expandedBlocks.indices {
            for kind in ["raw", "tuned"] {
                let fit = kind == "tuned" ? tuned[block] : nil
                guard kind == "raw" || fit != nil else { continue }
                let readout = LogitLensReadout(block: block, map: fit?.map)
                if let reason = readout.refusal(for: arch) {
                    say("\(kind) lens at block \(block) not built: \(reason)")
                    continue
                }
                let name = "\(kind).block\(block)"
                let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                               logitLens: readout)
                network.commandQueue.label = "LogitLensCLI.\(name)"
                let baseCount = network.trainableVariables.count + network.bnRunningStatsVariables.count
                guard file.weights.count >= baseCount else {
                    throw AblationError.passFailed("\(name): the model holds \(file.weights.count) tensors, fewer than \(baseCount)")
                }
                try runBlocking { try await network.loadWeights(Array(file.weights.prefix(baseCount))) }
                let record = try AblationMapCLI.scoredRecord(network: ChessMPSNetwork(analysisNetwork: network), probes: probes,
                                                             boards: boards, classes: classes, chunk: chunk, label: name)
                try AblationMapCLI.writeRecord(record, to: outURL.appendingPathComponent("\(name).bin"))
                lenses.append(ScoredLens(name: name, kind: kind, block: block, record: record, fit: fit))
                say(String(format: "%@: %d of %d solved (%.0f s)", name, record.solved.reduce(0) { $0 + Int($1) },
                           probes.count, Date().timeIntervalSince(started)))
            }
        }
        return lenses
    }

    /// Every block's tuned lens from `statsURL`, and the statistics'
    /// reference: F3 statistics of the model whose file hash is
    /// `fileSHA256`, or a paired pass (`--activation-pair-stats`) one of whose
    /// two models it is (its own sites' block, `A:` / `B:` names; the pair's
    /// rows are the same sample's, so the within-model products are the
    /// single-model statistics' own).
    static func tunedLenses(statsURL: URL, fileSHA256: String, arch: NetworkArchitecture) throws
        -> (fits: [Int: TunedFit], reference: [String: Any]) {
        let stored = try ActivationStatsFile.read(folder: statsURL)
        guard let model = stored.manifest.models.first(where: { $0.fileSHA256 == fileSHA256 }) else {
            throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) holds statistics of another model")
        }
        let prefix: String
        switch stored.manifest.kind {
        case "single": prefix = ""
        case "pair": prefix = "\(model.role):"
        default: throw ActivationStatistics.StatisticsError.shape("statistics of kind '\(stored.manifest.kind)'")
        }
        let train = try RepresentationSimilarityCLI.gram(stored, "gram_square", fold: .train)
        let validation = try RepresentationSimilarityCLI.gram(stored, "gram_square", fold: .validation)
        let target = LogitLensReadout.targetSite(for: arch).description
        guard let targetColumns = RepresentationSimilarity.columns(of: prefix + target, in: stored.manifest.squareLayout) else {
            throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) holds no \(target)")
        }
        var fits: [Int: TunedFit] = [:]
        for block in arch.expandedBlocks.indices {
            let source = AblationSiteID.blockState(block: block).description
            guard let sourceColumns = RepresentationSimilarity.columns(of: prefix + source, in: stored.manifest.squareLayout) else {
                throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) holds no \(source)")
            }
            fits[block] = try fitTunedLens(train: train, validation: validation, features: sourceColumns.features,
                                           targets: targetColumns.features)
        }
        let reference: [String: Any] = [
            "path": statsURL.path, "kind": stored.manifest.kind, "role": model.role,
            "data_sha256": stored.manifest.dataSHA256, "build": stored.manifest.build,
            "git": stored.manifest.git, "target_site": target, "rows": "position_square", "train_rows": train.rows,
            "validation_rows": validation.rows]
        return (fits, reference)
    }

    /// The summary's provenance and the production / last-block check.
    static func summaryHeader(modelURL: URL, identity: AblationRunFolder.ModelIdentity, battery: ProbeModelCLI.ProbeBattery,
                              arch: NetworkArchitecture, production: AblationPassRecord, lastDifferences: Int,
                              lastMaxNLL: Double, lastWithinTolerance: Bool) -> [String: Any] {
        var summary: [String: Any] = ["schema": schema, "kind": "logit_lens", "build": BuildInfo.buildNumber,
                                      "git": BuildInfo.gitHash, "blocks": arch.expandedBlocks.count]
        summary["model"] = ["path": modelURL.path, "model_id": identity.modelID, "file_sha256": identity.fileSHA256]
        summary["set"] = ["label": battery.label, "fingerprint_sha256": battery.testSet.fingerprintSHA256,
                          "puzzles": battery.testSet.probes.count] as [String: Any]
        summary["tail"] = tailDescription(arch)
        summary["production"] = recordSummary(production)
        summary["last_block_raw_vs_production"] = ["solve_differences": lastDifferences, "max_abs_nll_difference": lastMaxNLL,
                                                   "within_tolerance": lastWithinTolerance] as [String: Any]
        return summary
    }

    /// Each lens's summary, and per kind the themes' first block at median
    /// rank 1.
    static func addLenses(_ lenses: [ScoredLens], to summary: inout [String: Any], battery: ProbeModelCLI.ProbeBattery,
                          lastBlock: Int) {
        summary["lenses"] = lenses.map { lensSummary($0.name, kind: $0.kind, block: $0.block, record: $0.record, fit: $0.fit,
                                                     lastBlock: lastBlock) }
        let themes = puzzleThemes(battery)
        for kind in ["raw", "tuned"] {
            let ordered = lenses.filter { $0.kind == kind }.sorted { $0.block < $1.block }
            guard !ordered.isEmpty else { continue }
            summary["themes_\(kind)"] = firstRankOneDepth(themes: themes, lenses: ordered.map { ($0.block, $0.record) })
        }
    }

    /// One lens's summary: its record's, plus the tuned fit's.
    static func lensSummary(_ name: String, kind: String, block: Int, record: AblationPassRecord, fit: TunedFit?,
                            lastBlock: Int) -> [String: Any] {
        var entry = recordSummary(record)
        entry["name"] = name
        entry["kind"] = kind
        entry["block"] = block
        if let fit {
            var fitEntry: [String: Any] = ["lambda": fit.lambda, "lambda_relative": fit.lambdaRelative,
                                           "validation_sse_by_lambda": fit.validationErrorsByLambda]
            fitEntry["validation_r2"] = fit.validationR2.map { $0 as Any } ?? NSNull()
            fitEntry["max_abs_weight_minus_identity"] = block == lastBlock ? maxIdentityDeviation(fit.map) as Any : NSNull()
            entry["fit"] = fitEntry
        }
        return entry
    }

    /// What the tail runs, for the record.
    static func tailDescription(_ arch: NetworkArchitecture) -> [String: Any] {
        ["tower_end_bn": arch.hasTowerEndBN, "tower_end_activation": arch.hasTowerEndBN ? arch.towerEndActivation.rawValue : "none",
         "feature_skip_to_policy": arch.featureSkipEnabled && arch.featureSkipToPolicyHead]
    }

    static func maxIdentityDeviation(_ map: LogitLensReadout.Map) -> Double {
        var worst = 0.0
        for o in 0..<map.outputs {
            for i in 0..<map.inputs {
                worst = max(worst, abs(Double(map.weight[o * map.inputs + i]) - (o == i ? 1 : 0)))
            }
        }
        return worst
    }

    static func recordSummary(_ record: AblationPassRecord) -> [String: Any] {
        let ranks = record.rank.map(Int.init).sorted()
        let n = ranks.count
        let median = n == 0 ? 0 : (n % 2 == 1 ? Double(ranks[n / 2]) : Double(ranks[n / 2 - 1] + ranks[n / 2]) / 2)
        return ["solved": record.solved.reduce(0) { $0 + Int($1) }, "median_rank": median,
                "mean_rank": n == 0 ? 0 : Double(ranks.reduce(0, +)) / Double(n),
                "rank_one_fraction": n == 0 ? 0 : Double(ranks.filter { $0 == 1 }.count) / Double(n),
                "mean_nll": record.nll.isEmpty ? 0 : record.nll.reduce(0.0) { $0 + Double($1) } / Double(record.nll.count)]
    }

    /// Each puzzle's theme tags (the set's `all_themes`, else its theme).
    static func puzzleThemes(_ battery: ProbeModelCLI.ProbeBattery) -> [[String]] {
        battery.testSet.probes.map { probe in
            guard let metadata = battery.puzzleMetadata[probe.name] else { return [] }
            return metadata.allThemes ?? metadata.theme.split(separator: " ").map(String.init)
        }
    }

    /// Per theme: puzzles, the median rank at each depth, and the first
    /// depth (block) whose median rank is 1 (nil when none is). A theme under
    /// `AblationSummary.minimumCellPuzzles` shows its count only (ST4).
    static func firstRankOneDepth(themes: [[String]], lenses: [(block: Int, record: AblationPassRecord)]) -> [[String: Any]] {
        var members: [String: [Int]] = [:]
        for (index, tags) in themes.enumerated() { for tag in Set(tags) { members[tag, default: []].append(index) } }
        return members.keys.sorted().compactMap { tag -> [String: Any]? in
            guard let indices = members[tag] else { return nil }
            guard indices.count >= AblationSummary.minimumCellPuzzles else { return ["theme": tag, "puzzles": indices.count] }
            let medians = lenses.map { lens -> Double in
                let ranks = indices.map { Int(lens.record.rank[$0]) }.sorted()
                let n = ranks.count
                return n % 2 == 1 ? Double(ranks[n / 2]) : Double(ranks[n / 2 - 1] + ranks[n / 2]) / 2
            }
            let first = zip(lenses, medians).first { $0.1 <= 1 }?.0.block
            return ["theme": tag, "puzzles": indices.count, "median_rank_by_block": medians,
                    "blocks": lenses.map(\.block), "first_block_median_rank_one": first.map { $0 as Any } ?? NSNull()]
        }
    }
}
