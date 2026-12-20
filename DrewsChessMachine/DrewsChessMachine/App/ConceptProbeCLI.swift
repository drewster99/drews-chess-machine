import Accelerate
import CryptoKit
import Foundation

/// `--concept-probes <model> --activation-sample-file <file> --activation-stats-folder <F3 folder>
/// --concept-seed <n> --concept-out <new folder>`: A3's probes and their
/// controls (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "A3 / A4 /
/// A8"; the rules are `ConceptProbe`'s), F3's second pass.
///
/// One pass over the sample per site, through that site's readback network
/// (`ActivationReadbackNetworks`, the same networks as the statistics), in
/// the statistics' own chunks and fold order:
///
/// 1. **Train and validation chunks** accumulate a Gram matrix per fold over
///    the site's rows (F3's own row builder: constant, features, squared
///    norm, the board labels) plus the control task's labels.
/// 2. **Replay check.** Each fold's matrix must equal the F3 statistics'
///    matrix on the shared columns (relative 1e-9 of the entries' scale),
///    so the probes read the values the statistics hold and the statistics'
///    readback agreement covers them. A difference refuses the site.
/// 3. **Fit.** Every label and every control label of the site: a ridge
///    probe on the train fold at each penalty of `RidgeFit.relativeLambdaGrid`,
///    the one with the least validation error kept.
/// 4. **Test chunks** score every probe on every test row: R² and mean
///    absolute error for every label; AUROC, average precision and the
///    prevalence for binary ones; the control's scores beside them.
///
/// Output: `manifest.json` and `probes.json` (per site and label: the λ
/// chosen, the validation errors of the grid, test metrics of the probe and of
/// its control, selectivity, the weights and intercept).
///
/// Exit status: 0 done; 145 usage; 146 model, sample or statistics
/// unusable; 147 output unusable; 148 a pass failed; 149 the replay check
/// failed.
enum ConceptProbeCLI {
    static let flag = "--concept-probes"
    static let seedFlag = "--concept-seed"
    static let outFlag = "--concept-out"
    static let schema = 1
    /// The replay check's tolerance, relative to √(G_ii·G_jj) of the entry.
    static let replayRelativeTolerance = 1e-9
    static let controlStreamName = "concept_probe.control"

    /// The command's exit statuses (the type doc lists them).
    enum ExitCode: Int32 {
        case usage = 145
        case inputUnusable = 146
        case outputUnusable = 147
        case passFailed = 148
        case replayFailed = 149
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[CONCEPT] " + message + "\n").utf8))
        SessionLogger.shared.log("[CONCEPT] " + message)
    }

    /// Never returns when the command is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let modelURL: URL, sampleURL: URL, statsURL: URL, outURL: URL
        let seed: UInt64
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: flag, valueFlags: [
                flag, ActivationStatsCLI.sampleFileFlag, ActivationStatsCLI.statsFolderFlag, seedFlag, outFlag])
            modelURL = try arguments.url(flag)
            sampleURL = try arguments.url(ActivationStatsCLI.sampleFileFlag)
            statsURL = try arguments.url(ActivationStatsCLI.statsFolderFlag)
            outURL = try arguments.url(outFlag)
            let seedText = try arguments.required(seedFlag)
            guard let parsed = UInt64(strictDecimal: seedText) else {
                throw InsightCLIArguments.UsageError(message: "\(seedFlag) is a decimal UInt64, not '\(seedText)'")
            }
            seed = parsed
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            try run(modelURL: modelURL, sampleURL: sampleURL, statsURL: statsURL, outURL: outURL, seed: seed)
        } catch let failure as Failure {
            fail("error: \(failure.message)", code: failure.code)
        } catch {
            fail("error: \(error.localizedDescription)", code: .passFailed)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// A refusal or failure of the probes, with the exit status it ends the
    /// command with.
    struct Failure: Error, LocalizedError {
        let message: String
        let code: ExitCode

        var errorDescription: String? { message }
    }

    /// The probes of the model at `modelURL` over the sample at `sampleURL`,
    /// checked against the F3 statistics at `statsURL`, written to `outURL`
    /// (`manifest.json`, `probes.json`), which must not exist. The one path
    /// the command runs; throws a `Failure` naming the exit status for every
    /// refusal, and writes nothing unless every site passed. Blocks on the
    /// GPU: call it from a thread outside Swift concurrency.
    static func run(modelURL: URL, sampleURL: URL, statsURL: URL, outURL: URL, seed: UInt64) throws {
        let outExists: Bool
        do {
            outExists = try FileSafety.existingItem(at: outURL) != nil
        } catch {
            throw Failure(message: "\(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        guard !outExists else {
            throw Failure(message: "\(outURL.path) exists; probes are written to a new folder", code: .outputUnusable)
        }
        let started = Date()
        let inputs: Inputs
        do {
            inputs = try Inputs.open(modelURL: modelURL, sampleURL: sampleURL, statsURL: statsURL)
        } catch {
            throw Failure(message: error.localizedDescription, code: .inputUnusable)
        }
        let networks: ActivationReadbackNetworks
        do {
            // Every site of the model (the statistics' own catalog), so an
            // edited manifest cannot drop a site (the input-only control) or
            // all of them.
            networks = try ActivationReadbackNetworks(file: inputs.file, sites: nil, label: "ConceptProbeCLI.readback")
        } catch {
            throw Failure(message: "readback networks: \(error.localizedDescription)", code: .passFailed)
        }
        let catalog = networks.sites.map { "\($0.id)/\($0.unitCount)/\($0.squaresPerUnit)" }
        let recorded = inputs.stored.manifest.sites.map { "\($0.site)/\($0.units)/\($0.squares)" }
        guard catalog == recorded else {
            throw Failure(message: "the statistics' sites (\(recorded.count)) are not the model's catalog (\(catalog.count))",
                          code: .inputUnusable)
        }
        say("\(inputs.positions.count) positions; labels and the control task (seed \(seed))")
        let labels: BoardLabels
        do {
            labels = try BoardLabels.make(inputs.positions, seed: seed)
        } catch {
            throw Failure(message: "board labels: \(error.localizedDescription)", code: .inputUnusable)
        }
        var siteResults: [[String: Any]] = []
        var replay: [[String: Any]] = []
        for site in networks.sites {
            let siteStarted = Date()
            do {
                let outcome = try probeSite(site, networks: networks, inputs: inputs, labels: labels)
                siteResults.append(outcome.result)
                replay.append(outcome.replay)
                say(String(format: "%@ done (%.0f s; %.0f s total)", site.id.description,
                           Date().timeIntervalSince(siteStarted), Date().timeIntervalSince(started)))
            } catch let error as ReplayMismatch {
                throw Failure(message: "\(site.id): \(error.message); nothing was written", code: .replayFailed)
            } catch {
                throw Failure(message: "\(site.id): \(error.localizedDescription)", code: .passFailed)
            }
        }
        let manifest: [String: Any] = [
            "schema": schema, "kind": "concept_probes", "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash,
            "model": ["path": modelURL.path, "model_id": inputs.identity.modelID, "file_sha256": inputs.identity.fileSHA256],
            "sample": ["path": sampleURL.path, "sha256": inputs.sampleSHA256, "positions": inputs.positions.count],
            "statistics": ["path": statsURL.path, "data_sha256": inputs.stored.manifest.dataSHA256,
                           "build": inputs.stored.manifest.build, "git": inputs.stored.manifest.git,
                           "chunk_positions": inputs.stored.manifest.chunkPositions],
            "control": ["seed": String(seed), "stream": DCMStream.probe(name: controlStreamName, trainerStep: 0).name,
                        "stream_derivation": DCMRandomStreams.derivationVersion,
                        "square_labels": "permuted within (fold, encoder square, piece state)",
                        "position_labels": "permuted within fold"],
            "lambda_grid_relative": RidgeFit.relativeLambdaGrid,
            "replay_check": ["relative_tolerance": replayRelativeTolerance, "sites": replay] as [String: Any],
            "readback_difference_allowed": inputs.stored.manifest.agreements.filter(\.differenceAllowed).flatMap(\.sites),
            "seconds": Date().timeIntervalSince(started),
        ]
        do {
            _ = try FileSafety.createNewDirectory(at: outURL)
            _ = try FileSafety.writeNewFile(try JSONSerialization.data(withJSONObject: ["sites": siteResults], options: [.sortedKeys]),
                                            at: outURL.appendingPathComponent("probes.json"))
            _ = try FileSafety.writeNewFile(try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys, .prettyPrinted]),
                                            at: outURL.appendingPathComponent("manifest.json"))
        } catch {
            throw Failure(message: "\(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.0f s: %@", Date().timeIntervalSince(started), outURL.path))
    }

    /// The model, sample and statistics, checked against one another.
    struct Inputs {
        let file: ModelCheckpointFile
        let identity: AblationRunFolder.ModelIdentity
        let sampleSHA256: String
        let positions: [ActivationSample.Position]
        let stored: ActivationStatsFile.Stored

        static func open(modelURL: URL, sampleURL: URL, statsURL: URL) throws -> Inputs {
            let (file, identity) = try AblationRunFolder.loadModel(at: modelURL)
            let (sample, sampleSHA256) = try ActivationSample.read(at: sampleURL)
            let positions = try sample.positions()
            let stored = try ActivationStatsFile.read(folder: statsURL)
            let manifest = stored.manifest
            guard manifest.kind == "single", manifest.models.first?.fileSHA256 == identity.fileSHA256 else {
                throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) holds statistics of another model")
            }
            guard manifest.sample.sha256 == sampleSHA256, manifest.sample.positions == positions.count else {
                throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) was taken over another sample")
            }
            // Every fold present, and split as the statistics split it: a
            // probe needs train to fit, validation to choose λ, test to score.
            for fold in ActivationSample.Fold.allCases {
                let count = positions.filter { $0.fold == fold }.count
                guard count > 0, manifest.sample.folds[fold.rawValue]?.positions == count,
                      manifest.sample.folds[fold.rawValue]?.digest == sample.foldDigest(fold) else {
                    throw ActivationStatistics.StatisticsError.shape("fold \(fold.rawValue) is empty or split otherwise than "
                        + "in \(statsURL.path)")
                }
            }
            guard manifest.squareLabels == ActivationConceptLabels.squareNames,
                  manifest.globalLabels == ActivationConceptLabels.globalNames else {
                throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) holds other board labels than this build's")
            }
            guard (1...8_192).contains(manifest.chunkPositions) else {
                throw ActivationStatistics.StatisticsError.shape("\(statsURL.path) records chunk \(manifest.chunkPositions)")
            }
            // Every site's readback agreement was validated by
            // `ActivationStatsFile.read`, the one place it is checked.
            return Inputs(file: file, identity: identity, sampleSHA256: sampleSHA256, positions: positions, stored: stored)
        }
    }

    /// Every position's board labels and the control task's.
    struct BoardLabels {
        /// `positions × 64 × squareCount`, 0/1.
        let square: [UInt8]
        let squareControl: [UInt8]
        /// `positions × globalCount`.
        let global: [Double]
        let globalControl: [Double]
        let squareCount: Int
        let globalCount: Int

        static func make(_ positions: [ActivationSample.Position], seed: UInt64) throws -> BoardLabels {
            let squareCount = ActivationConceptLabels.squareNames.count
            let globalCount = ActivationConceptLabels.globalNames.count
            var square = [UInt8](repeating: 0, count: positions.count * 64 * squareCount)
            var global = [Double](repeating: 0, count: positions.count * globalCount)
            var states = [UInt8](repeating: 0, count: positions.count * 64)
            for (p, position) in positions.enumerated() {
                let labels = try BoardConceptLabels(position.state)
                for (offset, value) in ActivationConceptLabels.squareValues(labels).enumerated() {
                    square[p * 64 * squareCount + offset] = value > 0.5 ? 1 : 0
                }
                for (offset, value) in ActivationConceptLabels.globalValues(labels).enumerated() {
                    global[p * globalCount + offset] = value
                }
                for (s, state) in ActivationNeighbourhood.encoderFrameStates(position.state).enumerated() {
                    states[p * 64 + s] = state
                }
            }
            var random = DCMRandomStreams(masterSeed: seed).generator(.probe(name: controlStreamName, trainerStep: 0))
            let folds = positions.map(\.fold)
            let squareControl = ConceptProbe.controlSquareLabels(square, labelCount: squareCount, folds: folds,
                                                                 states: states, random: &random)
            let globalControl = ConceptProbe.controlGlobalLabels(global, labelCount: globalCount, folds: folds, random: &random)
            return BoardLabels(square: square, squareControl: squareControl, global: global, globalControl: globalControl,
                               squareCount: squareCount, globalCount: globalCount)
        }
    }

    struct ReplayMismatch: Error {
        let message: String
    }

    /// One row kind of one site: its local layout (F3's row builder for the
    /// one site, labels included) followed by the control labels.
    private struct RowSpace {
        let kind: RepresentationSimilarity.RowKind
        let accumulator: ActivationStatsAccumulator
        let labelCount: Int
        var layout: ActivationFeatureLayout {
            kind == .positionSquare ? accumulator.squareLayout : accumulator.positionLayout
        }
        var baseDimension: Int { layout.dimension }
        var dimension: Int { baseDimension + labelCount }
        var labelNames: [String] {
            kind == .positionSquare ? ActivationConceptLabels.squareNames : ActivationConceptLabels.globalNames
        }

        func featureColumns(site: String) throws -> [Int] {
            guard let block = layout.block(.site, site) else {
                throw ActivationStatistics.StatisticsError.shape("\(site) is not in its own layout")
            }
            return Array(block.offset..<(block.offset + block.width))
        }

        func labelColumns() throws -> [Int] {
            try labelNames.map { name in
                guard let block = layout.block(.label, name) else {
                    throw ActivationStatistics.StatisticsError.shape("no label column \(name)")
                }
                return block.offset
            }
        }

        var controlColumns: [Int] { (0..<labelCount).map { baseDimension + $0 } }
    }

    /// The site's probes (see the type doc), and its replay check.
    private static func probeSite(_ site: AblationReadbackSite, networks: ActivationReadbackNetworks, inputs: Inputs,
                                  labels: BoardLabels) throws -> (result: [String: Any], replay: [String: Any]) {
        let name = site.id.description
        let spec = ActivationStatsAccumulator.SiteSpec(name: name, units: site.unitCount, squares: site.squaresPerUnit)
        let accumulator = ActivationStatsAccumulator(sites: [spec], withLabels: true, withMoments: false)
        var spaces: [RowSpace] = [RowSpace(kind: .position, accumulator: accumulator, labelCount: labels.globalCount)]
        if spec.hasSquares {
            spaces.insert(RowSpace(kind: .positionSquare, accumulator: accumulator, labelCount: labels.squareCount), at: 0)
        }
        var grams: [RepresentationSimilarity.RowKind: [ActivationSample.Fold: ActivationGram]] = [:]
        for space in spaces {
            grams[space.kind] = Dictionary(uniqueKeysWithValues: ActivationSample.Fold.allCases.map {
                ($0, ActivationGram(dimension: space.dimension))
            })
        }
        var fits: [RepresentationSimilarity.RowKind: (real: [(fit: RidgeFit, validationErrors: [Double])],
                                                      control: [(fit: RidgeFit, validationErrors: [Double])])] = [:]
        var testScores: [RepresentationSimilarity.RowKind: TestScores] = [:]
        let encoding = inputs.file.architecture.inputEncoding
        for (fold, indices) in ActivationStatsCLI.foldChunks(inputs.positions, chunk: inputs.stored.manifest.chunkPositions) {
            try autoreleasepool {
                let values = try networks.read(site: site.id, boards: ActivationStatsCLI.planes(inputs.positions, indices, encoding: encoding),
                                               count: indices.count)
                if fold == .test, fits.isEmpty {
                    for space in spaces {
                        guard let train = grams[space.kind]?[.train], let validation = grams[space.kind]?[.validation] else { continue }
                        let trainSums = try GramSums(dimension: train.dimension, matrix: train.matrix)
                        let validationSums = try GramSums(dimension: validation.dimension, matrix: validation.matrix)
                        let features = try space.featureColumns(site: name)
                        fits[space.kind] = (
                            try RidgeFit.select(train: trainSums, validation: validationSums, features: features,
                                                targets: try space.labelColumns()),
                            try RidgeFit.select(train: trainSums, validation: validationSums, features: features,
                                                targets: space.controlColumns))
                        testScores[space.kind] = TestScores(labels: space.labelCount)
                    }
                }
                for space in spaces {
                    try addChunk(space: space, site: name, values: values, indices: indices, labels: labels,
                                 gram: grams[space.kind]?[fold], fit: fold == .test ? fits[space.kind] : nil,
                                 scores: &testScores[space.kind])
                }
            }
        }
        let replay = try replayCheck(site: name, spaces: spaces, grams: grams, stored: inputs.stored)
        var result: [String: Any] = ["site": name, "units": site.unitCount, "squares": site.squaresPerUnit]
        for space in spaces {
            guard let fit = fits[space.kind], let scores = testScores[space.kind],
                  let train = grams[space.kind]?[.train] else { continue }
            let scale = RidgeFit.penaltyScale(try GramSums(dimension: train.dimension, matrix: train.matrix),
                                              features: try space.featureColumns(site: name))
            var rows: [[String: Any]] = []
            for (index, labelName) in space.labelNames.enumerated() {
                let binary = space.kind == .positionSquare || ConceptProbe.isBinary(globalLabel: index)
                let real = ConceptProbe.metrics(scores: scores.real[index], labels: scores.truth[index], binary: binary)
                let control = ConceptProbe.metrics(scores: scores.control[index], labels: scores.controlTruth[index], binary: binary)
                let controlIsLabel = space.kind == .positionSquare && index < ConceptProbe.pieceStateLabelCount
                func selectivity(_ a: Double?, _ b: Double?) -> Any {
                    guard let a, let b else { return NSNull() }
                    return a - b
                }
                rows.append([
                    "label": labelName, "binary": binary,
                    "lambda": fit.real[index].fit.lambda, "lambda_relative": fit.real[index].fit.lambda / scale,
                    "validation_sse_by_lambda": fit.real[index].validationErrors,
                    "test": try jsonObject(real), "control": try jsonObject(control),
                    "control_lambda": fit.control[index].fit.lambda,
                    "control_is_label": controlIsLabel,
                    "selectivity_auroc": selectivity(real.auroc, control.auroc),
                    "selectivity_r2": selectivity(real.r2, control.r2),
                    "weights": fit.real[index].fit.weights, "intercept": fit.real[index].fit.intercepts[0],
                ])
            }
            result[space.kind == .positionSquare ? "square_labels" : "position_labels"] = rows
        }
        return (result, replay)
    }

    private static func jsonObject(_ metrics: ConceptProbe.Metrics) throws -> Any {
        try JSONSerialization.jsonObject(with: JSONEncoder().encode(metrics))
    }

    /// The test fold's probe scores and truths, per label.
    private struct TestScores {
        var real: [[Float]]
        var control: [[Float]]
        var truth: [[Float]]
        var controlTruth: [[Float]]

        init(labels: Int) {
            real = Array(repeating: [], count: labels)
            control = Array(repeating: [], count: labels)
            truth = Array(repeating: [], count: labels)
            controlTruth = Array(repeating: [], count: labels)
        }
    }

    /// Adds one chunk's rows of `space` to `gram`, and on the test fold
    /// scores them with `fit`.
    private static func addChunk(space: RowSpace, site: String, values: [Float], indices: [Int], labels: BoardLabels,
                                 gram: ActivationGram?, fit: (real: [(fit: RidgeFit, validationErrors: [Double])],
                                                               control: [(fit: RidgeFit, validationErrors: [Double])])?,
                                 scores: inout TestScores?) throws {
        guard let gram else { throw ActivationStatistics.StatisticsError.shape("no Gram matrix for \(site)") }
        let perBatch = space.kind == .positionSquare ? ActivationStatsRun.gramPositionsPerBatch : indices.count
        var first = 0
        while first < indices.count {
            let last = min(first + perBatch, indices.count)
            let batch = Array(indices[first..<last])
            let rowsPerPosition = space.kind == .positionSquare ? 64 : 1
            let n = batch.count * rowsPerPosition
            // F3's own row builder for the site (constant, features, norm,
            // labels), then the control labels.
            let base: [Double]
            let elements = space.accumulator.sites[0].units * space.accumulator.sites[0].squares
            let slice = Array(values[(first * elements)..<(last * elements)])
            if space.kind == .positionSquare {
                let squareLabels = batch.map { p in
                    (0..<(64 * labels.squareCount)).map { Double(labels.square[p * 64 * labels.squareCount + $0]) }
                }
                base = try space.accumulator.squareRows(values: [site: slice], positions: 0..<batch.count, labels: squareLabels)
            } else {
                let globalLabels = batch.map { p in Array(labels.global[(p * labels.globalCount)..<((p + 1) * labels.globalCount)]) }
                base = try space.accumulator.positionRows(values: [site: slice], count: batch.count, labels: globalLabels)
            }
            var rows = base + [Double](repeating: 0, count: space.labelCount * n)
            for (j, p) in batch.enumerated() {
                for r in 0..<rowsPerPosition {
                    for label in 0..<space.labelCount {
                        let value = space.kind == .positionSquare
                            ? Double(labels.squareControl[(p * 64 + r) * labels.squareCount + label])
                            : labels.globalControl[p * labels.globalCount + label]
                        rows[(space.baseDimension + label) * n + j * rowsPerPosition + r] = value
                    }
                }
            }
            try rows.withUnsafeBufferPointer { try gram.add(featureMajor: $0, rows: n) }
            if let fit {
                try score(rows: rows, n: n, space: space, site: site, fit: fit, scores: &scores)
            }
            first = last
        }
    }

    /// Every probe's score on `n` feature-major rows (one matrix product per
    /// kind), appended with the truths.
    private static func score(rows: [Double], n: Int, space: RowSpace, site: String,
                              fit: (real: [(fit: RidgeFit, validationErrors: [Double])],
                                    control: [(fit: RidgeFit, validationErrors: [Double])]),
                              scores: inout TestScores?) throws {
        guard scores != nil else { throw ActivationStatistics.StatisticsError.shape("no test scores for \(site)") }
        let features = try space.featureColumns(site: site)
        let labelColumns = try space.labelColumns()
        let p = features.count
        // The features' rows, contiguous (they are one block of the layout).
        guard let firstFeature = features.first else { return }
        for (kind, probes) in [(0, fit.real), (1, fit.control)] {
            let q = probes.count
            var weights = [Double](repeating: 0, count: q * p)
            for (t, probe) in probes.enumerated() {
                for f in 0..<p { weights[t * p + f] = probe.fit.weights[f] }
            }
            var product = [Double](repeating: 0, count: q * n)
            rows.withUnsafeBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                vDSP_mmulD(weights, 1, base + firstFeature * n, 1, &product, 1, vDSP_Length(q), vDSP_Length(n), vDSP_Length(p))
            }
            for t in 0..<q {
                let intercept = probes[t].fit.intercepts[0]
                let column = kind == 0 ? labelColumns[t] : space.controlColumns[t]
                var predicted = [Float](repeating: 0, count: n)
                var truth = [Float](repeating: 0, count: n)
                for r in 0..<n {
                    predicted[r] = Float(product[t * n + r] + intercept)
                    truth[r] = Float(rows[column * n + r])
                }
                // Appended in place (optional chaining mutates the stored
                // arrays; a copy would duplicate the growing test fold).
                if kind == 0 {
                    scores?.real[t] += predicted
                    scores?.truth[t] += truth
                } else {
                    scores?.control[t] += predicted
                    scores?.controlTruth[t] += truth
                }
            }
        }
    }

    /// Each fold's Gram matrix of the site against the statistics' (every
    /// shared column: constant, features, norm, labels).
    private static func replayCheck(site: String, spaces: [RowSpace],
                                    grams: [RepresentationSimilarity.RowKind: [ActivationSample.Fold: ActivationGram]],
                                    stored: ActivationStatsFile.Stored) throws -> [String: Any] {
        var worst = 0.0
        for space in spaces {
            let storedLayout = space.kind == .positionSquare ? stored.manifest.squareLayout : stored.manifest.positionLayout
            // Local column → stored column, by block kind and name.
            var mapping: [(local: Int, stored: Int)] = []
            for block in space.layout.blocks {
                guard let other = storedLayout.block(block.kind, block.name), other.width == block.width else {
                    throw ReplayMismatch(message: "the statistics' \(space.kind.rawValue) layout lacks \(block.kind.rawValue) \(block.name)")
                }
                for k in 0..<block.width { mapping.append((block.offset + k, other.offset + k)) }
            }
            for fold in ActivationSample.Fold.allCases {
                guard let local = grams[space.kind]?[fold] else { continue }
                let storedGram = try RepresentationSimilarityCLI.gram(
                    stored, space.kind == .positionSquare ? "gram_square" : "gram_position", fold: fold)
                for (i, si) in mapping {
                    for (j, sj) in mapping {
                        let a = local.entry(i, j), b = storedGram.entry(si, sj)
                        let scale = (abs(storedGram.entry(si, si)) * abs(storedGram.entry(sj, sj))).squareRoot()
                        let relative = abs(a - b) / max(scale, Double.leastNormalMagnitude)
                        worst = max(worst, relative)
                        guard relative <= replayRelativeTolerance else {
                            throw ReplayMismatch(message: "fold \(fold.rawValue) \(space.kind.rawValue) entry (\(i), \(j)) is "
                                + "\(a), the statistics hold \(b) (relative \(relative))")
                        }
                    }
                }
            }
        }
        return ["site": site, "max_relative_difference": worst]
    }
}
