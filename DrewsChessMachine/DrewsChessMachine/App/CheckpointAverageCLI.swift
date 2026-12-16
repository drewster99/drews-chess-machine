import CryptoKit
import Darwin
import Foundation

/// `--average-checkpoints`: the weight average of consecutive checkpoints of a
/// frozen list, with its batch-norm running statistics recalibrated, written
/// as a normal model file (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// B2).
///
/// ```
/// DrewsChessMachine --average-checkpoints --checkpoint-list <checkpoints.json> --average-steps <s1,s2,…>
///     --calibration-corpus <id or folder> [--calibration-positions 16384] --average-out <new file>
/// ```
///
/// Every trainable tensor is the mean of the listed files' (summed in Float64,
/// so k copies of one file average back to it bit for bit). Averaged weights
/// do not match averaged statistics, so the running statistics are then
/// recalibrated (`CheckpointAverage.calibrate`): the true per-channel mean and
/// variance of each batch norm's input over the calibration sample (one
/// position per game, seeded), layer by layer in build order so each layer is
/// measured on the network its earlier layers have already been recalibrated
/// into — what training-mode batch statistics over the whole sample at once
/// would give, without that batch on the GPU. The calibration changes the
/// running statistics only; the trainables are checked bit-identical after it.
///
/// The file is written like `--derive-model`'s: a new model ID, its lineage a
/// derivation of the highest-step source (`LineageTracker.untrainedCopyRecord`)
/// whose record names every source file, its SHA-256 and step and the
/// calibration sample, and its own test-set results.
///
/// Exit status: 0 done; 190 usage; 191 list or sources unusable; 192 output
/// unusable; 193 calibration corpus unusable; 194 network failure.
enum CheckpointAverageCLI {
    static let flag = "--average-checkpoints"
    static let stepsFlag = "--average-steps"
    static let corpusFlag = "--calibration-corpus"
    static let positionsFlag = "--calibration-positions"
    static let outFlag = "--average-out"
    static let defaultPositions = 16_384
    static let creator = "average-checkpoints"
    /// The calibration sample's seed (one position per game).
    static let calibrationSeed: UInt64 = 0x4341_4C49_4252_0001  // "CALIBR"

    private enum ExitCode: Int32 {
        case usage = 190
        case sourcesUnusable = 191
        case outputUnusable = 192
        case corpusUnusable = 193
        case networkFailed = 194
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[AVERAGE] " + message + "\n").utf8))
        SessionLogger.shared.log("[AVERAGE] " + message)
    }

    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let arguments: InsightCLIArguments
        let steps: [Int]
        let positions: Int
        let outURL: URL
        do {
            arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [CheckpointHistoryCLI.listFlag, stepsFlag, corpusFlag, positionsFlag, outFlag], switchFlags: [flag])
            steps = try arguments.intList(stepsFlag)
            guard Set(steps).count == steps.count, !steps.isEmpty else {
                throw InsightCLIArguments.UsageError(message: "\(stepsFlag) names a step twice or none")
            }
            positions = try arguments.positiveInt(positionsFlag, defaultValue: defaultPositions)
            outURL = try arguments.url(outFlag)
            _ = try arguments.required(corpusFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        guard !FileManager.default.fileExists(atPath: outURL.path) else {
            fail("error: \(outFlag) \(outURL.path) exists; refusing to overwrite", code: .outputUnusable)
        }

        // The sources, each still the listed file.
        let listed: (list: CheckpointList, sha256: String)
        var sources: [(entry: CheckpointList.Entry, file: ModelCheckpointFile)] = []
        do {
            listed = try CheckpointList.read(at: try arguments.url(CheckpointHistoryCLI.listFlag))
            // Consecutive checkpoints only: the requested steps must be one
            // unbroken run of the list (its off-grid steps included).
            let positions = try steps.sorted().map { step -> Int in
                guard let index = listed.list.entries.firstIndex(where: { $0.trainerStep == step }) else {
                    throw CheckpointList.ListError.notListed("trainer step \(step)")
                }
                return index
            }
            if let gap = zip(positions, positions.dropFirst()).first(where: { $1 != $0 + 1 }) {
                throw CheckpointList.ListError.notListed("the steps are not consecutive in the list: step "
                    + "\(listed.list.entries[gap.0 + 1].trainerStep) lies between \(listed.list.entries[gap.0].trainerStep) "
                    + "and \(listed.list.entries[gap.1].trainerStep)")
            }
            for index in positions {
                let entry = listed.list.entries[index]
                let (file, identity) = try AblationRunFolder.loadModel(at: URL(fileURLWithPath: entry.path))
                try CheckpointList.requireUnchanged(entry, actualSHA256: identity.fileSHA256)
                sources.append((entry, file))
            }
            // One training run only, whatever the list's schema: a schema-1
            // list recorded no run IDs, so each file's own record decides.
            try CheckpointList.requireOneRun(sources.map { source in
                CheckpointList.Entry(path: source.entry.path, sha256: source.entry.sha256, modelID: source.entry.modelID,
                                     trainerStep: source.entry.trainerStep,
                                     lineageRunID: source.file.safetensorsProvenance?.lineage.record?.run.lineageRunID)
            })
        } catch {
            fail("error: sources: \(error.localizedDescription)", code: .sourcesUnusable)
        }
        guard let newest = sources.last else { fail("error: no sources", code: .usage) }
        let architecture = newest.file.architecture
        // The derivation names the newest source's own format, as
        // `ModelDerivation` does, never this build's.
        guard let newestFormatVersion = newest.file.architectureFormat?.formatVersion else {
            fail("error: \(newest.entry.path) records no architecture format", code: .sourcesUnusable)
        }
        guard sources.allSatisfy({ $0.file.architecture == architecture }) else {
            fail("error: the sources' architectures differ; only one architecture can be averaged", code: .sourcesUnusable)
        }

        // The calibration sample.
        let corpusArgument = arguments.values[corpusFlag] ?? ""
        guard let corpusDirectory = MainActor.assumeIsolated({ DrewsChessMachineApp.resolveCorpusDirectory(corpusArgument) }) else {
            fail("error: \(corpusFlag): no corpus at '\(corpusArgument)'", code: .corpusUnusable)
        }
        let sample: EngramAnalysisPositions
        do {
            sample = try EngramAnalysisPositions.corpus(directory: corpusDirectory, requested: positions, sampleSeed: calibrationSeed)
            guard sample.count == positions else {
                throw CheckpointAverage.AverageError.calibration("the corpus gives \(sample.count) positions, not \(positions)")
            }
        } catch {
            fail("error: \(corpusFlag): \(error.localizedDescription)", code: .corpusUnusable)
        }
        let sampleDigest = AblationRunFolder.referenceIdentity(sample, encoding: architecture.inputEncoding,
                                                              chunkPositions: CheckpointAverage.calibrationChunkPositions).positionsSHA256

        let averaged: [[Float]]
        let calibrated: CheckpointAverage.Calibrated
        do {
            averaged = try CheckpointAverage.average(sources.map(\.file.weights), tensorCount: architecture.weightTensorPlan().count)
            calibrated = try CheckpointAverage.calibrate(weights: averaged, architecture: architecture, sample: sample)
        } catch {
            fail("error: averaging: \(error.localizedDescription)", code: .networkFailed)
        }
        say("averaged \(sources.count) checkpoints (steps \(steps.sorted().map(String.init).joined(separator: ", "))); "
            + "recalibrated \(calibrated.layers) batch norms on \(sample.count) positions; trainables unchanged by calibration")

        // The file.
        let modelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }
        let createdAtUnix = Int64(Date().timeIntervalSince1970)
        do {
            let parent = newest.file.lineageParent
            var arguments: [String: String] = [
                "checkpoint_list_sha256": listed.sha256,
                "steps": steps.sorted().map(String.init).joined(separator: ","),
                "sources": sources.map { "\($0.entry.trainerStep):\($0.entry.modelID):\($0.entry.sha256)" }.joined(separator: ","),
                "calibration_corpus": corpusDirectory.path,
                "calibration_positions": String(sample.count),
                "calibration_seed": String(calibrationSeed),
                "calibration_positions_sha256": sampleDigest,
                "calibration": "per-channel batch-norm input mean and biased variance over the sample, layer by layer",
            ]
            arguments["batch_norm_layers"] = String(calibrated.layers)
            let derivation = ModelDerivation.DerivationRecord(
                modelID: modelID, parentModelID: parent.modelID, sourceFile: URL(fileURLWithPath: newest.entry.path).lastPathComponent,
                sourceSHA256: newest.entry.sha256, sourceFormatVersion: newestFormatVersion,
                createdAtUnix: createdAtUnix, build: "\(BuildInfo.buildNumber) (\(BuildInfo.gitHash)\(BuildInfo.gitDirty ? "*" : ""))",
                operations: [ModelDerivation.OperationRecord(operation: creator, arguments: arguments,
                                                             changedArchitectureFields: [], rewrittenTensors: [])])
            let naming = newest.file.safetensorsProvenance?.lineage.record?.modelNaming ?? .unrecorded
            let lineage = try LineageTracker.untrainedCopyRecord(
                source: parent, derivation: derivation, sourceArchitecture: nil, naming: naming, pathKind: .derive,
                argv: CommandLine.arguments, at: Date(timeIntervalSince1970: TimeInterval(createdAtUnix)))
            let testSets = try ModelTestSetEvaluator.modelFiles.blockingEvaluation(file: outURL.lastPathComponent)(
                calibrated.weights, architecture)
            let data = try SafetensorsModelIO.encode(
                modelID: modelID, createdAtUnix: createdAtUnix,
                metadata: ModelCheckpointMetadata(creator: creator, trainingStep: nil, parentModelID: parent.modelID,
                                                  notes: "average of \(sources.count) checkpoints, batch norms recalibrated"),
                weights: calibrated.weights, architecture: architecture, includesVelocity: false, lineage: lineage,
                testSetResults: testSets)
            _ = try SafetensorsModelIO.decode(data, valueHead: .asStored, source: "averaged output")
            _ = try FileSafety.publishNewFile(data, to: outURL)
        } catch {
            fail("error: writing \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say("wrote \(outURL.path) (model \(modelID))")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }
}

/// The averaging and calibration `--average-checkpoints` runs (pure of the
/// command line, so tests reach them directly).
enum CheckpointAverage {
    static let calibrationChunkPositions = 2_048

    enum AverageError: Error, LocalizedError {
        case shape(String)
        case calibration(String)

        var errorDescription: String? {
            switch self {
            case .shape(let detail): return "checkpoints cannot be averaged: \(detail)"
            case .calibration(let detail): return "calibration failed: \(detail)"
            }
        }
    }

    /// The mean of each base tensor (trainables, then batch-norm running
    /// statistics, the model-file order) over `sources` (each a file's
    /// weights, at least `tensorCount` tensors), summed in Float64, so k
    /// copies of one file average back to it bit for bit. Optimizer velocity
    /// (any tensor past `tensorCount`) is never part of the average.
    static func average(_ sources: [[[Float]]], tensorCount: Int) throws -> [[Float]] {
        guard let first = sources.first else { throw AverageError.shape("no files") }
        guard sources.allSatisfy({ $0.count >= tensorCount }) else {
            throw AverageError.shape("a file holds fewer than \(tensorCount) tensors")
        }
        var sums: [[Double]] = (0..<tensorCount).map { [Double](repeating: 0, count: first[$0].count) }
        for source in sources {
            for t in 0..<tensorCount {
                guard source[t].count == sums[t].count else { throw AverageError.shape("tensor \(t) sizes differ") }
                for i in sums[t].indices { sums[t][i] += Double(source[t][i]) }
            }
        }
        let k = Double(sources.count)
        return sums.map { tensor in tensor.map { Float($0 / k) } }
    }

    struct Calibrated {
        let weights: [[Float]]
        let layers: Int
        /// Each layer's recalibrated mean and variance (build order).
        let means: [[Float]]
        let variances: [[Float]]
    }

    /// `weights` with every batch norm's running statistics replaced by its
    /// input's true per-channel mean and biased variance over `sample`
    /// (reduced over positions and squares, summed in Float64), layer by layer
    /// in build order. Long synchronous work (GPU passes): call off the
    /// cooperative pool.
    static func calibrate(weights: [[Float]], architecture: NetworkArchitecture,
                          sample: EngramAnalysisPositions, chunkPositions: Int = calibrationChunkPositions) throws -> Calibrated {
        let network = try ChessNetwork(arch: architecture, bnMode: .inference, initialization: .overwrittenByLoad,
                                       analysisTaps: true)
        network.commandQueue.label = "CheckpointAverage.calibrate"
        try runBlocking { try await network.loadWeights(weights) }
        // The trainables as the network holds them (a bf16 model rounds the
        // Float averages on load): what the calibration must leave unchanged.
        let loaded = try runBlocking { try await network.exportWeights() }
        let layerCount = network.bnRunningStatsVariables.count / 2
        // Each batch norm's input tap, from its running-mean variable's name.
        let taps = try (0..<layerCount).map { layer -> String in
            let name = network.bnRunningStatsVariables[2 * layer].operation.name
            let suffix = "_running_mean"
            guard name.hasSuffix(suffix) else { throw AverageError.calibration("running mean \(layer) is named \(name)") }
            return String(name.dropLast(suffix.count)) + "_input"
        }
        let tapNames = Set(network.analysisTapReadbacks.map(\.name))
        if let missing = taps.first(where: { !tapNames.contains($0) }) {
            throw AverageError.calibration("no analysis tap \(missing)")
        }
        // Current statistics (the averaged ones), replaced layer by layer.
        var means: [[Float]] = [], variances: [[Float]] = []
        let trainableCount = network.trainableVariables.count
        for layer in 0..<layerCount {
            means.append(weights[trainableCount + 2 * layer])
            variances.append(weights[trainableCount + 2 * layer + 1])
        }
        for layer in 0..<layerCount {
            var sum: [Double] = []
            var sumSquares: [Double] = []
            var shift: [Double] = []
            var elements = 0
            var start = 0
            while start < sample.count {
                let end = min(start + chunkPositions, sample.count)
                let planes = sample.encoded(start..<end, architecture.inputEncoding)
                let count = end - start, tapName = taps[layer]
                let values = try runBlocking {
                    try await network.evaluateAnalysisTaps(boards: planes, count: count, tapNames: [tapName])
                }
                guard let tap = values.first, tap.shape.count == 4 else {
                    throw AverageError.calibration("tap \(taps[layer]) is not [N, C, H, W]")
                }
                let channels = tap.shape[1], plane = tap.shape[2] * tap.shape[3]
                if sum.isEmpty {
                    sum = [Double](repeating: 0, count: channels)
                    sumSquares = sum
                    // Sums are taken about the first value of each channel, so
                    // the variance is not the small difference of two large
                    // sums when a channel's mean is far from 0.
                    shift = (0..<channels).map { Double(tap.values[$0 * plane]) }
                }
                for n in 0..<tap.shape[0] {
                    for c in 0..<channels {
                        let base = (n * channels + c) * plane
                        var s = 0.0, q = 0.0
                        for j in 0..<plane {
                            let x = Double(tap.values[base + j]) - shift[c]
                            s += x
                            q += x * x
                        }
                        sum[c] += s
                        sumSquares[c] += q
                    }
                }
                elements += tap.shape[0] * plane
                start = end
            }
            guard sum.count == means[layer].count else {
                throw AverageError.calibration("layer \(layer): \(sum.count) channels, running mean holds \(means[layer].count)")
            }
            let n = Double(elements)
            means[layer] = zip(sum, shift).map { s, shift in Float(shift + s / n) }
            variances[layer] = zip(sum, sumSquares).map { s, q in Float(max(0, q / n - (s / n) * (s / n))) }
            try runBlocking { [means, variances] in try await network.loadBNRunningStats(means: means, vars: variances) }
        }
        let exported = try runBlocking { try await network.exportWeights() }
        // The calibration touches running statistics only.
        for t in 0..<trainableCount where exported[t].map(\.bitPattern) != loaded[t].map(\.bitPattern) {
            throw AverageError.calibration("trainable tensor \(t) changed during calibration")
        }
        return Calibrated(weights: exported, layers: layerCount, means: means, variances: variances)
    }
}
