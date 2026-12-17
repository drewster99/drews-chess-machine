import Darwin
import Foundation

/// Headless numerics audit of saved checkpoints (`--analyze-numerics`),
/// invoked from `DrewsChessMachineApp.init`'s pre-flight, before any SwiftUI
/// or GUI setup. Head numerics plan, Phase 0.
///
/// `--analyze-numerics <path>` accepts a `.safetensors` / `.dcmmodel` file or
/// a folder; a folder covers every weight file beneath it. Each checkpoint is
/// identified by its own metadata (model id, training step), never by its
/// filename, and audited on its own embedded architecture.
///
/// For each checkpoint: the full result goes to a JSON file (under the
/// analyses folder, or `--numerics-out <dir>`; `AnalysisJSONExport`), one
/// compact JSON line to stdout, and the text summary to stderr. A checkpoint
/// whose JSON name (model ID, second) is already taken — a run's checkpoints
/// share one model ID — gets -2, -3, … rather than replacing the earlier file.
///
/// Init figures (the head-bias init means) come from `AnalysisInitReference`,
/// under the file's recorded init seed when it has one; checkpoints of one
/// architecture and seed share one build.
enum NumericsAuditCLI {

    /// What a run analyzes per checkpoint.
    enum Scope {
        /// `--analyze-numerics`: the numerics audit only.
        case numericsOnly
        /// `--analyze-network`: the whole-network weight analyzer and the value
        /// head analyzer — the analyses the GUI's Analyze Network Weights / Run
        /// All Analyses run on a live network — then the numerics audit, all on
        /// one load of the file and one init reference.
        case network

        var flag: String { self == .network ? "--analyze-network" : "--analyze-numerics" }
    }

    static func runAndExit(
        path: String, corpusShardPath: String?, outDirectory: String?, staticOnly: Bool, scope: Scope
    ) -> Never {
        SessionLogger.shared.start()

        let rootURL = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let targets: [URL]
        do {
            targets = try resolveTargets(rootURL: rootURL)
        } catch {
            FileHandle.standardError.write(Data("error: \(scope.flag): \(error.localizedDescription)\n".utf8))
            Darwin.exit(83)
        }
        guard !targets.isEmpty else {
            FileHandle.standardError.write(Data("error: \(scope.flag) found no .safetensors/.dcmmodel under \(rootURL.path)\n".utf8))
            Darwin.exit(84)
        }
        let corpusURL = corpusShardPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let outURL = outDirectory.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) } ?? CheckpointPaths.analysesDir

        FileHandle.standardError.write(Data(
            "[NUMERICS] \(targets.count) checkpoint(s)\(staticOnly ? ", static checks only" : ", bf16/fp16 under both policy tails")\(corpusURL.map { ", corpus \($0.path)" } ?? ", no corpus shard")\n".utf8
        ))

        var failures = 0
        var positionSets: [InputEncoding: NumericsAudit.PositionSet] = [:]
        let initReferences = AnalysisInitReferenceCache()
        for target in targets {
            do {
                // As stored: the audit measures the offset the file holds,
                // which loading for play would remove.
                // One read: the bytes hashed for the metadata are the bytes
                // decoded, even if a rolling save replaces the path.
                let fileBytes: Data
                do {
                    fileBytes = try Data(contentsOf: target)
                } catch {
                    throw CheckpointManagerError.readFailed(target, error)
                }
                let file = try CheckpointManager.loadModelFileAsStored(fromBytes: fileBytes, source: target.lastPathComponent)
                let arch = file.architecture
                var positions: NumericsAudit.PositionSet?
                if !staticOnly {
                    if let cached = positionSets[arch.inputEncoding] {
                        positions = cached
                    } else {
                        let built = try NumericsAudit.buildPositionSet(
                            encoding: arch.inputEncoding,
                            corpusShardURL: corpusURL,
                            lichessDirectory: .standard
                        )
                        positionSets[arch.inputEncoding] = built
                        positions = built
                    }
                }
                let planCount = arch.weightTensorPlan().count
                // Trainer files carry optimizer velocity after the plan's
                // tensors; the format/offset checks cover the model's own
                // weights, and the layer-health velocity checks read the rest.
                let weights = Array(file.weights.prefix(planCount))
                let velocity: LayerHealth.VelocitySource = file.includesOptimizerVelocity
                    ? .trainerVelocity(Array(file.weights.dropFirst(planCount)))
                    : .unavailable(reason: "a model file holds no optimizer state")
                // The trainer step where the file records one, else the step
                // it states — the same kind of number the GUI's audit of the
                // live trainer reports (its trainer clock). The header value
                // and how it was read go on the JSON line beside it.
                let stepReading = file.trainingStepReading
                let stepValue = stepReading.trainerStepOrStatedStep
                let modelID = file.modelID.isEmpty ? nil : file.modelID
                let label = "file:\(target.lastPathComponent)"
                let auditPositions = positions
                let initialization = file.safetensorsProvenance.map {
                    WeightsInitialization.of(lineage: $0.lineage, derivationHistory: $0.derivationHistory)
                } ?? .unresolved(reason: "a legacy .dcmmodel file carries no lineage record", undrawnTensorsKnown: true)
                // The reference's names are the builder's, in export (= plan)
                // order, which is how `weights` is laid out.
                let reference = try runBlocking {
                    try await initReferences.reference(architecture: arch, weightsInitialization: initialization)
                }
                // One snapshot and one metadata stamp for every file this
                // model's analyses write: the architecture they describe, the
                // file read (its bytes' SHA-256 and recorded content hash) and
                // this build.
                let snapshot = try makeSnapshot(
                    reference: reference, weights: weights, arch: arch, modelID: modelID,
                    stepValue: stepValue, stepReading: stepReading)
                let metadata = AnalysisExportMetadata.headless(sourceFile: AnalysisExportMetadata.SourceFile(
                    path: target.path,
                    fileSHA256: SafetensorsFile.sha256Hex(fileBytes),
                    contentSHA256: file.safetensorsProvenance?.contentSHA256,
                    modelID: modelID)).describing(snapshot)
                if scope == .network {
                    try runWeightAnalyses(snapshot: snapshot, metadata: metadata, label: label, target: target, outURL: outURL)
                }
                var result = try runBlocking {
                    try await NumericsAudit.run(
                        names: reference.variableNames,
                        weights: weights,
                        arch: arch,
                        initReference: reference,
                        masters: nil,
                        mastersNote: "a saved model file holds one set of weights",
                        velocity: velocity,
                        positions: auditPositions,
                        dynamicSkippedReason: staticOnly ? "--numerics-static-only" : nil,
                        modelLabel: label,
                        modelID: modelID,
                        trainingStep: stepValue
                    )
                }
                result.exportMetadata = metadata
                // Headless: this thread is the CLI's own and waits on each
                // audit anyway, so the encode and write run here directly.
                let jsonURL = try AnalysisJSONExport.publish(result, modelLabel: modelID ?? label, directory: outURL)
                FileHandle.standardError.write(Data("[NUMERICS] \(target.path)\n\(result.textSummary())\n\n".utf8))
                emit(compactLine(result: result, target: target, jsonURL: jsonURL, stepReading: stepReading))
            } catch {
                failures += 1
                emit(["event": "error", "model": target.path, "error": "\(error)"])
            }
        }

        SessionLogger.shared.shutdown()
        Darwin.exit(failures == 0 ? 0 : 85)
    }

    /// The file's weights as an `AnalyzedNetworkSnapshot` (role `modelFile`)
    /// over the init reference the numerics audit uses.
    private static func makeSnapshot(
        reference: AnalysisInitReference, weights: [[Float]], arch: NetworkArchitecture,
        modelID: String?, stepValue: Int?, stepReading: ModelFileStepReading
    ) throws -> AnalyzedNetworkSnapshot {
        guard weights.count == reference.variableNames.count else {
            throw AnalysisSnapshotError.weightCountMismatch(expected: reference.variableNames.count, got: weights.count)
        }
        return AnalyzedNetworkSnapshot(
            role: .modelFile, modelID: modelID, architecture: arch,
            names: reference.variableNames, weights: weights,
            trainableCount: reference.trainableCount, trainingStep: stepValue,
            trainingStepSource: stepValue == nil
                ? "the file states no training step"
                : "the file's training step (\(stepReading.basis.rawValue))",
            takenAt: Date(), initReference: reference)
    }

    /// `NetworkWeightAnalyzer` and `ValueHeadAnalyzer` on the file's
    /// snapshot: each writes its JSON file (stamped with `metadata`) beside
    /// the audit's, its text summary to stderr and one line to stdout.
    /// Headless: this thread is the CLI's own, so the analyzers run on it
    /// directly.
    private static func runWeightAnalyses(
        snapshot: AnalyzedNetworkSnapshot, metadata: AnalysisExportMetadata, label: String, target: URL, outURL: URL
    ) throws {
        let modelID = snapshot.modelID
        var weightsResult = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: label)
        weightsResult.exportMetadata = metadata
        let weightsURL = try AnalysisJSONExport.publish(weightsResult, modelLabel: modelID ?? label, directory: outURL)
        FileHandle.standardError.write(Data("[NETW] \(target.path)\n\(weightsResult.textSummary())\n\n".utf8))
        emit(["event": "network_weights", "model": target.path, "json": weightsURL.path])
        var valueResult = try ValueHeadAnalyzer.run(snapshot: snapshot, modelLabel: label)
        valueResult.exportMetadata = metadata
        let valueURL = try AnalysisJSONExport.publish(valueResult, modelLabel: modelID ?? label, directory: outURL)
        FileHandle.standardError.write(Data("[VHEAD] \(target.path)\n\(valueResult.textSummary())\n\n".utf8))
        emit(["event": "value_head", "model": target.path, "json": valueURL.path])
    }

    private static func resolveTargets(rootURL: URL) throws -> [URL] {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: rootURL.path, isDirectory: &isDirectory) else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: rootURL.path])
        }
        let weightExtensions: Set<String> = ["safetensors", "dcmmodel"]
        guard isDirectory.boolValue else {
            return weightExtensions.contains(rootURL.pathExtension.lowercased()) ? [rootURL] : []
        }
        guard let enumerator = fm.enumerator(at: rootURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else {
            throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: rootURL.path])
        }
        var found: [URL] = []
        for case let url as URL in enumerator where weightExtensions.contains(url.pathExtension.lowercased()) {
            found.append(url)
        }
        return found.sorted { $0.path < $1.path }
    }

    private static func compactLine(result: NumericsAudit.Result, target: URL, jsonURL: URL,
                                    stepReading: ModelFileStepReading) -> [String: Any] {
        var line: [String: Any] = [
            "event": "numerics",
            "model": target.path,
            "overall": result.overallVerdict.rawValue,
            "json": jsonURL.path,
            "step_basis": stepReading.basis.rawValue,
        ]
        if let id = result.modelID { line["model_id"] = id }
        if let step = result.trainingStep { line["training_step"] = step }
        if let stated = stepReading.statedTrainingStep { line["stated_training_step"] = stated }
        if let segment = stepReading.segmentStep { line["segment_step"] = segment }
        if let offset = result.staticChecks.valueHeadOffset {
            line["value_offset_ratio_to_init"] = offset.ratioToInitExpectation
        }
        if let offset = result.staticChecks.policyHeadOffset {
            line["policy_offset_ratio_to_init"] = offset.ratioToInitExpectation
        }
        let health = result.layerHealth
        line["layer_health_dead_channels"] = health.deadChannelCount
        line["layer_health_mostly_off_channels"] = health.mostlyOffChannelCount
        line["layer_health_always_on_channels"] = health.alwaysOnChannelCount
        line["layer_health_non_finite_values"] = health.nonFiniteValueCount
        if let site = health.worstRunningVarianceSite, let ratio = site.runningVarianceMaxOverMedian {
            line["layer_health_running_variance_max_over_median"] = ratio
            line["layer_health_running_variance_worst_site"] = site.site
        }
        if let se = health.squeezeExcitationFC1 {
            line["layer_health_se_zero_velocity_units"] = se.reduce(0) { $0 + $1.zeroVelocityUnitCount }
        }
        if let value = health.valueFC1 {
            line["layer_health_value_fc1_zero_velocity_units"] = value.zeroVelocityUnitCount
        }
        line["policy_tail_precision"] = result.policyTailPrecision
        if let dynamic = result.dynamicChecks {
            line["positions"] = dynamic.positions.total
            // One key per reduced-precision build, suffixed `<format>_<tail>`
            // (e.g. `policy_kl_bf16_mixed_final_projection`): the audit builds
            // bf16 and fp16 under both tails, so a bare `<format>` key would
            // not say which.
            if let value = dynamic.valueHead {
                for report in value where report.format != .fp32 {
                    let suffix = "\(report.format.rawValue)_\(report.policyTail.rawValue)"
                    line["value_ties_\(suffix)"] = report.tieFraction
                    if let delta = report.crossEntropyDeltaVsFP32 { line["value_ce_delta_\(suffix)"] = delta }
                }
            }
            for report in dynamic.policyHead where report.format != .fp32 {
                let suffix = "\(report.format.rawValue)_\(report.policyTail.rawValue)"
                line["policy_top2_ties_\(suffix)"] = report.top2TieFraction
                if let kl = report.klMean { line["policy_kl_\(suffix)"] = kl }
            }
            // Per reduced build: the largest gradient error against fp32 and
            // how many tensors' gradients are BAD / degraded.
            if let gradients = dynamic.lossGradients {
                line["gradient_positions"] = gradients.batches * gradients.batchSize
                for loss in gradients.losses where loss.format != .fp32 {
                    let suffix = "\(loss.format.rawValue)_\(loss.policyTail.rawValue)"
                    let reports = gradients.tensors.compactMap { tensor in
                        tensor.perFormat.first { $0.format == loss.format && $0.policyTail == loss.policyTail }
                    }
                    if let worst = reports.compactMap(\.relativeErrorVsFP32).max() {
                        line["gradient_max_relative_error_\(suffix)"] = worst
                    }
                    line["gradient_bad_tensors_\(suffix)"] = reports.filter { $0.verdict == .bad }.count
                    line["gradient_degraded_tensors_\(suffix)"] = reports.filter { $0.verdict == .degraded }.count
                }
            } else if let error = dynamic.lossGradientsError {
                line["gradient_error"] = error
            } else if let note = dynamic.lossGradientsNote {
                line["gradient_note"] = note
            }
        }
        return line
    }

    private static func emit(_ object: [String: Any]) {
        do {
            let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            guard let text = String(data: data, encoding: .utf8) else {
                FileHandle.standardError.write(Data("error: JSON bytes are not UTF-8\n".utf8))
                return
            }
            print(text)
        } catch {
            FileHandle.standardError.write(Data("error: JSON encode failed: \(error.localizedDescription)\n".utf8))
        }
    }

}

