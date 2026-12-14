//
//  NewModelCLI.swift
//
//  Headless `--new-model` pre-flight: mint a FRESH, untrained network from a
//  named preset and write it to a `.safetensors` file, then exit — no training,
//  no GUI. The point is a single, fixed starting net that can be reused as
//  `--start-model` across multiple runs (e.g. clean A/B comparisons where every
//  run must begin from byte-identical weights).
//
//  Cost profile mirrors `--probe-model`: one network build (a seeded fresh
//  network, which includes a one-shot BN warmup forward) + a weight export + a
//  file write. The init seed — derived from the run seed (`--seed`, else the
//  configured `random_seed_mode` / `random_seed`) as a fresh corpus-replay
//  run derives it, or given by `--init-seed` (Engram plan E11 / R7,
//  `ModelInitSeedChoice`) — its source and its scheme are logged and written
//  into the file, so the same seed re-mints bit-identical trainable tensors; the BN running statistics come from the GPU warmup
//  forward and match only to float tolerance (across chips or OS builds, and
//  for a bf16/fp16 model across policy tail precisions, their last bits can
//  differ; the architecture records the tail, and the notes repeat it). Forward-only, so it coexists with a running training job the same way
//  a probe does (it does NOT open a second training command stream).
//

import Foundation

enum NewModelCLI {

    /// A fresh model ready to write.
    struct MintedModel: Sendable {
        /// The model's architecture, every Engram hash seed stated
        /// (`resolvingEngramHashSeeds(initSeed:)`).
        let architecture: NetworkArchitecture
        /// Every persistent tensor, in plan order.
        let weights: [[Float]]
        /// The mint's lineage record (`rng.init_seed`, its source and scheme).
        let lineage: LineageRecord
        let buildTimeMs: Double
    }

    /// Resolve `arch`'s Engram hash seeds from the chosen init seed, build the
    /// network with random weights under it (including the BN warmup
    /// forward), export its tensors and make the mint's lineage record. No
    /// file, no log. Shared by `runAndExit` and the tests that pin "the same
    /// seed gives the same model". Blocks the calling thread for the build
    /// and the weight read; call it from a CLI thread or a dispatch queue,
    /// never from the Swift concurrency pool.
    static func mint(architecture arch: NetworkArchitecture, naming: ModelNaming, initSeedChoice: ModelInitSeedChoice,
                     argv: [String], at date: Date) throws -> MintedModel {
        let resolved = arch.resolvingEngramHashSeeds(initSeed: initSeedChoice.initSeed)
        let net = try ChessMPSNetwork(.randomWeights(initSeed: initSeedChoice.initSeed), arch: resolved)
        let weights = try net.network.exportWeightsBlocking()
        // `.randomWeights` is the calibrated inference build.
        let initialization = initSeedChoice.calibratedBuildInitRecord(architecture: resolved)
        let lineage = try LineageTracker.mintRecord(pathKind: .newModel, argv: argv,
                                                    initialization: initialization, naming: naming, at: date)
        return MintedModel(architecture: resolved, weights: weights, lineage: lineage, buildTimeMs: net.buildTimeMs)
    }

    /// Build `arch` with random weights, write the safetensors to `outPath`
    /// (or a default under the Models dir), print the path, exit. `name` is a
    /// short source label (the built-in preset name, the user-saved preset
    /// name, or an arch-file stem) used for the default filename and logs; the
    /// caller has already resolved + validated `arch` (built-in preset or JSON
    /// preset/file via `ArchitecturePresetStore`). `modelID` is minted by the
    /// caller on the main actor (the minter is main-actor isolated; this
    /// routine runs its GPU work off-actor). Logs the `[ARCH] size guidance`
    /// line for this Mac (`ModelSizeGuidance`) and refuses, like a failed
    /// validation, a model whose training state cannot fit in physical
    /// memory. `naming` (`--name` and the preset `--architecture` named) is
    /// recorded in the file's lineage. `initSeedChoice` is the init seed the
    /// caller chose (`ModelInitSeedChoice`); an Engram branch the
    /// architecture file left without a hash seed gets one derived from it.
    static func runAndExit(architecture arch: NetworkArchitecture, name: String, naming: ModelNaming, outPath: String?,
                           modelID: String, initSeedChoice: ModelInitSeedChoice) -> Never {
        SessionLogger.shared.start()

        // Defensive re-validation (the caller already validated via the store).
        do {
            try arch.validate()
        } catch {
            FileHandle.standardError.write(Data(
                "error: --new-model: architecture '\(name)' failed validation: \(error)\n".utf8
            ))
            Darwin.exit(71)
        }

        // Size guidance for this Mac (`ModelSizeGuidance`): logged for every
        // mint, and the one size refused — a training state larger than
        // physical memory, which no run here could hold.
        let sizeGuidance = ModelSizeGuidance.forThisMac(architecture: arch)
        let sizeGuidanceLine = sizeGuidance.logLine(event: "--new-model \(name)")
        FileHandle.standardError.write(Data((sizeGuidanceLine + "\n").utf8))
        SessionLogger.shared.log(sizeGuidanceLine)
        do {
            try sizeGuidance.requireTrainingStateFitsInPhysicalMemory()
        } catch {
            FileHandle.standardError.write(Data(
                "error: --new-model: architecture '\(name)' \(error)\n".utf8
            ))
            SessionLogger.shared.shutdown()
            Darwin.exit(71)
        }
        // fp32 conv weight-gradient workaround (`ConvolutionWeightGradientWorkaround`):
        // noted when this model's fp32 training graph splits convolutions,
        // refused when an affected convolution could not be split.
        do {
            let workaroundPlan = try ConvolutionWeightGradientWorkaround.plan(for: arch)
            if let notice = workaroundPlan.notice(event: "--new-model \(name)") {
                FileHandle.standardError.write(Data((notice + "\n").utf8))
                SessionLogger.shared.log(notice)
            }
        } catch {
            FileHandle.standardError.write(Data(
                "error: --new-model: architecture '\(name)': \(error.localizedDescription)\n".utf8
            ))
            SessionLogger.shared.shutdown()
            Darwin.exit(71)
        }

        // Resolve the destination BEFORE the (slower) build so a bad path fails
        // fast. Default lands in the curated Models dir with a name that records
        // the preset and the minted ID; an explicit --out-model wins and is
        // normalized to a `.safetensors` extension (the loaders key off it).
        let outURL: URL
        if let outPath {
            let expanded = (outPath as NSString).expandingTildeInPath
            let u = URL(fileURLWithPath: expanded)
            outURL = u.pathExtension.lowercased() == "safetensors"
                ? u
                : u.appendingPathExtension("safetensors")
        } else {
            outURL = CheckpointPaths.modelsDir
                .appendingPathComponent("\(name)-fresh-\(modelID).safetensors")
        }

        // Never overwrite — same discipline as CheckpointManager.saveModel. A
        // reusable starting net is precious; refuse rather than stomp it.
        // This check only fails fast, before the slow build; the guarantee is
        // the exclusive publish below, which holds even when something
        // appears at the path while the network is being built.
        if FileManager.default.fileExists(atPath: outURL.path) {
            FileHandle.standardError.write(Data(
                "error: --new-model: refusing to overwrite existing file \(outURL.path)\n".utf8
            ))
            Darwin.exit(72)
        }

        for line in initSeedChoice.parameterNotes {
            FileHandle.standardError.write(Data((line + "\n").utf8))
            SessionLogger.shared.log(line)
        }
        let initLine = initSeedChoice.logText
        FileHandle.standardError.write(Data(
            "[NEW-MODEL] minting \(name) (\(arch.parameterCount) params) id=\(modelID) \(ModelNaming.logText(.recorded(naming))) \(initLine)\n".utf8
        ))
        SessionLogger.shared.log("[NEW-MODEL] minting \(name) id=\(modelID) \(ModelNaming.logText(.recorded(naming))) \(initLine)")

        do {
            // Build with random weights (includes the BN warmup forward) and
            // export the persistent tensors, on this CLI thread.
            let mintDate = Date()
            let minted = try mint(architecture: arch, naming: naming, initSeedChoice: initSeedChoice,
                                  argv: CommandLine.arguments, at: mintDate)
            let builtLine = "[NEW-MODEL] built \(name) in \(String(format: "%.1f", minted.buildTimeMs)) ms"
            FileHandle.standardError.write(Data((builtLine + "\n").utf8))
            SessionLogger.shared.log(builtLine)
            // The summary of the architecture the file states: an Engram hash
            // seed the architecture file left out appears here resolved.
            SessionLogger.shared.logArchitecture(event: "--new-model \(name) \(modelID)", arch: minted.architecture)
            SessionLogger.shared.log(RunProvenanceLine.line(
                record: minted.lineage, seed: initSeedChoice.runSeed, engram: minted.architecture.engram))
            let weights = minted.weights
            // Sanity: the exported tensor count must equal the plan — the same
            // index-aligned contract the loaders rely on.
            let planCount = minted.architecture.weightTensorPlan().count
            guard weights.count == planCount else {
                FileHandle.standardError.write(Data(
                    "error: --new-model: exported \(weights.count) tensors but plan expects \(planCount)\n".utf8
                ))
                Darwin.exit(73)
            }

            let metadata = ModelCheckpointMetadata(
                creator: "new-model",
                trainingStep: nil,
                parentModelID: "",
                notes: "fresh \(name) net (untrained), "
                    + "BN warm-up under policy tail precision \(minted.architecture.policyTailPrecision.rawValue)"
            )
            let prepared = try SafetensorsModelIO.prepare(
                modelID: modelID,
                createdAtUnix: Int64(mintDate.timeIntervalSince1970),
                metadata: metadata,
                weights: weights,
                architecture: minted.architecture,
                includesVelocity: false,
                lineage: minted.lineage
            )
            let testSetResults = try runBlocking { () async throws -> ModelTestSetResultsField in
                await ModelTestSetEvaluator.modelFiles.evaluateForSave(
                    weights: weights, architecture: minted.architecture, file: outURL.lastPathComponent)
            }
            let encoded = try prepared.encoded(testSetResults: testSetResults)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            // Staged in a temporary sibling and renamed into place only if
            // nothing — file, folder or symbolic link — is at the path, so
            // neither something that got there after the check above nor a
            // half-written file under the final name is possible.
            do {
                try FileSafety.publishNewFile(encoded, to: outURL)
            } catch FileSafetyError.alreadyExists(path: _, kind: let kind) {
                FileHandle.standardError.write(Data(
                    "error: --new-model: refusing to overwrite \(outURL.path): a \(kind) already exists at that path (created while the network was being built, or a symbolic link)\n".utf8
                ))
                SessionLogger.shared.shutdown()
                Darwin.exit(72)
            }
        } catch {
            FileHandle.standardError.write(Data(
                "error: --new-model: build/save failed: \(error)\n".utf8
            ))
            SessionLogger.shared.shutdown()
            Darwin.exit(74)
        }

        // The path on stdout is the deliverable — copy it into --start-model.
        print(outURL.path)
        FileHandle.standardError.write(Data(
            "[NEW-MODEL] wrote \(outURL.lastPathComponent) — reuse via: --start-model \(outURL.path)\n".utf8
        ))
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

}


/// `--new-model`'s command line, read in one place so every rule applies to
/// every flag alike: only its own flags, each at most once, each value flag
/// followed by a value (a following `--…` token is not one), and
/// `--seed` / `--init-seed` per `ModelInitSeedArguments`.
struct NewModelArguments: Equatable {
    static let modeFlag = "--new-model"
    static let architectureFlag = "--architecture"
    static let outFlag = "--out-model"
    static let nameFlag = "--name"
    static let seedFlag = "--seed"
    static let initSeedFlag = "--init-seed"
    /// The flags that take a value.
    static let valueFlags: [String] = [architectureFlag, outFlag, nameFlag, seedFlag, initSeedFlag]

    /// `--architecture`'s value; nil when not given (the caller lists the
    /// presets in its refusal).
    let architecture: String?
    let outPath: String?
    let name: String?
    let seeds: ModelInitSeedArguments

    enum ParseError: Error, Equatable, CustomStringConvertible {
        case unknownFlag(String)
        case missingValue(flag: String)
        case repeatedFlag(String)
        /// A token that is neither a flag nor a value flag's value.
        case unexpectedValue(String)
        case seeds(ModelInitSeedArguments.ParseError)

        /// The process exit code (`--new-model`'s range, 75–79).
        var exitCode: Int32 {
            switch self {
            case .unknownFlag: return 75
            case .missingValue, .repeatedFlag, .unexpectedValue: return 76
            case .seeds(.notADecimalUInt64): return 78
            case .seeds(.seedAndInitSeedTogether): return 79
            }
        }

        var description: String {
            switch self {
            case .unknownFlag(let flag):
                return "\(NewModelArguments.modeFlag) does not accept '\(flag)'"
            case .missingValue(let flag):
                return "\(flag) requires a value"
            case .repeatedFlag(let flag):
                return "\(flag) may be given only once"
            case .unexpectedValue(let token):
                return "'\(token)' is not a flag and follows no flag that takes a value"
            case .seeds(let error):
                return error.description
            }
        }
    }

    /// Parses the process arguments after the executable's path, left to
    /// right: every token is one of these flags or the value right after a
    /// value flag; anything else (a stray value such as the `2` of
    /// `--seed 1 2`) is refused.
    static func parse(_ rawArgs: [String]) throws(ParseError) -> NewModelArguments {
        let allowed = Set(valueFlags + [modeFlag])
        var values: [String: String] = [:]
        var seen: Set<String> = []
        var index = 0
        while index < rawArgs.count {
            let token = rawArgs[index]
            guard token.hasPrefix("--") else { throw ParseError.unexpectedValue(token) }
            guard allowed.contains(token) else { throw ParseError.unknownFlag(token) }
            guard seen.insert(token).inserted else { throw ParseError.repeatedFlag(token) }
            if token == modeFlag {
                index += 1
                continue
            }
            let valueIndex = index + 1
            guard valueIndex < rawArgs.count, !rawArgs[valueIndex].hasPrefix("--") else {
                throw ParseError.missingValue(flag: token)
            }
            values[token] = rawArgs[valueIndex]
            index += 2
        }
        let architecture = values[architectureFlag]
        let outPath = values[outFlag]
        let name = values[nameFlag]
        let seedText = values[seedFlag]
        let initSeedText = values[initSeedFlag]
        let seeds: ModelInitSeedArguments
        do {
            seeds = try ModelInitSeedArguments.parse(seedText: seedText, initSeedText: initSeedText)
        } catch {
            throw ParseError.seeds(error)
        }
        return NewModelArguments(architecture: architecture, outPath: outPath, name: name, seeds: seeds)
    }
}
