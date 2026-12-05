//
//  DeriveModelCLI.swift
//
//  Headless `--derive-model` pre-flight: read one model file, apply the
//  requested derive operations (`ModelDerivation.operationKinds`), write the
//  derived model to a new `.safetensors`, print its path, exit. The
//  same-layout operations are a pure file transform (no GPU, no network
//  build); a graft (`--graft-to`) builds the target network once to read its
//  freshly initialized tensors (no forward pass, no training), like
//  `--new-model`. Both are safe to run next to a training job.
//
//      DrewsChessMachine --derive-model --from <model.safetensors>
//          <operation flag> <value> [--group <index>]... --out <file.safetensors>
//      DrewsChessMachine --derive-model --from <model.safetensors>
//          --graft-to <preset name | arch.json> [--graft-map <old=new,...>] [--seed <u64> | --init-seed <u64>]
//          --out <file.safetensors>
//      DrewsChessMachine --derive-model --help
//
//  The operation flags are not hard-coded here: every flag, its value syntax
//  and its `--help` text come from `ModelDerivation.operationKinds`, so adding
//  an operation there is all it takes to expose it. See
//  `documentation/deriving-models.md` for examples.
//

import Foundation

enum DeriveModelCLI {

    static let flag = "--derive-model"
    static let fromFlag = "--from"
    static let outFlag = "--out"
    static let groupFlag = "--group"
    static let initSeedFlag = "--init-seed"
    static let seedFlag = "--seed"
    static let graftToFlag = "--graft-to"
    static let graftMapFlag = "--graft-map"
    static let nameFlag = "--name"

    /// `--derive-model --help` text, generated from the operation catalog.
    static var helpText: String {
        var lines: [String] = [
            "usage: DrewsChessMachine \(flag) \(fromFlag) <model.safetensors> <operation> <value> "
                + "[\(groupFlag) <index>]... \(outFlag) <new.safetensors>",
            "",
            "Writes a new model whose weights are copied bit-exact from the source except the tensors",
            "the operations re-initialize. The new file gets a fresh ModelID, parent_model_id = the",
            "source's ModelID, and a derivation_history record listing every operation applied.",
            "Changes that would alter any tensor's name or shape are refused. Never overwrites.",
            "",
            "  \(fromFlag) <path>      source model (.safetensors model file). A trainer-state file (optimizer",
            "                   velocity + trainer schedule) is accepted only by "
                + ModelDerivation.operationKinds.filter(\.acceptsTrainerStateSource).map(\.flag).joined(separator: " and ") + ":",
            "                   the output carries its trainer state and lineage record, continues with",
            "                   --resume-exact (the run's next segment), and the resume reports the changed",
            "                   precision as the compute_data_type / policy_tail_precision gaps",
            "  \(outFlag) <path>       destination; must end in .safetensors and must not exist",
            "  \(groupFlag) <index>    0-based block group an operation applies to (repeatable);",
            "                   omitted = every group the operation applies to",
            "  \(initSeedFlag) <u64>   init seed for operations that draw weights (decimal UInt64);",
            "                   omitted = a drawn seed; either way it is recorded in derivation_history",
            "  \(nameFlag) <name>      the derived model's name (at most \(ModelNaming.maximumNameLength) characters, no line",
            "                   breaks); omitted = the source's name carries over. The preset the source's",
            "                   topology started from carries over either way, marked edited when the",
            "                   derive changes the architecture. Also accepted with \(graftToFlag).",
            "",
            "operations:",
        ]
        for kind in ModelDerivation.operationKinds {
            lines.append("  \(kind.flag) \(kind.valueSyntax)\(kind.acceptsGroupSelection ? "   (accepts \(groupFlag))" : "")")
            lines.append("      \(kind.summary)")
            lines.append("      changes: \(kind.changedArchitectureFields.joined(separator: ", "))")
            lines.append("      rewrites: \(kind.rewrittenTensorsDescription)")
        }
        lines += [
            "",
            "graft (changes the tensor layout; not combined with the operations above):",
            "  usage: DrewsChessMachine \(flag) \(fromFlag) <model.safetensors> \(graftToFlag) <preset | arch.json>",
            "             [\(graftMapFlag) <old=new,...>] [\(seedFlag) <u64> | \(initSeedFlag) <u64>] \(outFlag) <new.safetensors>",
            "  \(graftToFlag) <preset | arch.json>",
            "      Makes a model of the target architecture (a built-in or saved preset name, or an",
            "      architecture JSON file). Every target tensor whose name and shape match a source",
            "      tensor is copied bit-exact; every other target tensor gets the value a fresh mint of",
            "      the target has under the init seed (new BN layers keep identity running statistics,",
            "      not recalibrated). Source tensors with no place in the target are dropped and listed.",
            "      The source may be trained: the output records the source's training step in its",
            "      derivation record but claims no training_step of its own.",
            "      A trainer-state source (optimizer velocity + trainer schedule) is taken only when the",
            "      target is the source's architecture plus added Engram branches, with no \(graftMapFlag).",
            "      The output is a trainer-state file: every copied tensor's master, BN statistics and",
            "      velocity bit-exact, the new branch tensors drawn with zero velocity, and the trainer",
            "      clock, schedule, gradient-norm history and lineage record (run, corpus position,",
            "      random streams, dropout state) carried. Continue it with --resume-exact; the resume",
            "      is the run's next segment and needs --accept-inexact graft.",
            "  \(graftMapFlag) <old=new,...>",
            "      Renames source tensors on the way in: exact names (a=b), whole prefixes when both",
            "      sides end in '.' (blocks.2.=blocks.3. moves a block), or a drop (a= ) so a target",
            "      tensor of the same name but another shape is initialized instead of refused.",
            "  \(seedFlag) <u64>        run seed the graft's init seed derives from (childSeed(seed, \"init\"), as a fresh",
            "                   corpus-replay run's model); omitted with \(initSeedFlag) = the configured run seed",
            "                   (random_seed_mode / random_seed; mode 0 draws one). Recorded either way.",
            "  \(initSeedFlag) <u64>   init seed for the initialized tensors, named directly (an override; not with",
            "                   \(seedFlag)). An Engram branch the target's architecture file leaves without a",
            "                   hash seed gets one derived from the init seed, unless the branch copies a source",
            "                   branch's table(s): then it takes that source branch's seed. A stated seed is kept,",
            "                   but one that differs from a copied table's source seed is refused (the trained",
            "                   rows would be read by other positions); so is a copied table whose head bit field",
            "                   (word, offset, width), feature set or algorithm differs from its source's.",
        ]
        return lines.joined(separator: "\n")
    }

    /// Inspects `rawArgs` for `--derive-model`; if present, parses, runs, and
    /// exits (never returns). Must be called on the main thread (it mints the
    /// ModelID, which is main-actor isolated). `--derive-model --help` (or
    /// `-h`) never gets here: `CommandLineHelp.handleIfRequested` runs first
    /// at launch and prints `helpText` for it.
    static func handleIfPresent(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }

        func fail(_ message: String, _ code: Int32) -> Never {
            FileHandle.standardError.write(Data("error: \(flag): \(message)\n".utf8))
            Darwin.exit(code)
        }

        let operationFlags = Set(ModelDerivation.operationKinds.map(\.flag))
        let allowedFlags: Set<String> = Set([flag, fromFlag, outFlag, groupFlag, initSeedFlag, seedFlag, graftToFlag,
                                             graftMapFlag, nameFlag])
            .union(operationFlags)
        if let bad = rawArgs.first(where: { $0.hasPrefix("--") && !allowedFlags.contains($0) }) {
            fail("does not accept '\(bad)' (see \(flag) \(CommandLineHelp.longFlag))", 90)
        }

        /// Every value following an occurrence of `f`.
        func values(after f: String) -> [String] {
            var found: [String] = []
            for (index, argument) in rawArgs.enumerated() where argument == f {
                let valueIndex = index + 1
                guard valueIndex < rawArgs.count, !rawArgs[valueIndex].hasPrefix("--") else {
                    fail("\(f) requires a value", 91)
                }
                found.append(rawArgs[valueIndex])
            }
            return found
        }
        func single(_ f: String) -> String? {
            let found = values(after: f)
            guard found.count <= 1 else { fail("\(f) may be given only once", 91) }
            return found.first
        }

        guard let fromPath = single(fromFlag) else { fail("\(fromFlag) <model.safetensors> is required", 92) }
        guard let outPath = single(outFlag) else { fail("\(outFlag) <new.safetensors> is required", 92) }
        // The derived model's new name (`ModelNaming`); without it the
        // source's naming carries over.
        let newName: String?
        if let nameText = single(nameFlag) {
            do {
                newName = try ModelNaming.validatedName(nameText)
            } catch {
                fail("\(nameFlag) '\(nameText)': \(error)", 93)
            }
        } else {
            newName = nil
        }

        if let graftTarget = single(graftToFlag) {
            if let operationFlag = rawArgs.first(where: { operationFlags.contains($0) }) {
                fail("\(graftToFlag) cannot be combined with \(operationFlag); graft first, then derive the result", 94)
            }
            if rawArgs.contains(groupFlag) {
                fail("\(groupFlag) does not apply to \(graftToFlag)", 94)
            }
            let seedArguments: ModelInitSeedArguments
            do {
                seedArguments = try ModelInitSeedArguments.parse(seedText: single(seedFlag), initSeedText: single(initSeedFlag))
            } catch ModelInitSeedArguments.ParseError.seedAndInitSeedTogether {
                fail("\(ModelInitSeedArguments.ParseError.seedAndInitSeedTogether)", 94)
            } catch {
                fail("\(error)", 93)
            }
            runGraft(fromPath: fromPath, outPath: outPath, targetValue: graftTarget,
                     mapText: single(graftMapFlag), seedArguments: seedArguments, newName: newName, fail: fail)
        }
        if rawArgs.contains(graftMapFlag) {
            fail("\(graftMapFlag) requires \(graftToFlag)", 94)
        }
        // The same-layout operations draw from `--init-seed` (or a drawn,
        // recorded seed) only; a run seed applies to a graft, which makes a
        // fresh model of the target.
        if rawArgs.contains(seedFlag) {
            fail("\(seedFlag) applies only to \(graftToFlag); a same-layout operation takes \(initSeedFlag)", 94)
        }

        let groupValues = values(after: groupFlag)
        var groupIndices: [Int] = []
        for raw in groupValues {
            guard let index = Int(raw), index >= 0 else { fail("\(groupFlag) '\(raw)' is not a 0-based group index", 93) }
            guard !groupIndices.contains(index) else { fail("\(groupFlag) \(index) given twice", 93) }
            groupIndices.append(index)
        }

        var operations: [any DeriveOperation] = []
        var anyOperationTakesGroups = false
        for kind in ModelDerivation.operationKinds {
            for value in values(after: kind.flag) {
                do {
                    operations.append(try kind.make(value, kind.acceptsGroupSelection && !groupIndices.isEmpty ? groupIndices : nil))
                } catch {
                    fail("\(kind.flag): \(error)", 93)
                }
                anyOperationTakesGroups = anyOperationTakesGroups || kind.acceptsGroupSelection
            }
        }
        guard !operations.isEmpty else {
            fail("no operation requested; available: \(ModelDerivation.operationKinds.map(\.flag).joined(separator: ", ")) (see \(flag) \(CommandLineHelp.longFlag))", 94)
        }
        if let seedText = single(initSeedFlag) {
            guard let seed = UInt64(strictDecimal: seedText) else {
                fail("\(initSeedFlag) '\(seedText)' is not a decimal UInt64", 93)
            }
            var anyDraws = false
            operations = operations.map { operation in
                guard let seedable = operation as? any InitSeedableDeriveOperation, seedable.drawsWeights else { return operation }
                anyDraws = true
                return seedable.withInitSeed(seed)
            }
            if !anyDraws {
                fail("\(initSeedFlag) was given but no requested operation draws weights", 94)
            }
        }
        if !groupIndices.isEmpty, !anyOperationTakesGroups {
            fail("\(groupFlag) was given but no requested operation accepts it", 94)
        }

        let sourceURL = URL(fileURLWithPath: (fromPath as NSString).expandingTildeInPath)
        let outURL = URL(fileURLWithPath: (outPath as NSString).expandingTildeInPath)
        guard outURL.pathExtension.lowercased() == "safetensors" else {
            fail("\(outFlag) must name a .safetensors file (got \(outURL.lastPathComponent))", 95)
        }
        guard sourceURL.standardizedFileURL != outURL.standardizedFileURL else {
            fail("\(outFlag) must differ from \(fromFlag)", 95)
        }
        guard !FileManager.default.fileExists(atPath: outURL.path) else {
            fail("refusing to overwrite existing file \(outURL.path)", 95)
        }

        let modelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }
        SessionLogger.shared.start()

        let sourceData: Data
        do {
            sourceData = try Data(contentsOf: sourceURL)
        } catch {
            SessionLogger.shared.shutdown()
            fail("cannot read \(sourceURL.path): \(error.localizedDescription)", 96)
        }

        let result: ModelDerivation.Result
        do {
            result = try ModelDerivation.derive(
                sourceData: sourceData,
                sourceName: sourceURL.lastPathComponent,
                operations: operations,
                newModelID: modelID,
                createdAtUnix: Int64(Date().timeIntervalSince1970),
                build: "\(BuildInfo.buildNumber) (\(BuildInfo.gitHash)\(BuildInfo.gitDirty ? "*" : ""))",
                invocationArguments: CommandLine.arguments,
                renamedTo: newName,
                testSetEvaluation: ModelTestSetEvaluator.modelFiles.blockingEvaluation(file: outURL.lastPathComponent))
        } catch {
            SessionLogger.shared.log("[DERIVE] refused \(sourceURL.lastPathComponent): \(error)")
            SessionLogger.shared.shutdown()
            fail("\(error)", 97)
        }
        result.sourceArchitectureFormat.logLegacyResolutions()
        SessionLogger.shared.log(RunProvenanceLine.line(
            record: result.lineage, seed: nil, engram: result.targetArchitecture.engram))
        // An output whose fp32 training graph could not avoid MPSGraph's wrong
        // fp32 weight gradient is refused before it is written.
        let workaroundPlan: ConvolutionWeightGradientWorkaround.Plan
        do {
            workaroundPlan = try ConvolutionWeightGradientWorkaround.plan(for: result.targetArchitecture)
        } catch {
            SessionLogger.shared.log("[DERIVE] refused \(sourceURL.lastPathComponent): \(error.localizedDescription)")
            SessionLogger.shared.shutdown()
            fail(error.localizedDescription, 97)
        }

        do {
            try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            // Exclusive publish: the existence check above is advisory; this
            // makes "never overwrite" hold even against a race, and the
            // staged rename means a crash never leaves a torn model file.
            try FileSafety.publishNewFile(result.data, to: outURL)
        } catch {
            SessionLogger.shared.shutdown()
            fail("cannot write \(outURL.path): \(error.localizedDescription)", 98)
        }

        let header = "[DERIVE] \(sourceURL.lastPathComponent) (\(result.record.parentModelID)) -> "
            + "\(outURL.lastPathComponent) (\(modelID)); source sha256 \(result.record.sourceSHA256)"
        FileHandle.standardError.write(Data((header + "\n").utf8))
        SessionLogger.shared.log(header)
        if let carried = result.record.trainerState {
            // The [RUN] line above describes the carried record — the run
            // and segment that captured the trainer state, not this derive.
            let line = "[DERIVE]   trainer state carried: lineage run \(result.lineage.run.lineageRunID) segment "
                + "\(result.lineage.run.segmentIndex) (\(carried.segmentID)) at trainer step \(carried.trainerCompletedSteps); "
                + "the output keeps the source's lineage record and continues with --resume-exact"
            FileHandle.standardError.write(Data((line + "\n").utf8))
            SessionLogger.shared.log(line)
        }
        for rewrite in result.rewrites {
            let line = "[DERIVE]   \(rewrite.operation): \(rewrite.tensorName) — \(rewrite.summary)"
            FileHandle.standardError.write(Data((line + "\n").utf8))
            SessionLogger.shared.log(line)
        }
        let summaryLine = "[DERIVE]   architecture: \(result.targetArchitecture.architectureSummary)"
        FileHandle.standardError.write(Data((summaryLine + "\n").utf8))
        SessionLogger.shared.log(summaryLine)
        // These operations never change a tensor's shape, so the size is the
        // source's: guidance only, never a refusal.
        let sizeGuidanceLine = ModelSizeGuidance.forThisMac(architecture: result.targetArchitecture)
            .logLine(event: "--derive-model \(outURL.lastPathComponent)")
        FileHandle.standardError.write(Data((sizeGuidanceLine + "\n").utf8))
        SessionLogger.shared.log(sizeGuidanceLine)
        // Training this output splits the convolutions MPSGraph's fp32 weight
        // gradient gets wrong; say so here, where the precision is chosen.
        if let notice = workaroundPlan.notice(event: "--derive-model \(outURL.lastPathComponent)") {
            FileHandle.standardError.write(Data((notice + "\n").utf8))
            SessionLogger.shared.log(notice)
        }

        // The path on stdout is the deliverable — reuse via --start-model.
        print(outURL.path)
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// The graft path of `handleIfPresent`: resolve the target, build its
    /// fresh tensors, graft, write, exit. Runs on the main thread like the
    /// rest of the CLI (it blocks for the one network build).
    private static func runGraft(fromPath: String, outPath: String, targetValue: String, mapText: String?,
                                 seedArguments: ModelInitSeedArguments, newName: String?,
                                 fail: (String, Int32) -> Never) -> Never {
        let map: GraftMap
        if let mapText {
            do {
                map = try GraftMap.parse(mapText)
            } catch {
                fail("\(error)", 93)
            }
        } else {
            map = .empty
        }
        // The graft's init seed: from the run seed (`--seed`, else the saved
        // settings, through the one resolver) or `--init-seed` (E11).
        // Resolved on the main thread (this CLI path runs there), from the
        // saved settings.
        let initSeedChoice = seedArguments.choice { commandLineSeed in
            MainActor.assumeIsolated { DrewsChessMachineApp.resolveRunRandomSeed(commandLineSeed: commandLineSeed) }
        }
        let resolvedTarget: ArchitecturePresetStore.ResolvedArchitecture
        do {
            resolvedTarget = try ArchitecturePresetStore.resolveArchitecture(nameOrPath: targetValue)
        } catch {
            fail("\(graftToFlag) \(targetValue): \(error)", 93)
        }
        let named = resolvedTarget.named
        let targetLabel = resolvedTarget.sourceName

        let sourceURL = URL(fileURLWithPath: (fromPath as NSString).expandingTildeInPath)
        let outURL = URL(fileURLWithPath: (outPath as NSString).expandingTildeInPath)
        guard outURL.pathExtension.lowercased() == "safetensors" else {
            fail("\(outFlag) must name a .safetensors file (got \(outURL.lastPathComponent))", 95)
        }
        guard sourceURL.standardizedFileURL != outURL.standardizedFileURL else {
            fail("\(outFlag) must differ from \(fromFlag)", 95)
        }
        guard !FileManager.default.fileExists(atPath: outURL.path) else {
            fail("refusing to overwrite existing file \(outURL.path)", 95)
        }

        let modelID = MainActor.assumeIsolated { ModelIDMinter.mint().value }
        SessionLogger.shared.start()
        for line in initSeedChoice.parameterNotes {
            FileHandle.standardError.write(Data((line + "\n").utf8))
            SessionLogger.shared.log(line)
        }
        let seedLine = "[DERIVE] graft onto \(targetLabel): \(initSeedChoice.logText)"
        FileHandle.standardError.write(Data((seedLine + "\n").utf8))
        SessionLogger.shared.log(seedLine)
        // A graft builds the target fresh, so its size is checked here as a
        // new model's is: guidance logged, and a training state larger than
        // physical memory refused before the build.
        let sizeGuidance = ModelSizeGuidance.forThisMac(architecture: named.architecture)
        let sizeGuidanceLine = sizeGuidance.logLine(event: "--derive-model graft onto \(targetLabel)")
        FileHandle.standardError.write(Data((sizeGuidanceLine + "\n").utf8))
        SessionLogger.shared.log(sizeGuidanceLine)
        do {
            try sizeGuidance.requireTrainingStateFitsInPhysicalMemory()
        } catch {
            SessionLogger.shared.log("[DERIVE] graft refused onto \(targetLabel): \(error)")
            SessionLogger.shared.shutdown()
            fail("\(graftToFlag) \(targetValue): \(error)", 97)
        }
        // The fp32 conv weight-gradient workaround, as for a new model: noted when
        // the target's fp32 training graph splits convolutions, refused when it
        // could not.
        do {
            let workaroundPlan = try ConvolutionWeightGradientWorkaround.plan(for: named.architecture)
            if let notice = workaroundPlan.notice(event: "--derive-model graft onto \(targetLabel)") {
                FileHandle.standardError.write(Data((notice + "\n").utf8))
                SessionLogger.shared.log(notice)
            }
        } catch {
            SessionLogger.shared.log("[DERIVE] graft refused onto \(targetLabel): \(error.localizedDescription)")
            SessionLogger.shared.shutdown()
            fail("\(graftToFlag) \(targetValue): \(error.localizedDescription)", 97)
        }

        let sourceData: Data
        do {
            sourceData = try Data(contentsOf: sourceURL)
        } catch {
            SessionLogger.shared.shutdown()
            fail("cannot read \(sourceURL.path): \(error.localizedDescription)", 96)
        }

        let result: ModelDerivation.GraftResult
        do {
            let fresh = try GraftFreshTarget.build(architecture: named.architecture, initSeed: initSeedChoice.initSeed)
            result = try ModelDerivation.graft(
                sourceData: sourceData,
                sourceName: sourceURL.lastPathComponent,
                fresh: fresh,
                targetLabel: targetLabel,
                targetPreset: resolvedTarget.presetName,
                map: map,
                initSeedOrigin: initSeedChoice.source,
                newModelID: modelID,
                createdAtUnix: Int64(Date().timeIntervalSince1970),
                build: "\(BuildInfo.buildNumber) (\(BuildInfo.gitHash)\(BuildInfo.gitDirty ? "*" : ""))",
                invocationArguments: CommandLine.arguments,
                renamedTo: newName,
                testSetEvaluation: ModelTestSetEvaluator.modelFiles.blockingEvaluation(file: outURL.lastPathComponent))
        } catch {
            SessionLogger.shared.log("[DERIVE] graft refused \(sourceURL.lastPathComponent): \(error)")
            SessionLogger.shared.shutdown()
            fail("\(error)", 97)
        }
        result.sourceArchitectureFormat.logLegacyResolutions()
        SessionLogger.shared.log(RunProvenanceLine.line(
            record: result.lineage, seed: initSeedChoice.runSeed, engram: result.targetArchitecture.engram))

        do {
            try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            // Exclusive publish, as for every derive: never overwrites, never
            // leaves a torn file.
            try FileSafety.publishNewFile(result.data, to: outURL)
        } catch {
            SessionLogger.shared.shutdown()
            fail("cannot write \(outURL.path): \(error.localizedDescription)", 98)
        }

        var lines = [
            "[DERIVE] \(sourceURL.lastPathComponent) (\(result.record.parentModelID)) -> \(outURL.lastPathComponent) "
                + "(\(modelID)) by graft onto \(targetLabel); source sha256 \(result.record.sourceSHA256)",
            "[DERIVE]   copied \(result.copied.count), initialized \(result.initialized.count), "
                + "dropped \(result.dropped.count)",
        ]
        if let trainerState = result.trainerState {
            lines.append("[DERIVE]   trainer state carried: lineage run \(result.lineage.run.lineageRunID) segment "
                + "\(result.lineage.run.segmentIndex) (\(result.lineage.run.segmentID)) at trainer step "
                + "\(trainerState.trainerCompletedSteps); added Engram branch(es) "
                + "\(trainerState.addedEngramBranches.joined(separator: ", ")); velocity copied \(trainerState.copiedVelocity.count), "
                + "zero \(trainerState.zeroVelocity.count); continue with --resume-exact --accept-inexact graft")
        }
        lines += result.initialized.map { "[DERIVE]   initialized \($0)" }
        lines += result.dropped.map { "[DERIVE]   dropped \($0)" }
        lines.append("[DERIVE]   architecture: \(result.targetArchitecture.architectureSummary)")
        for line in lines {
            FileHandle.standardError.write(Data((line + "\n").utf8))
            SessionLogger.shared.log(line)
        }
        // The path on stdout is the deliverable — reuse via --start-model.
        print(outURL.path)
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }
}
