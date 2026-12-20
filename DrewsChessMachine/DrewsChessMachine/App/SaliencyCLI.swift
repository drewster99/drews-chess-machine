import Foundation

/// `--saliency <model> --saliency-out <new folder> [--ablation-set large|wide|200 | --probe-set-file <set.json>]
/// [--saliency-puzzles <n>] [--saliency-select missed|solved] [--ablation-chunk-positions <n>] [--saliency-pilot]`:
/// A6, board saliency for a chosen move, through F5's input-gradient network
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md` A6 and F5, phase 9;
/// the pure parts are `Saliency` and `InputGradientNetwork`).
///
/// 1. Production scores the set; `--saliency-puzzles` (default 1,000) of the
///    missed (default) or solved (`--saliency-select solved`) puzzles with a
///    margin (a rival exists) are drawn (stream `saliency.puzzles`, seed 11).
///    Solved puzzles answer the other half of A6's question: what the
///    network looks at when it finds the move, against what it looked at
///    when it did not (completion plan C2).
/// 2. Per puzzle, against its frozen margin (P's legal accepted moves against
///    production's rival on P): every square's board edit and plane occlusion
///    scored by production, each puzzle's variants in one submission with P
///    itself (the baseline at the same batch shape); gradient × input through
///    the fp32 input-gradient network.
/// 3. The same three maps from a network of the same architecture with random
///    weights (seed 12): the sanity check.
/// 4. Checks: the fp32 network's margin gradient against a central
///    difference on the halfmove-clock plane (17 in the basic encodings, the
///    one continuous plane), and the fp32 network's margins against
///    production's (`InputGradientNetwork.maximumSolveDifferenceFraction`).
///
/// Output: `manifest.json`, `puzzles.jsonl` (one line per puzzle, both
/// networks' maps by board square) and `summary.json` (per theme, maps
/// aligned on the solution move's from-square; method agreement; the checks).
/// `--saliency-pilot` instead runs the pilot ladder's rung at the chunk given:
/// the gradient network over the whole set (solve bits and margins against
/// production, the plane-17 check on every position), written to
/// `pilot-<chunk>.json`.
///
/// Exit status: 0 done; 160 usage; 161 model or set unusable; 162 output
/// unusable; 163 a pass failed; 164 a check failed (the report is written
/// first).
enum SaliencyCLI {
    static let flag = "--saliency"
    static let outFlag = "--saliency-out"
    static let puzzlesFlag = "--saliency-puzzles"
    static let pilotFlag = "--saliency-pilot"
    static let selectFlag = "--saliency-select"
    /// `puzzle_selection` was added inside schema 1: a manifest without it
    /// was written by a build that drew missed puzzles only (the one
    /// selection those builds had), so readers take its absence as that
    /// fact (`SaliencyProduct.Manifest`), as a resume reads a pre-feature
    /// value.
    static let schema = 1
    static let puzzleStreamName = "saliency.puzzles"
    static let puzzleSeed: UInt64 = 11
    static let randomInitSeed: UInt64 = 12
    /// The continuous plane the finite-difference check moves.
    static let continuousPlaneLabel = "halfmove_clock"

    private enum ExitCode: Int32 {
        case usage = 160
        case inputUnusable = 161
        case outputUnusable = 162
        case passFailed = 163
        case checkFailed = 164
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[SALIENCY] " + message + "\n").utf8))
        SessionLogger.shared.log("[SALIENCY] " + message)
    }

    struct Options: Equatable {
        let modelURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let puzzles: Int
        let selection: SaliencyPuzzleSelection
        let chunk: Int
        let pilot: Bool

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag, puzzlesFlag,
                             selectFlag, AblationInterventionRun.chunkFlag],
                switchFlags: [pilotFlag])
            let chunk = try arguments.positiveInt(AblationInterventionRun.chunkFlag, defaultValue: AblationMapCLI.chunkPositions)
            guard chunk <= AblationMapCLI.chunkPositions else {
                throw InsightCLIArguments.UsageError(
                    message: "\(AblationInterventionRun.chunkFlag) is at most \(AblationMapCLI.chunkPositions), got \(chunk)")
            }
            let set: AblationMapCLI.PuzzleSet
            switch (arguments.values[AblationMapCLI.setFlag], arguments.values[ProbeModelCLI.setFileFlag]) {
            case (nil, nil): set = .large
            case (let name?, nil): set = try AblationIndexCLI.bundledOrLarge(name)
            case (nil, let path?): set = .file(path)
            case (.some, .some):
                throw InsightCLIArguments.UsageError(message: "\(AblationMapCLI.setFlag) and \(ProbeModelCLI.setFileFlag) are exclusive")
            }
            let pilot = arguments.switches.contains(pilotFlag)
            if pilot, arguments.values[puzzlesFlag] != nil || arguments.values[selectFlag] != nil {
                throw InsightCLIArguments.UsageError(message: "\(pilotFlag) runs on the whole set: no \(puzzlesFlag) or \(selectFlag)")
            }
            let selection: SaliencyPuzzleSelection
            if let name = arguments.values[selectFlag] {
                guard let parsed = SaliencyPuzzleSelection(rawValue: name) else {
                    throw InsightCLIArguments.UsageError(
                        message: "\(selectFlag) is one of \(SaliencyPuzzleSelection.allCases.map(\.rawValue).joined(separator: ", ")), got \(name)")
                }
                selection = parsed
            } else {
                selection = .missed
            }
            return Options(modelURL: try arguments.url(flag), outURL: try arguments.url(outFlag), set: set,
                           puzzles: try arguments.positiveInt(puzzlesFlag, defaultValue: 1_000), selection: selection,
                           chunk: chunk, pilot: pilot)
        }
    }

    /// One puzzle's frozen target: P, its legal accepted moves and the rival.
    struct Target: SaliencyTarget {
        let puzzleIndex: Int
        let probe: TacticalProbe
        let accepted: [ActivationPatching.MoveIndex]
        let rival: ActivationPatching.MoveIndex
        let planes: [Float]

        var name: String { probe.name }
        var state: GameState { probe.state }
    }

    /// One network's maps of one puzzle (saliency = m(P) − m(variant), by
    /// board square).
    struct Maps: Sendable {
        /// m(P) in the occlusion submission and in the edit submission.
        let occlusionBaseline: Double
        let editBaseline: Double
        let occlusion: [Double?]
        let edits: [Double?]
        let editStatus: [Saliency.EditStatus]
        let gradientTimesInput: [Double?]
        let wholeBoard: Double
        /// The fp32 network's margin of P, and whether its top legal move is
        /// an accepted one.
        let gradientMargin: Double
        let gradientSolved: Bool
        /// Σ ∂m/∂x over the continuous plane's 64 squares, and the central
        /// difference of m moving that plane on every square.
        let continuousPlaneGradient: Double
        let continuousPlaneFiniteDifference: Double
        /// The accepted move with the largest logit in the occlusion baseline.
        let solutionPolicyIndex: Int
    }

    /// The puzzles A6 may draw for `selection`: production solved them
    /// (`solved[i] == 1`) or missed them, and they have a margin (a finite
    /// frozen margin: a legal non-accepted rival exists). In puzzle order.
    static func candidatePuzzles(solved: [UInt8], frozenMargins: [Float], selection: SaliencyPuzzleSelection) -> [Int] {
        let wanted: UInt8 = selection == .solved ? 1 : 0
        return solved.indices.filter { solved[$0] == wanted && frozenMargins[$0].isFinite }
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
        let file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity, battery: ProbeModelCLI.ProbeBattery
        do {
            (file, identity) = try AblationRunFolder.loadModel(at: options.modelURL)
            battery = try AblationMapCLI.openBattery(for: options.set)
            guard file.architecture.valueHeadStyle == .wdlSoftmax else {
                throw AblationError.passFailed("saliency reads W/D/L value heads only")
            }
            guard InputGradientNetwork.planeIndex(analyzerLabel: continuousPlaneLabel,
                                                  encoding: file.architecture.inputEncoding) != nil else {
                throw AblationError.passFailed("the model's encoding has no \(continuousPlaneLabel) plane")
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        do {
            if try FileSafety.existingItem(at: options.outURL) == nil {
                _ = try FileSafety.createNewDirectory(at: options.outURL)
            } else if !options.pilot {
                fail("error: \(options.outURL.path) exists; saliency writes to a new folder", code: .outputUnusable)
            } else {
                guard try FileSafety.existingItem(at: options.outURL)?.kind == .directory else {
                    fail("error: \(options.outURL.path) is not a folder", code: .outputUnusable)
                }
            }
        } catch {
            fail("error: \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        if options.pilot {
            pilot(options: options, file: file, identity: identity, battery: battery)
        } else {
            run(options: options, file: file, identity: identity, battery: battery)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - Networks and passes

    /// Production inference holding `weights` (base tensors first).
    static func productionNetwork(architecture: NetworkArchitecture, weights: [[Float]]) throws -> ChessMPSNetwork {
        let network = try ChessMPSNetwork(.overwrittenByLoad, arch: architecture)
        let baseCount = network.network.trainableVariables.count + network.network.bnRunningStatsVariables.count
        guard weights.count >= baseCount else {
            throw AblationError.passFailed("the weights hold \(weights.count) tensors, fewer than the network's \(baseCount)")
        }
        try runBlocking { try await network.network.loadWeights(Array(weights.prefix(baseCount))) }
        return network
    }

    /// A network of `architecture` with random weights (seeded init, BN
    /// running statistics at their initial values): the sanity check's.
    static func randomWeights(architecture: NetworkArchitecture) throws -> [[Float]] {
        let seeded = try ChessNetwork(arch: architecture, bnMode: .inference, initialization: .seeded(initSeed: randomInitSeed))
        seeded.commandQueue.label = "SaliencyCLI.random"
        return try runBlocking { try await seeded.exportWeights() }
    }

    /// `network`'s raw policy logits and W/D/L probabilities on `count`
    /// boards (one submission); non-finite outputs are refused.
    static func rawPass(_ network: ChessMPSNetwork, boards: [Float], count: Int) throws -> (policy: [Float], wdl: [Float]) {
        let box = SyncBox<([Float], [Float])?>(nil)
        try runBlocking {
            try await network.evaluateBatched(batchBoards: boards, count: count) { policy, _, wdl in
                box.value = (Array(policy), Array(wdl))
            }
        }
        guard let out = box.value, out.0.count == count * ChessNetwork.policySize, out.1.count == count * 3 else {
            throw AblationError.passFailed("a production pass of \(count) positions returned no or misshaped outputs")
        }
        guard out.0.allSatisfy(\.isFinite), out.1.allSatisfy(\.isFinite) else {
            throw AblationError.passFailed("a production pass of \(count) positions returned non-finite outputs")
        }
        return out
    }

    /// The frozen margin of row `row` of `policy`.
    static func margin<T: SaliencyTarget>(_ policy: [Float], row: Int, target: T) -> Double {
        policy.withUnsafeBufferPointer { all in
            let size = ChessNetwork.policySize
            return ActivationPatching.frozenMargin(logits: UnsafeBufferPointer(rebasing: all[(row * size)..<((row + 1) * size)]),
                                                   accepted: target.accepted, rival: target.rival)
        }
    }

    /// One submission's wall time and the GPU time the flight recorder
    /// measured for it (nil when it recorded none).
    struct SubmissionTime: Sendable {
        let wallSeconds: Double
        let gpuMilliseconds: Double?
    }

    /// One input-gradient pass, non-finite outputs refused, and each margin
    /// checked against `PolicyMargin` on the pass's own logits.
    static func gradientPass<T: SaliencyTarget>(_ network: ChessNetwork, boards: [Float], targets: ArraySlice<T>)
        throws -> (result: ChessNetwork.InputGradientPassResult, time: SubmissionTime) {
        let accepted = try InputGradientNetwork.acceptedTargets(targets.map { $0.accepted.map(\.policyIndex) })
        let rivals = targets.map { Int32($0.rival.policyIndex) }
        let started = Date()
        let result = try autoreleasepool {
            try runBlocking {
                try await network.evaluateInputGradient(boards: boards, count: targets.count, acceptedTargets: accepted, rivals: rivals)
            }
        }
        let wall = Date().timeIntervalSince(started)
        let label = network.commandQueue.label
        let gpu = GPUFlightRecorder.shared.snapshot().last { $0.stage == .inputGradient && $0.queue == label }?.gpuMilliseconds
        guard result.margins.allSatisfy(\.isFinite), result.gradients.allSatisfy(\.isFinite), result.policy.allSatisfy(\.isFinite),
              result.valueProbs.allSatisfy(\.isFinite) else {
            throw AblationError.passFailed("an input-gradient pass of \(targets.count) positions returned non-finite outputs")
        }
        let size = ChessNetwork.policySize
        for (row, target) in targets.enumerated() {
            guard InputGradientNetwork.maskExcludes(logits: result.policy[(row * size)..<((row + 1) * size)],
                                                    accepted: target.accepted.map(\.policyIndex)) else {
                throw AblationError.passFailed("puzzle \(target.name): a logit within 1e9 of the accepted moves "
                    + "defeats the margin's mask")
            }
            let reference = margin(result.policy, row: row, target: target)
            guard InputGradientNetwork.marginsAgree(graph: Double(result.margins[row]), reference: reference) else {
                throw AblationError.passFailed("puzzle \(target.name): the graph's margin \(result.margins[row]) is not "
                    + "PolicyMargin's \(reference) on the same logits")
            }
        }
        return (result, SubmissionTime(wallSeconds: wall, gpuMilliseconds: gpu))
    }

    /// Per target: m(P) and m(P with the continuous plane at ±step) through
    /// the gradient network, and the gradient's sum over that plane — in
    /// submissions of `chunk`, the same partition for all three.
    struct ContinuousPlaneCheck: Sendable {
        let gradient: [Double]
        let finiteDifference: [Double]

        var agreeing: Int {
            zip(gradient, finiteDifference).filter { InputGradientNetwork.agrees(gradient: $0, finiteDifference: $1) }.count
        }

        /// The median, 99th percentile and largest relative error.
        var relativeErrors: [String: Any] {
            let errors = zip(gradient, finiteDifference).map {
                InputGradientNetwork.relativeError(gradient: $0, finiteDifference: $1)
            }.sorted()
            // No position measured: each statistic is null (not available),
            // never 0 and never a missing key.
            guard let median = AblationPropagation.median(errors), let largest = errors.last else {
                return ["median": NSNull(), "p99": NSNull(), "max": NSNull()]
            }
            return ["median": median, "p99": errors[min(errors.count - 1, errors.count * 99 / 100)], "max": largest]
        }
    }

    /// What `gradientPasses` measured besides the chunks it hands back.
    struct GradientPasses: Sendable {
        let check: ContinuousPlaneCheck
        /// Every submission (three per chunk: P, +step, −step).
        let times: [SubmissionTime]

        /// Wall and GPU time per submission: median and largest, and how
        /// many submissions the flight recorder gave no GPU time for.
        var timing: [String: Any] {
            let wall = times.map(\.wallSeconds).sorted()
            let gpu = times.compactMap(\.gpuMilliseconds).sorted()
            // Medians by the one definition (the mean of the two middle
            // values for an even count); none is null, never 0.
            let gpuMedian: Any = AblationPropagation.median(gpu).map { $0 as Any } ?? NSNull()
            let gpuMax: Any = gpu.last.map { $0 as Any } ?? NSNull()
            let wallMedian: Any = AblationPropagation.median(wall).map { $0 as Any } ?? NSNull()
            let wallMax: Any = wall.last.map { $0 as Any } ?? NSNull()
            return ["submissions": times.count,
                    "wall_seconds_median": wallMedian, "wall_seconds_max": wallMax,
                    "gpu_ms_median": gpuMedian, "gpu_ms_max": gpuMax, "gpu_ms_missing": times.count - gpu.count]
        }
    }

    /// The input-gradient passes of `targets` in submissions of `chunk`:
    /// each chunk's result handed to `onChunk` with its first target's
    /// index, then the plane check and every submission's time.
    static func gradientPasses<T: SaliencyTarget>(_ network: ChessNetwork, targets: [T], chunk: Int, plane: Int, planesPerPosition: Int,
                               onChunk: (Int, ChessNetwork.InputGradientPassResult) throws -> Void) throws -> GradientPasses {
        var gradient: [Double] = []
        var finiteDifference: [Double] = []
        var times: [SubmissionTime] = []
        let step = InputGradientNetwork.finiteDifferenceStep
        var start = 0
        while start < targets.count {
            let end = min(start + chunk, targets.count)
            let slice = targets[start..<end]
            let boards = slice.flatMap(\.planes)
            let base = try gradientPass(network, boards: boards, targets: slice)
            let up = try gradientPass(network, boards: InputGradientNetwork.shifting(
                plane: plane, by: step, in: boards, planesPerPosition: planesPerPosition), targets: slice)
            let down = try gradientPass(network, boards: InputGradientNetwork.shifting(
                plane: plane, by: -step, in: boards, planesPerPosition: planesPerPosition), targets: slice)
            times += [base.time, up.time, down.time]
            let width = planesPerPosition * 64
            for row in 0..<slice.count {
                var sum = 0.0
                for square in 0..<64 { sum += Double(base.result.gradients[row * width + plane * 64 + square]) }
                gradient.append(sum)
                finiteDifference.append((Double(up.result.margins[row]) - Double(down.result.margins[row])) / (2 * Double(step)))
            }
            try onChunk(start, base.result)
            start = end
        }
        return GradientPasses(check: ContinuousPlaneCheck(gradient: gradient, finiteDifference: finiteDifference), times: times)
    }

    // MARK: - Targets

    /// Each puzzle of `probes` with a margin in `production`: its legal
    /// accepted moves and production's own rival.
    static func target(index: Int, probe: TacticalProbe, rival storedRival: UInt16, encoding: InputEncoding) -> Target? {
        guard storedRival != AblationPassRecord.noPolicyIndex else { return nil }
        let player = probe.state.currentPlayer
        let legal = MoveGenerator.legalMoves(for: probe.state)
        let accepted = legal.filter { probe.acceptable.contains($0) }
            .map { ActivationPatching.MoveIndex(move: $0, policyIndex: PolicyEncoding.policyIndex($0, currentPlayer: player)) }
            .sorted { $0.policyIndex < $1.policyIndex }
        guard !accepted.isEmpty,
              let rivalMove = legal.first(where: { PolicyEncoding.policyIndex($0, currentPlayer: player) == Int(storedRival) }) else {
            return nil
        }
        return Target(puzzleIndex: index, probe: probe, accepted: accepted,
                      rival: .init(move: rivalMove, policyIndex: Int(storedRival)),
                      planes: BoardEncoder.encode(probe.state, encoding: encoding))
    }

    // MARK: - Pilot

    /// The pilot ladder's rung at `options.chunk` (V-pilot): the gradient
    /// network over the whole set against production, and the plane check.
    private static func pilot(options: Options, file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity,
                              battery: ProbeModelCLI.ProbeBattery) {
        let arch = file.architecture
        let probes = battery.testSet.probes
        let classes = arch.valueHeadClasses
        let started = Date()
        do {
            let boards = probes.map { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
            let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes,
                                                                 chunk: options.chunk)
            guard let rivals = production.rival, let productionMargins = production.margin else {
                throw AblationError.passFailed("the production record has no margin block")
            }
            let targets = probes.indices.compactMap {
                target(index: $0, probe: probes[$0], rival: rivals[$0], encoding: arch.inputEncoding)
            }
            let network = try InputGradientNetwork.make(architecture: arch, weights: file.weights, label: "SaliencyCLI.pilot")
            guard let plane = InputGradientNetwork.planeIndex(analyzerLabel: continuousPlaneLabel, encoding: arch.inputEncoding) else {
                throw AblationError.passFailed("no \(continuousPlaneLabel) plane")
            }
            var record = AblationPassRecord(classes: classes)
            var largestMarginDifference = 0.0
            let passes = try gradientPasses(network, targets: targets, chunk: options.chunk, plane: plane,
                                            planesPerPosition: arch.inputPlanes) { start, result in
                let slice = targets[start..<min(start + options.chunk, targets.count)]
                _ = try record.append(probes: ArraySlice(slice.map(\.probe)), policy: result.policy, valueProbs: result.valueProbs)
                for (row, target) in slice.enumerated() {
                    largestMarginDifference = max(largestMarginDifference,
                                                  abs(Double(result.margins[row]) - Double(productionMargins[target.puzzleIndex])))
                }
            }
            let check = passes.check
            let solveDifferences = zip(targets, record.solved).filter { production.solved[$0.puzzleIndex] != $1 }.count
            let withinBound = Double(solveDifferences) <= InputGradientNetwork.maximumSolveDifferenceFraction * Double(targets.count)
            let agreement = Double(check.agreeing) / Double(max(targets.count, 1))
            let report: [String: Any] = [
                "schema": schema, "chunk_positions": options.chunk, "puzzles": probes.count, "positions": targets.count,
                "puzzles_without_rival": probes.count - targets.count, "set": battery.label,
                "model_file_sha256": identity.fileSHA256, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash,
                "fp32_vs_production_solve_differences": solveDifferences,
                "fp32_within_bound": withinBound,
                "fp32_bound_fraction": InputGradientNetwork.maximumSolveDifferenceFraction,
                "fp32_vs_production_max_abs_margin_difference": largestMarginDifference,
                "plane": plane, "finite_difference_step": Double(InputGradientNetwork.finiteDifferenceStep),
                "finite_difference_agreeing": check.agreeing,
                "finite_difference_agreement": agreement,
                "finite_difference_relative_error": check.relativeErrors,
                "finite_difference_tolerance": ["relative": InputGradientNetwork.finiteDifferenceRelativeTolerance,
                                                "absolute": InputGradientNetwork.finiteDifferenceAbsoluteTolerance,
                                                "required_agreement": InputGradientNetwork.finiteDifferenceRequiredAgreement],
                "submission_timing": passes.timing,
                "submissions": passes.times.map {
                    ["wall_seconds": $0.wallSeconds, "gpu_ms": $0.gpuMilliseconds.map { $0 as Any } ?? NSNull()] as [String: Any]
                },
                "seconds": Date().timeIntervalSince(started),
            ]
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(report),
                                            at: options.outURL.appendingPathComponent("pilot-\(options.chunk).json"))
            say(String(format: "pilot chunk %d: fp32 vs production %d of %d solve differences, max |Δ margin| %.4g; plane %d "
                       + "finite difference agrees on %d of %d; %d submissions, largest %.2f s wall",
                       options.chunk, solveDifferences, targets.count, largestMarginDifference, plane, check.agreeing,
                       targets.count, passes.times.count, passes.times.map(\.wallSeconds).max() ?? 0))
            if !withinBound || agreement < InputGradientNetwork.finiteDifferenceRequiredAgreement {
                fail("error: pilot chunk \(options.chunk) fails the fp32 bound or the finite-difference check (report written)",
                     code: .checkFailed)
            }
        } catch {
            fail("error: pilot: \(error.localizedDescription)", code: .passFailed)
        }
    }

    // MARK: - The run

    /// One network's maps of every target: `measure`, with the fp32
    /// network's own solved bit of each puzzle (its top legal move accepted,
    /// scored by the puzzle scorer over every legal move), which the
    /// allowance against production compares.
    static func maps(production: ChessMPSNetwork, gradient: ChessNetwork, targets: [Target], encoding: InputEncoding,
                     planesPerPosition: Int, chunk: Int, plane: Int, solutionFrom reference: [Int]?) throws -> [Maps] {
        var gradientRecord = AblationPassRecord(classes: 3)
        let measured = try measure(production: production, gradient: gradient, targets: targets, encoding: encoding,
                                   planesPerPosition: planesPerPosition, chunk: chunk, plane: plane,
                                   solutionFrom: reference) { start, result in
            _ = try gradientRecord.append(probes: ArraySlice(targets[start..<(start + result.margins.count)].map(\.probe)),
                                          policy: result.policy, valueProbs: result.valueProbs)
        }
        return measured.indices.map { k in
            let m = measured[k]
            return Maps(occlusionBaseline: m.occlusionBaseline, editBaseline: m.editBaseline, occlusion: m.occlusion,
                        edits: m.edits, editStatus: m.editStatus, gradientTimesInput: m.gradientTimesInput,
                        wholeBoard: m.wholeBoard, gradientMargin: m.gradientMargin,
                        gradientSolved: gradientRecord.solved[k] == 1,
                        continuousPlaneGradient: m.continuousPlaneGradient,
                        continuousPlaneFiniteDifference: m.continuousPlaneFiniteDifference,
                        solutionPolicyIndex: m.solutionPolicyIndex)
        }
    }

    /// One target's three maps without the fp32 network's solved bit (which
    /// needs a puzzle to score): what `maps` and the browser's position
    /// microscope (A11) both measure.
    struct Measured: Sendable {
        let occlusionBaseline: Double
        let editBaseline: Double
        let occlusion: [Double?]
        let edits: [Double?]
        let editStatus: [Saliency.EditStatus]
        let gradientTimesInput: [Double?]
        let wholeBoard: Double
        let gradientMargin: Double
        let continuousPlaneGradient: Double
        let continuousPlaneFiniteDifference: Double
        let solutionPolicyIndex: Int
    }

    /// Every target's occlusion, edit and gradient × input maps, the
    /// plane check, and each gradient chunk handed to `onGradientChunk`
    /// (with its first target's index) as it is measured.
    static func measure<T: SaliencyTarget>(production: ChessMPSNetwork, gradient: ChessNetwork, targets: [T], encoding: InputEncoding,
                                           planesPerPosition: Int, chunk: Int, plane: Int, solutionFrom reference: [Int]?,
                                           onGradientChunk: (Int, ChessNetwork.InputGradientPassResult) throws -> Void) throws -> [Measured] {
        let size = ChessNetwork.policySize
        // Occlusion: P then its 64 occlusions per puzzle.
        var occlusionBaseline = [Double](repeating: .nan, count: targets.count)
        var occlusion = [[Double?]](repeating: [], count: targets.count)
        var solution = [Int](repeating: -1, count: targets.count)
        for range in try Saliency.chunks(groupSizes: Array(repeating: 65, count: targets.count), capacity: chunk) {
            var boards: [Float] = []
            for k in range {
                boards += targets[k].planes
                for square in 0..<64 {
                    boards += Saliency.occluding(square: square, in: targets[k].planes, encoding: encoding, mover: targets[k].mover)
                }
            }
            let out = try autoreleasepool { try rawPass(production, boards: boards, count: range.count * 65) }
            for (offset, k) in range.enumerated() {
                let base = offset * 65
                let m0 = margin(out.policy, row: base, target: targets[k])
                occlusionBaseline[k] = m0
                occlusion[k] = (0..<64).map { m0 - margin(out.policy, row: base + 1 + $0, target: targets[k]) }
                solution[k] = targets[k].accepted.max { out.policy[base * size + $0.policyIndex] < out.policy[base * size + $1.policyIndex] }?
                    .policyIndex ?? -1
            }
        }
        // Edits: P then its measured edits per puzzle.
        let edits = targets.map { Saliency.edits(of: $0.state, accepted: $0.accepted, rival: $0.rival) }
        let measured = edits.map { $0.filter { $0.status == .measured } }
        var editBaseline = [Double](repeating: .nan, count: targets.count)
        var editMaps = [[Double?]](repeating: Array(repeating: nil, count: 64), count: targets.count)
        for range in try Saliency.chunks(groupSizes: measured.map { $0.count + 1 }, capacity: chunk) {
            var boards: [Float] = []
            var rows = 0
            for k in range {
                boards += targets[k].planes
                for edit in measured[k] {
                    guard let state = edit.state else { preconditionFailure("a measured edit holds its position") }
                    boards += BoardEncoder.encode(state, encoding: encoding)
                }
                rows += measured[k].count + 1
            }
            let out = try autoreleasepool { try rawPass(production, boards: boards, count: rows) }
            var row = 0
            for k in range {
                let m0 = margin(out.policy, row: row, target: targets[k])
                editBaseline[k] = m0
                for (offset, edit) in measured[k].enumerated() {
                    editMaps[k][edit.square] = m0 - margin(out.policy, row: row + 1 + offset, target: targets[k])
                }
                row += measured[k].count + 1
            }
        }
        // Gradient × input, and the plane check.
        var attributions = [InputGradientNetwork.Attribution?](repeating: nil, count: targets.count)
        var gradientMargins = [Double](repeating: .nan, count: targets.count)
        let width = planesPerPosition * 64
        let check = try gradientPasses(gradient, targets: targets, chunk: chunk, plane: plane,
                                       planesPerPosition: planesPerPosition) { start, result in
            try onGradientChunk(start, result)
            for row in 0..<(result.margins.count) {
                let k = start + row
                gradientMargins[k] = Double(result.margins[row])
                attributions[k] = InputGradientNetwork.attribution(
                    gradient: result.gradients[(row * width)..<((row + 1) * width)], planes: targets[k].planes[...],
                    encoding: encoding, mover: targets[k].mover)
            }
        }.check
        return try targets.indices.map { k in
            guard let attribution = attributions[k] else { throw AblationError.passFailed("no gradient for target \(k)") }
            return Measured(occlusionBaseline: occlusionBaseline[k], editBaseline: editBaseline[k], occlusion: occlusion[k],
                            edits: editMaps[k], editStatus: edits[k].map(\.status),
                            gradientTimesInput: attribution.squares.map { Optional($0) },
                            wholeBoard: attribution.wholeBoard, gradientMargin: gradientMargins[k],
                            continuousPlaneGradient: check.gradient[k], continuousPlaneFiniteDifference: check.finiteDifference[k],
                            solutionPolicyIndex: reference?[k] ?? solution[k])
        }
    }

    private static func run(options: Options, file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity,
                            battery: ProbeModelCLI.ProbeBattery) {
        let arch = file.architecture
        let encoding = arch.inputEncoding
        let probes = battery.testSet.probes
        let classes = arch.valueHeadClasses
        let started = Date()
        guard let plane = InputGradientNetwork.planeIndex(analyzerLabel: continuousPlaneLabel, encoding: encoding) else {
            fail("error: no \(continuousPlaneLabel) plane", code: .inputUnusable)
        }
        let targets: [Target]
        let candidateCount: Int
        let productionFrozen: [Float]
        let productionSolved: [UInt8]
        do {
            let boards = probes.map { BoardEncoder.encode($0.state, encoding: encoding) }
            let production = try AblationMapCLI.productionRecord(file: file, probes: probes, boards: boards, classes: classes,
                                                                 chunk: options.chunk)
            guard let rivals = production.rival, let frozen = production.frozenMargin else {
                throw AblationError.passFailed("the production record has no margin block")
            }
            productionFrozen = frozen
            productionSolved = production.solved
            let candidates = candidatePuzzles(solved: production.solved, frozenMargins: frozen, selection: options.selection)
            candidateCount = candidates.count
            var random = DCMRandomStreams(masterSeed: puzzleSeed).generator(.probe(name: puzzleStreamName, trainerStep: 0))
            let drawn = Array(candidates.shuffled(using: &random).prefix(options.puzzles))
            targets = drawn.compactMap { target(index: $0, probe: probes[$0], rival: rivals[$0], encoding: encoding) }
            guard targets.count == drawn.count else {
                throw AblationError.passFailed("\(drawn.count - targets.count) drawn puzzles lost their rival")
            }
        } catch {
            fail("error: production pass: \(error.localizedDescription)", code: .passFailed)
        }
        say("drew \(targets.count) of \(candidateCount) \(options.selection.rawValue) puzzles with a margin")
        let trained: [Maps]
        let random: [Maps]
        do {
            let production = try productionNetwork(architecture: arch, weights: file.weights)
            let gradient = try InputGradientNetwork.make(architecture: arch, weights: file.weights, label: "SaliencyCLI.trained")
            trained = try maps(production: production, gradient: gradient, targets: targets, encoding: encoding,
                               planesPerPosition: arch.inputPlanes, chunk: options.chunk, plane: plane, solutionFrom: nil)
            say(String(format: "trained maps in %.1f s", Date().timeIntervalSince(started)))
            let weights = try randomWeights(architecture: arch)
            let randomProduction = try productionNetwork(architecture: arch, weights: weights)
            let randomGradient = try InputGradientNetwork.make(architecture: arch, weights: weights, label: "SaliencyCLI.random")
            random = try maps(production: randomProduction, gradient: randomGradient, targets: targets, encoding: encoding,
                              planesPerPosition: arch.inputPlanes, chunk: options.chunk, plane: plane,
                              solutionFrom: trained.map(\.solutionPolicyIndex))
            say(String(format: "random-weight maps in %.1f s", Date().timeIntervalSince(started)))
        } catch {
            fail("error: saliency passes: \(error.localizedDescription)", code: .passFailed)
        }
        let summary = SaliencySummary.make(targets: targets, trained: trained, random: random,
                                           productionFrozen: targets.map { Double(productionFrozen[$0.puzzleIndex]) },
                                           productionSolved: targets.map { productionSolved[$0.puzzleIndex] == 1 },
                                           themes: targets.map { battery.puzzleMetadata[$0.probe.name]?.themeTags ?? [] },
                                           encoding: encoding, trunkOnly: InputGradientNetwork.trunkOnly(arch))
        do {
            var jsonl = Data()
            for (k, target) in targets.enumerated() {
                let metadata = battery.puzzleMetadata[target.probe.name]
                let line = SaliencySummary.puzzleLine(target: target, trained: trained[k], random: random[k],
                                                      productionFrozen: Double(productionFrozen[target.puzzleIndex]),
                                                      themes: metadata?.themeTags ?? [], rating: metadata?.rating,
                                                      encoding: encoding)
                jsonl.append(try ProbeModelCLI.encodeLine(line))
                jsonl.append(0x0A)
            }
            _ = try FileSafety.writeNewFile(jsonl, at: options.outURL.appendingPathComponent("puzzles.jsonl"))
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(summary.object),
                                            at: options.outURL.appendingPathComponent("summary.json"))
            let manifest: [String: Any] = [
                "schema": schema, "model_path": options.modelURL.path, "model_file_sha256": identity.fileSHA256,
                "model_id": identity.modelID, "set": battery.label, "set_fingerprint_sha256": battery.testSet.fingerprintSHA256,
                "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "puzzle_stream": puzzleStreamName,
                "puzzle_seed": String(puzzleSeed), "random_init_seed": String(randomInitSeed),
                "puzzle_selection": options.selection.rawValue, "candidate_puzzles_with_margin": candidateCount,
                "puzzles": targets.count, "chunk_positions": options.chunk, "trunk_only": InputGradientNetwork.trunkOnly(arch),
                "continuous_plane": plane, "finite_difference_step": Double(InputGradientNetwork.finiteDifferenceStep),
                "target": "frozen margin logsumexp(z_A) − z_r: A = accepted moves legal on P, r = production's rival on P",
                "saliency": "m(P) − m(variant); P scored in each variant's submission",
                "edit": "remove the piece (no king); castling and en passant made consistent; side not to move not in check; "
                    + "an accepted move or the rival not legal after it: move_removed",
                "occlusion": "the square's per-square planes zeroed; broadcast and constant planes whole",
                "gradient": "fp32 input-gradient network; gradient × input per square over per-square planes; "
                    + "broadcast and constant planes as whole_board",
                "seconds": Date().timeIntervalSince(started),
            ]
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(manifest),
                                            at: options.outURL.appendingPathComponent("manifest.json"))
        } catch {
            fail("error: writing \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "wrote %d puzzles to %@ in %.1f s; sanity check %@, plane check %@, fp32 bound %@", targets.count,
                   options.outURL.path, Date().timeIntervalSince(started), summary.sanityCheckPassed ? "passed" : "FAILED",
                   summary.finiteDifferencePassed ? "passed" : "FAILED", summary.fp32WithinBound ? "held" : "EXCEEDED"))
        if !summary.sanityCheckPassed || !summary.finiteDifferencePassed || !summary.fp32WithinBound {
            fail("error: a check failed (results written)", code: .checkFailed)
        }
    }
}

/// Which of production's puzzles A6 draws from: the ones it missed, or the
/// ones it solved. Both need a margin (a non-accepted legal rival).
enum SaliencyPuzzleSelection: String, CaseIterable, Sendable, Decodable {
    case missed
    case solved
}
