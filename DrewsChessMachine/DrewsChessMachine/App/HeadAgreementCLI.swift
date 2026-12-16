import Foundation

/// `--head-agreement <model> --head-agreement-out <new folder> [--ablation-set large|wide|200 |
/// --probe-set-file <set.json>] [--ablation-chunk-positions <n>]`: A7, the policy and value heads
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md` A7, phase 9; the pure
/// parts are `HeadAgreement`).
///
/// 1. Production scores the set (the one scorer, `TacticalProbeRunner`).
/// 2. Policy calibration over every puzzle: the top-1 probability (legal
///    softmax) against agreement with the puzzle's accepted move set (the
///    best acceptable rank is 1), in reliability bins, each bin also with the
///    mean summed acceptable probability.
/// 3. For every miss, the children after the right move and after the move
///    played, terminal ones scored by the rule, the others by production from
///    the opponent's side and turned to the mover's (`HeadAgreement`).
///    Tables: overall, by which children are terminal, by the right move's
///    type and the played move's, by category and by theme tag.
///
/// The value head's calibration on games is `--eval-corpus … --eval-reliability`.
///
/// Output: `manifest.json`, `children.jsonl` (one line per miss) and
/// `summary.json`. Exit status: 0 done; 100 usage; 101 model or set unusable;
/// 102 output unusable; 103 a pass failed.
enum HeadAgreementCLI {
    static let flag = "--head-agreement"
    static let outFlag = "--head-agreement-out"
    static let schema = 1

    private enum ExitCode: Int32 {
        case usage = 100
        case inputUnusable = 101
        case outputUnusable = 102
        case passFailed = 103
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[HEAD-AGREEMENT] " + message + "\n").utf8))
        SessionLogger.shared.log("[HEAD-AGREEMENT] " + message)
    }

    struct Options: Equatable {
        let modelURL: URL
        let outURL: URL
        let set: AblationMapCLI.PuzzleSet
        let chunk: Int

        static func parse(_ rawArgs: [String]) throws -> Options {
            let arguments = try InsightCLIArguments(
                rawArgs, command: flag,
                valueFlags: [flag, outFlag, AblationMapCLI.setFlag, ProbeModelCLI.setFileFlag, AblationInterventionRun.chunkFlag],
                switchFlags: [])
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
            return Options(modelURL: try arguments.url(flag), outURL: try arguments.url(outFlag), set: set, chunk: chunk)
        }
    }

    /// One miss's pair of children.
    struct Pair: Sendable {
        let puzzleIndex: Int
        let probe: TacticalProbe
        let right: ChessMove
        let played: ChessMove
        let rightType: HeadAgreement.MoveType
        let playedType: HeadAgreement.MoveType
        let rightChild: GameState
        let playedChild: GameState
        let rightTerminal: HeadAgreement.Terminal?
        let playedTerminal: HeadAgreement.Terminal?
        let parent: WDLProbabilities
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
                throw AblationError.passFailed("head agreement reads W/D/L value heads only")
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .inputUnusable)
        }
        do {
            guard try FileSafety.existingItem(at: options.outURL) == nil else {
                fail("error: \(options.outURL.path) exists; head agreement writes to a new folder", code: .outputUnusable)
            }
            _ = try FileSafety.createNewDirectory(at: options.outURL)
        } catch {
            fail("error: \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        run(options: options, file: file, identity: identity, battery: battery)
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// Production's scored results of every puzzle, in submissions of `chunk`.
    static func score(_ network: ChessMPSNetwork, probes: [TacticalProbe], encoding: InputEncoding, chunk: Int) throws
        -> [ProbeResult] {
        var results: [ProbeResult] = []
        results.reserveCapacity(probes.count)
        var start = 0
        while start < probes.count {
            let end = min(start + chunk, probes.count)
            let slice = Array(probes[start..<end])
            let planes = slice.flatMap { BoardEncoder.encode($0.state, encoding: encoding) }
            let batch = try runBlocking { await TacticalProbeRunner.runBatch(slice, encodedInput: planes, against: network) }
            guard batch.results.count == slice.count, batch.nonFinitePositions == 0,
                  !batch.results.contains(where: { $0.verdict == .error }) else {
                throw AblationError.passFailed("production failed or returned non-finite outputs in puzzles \(start)..<\(end)")
            }
            results += batch.results
            start = end
        }
        return results
    }

    /// The miss's pair, nil for a solved puzzle (best acceptable rank 1).
    static func pair(index: Int, result: ProbeResult) throws -> Pair? {
        guard let rank = result.expectedRank else {
            throw AblationError.passFailed("puzzle \(result.probe.name) has no legal accepted move")
        }
        guard rank != 1 else { return nil }
        let probe = result.probe
        guard let played = result.topMoves.first?.move,
              let right = result.legalMoveLogits.filter({ probe.acceptable.contains($0.move) })
                .max(by: { $0.logit < $1.logit || ($0.logit == $1.logit && $0.policyIndex > $1.policyIndex) })?.move else {
            throw AblationError.passFailed("puzzle \(probe.name): no top move or no legal accepted move with a logit")
        }
        let rightChild = MoveGenerator.applyMove(right, to: probe.state)
        let playedChild = MoveGenerator.applyMove(played, to: probe.state)
        return Pair(puzzleIndex: index, probe: probe, right: right, played: played,
                    rightType: try HeadAgreement.moveType(right, in: probe.state),
                    playedType: try HeadAgreement.moveType(played, in: probe.state),
                    rightChild: rightChild, playedChild: playedChild,
                    rightTerminal: HeadAgreement.terminal(rightChild), playedTerminal: HeadAgreement.terminal(playedChild),
                    parent: WDLProbabilities(win: Double(result.valueWDL.win), draw: Double(result.valueWDL.draw),
                                             loss: Double(result.valueWDL.loss)))
    }

    /// One child to value: its position, the puzzle position it was played
    /// from (its one known history frame) and its terminal kind.
    struct Child: Sendable {
        let state: GameState
        let parent: GameState
        let terminal: HeadAgreement.Terminal?
    }

    /// The mover's W/D/L of each child: the rule's for a terminal child, the
    /// network's (from the child's side, turned) for the others, scored in
    /// submissions of `chunk`. A child is encoded with its parent as history,
    /// so a history-stacking encoding sees the frame it has.
    static func childValues(_ network: ChessMPSNetwork, children: [Child], encoding: InputEncoding, chunk: Int) throws
        -> [WDLProbabilities] {
        var out = children.map { $0.terminal.map(HeadAgreement.ruleValue) }
        let scored = children.indices.filter { children[$0].terminal == nil }
        var start = 0
        while start < scored.count {
            let end = min(start + chunk, scored.count)
            let rows = Array(scored[start..<end])
            let boards = rows.flatMap {
                BoardEncoder.encode(children[$0].state, history: [children[$0].parent], encoding: encoding)
            }
            let pass = try autoreleasepool { try SaliencyCLI.rawPass(network, boards: boards, count: rows.count) }
            for (offset, row) in rows.enumerated() {
                let child = WDLProbabilities(win: Double(pass.wdl[offset * 3]), draw: Double(pass.wdl[offset * 3 + 1]),
                                             loss: Double(pass.wdl[offset * 3 + 2]))
                out[row] = HeadAgreement.moverView(child)
            }
            start = end
        }
        return try out.enumerated().map { index, value in
            guard let value else { throw AblationError.passFailed("child \(index) was not valued") }
            return value
        }
    }

    private static func run(options: Options, file: ModelCheckpointFile, identity: AblationRunFolder.ModelIdentity,
                            battery: ProbeModelCLI.ProbeBattery) {
        let arch = file.architecture
        let probes = battery.testSet.probes
        let started = Date()
        let results: [ProbeResult]
        let pairs: [Pair]
        let values: [WDLProbabilities]
        do {
            let network = try SaliencyCLI.productionNetwork(architecture: arch, weights: file.weights)
            results = try score(network, probes: probes, encoding: arch.inputEncoding, chunk: options.chunk)
            pairs = try results.enumerated().compactMap { try pair(index: $0, result: $1) }
            let children = pairs.flatMap {
                [Child(state: $0.rightChild, parent: $0.probe.state, terminal: $0.rightTerminal),
                 Child(state: $0.playedChild, parent: $0.probe.state, terminal: $0.playedTerminal)]
            }
            values = try childValues(network, children: children, encoding: arch.inputEncoding, chunk: options.chunk)
        } catch {
            fail("error: \(error.localizedDescription)", code: .passFailed)
        }
        say(String(format: "%d puzzles, %d misses, children valued in %.1f s", probes.count, pairs.count,
                   Date().timeIntervalSince(started)))
        // Policy calibration over every puzzle.
        var policyBins = ReliabilityBins()
        var acceptableSums = [Double](repeating: 0, count: policyBins.binCount)
        for result in results {
            guard let top = result.topMoves.first else { continue }
            let p = min(max(Double(top.prob), 0), 1)
            policyBins.add(forecast: p, occurred: result.expectedRank == 1)
            acceptableSums[policyBins.bin(of: p)] += Double(result.expectedProb)
        }
        var policyBinObjects = policyBins.jsonObject(minimumCount: HeadAgreement.minimumPairs)
        for b in policyBinObjects.indices {
            let count = policyBins.counts[b]
            let mean: Any = count >= HeadAgreement.minimumPairs ? acceptableSums[b] / Double(count) : NSNull()
            policyBinObjects[b]["mean_summed_acceptable_probability"] = mean
        }
        // ST4: the overall calibration error only from the minimum count.
        let policyCalibrationError: Any = policyBins.total >= HeadAgreement.minimumPairs
            ? policyBins.expectedCalibrationError.map { $0 as Any } ?? NSNull() : NSNull()
        // Head agreement tables over the misses.
        let facts = pairs.enumerated().map { k, pair in
            HeadAgreement.PairFacts(right: pair.rightTerminal, played: pair.playedTerminal, rightType: pair.rightType,
                                    playedType: pair.playedType, category: pair.probe.category.rawValue,
                                    themes: battery.puzzleMetadata[pair.probe.name]?.themeTags ?? [],
                                    rightValue: values[2 * k], playedValue: values[2 * k + 1], parent: pair.parent)
        }
        let tables = HeadAgreement.tables(facts)
        // The shared scorer renormalizes the legal softmax and falls back to a
        // uniform legal policy when the legal mass is at most 1e-12; such
        // puzzles are counted (none is expected of a trained network).
        let uniformFallbacks = results.filter(\.usedUniformLegalFallback).count
        var lines = Data()
        do {
            for (k, pair) in pairs.enumerated() {
                let right = values[2 * k], played = values[2 * k + 1]
                let line: [String: Any] = [
                    "puzzle": pair.probe.name, "puzzle_index": pair.puzzleIndex, "category": pair.probe.category.rawValue,
                    "right": pair.right.uci, "played": pair.played.uci,
                    "right_type": pair.rightType.rawValue, "played_type": pair.playedType.rawValue,
                    "right_terminal": pair.rightTerminal.map { $0.rawValue as Any } ?? NSNull(),
                    "played_terminal": pair.playedTerminal.map { $0.rawValue as Any } ?? NSNull(),
                    "right_wdl": [right.win, right.draw, right.loss], "played_wdl": [played.win, played.draw, played.loss],
                    "parent_wdl": [pair.parent.win, pair.parent.draw, pair.parent.loss],
                    "preference": HeadAgreement.preference(right: right, played: played).rawValue,
                ]
                lines.append(try ProbeModelCLI.encodeLine(line))
                lines.append(0x0A)
            }
            let summary: [String: Any] = [
                "puzzles": probes.count, "misses": pairs.count,
                "policy_calibration": [
                    "forecast": "top-1 probability (legal softmax)",
                    "outcome": "agreement with the accepted move set (best acceptable rank 1)",
                    "bins": policyBinObjects,
                    "puzzles_binned": policyBins.total,
                    "expected_calibration_error": policyCalibrationError,
                ] as [String: Any],
                "head_agreement": tables.mapValues { $0.mapValues(\.jsonObject) },
                "minimum_pairs_for_rates": HeadAgreement.minimumPairs,
                "puzzles_scored_by_the_uniform_legal_fallback": uniformFallbacks,
                "value": "mover's p_win − p_loss; a terminal child by the rule (checkmate 1, stalemate 0)",
            ]
            _ = try FileSafety.writeNewFile(lines, at: options.outURL.appendingPathComponent("children.jsonl"))
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(summary),
                                            at: options.outURL.appendingPathComponent("summary.json"))
            let manifest: [String: Any] = [
                "schema": schema, "model_path": options.modelURL.path, "model_file_sha256": identity.fileSHA256,
                "model_id": identity.modelID, "set": battery.label, "set_fingerprint_sha256": battery.testSet.fingerprintSHA256,
                "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash, "chunk_positions": options.chunk,
                "right_move": "the accepted legal move with the largest production logit",
                "played_move": "production's top move",
                "move_type": "first that applies: sacrifice (material after the move and the opponent's best single capture "
                    + "reply below before), capture, check, quiet",
                "seconds": Date().timeIntervalSince(started),
            ]
            _ = try FileSafety.writeNewFile(try AblationMapCLI.encodeJSON(manifest),
                                            at: options.outURL.appendingPathComponent("manifest.json"))
        } catch {
            fail("error: writing \(options.outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "wrote %d misses to %@ in %.1f s", pairs.count, options.outURL.path, Date().timeIntervalSince(started)))
    }
}
