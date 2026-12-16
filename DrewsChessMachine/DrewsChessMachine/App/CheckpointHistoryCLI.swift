import CryptoKit
import Darwin
import Foundation
import os

/// Checkpoint history of a lineage (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// A1, A2, B5):
///
/// ```
/// DrewsChessMachine --freeze-checkpoint-list <probes.jsonl> --checkpoint-list-out <new file>
/// DrewsChessMachine --checkpoint-history --checkpoint-list <checkpoints.json> --probe-records <folder>
///     --probe-set-file <set.json> --parameters <parameters.json> --history-out <new folder>
///     [--history-logs <log1,log2,…>]
/// ```
///
/// `--freeze-checkpoint-list` reads the model files a probe log names (its
/// lines' `model`), describes each from its header (`CheckpointList`) and
/// writes the list sorted by trainer step.
///
/// `--checkpoint-history` reads every listed checkpoint's probe record
/// (`ProbeRecordStore`; a missing one is refused, naming it) and writes into a
/// new folder:
/// - `history.json`: the list's SHA-256, the set, each checkpoint (step, model
///   ID, solved, its place on the LR cycle), class counts, every interval's
///   gained / lost counts and per-10,000-step rates, and the flips folded on
///   the LR cycle;
/// - `puzzles.jsonl`: per puzzle (set order) its ID, rating, category, first /
///   last solved step, flips and classes;
/// - `raster.bin` + `raster.json`: puzzle × checkpoint rank of the right move
///   (UInt8, 255 = rank ≥ 255), row-major by puzzle, for the browser's
///   Checkpoints tab;
/// - `atlas.json`: the failure atlas (`FailureAtlas`) of never-solved and
///   forgotten puzzles, with the move the last checkpoint played instead;
/// - `dynamics.json` (with `--history-logs`): step-line, `[DYNAMICS]` and
///   `[LAYER-HEALTH]` values folded on the LR cycle (`TrainingDynamicsFold`),
///   beside the flips per phase bin.
///
/// CPU and disk only. Exit status: 0 done; 170 usage; 171 list or records
/// unusable; 172 output unusable; 173 set unusable; 174 parameters or logs
/// unusable.
enum CheckpointHistoryCLI {
    static let freezeFlag = "--freeze-checkpoint-list"
    static let listOutFlag = "--checkpoint-list-out"
    static let historyFlag = "--checkpoint-history"
    static let listFlag = "--checkpoint-list"
    static let recordsFlag = "--probe-records"
    static let parametersFlag = "--parameters"
    static let outFlag = "--history-out"
    static let logsFlag = "--history-logs"
    static let phaseBins = 20
    static let atlasSeed: UInt64 = 0x4154_4C41_5331_0001  // "ATLAS1"

    private enum ExitCode: Int32 {
        case usage = 170
        case listUnusable = 171
        case outputUnusable = 172
        case setUnusable = 173
        case parametersUnusable = 174
    }

    static func handleIfRequested(rawArgs: [String]) {
        if rawArgs.contains(freezeFlag) {
            freezeAndExit(rawArgs)
        } else if rawArgs.contains(historyFlag) {
            historyAndExit(rawArgs)
        }
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[HISTORY] " + message + "\n").utf8))
        SessionLogger.shared.log("[HISTORY] " + message)
    }

    // MARK: - Freeze

    private static func freezeAndExit(_ rawArgs: [String]) -> Never {
        SessionLogger.shared.start()
        let arguments: InsightCLIArguments
        let probesURL: URL
        let outURL: URL
        do {
            arguments = try InsightCLIArguments(rawArgs, command: freezeFlag, valueFlags: [freezeFlag, listOutFlag])
            probesURL = try arguments.url(freezeFlag)
            outURL = try arguments.url(listOutFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        do {
            let text = try String(contentsOf: probesURL, encoding: .utf8)
            var paths: [String] = []
            for line in text.split(separator: "\n") where !line.isEmpty {
                guard let object = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      let path = object["model"] as? String else {
                    throw CheckpointList.ListError.unreadable("a line of \(probesURL.path) names no model")
                }
                if !paths.contains(path) { paths.append(path) }
            }
            say("describing \(paths.count) model files")
            let described = try paths.map { try CheckpointList.describe(fileAt: URL(fileURLWithPath: $0)) }
            try CheckpointList.requireOneLine(described.map { ($0.entry.path, $0.entry.trainerStep, $0.record) })
            let list = try CheckpointList.make(source: probesURL.path, described: described.map(\.entry))
            let data = try list.encoded()
            _ = try FileSafety.publishNewFile(data, to: outURL)
            say("\(list.entries.count) checkpoints, \(list.modelIDs.count) model IDs, steps \(list.entries[0].trainerStep)"
                + "…\(list.entries[list.entries.count - 1].trainerStep); SHA-256 \(AblationRunFolder.hex(SHA256.hash(data: data)))")
        } catch {
            fail("error: \(freezeFlag): \(error.localizedDescription)", code: .listUnusable)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    // MARK: - History

    private static func historyAndExit(_ rawArgs: [String]) -> Never {
        SessionLogger.shared.start()
        let arguments: InsightCLIArguments
        do {
            arguments = try InsightCLIArguments(
                rawArgs, command: historyFlag,
                valueFlags: [listFlag, recordsFlag, ProbeModelCLI.setFileFlag, parametersFlag, outFlag, logsFlag],
                switchFlags: [historyFlag])
            for flag in [listFlag, recordsFlag, ProbeModelCLI.setFileFlag, parametersFlag, outFlag] {
                _ = try arguments.required(flag)
            }
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let listed: (list: CheckpointList, sha256: String)
        let battery: ProbeModelCLI.ProbeBattery
        let phase: LRCyclePhase
        do {
            listed = try CheckpointList.read(at: try arguments.url(listFlag))
            // A schema-1 list recorded no run IDs and was never checked to be
            // one line: each listed file's header is (the files must exist).
            if listed.list.entries.contains(where: { $0.lineageRunID == nil }) {
                try CheckpointList.requireOneLine(try listed.list.entries.map { entry in
                    (entry.path, entry.trainerStep, try CheckpointList.lineageRecord(fileAt: URL(fileURLWithPath: entry.path)))
                })
            }
        } catch {
            fail("error: \(listFlag): \(error.localizedDescription)", code: .listUnusable)
        }
        do {
            battery = try ProbeModelCLI.batteries(for: .setFile(path: try arguments.required(ProbeModelCLI.setFileFlag)))[0]
        } catch {
            fail("error: \(ProbeModelCLI.setFileFlag): \(error.localizedDescription)", code: .setUnusable)
        }
        do {
            let snapshot = try ShowLRScheduleCLI.snapshot(parametersPath: try arguments.url(parametersFlag).path)
            phase = try LRCyclePhase(parameters: snapshot, bins: phaseBins)
        } catch {
            fail("error: \(parametersFlag): \(error.localizedDescription)", code: .parametersUnusable)
        }
        let outURL: URL
        do {
            outURL = try arguments.url(outFlag)
            // Refused now if taken; created only once the records have been
            // read, so a failed read leaves nothing that blocks a retry.
            guard try FileSafety.existingItem(at: outURL) == nil else {
                throw CheckpointList.ListError.unreadable("\(outURL.path) exists; refusing to overwrite")
            }
        } catch {
            fail("error: \(outFlag): \(error.localizedDescription)", code: .outputUnusable)
        }

        let entries = listed.list.entries
        let steps = entries.map(\.trainerStep)
        let probes = battery.testSet.probes
        let recordsFolder: URL
        do {
            recordsFolder = try arguments.url(recordsFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }

        // Every checkpoint's solved and rank columns (records read in
        // parallel; the disk and the decode are the cost).
        say("reading \(entries.count) records from \(recordsFolder.path)")
        let read = OSAllocatedUnfairLock<[Int: Result<ColumnRead, Error>]>(initialState: [:])
        DispatchQueue.concurrentPerform(iterations: entries.count) { k in
            let outcome = Result<ColumnRead, Error> {
                let stored = try ProbeRecordStore.record(for: entries[k], setLabel: battery.label,
                                                         setFingerprintSHA256: battery.testSet.fingerprintSHA256,
                                                         in: recordsFolder)
                return ColumnRead(solved: stored.record.solved, rank: stored.record.rank.map { UInt8(clamping: $0) },
                                  top1: k == entries.count - 1 ? stored.record.topMoves?.map { $0.policyIndices.first } : nil,
                                  pElo: stored.companion.pElo, build: stored.companion.build)
            }
            read.withLock { $0[k] = outcome }
        }
        var columns: [[UInt8]] = []
        var ranks: [[UInt8]] = []
        var lastTop1: [UInt16?]?
        var checkpointRows: [[String: Any]] = []
        var builds = Set<Int>()
        do {
            let collected = read.withLock { $0 }
            for k in entries.indices {
                guard let outcome = collected[k] else { throw ProbeRecordStore.StoreError.missing("step \(steps[k])") }
                let column = try outcome.get()
                guard column.solved.count == probes.count else {
                    throw ProbeRecordStore.StoreError.mismatch("step \(steps[k]): \(column.solved.count) rows")
                }
                columns.append(column.solved)
                ranks.append(column.rank)
                builds.insert(column.build)
                if k == entries.count - 1 { lastTop1 = column.top1 }
                let placement = phase.place(trainerStep: steps[k])
                checkpointRows.append([
                    "trainer_step": steps[k], "model_id": entries[k].modelID, "solved": column.solved.reduce(0) { $0 + Int($1) },
                    "pelo": column.pElo.map { $0 as Any } ?? NSNull(), "cycle_phase": placement.phase, "phase_bin": placement.bin,
                    "learning_rate_fed": placement.learningRate,
                ])
            }
        } catch {
            fail("error: \(recordsFlag): \(error.localizedDescription)", code: .listUnusable)
        }
        guard let lastTop1 else {
            fail("error: the last checkpoint's record carries no top moves (needed for the move played instead)", code: .listUnusable)
        }
        do {
            _ = try FileSafety.createNewDirectory(at: outURL)
        } catch {
            fail("error: \(outFlag): \(error.localizedDescription)", code: .outputUnusable)
        }

        // Per-puzzle trajectories.
        let trajectories: [CheckpointHistory.PuzzleTrajectory] = probes.indices.map { i in
            CheckpointHistory.trajectory(solved: columns.map { $0[i] }, steps: steps)
        }
        let intervals = CheckpointHistory.intervals(columns: columns, steps: steps)
        var classCounts: [String: Int] = [:]
        for trajectory in trajectories { for name in trajectory.classes.names { classCounts[name, default: 0] += 1 } }
        // Flips on the LR cycle: each interval at its end step's phase bin.
        var binGained = [Int](repeating: 0, count: phaseBins), binLost = binGained, binSteps = binGained
        for interval in intervals {
            let bin = phase.place(trainerStep: interval.toStep).bin
            binGained[bin] += interval.gained
            binLost[bin] += interval.lost
            binSteps[bin] += interval.steps
        }
        let phaseFold: [[String: Any]] = (0..<phaseBins).map { bin in
            [
                "bin": bin, "interval_steps": binSteps[bin], "gained": binGained[bin], "lost": binLost[bin],
                "gained_per_10k": binSteps[bin] > 0 ? Double(binGained[bin]) / Double(binSteps[bin]) * CheckpointHistory.ratePerSteps : NSNull(),
                "lost_per_10k": binSteps[bin] > 0 ? Double(binLost[bin]) / Double(binSteps[bin]) * CheckpointHistory.ratePerSteps : NSNull(),
            ]
        }

        // Outputs: history, puzzles, raster. The raster's header names the
        // digests of both files it is read with, so a reader never pairs one
        // history's rows with another's puzzles.
        var puzzlesSHA256 = ""
        do {
            let history: [String: Any] = [
                "schema": 1, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash,
                "checkpoint_list_sha256": listed.sha256, "checkpoint_list": try arguments.url(listFlag).path,
                "record_builds": builds.sorted(),
                "set": ["id": battery.testSet.id, "fingerprint_sha256": battery.testSet.fingerprintSHA256, "puzzles": probes.count],
                "lr_cycle": ["period_steps": phase.period, "phase_bins": phaseBins],
                "class_rules": [
                    "durable": "solved at every checkpoint from its first solve on",
                    "flapping": "at least \(CheckpointHistory.flappingFlips) solved <-> missed changes",
                    "late": "first solved at a step > \(CheckpointHistory.lateFraction) x the last checkpoint's step",
                    "forgotten": "solved somewhere, missed at every checkpoint at a step > \(CheckpointHistory.forgottenWindowFraction) x the last checkpoint's step",
                    "never": "never solved",
                ],
                "class_counts": classCounts,
                "checkpoints": checkpointRows,
                "intervals": intervals.map { interval -> [String: Any] in
                    ["from_step": interval.fromStep, "to_step": interval.toStep, "gained": interval.gained, "lost": interval.lost,
                     "flip_rate_per_10k": interval.flipRate, "gained_per_10k": interval.gainedRate, "lost_per_10k": interval.lostRate]
                },
                "phase_fold": phaseFold,
            ]
            try publishJSON(history, to: outURL.appendingPathComponent("history.json"))

            var lines = Data()
            for (i, probe) in probes.enumerated() {
                let meta = battery.puzzleMetadata[probe.name]
                let t = trajectories[i]
                let line: [String: Any] = [
                    "index": i, "id": meta?.id ?? probe.name, "rating": meta?.rating ?? NSNull(), "category": probe.category.rawValue,
                    "first_solved_step": t.firstSolve.map { steps[$0] as Any } ?? NSNull(),
                    "last_solved_step": t.lastSolve.map { steps[$0] as Any } ?? NSNull(),
                    "flips": t.flips, "classes": t.classes.names, "solved_at_last": Int(columns[columns.count - 1][i]),
                ]
                lines.append(try JSONSerialization.data(withJSONObject: line, options: [.sortedKeys]))
                lines.append(Data("\n".utf8))
            }
            _ = try FileSafety.publishNewFile(lines, to: outURL.appendingPathComponent("puzzles.jsonl"))
            puzzlesSHA256 = AblationRunFolder.hex(SHA256.hash(data: lines))

            var raster = Data(capacity: probes.count * entries.count)
            for i in probes.indices { for k in entries.indices { raster.append(ranks[k][i]) } }
            _ = try FileSafety.publishNewFile(raster, to: outURL.appendingPathComponent("raster.bin"))
            try publishJSON([
                "schema": 1, "puzzles": probes.count, "checkpoints": entries.count, "steps": steps,
                "layout": "row-major by puzzle (set order): byte [puzzle * checkpoints + checkpoint] = rank of the right move, 255 = rank >= 255",
                "raster_sha256": AblationRunFolder.hex(SHA256.hash(data: raster)),
                "puzzles_sha256": puzzlesSHA256,
                "checkpoint_list_sha256": listed.sha256,
            ], to: outURL.appendingPathComponent("raster.json"))
        } catch {
            fail("error: writing the history: \(error.localizedDescription)", code: .outputUnusable)
        }
        say("classes: " + classCounts.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "))

        // The failure atlas.
        do {
            var atlas = try failureAtlas(probes: probes, metadata: battery.puzzleMetadata, trajectories: trajectories,
                                         lastTop1: lastTop1, solvedAtLast: columns[columns.count - 1])
            atlas["checkpoint_list_sha256"] = listed.sha256
            try publishJSON(atlas, to: outURL.appendingPathComponent("atlas.json"))
        } catch {
            fail("error: failure atlas: \(error.localizedDescription)", code: .outputUnusable)
        }

        // Dynamics on the LR cycle.
        if let logs = arguments.values[logsFlag] {
            do {
                let urls = logs.split(separator: ",").map { URL(fileURLWithPath: (String($0) as NSString).expandingTildeInPath) }
                let perLog = try urls.map { url -> (samples: [TrainingDynamicsFold.Sample], unreadable: Int) in
                    let text = try String(contentsOf: url, encoding: .utf8)
                    return TrainingDynamicsFold.samples(lines: text.split(separator: "\n"))
                }
                let merged = TrainingDynamicsFold.merged(perLog.map(\.samples))
                let folded = TrainingDynamicsFold.fold(merged.samples, phase: phase)
                // One whole cycle from cycle step 0: the schedule itself,
                // folded the same way as the telemetry.
                let fedLR = (0..<phase.period).map { phase.place(trainerStep: phase.parameters.lrWarmupSteps + $0) }
                var fedByBin = [Double](repeating: 0, count: phaseBins), fedCounts = [Int](repeating: 0, count: phaseBins)
                for placement in fedLR { fedByBin[placement.bin] += placement.learningRate; fedCounts[placement.bin] += 1 }
                try publishJSON([
                    "schema": 1, "checkpoint_list_sha256": listed.sha256, "logs": urls.map(\.path), "samples": merged.samples.count,
                    "unreadable_values": perLog.reduce(0) { $0 + $1.unreadable },
                    "step_convention": "each step line's values are placed at the LR fed for that step's update (trainer step − 1)",
                    "superseded_samples_dropped": merged.duplicatesDropped,
                    "lr_cycle": ["period_steps": phase.period, "phase_bins": phaseBins],
                    "fed_learning_rate_by_bin": zip(fedByBin, fedCounts).map { $1 > 0 ? $0 / Double($1) : 0 },
                    "metrics": try folded.map { try JSONSerialization.jsonObject(with: JSONEncoder().encode($0)) },
                    "flips_by_bin": phaseFold,
                ], to: outURL.appendingPathComponent("dynamics.json"))
                say("dynamics: \(merged.samples.count) samples from \(urls.count) logs (\(merged.duplicatesDropped) superseded samples dropped)")
            } catch {
                fail("error: \(logsFlag): \(error.localizedDescription)", code: .parametersUnusable)
            }
        }
        say("done: \(outURL.path)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// One checkpoint's columns, as read.
    private struct ColumnRead: Sendable {
        let solved: [UInt8]
        let rank: [UInt8]
        /// The top-1 policy index per puzzle (last checkpoint only).
        let top1: [UInt16?]?
        let pElo: Double?
        let build: Int
    }

    static func publishJSON(_ object: Any, to url: URL) throws {
        _ = try FileSafety.publishNewFile(try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .prettyPrinted]),
                                          to: url)
    }

    // MARK: - Atlas

    /// The atlas of never-solved and forgotten puzzles (see `FailureAtlas`).
    static func failureAtlas(probes: [TacticalProbe], metadata: [String: LichessProbeData.PuzzleMetadata],
                             trajectories: [CheckpointHistory.PuzzleTrajectory], lastTop1: [UInt16?],
                             solvedAtLast: [UInt8]) throws -> [String: Any] {
        let candidates = probes.indices.filter {
            trajectories[$0].classes.contains(.never) || trajectories[$0].classes.contains(.forgotten)
        }
        // Controls: durable puzzles solved at the last checkpoint.
        let solvedPool = probes.indices.filter { trajectories[$0].classes.contains(.durable) && solvedAtLast[$0] == 1 }
        say("atlas: \(candidates.count) never-solved or forgotten puzzles, \(solvedPool.count) durable controls")

        // Labels and features of every candidate (parallel; pure).
        let built = OSAllocatedUnfairLock<[Int: Result<(FailureAtlas.LabelledFeatures, FailureAtlas.PlayedInstead), Error>]>(initialState: [:])
        DispatchQueue.concurrentPerform(iterations: candidates.count) { slot in
            let i = candidates[slot]
            let outcome = Result<(FailureAtlas.LabelledFeatures, FailureAtlas.PlayedInstead), Error> {
                try candidateFeatures(probe: probes[i], top1: lastTop1[i])
            }
            built.withLock { $0[slot] = outcome }
        }
        var labelled: [FailureAtlas.LabelledFeatures] = []
        var played: [FailureAtlas.PlayedInstead] = []
        let collected = built.withLock { $0 }
        for slot in candidates.indices {
            guard let outcome = collected[slot] else { throw FailureAtlasError.notComputed(candidates[slot]) }
            let (features, kind) = try outcome.get()
            labelled.append(features)
            played.append(kind)
        }
        guard labelled.count >= 2 else {
            return ["schema": 1, "candidates": candidates.count, "clusters": [] as [Any],
                    "note": "fewer than two never-solved or forgotten puzzles: nothing to cluster"]
        }
        let (features, codebooks) = FailureAtlas.encode(labelled)
        let gower = FailureAtlas.Gower(features)
        let chosen = FailureAtlas.chooseK(population: features, gower: gower, seed: atlasSeed)
        let medoids = FailureAtlas.fitMedoids(population: features, indices: Array(features.indices), k: chosen.k,
                                              gower: gower, seed: atlasSeed &+ 100)
        let assignment = FailureAtlas.nearest(features, medoids: medoids, gower: gower)
        let ids = candidates.map { metadata[probes[$0].name]?.id ?? probes[$0].name }
        let splitSeeds = (0..<FailureAtlas.stabilitySplits).map { atlasSeed &+ 1_000 &+ UInt64($0) }
        let aris = FailureAtlas.stability(population: features, k: chosen.k, gower: gower, seeds: splitSeeds) { seed, i in
            FailureAtlas.splitHash(seed: seed, id: ids[i])
        }
        let sortedARI = aris.compactMap { $0 }.sorted()
        let medianARI: Double? = sortedARI.isEmpty ? nil : sortedARI.count % 2 == 1 ? sortedARI[sortedARI.count / 2]
            : (sortedARI[sortedARI.count / 2 - 1] + sortedARI[sortedARI.count / 2]) / 2

        // Rating-matched controls: per cluster member, the nearest-rated
        // unused durable puzzle of the same category within ±100.
        var poolByCategory: [String: [(index: Int, rating: Int)]] = [:]
        for i in solvedPool {
            guard let rating = metadata[probes[i].name]?.rating else { continue }
            poolByCategory[probes[i].category.rawValue, default: []].append((i, rating))
        }
        var used = Set<Int>()
        var clusters: [[String: Any]] = []
        for c in medoids.indices {
            let members = features.indices.filter { assignment[$0] == c }
            var controls: [Int] = []
            var unmatched = 0
            for member in members {
                let probe = probes[candidates[member]]
                guard let rating = metadata[probe.name]?.rating,
                      let match = poolByCategory[probe.category.rawValue]?
                        .filter({ !used.contains($0.index) && abs($0.rating - rating) <= FailureAtlas.ratingMatchWindow })
                        .min(by: { (abs($0.rating - rating), $0.index) < (abs($1.rating - rating), $1.index) }) else {
                    unmatched += 1
                    continue
                }
                used.insert(match.index)
                controls.append(match.index)
            }
            let controlFeatures = try controls.map { i -> FailureAtlas.LabelledFeatures in
                guard let right = probes[i].acceptable.sorted(by: { $0.uci < $1.uci }).first else {
                    throw FailureAtlasError.noRightMove(probes[i].name)
                }
                let labels = try BoardConceptLabels(probes[i].state)
                return try FailureAtlas.features(labels: labels, category: probes[i].category.rawValue, played: .other, right: right)
            }
            clusters.append([
                "cluster": c, "size": members.count,
                "medoid_categorical": zip(FailureAtlas.categoricalNames, medoids[c].categorical.enumerated().map { codebooks[$0.offset][$0.element] })
                    .reduce(into: [String: String]()) { $0[$1.0] = $1.1 },
                "medoid_numeric": Dictionary(uniqueKeysWithValues: zip(FailureAtlas.numericNames, medoids[c].numeric)),
                "profile": profile(members.map { labelled[$0] }),
                "played_instead": Dictionary(grouping: members.map { played[$0].rawValue }, by: { $0 }).mapValues(\.count),
                "mean_rating": jsonNumber(mean(members.compactMap { metadata[probes[candidates[$0]].name]?.rating }.map(Double.init))),
                "rating_matched_controls": controls.count, "unmatched_members": unmatched,
                "control_profile": profile(controlFeatures),
                "control_mean_rating": jsonNumber(mean(controls.compactMap { metadata[probes[$0].name]?.rating }.map(Double.init))),
                "example_ids": members.prefix(10).map { ids[$0] },
            ])
        }
        return [
            "schema": 1, "seed": String(atlasSeed), "candidates": candidates.count,
            "candidate_rule": "never solved, or forgotten (CheckpointHistory.Classes)",
            "method": "k-medoids on Gower distance, fitted on a seeded sample of at most \(FailureAtlas.fitSampleSize); k by mean silhouette",
            "categorical_features": FailureAtlas.categoricalNames, "numeric_features": FailureAtlas.numericNames,
            "k": chosen.k, "silhouettes": Dictionary(uniqueKeysWithValues: chosen.silhouettes.map { (String($0.key), $0.value) }),
            "played_instead": Dictionary(grouping: played.map(\.rawValue), by: { $0 }).mapValues(\.count),
            "stability": ["splits": aris.count, "splits_too_small": aris.filter { $0 == nil }.count,
                          "ari": aris.map(jsonNumber), "median": jsonNumber(medianARI), "min": jsonNumber(sortedARI.first),
                          "max": jsonNumber(sortedARI.last),
                          "stable": medianARI.map { $0 >= FailureAtlas.stableARI } ?? NSNull(),
                          "rule": "two disjoint halves by a seeded hash of the puzzle ID; each half fitted at k; ARI between "
                              + "the nearest-medoid assignments of every clustered puzzle under the two fits"],
            "clusters": clusters,
        ]
    }

    enum FailureAtlasError: Error, LocalizedError {
        case notComputed(Int)
        case noRightMove(String)
        case noPlayedMove(String)

        var errorDescription: String? {
            switch self {
            case .notComputed(let index): return "puzzle \(index)'s features were not computed"
            case .noRightMove(let name): return "puzzle \(name) has no accepted move"
            case .noPlayedMove(let name): return "puzzle \(name): the last checkpoint's top move does not decode to a legal move"
            }
        }
    }

    /// One candidate's features and the kind of move played instead.
    static func candidateFeatures(probe: TacticalProbe, top1: UInt16?) throws
        -> (FailureAtlas.LabelledFeatures, FailureAtlas.PlayedInstead) {
        let labels = try BoardConceptLabels(probe.state)
        guard let right = probe.acceptable.filter({ labels.legalMoves.contains($0) }).sorted(by: { $0.uci < $1.uci }).first else {
            throw FailureAtlasError.noRightMove(probe.name)
        }
        guard let top1, let move = PolicyEncoding.decode(channel: Int(top1) / 64, row: Int(top1) % 64 / 8,
                                                          col: Int(top1) % 8, state: probe.state) else {
            throw FailureAtlasError.noPlayedMove(probe.name)
        }
        let kind = probe.acceptable.contains(move) ? FailureAtlas.PlayedInstead.other
            : try FailureAtlas.playedInstead(played: move, right: right, labels: labels)
        return (try FailureAtlas.features(labels: labels, category: probe.category.rawValue, played: kind, right: right), kind)
    }

    /// Mean of each numeric feature and the share of each categorical value.
    static func profile(_ items: [FailureAtlas.LabelledFeatures]) -> [String: Any] {
        guard !items.isEmpty else { return ["count": 0] }
        var out: [String: Any] = ["count": items.count]
        for (j, name) in FailureAtlas.numericNames.enumerated() {
            out[name] = items.reduce(0) { $0 + $1.numeric[j] } / Double(items.count)
        }
        for (j, name) in FailureAtlas.categoricalNames.enumerated() {
            out[name] = Dictionary(grouping: items.map { $0.categorical[j] }, by: { $0 })
                .mapValues { Double($0.count) / Double(items.count) }
        }
        return out
    }

    static func jsonNumber(_ value: Double?) -> Any { value ?? NSNull() }

    static func mean(_ values: [Double]) -> Double? {
        values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
    }
}
