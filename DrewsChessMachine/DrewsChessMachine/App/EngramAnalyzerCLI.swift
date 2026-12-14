import Darwin
import Foundation

/// `--analyze-engram <model files…> [--positions <n>] [--corpus <id or folder>]
/// [--json-out <new file>]`: the Engram snapshot analyzer (Engram plan,
/// "Telemetry: live lines and a snapshot analyzer"). Read only: it reads
/// checkpoints a run already wrote, prints a report per file and, for several
/// files, a trend table (one row per file and branch), and with `--json-out`
/// writes everything as one JSON document. Logic in `EngramSnapshotAnalyzer`
/// / `EngramSnapshotAnalysis.swift`.
///
/// Per file, per branch, per head:
/// - row norms (mean, p50 / p90 / p99 / max) and, when the table's initial
///   values are known (`EngramInitialValues`: the lineage's init seed for a
///   minted run, or for a grafted lineage the graft's init seed for each
///   table the graft drew), drift from the exactly rebuilt initial rows:
///   rows never moved (bit-identical), rows whose norm moved more than 1%,
///   the distance distribution and the 20 farthest-moved rows; otherwise
///   "initial values unrecorded" with the reason, and no drift;
/// - the collision picture of the position sample: rows touched, distinct
///   patterns, rows shared by two or more patterns, and for the farthest-moved
///   and the 20 most-shared rows their top 5 patterns (centre square in the
///   mover's frame + the 3×3 window);
/// - the value projection's (and key projection's) singular values, entropy
///   effective rank and the count above 1% of the largest (one-sided Jacobi,
///   `EngramSpectrum`);
/// - the gate α on the sample: mean, p10 / p50 / p90, fractions below 0.05 and
///   above 0.95, by centre-square content, by material bucket (the phase) and
///   by square, from the network's `<branch>_gate` analysis taps;
/// - the bundled test sets scored normally and with the branch's value
///   projection zero (memory off: the network then computes exactly what it
///   computes without the branch), through `ModelTestSetEvaluator`.
///
/// Positions: the bundled test sets' positions by default (4,635), or with
/// `--corpus` one seeded position per game from the corpus's sealed shards in
/// order (`EngramAnalysisPositions`); `--positions` caps the count (default
/// 20,000), and a shortfall is reported.
///
/// JSON (`--json-out`, a new file, `FileSafety.writeNewFile`):
/// ```
/// { "schema": 1, "command": "analyze-engram", "build": N,
///   "positions_requested": n,
///   "files": [ {
///     "path", "model_id", "training_step" (int|null),
///     "positions": {source "test_sets"|"corpus", requested, used, note|null,
///                   test_sets | corpus_id, corpus_path, sample_seed, sample_stream,
///                   rng_stream_derivation, positions_per_game},
///     "initial_values": {recorded: true, source "lineage_init_seed", init_seed (string), scheme,
///                        drawn_under_compute_dtype (string|null: the dtype the tables were drawn under — the
///                        mint's recorded precision (lineage schema 8), else stated by a derive that carried the
///                        run's trainer state; null = not recorded, the file's own, and a model-dtype table in
///                        an fp32 file is then reported unrecorded per head)}
///                     | {recorded: "per_table", source "graft", graft_model_id, source_model_id,
///                        init_seed (string|null), scheme|null}
///                     | {recorded: false, reason},
///     "branches": [ { name, insertion, gate_style,
///        "heads": [ { head, rows, width,
///            initial_values: {recorded: true, init_seed (string), drawn_under_compute_dtype (string|null)}
///                            | {recorded: false, reason},
///            row_norm: {count, non_finite, mean, p10, p50, p90, p99, max},
///            drift: null | {never_moved_rows, never_moved_fraction,
///                           moved_norm_over_1pct_rows, moved_norm_over_1pct_fraction,
///                           distance: <distribution>,
///                           most_changed: [ {row, drift, initial_norm, norm, sample: <row>} ]},
///            collisions: {lookups, rows_touched, distinct_patterns, colliding_rows,
///                         lookups_in_colliding_rows, most_shared: [<row>]} } ],
///        "value_projection": {rows, columns, singular_values, largest,
///                             entropy_effective_rank, rank_above_1pct_of_largest},
///        "key_projection": <same> | null,
///        "gate": null | {alpha: <distribution>, fraction_below_0.05, fraction_above_0.95,
///                        by_centre_content: [{label, alpha}], by_phase: [{label, alpha}],
///                        by_square_mean: {"a1": mean|null, …}} } ],
///     "test_sets": {normal: [<set>] | {failed},
///                   memory_off: [ {branch, results: [<set>] | {failed},
///                                  delta: [{id, pelo|null, nll, top1, top5}]} ]} } ] }
/// <row> = {row, lookups, distinct_patterns, top_patterns: [{key (string), centre, window, count}]}
/// <set> = {id, positions, pelo|null, pelo_text, nll, top1, top5}
/// ```
/// Deltas are memory off − normal. Every key is written; a value not
/// measured is `null`.
///
/// Exit status: 0 done; 140 usage; 141 a file unreadable or not an Engram
/// model (checked for every file before any analysis); 142 `--json-out`
/// exists or cannot be written; 143 the positions cannot be read; 144 an
/// analysis failed.
enum EngramAnalyzerCLI {
    static let flag = "--analyze-engram"
    static let positionsFlag = "--positions"
    static let corpusFlag = "--corpus"
    static let jsonOutFlag = "--json-out"
    static let defaultPositions = 20_000

    private enum ExitCode: Int32 {
        case usage = 140
        case modelUnusable = 141
        case outputUnusable = 142
        case positionsUnusable = 143
        case analysisFailed = 144
    }

    struct Options: Equatable {
        var modelPaths: [String] = []
        var positions = EngramAnalyzerCLI.defaultPositions
        var corpus: String?
        var jsonOutPath: String?
    }

    struct UsageError: Error, LocalizedError, Equatable {
        let message: String
        var errorDescription: String? { message }
    }

    /// Every token that is not a flag or a flag's value is a model file.
    static func parseOptions(_ rawArgs: [String]) throws -> Options {
        var options = Options()
        var seen = Set<String>()
        var index = 0
        while index < rawArgs.count {
            let token = rawArgs[index]
            switch token {
            case flag:
                guard seen.insert(token).inserted else { throw UsageError(message: "\(flag) given more than once") }
                index += 1
            case positionsFlag, corpusFlag, jsonOutFlag:
                guard seen.insert(token).inserted else { throw UsageError(message: "\(token) given more than once") }
                guard index + 1 < rawArgs.count, !rawArgs[index + 1].hasPrefix("--") else {
                    throw UsageError(message: "\(token) requires a value")
                }
                let value = rawArgs[index + 1]
                switch token {
                case positionsFlag:
                    guard let n = Int(value), n > 0 else {
                        throw UsageError(message: "\(positionsFlag) requires a positive whole number, got '\(value)'")
                    }
                    options.positions = n
                case corpusFlag:
                    options.corpus = value
                default:
                    options.jsonOutPath = value
                }
                index += 2
            default:
                guard !token.hasPrefix("--") else { throw UsageError(message: "\(flag) does not accept '\(token)'") }
                options.modelPaths.append(token)
                index += 1
            }
        }
        guard !options.modelPaths.isEmpty else { throw UsageError(message: "\(flag) requires at least one model file") }
        return options
    }

    /// Never returns when `--analyze-engram` is on the command line.
    @MainActor
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        let options: Options
        do {
            options = try parseOptions(rawArgs)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage, loggerStarted: false)
        }
        runAndExit(options)
    }

    private static func fail(_ message: String, code: ExitCode, loggerStarted: Bool = true) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        if loggerStarted { SessionLogger.shared.shutdown() }
        Darwin.exit(code.rawValue)
    }

    private static func url(_ path: String) -> URL { URL(fileURLWithPath: (path as NSString).expandingTildeInPath) }

    @MainActor
    private static func runAndExit(_ options: Options) -> Never {
        SessionLogger.shared.start()
        SessionLogger.shared.log("[ENGRAM-ANALYZE] \(options.modelPaths.count) file(s) positions=\(options.positions) "
            + "corpus=\(options.corpus ?? "none") build=\(BuildInfo.buildNumber)")
        let jsonOutURL = options.jsonOutPath.map(url)
        if let jsonOutURL {
            var status = stat()
            if lstat(jsonOutURL.path, &status) == 0 {
                fail("error: \(jsonOutFlag) \(jsonOutURL.path) already exists; give a new file", code: .outputUnusable)
            }
        }

        // Every file is checked from its header before any analysis, so a
        // sweep never stops halfway on a file it cannot read.
        for path in options.modelPaths {
            let description: ModelDescription
            do {
                description = try ModelDescription.describe(fileAt: url(path))
            } catch {
                fail("error: \(path): \(error.localizedDescription)", code: .modelUnusable)
            }
            guard description.architecture.engram != nil else {
                fail("error: \(EngramSnapshotAnalyzer.AnalyzerError.notEngram(path: path).description)", code: .modelUnusable)
            }
        }

        let positions: EngramAnalysisPositions
        do {
            if let corpus = options.corpus {
                guard let directory = DrewsChessMachineApp.resolveCorpusDirectory(corpus) else {
                    fail("error: \(corpusFlag): no corpus.json at '\(corpus)' or under \(CorpusPaths.corporaDir.path)",
                         code: .positionsUnusable)
                }
                positions = try EngramAnalysisPositions.corpus(directory: directory, requested: options.positions)
            } else {
                positions = .testSets(LichessProbeData.modelFileTestSets, requested: options.positions)
            }
        } catch {
            fail("error: reading positions: \(error.localizedDescription)", code: .positionsUnusable)
        }
        FileHandle.standardError.write(Data("[ENGRAM-ANALYZE] positions: \(positions.description)\n".utf8))

        var reports: [EngramFileReport] = []
        for path in options.modelPaths {
            let report: EngramFileReport
            do {
                let file = try CheckpointManager.loadModelFile(at: url(path))
                report = try runBlocking {
                    try await EngramSnapshotAnalyzer.analyze(
                        file: file, path: path, positions: positions, testSets: LichessProbeData.modelFileTestSets)
                }
            } catch {
                fail("error: analyzing \(path): \(error)", code: .analysisFailed)
            }
            print(report.textLines.joined(separator: "\n"))
            print("")
            reports.append(report)
        }

        if reports.count > 1 {
            print("trend (one row per file and branch; off d = memory off - normal on the largest test set)")
            print(trendTable(reports.flatMap(\.trendRows)))
        }

        if let jsonOutURL {
            do {
                let data = try JSONSerialization.data(withJSONObject: jsonDocument(reports, options: options),
                                                      options: [.prettyPrinted, .sortedKeys])
                try FileSafety.writeNewFile(data, at: jsonOutURL)
                print("wrote \(jsonOutURL.path)")
            } catch {
                fail("error: writing \(jsonOutFlag) \(jsonOutURL.path): \(error)", code: .outputUnusable)
            }
        }
        SessionLogger.shared.log("[ENGRAM-ANALYZE] done files=\(reports.count)")
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// The `--json-out` document (schema in the type doc).
    static func jsonDocument(_ reports: [EngramFileReport], options: Options) -> [String: Any] {
        ["schema": 1, "command": "analyze-engram", "build": BuildInfo.buildNumber,
         "positions_requested": options.positions, "files": reports.map(\.jsonObject)]
    }

    static func trendTable(_ rows: [[String]]) -> String {
        let all = [EngramFileReport.trendHeader] + rows
        let widths = EngramFileReport.trendHeader.indices.map { column in all.map { $0[column].count }.max() ?? 0 }
        return all.map { row in
            "  " + row.enumerated().map { column, cell in
                column == 0
                    ? cell.padding(toLength: widths[column], withPad: " ", startingAt: 0)
                    : String(repeating: " ", count: widths[column] - cell.count) + cell
            }.joined(separator: "  ")
        }.joined(separator: "\n")
    }
}
