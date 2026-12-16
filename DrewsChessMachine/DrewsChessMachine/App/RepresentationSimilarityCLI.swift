import CryptoKit
import Foundation

/// `--representation-similarity <statistics folder> --similarity-out <new file>`:
/// A8 (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, "A3 / A4 / A8";
/// the computation is `RepresentationSimilarity`), CPU only, from one F3
/// statistics folder (`ActivationStatsFile`).
///
/// - A single model's folder (`--activation-stats`): debiased CKA between
///   every two sites of the checkpoint — sites with squares on (position,
///   square) rows, `value.fc1` against every site on position rows — over all
///   three folds' rows.
/// - A paired folder (`--activation-pair-stats`): CKA between every A site and
///   every B site, and for each site both models read, the diagonal
///   correlation and the channel matching (train fold fits, test fold scores).
///
/// Exit status: 0 done; 250 usage; 251 statistics unusable; 252 output
/// unusable.
enum RepresentationSimilarityCLI {
    static let flag = "--representation-similarity"
    static let outFlag = "--similarity-out"
    static let schema = 1

    private enum ExitCode: Int32 {
        case usage = 250
        case inputUnusable = 251
        case outputUnusable = 252
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    private static func say(_ message: String) {
        FileHandle.standardError.write(Data(("[SIMILARITY] " + message + "\n").utf8))
        SessionLogger.shared.log("[SIMILARITY] " + message)
    }

    /// Never returns when the command is on the command line.
    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let folderURL: URL, outURL: URL
        do {
            let arguments = try InsightCLIArguments(rawArgs, command: flag, valueFlags: [flag, outFlag])
            folderURL = try arguments.url(flag)
            outURL = try arguments.url(outFlag)
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let started = Date()
        let stored: ActivationStatsFile.Stored
        do {
            stored = try ActivationStatsFile.read(folder: folderURL)
        } catch {
            fail("error: \(folderURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        let report: [String: Any]
        do {
            report = try similarityReport(stored)
        } catch {
            fail("error: \(folderURL.path): \(error.localizedDescription)", code: .inputUnusable)
        }
        do {
            let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted])
            _ = try FileSafety.writeNewFile(data, at: outURL)
        } catch {
            fail("error: \(outURL.path): \(error.localizedDescription)", code: .outputUnusable)
        }
        say(String(format: "done in %.1f s: %@", Date().timeIntervalSince(started), outURL.path))
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }

    /// A stored Gram matrix of `fold` (`gram_square` / `gram_position`).
    static func gram(_ stored: ActivationStatsFile.Stored, _ name: String, fold: ActivationSample.Fold) throws -> GramSums {
        guard let block = stored.manifest.blocks.first(where: { $0.name == name && $0.fold == fold.rawValue && $0.site == nil }),
              let dimension = block.dimension else {
            throw ActivationStatistics.StatisticsError.shape("no \(name) of fold \(fold.rawValue)")
        }
        let sums = try GramSums(dimension: dimension, matrix: try stored.block(name, fold: fold))
        // The constant column's own count is the rows the block holds.
        guard sums.rows == Double(block.observations) else {
            throw ActivationStatistics.StatisticsError.shape("\(name) of fold \(fold.rawValue) counts \(sums.rows) rows, its "
                + "manifest \(block.observations)")
        }
        return sums
    }

    /// The report for one statistics folder (see the type doc).
    static func similarityReport(_ stored: ActivationStatsFile.Stored) throws -> [String: Any] {
        let manifest = stored.manifest
        let squareAll = try GramSums.combined(ActivationSample.Fold.allCases.map { try gram(stored, "gram_square", fold: $0) })
        let positionAll = try GramSums.combined(ActivationSample.Fold.allCases.map { try gram(stored, "gram_position", fold: $0) })
        var report: [String: Any] = [
            "schema": schema, "kind": manifest.kind, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash,
            "statistics": ["path": stored.folder.path, "data_sha256": manifest.dataSHA256, "build": manifest.build,
                           "git": manifest.git] as [String: Any],
            "models": manifest.models.map { ["role": $0.role, "model_id": $0.modelID, "file_sha256": $0.fileSHA256,
                                             "path": $0.path] },
            "sample": ["sha256": manifest.sample.sha256, "corpus_id": manifest.sample.corpusID,
                       "positions": manifest.sample.positions] as [String: Any],
            // Statistics whose readback network differed from production and
            // were allowed by name (F3): their site's values are still the
            // site's, the network's outputs are what moved.
            "readback_difference_allowed": manifest.agreements.filter(\.differenceAllowed).flatMap(\.sites),
            "rows": ["position_square": squareAll.rows, "position": positionAll.rows],
            "acceptance": ["test_r": RepresentationSimilarity.acceptedTestCorrelation,
                           "low_variance_relative_floor": RepresentationSimilarity.lowVarianceRelativeFloor],
        ]
        let pairs: [(ActivationStatsFile.SiteRef, ActivationStatsFile.SiteRef)]
        switch manifest.kind {
        case "single":
            pairs = manifest.sites.enumerated().flatMap { i, a in manifest.sites[i...].map { (a, $0) } }
        case "pair":
            let a = manifest.sites.filter { $0.role == "A" }, b = manifest.sites.filter { $0.role == "B" }
            pairs = a.flatMap { siteA in b.map { (siteA, $0) } }
        default:
            throw ActivationStatistics.StatisticsError.shape("statistics of kind '\(manifest.kind)'")
        }
        let entries = try RepresentationSimilarity.ckaEntries(
            pairs: pairs, squareLayout: manifest.squareLayout, squareGram: squareAll,
            positionLayout: manifest.positionLayout, positionGram: positionAll)
        report["cka"] = entries.map { entry -> [String: Any] in
            ["a": entry.a, "b": entry.b, "rows": entry.rows.rawValue, "cka": entry.cka.map { $0 as Any } ?? NSNull()]
        }
        guard manifest.kind == "pair" else { return report }
        let trainSquare = try gram(stored, "gram_square", fold: .train), testSquare = try gram(stored, "gram_square", fold: .test)
        let trainPosition = try gram(stored, "gram_position", fold: .train)
        let testPosition = try gram(stored, "gram_position", fold: .test)

        var matchings: [[String: Any]] = []
        for siteA in manifest.sites where siteA.role == "A" {
            guard let siteB = manifest.sites.first(where: { $0.role == "B" && $0.site == siteA.site }) else { continue }
            let kind = RepresentationSimilarity.rowKind(siteA, siteB)
            let layout = kind == .positionSquare ? manifest.squareLayout : manifest.positionLayout
            guard let a = RepresentationSimilarity.columns(of: siteA.name, in: layout),
                  let b = RepresentationSimilarity.columns(of: siteB.name, in: layout) else { continue }
            let train = kind == .positionSquare ? trainSquare : trainPosition
            let test = kind == .positionSquare ? testSquare : testPosition
            // Matching needs rows to fit on and held-out rows to judge on
            // (two at least for a correlation); an empty fold would report
            // every channel "unmatched" without evidence.
            guard train.rows >= 2, test.rows >= 2 else {
                throw ActivationStatistics.StatisticsError.shape("matching \(siteA.site) needs train and test rows "
                    + "(\(train.rows), \(test.rows) \(kind.rawValue) rows)")
            }
            let matching = try RepresentationSimilarity.match(site: siteA.site, a: a, b: b, rows: kind, train: train, test: test)
            let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(matching))
            guard var object = encoded as? [String: Any] else { continue }
            let accepted = matching.matches.filter(\.accepted)
            let diagonal = matching.diagonalTestCorrelation.compactMap { $0 }.sorted()
            object["accepted_matches"] = accepted.count
            let middle = diagonal.count / 2
            object["median_diagonal_test_r"] = diagonal.isEmpty ? NSNull()
                : (diagonal.count % 2 == 1 ? diagonal[middle] : (diagonal[middle - 1] + diagonal[middle]) / 2) as Any
            matchings.append(object)
        }
        report["matching"] = matchings
        return report
    }
}
