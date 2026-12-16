import Foundation

/// Compare (`NETWORK_INSIGHT_PLAN.md` S1, the base plan's second release):
/// two passes as a paired difference of their per-puzzle effects, read from
/// the records. A pass's effect on puzzle i is its change against its own
/// intact pass (solve change −1 / 0 / +1, NLL change); the comparison is
/// A's effect minus B's, puzzle by puzzle. Two units, two methods of one
/// unit, or one unit at two checkpoints of one lineage (two runs of the same
/// puzzle set). Across networks that are not one lineage, channel k of one
/// need not mean channel k of the other, so only whole-network outcomes (the
/// two intact passes) are compared.
enum AblationCompare {
    /// One side: a pass and the intact pass it is measured against.
    struct Side: Sendable {
        let label: String
        let intact: AblationPassRecord
        let ablated: AblationPassRecord
    }

    /// One puzzle's paired difference.
    struct PuzzleDifference: Sendable, Equatable {
        let puzzle: Int
        /// A's solve change minus B's (−2 … +2).
        let solveDifference: Int
        /// A's NLL change minus B's.
        let nllDifference: Double
    }

    struct Result: Sendable, Equatable {
        let a: String
        let b: String
        let puzzles: Int
        /// Puzzles where A's solve change is below B's (A costs more there).
        let aWorse: Int
        /// Puzzles where A's solve change is above B's.
        let bWorse: Int
        /// Mean of A's solve change minus B's: A's Δ solve rate minus B's.
        let meanSolveDifference: Double
        let meanNLLDifference: Double
        /// Wilcoxon signed-rank p of the NLL differences (`AblationSummary`).
        let nllWilcoxonP: Double
        /// The largest |NLL difference| puzzles, largest first.
        let largest: [PuzzleDifference]
    }

    static let largestListed = 25

    /// Per-puzzle outcomes one side contributes: a pass's changes against
    /// its intact pass, or (whole-network compare) an intact pass's own
    /// solves and NLL.
    struct Outcomes: Sendable {
        let label: String
        let solve: [Int]
        let nll: [Double]

        /// A pass's effect: its record minus its intact pass's.
        init(_ side: Side) throws {
            let n = side.ablated.solved.count
            guard side.intact.solved.count == n else {
                throw AblationError.recordUnreadable("\(side.label): the pass and its intact pass hold different puzzle counts")
            }
            label = side.label
            solve = (0..<n).map { Int(side.ablated.solved[$0]) - Int(side.intact.solved[$0]) }
            nll = (0..<n).map { Double(side.ablated.nll[$0]) - Double(side.intact.nll[$0]) }
        }

        /// A network's own outcomes (its intact pass).
        init(label: String, intact: AblationPassRecord) {
            self.label = label
            solve = intact.solved.map { Int($0) }
            nll = intact.nll.map { Double($0) }
        }
    }

    /// The paired difference of `a`'s and `b`'s effects (same puzzles, same
    /// order).
    static func compare(_ a: Side, _ b: Side) throws -> Result {
        try compare(Outcomes(a), Outcomes(b))
    }

    /// Whole-network outcomes of two networks: A's intact pass minus B's.
    static func compareIntact(_ a: (label: String, intact: AblationPassRecord),
                              _ b: (label: String, intact: AblationPassRecord)) throws -> Result {
        try compare(Outcomes(label: a.label, intact: a.intact), Outcomes(label: b.label, intact: b.intact))
    }

    /// A's outcomes minus B's, puzzle by puzzle.
    static func compare(_ a: Outcomes, _ b: Outcomes) throws -> Result {
        let n = a.solve.count
        guard b.solve.count == n, n > 0 else {
            throw AblationError.recordUnreadable("the compared records hold different puzzle counts")
        }
        var aWorse = 0, bWorse = 0, solveSum = 0
        var nllDifferences = [Double](repeating: 0, count: n)
        var differences: [PuzzleDifference] = []
        differences.reserveCapacity(n)
        for i in 0..<n {
            let solve = a.solve[i] - b.solve[i]
            if solve < 0 { aWorse += 1 }
            if solve > 0 { bWorse += 1 }
            solveSum += solve
            let nll = a.nll[i] - b.nll[i]
            nllDifferences[i] = nll
            if solve != 0 || nll != 0 {
                differences.append(PuzzleDifference(puzzle: i, solveDifference: solve, nllDifference: nll))
            }
        }
        let largest = differences.sorted {
            abs($0.nllDifference) != abs($1.nllDifference) ? abs($0.nllDifference) > abs($1.nllDifference) : $0.puzzle < $1.puzzle
        }
        return Result(a: a.label, b: b.label, puzzles: n, aWorse: aWorse, bWorse: bWorse,
                      meanSolveDifference: Double(solveSum) / Double(n),
                      meanNLLDifference: nllDifferences.reduce(0, +) / Double(n),
                      nllWilcoxonP: AblationSummary.wilcoxonSignedRankP(nllDifferences),
                      largest: Array(largest.prefix(largestListed)))
    }

    // MARK: - Which comparisons two runs allow

    /// What two runs' models allow comparing.
    enum Scope: Equatable, Sendable {
        /// The same model, or two checkpoints of one lineage: unit passes.
        case units
        /// Different networks: whole-network outcomes only, with the reason.
        case wholeNetworkOnly(String)
    }

    /// The scope of comparing run `a` with run `b` (same puzzle set
    /// required): unit passes when both model files are the runs' own
    /// (`StoredRun.requireSameModel`) and are one file or share a lineage
    /// run ID (exact resumes inherit it); whole-network outcomes otherwise. Reads and
    /// hashes both model files: call off the main actor.
    static func scope(runA: URL, runB: URL) throws -> Scope {
        let a = try runIdentity(runA), b = try runIdentity(runB)
        guard a.setFingerprint == b.setFingerprint, a.puzzles == b.puzzles else {
            throw AblationRunFolder.FolderError.mismatch("the runs mapped different puzzle sets")
        }
        // Both runs mapped the same model (the same recorded hash): its own
        // units pair, whatever its file is now.
        if let modelA = a.modelHash, modelA == b.modelHash { return .units }
        let modelA: (fileSHA256: String, lineage: String?), modelB: (fileSHA256: String, lineage: String?)
        do {
            modelA = try model(of: a)
            modelB = try model(of: b)
        } catch {
            return .wholeNetworkOnly("the lineage cannot be checked: \(error.localizedDescription)")
        }
        // The same file under two manifest schemas (a content hash and a
        // file hash never compare): one model, its own units.
        if modelA.fileSHA256 == modelB.fileSHA256 { return .units }
        guard let lineageA = modelA.lineage, let lineageB = modelB.lineage else {
            let unrecorded = [(a, modelA), (b, modelB)].filter { $0.1.lineage == nil }.map(\.0.modelFile)
            return .wholeNetworkOnly("the lineage cannot be checked: \(unrecorded.joined(separator: ", ")) records no lineage")
        }
        guard lineageA == lineageB else {
            return .wholeNetworkOnly("the models are of different lineages (\(lineageA), \(lineageB))")
        }
        return .units
    }

    private struct RunIdentity {
        let run: AblationRunFolder.StoredRun
        let modelFile: String
        /// What the run recorded of its model: the whole file's SHA-256
        /// (schema 2), or the content hash with the model ID (schema 1);
        /// nil when it recorded neither.
        let modelHash: String?
        let setFingerprint: String
        let puzzles: Int
    }

    private static func runIdentity(_ folder: URL) throws -> RunIdentity {
        let url = folder.appendingPathComponent("manifest.json")
        let run = try AblationRunFolder.readStoredRun(folder)
        let manifest = run.manifest
        guard let path = manifest["model_path"] as? String, let modelID = manifest["model_id"] as? String,
              let set = manifest["set"] as? [String: Any], let fingerprint = set["fingerprint_sha256"] as? String,
              let puzzles = set["puzzles"] as? Int else {
            throw AblationRunFolder.FolderError.manifest("\(url.path) lacks the model path, model ID or set")
        }
        let modelHash: String?
        if run.schema == 1 {
            modelHash = (manifest["model_content_sha256"] as? String).map { "content \($0) \(modelID)" }
        } else {
            modelHash = (manifest["model_file_sha256"] as? String).map { "file \($0)" }
        }
        return RunIdentity(run: run, modelFile: path, modelHash: modelHash, setFingerprint: fingerprint, puzzles: puzzles)
    }

    /// A run's model file, which must still be the run's: its SHA-256 and
    /// its lineage run ID (nil when it records none).
    private static func model(of identity: RunIdentity) throws -> (fileSHA256: String, lineage: String?) {
        let (file, modelIdentity) = try AblationRunFolder.loadModel(at: URL(fileURLWithPath: identity.modelFile))
        try identity.run.requireSameModel(modelIdentity)
        return (modelIdentity.fileSHA256, file.safetensorsProvenance?.lineage.record?.run.lineageRunID)
    }

    /// A pass record of a run folder (`passes/<file>`), validated against
    /// the run's puzzle count.
    static func record(runFolder: URL, file: String, puzzles: Int) throws -> AblationPassRecord {
        let url = runFolder.appendingPathComponent("passes").appendingPathComponent(file)
        let record = try AblationPassRecord(decoding: Data(contentsOf: url))
        guard record.solved.count == puzzles else {
            throw AblationError.recordUnreadable("\(url.path) holds \(record.solved.count) rows; the run has \(puzzles) puzzles")
        }
        return record
    }
}
