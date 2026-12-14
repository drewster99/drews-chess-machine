import Darwin
import Foundation

/// `--engram-geometry`: where Engram file memory earns its keep, by board
/// geometry (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, B4).
///
/// ```
/// DrewsChessMachine --engram-geometry --geometry-spec <spec.json> --probe-set-file <set.json> --geometry-out <new file>
/// ```
///
/// The spec lists paired per-puzzle records of the Engram series analysis
/// (E-0031, `experiments/20261209-engram-series-analysis/`): per run and
/// step, the Engram run intact (`on`), with every table zeroed (`off`) and
/// R-mxrv at the same step (`baseline`). Each record is the series' compact
/// form — UInt16 rank of the right move per puzzle, then Float32 NLL per
/// puzzle, in set order (`probe_all.py compact`).
///
/// Per puzzle at a step, of the puzzles the memory-off network misses:
/// - a **genuine new solve**: memory on solves it and R-mxrv does not;
/// - a **restored solve**: memory on solves it and R-mxrv does too (the
///   memory makes up for what the trunk lost, not new knowledge).
/// Each geometry level's enrichment is the Mantel-Haenszel odds ratio of a
/// genuine new solve inside the level against outside it, pooled over the
/// run's steps (one 2×2 table per step), with its Mantel-Haenszel χ² p and
/// a Benjamini-Yekutieli q over every level of the run.
///
/// CPU only. Exit status: 0 done; 200 usage; 201 spec or records unusable;
/// 202 output unusable; 203 set unusable.
enum EngramGeometryCLI {
    static let flag = "--engram-geometry"
    static let specFlag = "--geometry-spec"
    static let outFlag = "--geometry-out"

    private enum ExitCode: Int32 {
        case usage = 200
        case inputUnusable = 201
        case outputUnusable = 202
        case setUnusable = 203
    }

    struct Comparison: Codable, Sendable, Equatable {
        let run: String
        let step: Int
        let on: String
        let off: String
        let baseline: String
    }

    private static func fail(_ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        SessionLogger.shared.shutdown()
        Darwin.exit(code.rawValue)
    }

    static func handleIfRequested(rawArgs: [String]) {
        guard rawArgs.contains(flag) else { return }
        SessionLogger.shared.start()
        let arguments: InsightCLIArguments
        do {
            arguments = try InsightCLIArguments(rawArgs, command: flag,
                                                valueFlags: [specFlag, ProbeModelCLI.setFileFlag, outFlag], switchFlags: [flag])
            for required in [specFlag, ProbeModelCLI.setFileFlag, outFlag] { _ = try arguments.required(required) }
        } catch {
            fail("error: \(error.localizedDescription)", code: .usage)
        }
        let battery: ProbeModelCLI.ProbeBattery
        do {
            battery = try ProbeModelCLI.batteries(for: .setFile(path: try arguments.required(ProbeModelCLI.setFileFlag)))[0]
        } catch {
            fail("error: \(ProbeModelCLI.setFileFlag): \(error.localizedDescription)", code: .setUnusable)
        }
        let probes = battery.testSet.probes
        var byRun: [String: [(step: Int, outcomes: [EngramGeometry.Outcome])]] = [:]
        do {
            let comparisons = try JSONDecoder().decode([Comparison].self, from: Data(contentsOf: try arguments.url(specFlag)))
            guard !comparisons.isEmpty else { throw EngramGeometry.GeometryError.record("the spec lists no comparisons") }
            var seen = Set<String>()
            for comparison in comparisons {
                // One stratum per run and step, and each file the record of
                // that step and variant (`<step>-<variant>-<build>.bin`).
                guard seen.insert("\(comparison.run)|\(comparison.step)").inserted else {
                    throw EngramGeometry.GeometryError.record("\(comparison.run) step \(comparison.step) is listed twice")
                }
                for (path, variant) in [(comparison.on, "intact"), (comparison.off, "off"), (comparison.baseline, "intact")] {
                    guard URL(fileURLWithPath: path).lastPathComponent.hasPrefix("\(comparison.step)-\(variant)-") else {
                        throw EngramGeometry.GeometryError.record("\(path) is not the \(variant) record of step \(comparison.step)")
                    }
                }
                let on = try EngramGeometry.readRanks(at: URL(fileURLWithPath: comparison.on), puzzles: probes.count)
                let off = try EngramGeometry.readRanks(at: URL(fileURLWithPath: comparison.off), puzzles: probes.count)
                let baseline = try EngramGeometry.readRanks(at: URL(fileURLWithPath: comparison.baseline), puzzles: probes.count)
                byRun[comparison.run, default: []].append(
                    (comparison.step, EngramGeometry.outcomes(on: on, off: off, baseline: baseline)))
            }
        } catch {
            fail("error: \(specFlag): \(error.localizedDescription)", code: .inputUnusable)
        }
        let geometry: [[String: String]]
        do {
            geometry = try probes.map { try EngramGeometry.geometry(of: $0) }
        } catch {
            fail("error: board labels: \(error.localizedDescription)", code: .setUnusable)
        }
        var runs: [[String: Any]] = []
        for run in byRun.keys.sorted() {
            guard let steps = byRun[run] else { continue }
            let tables = EngramGeometry.enrichment(geometry: geometry, strata: steps.map(\.outcomes))
            var counts: [String: Int] = [:]
            for stratum in steps { for outcome in stratum.outcomes { counts[outcome.rawValue, default: 0] += 1 } }
            runs.append([
                "run": run, "steps": steps.map(\.step).sorted(), "outcome_counts": counts,
                "levels": tables.map { $0.jsonObject },
            ])
        }
        do {
            try CheckpointHistoryCLI.publishJSON([
                "schema": 1, "build": BuildInfo.buildNumber, "git": BuildInfo.gitHash,
                "set": ["id": battery.testSet.id, "fingerprint_sha256": battery.testSet.fingerprintSHA256, "puzzles": probes.count],
                "spec": try arguments.url(specFlag).path,
                "definitions": [
                    "at_risk": "puzzles the memory-off network misses",
                    "genuine_new_solve": "memory on solves, R-mxrv at the same step does not",
                    "restored_solve": "memory on solves, R-mxrv does too",
                    "odds_ratio": "Mantel-Haenszel over the run's steps, genuine new solve inside vs outside the level, at-risk puzzles",
                    "q": "Benjamini-Yekutieli over every level of the run",
                ],
                "runs": runs,
            ], to: try arguments.url(outFlag))
        } catch {
            fail("error: \(outFlag): \(error.localizedDescription)", code: .outputUnusable)
        }
        SessionLogger.shared.shutdown()
        Darwin.exit(0)
    }
}

/// B4's rules (pure, so tests reach them).
enum EngramGeometry {
    enum GeometryError: Error, LocalizedError {
        case record(String)
        var errorDescription: String? {
            switch self { case .record(let detail): return detail }
        }
    }

    /// One puzzle's outcome at one step.
    enum Outcome: String, Sendable, Equatable {
        /// Memory off solves it (not at risk).
        case offSolves = "off_solves"
        case genuineNewSolve = "genuine_new_solve"
        case restoredSolve = "restored_solve"
        /// At risk and memory on misses it too.
        case missed
    }

    static func outcomes(on: [UInt16], off: [UInt16], baseline: [UInt16]) -> [Outcome] {
        on.indices.map { i in
            if off[i] == 1 { return .offSolves }
            if on[i] != 1 { return .missed }
            return baseline[i] == 1 ? .restoredSolve : .genuineNewSolve
        }
    }

    /// The ranks of a compact record (UInt16 rank × puzzles, then Float32 NLL
    /// × puzzles).
    static func readRanks(at url: URL, puzzles: Int) throws -> [UInt16] {
        let data = try Data(contentsOf: url)
        guard data.count == puzzles * 6 else {
            throw GeometryError.record("\(url.path) holds \(data.count) bytes, not \(puzzles) puzzles × 6")
        }
        return data.withUnsafeBytes { raw in
            (0..<puzzles).map { UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)) }
        }
    }

    // MARK: - Geometry

    /// A puzzle's geometry levels (feature → level), from its position and
    /// its first accepted legal move.
    static func geometry(of probe: TacticalProbe) throws -> [String: String] {
        let labels = try BoardConceptLabels(probe.state)
        guard let right = probe.acceptable.filter({ labels.legalMoves.contains($0) }).sorted(by: { $0.uci < $1.uci }).first,
              let piece = probe.state.board[right.fromRow * 8 + right.fromCol] else {
            throw GeometryError.record("puzzle \(probe.name) has no legal accepted move")
        }
        let board = probe.state.board
        let mover = labels.mover
        let opponentKing = labels.opponentSide.king
        var levels: [String: String] = [:]
        let open = labels.openFiles.count
        levels["open_files"] = open >= 3 ? "3+" : String(open)
        levels["solution_piece"] = "\(piece.type)"
        let dr = abs(right.toRow - right.fromRow), dc = abs(right.toCol - right.fromCol)
        let slider = [PieceType.bishop, .rook, .queen].contains(piece.type)
        levels["solution_along_file"] = slider && dc == 0 ? "yes" : "no"
        let length = max(dr, dc)
        levels["solution_move_distance"] = !slider ? "not_a_slider" : length == 1 ? "1" : length <= 3 ? "2-3" : "4+"
        // The free ray the solution slider moves along: squares from its
        // origin to the first piece (or the edge) in its direction.
        if slider {
            let dRow = (right.toRow - right.fromRow).signum(), dCol = (right.toCol - right.fromCol).signum()
            var r = right.fromRow + dRow, c = right.fromCol + dCol, free = 0
            while (0..<8).contains(r), (0..<8).contains(c), board[r * 8 + c] == nil { free += 1; r += dRow; c += dCol }
            levels["solution_ray_to_first_blocker"] = free <= 1 ? "\(free)" : free <= 3 ? "2-3" : "4+"
        } else {
            levels["solution_ray_to_first_blocker"] = "not_a_slider"
        }
        // A mover rook or queen on the opponent king's file or rank, and
        // whether the line between them is open (an open line wins; a rook's
        // over a queen's).
        var alignment = "none"
        var openPieces: [PieceType] = []
        for square in 0..<64 {
            guard let p = board[square], p.color == mover, p.type == .rook || p.type == .queen else { continue }
            let sameFile = square % 8 == opponentKing % 8, sameRank = square / 8 == opponentKing / 8
            guard sameFile || sameRank else { continue }
            let step = sameFile ? (opponentKing > square ? 8 : -8) : (opponentKing > square ? 1 : -1)
            var s = square + step
            var blocked = false
            while s != opponentKing {
                if board[s] != nil { blocked = true }
                s += step
            }
            if !blocked { openPieces.append(p.type) } else if alignment == "none" { alignment = "blocked_line" }
        }
        if openPieces.contains(.rook) { alignment = "rook_open_line" } else if openPieces.contains(.queen) { alignment = "queen_open_line" }
        levels["rook_king_alignment"] = alignment
        // The nearest piece along the opponent king's file.
        var nearest: Int?
        for direction in [-8, 8] {
            var s = opponentKing + direction, distance = 1
            while (0..<64).contains(s) {
                if board[s] != nil { nearest = min(nearest ?? distance, distance); break }
                s += direction
                distance += 1
            }
        }
        levels["king_file_first_blocker"] = nearest.map { $0 >= 3 ? "3+" : String($0) } ?? "none"
        if piece.type == .pawn {
            // Capture direction from the mover's view (its left is the a-file
            // side for White, the h-file side for Black).
            let towardA = right.toCol < right.fromCol
            levels["pawn_move"] = right.fromCol == right.toCol ? "push"
                : (towardA == (mover == .white)) ? "capture_left" : "capture_right"
        } else {
            levels["pawn_move"] = "not_a_pawn"
        }
        let destinationFilePawns = (0..<8).compactMap { board[$0 * 8 + right.toCol] }.filter { $0.type == .pawn }
        levels["destination_file"] = destinationFilePawns.isEmpty ? "open"
            : destinationFilePawns.allSatisfy({ $0.color != mover }) ? "half_open_for_mover" : "has_mover_pawn"
        return levels
    }

    // MARK: - Enrichment

    /// One level's pooled table.
    struct Level: Sendable {
        let feature: String
        let level: String
        /// Summed over strata: at-risk puzzles inside / outside the level, and
        /// genuine new solves among them.
        let inside: Int
        let insideNew: Int
        let outside: Int
        let outsideNew: Int
        let oddsRatio: Double
        let p: Double
        var q: Double

        var jsonObject: [String: Any] {
            ["feature": feature, "level": level, "at_risk_inside": inside, "new_inside": insideNew,
             "at_risk_outside": outside, "new_outside": outsideNew,
             "rate_inside": inside > 0 ? Double(insideNew) / Double(inside) : NSNull(),
             "rate_outside": outside > 0 ? Double(outsideNew) / Double(outside) : NSNull(),
             "odds_ratio_mh": oddsRatio.isFinite ? oddsRatio : NSNull(), "p": p.isFinite ? p : NSNull(),
             "q": q.isFinite ? q : NSNull()]
        }
    }

    /// Every (feature, level)'s Mantel-Haenszel table over `strata` (each a
    /// step's outcomes, in set order), with BY q over all levels.
    static func enrichment(geometry: [[String: String]], strata: [[Outcome]]) -> [Level] {
        var keys = Set<[String]>()
        for puzzle in geometry { for (feature, level) in puzzle { keys.insert([feature, level]) } }
        var levels: [Level] = []
        for key in keys.sorted(by: { $0.lexicographicallyPrecedes($1) }) {
            let (feature, level) = (key[0], key[1])
            var numerator = 0.0, denominator = 0.0
            var sumA = 0.0, sumExpected = 0.0, sumVariance = 0.0
            var inside = 0, insideNew = 0, outside = 0, outsideNew = 0
            for outcomes in strata {
                // a: inside & new, b: inside & not, c: outside & new, d: outside & not.
                var a = 0.0, b = 0.0, c = 0.0, d = 0.0
                for (i, outcome) in outcomes.enumerated() where outcome != .offSolves {
                    let isNew = outcome == .genuineNewSolve
                    let isInside = geometry[i][feature] == level
                    switch (isInside, isNew) {
                    case (true, true): a += 1
                    case (true, false): b += 1
                    case (false, true): c += 1
                    case (false, false): d += 1
                    }
                }
                let n = a + b + c + d
                inside += Int(a + b); insideNew += Int(a); outside += Int(c + d); outsideNew += Int(c)
                // A stratum of one puzzle carries no information about the
                // association; it is counted above but not tested.
                guard n > 1 else { continue }
                numerator += a * d / n
                denominator += b * c / n
                sumA += a
                sumExpected += (a + b) * (a + c) / n
                sumVariance += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
            }
            let oddsRatio = denominator > 0 ? numerator / denominator : .nan
            let corrected = max(0, abs(sumA - sumExpected) - 0.5)
            let chiSquare = sumVariance > 0 ? corrected * corrected / sumVariance : .nan
            let p = chiSquare.isFinite ? erfc(sqrt(max(0, chiSquare) / 2)) : .nan
            levels.append(Level(feature: feature, level: level, inside: inside, insideNew: insideNew, outside: outside,
                                outsideNew: outsideNew, oddsRatio: oddsRatio, p: p, q: .nan))
        }
        let tested = levels.indices.filter { levels[$0].p.isFinite }
        let q = AblationSummary.benjaminiYekutieli(tested.map { levels[$0].p })
        for (slot, index) in tested.enumerated() { levels[index].q = q[slot] }
        return levels
    }
}
