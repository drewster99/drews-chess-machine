import os
import Foundation

// MARK: - Tactical Probe — Types

/// Coarse buckets for the starter probe set. Used only to label log
/// lines so a grep can pull out, e.g., "how do mate-in-1 verdicts
/// look across the last N probes?"
///
/// The `lichess*` cases tag positions from the bundled 200-puzzle
/// Lichess set (`LichessProbeData.largeSet`). They keep the rawValue
/// string distinct from the hand-built starter set so a grep on
/// `[TACTICAL] mateInOne` vs `[TACTICAL] lichessMateIn1` separates the
/// two scoreboards. The eight Lichess buckets are the theme names from
/// the Lichess puzzle DB the curation script filters on, in the same
/// priority order the Python-side bucketing uses.
enum ProbeCategory: String, Codable, Sendable, CaseIterable {
    case mateInOne
    case hangingPieceCapture
    case forcedPromotion
    /// A winning position with a tempting move that stalemates the
    /// opponent. The network must find the non-stalemating winning
    /// continuation. Different failure mode from `.mateInOne` — it
    /// tests "does the network look ahead to opponent's reply" in
    /// addition to "can it find the right move."
    case avoidStalemate
    /// Side-to-move is in check with exactly one legal escape. Tests
    /// defensive reasoning — finding the required defense rather
    /// than picking from many attacking options. Existing probes are
    /// all white-attacking; this fills in the "what about when the
    /// network is on the defensive" gap.
    case defensiveMustFind

    // Lichess large-set buckets (200 puzzles, 25 per category).
    case lichessMateIn1
    case lichessHangingPiece
    case lichessFork
    case lichessPin
    case lichessSkewer
    case lichessOpening
    case lichessMiddlegame
    case lichessEndgame

    // Wide-set additional buckets. The wide longitudinal probe set
    // (`LichessProbeData.wideSet`, ~4,435 puzzles, rating 400–3200)
    // carries five themes the 200-set never did. Pure additions — the
    // eight buckets above are unchanged — so `init(lichessThemeID:)` maps
    // every wide-set theme string and the loader never hits its
    // unknown-theme `preconditionFailure`.
    case lichessMateIn2
    case lichessDiscoveredAttack
    case lichessDeflection
    case lichessSacrifice
    case lichessPromotion

    /// The Lichess puzzle-DB theme a `lichess*` bucket holds, exactly as the
    /// bundled sets' `theme` field spells it; nil for the hand-built
    /// buckets. The one mapping between the two: the set loader reads it
    /// backwards (`init(lichessThemeID:)`) and test-set results record it.
    var lichessThemeID: String? {
        switch self {
        case .mateInOne, .hangingPieceCapture, .forcedPromotion, .avoidStalemate, .defensiveMustFind:
            return nil
        case .lichessMateIn1: return "mateIn1"
        case .lichessHangingPiece: return "hangingPiece"
        case .lichessFork: return "fork"
        case .lichessPin: return "pin"
        case .lichessSkewer: return "skewer"
        case .lichessOpening: return "opening"
        case .lichessMiddlegame: return "middlegame"
        case .lichessEndgame: return "endgame"
        case .lichessMateIn2: return "mateIn2"
        case .lichessDiscoveredAttack: return "discoveredAttack"
        case .lichessDeflection: return "deflection"
        case .lichessSacrifice: return "sacrifice"
        case .lichessPromotion: return "promotion"
        }
    }

    /// The bucket holding Lichess theme `themeID`, or nil for a theme no
    /// bucket holds.
    init?(lichessThemeID themeID: String) {
        guard let match = Self.allCases.first(where: { $0.lichessThemeID == themeID }) else { return nil }
        self = match
    }

    /// The bucket's name for people: probe tables, the detail window and
    /// the test-set results written into model files.
    var title: String {
        switch self {
        case .mateInOne: return "Mate in one (hand-built)"
        case .hangingPieceCapture: return "Hanging piece capture (hand-built)"
        case .forcedPromotion: return "Forced promotion (hand-built)"
        case .avoidStalemate: return "Avoid stalemate (hand-built)"
        case .defensiveMustFind: return "Defensive must-find (hand-built)"
        case .lichessMateIn1: return "Mate in 1"
        case .lichessHangingPiece: return "Hanging piece"
        case .lichessFork: return "Fork"
        case .lichessPin: return "Pin"
        case .lichessSkewer: return "Skewer"
        case .lichessOpening: return "Opening"
        case .lichessMiddlegame: return "Middlegame"
        case .lichessEndgame: return "Endgame"
        case .lichessMateIn2: return "Mate in 2"
        case .lichessDiscoveredAttack: return "Discovered attack"
        case .lichessDeflection: return "Deflection"
        case .lichessSacrifice: return "Sacrifice"
        case .lichessPromotion: return "Promotion"
        }
    }
}

/// A single hand-built tactical position with an unambiguous "right
/// move." We do not have a FEN parser — every fixture is constructed
/// cell-by-cell via the `Piece(type:color:)` + manual `GameState`
/// init path already used by `SessionController+Diagnostics.swift`.
///
/// `acceptable` is a set because forced-promotion positions could
/// reasonably accept any non-stalemating promotion, and avoid-
/// stalemate positions might have multiple safe mates. For mate-in-1
/// and free-capture fixtures the set has exactly one element.
struct TacticalProbe: Sendable {
    /// Full name including the canonical correct move, e.g.
    /// `"Free knight, Be4xc6"`. Used in `[TACTICAL]` log lines and
    /// in the monitor's popover heading where having both the
    /// description and the correct move on the same line is useful.
    let name: String
    /// Short description without the move, e.g. `"Free knight"`. Used
    /// in the monitor's PROBE column where ACTUAL / EXPECTED columns
    /// already display the moves themselves, so repeating the move
    /// in the name would be redundant noise.
    let shortDescription: String
    let category: ProbeCategory
    let state: GameState
    let acceptable: Set<ChessMove>
}

/// Bucketed result of running one probe against the network. The
/// thresholds are deliberately conservative — `correctAndConfident`
/// requires the network to put more than half its legal-masked mass on
/// the expected move(s). Early in training we expect mostly
/// `correctButFlat` results on mate-in-1 positions; if even those come
/// back `wrong`, the network can't represent sharp policy and we have
/// a capacity question.
enum ProbeVerdict: String, Codable, Sendable {
    case correctAndConfident   // expected move ranked #1 AND combined prob ≥ 0.5
    case correctButFlat        // expected move ranked #1 AND combined prob <  0.5
    case correctInTop5         // expected move ranked 2..5
    case wrong                 // expected move ranked >5 or not found in legals
    case error                 // forward pass failed / network missing / non-finite outputs
}

/// One probe's full result. The top-5 list is *legal-masked-and-
/// renormalized* — i.e. the probabilities sum to ~1.0 across just the
/// legal moves — so `prob` values read like "of the legal moves
/// available, the network put X% here." This is the right framing for
/// "passive vs decisive play" intuition; the raw 4864-cell softmax
/// would be polluted by ~1% illegal mass and harder to read.
struct ProbeResult: Sendable {
    let probe: TacticalProbe
    /// Top-5 legal moves by probability, descending. Each `prob` is
    /// from the legal-masked renormalized distribution.
    let topMoves: [TopMoveEntry]
    /// 1-indexed rank of the BEST acceptable move among legals (lowest
    /// rank wins). Nil if no acceptable move is legal in this position
    /// — that would be a fixture bug.
    let expectedRank: Int?
    /// Sum of legal-masked probabilities across all `acceptable` moves
    /// that are legal here.
    let expectedProb: Float
    /// Number of legal moves in the position.
    let legalCount: Int
    /// Shannon entropy of the legal-masked renormalized distribution,
    /// in nats. Compare to `uniformLegalEntropy` to see "how close to
    /// uniform is the network's read on this position."
    let legalEntropyNats: Float
    /// `ln(legalCount)` — the entropy a uniformly-flat policy would
    /// have over this position's legal set.
    let uniformLegalEntropy: Float
    /// Sum of raw-softmax probability assigned to illegal moves. Same
    /// metric as the `pIllM` field in `[STATS]` but computed on this
    /// single position.
    let illegalMass: Float
    /// Value head's W/D/L softmax, from a second forward pass via
    /// `ChessMPSNetwork.evaluateValueDistribution`. Cost ~1-2ms.
    let valueWDL: (win: Float, draw: Float, loss: Float)
    let verdict: ProbeVerdict
    /// Every legal move's raw policy logit (the scorer's input), kept so the
    /// logit margin (`PolicyMargin`) is computed from the logits themselves,
    /// never from the floored NLL or the top 5. Empty for a result no scorer
    /// produced (an `.error` result, or one a test builds by hand): its
    /// margin is then unavailable (NaN), the same as a puzzle with no legal
    /// answer.
    var legalMoveLogits: [PolicyMargin.LegalMoveLogit] = []
    /// The legal mass was at most 1e-12, so the legal probabilities above are
    /// the uniform fallback, not the network's (A7 counts such puzzles).
    var usedUniformLegalFallback = false

    /// The margin of this result's accepted legal moves over its strongest
    /// other legal move, frozen against `frozen` (`PolicyMargin`).
    func margin(frozen: PolicyMargin.FrozenReference) -> PolicyMargin.Result {
        let accepted = Set(probe.acceptable.map { PolicyEncoding.policyIndex($0, currentPlayer: probe.state.currentPlayer) })
        return PolicyMargin.compute(logits: legalMoveLogits, accepted: accepted, frozen: frozen)
    }

    struct TopMoveEntry: Sendable {
        let move: ChessMove
        let prob: Float
    }
}

/// The bookmove cross-entropy of one probe, in nats:
/// `−log(max(expectedProb, probabilityFloor))`. The one definition every
/// probe NLL uses — the live per-theme history, the snapshot comparison and
/// the `--probe-positions-out` per-position records — so a per-position
/// value averaged over a battery reproduces that battery's reported `nll`
/// exactly. The floor keeps an errored probe, or a bookmove the network
/// treats as illegal (`expectedProb = 0`), from contributing `+∞`; such a
/// probe contributes `−log(1e-8) ≈ 18.4` nats, a heavy but finite penalty.
enum ProbeBookmoveNLL {
    static let probabilityFloor: Float = 1e-8

    static func nats(expectedProb: Float) -> Double {
        -log(Double(max(expectedProb, probabilityFloor)))
    }
}

// MARK: - Tactical Probe — Analysis (pure, no SessionController)

/// Whether every value is finite: `allSatisfy { $0.isFinite }` in a `while`
/// loop over the buffer (the generic form was a third of a large-set fold in
/// an unoptimized build).
func allFinite(_ values: [Float]) -> Bool {
    values.withUnsafeBufferPointer { buffer in
        var i = 0
        while i < buffer.count {
            if !buffer[i].isFinite { return false }
            i += 1
        }
        return true
    }
}

/// Given the raw 4864 policy logits for `state`, softmax, mask to legal
/// moves, renormalize, and assemble a `ProbeResult`. Pure function —
/// no side effects, no logging.
///
/// `acceptableMoves` is the fixture's stated correct-answer set.
/// `wdl` is the value head's distribution from a separate forward pass.
///
/// Nil when any logit or W/D/L value is non-finite (±inf included: from
/// this graph an infinite logit is an overflow, not a certainty). The
/// uniform fallback below would otherwise turn a NaN softmax into a
/// plausible-looking result; callers record such a position as `.error`.
func buildProbeResult(
    probe: TacticalProbe,
    rawLogits: [Float],
    wdl: (win: Float, draw: Float, loss: Float)
) -> ProbeResult? {
    guard wdl.win.isFinite, wdl.draw.isFinite, wdl.loss.isFinite, allFinite(rawLogits) else { return nil }
    let rawPolicy = ChessRunner.softmax(rawLogits)
    let state = probe.state
    let legals = MoveGenerator.legalMoves(for: state)

    // Build legal-only (move, raw-prob) pairs by indexing the raw
    // policy at each legal move's policy index. `policyIndex` uses
    // the encoder frame (rotates board for black-to-move); the raw
    // policy was produced by the same encoder frame, so this is the
    // matching read.
    var legalEntries: [(move: ChessMove, raw: Float)] = []
    legalEntries.reserveCapacity(legals.count)
    var legalLogits: [PolicyMargin.LegalMoveLogit] = []
    legalLogits.reserveCapacity(legals.count)
    var legalSum: Float = 0
    for move in legals {
        let idx = PolicyEncoding.policyIndex(move, currentPlayer: state.currentPlayer)
        let p = rawPolicy[idx]
        legalEntries.append((move, p))
        legalLogits.append(PolicyMargin.LegalMoveLogit(move: move, policyIndex: idx, logit: rawLogits[idx]))
        legalSum += p
    }

    let illegalMass = max(0.0, 1.0 - legalSum)

    // Renormalize so legal probs sum to 1. Guard against the
    // pathological "all legal mass is zero" case — shouldn't happen
    // post-mask but cheap to defend.
    var normalized: [(move: ChessMove, prob: Float)] = legalEntries.map { ($0.move, 0) }
    if legalSum > 1e-12 {
        for i in normalized.indices {
            normalized[i].prob = legalEntries[i].raw / legalSum
        }
    } else if !legalEntries.isEmpty {
        // Fall back to uniform if the network put literally zero
        // mass on every legal move (extreme collapse case).
        let u = 1.0 / Float(legalEntries.count)
        for i in normalized.indices { normalized[i].prob = u }
    }

    // Sort descending by prob for ranking + top-5 extraction.
    normalized.sort { $0.prob > $1.prob }

    let top5 = normalized.prefix(5).map {
        ProbeResult.TopMoveEntry(move: $0.move, prob: $0.prob)
    }

    // Find the BEST (lowest 1-indexed) rank among acceptable moves
    // that are actually legal here. If none are legal, the fixture is
    // buggy — surface that via `expectedRank=nil` rather than crash.
    var bestRank: Int?
    var combinedProb: Float = 0
    for (i, entry) in normalized.enumerated() {
        if probe.acceptable.contains(entry.move) {
            combinedProb += entry.prob
            if bestRank == nil { bestRank = i + 1 }
        }
    }

    // Legal-masked entropy in nats. Empty-legal case shouldn't
    // happen (would mean stalemate/checkmate — the position itself
    // is terminal and shouldn't be a fixture), but guard anyway.
    var entropyNats: Float = 0
    for entry in normalized where entry.prob > 0 {
        entropyNats -= entry.prob * log(entry.prob)
    }
    let uniformEntropy = legals.isEmpty ? 0 : log(Float(legals.count))

    let verdict: ProbeVerdict
    if let r = bestRank {
        if r == 1 {
            verdict = combinedProb >= 0.5 ? .correctAndConfident : .correctButFlat
        } else if r <= 5 {
            verdict = .correctInTop5
        } else {
            verdict = .wrong
        }
    } else {
        verdict = .wrong
    }

    return ProbeResult(
        probe: probe,
        topMoves: top5,
        expectedRank: bestRank,
        expectedProb: combinedProb,
        legalCount: legals.count,
        legalEntropyNats: entropyNats,
        uniformLegalEntropy: uniformEntropy,
        illegalMass: illegalMass,
        valueWDL: wdl,
        verdict: verdict,
        legalMoveLogits: legalLogits,
        usedUniformLegalFallback: !(legalSum > 1e-12) && !legalEntries.isEmpty
    )
}

// MARK: - Tactical Probe — Runner (shared by one-shot + monitor)

/// Pure namespace for the per-probe runner. Wrapped in an enum (not
/// a free function) so the call site reads `TacticalProbeRunner.run(probe, against: net)`
/// — unambiguous from `SessionController.runTacticalProbe()`, the
/// no-arg instance method that drives the one-shot menu battery.
enum TacticalProbeRunner {

/// Run one probe through `net` and assemble its result. Two forward
/// passes per probe: one for the policy logits (the path
/// `MPSChessPlayer.chooseMove` uses) and one for the W/D/L value-head
/// distribution (the diagnostic-only path).
///
/// Pure async function — no actor isolation. The forward passes
/// serialize on `net`'s `executionQueue`, so concurrent invocations
/// from the one-shot menu path and the periodic monitor watcher
/// don't race. Errors are logged under `[TACTICAL]` and the function
/// returns a `.error`-verdict result so the caller's batch summary
/// stays well-formed.
static func run(_ probe: TacticalProbe, against net: ChessMPSNetwork) async -> ProbeResult {
    let boardTensor = BoardEncoder.encode(probe.state, encoding: net.inputEncoding)

    // Forward pass #1: raw policy logits. Box them into a Sendable
    // holder so the @Sendable consume closure can write into a value
    // we read after the await — same pattern as
    // `ChessRunner.evaluate(board:state:pieces:)`.
    let logitsBox = LogitsBox()
    do {
        try await net.evaluate(board: boardTensor) { logitsBuf, _ in
            logitsBox.set(Array(logitsBuf))
        }
    } catch {
        SessionLogger.shared.log("[TACTICAL] evaluate failed for '\(probe.name)': \(error)")
        return ProbeResult(
            probe: probe,
            topMoves: [],
            expectedRank: nil,
            expectedProb: 0,
            legalCount: 0,
            legalEntropyNats: 0,
            uniformLegalEntropy: 0,
            illegalMass: 0,
            valueWDL: (0, 0, 0),
            verdict: .error
        )
    }

    // Forward pass #2: value-head W/D/L distribution.
    let wdl: (win: Float, draw: Float, loss: Float)
    do {
        wdl = try await net.evaluateValueDistribution(board: boardTensor)
    } catch {
        SessionLogger.shared.log(
            "[TACTICAL] evaluateValueDistribution failed for '\(probe.name)': \(error) — continuing with W/D/L=0/0/0"
        )
        wdl = (0, 0, 0)
    }

    guard let result = buildProbeResult(probe: probe, rawLogits: logitsBox.take(), wdl: wdl) else {
        SessionLogger.shared.log("[TACTICAL] '\(probe.name)': non-finite policy logits or value outputs; recorded as an error")
        return errorResult(for: probe)
    }
    return result
}

/// Batched sibling of `run(_:against:)`. Evaluates an ENTIRE probe
/// battery through `net` in a SINGLE batched forward pass — one
/// `evaluateBatched(count:)` over all positions, instead of two
/// single-position forwards per probe — then folds each position's
/// logits + W/D/L into a `ProbeResult` via the same pure
/// `buildProbeResult` the serial path uses.
///
/// Numerically equivalent to calling `run` on each probe: inference-mode
/// batch-norm makes every position in a batch independent, so a batched
/// forward yields the same per-position logits as N serial forwards
/// (within float noise). For large sets this is the whole game — the
/// combined 200 + wide battery (~4,635 positions) is one forward pass
/// rather than ~9,270, and because the batch size is fixed tick to tick
/// the network's per-batch-size graph/buffers are compiled+allocated
/// once and reused (no per-tick reallocation).
///
/// `encodedInput` is the caller's pre-encoded board tensor —
/// `probes.count * BoardEncoder.tensorLength` floats, NCHW,
/// position-major, in the SAME order as `probes`. The probe boards are
/// static (only the weights change), so the caller encodes once and
/// reuses the buffer every tick; passing it in keeps this call
/// allocation-light.
///
/// On any failure (forward-pass error or a readback-size mismatch) the
/// whole battery returns `.error`-verdict results — same length and
/// order as `probes` — so the caller's aggregate stays well-formed.
/// Returns the per-position results plus a timing split so the caller
/// can log probe cost: `gpuMs` covers the batched forward + readback
/// copy (the `evaluateBatched` call), `postMs` covers the CPU fold
/// (softmax + legal-mask + `buildProbeResult`) over all positions, which
/// runs on `foldQueue`, never on the cooperative pool.
///
/// `nonFinitePositions` counts positions whose logits or W/D/L were
/// non-finite; each is an `.error` result (`buildProbeResult`), and the
/// count is logged once. Their `logitAbsMaxPerPos` entry ignores the
/// non-finite values.
static func runBatch(
    _ probes: [TacticalProbe],
    encodedInput: [Float],
    against net: ChessMPSNetwork
) async -> (results: [ProbeResult], gpuMs: Double, postMs: Double, logitAbsMaxPerPos: [Float], nonFinitePositions: Int) {
    guard !probes.isEmpty else { return ([], 0, 0, [], 0) }
    let policySize = ChessNetwork.policySize

    let readback = BatchReadbackBox()
    let gpuStart = DispatchTime.now().uptimeNanoseconds
    do {
        try await net.evaluateBatched(batchBoards: encodedInput, count: probes.count) { policy, _, wdlProbs in
            // Copy out of the executionQueue-owned buffers; the softmax +
            // legal-mask bookkeeping happens AFTER the await so the
            // network's work queue isn't held during CPU work.
            readback.policy = Array(policy)
            readback.wdl = Array(wdlProbs)
        }
    } catch {
        SessionLogger.shared.log(
            "[TACTICAL] evaluateBatched failed for \(probes.count)-probe battery: \(error)"
        )
        return (probes.map { Self.errorResult(for: $0) }, Self.msSince(gpuStart), 0, [], 0)
    }
    let gpuMs = Self.msSince(gpuStart)

    let policyFlat = readback.policy
    let wdlFlat = readback.wdl
    guard policyFlat.count == probes.count * policySize,
          wdlFlat.count == probes.count * 3 else {
        SessionLogger.shared.log(
            "[TACTICAL] evaluateBatched readback size mismatch:"
            + " policy=\(policyFlat.count) expected=\(probes.count * policySize)"
            + " wdl=\(wdlFlat.count) — battery errored"
        )
        return (probes.map { Self.errorResult(for: $0) }, gpuMs, 0, [], 0)
    }

    let folded = await withCheckedContinuation { continuation in
        Self.foldQueue.async {
            continuation.resume(returning: Self.foldBatch(probes, policyFlat: policyFlat, wdlFlat: wdlFlat))
        }
    }
    if folded.nonFinitePositions > 0 {
        SessionLogger.shared.log(
            "[TACTICAL] \(folded.nonFinitePositions) of \(probes.count) positions have non-finite policy logits or value outputs; recorded as errors"
        )
    }
    return (folded.results, gpuMs, folded.postMs, folded.logitAbsMaxPerPos, folded.nonFinitePositions)
}

/// The CPU fold of `runBatch` (softmax, legal mask, `buildProbeResult`
/// per position): long synchronous work, so it runs on this queue, never
/// on the cooperative pool (CLAUDE.md concurrency invariants). Concurrent:
/// the fold is pure, so a probe tick and a model save never wait on each
/// other here.
private static let foldQueue = DispatchQueue(label: "TacticalProbeRunner.fold", qos: .userInitiated, attributes: .concurrent)

/// Every probe's board, in `probes` order: `runBatch`'s `encodedInput`.
/// The one encoder for a battery (probe watcher, `--probe-model`, model
/// file evaluation). Synchronous CPU work: call it off the cooperative pool
/// where it is repeated.
static func encodedBoards(_ probes: [TacticalProbe], encoding: InputEncoding) -> [Float] {
    var input: [Float] = []
    input.reserveCapacity(probes.count * BoardEncoder.tensorLength(for: encoding))
    for probe in probes {
        input.append(contentsOf: BoardEncoder.encode(probe.state, encoding: encoding))
    }
    return input
}

private static func foldBatch(
    _ probes: [TacticalProbe],
    policyFlat: [Float],
    wdlFlat: [Float]
) -> (results: [ProbeResult], postMs: Double, logitAbsMaxPerPos: [Float], nonFinitePositions: Int) {
    dispatchPrecondition(condition: .onQueue(Self.foldQueue))
    let policySize = ChessNetwork.policySize
    let postStart = DispatchTime.now().uptimeNanoseconds
    var results: [ProbeResult] = []
    results.reserveCapacity(probes.count)
    // Per-position max |raw policy logit|, aligned 1:1 with `results`.
    // This is the probe-side analogue of the trainer's `pLogitAbsMax`
    // diagnostic (reductionMaximum of |logits| per position). The graph
    // emits raw logits — `policyFlat` is pre-softmax — so this is the
    // same quantity the trainer reduces, just measured on the probe set.
    // Callers aggregate (mean / peak) over whichever subset they report.
    // Each position folds on its own (`buildProbeResult` is pure), so the
    // positions are folded in parallel and collected in order: a large set
    // (90,378 positions) folded serially is minutes of CPU per checkpoint.
    let folded = OSAllocatedUnfairLock<[(result: ProbeResult?, absMax: Float)?]>(
        initialState: Array(repeating: nil, count: probes.count))
    DispatchQueue.concurrentPerform(iterations: probes.count) { j in
        let pLo = j * policySize
        let rawLogits = Array(policyFlat[pLo..<pLo + policySize])
        var posMax: Float = 0
        for v in rawLogits {
            let a = abs(v)
            if a > posMax { posMax = a }
        }
        let wLo = j * 3
        let wdl = (win: wdlFlat[wLo], draw: wdlFlat[wLo + 1], loss: wdlFlat[wLo + 2])
        let result = buildProbeResult(probe: probes[j], rawLogits: rawLogits, wdl: wdl)
        let absMax = posMax
        folded.withLock { $0[j] = (result, absMax) }
    }
    var logitAbsMaxPerPos: [Float] = []
    logitAbsMaxPerPos.reserveCapacity(probes.count)
    var nonFinitePositions = 0
    for (j, entry) in folded.withLock({ $0 }).enumerated() {
        guard let entry else { preconditionFailure("concurrentPerform folds every position") }
        logitAbsMaxPerPos.append(entry.absMax)
        if let result = entry.result {
            results.append(result)
        } else {
            nonFinitePositions += 1
            results.append(Self.errorResult(for: probes[j]))
        }
    }
    return (results, Self.msSince(postStart), logitAbsMaxPerPos, nonFinitePositions)
}

/// Monotonic elapsed milliseconds since a `DispatchTime` uptime mark.
static func msSince(_ startNs: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0
}

/// `.error`-verdict placeholder for a probe whose forward pass failed.
/// Factored so single-probe `run` and batched `runBatch` agree on the
/// shape of a failed result.
static func errorResult(for probe: TacticalProbe) -> ProbeResult {
    ProbeResult(
        probe: probe,
        topMoves: [],
        expectedRank: nil,
        expectedProb: 0,
        legalCount: 0,
        legalEntropyNats: 0,
        uniformLegalEntropy: 0,
        illegalMass: 0,
        valueWDL: (0, 0, 0),
        verdict: .error
    )
}

}   // end enum TacticalProbeRunner

/// Result holder for `TacticalProbeRunner.runBatch`'s batched readback —
/// the `@Sendable` consume closure writes the policy/value arrays, which
/// are read after the `await`. Same unchecked-Sendable pattern as
/// `LogitsBox`: written inside the closure, read after the barrier.
private final class BatchReadbackBox: @unchecked Sendable {
    var policy: [Float] = []
    var wdl: [Float] = []
}

// MARK: - Tactical Probe — SessionController extension

extension SessionController {

    /// Run the tactical-probe battery against the current champion
    /// network and log results under `[TACTICAL]`. Designed as a
    /// manual one-shot click, mirroring `runEngineDiagnostics()`:
    /// short, no UI side-effects, all output goes to the session log.
    ///
    /// Runs against `network` (the champion) — that's what plays the
    /// human and what the arena scores against. The trainer-side
    /// weights mutate constantly and would give a moving-target read.
    /// For a longitudinal version of this probe (firing automatically
    /// at every arena boundary), see the planned per-arena hook in
    /// `SessionController+Arena.swift` — not implemented yet.
    func runTacticalProbe() {
        SessionLogger.shared.log("[BUTTON] Tactical Probe")
        let net = network
        let modelLabel = network?.identifier?.description ?? "<no-id>"
        Task {
            await self.runTacticalProbeAsync(net: net, modelLabel: modelLabel)
        }
    }

    private func runTacticalProbeAsync(net: ChessMPSNetwork?, modelLabel: String) async {
        guard let net else {
            SessionLogger.shared.log("[TACTICAL] no champion network — build one first")
            return
        }

        let probes = TacticalProbeData.standardSet
        SessionLogger.shared.log(
            "[TACTICAL] === begin n=\(probes.count) net=champion model=\(modelLabel) ==="
        )

        var verdictCounts: [ProbeVerdict: Int] = [:]
        var collected: [ProbeResult] = []
        collected.reserveCapacity(probes.count)
        for (i, probe) in probes.enumerated() {
            let result = await TacticalProbeRunner.run(probe, against: net)
            verdictCounts[result.verdict, default: 0] += 1
            collected.append(result)
            logProbeResult(index: i + 1, total: probes.count, result: result)
        }

        // Mirror the periodic watcher's behavior: a manual run also
        // refreshes the always-on `tacticalProbeHistory` so the open
        // Tactical Probe Monitor window updates immediately rather
        // than waiting up to the watcher's interval for the next
        // scheduled tick.
        tacticalProbeHistory.record(collected)

        let summary = ProbeVerdict.allOrderedForReport
            .map { v in "\(v.rawValue)=\(verdictCounts[v] ?? 0)" }
            .joined(separator: " ")
        SessionLogger.shared.log("[TACTICAL] === summary: \(summary) ===")
    }

    /// Log one probe's result as a short multi-line block. Each line
    /// is prefixed `[TACTICAL]` so a grep pulls the whole battery.
    private func logProbeResult(index: Int, total: Int, result: ProbeResult) {
        let log = SessionLogger.shared
        let p = result.probe
        let pct = String(format: "%.3f", result.expectedProb)
        let rank = result.expectedRank.map(String.init) ?? "—"
        let ent = String(format: "%.2f", result.legalEntropyNats)
        let unif = String(format: "%.2f", result.uniformLegalEntropy)
        let illM = String(format: "%.3f", result.illegalMass)
        let w = String(format: "%.2f", result.valueWDL.win)
        let d = String(format: "%.2f", result.valueWDL.draw)
        let l = String(format: "%.2f", result.valueWDL.loss)

        log.log(
            "[TACTICAL] [\(index)/\(total)] \(p.category.rawValue) \"\(p.name)\" -> \(result.verdict.rawValue)"
        )
        log.log(
            "[TACTICAL]      legals=\(result.legalCount) illegalMass=\(illM) "
            + "entropy=\(ent)/\(unif) nats W/D/L=\(w)/\(d)/\(l)"
        )
        let expectedMoveSummary: String
        if let firstAcceptable = p.acceptable.sorted(by: { $0.notation < $1.notation }).first {
            expectedMoveSummary = firstAcceptable.notation
                + (p.acceptable.count > 1 ? " (+\(p.acceptable.count - 1) more)" : "")
        } else {
            expectedMoveSummary = "—"
        }
        log.log(
            "[TACTICAL]      expect=\(expectedMoveSummary) rank=\(rank) prob=\(pct)"
        )
        if !result.topMoves.isEmpty {
            let top = result.topMoves.map { entry in
                "\(entry.move.notation)=\(String(format: "%.3f", entry.prob))"
            }.joined(separator: " ")
            log.log("[TACTICAL]      top: \(top)")
        }
    }
}

// MARK: - Sendable box for cross-await logit handoff

/// Tiny `OSAllocatedUnfairLock`-free holder for the `[Float]` logits
/// captured inside the `@Sendable` consume closure of
/// `ChessMPSNetwork.evaluate`. The closure runs synchronously on the
/// network's execution queue and the `await` doesn't return until the
/// closure has completed and the continuation has resumed, so a single
/// reader after the await sees the write — but the strict-concurrency
/// checker still needs a `Sendable` channel for the captured-var
/// assignment. `final class` + `nonisolated(unsafe)` is the smallest
/// such channel here. Same pattern as `ChessRunner.evaluate`'s
/// `nonisolated(unsafe) var logits`.
private final class LogitsBox: @unchecked Sendable {
    nonisolated(unsafe) private var value: [Float] = []
    func set(_ v: [Float]) { value = v }
    func take() -> [Float] { value }
}

// MARK: - Verdict ordering for report

extension ProbeVerdict {
    /// Stable order for the per-battery summary line so the verdict
    /// histogram reads "best → worst" left to right. Internal so the
    /// Lichess probe runner can produce the same-shape summary.
    static let allOrderedForReport: [ProbeVerdict] = [
        .correctAndConfident,
        .correctButFlat,
        .correctInTop5,
        .wrong,
        .error
    ]
}
