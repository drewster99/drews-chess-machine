import Foundation

// MARK: - Chess Runner

/// UI-facing wrapper around ChessMPSNetwork. Adds timing and move extraction
/// for the forward pass demo in ContentView.
///
/// Marked @unchecked Sendable — access serialized via disabled UI buttons.
final class ChessRunner: @unchecked Sendable {
    private let network: ChessMPSNetwork

    /// Input encoding the wrapped network expects — every board encoded
    /// for `evaluate` must use this (per architecture).
    var inputEncoding: InputEncoding { network.inputEncoding }

    init(network: ChessMPSNetwork) {
        self.network = network
    }

    /// Run the forward pass on a board position.
    ///
    /// The network emits raw policy logits (no softmax in the graph). For
    /// the UI demo we softmax over all `policySize` slots once here
    /// so the displayed percentages are real probabilities. Self-play does
    /// not go through this path; it consumes the logits directly via
    /// MPSChessPlayer.
    ///
    /// `pieces` is the unflipped display board used to look up ghost-piece
    /// icons for each arrow. `state` is the source GameState the board was
    /// encoded from; `PolicyEncoding.geometricDecode` interprets the
    /// (channel, row, col) cells back into absolute coordinates, and a
    /// separately-computed `legalSet` filters to the legal subset (so
    /// absurd top-K cells like "knight jump from a square with no piece"
    /// don't appear as ghost arrows).
    func evaluate(
        board: [Float],
        state: GameState,
        pieces: [Piece?]
    ) async throws -> InferenceResult {
        let start = CFAbsoluteTimeGetCurrent()
        // `nonisolated(unsafe)` is required because `consume` is
        // `@Sendable` so a `var` mutated from inside the closure must
        // be opted out of the strict-concurrency capture check. Safe
        // here because the await suspends the calling task for the
        // entire closure window — the closure runs on
        // `ChessNetwork.executionQueue`, writes the captured `vars`,
        // and Swift's continuation resume publishes those writes to
        // the post-await reads.
        nonisolated(unsafe) var logits: [Float] = []
        nonisolated(unsafe) var value: Float = 0
        try await network.evaluate(board: board) { logitsBuf, v in
            logits = Array(logitsBuf)
            value = v
        }
        let inferenceTimeMs = (CFAbsoluteTimeGetCurrent() - start) * 1000
        return Self.makeInferenceResult(
            logits: logits,
            value: value,
            state: state,
            pieces: pieces,
            inferenceTimeMs: inferenceTimeMs
        )
    }

    /// Forward-only pass returning the value head's W/D/L softmax
    /// `(p_win, p_draw, p_loss)` for a single position — passthrough to
    /// `ChessMPSNetwork.evaluateValueDistribution(board:)`. For the
    /// diagnostic panels (candidate-test probe / Run Forward Pass) that
    /// want to show the full distribution alongside the derived scalar
    /// `evaluate(...)` already returns; runs the trunk a second time, so
    /// keep it off any per-move hot path.
    func evaluateValueDistribution(board: [Float]) async throws -> (win: Float, draw: Float, loss: Float) {
        try await network.evaluateValueDistribution(board: board)
    }

    /// Package raw logits + value from any forward pass into the
    /// `InferenceResult` the UI consumes: softmaxes the logits, extracts
    /// the top-4 LEGAL move visualizations, and records the inference
    /// wall time. Shared between the inference-network path
    /// (`evaluate(board:state:pieces:)`, which uses the frozen-BN inference
    /// network) and the Candidate test probe path in ContentView, which
    /// runs forward directly on the trainer's internal training-mode
    /// network so the user sees the candidate-in-training's opinion
    /// without any weight copy.
    static func makeInferenceResult(
        logits: [Float],
        value: Float,
        state: GameState,
        pieces: [Piece?],
        inferenceTimeMs: Double
    ) -> InferenceResult {
        let policy = softmax(logits)
        return InferenceResult(
            topMoves: extractTopMoves(from: policy, state: state, pieces: pieces, count: 4),
            logits: logits,
            policy: policy,
            value: value,
            inferenceTimeMs: inferenceTimeMs
        )
    }

    /// Numerically stable softmax over the full vector.
    ///
    /// Written over buffer pointers: the probes fold every position of a
    /// large set through it (90,378 × 4,864 values per checkpoint), and the
    /// generic `map` / `reduce` it replaced dominated that in an unoptimized
    /// build. The arithmetic is the same and in the same order (each value's
    /// `expf`, then one left-to-right sum from 0, then each value divided), so
    /// the results are bit for bit the earlier ones. The maximum is found the
    /// way `Sequence.max()` finds it (the first element, replaced by each
    /// later one it is less than), in a `while` loop: the generic `max()` was
    /// the largest single cost of a fold in an unoptimized build.
    static func softmax(_ logits: [Float]) -> [Float] {
        guard !logits.isEmpty else { return logits }
        let maxLogit = logits.withUnsafeBufferPointer { source in
            var largest = source[0]
            var i = 1
            while i < source.count {
                if largest < source[i] { largest = source[i] }
                i += 1
            }
            return largest
        }
        var out = [Float](repeating: 0, count: logits.count)
        // `while` loops, not `for i in 0..<n`: in an unoptimized build a range
        // loop steps a generic iterator whose metadata lookups contend across
        // the fold's threads.
        logits.withUnsafeBufferPointer { source in
            out.withUnsafeMutableBufferPointer { target in
                let count = source.count
                var i = 0
                while i < count {
                    target[i] = expf(source[i] - maxLogit)
                    i += 1
                }
                var sum: Float = 0
                i = 0
                while i < count {
                    sum += target[i]
                    i += 1
                }
                if sum > 0 {
                    i = 0
                    while i < count {
                        target[i] /= sum
                        i += 1
                    }
                }
            }
        }
        return out
    }

    // MARK: - Move Extraction

    /// Extract the top-K policy cells by raw probability — INCLUDING
    /// illegal candidates. This is the diagnostic for "is the network
    /// learning what's a valid move?" — illegal-but-geometrically-
    /// valid candidates surfacing in the top-K signal that the policy
    /// hasn't yet learned to suppress them.
    ///
    /// Iterates the full `policy` vector rather than the legal-move
    /// subset so cells the network favors but that aren't legal here
    /// still appear (with `isLegal: false` on the resulting
    /// `MoveVisualization`). Off-board geometry → cell skipped.
    /// Geometric-decode result legality is checked once via
    /// `MoveGenerator.legalMoves(for: state)`.
    ///
    /// Cost: O(policySize) for the sort, O(legalMoves) once for the
    /// legality lookup set. Trivial for a 4864-cell policy.
    static func extractTopMoves(
        from policy: [Float],
        state: GameState,
        pieces: [Piece?],
        count: Int
    ) -> [MoveVisualization] {
        // Pre-compute a hashable set of legal moves so per-cell
        // legality lookup is O(1) instead of O(legalMoves).
        let legalSet = Set(MoveGenerator.legalMoves(for: state))

        // Sort ALL policy cells by probability descending. The prior
        // implementation took only `count * 4` as headroom under the
        // assumption that few top cells would decode to off-board
        // geometry. That breaks for catastrophically collapsed
        // policies where a single off-board cell holds ~100% of the
        // probability mass (observed with policy collapse) — in that
        // case the result list came back empty or near-empty because
        // the top N cells were all off-board and we ran out of
        // headroom. Sorting the full `policySize`-cell vector costs nothing
        // (policy-size array, one pass) and guarantees we'll always
        // find `count` on-board cells if they exist in the
        // distribution at all.
        let topByProb = policy.indices
            .map { (index: $0, prob: policy[$0]) }
            .sorted { $0.prob > $1.prob }

        var results: [MoveVisualization] = []
        results.reserveCapacity(count)
        for entry in topByProb {
            if results.count >= count { break }
            let chan = entry.index / 64
            let row = (entry.index % 64) / 8
            let col = entry.index % 8
            guard let candidate = PolicyEncoding.geometricDecode(
                channel: chan, row: row, col: col,
                currentPlayer: state.currentPlayer
            ) else { continue }  // off-board — skip
            let isLegal = legalSet.contains(candidate)
            let piece = pieces[candidate.fromRow * 8 + candidate.fromCol]
            results.append(MoveVisualization(
                fromRow: candidate.fromRow,
                fromCol: candidate.fromCol,
                toRow: candidate.toRow,
                toCol: candidate.toCol,
                probability: entry.prob,
                piece: piece?.assetName,
                isLegal: isLegal,
                promotion: candidate.promotion
            ))
        }
        return results
    }

    // MARK: - Result Type

    struct InferenceResult: Sendable {
        let topMoves: [MoveVisualization]
        /// Pre-softmax raw policy logits (length `policySize`).
        /// Surfaced alongside `policy` so consumers that want the
        /// unnormalized per-channel landscape — like the policy-
        /// channels panel's per-channel min-max heatmap — don't
        /// have to log-transform `policy` back into logit-space.
        let logits: [Float]
        /// Softmax-over-all-`policySize`-cells of `logits`. The
        /// top-K display, per-cell percentage readouts, and "Top
        /// 100 sum" stat all consume this; the policy-channels
        /// panel sums it per channel for the per-tile `mass %`.
        let policy: [Float]
        let value: Float
        let inferenceTimeMs: Double
    }
}
