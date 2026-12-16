import Foundation

/// A7, policy vs value (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`
/// A7, phase 9): the pure parts `HeadAgreementCLI` and the tests share.
///
/// **Children.** For a missed puzzle, the position after the right move (the
/// accepted legal move production rates highest) and after the move played
/// instead (production's top move). F2 holds only the parent's value, so the
/// children are scored in their own pass.
/// - A child with no legal move is terminal and scored by the rule:
///   checkmate is a win for the mover, stalemate a draw. Otherwise mate
///   puzzles would make "value prefers the right move" automatic; terminal
///   children are counted apart.
/// - A non-terminal child is valued by the network from its own side to move,
///   the opponent's, so the mover's W/D/L is the child's with win and loss
///   swapped (`moverView`).
///
/// **Move type** of the right move, one of four, first that applies:
/// sacrifice (the mover's material is lower after the move and the
/// opponent's best single capture in reply than before it: the 1-ply count),
/// capture, check, quiet.
enum HeadAgreement {
    enum MoveType: String, CaseIterable, Sendable {
        case sacrifice
        case capture
        case check
        case quiet
    }

    enum Terminal: String, Sendable {
        case checkmate
        case stalemate
    }

    /// Which value head reading a pair gave.
    enum Preference: String, CaseIterable, Sendable {
        case right
        case played
        case tie
    }

    /// The material value captured by `move` in `state` (en passant: a pawn),
    /// plus a promotion's gain over the pawn.
    static func materialGain(of move: ChessMove, in state: GameState) -> Int {
        var gain = 0
        if let captured = state.board[move.toRow * 8 + move.toCol] {
            gain += captured.type.materialValue
        } else if let piece = state.board[move.fromRow * 8 + move.fromCol], piece.type == .pawn, move.fromCol != move.toCol {
            gain += PieceType.pawn.materialValue
        }
        if let promotion = move.promotion { gain += promotion.materialValue - PieceType.pawn.materialValue }
        return gain
    }

    /// The first type that applies: sacrifice (this module's own 1-ply
    /// material count), else capture or check as F1's move types
    /// (`BoardConceptLabels.moveTypes`, the one definition) say, else quiet.
    static func moveType(_ move: ChessMove, in state: GameState) throws -> MoveType {
        let child = MoveGenerator.applyMove(move, to: state)
        // The opponent's best single capture (with any promotion it makes);
        // a non-capturing reply, a quiet promotion included, takes nothing.
        let reply = MoveGenerator.legalMoves(for: child).filter { BoardConceptLabels.isCapture($0, in: child) }
            .map { materialGain(of: $0, in: child) }.max() ?? 0
        if materialGain(of: move, in: state) - reply < 0 { return .sacrifice }
        let types = try BoardConceptLabels.moveTypes(move, in: state, legalMoves: MoveGenerator.legalMoves(for: state))
        if types.contains(.capture) { return .capture }
        if types.contains(.check) { return .check }
        return .quiet
    }

    /// The terminal kind of `child`, nil when it has a legal move.
    static func terminal(_ child: GameState) -> Terminal? {
        guard MoveGenerator.legalMoves(for: child).isEmpty else { return nil }
        return MoveGenerator.isInCheck(child, color: child.currentPlayer) ? .checkmate : .stalemate
    }

    /// The mover's W/D/L for a child valued from the child's side to move
    /// (the opponent): win and loss swapped.
    static func moverView(_ child: WDLProbabilities) -> WDLProbabilities {
        WDLProbabilities(win: child.loss, draw: child.draw, loss: child.win)
    }

    /// The rule's W/D/L for the mover of a terminal child.
    static func ruleValue(_ terminal: Terminal) -> WDLProbabilities {
        switch terminal {
        case .checkmate: return WDLProbabilities(win: 1, draw: 0, loss: 0)
        case .stalemate: return WDLProbabilities(win: 0, draw: 1, loss: 0)
        }
    }

    /// The expected score p_win − p_loss.
    static func scalar(_ value: WDLProbabilities) -> Double { value.win - value.loss }

    static func preference(right: WDLProbabilities, played: WDLProbabilities) -> Preference {
        let a = scalar(right)
        let b = scalar(played)
        return a > b ? .right : (a < b ? .played : .tie)
    }

    /// Which children of a pair are terminal: the key that keeps rule-scored
    /// pairs apart.
    static func terminalKey(right: Terminal?, played: Terminal?) -> String {
        switch (right != nil, played != nil) {
        case (false, false): return "both_network"
        case (true, false): return "right_terminal"
        case (false, true): return "played_terminal"
        case (true, true): return "both_terminal"
        }
    }

    /// The fewest pairs a cell's rates and means are shown for (ST4,
    /// `AblationSummary.minimumCellPuzzles`).
    static let minimumPairs = AblationSummary.minimumCellPuzzles

    /// What the tables need of one miss's pair.
    struct PairFacts: Sendable {
        let right: Terminal?
        let played: Terminal?
        let rightType: MoveType
        let playedType: MoveType
        let category: String
        let themes: [String]
        /// The mover's W/D/L after each move, and the parent's.
        let rightValue: WDLProbabilities
        let playedValue: WDLProbabilities
        let parent: WDLProbabilities
    }

    /// Every table, keyed table → row → cell: overall, by which children are
    /// terminal, by the right and the played move's type, the network-valued
    /// pairs by the right move's type, by category and by theme tag.
    static func tables(_ facts: [PairFacts]) -> [String: [String: Cell]] {
        var tables: [String: [String: Cell]] = [:]
        for fact in facts {
            func add(_ table: String, _ key: String) {
                tables[table, default: [:]][key, default: Cell()]
                    .add(right: fact.rightValue, played: fact.playedValue, parent: fact.parent)
            }
            let terminal = terminalKey(right: fact.right, played: fact.played)
            add("overall", "all")
            add("by_terminal", terminal)
            add("by_right_move_type", fact.rightType.rawValue)
            add("by_played_move_type", fact.playedType.rawValue)
            add("by_category", fact.category)
            if fact.right == nil && fact.played == nil { add("both_network_by_right_move_type", fact.rightType.rawValue) }
            for tag in Set(fact.themes) { add("by_theme", tag) }
        }
        return tables
    }

    /// Counts of one table cell.
    struct Cell: Equatable, Sendable {
        private(set) var pairs = 0
        private(set) var preferences: [Preference: Int] = [:]
        private(set) var rightScalarSum = 0.0
        private(set) var playedScalarSum = 0.0
        private(set) var parentScalarSum = 0.0

        mutating func add(right: WDLProbabilities, played: WDLProbabilities, parent: WDLProbabilities) {
            pairs += 1
            preferences[preference(right: right, played: played), default: 0] += 1
            rightScalarSum += scalar(right)
            playedScalarSum += scalar(played)
            parentScalarSum += scalar(parent)
        }

        /// Counts always; rates and means only from `minimumPairs` pairs (ST4).
        var jsonObject: [String: Any] {
            var object: [String: Any] = ["pairs": pairs]
            for p in Preference.allCases { object["value_prefers_\(p.rawValue)"] = preferences[p] ?? 0 }
            guard pairs >= HeadAgreement.minimumPairs else { return object }
            let n = Double(pairs)
            object["mean_value_right"] = rightScalarSum / n
            object["mean_value_played"] = playedScalarSum / n
            object["mean_value_parent"] = parentScalarSum / n
            object["share_value_prefers_right"] = Double(preferences[.right] ?? 0) / n
            return object
        }
    }
}
