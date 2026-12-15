import SwiftUI

/// A5's feature card for the selected channel: one of its top-activating
/// boards beside its matched quiet board (below the channel's median at the
/// same square, nearest 3×3 neighbourhood, another game), the square marked
/// on both, with the channel's ablation themes. The stepper walks the
/// channel's top boards.
struct AblationFeatureCardView: View {
    @Bindable var statistics: AblationUnitStatisticsModel
    let pass: AblationRun.Pass?

    var body: some View {
        let cards: [ActivationQuietMatches.Card] = statistics.cards
        let card: ActivationQuietMatches.Card? = Self.card(cards, at: statistics.cardIndex)
        let last: Int = max(0, cards.count - 1)
        VStack(alignment: .leading, spacing: 6) {
            Text("Feature card").font(AblationBrowserStyle.sectionTitle)
            Stepper(Self.stepperLabel(index: statistics.cardIndex, count: cards.count), value: $statistics.cardIndex, in: 0...last)
                .disabled(cards.count < 2)
            HStack(alignment: .top, spacing: 12) {
                AblationFeatureCardBoardView(title: "Top", board: card?.top, note: nil)
                AblationFeatureCardBoardView(title: "Quiet match", board: card?.match, note: card.map(Self.matchNote))
            }
            Text(Self.caption(statistics: statistics, pass: pass)).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }

    static func card(_ cards: [ActivationQuietMatches.Card], at index: Int) -> ActivationQuietMatches.Card? {
        cards.indices.contains(index) ? cards[index] : nil
    }

    static func stepperLabel(index: Int, count: Int) -> String {
        "Top board \(count == 0 ? 0 : index + 1) of \(count)"
    }

    static func matchNote(_ card: ActivationQuietMatches.Card) -> String {
        guard let distance = card.hammingDistance else { return "no board below the median in another game" }
        return distance == 0 ? "same 3×3 neighbourhood" : "\(distance) of 9 neighbourhood squares differ"
    }

    @MainActor
    static func caption(statistics: AblationUnitStatisticsModel, pass: AblationRun.Pass?) -> String {
        let themes = pass.map { $0.specialists.isEmpty ? "none flagged"
            : $0.specialists.map { AblationBrowserModel.groupLabel(kind: $0.kind, key: $0.key) }.joined(separator: ", ") } ?? "—"
        switch statistics.quiet {
        case .loading: return "Reading…"
        case .absent(let text), .failed(let text): return text
        case .loaded: return statistics.cards.isEmpty ? "No cards for this unit (a channel of a site with quiet matches)."
            : "Ablation themes: \(themes)"
        }
    }
}
