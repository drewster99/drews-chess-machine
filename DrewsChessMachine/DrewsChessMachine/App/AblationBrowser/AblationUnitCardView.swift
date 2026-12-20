import SwiftUI

/// The unit card (A11) of a pass: built from the browser's own unit models
/// (statistics, feature cards, similarity, propagation — the detail view's)
/// and the card sources, every field a value or "not available: <reason>";
/// then its site's fields (lens at its block, representation similarity).
struct AblationUnitCardView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let passID: String

    var body: some View {
        let card = Self.card(model: model, run: run, passID: passID)
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                AblationCardExportButtonsView(content: card.exportContent, fileStem: "\(passID)-unit-card")
                AblationCardSectionsView(title: card.title, sections: card.sections)
                AblationCardSectionsView(title: card.siteTitle, sections: card.siteSections)
            }
            .padding(14)
        }
    }

    /// The card of `passID` from the browser's models as they stand.
    @MainActor
    static func card(model: AblationBrowserModel, run: AblationRun, passID: String) -> AblationUnitCard {
        guard let pass = run.passes.first(where: { $0.id == passID }) else { return AblationUnitCard.missing(passID: passID) }
        // The unit models hold the selected pass's site; another pass's card
        // waits for its selection rather than show the wrong site's numbers.
        guard model.selectedPassID == passID else {
            return AblationUnitCard.awaitingSelection(run: run, pass: pass, sources: model.cards.loadedSources)
        }
        return selectedCard(model: model, run: run, pass: pass, sources: model.cards.loadedSources)
    }

    /// The card of the selected pass, from the unit models' current state.
    @MainActor
    static func selectedCard(model: AblationBrowserModel, run: AblationRun, pass: AblationRun.Pass,
                             sources: AblationCardSources?) -> AblationUnitCard {
        let statistics = model.unitStatistics
        let similarity = similarityInput(model.similarity, method: pass.method)
        return AblationUnitCard.make(run: run, pass: pass, statistics: statistics.statistics, quiet: statistics.quiet,
                                     similarity: similarity, propagation: model.propagation.state, sources: sources)
    }

    /// The similarity model's file for `method`, or loading while it reads
    /// (or reads another method's).
    @MainActor
    static func similarityInput(_ similarity: AblationSimilarityModel, method: String) -> AblationUnitCard.SimilarityInput {
        guard similarity.method == method else { return .loading }
        switch similarity.state {
        case .empty, .loading: return .loading
        case .loaded(let file): return .loaded(file, residualized: similarity.residualized)
        case .failed(let reason): return .failed(reason)
        }
    }
}
