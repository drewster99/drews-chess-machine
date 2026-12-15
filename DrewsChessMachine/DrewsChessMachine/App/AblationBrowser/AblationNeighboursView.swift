import SwiftUI

/// R2 for the selected unit: its nearest neighbours by Spearman r (raw or
/// residualized on the run's first principal component) with each one's
/// percentile in the random-pair baseline and the cheap tag-profile
/// correlation beside it, then the same channel across its residual
/// coordinate group. A neighbour's name selects its pass.
struct AblationNeighboursView: View {
    @Bindable var similarity: AblationSimilarityModel
    let model: AblationBrowserModel
    let run: AblationRun
    let pass: AblationRun.Pass?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            AblationNeighboursHeaderView(similarity: similarity)
            ForEach(similarity.neighbours, id: \.id) { row in
                AblationNeighbourRowView(row: row, model: model, method: pass?.method)
            }
            Text(similarity.sameChannel.isEmpty ? "" : "Same channel across blocks").font(AblationBrowserStyle.caption)
            ForEach(similarity.sameChannel, id: \.id) { row in
                AblationNeighbourRowView(row: row, model: model, method: pass?.method)
            }
        }
        .task(id: pass?.method) { if let method = pass?.method { similarity.load(method: method) } }
        .task(id: "\(pass?.id ?? "")|\(similarity.residualized)|\(similarity.file != nil)") {
            similarity.select(unit: pass?.unit, run: run)
        }
    }
}
