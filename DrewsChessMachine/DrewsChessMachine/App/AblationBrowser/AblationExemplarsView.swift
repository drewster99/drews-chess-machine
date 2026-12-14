import SwiftUI

/// The selected pass's exemplars: the puzzles it costs most and gains most;
/// a row shows the puzzle on the board. Exports as CSV.
struct AblationExemplarsView: View {
    let model: AblationBrowserModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Puzzles it costs most").font(AblationBrowserStyle.sectionTitle)
                Spacer()
                Button("Export CSV") { export() }
                    .disabled(model.exemplars == nil)
            }
            ForEach(model.exemplars?.costed ?? [], id: \.puzzleIndex) { AblationExemplarRowView(exemplar: $0, model: model) }
            Text("Puzzles it gains most").font(AblationBrowserStyle.sectionTitle).padding(.top, 6)
            ForEach(model.exemplars?.gained ?? [], id: \.puzzleIndex) { AblationExemplarRowView(exemplar: $0, model: model) }
            Text(model.exemplars == nil ? "No exemplars recorded for this pass." : "")
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }

    private func export() {
        guard let lists = model.exemplars, let pass = model.selectedPassID else { return }
        AblationExport.saveCSV(AblationThemeTables.exemplarsTable(lists), suggestedName: "\(pass)-exemplars.csv")
    }
}
