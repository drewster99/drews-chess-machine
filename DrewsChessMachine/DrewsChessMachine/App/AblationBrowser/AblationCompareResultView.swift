import SwiftUI

/// A comparison's numbers: puzzles where A costs more and where B does,
/// the mean solve and NLL differences with the Wilcoxon p, and the largest
/// differences.
struct AblationCompareResultView: View {
    let result: AblationCompare.Result?
    let puzzles: [AblationRunFolder.IndexedPuzzle]?
    let exportName: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(result.map { "A = \($0.a), B = \($0.b)" } ?? "No comparison yet").font(AblationBrowserStyle.sectionTitle)
                Spacer()
                Button("Export CSV") {
                    guard let result else { return }
                    AblationExport.saveCSV(AblationThemeTables.compareTable(result, puzzles: puzzles), suggestedName: exportName)
                }
                .disabled(result == nil)
            }
            Text(result.map(Self.summary) ?? "").font(AblationBrowserStyle.numbers).textSelection(.enabled)
            ForEach(result?.largest ?? [], id: \.puzzle) { difference in
                Text(Self.line(difference, puzzles: puzzles)).font(AblationBrowserStyle.numbers)
            }
        }
    }

    static func summary(_ result: AblationCompare.Result) -> String {
        "\(result.puzzles) puzzles · A costs more on \(result.aWorse), B on \(result.bWorse)\n"
            + "mean solve difference \(AblationBrowserFormat.points(result.meanSolveDifference)) pts · "
            + String(format: "mean NLL difference %+.4f", result.meanNLLDifference)
            + " · Wilcoxon p \(AblationBrowserFormat.p(result.nllWilcoxonP))"
    }

    static func line(_ difference: AblationCompare.PuzzleDifference, puzzles: [AblationRunFolder.IndexedPuzzle]?) -> String {
        let id = puzzles.flatMap { $0.indices.contains(difference.puzzle) ? $0[difference.puzzle].id : nil } ?? "#\(difference.puzzle)"
        return "\(id)  solve \(AblationBrowserFormat.signed(difference.solveDifference))  " + String(format: "NLL %+.3f", difference.nllDifference)
    }
}
