import SwiftUI

/// Any / all of the filter's themes.
struct AblationFilterMatchView: View {
    @Bindable var filter: AblationPuzzleFilterModel

    var body: some View {
        Picker("Match", selection: $filter.filter.match) {
            ForEach(AblationPuzzleFilter.Match.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        .frame(width: 110)
        .labelsHidden()
        .help("A puzzle with any of the themes, or with all of them")
    }
}
