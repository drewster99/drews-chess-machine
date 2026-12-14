import SwiftUI

/// One section of the theme menu.
struct AblationThemeMenuSectionView: View {
    let section: AblationThemeMenuSection
    let filter: AblationPuzzleFilterModel

    var body: some View {
        Section(section.title) {
            ForEach(section.themes, id: \.self) { AblationThemeToggleView(theme: $0, filter: filter) }
        }
    }
}
