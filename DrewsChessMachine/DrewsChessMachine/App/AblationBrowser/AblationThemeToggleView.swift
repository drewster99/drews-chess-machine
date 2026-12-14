import SwiftUI

/// One theme in the filter's menu: adds or removes it (checked when in the
/// filter).
struct AblationThemeToggleView: View {
    let theme: AblationTheme
    let filter: AblationPuzzleFilterModel

    var body: some View {
        Button((filter.filter.themes.contains(theme) ? "✓ " : "") + theme.label) {
            filter.toggle(theme)
        }
    }
}
