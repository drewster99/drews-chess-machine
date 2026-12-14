import SwiftUI

/// The filter's themes: a menu of the run's categories and tags by group,
/// each a toggle (checked when in the filter).
struct AblationThemeMenuView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        let chosen: Int = model.filter.filter.themes.count
        let categories: [AblationTheme] = run.themes.filter { $0.kind == AblationSummary.Kind.category }
        let tagColumns: [AblationThemeMenuSection] = AblationThemeMenuSection.tagSections(run.themes)
        Menu(chosen == 0 ? "Themes" : "Themes (\(chosen))") {
            AblationThemeMenuSectionView(section: AblationThemeMenuSection(title: "Categories", themes: categories), filter: model.filter)
            ForEach(tagColumns, id: \.title) { AblationThemeMenuSectionView(section: $0, filter: model.filter) }
        }
        .frame(width: 140)
    }
}

/// One titled group of the theme menu.
struct AblationThemeMenuSection {
    let title: String
    let themes: [AblationTheme]

    /// The tags of `themes`, by grid group.
    static func tagSections(_ themes: [AblationTheme]) -> [AblationThemeMenuSection] {
        AblationThemeGroup.columns(themes.filter { $0.kind == AblationSummary.Kind.tag })
            .map { AblationThemeMenuSection(title: $0.group.title, themes: $0.themes) }
    }
}
