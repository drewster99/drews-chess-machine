import SwiftUI

/// A card's title and every field, top to bottom: what the sheet scrolls and
/// what PNG export renders.
struct AblationCardSectionsView: View {
    let title: String
    let sections: [AblationCardSection]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(AblationBrowserStyle.title)
            ForEach(sections, id: \.id) { section in
                AblationCardSectionView(section: section)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
