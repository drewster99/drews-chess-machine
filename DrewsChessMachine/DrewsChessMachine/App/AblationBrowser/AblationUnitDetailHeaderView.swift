import SwiftUI

/// The selected pass's name (its glossary entry as the tooltip) and its unit
/// card (A11).
struct AblationUnitDetailHeaderView: View {
    let pass: AblationRun.Pass?
    let model: AblationBrowserModel

    var body: some View {
        HStack {
            Text(Self.title(pass))
                .font(AblationBrowserStyle.sectionTitle)
                .help(Self.help(pass, glossary: model.glossary))
            Button("Unit card") { open() }
                .disabled(pass == nil)
        }
    }

    private func open() {
        guard let pass else { return }
        model.openUnitCard(passID: pass.id)
    }

    static func title(_ pass: AblationRun.Pass?) -> String {
        guard let pass else { return "Select a unit in the map or a list" }
        return "\(pass.unit) · \(pass.method)"
    }

    static func help(_ pass: AblationRun.Pass?, glossary: AblationRunGlossary?) -> String {
        guard let pass else { return "" }
        guard let glossary else { return "Reading the glossary…" }
        return glossary.help(forUnit: pass.unit, site: pass.site, index: pass.index, spatial: pass.spatial)
    }
}
