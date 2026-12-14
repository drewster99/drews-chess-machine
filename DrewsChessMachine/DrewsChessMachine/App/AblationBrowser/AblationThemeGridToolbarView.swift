import SwiftUI

/// The theme grids' site choice and exports.
struct AblationThemeGridToolbarView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        HStack {
            Menu(Self.sitesTitle(model.gridSites)) {
                ForEach(run.manifest.sites, id: \.id) { site in
                    Button((model.gridSites.contains(site.id) ? "✓ " : "") + site.id) { toggle(site.id) }
                }
            }
            .frame(width: 320)
            Spacer()
            Button("Export PNG") { exportPNG() }
            Button("Export CSV") { exportCSV() }
                .disabled(model.themeGrid == nil)
        }
    }

    static func sitesTitle(_ sites: [String]) -> String {
        "Sites: " + (sites.isEmpty ? "none" : sites.joined(separator: ", "))
    }

    /// Adds or removes a site, keeping the run's site order.
    private func toggle(_ site: String) {
        var chosen = Set(model.gridSites)
        if chosen.contains(site) { chosen.remove(site) } else { chosen.insert(site) }
        model.gridSites = run.manifest.sites.map(\.id).filter { chosen.contains($0) }
    }

    private func exportPNG() {
        AblationExport.savePNG(AblationThemeGridPairView(model: model, grid: model.themeGrid).padding(),
                               suggestedName: "\(run.manifest.modelID)-theme-grids-\(model.method).png")
    }

    private func exportCSV() {
        guard let grid = model.themeGrid else { return }
        AblationExport.saveCSV(AblationThemeTables.gridTable(grid), suggestedName: "\(run.manifest.modelID)-theme-grids-\(model.method).csv")
    }
}
