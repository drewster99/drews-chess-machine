import SwiftUI

/// The run's header and method toggle over the map (left) and the selected
/// unit's detail (right).
struct AblationBrowserLoadedView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            AblationBrowserHeaderView(run: run, method: $model.method)
            HSplitView {
                AblationSiteMapView(model: model, run: run)
                    .frame(minWidth: 520)
                AblationUnitDetailView(run: run, pass: model.selectedPass, model: model)
                    .frame(minWidth: 320)
            }
        }
        .padding(12)
    }
}
