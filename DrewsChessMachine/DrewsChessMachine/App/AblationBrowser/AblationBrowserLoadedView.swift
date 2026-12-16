import SwiftUI

/// The run's header, method toggle and puzzle filter over the glossary
/// (left), the map and the other center views (middle) and the selected
/// unit's detail (right).
struct AblationBrowserLoadedView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            AblationBrowserHeaderView(run: run, method: $model.method) { model.openMicroscope() }
            AblationFilterBarView(model: model, run: run)
                .background(AblationEscapeShortcutView(model: model))
            HSplitView {
                AblationGlossaryView(model: model)
                    .frame(minWidth: 240, idealWidth: 300)
                AblationCenterView(model: model, run: run)
                    .frame(minWidth: 520)
                AblationUnitDetailView(run: run, pass: model.selectedPass, model: model)
                    .frame(minWidth: 320)
            }
        }
        .padding(12)
        .overlay { AblationCardPanelView(model: model, run: run) }
    }
}
