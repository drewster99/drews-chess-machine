import SwiftUI

/// One site's glossary entry, collapsed to its name and kind.
struct AblationGlossaryEntryView: View {
    let entry: AblationSiteGlossaryEntry
    let inputPlanes: [InputPlane]

    var body: some View {
        let rows = [
            AblationStatRow(label: "Tensor", value: entry.tensor),
            AblationStatRow(label: "Where", value: entry.placement),
            AblationStatRow(label: "Section", value: entry.sectionTitle ?? "none"),
            AblationStatRow(label: "Unit", value: entry.unit),
            AblationStatRow(label: "Shape", value: entry.shape.map(String.init).joined(separator: "×") + " per position"),
            AblationStatRow(label: "Zero", value: entry.zero),
            AblationStatRow(label: "Mean", value: entry.mean),
            AblationStatRow(label: "Spatial", value: entry.spatial),
            AblationStatRow(label: "Affine", value: entry.affine),
        ]
        DisclosureGroup {
            AblationGlossaryFieldsView(rows: rows)
            AblationInputPlaneTableView(planes: entry.site == .inputPlanes ? inputPlanes : [])
        } label: {
            Text("\(entry.site.description) · \(entry.title)").font(AblationBrowserStyle.numbers)
        }
        .help("\(entry.title): \(entry.tensor)\n\(entry.placement)")
    }
}
