//
//  EngramTableUpdateRow.swift
//  DrewsChessMachine
//
//  The `engram_table_update` picker on the settings popover's Optimizer tab,
//  in the Engram table section: dense (every row, every step, with momentum)
//  or touched rows (only the rows a batch looks up, no table momentum). Not
//  live — the mode decides which training graph the trainer builds — so the
//  row says a change applies at the next start. Transactional like the
//  section: the parent's Save writes it.
//

import SwiftUI

struct EngramTableUpdateRow: View {
    @Binding var selection: EngramTableUpdate
    @Binding var momentum: Bool
    /// Touched rows with momentum on, refused at Save.
    let error: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text("Engram table update:")
                    .frame(width: 160, alignment: .trailing)
                Picker("", selection: $selection) {
                    ForEach(EngramTableUpdate.allCases, id: \.self) { mode in
                        Text(mode.displayName).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                Spacer()
            }
            EngramTableMomentumRow(momentum: $momentum, error: error)
            HStack(spacing: 8) {
                Text("")
                    .frame(width: 160, alignment: .trailing)
                Text(Self.explanation(of: selection))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .help("Which Engram table rows a training step updates. Applies at the next Play-and-Train start (the trainer is rebuilt with its state); no effect on a model without Engram.")
    }

    private static func explanation(of mode: EngramTableUpdate) -> String {
        switch mode {
        case .dense:
            return "Every row steps every step, with momentum. Applies at the next start."
        case .touchedRows:
            return "Only looked-up rows step, without momentum (turn table momentum off). Applies at the next start."
        }
    }
}
