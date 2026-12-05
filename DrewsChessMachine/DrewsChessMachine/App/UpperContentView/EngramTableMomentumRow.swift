//
//  EngramTableMomentumRow.swift
//  DrewsChessMachine
//
//  The `engram_table_momentum` switch in the Engram table section of the
//  settings popover's Optimizer tab: whether the tables keep momentum. Not
//  live (it decides whether the tables have a velocity), so a change applies
//  at the next start. Touched rows requires it off; the combination with it
//  on is refused at Save and the row shows the error.
//

import SwiftUI

struct EngramTableMomentumRow: View {
    @Binding var momentum: Bool
    let error: Bool

    var body: some View {
        HStack(spacing: 8) {
            Text("")
                .frame(width: 160, alignment: .trailing)
            Toggle("Engram table momentum", isOn: $momentum)
                .toggleStyle(.checkbox)
            Text(error ? "touched rows needs momentum off" : "")
                .font(.caption)
                .foregroundStyle(.red)
            Spacer()
        }
        .help("Whether the Engram tables keep momentum. Off: each table row steps by its clipped gradient alone and the tables keep no velocity. Touched rows requires it off. Applies at the next start.")
    }
}
