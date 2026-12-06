//
//  EngramDecayToggleRow.swift
//  DrewsChessMachine
//
//  One weight-decay checkbox of the settings popover's Engram rows
//  (`EngramTableTrainingSection`): the tables', the value projections' and
//  the key projections' decay switches share this layout, so they line up
//  under the labelled rows above them.
//

import SwiftUI

struct EngramDecayToggleRow: View {
    let title: String
    @Binding var isOn: Bool

    var body: some View {
        HStack(spacing: 8) {
            Text("")
                .frame(width: 160, alignment: .trailing)
            Toggle(title, isOn: $isOn)
                .toggleStyle(.checkbox)
            Spacer()
        }
    }
}
