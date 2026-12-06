//
//  EngramTableTrainingSection.swift
//  DrewsChessMachine
//
//  How the optimizer treats Engram hash tables, on the settings popover's
//  Optimizer tab under the Decay / Dropout rows: the tables' learning-rate
//  multiplier and whether they take weight decay, and whether the value and
//  key projections take weight decay (all live: fed to the training graph
//  every step), and which rows a step updates (not live:
//  `EngramTableUpdateRow`, with the tables' momentum switch). All are inert on a model without Engram, so the
//  rows are always shown: a value set now applies to the next Engram run.
//  Values are transactional: the parent's Save validates and writes them.
//

import SwiftUI

struct EngramTableTrainingSection: View {
    @Binding var lrMultiplierText: String
    @Binding var weightDecay: Bool
    @Binding var valueProjectionWeightDecay: Bool
    @Binding var keyProjectionWeightDecay: Bool
    @Binding var tableUpdate: EngramTableUpdate
    @Binding var tableMomentum: Bool
    let tableOptimizerError: Bool
    let lrMultiplierError: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            PopoverRow(label: "Engram table LR ×:", text: $lrMultiplierText, error: lrMultiplierError,
                       placeholder: EngramTableLRMultiplier.declaredDefaultText(format: "%.2f"),
                       hint: "tables only") {
                Stepper("", value: PopoverBindings.doubleBinding(
                    text: $lrMultiplierText, fallback: EngramTableLRMultiplier.declaredDefault, format: "%.2f"),
                        in: EngramTableLRMultiplier.declaredClosedRange, step: 0.5)
            }
            EngramDecayToggleRow(title: "Engram table weight decay", isOn: $weightDecay)
            EngramDecayToggleRow(title: "Engram value projection weight decay", isOn: $valueProjectionWeightDecay)
            EngramDecayToggleRow(title: "Engram key projection weight decay", isOn: $keyProjectionWeightDecay)
            EngramTableUpdateRow(selection: $tableUpdate, momentum: $tableMomentum, error: tableOptimizerError)
        }
    }
}
