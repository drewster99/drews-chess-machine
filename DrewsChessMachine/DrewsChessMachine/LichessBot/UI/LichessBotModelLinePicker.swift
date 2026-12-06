import SwiftUI

/// Pick a model file by lineage (plan §9.1): a tree from each root seed
/// through its training segments (by `parent_model_id`), each segment
/// selecting its latest file and listing its earlier files, plus self-play
/// session champions under their base ModelID. Built only from the files'
/// metadata, never from their names. A row with exactly one row below it
/// is listed without a disclosure, that row right below it
/// (`ModelLineageTree.flatteningSoleChildren`). With
/// `.chooseLineageToFollow` only a training segment whose latest file
/// records a followable lineage can be chosen (follow-lineage plan §3.9);
/// every other row says why not.
///
/// The rows come from `ModelHeaderStore.shared`: what it remembers (this
/// process's last scan, or the header cache file) is shown at once, then
/// replaced by a fresh scan that reads only new or changed headers — or
/// joins the scan already running (the bot's prefetch).
struct LichessBotModelLinePicker: View {
    @Binding var isPresented: Bool
    let purpose: LichessBotModelLinePickerPurpose
    let onChoose: (ModelFileEntry) -> Void

    @State private var tree: [ModelLineageNode]?
    /// What the list shows: `tree` filtered by `search`, then listed
    /// (`ModelLineageTree.listedRows`). Kept as state, set when the tree
    /// loads and when the search changes, so a redraw (every selection
    /// click) doesn't rebuild every row.
    @State private var listedRows: [ModelLineageNode] = []
    /// The most recently active branch tips of the same (searched) tree,
    /// listed above it (issue #20), so the run being trained now is the
    /// first row however deep it sits.
    @State private var recentTips: [ModelLineageNode] = []
    @State private var modelCount = (lineages: 0, files: 0, sessions: 0)
    @State private var unreadable: [UnreadableModelFile] = []
    @State private var scanError: String?
    @State private var sessionsError: String?
    @State private var search = ""
    @State private var selection: String?
    /// True while the shown rows are remembered ones a scan is confirming.
    @State private var isConfirming = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(purpose.title)
                .font(.title2.weight(.semibold))
            HStack {
                TextField("Filter by model ID, file name or session (a seed's ID shows its whole family)", text: $search)
                    .textFieldStyle(.roundedBorder)
                Text(summary)
                    .font(.system(.callout, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Text("Checking the folders for new, changed and deleted files…")
                .font(.callout)
                .foregroundStyle(.secondary)
                .shown(isConfirming)
            Text(sessionsError ?? "")
                .font(.callout)
                .foregroundStyle(.orange)
                .shown(sessionsError != nil)
            ZStack {
                ProgressView("Reading model headers…")
                    .shown(tree == nil && scanError == nil)
                Text(scanError ?? "")
                    .foregroundStyle(.red)
                    .shown(scanError != nil)
                List(selection: $selection) {
                    LichessBotUnreadableModelFilesSection(files: unreadable)
                    Section("Recent branch tips") {
                        ForEach(recentTips, id: \.id) { node in
                            LichessBotLineageNodeRow(node: node)
                                .tag(node.id)
                                .selectionDisabled(purpose.selectableEntry(for: node) == nil)
                                .help(purpose.unselectableReason(for: node) ?? "")
                        }
                    }
                    Section("All lineages") {
                        OutlineGroup(listedRows, children: \.children) { node in
                            LichessBotLineageNodeRow(node: node)
                                .tag(node.id)
                                .selectionDisabled(purpose.selectableEntry(for: node) == nil)
                                .help(purpose.unselectableReason(for: node) ?? "")
                        }
                    }
                }
                .shown(tree != nil)
            }
            .frame(minHeight: 380)
            HStack {
                Text(selectedEntry?.url.lastPathComponent ?? purpose.selectionPrompt)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                Button("Cancel") {
                    isPresented = false
                }
                .keyboardShortcut(.cancelAction)
                Button(purpose.chooseButtonTitle) {
                    if let selectedEntry {
                        onChoose(selectedEntry)
                        isPresented = false
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!Self.mayChoose(hasSelection: selectedEntry != nil, rowsAreConfirmed: !isConfirming))
            }
        }
        .padding(20)
        // Widened by the training method column
        // (`LichessBotModelFileRow.trainingMethodWidth`), so the other
        // columns keep the room they had before it.
        .frame(width: 1100 + LichessBotModelFileRow.trainingMethodWidth, height: 760)
        .onChange(of: search) {
            DispatchQueue.main.async {
                showRows(of: tree ?? [])
            }
        }
        .task {
            await load()
        }
    }

    private func load() async {
        let store = ModelHeaderStore.shared
        if let remembered = await store.remembered() {
            show(await LichessBotModelLinePickerRows.prepare(remembered))
        }
        isConfirming = tree != nil
        let scanned = await store.refresh(.modelsAndSessions, qos: .userInitiated)
        let rows = await LichessBotModelLinePickerRows.prepare(scanned)
        isConfirming = false
        show(rows)
    }

    /// Show prepared rows, or why the models folder can't be listed.
    private func show(_ rows: LichessBotModelLinePickerRows) {
        sessionsError = rows.sessionsError
        switch rows.content {
        case .failure(let message):
            scanError = message
            tree = nil
            listedRows = []
            recentTips = []
            unreadable = []
            selection = nil
        case .success(let content):
            scanError = nil
            unreadable = content.unreadable
            modelCount = content.counts
            tree = content.tree
            showRows(of: content.tree)
        }
    }

    /// Whether Choose is enabled: a selected row, from rows a scan
    /// confirmed. Remembered rows (shown while the scan runs) may name a
    /// file that has since changed or gone.
    nonisolated static func mayChoose(hasSelection: Bool, rowsAreConfirmed: Bool) -> Bool {
        hasSelection && rowsAreConfirmed
    }

    /// How many branch tips the section above the tree lists.
    private static let recentTipCount = 8

    /// The tree's rows and recent branch tips for the current search, from
    /// one pruned tree so the two never disagree.
    private func showRows(of tree: [ModelLineageNode]) {
        let pruned = ModelLineageTree.prunedTree(tree, matching: search)
        listedRows = ModelLineageTree.flatteningSoleChildren(pruned)
        recentTips = ModelLineageTree.recentBranchTips(of: pruned, limit: Self.recentTipCount)
    }

    /// Looked up in the listed rows and tips, so a selected row the search
    /// has since hidden can't be chosen.
    private var selectedEntry: ModelFileEntry? {
        guard let selection, let node = Self.find(selection, in: recentTips + listedRows) else { return nil }
        return purpose.selectableEntry(for: node)
    }

    private static func find(_ id: String, in nodes: [ModelLineageNode]) -> ModelLineageNode? {
        for node in nodes {
            if node.id == id { return node }
            if let found = find(id, in: node.children ?? []) { return found }
        }
        return nil
    }

    private var summary: String {
        guard tree != nil else { return "" }
        return "\(modelCount.lineages) model IDs · \(modelCount.files) files · \(modelCount.sessions) session champions"
    }
}

/// One row of the lineage tree.
struct LichessBotLineageNodeRow: View {
    let node: ModelLineageNode

    var body: some View {
        switch node.kind {
        case .segment(let line, let path, let isUntrained, let isBranchTip):
            LichessBotLineageSegmentRow(line: line, path: path, isUntrained: isUntrained, isBranchTip: isBranchTip, trainedBelow: node.trainedBelow,
                                        idColumn: node.isSoleChildOfRowAbove ? .modelIDBelowRowAbove : .modelID)
        case .file(let entry):
            LichessBotModelFileRow(file: entry, idColumn: node.isSoleChildOfRowAbove ? .modelIDBelowRowAbove : .blank)
        case .sessionChampion(let champion):
            HStack(spacing: 12) {
                LichessBotModelFileRow(file: champion.entry, idColumn: node.isSoleChildOfRowAbove ? .modelIDBelowRowAbove : .modelID)
                Text("self-play session \(champion.sessionName)")
                    .font(.caption)
                    .foregroundStyle(.purple)
                    .lineLimit(1)
            }
        case .conflict(let modelID, let parents):
            Label("\(modelID) names more than one parent: \(parents.joined(separator: ", "))", systemImage: "exclamationmark.triangle.fill")
                .font(.callout)
                .foregroundStyle(.red)
        }
    }
}

/// A segment: its latest file; below it, its step range and file count and
/// — for a branch tip — the whole chain from the seed. The tag has its own
/// line: beside the file's columns it was squeezed into a narrow wrapped
/// column and pushed the architecture off the row.
struct LichessBotLineageSegmentRow: View {
    let line: ModelLine
    let path: [String]
    let isUntrained: Bool
    let isBranchTip: Bool
    let trainedBelow: ModelLineageNode.TrainedBelow
    let idColumn: LichessBotModelFileRow.IDColumn

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            LichessBotModelFileRow(file: line.latest, idColumn: idColumn)
            HStack(spacing: 12) {
                Text(tagText)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(ModelLineageNode.isSeedOnly(isUntrained: isUntrained, trainedBelow: trainedBelow) ? Color.orange : Color.green)
                Text(chainText)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .shown(isBranchTip && path.count > 1)
            }
            .lineLimit(1)
            // The latest file's name and when it was last written: what a
            // reader recognizes a run by, and whether it is still being
            // trained (issue #20).
            Text("\(line.latest.url.lastPathComponent) · modified \(LichessBotModelFileRow.dateText(line.latest.fileModifiedAt))")
                .font(.system(.caption, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    private var tagText: String {
        if isUntrained {
            guard !trainedBelow.isEmpty else {
                return "untrained (no training_step)"
            }
            var below: [String] = []
            if trainedBelow.trainedSegments > 0 {
                below.append("\(trainedBelow.trainedSegments) trained segment\(trainedBelow.trainedSegments == 1 ? "" : "s")")
            }
            if trainedBelow.sessionChampions > 0 {
                below.append("\(trainedBelow.sessionChampions) session champion\(trainedBelow.sessionChampions == 1 ? "" : "s")")
            }
            return "untrained seed · \(below.joined(separator: " · ")) below"
        }
        let steps = line.files.compactMap(\.trainingStep)
        var range = ""
        if let low = steps.min(), let high = steps.max() {
            range = low == high ? "step \(low)" : "steps \(low)–\(high)"
        }
        let kind = line.latest.creator.map { " · \($0)" } ?? ""
        return "\(line.files.count) file\(line.files.count == 1 ? "" : "s") · \(range)\(kind)\(isBranchTip ? " · latest on branch" : "")"
    }

    /// Each ModelID's final component (the part that names the line), seed
    /// first, joined by arrows.
    private var chainText: String {
        path.map { id in
            guard let last = id.split(separator: "-").last else { return id }
            return String(last)
        }.joined(separator: " → ")
    }
}

/// The model files that could not be read, each with its reason, first in
/// the list and expanded so a bad file is never silently missing from its
/// lineage. Not selectable: none of them can be loaded as-is.
struct LichessBotUnreadableModelFilesSection: View {
    let files: [UnreadableModelFile]
    @State private var isExpanded = true

    var body: some View {
        // A zero-size row still takes a List row's height, so the group is
        // present only when there is something to report.
        Section {
            ForEach(files.isEmpty ? [] : [files.count], id: \.self) { count in
                DisclosureGroup(
                    isExpanded: $isExpanded,
                    content: {
                        ForEach(files) { file in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(file.displayName)
                                    .font(.system(.callout, design: .monospaced))
                                    .textSelection(.enabled)
                                    .help(file.url.path)
                                Text(file.reason)
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                            }
                            .selectionDisabled()
                        }
                    },
                    label: {
                        Label("\(count) model file\(count == 1 ? "" : "s") could not be read", systemImage: "exclamationmark.triangle.fill")
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(.orange)
                    }
                )
                .selectionDisabled()
            }
        }
    }
}

/// One model file's identity and strength: model ID, training step, date,
/// how it was trained (`ModelTrainingHistory`; blank when unknown), its
/// largest test set's figures (`ModelTestSetSummary`), architecture.
struct LichessBotModelFileRow: View {
    /// What the model ID column shows.
    enum IDColumn {
        /// The model ID.
        case modelID
        /// Nothing: an earlier file of the segment above, same model ID.
        case blank
        /// "↳ <model ID>": the only row below the row above, listed at its
        /// level instead of under a disclosure
        /// (`ModelLineageNode.isSoleChildOfRowAbove`).
        case modelIDBelowRowAbove
    }

    let file: ModelFileEntry
    let idColumn: IDColumn

    var body: some View {
        // Every column is one line, so every row has the same height and
        // the disclosure chevron lines up with the text.
        HStack(spacing: 16) {
            Text(idText)
                .font(.system(.callout, design: .monospaced).weight(.semibold))
                .frame(width: 190, alignment: .leading)
            Text(file.trainingStep.map { "step \($0)" } ?? "no step")
                .font(.system(.callout, design: .monospaced))
                .frame(width: 130, alignment: .trailing)
            Text(Self.dateText(file.createdAt ?? file.fileModifiedAt))
                .font(.system(.callout, design: .monospaced))
                .foregroundStyle(.secondary)
                .frame(width: 140, alignment: .leading)
            Text(file.trainingHistory?.displayText ?? "")
                .font(.callout)
                .frame(width: Self.trainingMethodWidth, alignment: .leading)
                .help(file.trainingHistory?.displayText.map { "Trained by \($0)" } ?? "Training method not recorded")
            ModelTestSetSummaryCells(summary: file.testSets ?? .notRecorded, textStyle: .callout)
            Text(file.architectureLabel)
                .font(.callout)
                .foregroundStyle(.secondary)
        }
        .lineLimit(1)
        .help(file.url.lastPathComponent)
    }

    private var idText: String {
        switch idColumn {
        case .modelID: return file.modelID
        case .blank: return ""
        case .modelIDBelowRowAbove: return "↳ \(file.modelID)"
        }
    }

    /// Wide enough for a two-method chain ("corpus replay → self-play");
    /// a longer one truncates, with the whole chain in the tooltip.
    static let trainingMethodWidth: CGFloat = 190

    /// `date` in the model views' fixed-width local form, so the column
    /// never wraps.
    static func dateText(_ date: Date) -> String {
        LichessBotModelTimeText.absolute(date)
    }
}

/// One snapshot of the header store made into what the picker shows: the
/// lineage tree, counts and unreadable files. Built on a dispatch queue,
/// not the main actor: grouping and sorting thousands of entries is work.
struct LichessBotModelLinePickerRows: Sendable {
    struct Content: Sendable {
        let tree: [ModelLineageNode]
        let counts: (lineages: Int, files: Int, sessions: Int)
        let unreadable: [UnreadableModelFile]
    }

    enum Outcome: Sendable {
        case success(Content)
        case failure(String)
    }

    let content: Outcome
    let sessionsError: String?

    static func prepare(_ snapshot: ModelHeaderStore.Snapshot) async -> LichessBotModelLinePickerRows {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: make(snapshot))
            }
        }
    }

    private static func make(_ snapshot: ModelHeaderStore.Snapshot) -> LichessBotModelLinePickerRows {
        var champions: [SessionChampion] = []
        var sessionUnreadable: [UnreadableModelFile] = []
        var sessionsError: String?
        switch snapshot.sessions {
        case .success(let sessions)?:
            champions = sessions.champions
            sessionUnreadable = sessions.unreadable
        case .failure(let error)?:
            sessionsError = "Session champions not shown: could not list \(CheckpointPaths.sessionsDir.path): \(error.localizedDescription)"
        case nil:
            break
        }
        let scan: ModelFileCatalog.Scan
        switch snapshot.models {
        case .success(let folderScan):
            scan = ModelFileCatalog.lines(of: folderScan)
        case .failure(let error):
            return LichessBotModelLinePickerRows(
                content: .failure("Could not list \(CheckpointPaths.modelsDir.path): \(error.localizedDescription)"),
                sessionsError: sessionsError)
        }
        let unreadable = scan.unreadable + sessionUnreadable
        // Logged once per open, from the scan, not again for the
        // remembered rows shown before it.
        if !snapshot.isRemembered {
            for file in unreadable {
                SessionLogger.shared.log("[MODELS] unreadable model file \(file.url.path): \(file.reason)")
            }
        }
        let counts = (scan.lines.count, scan.lines.reduce(0) { $0 + $1.files.count }, champions.count)
        return LichessBotModelLinePickerRows(
            content: .success(Content(tree: ModelLineageTree.build(lines: scan.lines, champions: champions),
                                      counts: counts, unreadable: unreadable)),
            sessionsError: sessionsError)
    }
}
