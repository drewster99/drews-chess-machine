//
//  ModelStructureCLI.swift
//  DrewsChessMachine
//
//  The structure-description commands (`MODEL_STRUCTURE_VIEW_PLAN.md`),
//  headless like `--describe-model` (no window, no GPU, then exit):
//
//  - `--model-structure <source>` prints the structure as text
//    (`ModelStructureText`).
//  - `--model-structure-html <source> --out <file.html> [--overwrite]` writes
//    one self-contained HTML page that describes and draws it
//    (`ModelStructureHTML`) and prints the page's path.
//
//  `<source>` is a model file (`.safetensors` or legacy `.dcmmodel`, read by
//  `ModelDescription`), a preset name (built-in or user) or an architecture
//  JSON file (`ModelStructureReport.load`).
//
//  Exit codes (`ExitCode`): 0 done; 1 the source was refused; 2 usage error;
//  3 the page was not written.
//

import Foundation

enum ModelStructureCLI {
    static let textFlag = "--model-structure"
    static let htmlFlag = "--model-structure-html"
    static let outFlag = "--out"
    static let overwriteFlag = "--overwrite"

    enum ExitCode: Int32 {
        case success = 0
        /// The model file, preset or architecture file was refused.
        case sourceRefused = 1
        case usage = 2
        /// The HTML page was not written (something is at `--out` and
        /// `--overwrite` was not given, it is not a regular file, or the
        /// write failed).
        case outputNotWritten = 3
    }

    enum Mode: Equatable {
        case text
        /// `overwrite`: replace a regular file already at `outPath`.
        case html(outPath: String, overwrite: Bool)
    }

    struct Arguments: Equatable {
        let source: String
        let mode: Mode
    }

    struct UsageError: Error, Equatable, CustomStringConvertible {
        let description: String
    }

    /// The command's arguments, or nil when neither command is on the line.
    /// Strict: one command, given once, with exactly one source; `--out`
    /// (required, ending `.html`) and `--overwrite` with the HTML command
    /// only, each once; nothing else.
    static func parse(_ rawArgs: [String]) throws(UsageError) -> Arguments? {
        let commands = [textFlag, htmlFlag].filter(rawArgs.contains)
        guard let command = commands.first else { return nil }
        guard commands.count == 1 else {
            throw UsageError(description: "\(textFlag) and \(htmlFlag) cannot be combined")
        }
        let isHTML = command == htmlFlag
        var source: String?
        var outPath: String?
        var overwrite = false
        var index = 0
        func value(after flag: String, what: String) throws(UsageError) -> String {
            guard index + 1 < rawArgs.count, !rawArgs[index + 1].hasPrefix("--"), !rawArgs[index + 1].isEmpty else {
                throw UsageError(description: "\(flag) needs \(what)")
            }
            return rawArgs[index + 1]
        }
        while index < rawArgs.count {
            let argument = rawArgs[index]
            if argument == command {
                guard source == nil else { throw UsageError(description: "\(command) given twice") }
                source = try value(after: command, what: "a model file, preset name or architecture file")
                index += 2
            } else if isHTML, argument == outFlag {
                guard outPath == nil else { throw UsageError(description: "\(outFlag) given twice") }
                outPath = try value(after: outFlag, what: "the HTML file to write")
                index += 2
            } else if isHTML, argument == overwriteFlag {
                guard !overwrite else { throw UsageError(description: "\(overwriteFlag) given twice") }
                overwrite = true
                index += 1
            } else {
                throw UsageError(description: "\(command) does not accept '\(argument)'")
            }
        }
        guard let source else {
            throw UsageError(description: "\(command) needs a model file, preset name or architecture file")
        }
        guard isHTML else { return Arguments(source: source, mode: .text) }
        guard let outPath else { throw UsageError(description: "\(htmlFlag) needs \(outFlag) <file.html>") }
        // A typo must not land on a model or any other file: the page's
        // name says what it is.
        guard outPath.lowercased().hasSuffix(".html") else {
            throw UsageError(description: "\(outFlag) must name an .html file, not '\(outPath)'")
        }
        return Arguments(source: source, mode: .html(outPath: outPath, overwrite: overwrite))
    }

    /// Runs and exits when a command is on the line; returns otherwise.
    static func handleIfRequested(rawArgs: [String]) {
        let arguments: Arguments
        do {
            guard let parsed = try parse(rawArgs) else { return }
            arguments = parsed
        } catch {
            fail(command: commandName(in: rawArgs), "\(error)", code: .usage)
        }
        let command = commandName(for: arguments.mode)
        let report: ModelStructureReport
        do {
            report = try ModelStructureReport.load(arguments.source)
        } catch {
            fail(command: command, "\(arguments.source): \(InferenceGraphExportCLI.text(of: error))", code: .sourceRefused)
        }
        switch arguments.mode {
        case .text:
            FileHandle.standardOutput.write(Data(ModelStructureText.render(report).utf8))
        case .html(let outPath, let overwrite):
            let url = URL(fileURLWithPath: (outPath as NSString).expandingTildeInPath)
            do {
                try ModelStructureHTML.write(ModelStructureHTML.document(for: report), to: url, overwrite: overwrite)
            } catch {
                var hint = ""
                if !overwrite, case .alreadyExists(path: _, kind: .regularFile)? = error as? FileSafetyError {
                    hint = " (\(overwriteFlag) replaces an existing regular file)"
                }
                // FileSafety's errors name the path.
                fail(command: command, "\(InferenceGraphExportCLI.text(of: error))\(hint)",
                     code: .outputNotWritten)
            }
            FileHandle.standardOutput.write(Data("\(url.path)\n".utf8))
        }
        Darwin.exit(ExitCode.success.rawValue)
    }

    private static func commandName(for mode: Mode) -> String {
        switch mode {
        case .text: return textFlag
        case .html: return htmlFlag
        }
    }

    /// The command named on a line that failed to parse (for its error).
    private static func commandName(in rawArgs: [String]) -> String {
        rawArgs.contains(htmlFlag) ? htmlFlag : textFlag
    }

    private static func fail(command: String, _ message: String, code: ExitCode) -> Never {
        FileHandle.standardError.write(Data("error: \(command): \(message)\n".utf8))
        Darwin.exit(code.rawValue)
    }
}
