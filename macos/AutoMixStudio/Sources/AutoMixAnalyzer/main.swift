import AutoMixCore
import Darwin
import Foundation

private enum CLIParseResult {
    case help
    case check
    case single(path: String, analyses: Set<String>?)
    case batch(analyses: Set<String>?)
}

private func writeStdoutLine(_ text: String) {
    if let data = (text + "\n").data(using: .utf8) {
        FileHandle.standardOutput.write(data)
    }
    fflush(stdout)
}

private func writeStderrLine(_ text: String) {
    if let data = (text + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
    fflush(stderr)
}

private func emitErrorAndExit(_ message: String, code: String, exitCode: Int32 = 1) -> Never {
    let payload = AppleAnalyzerErrorPayload(error: message, code: code)
    if let encoded = try? AppleMusicAnalyzer.encodeJSONString(payload) {
        writeStderrLine(encoded)
    } else {
        writeStderrLine("{\"error\":\"\(message)\",\"code\":\"\(code)\"}")
    }
    Darwin.exit(exitCode)
}

private func emitErrorAndExit(_ error: Error, exitCode: Int32 = 1) -> Never {
    if let analyzerError = error as? AppleMusicAnalyzerError {
        emitErrorAndExit(
            analyzerError.errorDescription ?? String(describing: analyzerError),
            code: analyzerError.errorCode,
            exitCode: exitCode
        )
    }
    emitErrorAndExit(error.localizedDescription, code: "analysis_failed", exitCode: exitCode)
}

private func parseArguments(_ args: [String]) throws -> CLIParseResult {
    guard !args.isEmpty else {
        throw AppleMusicAnalyzerError.unknown(
            "Missing arguments. Usage: AutoMixAnalyzer --check | <audio_path> [--analyses ...] | --batch [--analyses ...]"
        )
    }

    var isCheck = false
    var isBatch = false
    var isHelp = false
    var analysesRaw: String?
    var positionalPaths: [String] = []

    var index = 0
    while index < args.count {
        let arg = args[index]
        switch arg {
        case "--help", "-h":
            isHelp = true
        case "--check":
            isCheck = true
        case "--batch":
            isBatch = true
        case "--analyses":
            index += 1
            guard index < args.count else {
                throw AppleMusicAnalyzerError.emptyAnalysisSet
            }
            analysesRaw = args[index]
        default:
            if arg.hasPrefix("--analyses=") {
                analysesRaw = String(arg.dropFirst("--analyses=".count))
            } else if arg.hasPrefix("-") {
                throw AppleMusicAnalyzerError.unknown("Unknown option: \(arg)")
            } else {
                positionalPaths.append(arg)
            }
        }
        index += 1
    }

    if isHelp {
        return .help
    }
    if isCheck {
        return .check
    }

    let parsedAnalyses: Set<String>?
    if let analysesRaw {
        parsedAnalyses = try AppleMusicAnalyzer.parseAnalysisNames(analysesRaw)
    } else {
        parsedAnalyses = nil
    }

    if isBatch {
        if !positionalPaths.isEmpty {
            throw AppleMusicAnalyzerError.unknown(
                "--batch reads file paths from stdin and does not accept positional path arguments."
            )
        }
        return .batch(analyses: parsedAnalyses)
    }

    guard let path = positionalPaths.first else {
        throw AppleMusicAnalyzerError.unknown("Missing audio file path.")
    }
    if positionalPaths.count > 1 {
        throw AppleMusicAnalyzerError.unknown(
            "Expected a single audio path (use --batch for multiple files)."
        )
    }

    return .single(path: path, analyses: parsedAnalyses)
}

private func runCLI() async {
    let args = Array(CommandLine.arguments.dropFirst())
    let command: CLIParseResult
    do {
        command = try parseArguments(args)
    } catch {
        emitErrorAndExit(error)
    }

    switch command {
    case .help:
        let usage = """
        Usage:
          AutoMixAnalyzer --check
          AutoMixAnalyzer <audio_path> [--analyses rhythm,key,loudness,pace,structure,instrumentActivity]
          AutoMixAnalyzer --batch [--analyses rhythm,key,loudness,pace,structure,instrumentActivity]
        """
        writeStdoutLine(usage)
        Darwin.exit(0)

    case .check:
        let payload = AppleMusicAnalyzer.checkPayload()
        do {
            let json = try AppleMusicAnalyzer.encodeJSONString(payload)
            writeStdoutLine(json)
            Darwin.exit(0)
        } catch {
            emitErrorAndExit(error)
        }

    case .single(let rawPath, let analyses):
        let url = URL(fileURLWithPath: rawPath).standardizedFileURL
        do {
            let payload = try await AppleMusicAnalyzer.analyze(url: url, analyses: analyses)
            let json = try AppleMusicAnalyzer.encodeJSONString(payload)
            writeStdoutLine(json)
            Darwin.exit(0)
        } catch {
            emitErrorAndExit(error)
        }

    case .batch(let analyses):
        let available = AppleMusicAnalyzer.isAvailable()
        while let rawLine = readLine(strippingNewline: true) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                continue
            }
            let url = URL(fileURLWithPath: trimmed).standardizedFileURL
            do {
                let payload = try await AppleMusicAnalyzer.analyze(url: url, analyses: analyses)
                let json = try AppleMusicAnalyzer.encodeJSONString(payload)
                writeStdoutLine(json)
            } catch let analyzerError as AppleMusicAnalyzerError {
                let errPayload = AppleAnalyzerBatchErrorPayload(
                    schemaVersion: AppleMusicAnalysisPayload.currentSchemaVersion,
                    path: url.path,
                    available: available,
                    error: analyzerError.errorDescription ?? String(describing: analyzerError),
                    code: analyzerError.errorCode
                )
                if let json = try? AppleMusicAnalyzer.encodeJSONString(errPayload) {
                    writeStdoutLine(json)
                }
            } catch {
                let errPayload = AppleAnalyzerBatchErrorPayload(
                    schemaVersion: AppleMusicAnalysisPayload.currentSchemaVersion,
                    path: url.path,
                    available: available,
                    error: error.localizedDescription,
                    code: "analysis_failed"
                )
                if let json = try? AppleMusicAnalyzer.encodeJSONString(errPayload) {
                    writeStdoutLine(json)
                }
            }
        }
        Darwin.exit(0)
    }
}

await runCLI()
