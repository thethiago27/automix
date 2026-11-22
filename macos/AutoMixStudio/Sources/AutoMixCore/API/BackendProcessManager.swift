import AppKit
import Darwin
import Foundation
import Observation

public enum BackendProcessError: LocalizedError, Sendable {
    case executableNotFound
    case portAllocationFailed
    case startupTimeout(logs: [String])
    case processExitedEarly(status: Int32, logs: [String])

    public var errorDescription: String? {
        switch self {
        case .executableNotFound:
            return "Não foi possível localizar `.venv/bin/automix-gui` ou `python3 -m automix.gui.app`."
        case .portAllocationFailed:
            return "Não foi possível alocar uma porta TCP livre para o servidor AutoMix."
        case .startupTimeout(let logs):
            let tail = logs.suffix(4).joined(separator: "\n")
            return tail.isEmpty
                ? "O servidor AutoMix não respondeu a tempo."
                : "O servidor AutoMix não respondeu a tempo:\n\(tail)"
        case .processExitedEarly(let status, let logs):
            let tail = logs.suffix(6).joined(separator: "\n")
            return tail.isEmpty
                ? "O servidor AutoMix encerrou inesperadamente (código \(status))."
                : "O servidor AutoMix encerrou (código \(status)):\n\(tail)"
        }
    }
}

private final class ManagedProcessBox: @unchecked Sendable {
    var process: Process?
    var terminationObserver: NSObjectProtocol?
    var outputPipe: Pipe?
    var errorPipe: Pipe?

    deinit {
        if let obs = terminationObserver {
            NotificationCenter.default.removeObserver(obs)
        }
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        errorPipe?.fileHandleForReading.readabilityHandler = nil
        if let proc = process, proc.isRunning {
            proc.terminate()
        }
    }
}

/// Gerencia a URL do backend FastAPI (via `--backend-url <url>` ou iniciando `.venv/bin/automix-gui` localmente).
@MainActor
@Observable
public final class BackendProcessManager {
    public private(set) var backendURL: URL?
    public private(set) var isStarting: Bool = false
    public private(set) var isReady: Bool = false
    public private(set) var isManagedChildProcess: Bool = false
    public private(set) var lastError: String?
    public private(set) var logs: [String] = []

    private let box = ManagedProcessBox()

    public init() {
        box.terminationObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.terminate()
            }
        }
    }

    /// Extrai `--backend-url <url>` (ou `--backend-url=<url>`) dos argumentos da linha de comando.
    public static func parseBackendURL(
        arguments: [String] = CommandLine.arguments,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        for (idx, arg) in arguments.enumerated() {
            if arg == "--backend-url", idx + 1 < arguments.count {
                if let url = URL(string: arguments[idx + 1]), url.scheme != nil {
                    return url
                }
            } else if arg.hasPrefix("--backend-url=") {
                let raw = String(arg.dropFirst("--backend-url=".count))
                if let url = URL(string: raw), url.scheme != nil {
                    return url
                }
            }
        }
        if let envRaw = environment["AUTOMIX_BACKEND_URL"],
           !envRaw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           let url = URL(string: envRaw) {
            return url
        }
        return nil
    }

    /// Procura o executável `.venv/bin/automix-gui` ou fallback `python3 -m automix.gui.app` subindo a árvore de pastas.
    public static func locateBackendCommand(
        workspaceHint: URL? = nil
    ) -> (executable: URL, baseArguments: [String], workingDirectory: URL?)? {
        let fm = FileManager.default
        var roots: [URL] = []
        if let workspaceHint {
            roots.append(workspaceHint)
        }
        roots.append(URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true))
        roots.append(Bundle.main.bundleURL)
        #if DEBUG
        let sourceURL = URL(fileURLWithPath: #filePath)
        roots.append(sourceURL.deletingLastPathComponent())
        #endif

        var visited = Set<String>()
        for start in roots {
            var dir = start.standardizedFileURL
            for _ in 0..<10 {
                let pathKey = dir.path
                if !visited.contains(pathKey) {
                    visited.insert(pathKey)

                    let venvGui = dir.appendingPathComponent(".venv/bin/automix-gui")
                    if fm.isExecutableFile(atPath: venvGui.path) {
                        return (venvGui, [], dir)
                    }

                    let venvPython = dir.appendingPathComponent(".venv/bin/python3")
                    if fm.isExecutableFile(atPath: venvPython.path) {
                        return (venvPython, ["-m", "automix.gui.app"], dir)
                    }
                }

                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }

        for candidate in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"] {
            if fm.isExecutableFile(atPath: candidate) {
                return (URL(fileURLWithPath: candidate), ["-m", "automix.gui.app"], nil)
            }
        }
        return nil
    }

    /// Aloca uma porta TCP livre em `127.0.0.1`.
    public static func findFreePort() -> UInt16? {
        let sock = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard sock >= 0 else { return nil }
        defer { Darwin.close(sock) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindResult = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockAddrPtr in
                Darwin.bind(sock, sockAddrPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else { return nil }

        var boundAddr = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameResult = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockAddrPtr in
                Darwin.getsockname(sock, sockAddrPtr, &len)
            }
        }
        guard nameResult == 0 else { return nil }
        return UInt16(bigEndian: boundAddr.sin_port)
    }

    /// Garante um backend ativo: usa `--backend-url` se fornecido, ou inicia o servidor Python local em background.
    @discardableResult
    public func ensureRunning(
        arguments: [String] = CommandLine.arguments,
        workspaceHint: URL? = nil,
        startupTimeoutSeconds: TimeInterval = 25.0
    ) async throws -> URL {
        if isReady, let backendURL {
            if let proc = box.process {
                if proc.isRunning { return backendURL }
            } else {
                return backendURL
            }
        }

        lastError = nil
        isStarting = true
        defer { isStarting = false }

        if let externalURL = Self.parseBackendURL(arguments: arguments) {
            self.backendURL = externalURL
            self.isManagedChildProcess = false
            try await waitForHealth(baseURL: externalURL, timeout: startupTimeoutSeconds, child: nil)
            self.isReady = true
            return externalURL
        }

        guard let cmd = Self.locateBackendCommand(workspaceHint: workspaceHint) else {
            let err = BackendProcessError.executableNotFound
            lastError = err.localizedDescription
            throw err
        }

        guard let port = Self.findFreePort() else {
            let err = BackendProcessError.portAllocationFailed
            lastError = err.localizedDescription
            throw err
        }

        let serverFlags = await Self.resolveServerFlags(
            executable: cmd.executable,
            baseArgs: cmd.baseArguments,
            cwd: cmd.workingDirectory
        )
        var args = cmd.baseArguments
        args.append(contentsOf: serverFlags)
        args.append(contentsOf: ["--host", "127.0.0.1", "--port", String(port)])

        terminate()
        logs.removeAll()

        let proc = Process()
        proc.executableURL = cmd.executable
        proc.arguments = args
        if let wd = cmd.workingDirectory {
            proc.currentDirectoryURL = wd
        }

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        box.outputPipe = outPipe
        box.errorPipe = errPipe

        attachLogReader(pipe: outPipe)
        attachLogReader(pipe: errPipe)

        try proc.run()
        box.process = proc
        self.isManagedChildProcess = true

        let localURL = URL(string: "http://127.0.0.1:\(port)")!
        self.backendURL = localURL

        do {
            try await waitForHealth(baseURL: localURL, timeout: startupTimeoutSeconds, child: proc)
            self.isReady = true
            return localURL
        } catch {
            self.lastError = error.localizedDescription
            self.isReady = false
            terminate()
            throw error
        }
    }

    public func terminate() {
        box.outputPipe?.fileHandleForReading.readabilityHandler = nil
        box.errorPipe?.fileHandleForReading.readabilityHandler = nil
        box.outputPipe = nil
        box.errorPipe = nil

        if let proc = box.process {
            if proc.isRunning {
                proc.terminate()
                let deadline = Date().addingTimeInterval(1.5)
                while proc.isRunning && Date() < deadline {
                    Thread.sleep(forTimeInterval: 0.05)
                }
                if proc.isRunning {
                    kill(proc.processIdentifier, SIGKILL)
                }
            }
            box.process = nil
        }
        isManagedChildProcess = false
        isReady = false
    }

    // MARK: - Helpers Privados

    private func attachLogReader(pipe: Pipe) {
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            let lines = chunk
                .split(whereSeparator: \.isNewline)
                .map { String($0) }
                .filter { !$0.isEmpty }
            guard !lines.isEmpty else { return }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.logs.append(contentsOf: lines)
                if self.logs.count > 120 {
                    self.logs.removeFirst(self.logs.count - 120)
                }
            }
        }
    }

    private func waitForHealth(baseURL: URL, timeout: TimeInterval, child: Process?) async throws {
        let healthURL = baseURL.appendingPathComponent("api/health")
        let deadline = Date().addingTimeInterval(timeout)
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 0.8
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }

        while Date() < deadline {
            try Task.checkCancellation()
            if let child, !child.isRunning {
                throw BackendProcessError.processExitedEarly(status: child.terminationStatus, logs: logs)
            }
            var req = URLRequest(url: healthURL)
            req.httpMethod = "GET"
            req.timeoutInterval = 0.8
            if let (_, response) = try? await session.data(for: req),
               let http = response as? HTTPURLResponse,
               (200...299).contains(http.statusCode) {
                return
            }
            try await Task.sleep(nanoseconds: 140_000_000)
        }
        throw BackendProcessError.startupTimeout(logs: logs)
    }

    private static func resolveServerFlags(executable: URL, baseArgs: [String], cwd: URL?) async -> [String] {
        await Task.detached(priority: .utility) {
            let probe = Process()
            probe.executableURL = executable
            probe.arguments = baseArgs + ["--help"]
            if let cwd { probe.currentDirectoryURL = cwd }
            let pipe = Pipe()
            probe.standardOutput = pipe
            probe.standardError = pipe
            do {
                try probe.run()
                probe.waitUntilExit()
                let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                if out.contains("--server-only") {
                    return ["--server-only"]
                }
            } catch {
                // fallback
            }
            return ["--browser", "--no-open"]
        }.value
    }
}
