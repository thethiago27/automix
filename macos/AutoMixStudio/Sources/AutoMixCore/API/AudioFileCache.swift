import CryptoKit
import Foundation

public enum AudioFileCacheError: LocalizedError, Sendable {
    case invalidURL(String)
    case downloadFailed(statusCode: Int, url: URL)
    case localFileNotFound(String)

    public var errorDescription: String? {
        switch self {
        case .invalidURL(let raw):
            return "URL de áudio inválida: \(raw)"
        case .downloadFailed(let statusCode, let url):
            return "Falha ao baixar áudio (\(statusCode)): \(url.lastPathComponent)"
        case .localFileNotFound(let path):
            return "Arquivo de áudio não encontrado: \(path)"
        }
    }
}

/// Cache determinístico em disco para resolver URLs do backend FastAPI (`/api/audio/...`)
/// ou caminhos locais em `URL`s de arquivo legíveis por `AVAudioFile(forReading:)`.
public actor AudioFileCache {
    public static let shared = AudioFileCache()

    private let cacheDirectory: URL
    private let session: URLSession
    private var baseURL: URL?
    private var inFlight: [String: Task<URL, Error>] = [:]

    public init(
        baseURL: URL? = nil,
        cacheDirectory: URL? = nil,
        session: URLSession = .shared
    ) {
        self.baseURL = baseURL
        self.cacheDirectory = cacheDirectory ?? FileManager.default.temporaryDirectory
            .appendingPathComponent("AutoMixStudioAudioCache", isDirectory: true)
        self.session = session
        try? FileManager.default.createDirectory(at: self.cacheDirectory, withIntermediateDirectories: true)
    }

    public func setBaseURL(_ url: URL?) {
        self.baseURL = url
    }

    public func currentBaseURL() -> URL? {
        baseURL
    }

    /// Resolve um caminho local ou URL (absoluta ou relativa ao backend) para um arquivo local pronto para `AVAudioFile`.
    public func localURL(for urlOrPath: String, resolvedPath: String? = nil) async throws -> URL {
        if let resolvedPath, !resolvedPath.isEmpty {
            let expanded = (resolvedPath as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                return URL(fileURLWithPath: expanded)
            }
        }

        let trimmed = urlOrPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            throw AudioFileCacheError.invalidURL(urlOrPath)
        }

        if trimmed.hasPrefix("file://"), let fileURL = URL(string: trimmed) {
            if FileManager.default.fileExists(atPath: fileURL.path) {
                return fileURL
            }
            throw AudioFileCacheError.localFileNotFound(fileURL.path)
        }

        // Caminho local absoluto direto no disco (ignora endpoints REST `/api/...`)
        if trimmed.hasPrefix("/") && !trimmed.hasPrefix("/api/") {
            let expanded = (trimmed as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                return URL(fileURLWithPath: expanded)
            }
        }

        let remoteURL = try resolveRemoteURL(trimmed)
        return try await fetchCachedFile(for: remoteURL)
    }

    public func localURL(for url: URL, resolvedPath: String? = nil) async throws -> URL {
        if url.isFileURL {
            return try await localURL(for: url.path, resolvedPath: resolvedPath)
        }
        if let resolvedPath, !resolvedPath.isEmpty {
            let expanded = (resolvedPath as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                return URL(fileURLWithPath: expanded)
            }
        }
        return try await fetchCachedFile(for: url)
    }

    public func clearCache() {
        inFlight.values.forEach { $0.cancel() }
        inFlight.removeAll()
        if let files = try? FileManager.default.contentsOfDirectory(
            at: cacheDirectory,
            includingPropertiesForKeys: nil
        ) {
            for file in files {
                try? FileManager.default.removeItem(at: file)
            }
        }
    }

    public func removeCached(for urlOrPath: String) {
        guard let remoteURL = try? resolveRemoteURL(urlOrPath) else { return }
        let key = Self.cacheKey(for: remoteURL)
        if let existing = existingFile(forKey: key) {
            try? FileManager.default.removeItem(at: existing)
        }
    }

    // MARK: - Helpers

    private func resolveRemoteURL(_ raw: String) throws -> URL {
        if let direct = URL(string: raw), let scheme = direct.scheme?.lowercased(), scheme == "http" || scheme == "https" {
            return direct
        }
        guard let baseURL else {
            throw AudioFileCacheError.invalidURL(raw)
        }
        if let resolved = URL(string: raw, relativeTo: baseURL)?.absoluteURL {
            return resolved
        }
        throw AudioFileCacheError.invalidURL(raw)
    }

    private func fetchCachedFile(for remoteURL: URL) async throws -> URL {
        let key = Self.cacheKey(for: remoteURL)
        if let existing = existingFile(forKey: key) {
            return existing
        }

        if let task = inFlight[key] {
            return try await task.value
        }

        let cacheDir = self.cacheDirectory
        let session = self.session
        let task = Task<URL, Error> {
            try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
            let (tempURL, response) = try await session.download(from: remoteURL)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                try? FileManager.default.removeItem(at: tempURL)
                throw AudioFileCacheError.downloadFailed(statusCode: http.statusCode, url: remoteURL)
            }

            let ext = Self.inferExtension(from: remoteURL, response: response)
            let destURL = cacheDir.appendingPathComponent("\(key).\(ext)")
            if FileManager.default.fileExists(atPath: destURL.path) {
                try? FileManager.default.removeItem(at: tempURL)
                return destURL
            }
            do {
                try FileManager.default.moveItem(at: tempURL, to: destURL)
            } catch {
                // Em corrida entre gravações no mesmo destino, se já existe no disco retornamos ele
                if FileManager.default.fileExists(atPath: destURL.path) {
                    try? FileManager.default.removeItem(at: tempURL)
                    return destURL
                }
                throw error
            }
            return destURL
        }

        inFlight[key] = task
        defer { inFlight.removeValue(forKey: key) }
        return try await task.value
    }

    private func existingFile(forKey key: String) -> URL? {
        let prefix = key + "."
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: cacheDirectory,
            includingPropertiesForKeys: nil
        ) else {
            return nil
        }
        for url in entries where url.lastPathComponent.hasPrefix(prefix) {
            if FileManager.default.fileExists(atPath: url.path) {
                return url
            }
        }
        let plain = cacheDirectory.appendingPathComponent(key)
        return FileManager.default.fileExists(atPath: plain.path) ? plain : nil
    }

    private static func cacheKey(for url: URL) -> String {
        let digest = SHA256.hash(data: Data(url.absoluteString.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func inferExtension(from url: URL, response: URLResponse?) -> String {
        if let suggested = response?.suggestedFilename {
            let ext = (suggested as NSString).pathExtension.lowercased()
            if !ext.isEmpty { return ext }
        }
        let pathExt = url.pathExtension.lowercased()
        if !pathExt.isEmpty { return pathExt }
        if let mime = response?.mimeType?.lowercased() {
            switch mime {
            case "audio/wav", "audio/x-wav", "audio/wave": return "wav"
            case "audio/mpeg", "audio/mp3": return "mp3"
            case "audio/flac", "audio/x-flac": return "flac"
            case "audio/mp4", "audio/x-m4a", "audio/aac": return "m4a"
            case "audio/ogg", "application/ogg": return "ogg"
            case "audio/aiff", "audio/x-aiff": return "aiff"
            default: break
            }
        }
        return "wav"
    }
}
