// Pip v2 · Chat·3 chat daemon process manager.
//
// Spawns `python -m pip_chat.daemon` against the repository's `.venv`, parses
// the single `PIP_CHAT_READY {...}` readiness line from stdout, and publishes a
// typed status through Combine so the chat store can build its loopback client.
// The daemon binds loopback only and authenticates every call with the
// per-launch random token in the readiness payload.

import Combine
import Dispatch
import Foundation

public struct PipChatEngineReady: Equatable {
    public let port: Int
    public let token: String
    public let dbPath: String
    public let baseURL: String
    public let model: String
    public let models: [String]

    public init(port: Int, token: String, dbPath: String, baseURL: String, model: String, models: [String]) {
        self.port = port
        self.token = token
        self.dbPath = dbPath
        self.baseURL = baseURL
        self.model = model
        self.models = models
    }

    /// The loopback HTTP origin the client talks to.
    public var apiBaseURL: URL? {
        URL(string: "http://127.0.0.1:\(port)")
    }
}

public enum PipChatEngineStatus: Equatable {
    case idle
    case starting
    case ready(PipChatEngineReady)
    case failed(String)
    case stopped

    public var shortLabel: String {
        switch self {
        case .idle: return "Engine: Idle"
        case .starting: return "Engine: Starting chat daemon…"
        case .ready(let ready): return "Engine: Ready · \(ready.model.isEmpty ? "no model" : ready.model)"
        case .failed(let message): return "Engine: Error (\(message.prefix(64)))"
        case .stopped: return "Engine: Stopped"
        }
    }

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }

    public var ready: PipChatEngineReady? {
        if case .ready(let ready) = self { return ready }
        return nil
    }
}

private struct PipChatReadyPayload: Decodable {
    let port: Int
    let token: String
    let dbPath: String
    let baseUrl: String
    let model: String
    let models: [String]

    enum CodingKeys: String, CodingKey {
        case port
        case token
        case dbPath = "db_path"
        case baseUrl = "base_url"
        case model
        case models
    }
}

private struct PipChatBundleConfig: Decodable {
    let repoRoot: String?
    let pythonPath: String?
    let chatBaseURL: String?

    enum CodingKeys: String, CodingKey {
        case repoRoot = "repo_root"
        case pythonPath = "python_path"
        case chatBaseURL = "chat_base_url"
    }
}

/// Manages the background `pip_chat.daemon` process for the chat window.
public final class PipChatEngineManager: ObservableObject, @unchecked Sendable {
    public static let readyPrefix = "PIP_CHAT_READY "

    @Published public private(set) var status: PipChatEngineStatus = .idle

    /// Called on the main thread whenever the status changes.
    public var onStatusChange: ((PipChatEngineStatus) -> Void)?

    public private(set) var databasePath: String

    private let queue = DispatchQueue(label: "com.pip.chat.engine", qos: .userInitiated)
    private var process: Process?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private var isStopping = false
    private var stderrTail = ""

    public init() {
        self.databasePath = Self.defaultDatabasePath()
    }

    /// The SQLite database location shared with `pip_chat.store.default_db_path`
    /// (`~/Library/Application Support/Pip/chat.db`), overridable via
    /// `PIP_CHAT_DB` for development.
    public static func defaultDatabasePath() -> String {
        if let override = ProcessInfo.processInfo.environment["PIP_CHAT_DB"], !override.isEmpty {
            return override
        }
        let support = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? URL(fileURLWithPath: NSHomeDirectory() + "/Library/Application Support")
        let directory = support.appendingPathComponent("Pip", isDirectory: true)
        try? FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        return directory.appendingPathComponent("chat.db").path
    }

    /// Parse one `PIP_CHAT_READY {json}` line. Returns nil for anything else.
    public static func parseReadyLine(_ line: String) -> PipChatEngineReady? {
        guard line.hasPrefix(readyPrefix) else { return nil }
        let jsonPart = String(line.dropFirst(readyPrefix.count))
        guard
            let data = jsonPart.data(using: .utf8),
            let payload = try? JSONDecoder().decode(PipChatReadyPayload.self, from: data)
        else {
            return nil
        }
        return PipChatEngineReady(
            port: payload.port,
            token: payload.token,
            dbPath: payload.dbPath,
            baseURL: payload.baseUrl,
            model: payload.model,
            models: payload.models
        )
    }

    deinit {
        stop()
    }

    public func start() {
        queue.async { [weak self] in
            self?.startOnQueue()
        }
    }

    public func restart() {
        queue.async { [weak self] in
            self?.stopOnQueue()
            self?.startOnQueue()
        }
    }

    public func stop() {
        queue.sync {
            stopOnQueue()
        }
    }

    // MARK: - Private lifecycle

    private func publish(_ newStatus: PipChatEngineStatus) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.status = newStatus
            self.onStatusChange?(newStatus)
        }
    }

    private func startOnQueue() {
        isStopping = false
        stderrTail = ""
        publish(.starting)

        guard let resolved = resolvePythonAndRepo() else {
            publish(.failed("Could not locate Pip Python .venv; set PIP_PYTHON or rebuild Pip.app"))
            return
        }

        // Read before the daemon creates the file: a missing database means a first
        // launch, where the bundle's `chat_base_url` seeds the provider endpoint.
        let databaseExists = FileManager.default.fileExists(atPath: databasePath)

        let databaseURL = URL(fileURLWithPath: databasePath)
        do {
            try FileManager.default.createDirectory(
                at: databaseURL.deletingLastPathComponent(),
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch {
            publish(.failed("Could not create chat database directory: \(error.localizedDescription)"))
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: resolved.pythonPath)
        proc.arguments = Self.daemonArguments(
            databasePath: databasePath,
            baseURL: resolved.chatBaseURL,
            databaseExists: databaseExists,
            parentPID: ProcessInfo.processInfo.processIdentifier
        )
        proc.currentDirectoryURL = URL(fileURLWithPath: resolved.repoRoot)
        var env = ProcessInfo.processInfo.environment
        let enginePath = (resolved.repoRoot as NSString).appendingPathComponent("engine")
        if let existing = env["PYTHONPATH"], !existing.isEmpty {
            env["PYTHONPATH"] = "\(enginePath):\(existing)"
        } else {
            env["PYTHONPATH"] = enginePath
        }
        proc.environment = env

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        stdoutPipe = outPipe
        stderrPipe = errPipe
        process = proc

        let readySemaphore = DispatchSemaphore(value: 0)
        var readyPayload: PipChatEngineReady?
        var outBuffer = Data()

        outPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty else {
                handle.readabilityHandler = nil
                readySemaphore.signal()
                return
            }
            outBuffer.append(chunk)
            if let text = String(data: outBuffer, encoding: .utf8) {
                for line in text.split(separator: "\n") {
                    if let ready = Self.parseReadyLine(String(line)) {
                        readyPayload = ready
                        readySemaphore.signal()
                        handle.readabilityHandler = nil
                        return
                    }
                }
            }
        }

        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            if let text = String(data: chunk, encoding: .utf8) {
                self?.stderrTail = String((self?.stderrTail ?? "") + text).suffix(400).description
            }
        }

        proc.terminationHandler = { [weak self] terminated in
            guard let self, !self.isStopping else { return }
            let reason = self.stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
            let summary = reason.isEmpty
                ? "exit status \(terminated.terminationStatus)"
                : reason
            self.publish(.failed(summary))
        }

        do {
            try proc.run()
        } catch {
            publish(.failed("Failed to launch chat daemon: \(error.localizedDescription)"))
            return
        }

        let waitResult = readySemaphore.wait(timeout: .now() + .seconds(20))
        guard waitResult == .success, let ready = readyPayload else {
            let detail = stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
            publish(.failed(detail.isEmpty ? "Chat daemon did not signal ready within 20s" : detail))
            return
        }

        publish(.ready(ready))
    }

    private func stopOnQueue() {
        isStopping = true
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        stderrPipe?.fileHandleForReading.readabilityHandler = nil
        if let proc = process, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(2.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
        process = nil
        publish(.stopped)
    }

    // MARK: - Resolution

    private struct ResolvedChatEnv {
        let repoRoot: String
        let pythonPath: String
        let chatBaseURL: String?
    }

    /// Build the daemon argv.
    ///
    /// `chat_base_url` from the bundle's `pip-config.json` (or `PIP_CHAT_BASE_URL`)
    /// seeds the provider endpoint on the **first** launch only: once `chat.db`
    /// exists the value persisted by the Settings pane wins, because `--base-url`
    /// is written back into the stored runtime config by the daemon. That keeps the
    /// bundle key a real default without silently reverting a user's choice on
    /// every restart.
    ///
    /// `parentPID` is this app's pid: the daemon exits on its own once that
    /// process is gone, so a crash, force quit or kill never leaves an orphaned
    /// engine holding the chat database.
    public static func daemonArguments(
        databasePath: String,
        baseURL: String?,
        databaseExists: Bool,
        parentPID: Int32? = nil
    ) -> [String] {
        var arguments = ["-u", "-m", "pip_chat.daemon", "--db", databasePath]
        if let baseURL, !baseURL.isEmpty, !databaseExists {
            arguments.append(contentsOf: ["--base-url", baseURL])
        }
        if let parentPID, parentPID > 1 {
            arguments.append(contentsOf: ["--parent-pid", String(parentPID)])
        }
        return arguments
    }

    /// Locate the repo root (marker: `engine/pip_chat/daemon.py`) and a Python
    /// interpreter, using the same candidate ordering as `PipEngineProcessManager`.
    private func resolvePythonAndRepo() -> ResolvedChatEnv? {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment

        var bundleCfg: PipChatBundleConfig?
        if let cfgURL = Bundle.main.url(forResource: "pip-config", withExtension: "json"),
           let data = try? Data(contentsOf: cfgURL) {
            bundleCfg = try? JSONDecoder().decode(PipChatBundleConfig.self, from: data)
        }

        var candidateRoots: [String] = []
        if let envRoot = env["PIP_REPO_ROOT"], !envRoot.isEmpty {
            candidateRoots.append(envRoot)
        }
        if let cfgRoot = bundleCfg?.repoRoot, !cfgRoot.isEmpty {
            candidateRoots.append(cfgRoot)
        }
        var dir = URL(fileURLWithPath: CommandLine.arguments[0])
            .standardizedFileURL
            .deletingLastPathComponent()
        for _ in 0..<8 {
            candidateRoots.append(dir.path)
            dir = dir.deletingLastPathComponent()
        }
        candidateRoots.append(fm.currentDirectoryPath)

        for root in candidateRoots {
            let engineMarker = (root as NSString).appendingPathComponent("engine/pip_chat/daemon.py")
            guard fm.fileExists(atPath: engineMarker) else { continue }

            let pythonCandidates = [
                env["PIP_PYTHON"],
                bundleCfg?.pythonPath,
                (root as NSString).appendingPathComponent(".venv/bin/python"),
                (root as NSString).appendingPathComponent(".venv/bin/python3"),
            ].compactMap { $0 }.filter { !$0.isEmpty }

            let configuredBaseURL = [env["PIP_CHAT_BASE_URL"], bundleCfg?.chatBaseURL]
                .compactMap { $0 }
                .first { !$0.isEmpty }

            for py in pythonCandidates where fm.isExecutableFile(atPath: py) {
                return ResolvedChatEnv(
                    repoRoot: root,
                    pythonPath: py,
                    chatBaseURL: configuredBaseURL
                )
            }
        }
        return nil
    }
}


// MARK: - Termination signals

/// Turns SIGTERM / SIGINT into an orderly quit. By default those signals end
/// the process immediately, skipping `applicationWillTerminate` and therefore
/// `PipChatEngineManager.stop()`. Install once at launch and keep the instance.
public final class PipTerminationSignalForwarder {
    private var sources: [DispatchSourceSignal] = []

    public init(
        signals: [Int32] = [SIGTERM, SIGINT],
        queue: DispatchQueue = .main,
        onSignal: @escaping (Int32) -> Void
    ) {
        for number in signals {
            // Ignore the default action so the dispatch source sees it instead.
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: queue)
            source.setEventHandler { onSignal(number) }
            source.resume()
            sources.append(source)
        }
    }

    deinit {
        sources.forEach { $0.cancel() }
    }
}
