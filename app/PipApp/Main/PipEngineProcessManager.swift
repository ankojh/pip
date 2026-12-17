// Manages the background Python VLM IPC daemon (`python -m pip_core.ipc.daemon`)
// and the connected `PipIPCClient` session for `PipApp`.

import Dispatch
import Foundation
import PipSchema
import PipShell

public enum PipEngineStatus: Equatable {
    case idle
    case starting
    case ready(model: String, models: [String], sessionId: String)
    case failed(String)
    case stopped

    public var shortLabel: String {
        switch self {
        case .idle: return "Engine: Idle"
        case .starting: return "Engine: Starting VLM…"
        case .ready(let model, _, _): return "Engine: Ready · \(model)"
        case .failed(let msg): return "Engine: Error (\(msg.prefix(48)))"
        case .stopped: return "Engine: Stopped"
        }
    }

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

private struct PipReadyPayload: Decodable {
    let socket: String
    let stagingDir: String
    let model: String
    let models: [String]
    let baseUrl: String
    let pid: Int

    enum CodingKeys: String, CodingKey {
        case socket
        case stagingDir = "staging_dir"
        case model
        case models
        case baseUrl = "base_url"
        case pid
    }
}

private struct PipBundleConfig: Decodable {
    let repoRoot: String?
    let pythonPath: String?
    let defaultModel: String?
    let vlmBaseUrl: String?

    enum CodingKeys: String, CodingKey {
        case repoRoot = "repo_root"
        case pythonPath = "python_path"
        case defaultModel = "default_model"
        case vlmBaseUrl = "vlm_base_url"
    }
}

public final class PipEngineProcessManager: @unchecked Sendable {
    public private(set) var status: PipEngineStatus = .idle {
        didSet {
            let current = status
            DispatchQueue.main.async { [weak self] in
                self?.onStatusChange?(current)
            }
        }
    }

    public var onStatusChange: ((PipEngineStatus) -> Void)?

    public private(set) var socketPath: String
    public private(set) var stagingDirectory: URL
    public private(set) var activeModel: String = "gemma4:12b-mlx"
    public private(set) var availableModels: [String] = []
    public private(set) var sessionId: String?
    public private(set) var ipcClient: PipIPCClient?

    private let ipcQueue = DispatchQueue(label: "com.pip.engine.ipc", qos: .userInitiated)
    private var process: Process?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private var isStopping = false
    private var stderrTail: String = ""

    public init() {
        let uid = getuid()
        let pid = ProcessInfo.processInfo.processIdentifier
        // Keep socket path short (< 60 bytes) to stay well under macOS 104-byte sun_path limit.
        let runtimeDir = URL(fileURLWithPath: "/tmp/pip-\(uid)-\(pid)", isDirectory: true)
        self.socketPath = runtimeDir.appendingPathComponent("pip.sock").path
        self.stagingDirectory = runtimeDir.appendingPathComponent("staging", isDirectory: true)
    }

    deinit {
        stop()
    }

    public func start(modelOverride: String? = nil) {
        ipcQueue.async { [weak self] in
            self?.startOnQueue(modelOverride: modelOverride)
        }
    }

    public func restart(modelOverride: String? = nil) {
        ipcQueue.async { [weak self] in
            self?.stopOnQueue()
            self?.startOnQueue(modelOverride: modelOverride)
        }
    }

    public func stop() {
        ipcQueue.sync {
            stopOnQueue()
        }
    }

    /// Run a blocking IPC operation on the dedicated serial IPC queue.
    public func performIPC<T: Sendable>(
        _ body: @escaping @Sendable (PipIPCClient, String, URL) throws -> T
    ) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            ipcQueue.async { [weak self] in
                guard let self else {
                    continuation.resume(
                        throwing: PipIPCClientError.transport("engine manager released")
                    )
                    return
                }
                guard let client = self.ipcClient, let session = self.sessionId else {
                    continuation.resume(
                        throwing: PipIPCClientError.notConnected
                    )
                    return
                }
                do {
                    let result = try body(client, session, self.stagingDirectory)
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Private lifecycle

    private func startOnQueue(modelOverride: String?) {
        isStopping = false
        stderrTail = ""
        status = .starting

        // Ensure private 0o700 runtime & staging directories.
        let runtimeDir = URL(fileURLWithPath: socketPath).deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(
                at: stagingDirectory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            try FileManager.default.setAttributes(
                [.posixPermissions: 0o700],
                ofItemAtPath: runtimeDir.path
            )
        } catch {
            status = .failed("Could not create private runtime directory: \(error.localizedDescription)")
            return
        }

        // If an external socket is explicitly provided, connect directly without spawning.
        if let externalSocket = ProcessInfo.processInfo.environment["PIP_IPC_SOCKET"],
           !externalSocket.isEmpty,
           FileManager.default.fileExists(atPath: externalSocket) {
            socketPath = externalSocket
            if let externalStaging = ProcessInfo.processInfo.environment["PIP_STAGING_DIR"],
               !externalStaging.isEmpty {
                stagingDirectory = URL(fileURLWithPath: externalStaging, isDirectory: true)
            }
            connectAndHandshake(model: modelOverride ?? "external-engine", models: [])
            return
        }

        guard let resolved = resolvePythonAndRepo() else {
            status = .failed("Could not locate Pip Python .venv; set PIP_PYTHON or rebuild Pip.app")
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: resolved.pythonPath)
        var args = [
            "-u", "-m", "pip_core.ipc.daemon",
            "--socket", socketPath,
            "--staging-dir", stagingDirectory.path,
            "--skip-warmup",
        ]
        if let model = modelOverride ?? resolved.defaultModel {
            args.append(contentsOf: ["--model", model])
        }
        if let baseUrl = resolved.vlmBaseUrl {
            args.append(contentsOf: ["--base-url", baseUrl])
        }
        proc.arguments = args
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
        self.stdoutPipe = outPipe
        self.stderrPipe = errPipe
        self.process = proc

        let readySemaphore = DispatchSemaphore(value: 0)
        var readyPayload: PipReadyPayload?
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
                for line in text.split(separator: "\n") where line.hasPrefix("PIP_ENGINE_READY ") {
                    let jsonPart = String(line.dropFirst("PIP_ENGINE_READY ".count))
                    if let data = jsonPart.data(using: .utf8),
                       let parsed = try? JSONDecoder().decode(PipReadyPayload.self, from: data) {
                        readyPayload = parsed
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
            guard let self else { return }
            if !self.isStopping {
                let reason = self.stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
                let summary = reason.isEmpty
                    ? "exit status \(terminated.terminationStatus)"
                    : reason
                self.status = .failed(summary)
            }
        }

        do {
            try proc.run()
        } catch {
            status = .failed("Failed to launch engine: \(error.localizedDescription)")
            return
        }

        let waitResult = readySemaphore.wait(timeout: .now() + .seconds(20))
        guard waitResult == .success, let ready = readyPayload else {
            let detail = stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
            status = .failed(detail.isEmpty ? "Engine did not signal ready within 20s" : detail)
            return
        }

        socketPath = ready.socket
        stagingDirectory = URL(fileURLWithPath: ready.stagingDir, isDirectory: true)
        let models = ready.models.isEmpty ? [ready.model] : ready.models
        connectAndHandshake(model: ready.model, models: models)
    }

    private func connectAndHandshake(model: String, models: [String]) {
        let transport = PipUnixSocketTransport(
            socketPath: socketPath,
            maxFrameBytes: PipIPCFraming.maximumFrameBytes,
            timeoutSeconds: 120
        )
        let client = PipIPCClient(
            transport: transport,
            configuration: PipIPCClient.Configuration(socketPath: socketPath)
        )
        do {
            try client.connect()
            let capabilities = try client.hello()
            self.ipcClient = client
            self.sessionId = capabilities.sessionId
            self.activeModel = model
            self.availableModels = models
            self.status = .ready(
                model: model,
                models: models,
                sessionId: capabilities.sessionId
            )
        } catch {
            client.close()
            self.status = .failed("IPC handshake failed: \(error)")
        }
    }

    private func stopOnQueue() {
        isStopping = true
        ipcClient?.close()
        ipcClient = nil
        sessionId = nil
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
        let runtimeDir = URL(fileURLWithPath: socketPath).deletingLastPathComponent()
        if runtimeDir.path.hasPrefix("/tmp/pip-") {
            try? FileManager.default.removeItem(at: runtimeDir)
        }
        status = .stopped
    }

    private struct ResolvedEngineEnv {
        let repoRoot: String
        let pythonPath: String
        let defaultModel: String?
        let vlmBaseUrl: String?
    }

    private func resolvePythonAndRepo() -> ResolvedEngineEnv? {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment

        // 1. Check bundle pip-config.json (written by build_app_bundle.sh)
        var bundleCfg: PipBundleConfig?
        if let cfgURL = Bundle.main.url(forResource: "pip-config", withExtension: "json"),
           let data = try? Data(contentsOf: cfgURL) {
            bundleCfg = try? JSONDecoder().decode(PipBundleConfig.self, from: data)
        }

        // 2. Candidate repo roots
        var candidateRoots: [String] = []
        if let envRoot = env["PIP_REPO_ROOT"], !envRoot.isEmpty {
            candidateRoots.append(envRoot)
        }
        if let cfgRoot = bundleCfg?.repoRoot, !cfgRoot.isEmpty {
            candidateRoots.append(cfgRoot)
        }
        // Walk up from current executable path (works for app/.build/debug/PipApp or app/build/Pip.app/...)
        var dir = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL.deletingLastPathComponent()
        for _ in 0..<8 {
            candidateRoots.append(dir.path)
            dir = dir.deletingLastPathComponent()
        }
        candidateRoots.append(fm.currentDirectoryPath)

        for root in candidateRoots {
            let engineMarker = (root as NSString).appendingPathComponent("engine/pip_core/ipc/daemon.py")
            guard fm.fileExists(atPath: engineMarker) else { continue }

            let pythonCandidates = [
                env["PIP_PYTHON"],
                bundleCfg?.pythonPath,
                (root as NSString).appendingPathComponent(".venv/bin/python"),
                (root as NSString).appendingPathComponent(".venv/bin/python3"),
            ].compactMap { $0 }.filter { !$0.isEmpty }

            for py in pythonCandidates where fm.isExecutableFile(atPath: py) {
                return ResolvedEngineEnv(
                    repoRoot: root,
                    pythonPath: py,
                    defaultModel: env["PIP_VLM_MODEL"] ?? bundleCfg?.defaultModel,
                    vlmBaseUrl: env["PIP_VLM_BASE_URL"] ?? bundleCfg?.vlmBaseUrl
                )
            }
        }
        return nil
    }
}
