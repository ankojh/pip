// Typed, lossless view of GRPO job telemetry. Missing measurements stay absent.
import Combine
import Foundation
import PipSchema
import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

private struct PipSharedGRPOStoreKey: EnvironmentKey {
    static let defaultValue: PipGRPOStore? = nil
}

public extension EnvironmentValues {
    var pipGRPOStore: PipGRPOStore? {
        get { self[PipSharedGRPOStoreKey.self] }
        set { self[PipSharedGRPOStoreKey.self] = newValue }
    }
}

public struct GRPOLiveRollout: Equatable, Sendable {
    public let text: String
    public let reward: Double
    public let advantage: Double
    public let verifierPassed: Bool
    public let verifierReason: String
    public let status: String?
}

public struct GRPOMetricPoint: Equatable, Sendable {
    public let step: Int
    public let totalSteps: Int
    public let meanReward: Double
    public let passRate: Double
    public let advantageStd: Double
    public let klDivergence: Double?
    public let klEstimator: String?
    public let klUnits: String?
    public let klAbsentReason: String?
    public let klSamplingProvenance: String?
    public let meanResponseLen: Double
    public let updateSkipped: Bool
    public let rollouts: [GRPOLiveRollout]

    public static func from(event: LabJobEvent) -> GRPOMetricPoint? {
        let d = event.data
        guard event.event == "step", let step = d.integer("step"),
              let total = d.integer("total_steps"), step > 0, total >= step,
              let mean = d.number("mean_reward"), let pass = d.number("pass_rate"),
              let std = d.number("advantage_std"), let length = d.number("mean_response_len"),
              let skipped = d.boolean("update_skipped"),
              case .array(let rows)? = d["rollouts"], !rows.isEmpty else { return nil }
        var rollouts: [GRPOLiveRollout] = []
        for row in rows {
            guard case .object(let item) = row,
                  let text = item.string("text"), let reward = item.number("reward"),
                  let advantage = item.number("advantage"),
                  let passed = item.boolean("verifier_passed"),
                  let reason = item.string("verifier_reason") else { return nil }
            rollouts.append(GRPOLiveRollout(text: text, reward: reward, advantage: advantage,
                                            verifierPassed: passed, verifierReason: reason,
                                            status: item.string("status")))
        }
        let kl = d.number("kl_divergence")
        let estimator = d.string("kl_estimator")
        let units = d.string("kl_units")
        let absent = d.string("kl_absent_reason")
        // A value without measurement provenance cannot be presented as measured KL.
        if kl != nil && (estimator == nil || units == nil) { return nil }
        return GRPOMetricPoint(step: step, totalSteps: total, meanReward: mean,
                               passRate: pass, advantageStd: std, klDivergence: kl,
                               klEstimator: estimator, klUnits: units, klAbsentReason: absent,
                               klSamplingProvenance: d.string("kl_sampling_provenance"),
                               meanResponseLen: length, updateSkipped: skipped, rollouts: rollouts)
    }
}

private extension Dictionary where Key == String, Value == JSONValue {
    func number(_ key: String) -> Double? {
        let result: Double
        switch self[key] {
        case .int(let n)?: result = Double(n)
        case .double(let n)?: result = n
        default: return nil
        }
        return result.isFinite ? result : nil
    }
    func integer(_ key: String) -> Int? {
        guard case .int(let n)? = self[key] else { return nil }
        return n
    }
    func string(_ key: String) -> String? {
        guard case .string(let s)? = self[key] else { return nil }
        return s
    }
    func boolean(_ key: String) -> Bool? {
        guard case .bool(let b)? = self[key] else { return nil }
        return b
    }
}

@MainActor
public final class PipGRPOStore: ObservableObject {
    @Published public private(set) var metrics: [GRPOMetricPoint] = []
    @Published public var baseModel = "" { didSet { defaults?.set(baseModel, forKey: "grpo.base") } }
    @Published public var taskFile = "" { didSet { defaults?.set(taskFile, forKey: "grpo.tasks") } }
    @Published public var verifier = "math" { didSet { defaults?.set(verifier, forKey: "grpo.verifier") } }
    @Published public var groupSize = 4 { didSet { defaults?.set(groupSize, forKey: "grpo.group") } }
    @Published public var beta = 0.1 { didSet { defaults?.set(beta, forKey: "grpo.beta") } }
    @Published public var temperature = 0.8 { didSet { defaults?.set(temperature, forKey: "grpo.temperature") } }
    @Published public var maxNewTokens = 128 { didSet { defaults?.set(maxNewTokens, forKey: "grpo.maxTokens") } }
    @Published public var totalSteps = 20 { didSet { defaults?.set(totalSteps, forKey: "grpo.steps") } }
    @Published public private(set) var job: LabJobRecord?
    @Published public private(set) var jobStatus: LabJobStatus?
    @Published public private(set) var errorMessage: String?
    @Published public private(set) var checkpointPath: String?
    @Published public private(set) var isStarting = false
    @Published public private(set) var isConnected: Bool
    @Published public private(set) var capabilities: LabCapabilities?
    @Published public private(set) var pythonAvailable = false
    @Published public private(set) var pythonReason = "Checking Python verifier availability…"
    @Published public private(set) var activeBeta: Double?
    private var transport: PipLabsTransport?
    private var streamTask: Task<Void, Never>?
    private var lastSeq = 0
    private let defaults: UserDefaults?

    public init(transport: PipLabsTransport? = nil, defaults: UserDefaults? = .standard) {
        self.transport = transport
        self.isConnected = transport != nil
        self.defaults = defaults
        if let defaults {
            baseModel = defaults.string(forKey: "grpo.base") ?? ""
            taskFile = defaults.string(forKey: "grpo.tasks") ?? ""
            let savedVerifier = defaults.string(forKey: "grpo.verifier") ?? "math"
            verifier = ["math", "json", "python"].contains(savedVerifier) ? savedVerifier : "math"
            if defaults.object(forKey: "grpo.group") != nil {
                groupSize = min(8, max(4, defaults.integer(forKey: "grpo.group")))
            }
            if defaults.object(forKey: "grpo.beta") != nil {
                let value = defaults.double(forKey: "grpo.beta")
                beta = value.isFinite ? min(1, max(0, value)) : 0.1
            }
            if defaults.object(forKey: "grpo.temperature") != nil {
                let value = defaults.double(forKey: "grpo.temperature")
                temperature = value.isFinite ? min(2, max(0.1, value)) : 0.8
            }
            if defaults.object(forKey: "grpo.maxTokens") != nil {
                maxNewTokens = min(511, max(1, defaults.integer(forKey: "grpo.maxTokens")))
            }
            if defaults.object(forKey: "grpo.steps") != nil {
                totalSteps = min(2000, max(1, defaults.integer(forKey: "grpo.steps")))
            }
        }
    }

    public func resetConfiguration() {
        guard canConfigure else { return }
        baseModel = ""; taskFile = ""; verifier = "math"; groupSize = 4
        beta = 0.1; temperature = 0.8; maxNewTokens = 128; totalSteps = 20
    }

    public func attachTransport(_ transport: PipLabsTransport?) {
        self.transport = transport
        isConnected = transport != nil
        if transport == nil {
            streamTask?.cancel()
            capabilities = nil
            pythonAvailable = false
            pythonReason = "Engine not connected."
        }
    }

    public func updateCapabilities(_ capabilities: LabCapabilities) {
        self.capabilities = capabilities
    }

    public func refreshVerifiers() async {
        guard let transport else { return }
        do {
            let response = try await transport.listVerifiers()
            let python = response.verifiers.first { $0.id == "python" }
            pythonAvailable = python?.available ?? false
            pythonReason = python?.reason ?? "Python verifier availability was not reported."
        } catch {
            pythonAvailable = false
            pythonReason = "Could not check Python verifier availability."
        }
    }

    public var canStart: Bool {
        transport != nil && !isStarting && jobStatus != .running && jobStatus != .queued
            && jobStatus != .paused && !baseModel.trimmingCharacters(in: .whitespaces).isEmpty
            && !taskFile.trimmingCharacters(in: .whitespaces).isEmpty
            && rolloutTokenBudget <= 1_000_000
            && (capabilities?.grpoSupported ?? false)
            && (verifier != "python" || pythonAvailable)
    }

    public var rolloutTokenBudget: Int { groupSize * maxNewTokens * totalSteps }

    public var canConfigure: Bool {
        !isStarting && jobStatus != .queued && jobStatus != .running && jobStatus != .paused
    }

    public func chooseTaskFile() {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { taskFile = url.path }
        #endif
    }

    public func startTraining() async {
        guard canStart, let transport else { return }
        isStarting = true
        errorMessage = nil
        metrics = []
        checkpointPath = nil
        lastSeq = 0
        do {
            let response = try await transport.startGrpoTraining(LabGrpoTrainingRequest(
                baseModel: baseModel, taskFile: taskFile, verifier: verifier, groupSize: groupSize,
                beta: beta, temperature: temperature, maxNewTokens: maxNewTokens, iters: totalSteps,
                maxRolloutTokens: rolloutTokenBudget
            ))
            job = response.job
            jobStatus = response.job.status
            activeBeta = beta
            isStarting = false
            stream(jobId: response.jobId)
        } catch {
            isStarting = false
            errorMessage = error.localizedDescription
        }
    }

    private func stream(jobId: String) {
        guard let transport else { return }
        streamTask?.cancel()
        let after = lastSeq
        streamTask = Task { [weak self] in
            do {
                for try await event in transport.streamJobEvents(jobId: jobId, afterSeq: after) {
                    guard let self else { return }
                    self.accept(event: event)
                }
            } catch {
                guard !Task.isCancelled else { return }
                self?.errorMessage = error.localizedDescription
            }
        }
    }

    public func pauseTraining() async {
        guard let transport, let id = job?.id else { return }
        do { job = try await transport.pauseJob(id: id, reason: "paused from GRPO Lab") }
        catch { errorMessage = error.localizedDescription }
    }

    public func resumeTraining() async {
        guard let transport, let id = job?.id else { return }
        do {
            job = try await transport.resumeJob(id: id)
            jobStatus = job?.status
            stream(jobId: id)
        } catch { errorMessage = error.localizedDescription }
    }

    public func cancelTraining() async {
        guard let transport, let id = job?.id else { return }
        do {
            job = try await transport.cancelJob(id: id, reason: "cancelled from GRPO Lab")
            jobStatus = job?.status
        } catch { errorMessage = error.localizedDescription }
    }

    public func accept(event: LabJobEvent) {
        if let job, event.jobId != job.id { return }
        lastSeq = max(lastSeq, event.seq)
        switch event.event {
        case "job_status":
            if let raw = event.data.string("status"), let status = LabJobStatus(rawValue: raw) {
                jobStatus = status
            }
        case "checkpoint", "paused":
            checkpointPath = event.data.string("checkpoint_path")
            if event.event == "paused" { jobStatus = .paused }
        case "completed": jobStatus = .completed
        case "cancelled": jobStatus = .cancelled
        case "failed", "error":
            jobStatus = .failed
            errorMessage = event.data.string("error") ?? "GRPO job failed."
        case "resumed": jobStatus = .running
        default: break
        }
        guard let metric = GRPOMetricPoint.from(event: event) else { return }
        jobStatus = .running
        if let index = metrics.firstIndex(where: { $0.step == metric.step }) {
            metrics[index] = metric
        } else {
            metrics.append(metric)
        }
    }
}
