// Synthetic event fixtures; no daemon, model, or window is involved.
import Foundation
import PipSchema
import XCTest
@testable import PipShell

final class PipGRPOLabLiveTests: XCTestCase {
    private func event(_ name: String = "step", data: [String: JSONValue]) -> LabJobEvent {
        LabJobEvent(seq: 1, jobId: "job-grpo", event: name, timestampMs: 10, data: data)
    }

    private func payload() -> [String: JSONValue] {
        [
            "step": .int(1), "total_steps": .int(4),
            "mean_reward": .double(0.5), "pass_rate": .double(0.5),
            "advantage_std": .double(1.0), "kl_divergence": .double(0.02),
            "kl_estimator": .string("schulman_k3_nats"), "kl_units": .string("nats"),
            "mean_response_len": .double(12), "update_skipped": .bool(false),
            "progress": .double(0.25),
            "rollouts": .array([
                .object(["text": .string("42"), "reward": .double(1),
                         "advantage": .double(1), "verifier_passed": .bool(true),
                         "verifier_reason": .string("matched")]),
                .object(["text": .string("0"), "reward": .double(0),
                         "advantage": .double(-1), "verifier_passed": .bool(false),
                         "verifier_reason": .string("incorrect")]),
            ]),
        ]
    }

    func testDecodesMeasuredMetricsAndRollouts() throws {
        let point = try XCTUnwrap(GRPOMetricPoint.from(event: event(data: payload())))
        XCTAssertEqual(point.step, 1)
        XCTAssertEqual(point.totalSteps, 4)
        XCTAssertEqual(point.meanReward, 0.5)
        XCTAssertEqual(point.passRate, 0.5)
        XCTAssertEqual(point.advantageStd, 1)
        XCTAssertEqual(point.klDivergence, 0.02)
        XCTAssertEqual(point.klEstimator, "schulman_k3_nats")
        XCTAssertEqual(point.klUnits, "nats")
        XCTAssertEqual(point.meanResponseLen, 12)
        XCTAssertFalse(point.updateSkipped)
        XCTAssertEqual(point.rollouts.count, 2)
        XCTAssertEqual(point.rollouts[1].text, "0")
        XCTAssertEqual(point.rollouts[1].reward, 0)
        XCTAssertEqual(point.rollouts[1].advantage, -1)
        XCTAssertFalse(point.rollouts[1].verifierPassed)
        XCTAssertEqual(point.rollouts[1].verifierReason, "incorrect")
    }

    func testMissingKLRemainsAbsentWithReason() throws {
        var data = payload()
        data["kl_divergence"] = .null
        data["kl_estimator"] = .string("none")
        data["kl_units"] = .null
        data["kl_absent_reason"] = .string("not measured")
        data["kl_sampling_provenance"] = .string("sampled")
        let point = try XCTUnwrap(GRPOMetricPoint.from(event: event(data: data)))
        XCTAssertNil(point.klDivergence)
        XCTAssertEqual(point.klAbsentReason, "not measured")
        XCTAssertEqual(point.klSamplingProvenance, "sampled")
    }

    func testRejectsUnknownAndIncompleteEvents() {
        XCTAssertNil(GRPOMetricPoint.from(event: event("checkpoint", data: payload())))
        for key in ["step", "mean_reward", "rollouts"] {
            var data = payload()
            data.removeValue(forKey: key)
            XCTAssertNil(GRPOMetricPoint.from(event: event(data: data)), "missing \(key)")
        }
        var data = payload()
        data["rollouts"] = .array([.object(["text": .string("42")])])
        XCTAssertNil(GRPOMetricPoint.from(event: event(data: data)))
    }
    @MainActor
    func testStoreReplacesRepeatedStepAndIgnoresMalformedEvents() {
        let store = PipGRPOStore()
        store.accept(event: event(data: payload()))
        var replacement = payload()
        replacement["mean_reward"] = .double(0.75)
        store.accept(event: event(data: replacement))
        XCTAssertEqual(store.metrics.count, 1)
        XCTAssertEqual(store.metrics.first?.meanReward, 0.75)

        var malformed = payload()
        malformed.removeValue(forKey: "rollouts")
        store.accept(event: event(data: malformed))
        store.accept(event: event("checkpoint", data: payload()))
        XCTAssertEqual(store.metrics.count, 1)
        XCTAssertEqual(store.metrics.first?.meanReward, 0.75)
    }

}

private final class GRPOTestTransport: PipLabsTransport {
    var requests: [LabGrpoTrainingRequest] = []
    var streams: [(String, Int)] = []
    var events: [[LabJobEvent]] = []
    var cancelled: [String] = []
    var pythonAvailable = false
    var verifierError = false

    func fetchCapabilities() async throws -> LabCapabilities {
        LabCapabilities(activeProvider: "mlx_local", providerKind: "mlx_local",
                        activeModel: "invented/model", mlxInstalled: true,
                        whiteboxSupported: true, loraSupported: true, provenance: .liveMLX)
    }
    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }
    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        cancelled.append(id)
        return LabJobRecord(id: id, kind: "grpo_training", title: "GRPO", status: .cancelled)
    }
    func pauseJob(id: String, reason: String?) async throws -> LabJobRecord {
        LabJobRecord(id: id, kind: "grpo_training", title: "GRPO", status: .paused)
    }
    func resumeJob(id: String) async throws -> LabJobRecord {
        LabJobRecord(id: id, kind: "grpo_training", title: "GRPO", status: .running)
    }
    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        streams.append((jobId, afterSeq))
        let batch = events.isEmpty ? [] : events.removeFirst()
        return AsyncThrowingStream { continuation in
            batch.forEach { continuation.yield($0) }
            continuation.finish()
        }
    }
    func listVerifiers() async throws -> LabVerifierListResponse {
        if verifierError { throw URLError(.cannotConnectToHost) }
        return LabVerifierListResponse(verifiers: [LabVerifierDescriptor(
            id: "python", available: pythonAvailable, reason: "fixture reason",
            dialect: nil, limits: nil
        )], grpoTrainingAvailable: true)
    }
    func startGrpoTraining(_ request: LabGrpoTrainingRequest) async throws -> LabGrpoTrainingStartResponse {
        requests.append(request)
        let job = LabJobRecord(id: "job-grpo", kind: "grpo_training", title: "GRPO", status: .running)
        return LabGrpoTrainingStartResponse(job: job, jobId: job.id, adapterId: "adapter",
                                            datasetId: "dataset", estimatedMemoryBytes: 100)
    }
}

@MainActor
final class PipGRPOStoreLiveTests: XCTestCase {
    func testSettingsPersistAndResetInIsolatedDefaults() throws {
        let suite = "pip.grpo.tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let store = PipGRPOStore(defaults: defaults)
        store.baseModel = "invented/model"; store.taskFile = "/tmp/invented.json"
        store.verifier = "json"; store.groupSize = 6; store.beta = 0.3
        store.temperature = 0.7; store.maxNewTokens = 64; store.totalSteps = 3
        let restored = PipGRPOStore(defaults: defaults)
        XCTAssertEqual(restored.baseModel, "invented/model")
        XCTAssertEqual(restored.taskFile, "/tmp/invented.json")
        XCTAssertEqual(restored.verifier, "json")
        XCTAssertEqual(restored.groupSize, 6)
        XCTAssertEqual(restored.beta, 0.3)
        XCTAssertEqual(restored.temperature, 0.7)
        XCTAssertEqual(restored.maxNewTokens, 64)
        XCTAssertEqual(restored.totalSteps, 3)
        restored.resetConfiguration()
        let reset = PipGRPOStore(defaults: defaults)
        XCTAssertEqual(reset.baseModel, "")
        XCTAssertEqual(reset.verifier, "math")
        XCTAssertEqual(reset.groupSize, 4)
        XCTAssertEqual(reset.beta, 0.1)
    }

    private func capabilities(supported: Bool) -> LabCapabilities {
        LabCapabilities(activeProvider: "mlx_local", providerKind: "mlx_local",
                        activeModel: "invented/model", mlxInstalled: true,
                        whiteboxSupported: true, loraSupported: true,
                        grpoSupported: supported, provenance: .liveMLX)
    }

    func testUnsupportedCapabilityPreventsStart() async {
        let transport = GRPOTestTransport()
        let store = PipGRPOStore(transport: transport, defaults: nil)
        store.baseModel = "invented/model"; store.taskFile = "/tmp/invented.json"
        store.updateCapabilities(capabilities(supported: false))
        XCTAssertFalse(store.canStart)
        await store.startTraining()
        XCTAssertTrue(transport.requests.isEmpty)
    }

    func testPythonAvailabilityAndRefreshFailureGateStart() async {
        let transport = GRPOTestTransport()
        let store = PipGRPOStore(transport: transport, defaults: nil)
        store.baseModel = "invented/model"; store.taskFile = "/tmp/invented.json"
        store.verifier = "python"
        store.updateCapabilities(capabilities(supported: true))
        XCTAssertFalse(store.canStart)
        await store.refreshVerifiers()
        XCTAssertFalse(store.pythonAvailable)
        XCTAssertEqual(store.pythonReason, "fixture reason")
        XCTAssertFalse(store.canStart)
        transport.pythonAvailable = true
        await store.refreshVerifiers()
        XCTAssertTrue(store.pythonAvailable)
        XCTAssertTrue(store.canStart)
        transport.verifierError = true
        await store.refreshVerifiers()
        XCTAssertFalse(store.pythonAvailable)
        XCTAssertFalse(store.canStart)
        XCTAssertTrue(store.pythonReason.contains("Could not check"))
    }

    func testStartSendsSettingsAndStreamsStatus() async throws {
        let transport = GRPOTestTransport()
        transport.events = [[LabJobEvent(seq: 1, jobId: "job-grpo", event: "paused",
                                         timestampMs: 10, data: ["checkpoint_path": .string("/tmp/ckpt")])]]
        let store = PipGRPOStore(transport: transport, defaults: nil)
        store.baseModel = "invented/model"; store.taskFile = "/tmp/invented.json"
        store.verifier = "json"; store.groupSize = 6; store.beta = 0.3
        store.temperature = 0.7; store.maxNewTokens = 64; store.totalSteps = 3
        store.updateCapabilities(capabilities(supported: true))
        XCTAssertTrue(store.canStart)
        await store.startTraining()
        let request = try XCTUnwrap(transport.requests.first)
        XCTAssertEqual(request.baseModel, "invented/model")
        XCTAssertEqual(request.taskFile, "/tmp/invented.json")
        XCTAssertEqual(request.verifier, "json")
        XCTAssertEqual(request.groupSize, 6)
        XCTAssertEqual(request.beta, 0.3)
        XCTAssertEqual(request.temperature, 0.7)
        XCTAssertEqual(request.maxNewTokens, 64)
        XCTAssertEqual(request.iters, 3)
        XCTAssertEqual(request.maxRolloutTokens, 6 * 64 * 3)
        XCTAssertEqual(store.activeBeta, 0.3)
        for _ in 0..<1000 where store.jobStatus != .paused { await Task.yield() }
        XCTAssertEqual(store.jobStatus, .paused)
        XCTAssertEqual(store.checkpointPath, "/tmp/ckpt")
        await store.resumeTraining()
        XCTAssertEqual(store.jobStatus, .running)
        for _ in 0..<1000 where transport.streams.count < 2 { await Task.yield() }
        XCTAssertEqual(transport.streams.last?.1, 1)
        await store.cancelTraining()
        XCTAssertEqual(transport.cancelled, ["job-grpo"])
        XCTAssertEqual(store.jobStatus, .cancelled)
    }
}
