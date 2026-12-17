// Pip v2 · P4·1 DPO preference capture & live DPO Lab tests.
//
// Evidence label: synthetic_automated. A private `URLProtocol` stub drives the
// loopback client and a hand-written `PipLabsTransport` mock drives
// `PipDPOStore` / `PipChatStore` with synthesized `LabJobEvent`s. No window is
// opened, no daemon is spawned, no GPU / Python / Keychain / network is touched.
// These tests establish decoding, request encoding, store state transitions and
// view wiring — not real-model DPO behavior or any on-screen rendering.

import Foundation
import PipSchema
import SwiftUI
import XCTest

@testable import PipShell

// MARK: - Isolated URLProtocol stub

private struct DPOStubResponse {
    let statusCode: Int
    let json: Any

    init(statusCode: Int = 200, json: Any) {
        self.statusCode = statusCode
        self.json = json
    }
}

private final class DPOStubURLProtocol: URLProtocol {
    static let lock = NSLock()
    static var handler: ((URLRequest, Data?) throws -> DPOStubResponse)?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lock.lock()
        let current = Self.handler
        Self.lock.unlock()
        guard let current else {
            client?.urlProtocol(self, didFailWithError: URLError(.unknown))
            return
        }
        let body = Self.readBody(from: request)
        do {
            let stub = try current(request, body)
            let data = (try? JSONSerialization.data(withJSONObject: stub.json)) ?? Data()
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: stub.statusCode,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}

    private static func readBody(from request: URLRequest) -> Data? {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data.isEmpty ? nil : data
    }
}

// MARK: - Fixtures

private func dpoEncode<T: Encodable>(_ value: T) -> Any {
    let data = (try? ChatJSON.encoder().encode(value)) ?? Data("{}".utf8)
    return (try? JSONSerialization.jsonObject(with: data)) ?? [:]
}

private func dpoPair(_ id: String, held: Bool = false) -> LabPreferencePair {
    LabPreferencePair(
        pairId: id,
        prompt: "prompt \(id)",
        chosen: "chosen \(id)",
        rejected: "rejected \(id)",
        heldOut: held,
        promptTokens: 6,
        chosenTokens: 14,
        rejectedTokens: 9,
        chosenSupervisedTokens: 8,
        rejectedSupervisedTokens: 3,
        templateFamily: "family-a",
        sourceKind: "forked_thread"
    )
}

private func dpoDataset(
    _ id: String,
    name: String? = nil,
    pairCount: Int = 24,
    heldOut: Int = 2,
    redactions: Int = 0,
    pairs: [LabPreferencePair] = []
) -> LabPreferenceDataset {
    LabPreferenceDataset(
        datasetId: id,
        name: name ?? id,
        datasetSha256: String(repeating: "ab", count: 32),
        pairCount: pairCount,
        heldOutCount: heldOut,
        totalCount: pairCount + heldOut,
        redactionCount: redactions,
        pairs: pairs
    )
}

private func dpoJob(_ id: String, _ status: LabJobStatus) -> LabJobRecord {
    LabJobRecord(id: id, kind: "dpo_training", title: "DPO", status: status)
}

private func dpoEvent(
    _ seq: Int,
    _ name: String,
    job: String = "job-dpo",
    _ data: [String: JSONValue] = [:]
) -> LabJobEvent {
    LabJobEvent(seq: seq, jobId: job, event: name, timestampMs: seq * 10, data: data)
}

/// A DPO `step` event as `run_reference_dpo_training` / `run_mlx_dpo_training` emit it.
private func dpoStep(
    _ seq: Int,
    step: Int,
    margin: Double,
    kl: Double? = 0.002,
    peak: Double = 3.5
) -> LabJobEvent {
    var data: [String: JSONValue] = [
        "step": .int(step),
        "total_steps": .int(4),
        "pair_count": .int(2),
        "dpo_loss": .double(0.69 - margin),
        "chosen_reward": .double(margin / 2),
        "rejected_reward": .double(-margin / 2),
        "reward_margin": .double(margin),
        "win_accuracy": .double(1.0),
        "grad_norm": .double(0.5),
        "learning_rate": .double(1e-5),
        "peak_memory_gb": .double(peak),
        "active_memory_gb": .double(2.5),
        "eta_seconds": .double(4.0),
        "progress": .double(Double(step) / 4.0),
        "beta_is_measured_kl": .bool(false),
    ]
    if let kl {
        data["kl_divergence"] = .double(kl)
        data["kl_estimator"] = .string("schulman_k3_nats")
        data["kl_units"] = .string("nats")
    } else {
        data["kl_divergence"] = .null
        data["kl_estimator"] = .string("none")
        data["kl_absent_reason"] = .string("KL estimator disabled for this run")
    }
    return dpoEvent(seq, "step", data)
}

private func dpoReferenceCheck(seq: Int, maxError: Double, within: Bool) -> LabJobEvent {
    dpoEvent(seq, "reference_check", [
        "mode": .string("adapter_off"),
        "pair_count": .int(24),
        "row_count": .int(48),
        "max_abs_error": .double(maxError),
        "mean_abs_error": .double(maxError / 2),
        "tolerance": .double(1e-4),
        "within_tolerance": .bool(within),
        "lora_modules_toggled": .int(32),
    ])
}

private func dpoCaps(dpo: Bool = true) -> LabCapabilities {
    LabCapabilities(
        activeProvider: ChatProviderPreset.mlxLocal.rawValue,
        providerKind: "mlx_local",
        activeModel: "mlx-community/test-4bit",
        mlxInstalled: true,
        whiteboxSupported: true,
        loraSupported: true,
        dpoSupported: dpo,
        provenance: .liveMLX
    )
}

private func dpoWaitUntil(iterations: Int = 5_000, _ condition: @escaping () -> Bool) async -> Bool {
    for _ in 0..<iterations {
        if condition() { return true }
        await Task.yield()
    }
    return condition()
}

// MARK: - Mock transport

private final class MockDPOTransport: PipLabsTransport {
    var caps = dpoCaps()
    var datasets: [LabPreferenceDataset] = [dpoDataset("pref-1")]
    var detail: LabPreferenceDataset?
    var captureResult: LabPreferenceDataset = dpoDataset("pref-1", pairCount: 3)
    var failCapture: Error?
    var failStart: Error?
    var startedJob = dpoJob("job-dpo", .running)

    var captureRequests: [LabPreferenceCaptureRequest] = []
    var trainRequests: [LabDpoTrainingRequest] = []
    var fetches: [String] = []
    var deletes: [String] = []
    var pauses: [String] = []
    var resumes: [String] = []
    var cancels: [String] = []
    var streamCalls: [(jobId: String, afterSeq: Int)] = []
    var scriptedStreams: [[LabJobEvent]] = []

    func fetchCapabilities() async throws -> LabCapabilities { caps }
    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }

    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        cancels.append(id)
        return dpoJob(id, .cancelled)
    }

    func pauseJob(id: String, reason: String?) async throws -> LabJobRecord {
        pauses.append(id)
        return dpoJob(id, .paused)
    }

    func resumeJob(id: String) async throws -> LabJobRecord {
        resumes.append(id)
        return dpoJob(id, .running)
    }

    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        streamCalls.append((jobId, afterSeq))
        let events = scriptedStreams.isEmpty ? [] : scriptedStreams.removeFirst()
        return AsyncThrowingStream { continuation in
            for event in events { continuation.yield(event) }
            continuation.finish()
        }
    }

    func listPreferenceDatasets() async throws -> [LabPreferenceDataset] { datasets }

    func capturePreferencePairs(
        _ request: LabPreferenceCaptureRequest
    ) async throws -> LabPreferenceDataset {
        captureRequests.append(request)
        if let failCapture { throw failCapture }
        return captureResult
    }

    func fetchPreferenceDataset(id: String) async throws -> LabPreferenceDataset {
        fetches.append(id)
        return detail ?? datasets.first { $0.datasetId == id } ?? dpoDataset(id)
    }

    func deletePreferenceDataset(id: String) async throws -> LabPreferenceDeleteResponse {
        deletes.append(id)
        return LabPreferenceDeleteResponse(deleted: id)
    }

    func startDpoTraining(
        _ request: LabDpoTrainingRequest
    ) async throws -> LabDpoTrainingStartResponse {
        trainRequests.append(request)
        if let failStart { throw failStart }
        return LabDpoTrainingStartResponse(
            job: startedJob,
            jobId: "job-dpo",
            adapterId: "dpo_adapter-1",
            datasetId: request.datasetId,
            pairCount: 24
        )
    }
}

private final class DPOFakeSecrets: ChatSecretStoring {
    var secret: String?
    func load() throws -> String? { secret }
    func store(_ secret: String) throws { self.secret = secret }
    func delete() throws { secret = nil }
}

private struct DPOStubFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

// MARK: - Client tests (routes, encoding, decoding)

final class PipDPOLabClientTests: XCTestCase {
    private struct Captured {
        let method: String
        let path: String
        let auth: String?
        let body: [String: Any]?
    }

    private var captured: [Captured] = []

    private func makeClient() -> PipLabsAPIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [DPOStubURLProtocol.self]
        return PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:59998")!,
            token: "tok-dpo",
            session: URLSession(configuration: config)
        )
    }

    private func stub(_ respond: @escaping (Captured) throws -> DPOStubResponse) {
        captured = []
        DPOStubURLProtocol.lock.lock()
        DPOStubURLProtocol.handler = { [unowned self] request, body in
            let json = body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            let item = Captured(
                method: request.httpMethod ?? "",
                path: request.url?.path ?? "",
                auth: request.value(forHTTPHeaderField: "Authorization"),
                body: json
            )
            self.captured.append(item)
            return try respond(item)
        }
        DPOStubURLProtocol.lock.unlock()
    }

    override func tearDown() {
        DPOStubURLProtocol.lock.lock()
        DPOStubURLProtocol.handler = nil
        DPOStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    func testListPreferenceDatasetsDecodesEngineManifest() async throws {
        // Shape of GET /v1/labs/preferences: manifests only, no pair rows.
        stub { _ in
            DPOStubResponse(json: [
                "preference_datasets": [
                    [
                        "dataset_id": "pref_abc",
                        "name": "My pairs",
                        "pair_count": 24,
                        "held_out_count": 2,
                        "total_count": 26,
                        "dataset_sha256": "deadbeef",
                        "redaction_count": 3,
                        "redaction_by_kind": ["token": 3],
                        "firewall_passed": true,
                        "held_out_excluded_from_training": true,
                        "source_kinds": ["forked_thread"],
                    ]
                ]
            ])
        }
        let datasets = try await makeClient().listPreferenceDatasets()
        XCTAssertEqual(captured.last?.method, "GET")
        XCTAssertEqual(captured.last?.path, "/v1/labs/preferences")
        XCTAssertEqual(captured.last?.auth, "Bearer tok-dpo")
        XCTAssertEqual(datasets.map(\.datasetId), ["pref_abc"])
        XCTAssertEqual(datasets.first?.pairCount, 24)
        XCTAssertEqual(datasets.first?.heldOutCount, 2)
        XCTAssertEqual(datasets.first?.redactionByKind["token"], 3)
        XCTAssertTrue(datasets.first?.heldOutExcludedFromTraining ?? false)
        XCTAssertEqual(datasets.first?.splitSummaryLabel, "24 train / 2 held-out (26 total)")
    }

    func testFetchDatasetDecodesNestedProvenancePairRows() async throws {
        stub { _ in
            DPOStubResponse(json: [
                "dataset_id": "pref_abc",
                "pair_count": 1,
                "pairs": [
                    [
                        "pair_id": "pref_abc-1",
                        "prompt": "q",
                        "chosen": "good",
                        "rejected": "bad",
                        "prompt_masked": true,
                        "mask_tokenizer": "byte_tokenizer_v1",
                        "prompt_tokens": 4,
                        "chosen_supervised_tokens": 5,
                        "rejected_supervised_tokens": 4,
                        "provenance": [
                            "template_family": "fam",
                            "task_id": "task-1",
                            "provenance_lineage": "abcdef0123456789abcdef",
                            "capture_source_kind": "forked_thread",
                        ],
                    ]
                ],
                "held_out_pairs": [],
            ])
        }
        let detail = try await makeClient().fetchPreferenceDataset(id: "pref_abc")
        XCTAssertEqual(captured.last?.method, "GET")
        XCTAssertEqual(captured.last?.path, "/v1/labs/preferences/pref_abc")
        let pair = try XCTUnwrap(detail.pairs.first)
        XCTAssertEqual(pair.templateFamily, "fam")
        XCTAssertEqual(pair.taskId, "task-1")
        XCTAssertEqual(pair.sourceKind, "forked_thread")
        XCTAssertEqual(pair.shortLineage, "abcdef012345")
        XCTAssertTrue(pair.promptMasked)
        XCTAssertEqual(pair.chosenSupervisedTokens, 5)
        XCTAssertEqual(detail.displayPairs.map(\.pairId), ["pref_abc-1"])
    }

    func testCaptureFromTurnsEncodesSnakeCaseBody() async throws {
        stub { _ in DPOStubResponse(statusCode: 201, json: dpoEncode(dpoDataset("pref_abc"))) }
        let result = try await makeClient().capturePreferencePairs(
            LabPreferenceCaptureRequest(
                datasetId: "pref_abc",
                name: "Fork pairs",
                captures: [
                    LabPreferenceTurnCapture(
                        chosenTurnId: "turn-a",
                        rejectedTurnId: "turn-b",
                        promptTurnId: "turn-u"
                    )
                ]
            )
        )
        XCTAssertEqual(result.datasetId, "pref_abc")
        XCTAssertEqual(captured.last?.method, "POST")
        XCTAssertEqual(captured.last?.path, "/v1/labs/preferences")
        let body = captured.last?.body
        XCTAssertEqual(body?["dataset_id"] as? String, "pref_abc")
        XCTAssertEqual(body?["name"] as? String, "Fork pairs")
        let captures = body?["captures"] as? [[String: Any]]
        XCTAssertEqual(captures?.first?["chosen_turn_id"] as? String, "turn-a")
        XCTAssertEqual(captures?.first?["rejected_turn_id"] as? String, "turn-b")
        XCTAssertEqual(captures?.first?["prompt_turn_id"] as? String, "turn-u")
        XCTAssertEqual(captures?.first?["source_kind"] as? String, "forked_thread")
        XCTAssertEqual(captures?.first?["held_out"] as? Bool, false)
    }

    func testCaptureExplicitPairAndImportPathEncode() async throws {
        stub { _ in DPOStubResponse(statusCode: 201, json: dpoEncode(dpoDataset("pref_x"))) }
        _ = try await makeClient().capturePreferencePairs(
            LabPreferenceCaptureRequest(
                pairs: [
                    LabPreferencePairInput(
                        prompt: "p", chosen: "c", rejected: "r", heldOut: true)
                ]
            )
        )
        let pairs = captured.last?.body?["pairs"] as? [[String: Any]]
        XCTAssertEqual(pairs?.first?["prompt"] as? String, "p")
        XCTAssertEqual(pairs?.first?["source_kind"] as? String, "compare_run")
        XCTAssertEqual(pairs?.first?["held_out"] as? Bool, true)

        _ = try await makeClient().capturePreferencePairs(
            LabPreferenceCaptureRequest(importPath: "/tmp/pairs.jsonl", importHeldOut: true)
        )
        XCTAssertEqual(captured.last?.body?["import_path"] as? String, "/tmp/pairs.jsonl")
        XCTAssertEqual(captured.last?.body?["import_held_out"] as? Bool, true)
    }

    func testDeletePreferenceDatasetRoute() async throws {
        stub { _ in DPOStubResponse(json: ["deleted": "pref_abc", "dataset_id": "pref_abc"]) }
        let response = try await makeClient().deletePreferenceDataset(id: "pref_abc")
        XCTAssertEqual(captured.last?.method, "DELETE")
        XCTAssertEqual(captured.last?.path, "/v1/labs/preferences/pref_abc")
        XCTAssertEqual(response.deleted, "pref_abc")
        XCTAssertEqual(response.datasetId, "pref_abc")
    }

    func testStartDpoTrainingEncodesObjectiveFieldsAndDecodesResponse() async throws {
        stub { _ in
            DPOStubResponse(statusCode: 202, json: [
                "job": dpoEncode(dpoJob("job-dpo", .running)),
                "job_id": "job-dpo",
                "adapter_id": "dpo_123",
                "dataset_id": "pref_abc",
                "pair_count": 24,
                "estimated_memory_bytes": 5_368_709_120,
            ])
        }
        let response = try await makeClient().startDpoTraining(
            LabDpoTrainingRequest(
                baseModel: "mlx-community/test-4bit",
                datasetId: "pref_abc",
                beta: 0.3,
                labelSmoothing: 0.05,
                referenceMode: "precache",
                klEstimator: "none",
                verifyReference: true,
                maxPromptLength: 256,
                targetModules: ["q_proj", "v_proj"],
                maxSeqLength: 512,
                iters: 20
            )
        )
        XCTAssertEqual(captured.last?.method, "POST")
        XCTAssertEqual(captured.last?.path, "/v1/labs/training/dpo")
        XCTAssertEqual(response.jobId, "job-dpo")
        XCTAssertEqual(response.adapterId, "dpo_123")
        XCTAssertEqual(response.pairCount, 24)
        XCTAssertEqual(response.estimatedMemoryBytes, 5_368_709_120)
        XCTAssertEqual(response.job.status, .running)
        let body = captured.last?.body
        XCTAssertEqual(body?["base_model"] as? String, "mlx-community/test-4bit")
        XCTAssertEqual(body?["dataset_id"] as? String, "pref_abc")
        XCTAssertEqual(body?["beta"] as? Double, 0.3)
        XCTAssertEqual(body?["label_smoothing"] as? Double, 0.05)
        XCTAssertEqual(body?["reference_mode"] as? String, "precache")
        XCTAssertEqual(body?["kl_estimator"] as? String, "none")
        XCTAssertEqual(body?["verify_reference"] as? Bool, true)
        XCTAssertEqual(body?["max_prompt_length"] as? Int, 256)
        XCTAssertEqual(body?["max_seq_length"] as? Int, 512)
        XCTAssertEqual(body?["iters"] as? Int, 20)
        XCTAssertEqual(body?["target_modules"] as? [String], ["q_proj", "v_proj"])
        // The request must satisfy the engine's own max_prompt_length < max_seq_length rule.
        XCTAssertLessThan(
            try XCTUnwrap(body?["max_prompt_length"] as? Int),
            try XCTUnwrap(body?["max_seq_length"] as? Int))
    }

    func testDefaultDpoRequestSatisfiesPromptLengthRule() {
        let request = LabDpoTrainingRequest(baseModel: "m", datasetId: "d")
        XCTAssertLessThan(request.maxPromptLength, request.maxSeqLength)
    }

    func testEngineErrorSurfacesLeakageStatus() async {
        stub { _ in
            DPOStubResponse(statusCode: 409, json: [
                "error": ["code": "held_out_leakage", "message": "item overlaps held-out"]
            ])
        }
        do {
            _ = try await makeClient().capturePreferencePairs(
                LabPreferenceCaptureRequest(
                    pairs: [LabPreferencePairInput(prompt: "p", chosen: "c", rejected: "r")]))
            XCTFail("expected a thrown error for HTTP 409")
        } catch {
            XCTAssertFalse(error.localizedDescription.isEmpty)
        }
    }
}

// MARK: - Metric / reference event parsing

@MainActor
final class PipDPOMetricParsingTests: XCTestCase {
    func testMetricPointFromStepEvent() throws {
        let point = try XCTUnwrap(DPOMetricPoint.from(event: dpoStep(1, step: 2, margin: 0.25)))
        XCTAssertEqual(point.step, 2)
        XCTAssertEqual(point.totalSteps, 4)
        XCTAssertEqual(point.rewardMargin, 0.25, accuracy: 1e-12)
        XCTAssertEqual(point.chosenReward, 0.125, accuracy: 1e-12)
        XCTAssertEqual(point.rejectedReward, -0.125, accuracy: 1e-12)
        XCTAssertEqual(point.winAccuracy, 1.0)
        XCTAssertEqual(point.klDivergence, 0.002)
        XCTAssertEqual(point.klEstimator, "schulman_k3_nats")
        XCTAssertEqual(point.klUnits, "nats")
        XCTAssertNil(point.klAbsentReason)
        XCTAssertEqual(point.peakMemoryGb, 3.5)
        XCTAssertEqual(point.progress, 0.5, accuracy: 1e-12)
    }

    func testAbsentKlIsNilWithReasonNeverFabricated() throws {
        let point = try XCTUnwrap(
            DPOMetricPoint.from(event: dpoStep(1, step: 1, margin: 0.1, kl: nil)))
        XCTAssertNil(point.klDivergence)
        XCTAssertEqual(point.klEstimator, "none")
        XCTAssertEqual(point.klAbsentReason, "KL estimator disabled for this run")
    }

    func testNonStepEventsAndMissingStepYieldNoPoint() {
        XCTAssertNil(DPOMetricPoint.from(event: dpoEvent(1, "checkpoint", ["step": .int(1)])))
        XCTAssertNil(DPOMetricPoint.from(event: dpoEvent(2, "step", ["dpo_loss": .double(0.7)])))
    }

    func testProgressFallsBackToStepOverTotal() throws {
        let event = dpoEvent(1, "step", ["step": .int(1), "total_steps": .int(4)])
        let point = try XCTUnwrap(DPOMetricPoint.from(event: event))
        XCTAssertEqual(point.progress, 0.25, accuracy: 1e-12)
    }

    func testReferenceCheckParsing() throws {
        let ok = try XCTUnwrap(
            DPOReferenceCheck.from(event: dpoReferenceCheck(seq: 1, maxError: 0.0, within: true)))
        XCTAssertEqual(ok.mode, "adapter_off")
        XCTAssertEqual(ok.rowCount, 48)
        XCTAssertEqual(ok.tolerance, 1e-4)
        XCTAssertTrue(ok.withinTolerance)
        XCTAssertEqual(ok.loraModulesToggled, 32)

        let bad = try XCTUnwrap(
            DPOReferenceCheck.from(event: dpoReferenceCheck(seq: 2, maxError: 1.345, within: false)))
        XCTAssertFalse(bad.withinTolerance)
        XCTAssertEqual(bad.maxAbsError, 1.345)

        XCTAssertNil(DPOReferenceCheck.from(event: dpoEvent(3, "step")))
        XCTAssertNil(DPOReferenceCheck.from(event: dpoEvent(4, "reference_check")))
    }

    func testDecimalFormatting() {
        XCTAssertEqual(PipDPOStore.decimal(0.123456789, places: 4), "0.1235")
        XCTAssertEqual(PipDPOStore.decimal(2.0, places: 0), "2")
        XCTAssertEqual(PipDPOStore.decimal(.nan, places: 3), "—")
        XCTAssertEqual(PipDPOStore.decimal(.infinity, places: 3), "—")
    }
}

// MARK: - Store tests (live records + SSE curves, criterion 3)

@MainActor
final class PipDPOStoreTests: XCTestCase {
    private func makeStore(
        _ mock: MockDPOTransport = MockDPOTransport()
    ) -> (PipDPOStore, MockDPOTransport) {
        (PipDPOStore(transport: mock), mock)
    }

    func testWithoutTransportStoreIsSampleFixtureAndRefusesActions() async {
        let store = PipDPOStore()
        XCTAssertEqual(store.provenance, .sampleFixture)
        XCTAssertFalse(store.isConnected)
        XCTAssertFalse(store.canStartTraining)
        XCTAssertFalse(store.canCaptureDraft)
        await store.startTraining()
        XCTAssertNotNil(store.errorMessage)
        XCTAssertNil(store.activeJob)
        await store.refresh()
        XCTAssertEqual(store.provenance, .sampleFixture)
        XCTAssertTrue(store.datasets.isEmpty)
        XCTAssertTrue(store.displayPairs.isEmpty)
    }

    func testRefreshLoadsLiveDatasetsCapabilitiesAndDetail() async {
        let mock = MockDPOTransport()
        mock.datasets = [dpoDataset("pref-1"), dpoDataset("pref-2")]
        mock.detail = dpoDataset("pref-1", pairs: [dpoPair("p1"), dpoPair("p2")])
        let (store, _) = makeStore(mock)
        await store.refresh(fallbackModels: ["fallback/model"])
        XCTAssertEqual(store.provenance, .liveMLX)
        XCTAssertTrue(store.isConnected)
        XCTAssertEqual(store.datasets.map(\.datasetId), ["pref-1", "pref-2"])
        XCTAssertEqual(store.selectedDatasetId, "pref-1")
        XCTAssertEqual(mock.fetches, ["pref-1"])
        XCTAssertEqual(store.displayPairs.map(\.pairId), ["p1", "p2"])
        XCTAssertEqual(store.selectedBaseModel, "mlx-community/test-4bit")
        XCTAssertEqual(store.pairCount, 24)
        XCTAssertTrue(store.canStartTraining)
        XCTAssertTrue(store.datasetSummary.contains("24 train / 2 held-out"))
    }

    func testRefreshDefaultsToLocalMLXWhileChatUsesOllamaAndPreservesManualPick() async {
        let mock = MockDPOTransport()
        let first = "local/first"
        let manual = "local/manual"
        let ollama = "qwen:latest"
        mock.caps = LabCapabilities(
            activeProvider: ChatProviderPreset.localOllama.rawValue,
            providerKind: "ollama",
            activeModel: ollama,
            mlxInstalled: true,
            whiteboxSupported: false,
            loraSupported: false,
            provenance: .liveOllama,
            localMlxModels: [
                LabLocalMLXModel(modelId: first, path: "/disposable/first"),
                LabLocalMLXModel(modelId: manual, path: "/disposable/manual"),
            ]
        )
        let (store, _) = makeStore(mock)
        await store.refresh(fallbackModels: [ollama])
        XCTAssertEqual(store.selectedBaseModel, first)
        XCTAssertEqual(store.candidateModelIds(fallbackModels: [ollama]), [first, manual])

        store.selectedBaseModel = ollama
        await store.refresh()
        XCTAssertEqual(store.selectedBaseModel, first)

        store.selectedBaseModel = manual
        await store.refresh()
        XCTAssertEqual(store.selectedBaseModel, manual)
        XCTAssertFalse(store.verifyReference)
    }

    func testRefreshFailureSurfacesErrorWithoutClearingState() async {
        final class Failing: PipLabsTransport {
            func fetchCapabilities() async throws -> LabCapabilities { throw DPOStubFailure(message: "engine down") }
            func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
            func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }
            func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
                dpoJob(id, .cancelled)
            }
            func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
                AsyncThrowingStream { $0.finish() }
            }
        }
        let store = PipDPOStore(transport: Failing())
        await store.refresh()
        XCTAssertNotNil(store.errorMessage)
    }

    func testCaptureDraftSendsTrimmedPairClearsFormAndReportsFirewall() async {
        let (store, mock) = makeStore()
        mock.captureResult = dpoDataset("pref-new", name: "Fresh", pairCount: 3, redactions: 2)
        store.draftPrompt = "  Explain DPO.  "
        store.draftChosen = " A clear answer. "
        store.draftRejected = " idk "
        store.draftHeldOut = true
        store.newDatasetName = "Fresh"
        XCTAssertTrue(store.canCaptureDraft)

        await store.captureDraftPair()
        let request = mock.captureRequests.first
        XCTAssertEqual(request?.name, "Fresh")
        XCTAssertNil(request?.datasetId)
        XCTAssertEqual(request?.pairs?.count, 1)
        XCTAssertEqual(request?.pairs?.first?.prompt, "Explain DPO.")
        XCTAssertEqual(request?.pairs?.first?.chosen, "A clear answer.")
        XCTAssertEqual(request?.pairs?.first?.rejected, "idk")
        XCTAssertEqual(request?.pairs?.first?.heldOut, true)
        XCTAssertEqual(store.draftPrompt, "")
        XCTAssertEqual(store.draftChosen, "")
        XCTAssertEqual(store.draftRejected, "")
        XCTAssertFalse(store.draftHeldOut)
        XCTAssertEqual(store.selectedDatasetId, "pref-new")
        XCTAssertEqual(store.datasets.first?.datasetId, "pref-new")
        XCTAssertTrue(store.statusMessage?.contains("2 redactions") ?? false)
        // 3 pairs captured: tells the user how many more reach the 20-pair smoke floor.
        XCTAssertTrue(store.statusMessage?.contains("17 more pair(s)") ?? false)
        XCTAssertNil(store.errorMessage)
    }

    func testCaptureDraftAppendsToSelectedDataset() async {
        let (store, mock) = makeStore()
        await store.refresh()
        store.draftPrompt = "p"
        store.draftChosen = "c"
        store.draftRejected = "r"
        await store.captureDraftPair()
        XCTAssertEqual(mock.captureRequests.first?.datasetId, "pref-1")
    }

    func testCaptureRejectionKeepsDraftAndShowsEngineError() async {
        let (store, mock) = makeStore()
        mock.failCapture = DPOStubFailure(message: "held-out leakage: item overlaps held-out")
        store.draftPrompt = "p"
        store.draftChosen = "c"
        store.draftRejected = "r"
        await store.captureDraftPair()
        XCTAssertEqual(store.draftPrompt, "p")
        XCTAssertEqual(store.draftChosen, "c")
        XCTAssertTrue(store.errorMessage?.contains("leakage") ?? false)
        XCTAssertFalse(store.isCapturing)
    }

    func testCapturePairFromTurnsSendsTurnIdsNotText() async {
        let (store, mock) = makeStore()
        let saved = await store.capturePairFromTurns(
            chosenTurnId: "a1", rejectedTurnId: "a2", promptTurnId: "u1")
        XCTAssertTrue(saved)
        let capture = mock.captureRequests.first?.captures?.first
        XCTAssertEqual(capture?.chosenTurnId, "a1")
        XCTAssertEqual(capture?.rejectedTurnId, "a2")
        XCTAssertEqual(capture?.promptTurnId, "u1")
        XCTAssertEqual(capture?.sourceKind, "forked_thread")
        XCTAssertNil(mock.captureRequests.first?.pairs)
    }

    func testCapturePairFromTurnsFailureReturnsFalse() async {
        let (store, mock) = makeStore()
        mock.failCapture = DPOStubFailure(message: "turn has role user")
        let saved = await store.capturePairFromTurns(chosenTurnId: "u1", rejectedTurnId: "a2")
        XCTAssertFalse(saved)
        XCTAssertTrue(store.errorMessage?.contains("turn has role user") ?? false)
    }

    func testImportJSONLRequiresPathAndSendsHeldOutFlag() async {
        let (store, mock) = makeStore()
        await store.importPreferenceJSONL(path: "   ")
        XCTAssertTrue(mock.captureRequests.isEmpty)
        XCTAssertNotNil(store.errorMessage)

        await store.importPreferenceJSONL(path: "/tmp/pairs.jsonl", heldOut: true)
        XCTAssertEqual(mock.captureRequests.first?.importPath, "/tmp/pairs.jsonl")
        XCTAssertEqual(mock.captureRequests.first?.importHeldOut, true)
        XCTAssertEqual(store.importFilePath, "/tmp/pairs.jsonl")
    }

    func testDeleteSelectedDatasetRemovesAndReselects() async {
        let mock = MockDPOTransport()
        mock.datasets = [dpoDataset("pref-1"), dpoDataset("pref-2")]
        let (store, _) = makeStore(mock)
        await store.refresh()
        await store.deleteSelectedDataset()
        XCTAssertEqual(mock.deletes, ["pref-1"])
        XCTAssertEqual(store.datasets.map(\.datasetId), ["pref-2"])
        XCTAssertEqual(store.selectedDatasetId, "pref-2")
    }

    func testStartTrainingSendsConfiguredHyperparametersAndStreamsEvents() async {
        let mock = MockDPOTransport()
        mock.scriptedStreams = [[
            dpoEvent(1, "pairs", [
                "tokenizer_id": .string("byte_tokenizer_v1"),
                "pairs": .array([
                    .object([
                        "pair_id": .string("pair-1"),
                        "prompt_tokens": .int(6),
                        "chosen_tokens": .int(14),
                        "rejected_tokens": .int(9),
                        "chosen_supervised_tokens": .int(8),
                        "rejected_supervised_tokens": .int(3),
                        "prompt_masked": .bool(true),
                    ])
                ]),
            ]),
            dpoReferenceCheck(seq: 2, maxError: 0.0, within: true),
            dpoStep(3, step: 1, margin: -0.02),
            dpoStep(4, step: 2, margin: 0.03),
            dpoStep(5, step: 3, margin: 0.08),
            dpoStep(6, step: 4, margin: 0.13),
            dpoEvent(7, "completed", [
                "result": .object(["adapter_id": .string("dpo_adapter-1")])
            ]),
        ]]
        let (store, _) = makeStore(mock)
        await store.refresh()
        store.beta = 0.3
        store.referenceMode = "precache"
        store.klEstimator = "schulman_k1_nats"
        store.verifyReference = true
        store.totalSteps = 4
        store.maxSeqLength = 512
        store.maxPromptLength = 128
        store.adapterNameDraft = "  Prefer concise  "

        var completed = false
        await store.startTraining(onCompleted: { completed = true })

        let request = mock.trainRequests.first
        XCTAssertEqual(request?.datasetId, "pref-1")
        XCTAssertEqual(request?.baseModel, "mlx-community/test-4bit")
        XCTAssertEqual(request?.beta, 0.3)
        XCTAssertEqual(request?.referenceMode, "precache")
        XCTAssertEqual(request?.klEstimator, "schulman_k1_nats")
        XCTAssertEqual(request?.verifyReference, true)
        XCTAssertEqual(request?.iters, 4)
        XCTAssertEqual(request?.maxSeqLength, 512)
        XCTAssertEqual(request?.maxPromptLength, 128)
        XCTAssertEqual(request?.adapterName, "Prefer concise")
        XCTAssertEqual(request?.targetModules, ["q_proj", "v_proj"])
        XCTAssertLessThan(
            try XCTUnwrap(request?.maxPromptLength), try XCTUnwrap(request?.maxSeqLength))

        let finished = await dpoWaitUntil { store.jobStatus == .completed }
        XCTAssertTrue(finished)
        XCTAssertTrue(completed)
        XCTAssertEqual(mock.streamCalls.first?.jobId, "job-dpo")
        XCTAssertEqual(mock.streamCalls.first?.afterSeq, 0)

        // Live SSE curves: reward margin and KL are exactly what the engine sent.
        XCTAssertEqual(store.metrics.map(\.step), [1, 2, 3, 4])
        XCTAssertEqual(store.metrics.map(\.rewardMargin), [-0.02, 0.03, 0.08, 0.13])
        XCTAssertEqual(store.metrics.compactMap(\.klDivergence), [0.002, 0.002, 0.002, 0.002])
        XCTAssertEqual(store.initialRewardMargin, -0.02)
        XCTAssertEqual(try XCTUnwrap(store.rewardMarginDelta), 0.15, accuracy: 1e-12)
        XCTAssertTrue(store.rewardMarginImproved)
        XCTAssertEqual(store.progressFraction, 1.0, accuracy: 1e-12)
        XCTAssertEqual(store.peakMemoryGb, 3.5)
        XCTAssertEqual(store.lastCompletedAdapterId, "dpo_adapter-1")
        XCTAssertEqual(store.activeAdapterId, "dpo_adapter-1")
        // Live masks arrive from the MLX tokenizer, not the sample fixture.
        XCTAssertEqual(store.liveTokenizerId, "byte_tokenizer_v1")
        XCTAssertEqual(store.livePairStats.map(\.pairId), ["pair-1"])
        XCTAssertEqual(store.livePairStats.first?.chosenSupervisedTokens, 8)
        XCTAssertTrue(store.livePairStats.first?.promptMasked ?? false)
        // Reference parity surfaced as a measured value, not assumed.
        XCTAssertEqual(store.referenceCheck?.withinTolerance, true)
        XCTAssertTrue(store.referenceSummary.contains("within"))
        XCTAssertTrue(store.klStatusSummary.contains("KL measured (schulman_k3_nats)"))
        XCTAssertTrue(store.klStatusSummary.contains("nats"))
        XCTAssertNil(store.errorMessage)
    }

    func testKlAbsentSummaryNeverClaimsMeasurementOrBeta() {
        let store = PipDPOStore()
        XCTAssertTrue(store.klStatusSummary.contains("KL not measured"))
        store.applyJobEvent(dpoStep(1, step: 1, margin: 0.1, kl: nil))
        XCTAssertTrue(store.klStatusSummary.contains("KL not measured"))
        XCTAssertTrue(store.klStatusSummary.contains("KL estimator disabled for this run"))
        XCTAssertFalse(store.klStatusSummary.contains("KL measured"))
        XCTAssertNil(store.latestMetric?.klDivergence)
    }

    func testReferenceSummaryWithoutCheckSaysNotMeasuredAndFailureIsFlagged() {
        let store = PipDPOStore()
        XCTAssertTrue(store.referenceSummary.contains("has not been measured"))
        store.applyJobEvent(dpoReferenceCheck(seq: 1, maxError: 1.345, within: false))
        XCTAssertTrue(store.referenceSummary.contains("OUTSIDE"))
        XCTAssertNotNil(store.errorMessage)
    }

    func testRewardMarginDeltaNeedsTwoPointsAndDetectsRegression() {
        let store = PipDPOStore()
        XCTAssertNil(store.rewardMarginDelta)
        XCTAssertFalse(store.rewardMarginImproved)
        store.applyJobEvent(dpoStep(1, step: 1, margin: 0.2))
        XCTAssertNil(store.rewardMarginDelta)
        store.applyJobEvent(dpoStep(2, step: 2, margin: 0.1))
        XCTAssertEqual(try XCTUnwrap(store.rewardMarginDelta), -0.1, accuracy: 1e-12)
        XCTAssertFalse(store.rewardMarginImproved)
    }

    func testRepeatedStepReplacesInsteadOfDuplicating() {
        let store = PipDPOStore()
        store.applyJobEvent(dpoStep(1, step: 1, margin: 0.1))
        store.applyJobEvent(dpoStep(2, step: 1, margin: 0.4))
        XCTAssertEqual(store.metrics.count, 1)
        XCTAssertEqual(store.metrics.first?.rewardMargin, 0.4)
    }

    func testResumedEventReturnsToRunningWithStatusLine() {
        let store = PipDPOStore()
        store.applyJobEvent(dpoEvent(1, "paused", ["checkpoint_path": .string("/ckpt")]))
        XCTAssertEqual(store.jobStatus, .paused)
        store.applyJobEvent(dpoEvent(2, "resumed", ["step": .int(4)]))
        XCTAssertEqual(store.jobStatus, .running)
        XCTAssertEqual(store.currentStep, 4)
        XCTAssertTrue(store.statusMessage?.contains("step 4") ?? false)
    }

    func testTerminalEventsSetStatus() {
        let store = PipDPOStore()
        store.applyJobEvent(dpoEvent(1, "paused", ["checkpoint_path": .string("/ckpt")]))
        XCTAssertEqual(store.jobStatus, .paused)
        XCTAssertTrue(store.isPaused)
        XCTAssertEqual(store.lastCheckpointPath, "/ckpt")
        store.applyJobEvent(dpoEvent(2, "cancelled"))
        XCTAssertEqual(store.jobStatus, .cancelled)
        store.applyJobEvent(dpoEvent(3, "failed", ["error": .string("OOM guard tripped")]))
        XCTAssertEqual(store.jobStatus, .failed)
        XCTAssertEqual(store.errorMessage, "OOM guard tripped")
    }

    func testPauseResumeCancelDriveTransportAndResumeFromLastSeq() async {
        let mock = MockDPOTransport()
        mock.scriptedStreams = [
            [dpoStep(1, step: 1, margin: 0.01), dpoStep(2, step: 2, margin: 0.02),
             dpoEvent(3, "paused", ["step": .int(2), "checkpoint_path": .string("/ckpt")])],
            [dpoEvent(4, "resumed", ["step": .int(2)]), dpoStep(5, step: 3, margin: 0.03)],
        ]
        let (store, _) = makeStore(mock)
        await store.refresh()
        await store.startTraining()
        let paused = await dpoWaitUntil { store.jobStatus == .paused }
        XCTAssertTrue(paused)

        await store.pauseTraining()
        XCTAssertEqual(mock.pauses, ["job-dpo"])
        XCTAssertEqual(store.jobStatus, .paused)

        await store.resumeTraining()
        XCTAssertEqual(mock.resumes, ["job-dpo"])
        // Resume continues the SSE stream after the last seen event, no replay.
        let reopened = await dpoWaitUntil { mock.streamCalls.count == 2 }
        XCTAssertTrue(reopened)
        XCTAssertEqual(mock.streamCalls.last?.afterSeq, 3)
        let advanced = await dpoWaitUntil { store.currentStep == 3 }
        XCTAssertTrue(advanced)
        XCTAssertEqual(store.metrics.map(\.step), [1, 2, 3])

        await store.cancelTraining()
        XCTAssertEqual(mock.cancels, ["job-dpo"])
        XCTAssertEqual(store.jobStatus, .cancelled)
    }

    func testStartTrainingFailureSurfacesErrorAndLeavesNoJob() async {
        let mock = MockDPOTransport()
        mock.failStart = DPOStubFailure(message: "memory lease denied")
        let (store, _) = makeStore(mock)
        await store.refresh()
        await store.startTraining()
        XCTAssertTrue(store.errorMessage?.contains("memory lease denied") ?? false)
        XCTAssertNil(store.activeJob)
        XCTAssertFalse(store.isStartingJob)
        XCTAssertTrue(store.metrics.isEmpty)
    }

    func testStartTrainingNeedsModelAndDataset() async {
        let mock = MockDPOTransport()
        mock.datasets = []
        let (store, _) = makeStore(mock)
        await store.refresh()
        XCTAssertFalse(store.canStartTraining)
        await store.startTraining()
        XCTAssertTrue(mock.trainRequests.isEmpty)
        XCTAssertNotNil(store.errorMessage)
    }

    func testTargetModuleToggleKeepsAtLeastOne() {
        let store = PipDPOStore()
        store.targetModules = ["q_proj"]
        store.toggleTargetModule("q_proj")
        XCTAssertEqual(store.targetModules, ["q_proj"])
        store.toggleTargetModule("v_proj")
        XCTAssertEqual(store.targetModules, ["q_proj", "v_proj"])
        store.toggleTargetModule("q_proj")
        XCTAssertEqual(store.targetModules, ["v_proj"])
    }

    func testDetachingTransportFallsBackToSampleFixture() async {
        let (store, _) = makeStore()
        await store.refresh()
        XCTAssertEqual(store.provenance, .liveMLX)
        store.attachTransport(nil, fallbackModels: ["fallback/model"])
        XCTAssertEqual(store.provenance, .sampleFixture)
        XCTAssertFalse(store.isConnected)
        XCTAssertTrue(store.datasets.isEmpty)
        XCTAssertEqual(store.selectedBaseModel, "mlx-community/test-4bit")
    }

    func testCapabilityDpoUnsupportedStillSurfacesProvenanceOnly() {
        let store = PipDPOStore()
        store.updateCapabilities(dpoCaps(dpo: false))
        XCTAssertEqual(store.capabilities?.dpoSupported, false)
        XCTAssertEqual(store.provenance, .liveMLX)
    }
}

// MARK: - Chat store "Prefer A / Prefer B" hand-off

@MainActor
final class PipChatPreferenceCaptureTests: XCTestCase {
    private func makeChat(_ mock: MockDPOTransport) -> PipChatStore {
        PipChatStore(transport: nil, labsTransport: mock, secrets: DPOFakeSecrets())
    }

    func testCandidateToggleAndClear() {
        let chat = makeChat(MockDPOTransport())
        XCTAssertNil(chat.preferenceCandidateTurnId)
        chat.togglePreferenceCandidate(turnId: "a1")
        XCTAssertEqual(chat.preferenceCandidateTurnId, "a1")
        chat.togglePreferenceCandidate(turnId: "a2")  // switching candidates
        XCTAssertEqual(chat.preferenceCandidateTurnId, "a2")
        chat.togglePreferenceCandidate(turnId: "a2")  // toggling the same turn clears it
        XCTAssertNil(chat.preferenceCandidateTurnId)
        chat.togglePreferenceCandidate(turnId: "a3")
        chat.clearPreferenceCandidate()
        XCTAssertNil(chat.preferenceCandidateTurnId)
        XCTAssertNil(chat.preferenceCandidateSummary)  // no selected thread
    }

    func testSavePreferencePairSuccessClearsCandidateAndReportsStatus() async {
        let mock = MockDPOTransport()
        let chat = makeChat(mock)
        chat.togglePreferenceCandidate(turnId: "a1")
        let saved = await chat.savePreferencePair(chosenTurnId: "a1", rejectedTurnId: "a2")
        XCTAssertTrue(saved)
        XCTAssertNil(chat.preferenceCandidateTurnId)
        XCTAssertFalse(chat.preferenceStatusIsError)
        XCTAssertNotNil(chat.preferenceStatusMessage)
        let capture = mock.captureRequests.first?.captures?.first
        XCTAssertEqual(capture?.chosenTurnId, "a1")
        XCTAssertEqual(capture?.rejectedTurnId, "a2")
        // The shared DPO store now holds the freshly captured live dataset.
        XCTAssertEqual(chat.dpoStore.selectedDatasetId, mock.captureResult.datasetId)

        chat.dismissPreferenceStatus()
        XCTAssertNil(chat.preferenceStatusMessage)
    }

    func testSavePreferencePairFailureKeepsCandidateAndFlagsError() async {
        let mock = MockDPOTransport()
        mock.failCapture = DPOStubFailure(message: "chosen and rejected are identical")
        let chat = makeChat(mock)
        chat.togglePreferenceCandidate(turnId: "a1")
        let saved = await chat.savePreferencePair(chosenTurnId: "a1", rejectedTurnId: "a1")
        XCTAssertFalse(saved)
        XCTAssertEqual(chat.preferenceCandidateTurnId, "a1")
        XCTAssertTrue(chat.preferenceStatusIsError)
        XCTAssertTrue(chat.preferenceStatusMessage?.contains("chosen and rejected are identical") ?? false)
    }

    func testDetachingLabsTransportClearsCandidate() {
        let chat = makeChat(MockDPOTransport())
        chat.togglePreferenceCandidate(turnId: "a1")
        chat.attachLabsTransport(nil)
        XCTAssertNil(chat.preferenceCandidateTurnId)
        XCTAssertEqual(chat.dpoStore.provenance, .sampleFixture)
    }
}

// MARK: - View wiring (no window, no rendering)

@MainActor
final class PipDPOLabViewWiringTests: XCTestCase {
    func testViewsAcceptLiveStoreAndDefaultToSampleFixtureWhenNil() {
        let store = PipDPOStore(transport: MockDPOTransport())
        let live = DPOLabView(liveStore: store)
        XCTAssertTrue(live.liveStore === store)
        let sample = DPOLabView()
        XCTAssertNil(sample.liveStore)

        XCTAssertTrue(DPOObjectiveCardView(beta: 0.1, liveStore: store).liveStore === store)
        XCTAssertNil(DPOObjectiveCardView(beta: 0.1).liveStore)
        XCTAssertTrue(PreferencePairInspectorView(liveStore: store).liveStore === store)
        XCTAssertNil(PreferencePairInspectorView().liveStore)
    }

    func testSampleFixtureViewsKeepTheirOriginalPublicSurface() {
        XCTAssertEqual(DPOLabView.owningTicket, DPOLabRegistration.owningTicket)
        XCTAssertEqual(DPOLabView.disclosureLevel, DPOLabRegistration.disclosureLevel)
        let sample = DPOLabView(beta: 0.25)
        XCTAssertEqual(sample.beta, 0.25)
        XCTAssertTrue(sample.pairs.isEmpty)
    }

    func testReferenceIdentityUsesSampleFieldsOnlyInSampleMode() async {
        let fixture = DPOFrozenReferenceSnapshot(
            checkpointID: "sample-model",
            revision: "sample-revision",
            weightsSHA256: "sample-weights",
            tokenizerID: "sample-tokenizer",
            datasetSHA256: "sample-data"
        )
        let mock = MockDPOTransport()
        let datasetHash = String(repeating: "ab", count: 32)
        mock.datasets = [LabPreferenceDataset(
            datasetId: "pref-1",
            datasetSha256: datasetHash,
            firewallManifestId: "split-firewall-id"
        )]
        let store = PipDPOStore(transport: mock)
        let live = DPOLabView(reference: fixture, liveStore: store)
        XCTAssertTrue(live.referenceIdentitySummary.contains("base_model unavailable"))
        XCTAssertTrue(live.referenceIdentitySummary.contains("dataset_sha256 unavailable"))

        await store.refresh()
        let summary = live.referenceIdentitySummary
        XCTAssertTrue(summary.contains("base_model mlx-community/test-4bit"))
        XCTAssertTrue(summary.contains("base_weights_sha256 unavailable"))
        XCTAssertTrue(summary.contains("tokenizer_id unavailable"))
        XCTAssertTrue(summary.contains("dataset_sha256 \(datasetHash)"))
        XCTAssertFalse(summary.contains("split-firewall-id"))
        XCTAssertFalse(summary.contains("sample-"))
        XCTAssertEqual(DPOLabView(reference: fixture).referenceIdentitySummary, fixture.summary)
    }

    func testReferenceIdentityUsesJobMetadataAfterTheDraftChanges() async {
        let mock = MockDPOTransport()
        let jobHash = String(repeating: "cd", count: 32)
        mock.startedJob = LabJobRecord(
            id: "job-dpo", kind: "dpo_training", title: "DPO", status: .running,
            modelId: "local/run-model",
            metadata: ["dataset_sha256": .string(jobHash), "reference_mode": .string("precache")]
        )
        let store = PipDPOStore(transport: mock)
        await store.refresh()
        await store.startTraining()
        store.applyJobEvent(dpoEvent(1, "pairs", ["tokenizer_id": .string("run-tokenizer")]))
        store.selectedBaseModel = "local/next-model"
        store.referenceMode = "adapter_off"

        let summary = DPOLabView(liveStore: store).referenceIdentitySummary
        XCTAssertTrue(summary.contains("base_model local/run-model"))
        XCTAssertTrue(summary.contains("dataset_sha256 \(jobHash)"))
        XCTAssertTrue(summary.contains("tokenizer_id run-tokenizer"))
        XCTAssertTrue(summary.contains("reference_mode precache"))
        XCTAssertTrue(store.referenceSummary.contains("(precache)"))
        XCTAssertFalse(summary.contains("local/next-model"))
    }

    func testEnvironmentKeyDefaultsToNil() {
        let values = EnvironmentValues()
        XCTAssertNil(values.pipDPOStore)
        var injected = EnvironmentValues()
        let store = PipDPOStore()
        injected.pipDPOStore = store
        XCTAssertTrue(injected.pipDPOStore === store)
    }

    func testLiveStoreDrivesViewInputsWithoutSampleLockIn() async {
        let mock = MockDPOTransport()
        mock.detail = dpoDataset("pref-1", pairs: [dpoPair("p1")])
        let store = PipDPOStore(transport: mock)
        await store.refresh()
        store.applyJobEvent(dpoStep(1, step: 1, margin: 0.1))
        store.applyJobEvent(dpoStep(2, step: 2, margin: 0.2))
        // What the live panels read: real pairs, real curves, a real KL line.
        XCTAssertEqual(store.displayPairs.map(\.pairId), ["p1"])
        XCTAssertEqual(store.metrics.count, 2)
        XCTAssertTrue(store.klStatusSummary.contains("KL measured"))
        // Constructing the view over a live store must not require sample pairs.
        let view = DPOLabView(pairs: [], liveStore: store)
        XCTAssertTrue(view.pairs.isEmpty)
        XCTAssertTrue(view.liveStore?.displayPairs.count == 1)
    }
}
