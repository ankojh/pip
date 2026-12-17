// Pip v2 · P4·3 Live Paired Compare, MLX Lessons & Human-Gated Promotion Tests.
//
// Exercises Codable snake_case wire decoding, `PipComparePromotionStore` offline/
// sync/SSE/lesson/promotion/rollback flows, and immediate `PipChatStore` runtime
// synchronization using deterministic in-memory fake transports (no Python daemon,
// socket, model weights, or Keychain entries are touched).

import Foundation
import PipSchema
import XCTest
@testable import PipShell

// MARK: - In-Memory Test Fakes

private final class ComparePromotionSecrets: ChatSecretStoring {
    var secret: String?
    func load() throws -> String? { secret }
    func store(_ secret: String) throws { self.secret = secret }
    func delete() throws { secret = nil }
}

private final class ComparePromotionChatTransport: PipChatTransport {
    var healthResponse = ChatHealth(status: "ok", model: "qwen-base-1.5b", modelCount: 2)
    var config = ChatRuntimeConfig(
        providerPreset: .localOllama,
        defaultModel: "qwen-base-1.5b",
        reasoningEffort: .off,
        temperature: 0.7,
        topP: 1.0,
        maxTokens: 1024
    )
    var models: [String] = ["qwen-base-1.5b", "qwen-mlx-3b"]
    var threads: [ChatThread] = []
    var details: [String: ChatThreadDetail] = [:]
    var updatedRagConfigs: [(id: String, config: ThreadRagConfig)] = []

    func health() async throws -> ChatHealth { healthResponse }
    func listModels() async throws -> ChatModelsResponse {
        ChatModelsResponse(
            models: models,
            preset: config.providerPreset.rawValue,
            baseUrl: config.baseUrl,
            model: config.defaultModel
        )
    }
    func fetchConfig() async throws -> ChatRuntimeConfig { config }
    func saveConfig(_ config: ChatRuntimeConfig) async throws -> ChatRuntimeConfig {
        self.config = config
        return config
    }
    func listTools() async throws -> [ChatToolDefinition] { [] }
    func updateToolPolicy(
        toolName: String,
        policy: ChatToolPolicy
    ) async throws -> [ChatToolDefinition] { [] }
    func listThreads(search: String?) async throws -> [ChatThread] { threads }
    func loadThread(id: String) async throws -> ChatThreadDetail {
        details[id] ?? ChatThreadDetail(thread: ChatThread(id: id, title: "Thread", workspacePath: "/tmp"))
    }
    func exportThread(id: String, format: String) async throws -> Data { Data() }
    func createThread(_ request: ChatThreadCreateRequest) async throws -> ChatThread {
        let t = ChatThread(id: "t-created", title: request.title, workspacePath: request.workspacePath ?? "/tmp")
        threads.insert(t, at: 0)
        details[t.id] = ChatThreadDetail(thread: t, turns: [])
        return t
    }
    func patchThread(id: String, request: ChatThreadPatchRequest) async throws -> ChatThread {
        let existing = details[id]?.thread ?? ChatThread(id: id, title: "Thread", workspacePath: "/tmp")
        let rag = request.ragConfig ?? existing.ragConfig
        let updated = ChatThread(
            id: existing.id,
            title: request.title ?? existing.title,
            workspacePath: request.workspacePath ?? existing.workspacePath,
            modelId: request.modelId ?? existing.modelId,
            providerPreset: existing.providerPreset,
            systemPrompt: request.systemPrompt ?? existing.systemPrompt,
            reasoningEffort: (request.reasoningEffort ?? existing.reasoningEffortValue).rawValue,
            createdAtMs: existing.createdAtMs,
            updatedAtMs: existing.updatedAtMs + 1,
            turnCount: existing.turnCount,
            toolCallCount: existing.toolCallCount,
            ragCollectionId: rag.enabled ? rag.collectionId : nil,
            ragConfig: rag
        )
        details[id]?.thread = updated
        if let idx = threads.firstIndex(where: { $0.id == id }) {
            threads[idx] = updated
        }
        return updated
    }
    func updateThreadRag(id: String, config: ThreadRagConfig) async throws -> ChatThread {
        updatedRagConfigs.append((id: id, config: config))
        return try await patchThread(id: id, request: ChatThreadPatchRequest(ragConfig: config))
    }
    func deleteThread(id: String) async throws {
        threads.removeAll { $0.id == id }
        details[id] = nil
    }
    func forkThread(id: String, fromTurnId: String) async throws -> ChatThread {
        details[id]?.thread ?? ChatThread(id: id, title: "Fork", workspacePath: "/tmp")
    }
    func streamMessage(
        threadId: String,
        request: ChatSendMessageRequest
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
    func approve(runId: String, toolCallId: String, decision: ChatApprovalDecision) async throws {}
    func cancel(runId: String) async throws {}
}

private final class ComparePromotionLabsTransport: PipLabsTransport {
    var capabilitiesResponse = LabCapabilities(
        activeProvider: "mlx_local",
        providerKind: "mlx_local",
        activeModel: "qwen-mlx-3b",
        loadedMlxModel: "qwen-mlx-3b",
        mlxInstalled: true,
        whiteboxSupported: true,
        loraSupported: true,
        provenance: .liveMLX
    )

    var evaluationsById: [String: LabCompareEvaluationRecord] = [:]
    var evaluationSummaries: [LabCompareEvaluationSummary] = []
    var startCompareRequests: [LabCompareRunRequest] = []
    var nextStartResponse: LabCompareRunStartResponse?
    var streamedJobEvents: [LabJobEvent] = []
    var cancelledJobs: [(id: String, reason: String?)] = []

    var lessonCatalogResponse = LabLessonCatalogResponse(lessons: [], defaultModelId: "qwen-mlx-3b")
    var lessonRequests: [LabLessonRunRequest] = []
    var lessonRunHandler: ((LabLessonRunRequest) throws -> LabLessonRunResult)?

    var profilesResponse = LabProfilesResponse()
    var promoteRequests: [LabPromoteProfileRequest] = []
    var promoteHandler: ((LabPromoteProfileRequest) throws -> LabPromoteProfileResponse)?
    var rollbackRequests: [LabRollbackProfileRequest] = []
    var rollbackHandler: ((LabRollbackProfileRequest) throws -> LabRollbackProfileResponse)?

    func fetchCapabilities() async throws -> LabCapabilities { capabilitiesResponse }
    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }
    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        cancelledJobs.append((id: id, reason: reason))
        return LabJobRecord(id: id, kind: "paired_compare", title: "Compare", status: .cancelled)
    }

    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        let events = streamedJobEvents
        return AsyncThrowingStream { continuation in
            for ev in events {
                continuation.yield(ev)
            }
            continuation.finish()
        }
    }

    func startCompareRun(_ request: LabCompareRunRequest) async throws -> LabCompareRunStartResponse {
        startCompareRequests.append(request)
        if let response = nextStartResponse {
            return response
        }
        throw PipChatAPIError.http(status: 500, code: "no_stub", message: "No compare stub configured")
    }

    func listCompareEvaluations(split: String?) async throws -> LabCompareEvaluationListResponse {
        let filtered = split == nil
            ? evaluationSummaries
            : evaluationSummaries.filter { $0.split == split }
        return LabCompareEvaluationListResponse(evaluations: filtered, count: filtered.count)
    }

    func fetchCompareEvaluation(id: String) async throws -> LabCompareEvaluationRecord {
        if let rec = evaluationsById[id] {
            return rec
        }
        throw PipChatAPIError.http(status: 404, code: "evaluation_not_found", message: "Not found")
    }

    func listLessons(modelId: String?) async throws -> LabLessonCatalogResponse {
        lessonCatalogResponse
    }

    func runLesson(_ request: LabLessonRunRequest) async throws -> LabLessonRunResult {
        lessonRequests.append(request)
        if let handler = lessonRunHandler {
            return try handler(request)
        }
        throw PipChatAPIError.http(status: 503, code: "mlx_unavailable", message: "MLX unavailable")
    }

    func fetchProfiles(profileName: String) async throws -> LabProfilesResponse {
        profilesResponse
    }

    func promoteProfile(_ request: LabPromoteProfileRequest) async throws -> LabPromoteProfileResponse {
        promoteRequests.append(request)
        if let handler = promoteHandler {
            return try handler(request)
        }
        throw PipChatAPIError.http(status: 403, code: "promotion_gate_rejected", message: "Rejected")
    }

    func rollbackProfile(_ request: LabRollbackProfileRequest) async throws -> LabRollbackProfileResponse {
        rollbackRequests.append(request)
        if let handler = rollbackHandler {
            return try handler(request)
        }
        throw PipChatAPIError.http(status: 409, code: "no_ancestor_available", message: "No ancestor")
    }
}

// MARK: - Fixture Builders

private func makeSampleEvaluation(
    id: String = "eval_heldout_01",
    status: String = "completed",
    split: String = "held_out",
    provenance: String = "live_mlx",
    provenanceLabel: String = "Live MLX Run",
    verdict: String = "improved",
    artifactSha: String = String(repeating: "a", count: 64)
) -> LabCompareEvaluationRecord {
    let summary = LabCompareStatisticalSummary(
        totalItems: 2,
        armAPassRate: 0.0,
        armBPassRate: 1.0,
        armAMeanScore: 0.0,
        armBMeanScore: 1.0,
        meanScoreDelta: 1.0,
        wins: 2,
        ties: 0,
        losses: 0,
        armAMeanTtftMs: 12.0,
        armBMeanTtftMs: 14.0,
        armAMeanTotalMs: 55.0,
        armBMeanTotalMs: 62.0,
        meanLatencyDeltaMs: 7.0,
        meanTokenDelta: 3.0,
        signTestPValue: 0.5,
        ci95Low: 1.0,
        ci95High: 1.0,
        verdict: verdict,
        verdictReason: "Arm B improved by +1.000 (0% -> 100%, 2W / 0T / 0L)."
    )
    let item1 = LabCompareItemResult(
        itemId: "item_1",
        prompt: "What is 17 * 23?",
        seed: 42,
        verifierKind: "math",
        armA: LabCompareArmOutcome(
            output: "390",
            passed: false,
            score: 0.0,
            verifierDetail: "mismatch",
            ttftMs: 12.0,
            totalMs: 55.0,
            promptTokens: 8,
            completionTokens: 4,
            ragCitationsCount: 0,
            provenance: provenance
        ),
        armB: LabCompareArmOutcome(
            output: "391",
            passed: true,
            score: 1.0,
            verifierDetail: "exact math match",
            ttftMs: 14.0,
            totalMs: 62.0,
            promptTokens: 12,
            completionTokens: 7,
            ragCitationsCount: 2,
            provenance: provenance
        ),
        scoreDelta: 1.0,
        latencyDeltaMs: 7.0,
        tokenDelta: 3,
        winner: "arm_b"
    )
    let item2 = LabCompareItemResult(
        itemId: "item_2",
        prompt: "Capital of France?",
        seed: 43,
        verifierKind: "contains",
        armA: LabCompareArmOutcome(
            output: "Lyon",
            passed: false,
            score: 0.0,
            verifierDetail: "missing substring",
            ttftMs: 12.0,
            totalMs: 55.0,
            promptTokens: 6,
            completionTokens: 4,
            ragCitationsCount: 0,
            provenance: provenance
        ),
        armB: LabCompareArmOutcome(
            output: "Paris",
            passed: true,
            score: 1.0,
            verifierDetail: "matched substring",
            ttftMs: 14.0,
            totalMs: 62.0,
            promptTokens: 10,
            completionTokens: 7,
            ragCitationsCount: 1,
            provenance: provenance
        ),
        scoreDelta: 1.0,
        latencyDeltaMs: 7.0,
        tokenDelta: 3,
        winner: "arm_b"
    )
    return LabCompareEvaluationRecord(
        schemaVersion: "p4.3.compare_evaluation.v1",
        evaluationId: id,
        title: "Held-Out RAG Compare",
        status: status,
        split: split,
        provenance: provenance,
        provenanceLabel: provenanceLabel,
        datasetSha256: String(repeating: "b", count: 64),
        modelId: "qwen-mlx-3b",
        seed: 42,
        armAConfig: LabCompareArmConfig(armId: "arm_a", label: "Base", kind: "base", modelId: "qwen-mlx-3b"),
        armBConfig: LabCompareArmConfig(
            armId: "arm_b",
            label: "Base + RAG",
            kind: "rag",
            modelId: "qwen-mlx-3b",
            ragCollectionId: "col_docs"
        ),
        items: status == "completed" ? [item1, item2] : [],
        summary: status == "completed" ? summary : nil,
        createdAtMs: 1_700_000_000_000,
        completedAtMs: status == "completed" ? 1_700_000_001_000 : nil,
        elapsedMs: status == "completed" ? 1000.0 : 0.0,
        jobId: "job_cmp_1",
        artifactSha256: artifactSha
    )
}

private func makeSummary(from record: LabCompareEvaluationRecord) -> LabCompareEvaluationSummary {
    LabCompareEvaluationSummary(
        evaluationId: record.evaluationId,
        title: record.title,
        status: record.status,
        split: record.split,
        provenance: record.provenance,
        provenanceLabel: record.provenanceLabel,
        datasetSha256: record.datasetSha256,
        modelId: record.modelId,
        seed: record.seed,
        armALabel: record.armAConfig.label,
        armBLabel: record.armBConfig.label,
        armAConfig: record.armAConfig,
        armBConfig: record.armBConfig,
        itemCount: record.items.count,
        summary: record.summary,
        createdAtMs: record.createdAtMs,
        completedAtMs: record.completedAtMs,
        elapsedMs: record.elapsedMs,
        jobId: record.jobId,
        error: record.error,
        artifactSha256: record.artifactSha256
    )
}

// MARK: - 1. Codable Snake-Case & Round-Trip Tests

@MainActor
final class PipComparePromotionLiveTests: XCTestCase {
    func testCompareEvaluationRecordSnakeCaseDecodingAndRoundTrip() throws {
        let json = """
        {
          "schema_version": "p4.3.compare_evaluation.v1",
          "evaluation_id": "eval_abc123",
          "title": "Base vs Base + RAG",
          "status": "completed",
          "split": "held_out",
          "provenance": "live_mlx",
          "provenance_label": "Live MLX Run",
          "dataset_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
          "model_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
          "seed": 42,
          "arm_a_config": {
            "arm_id": "arm_a",
            "label": "Base Model",
            "kind": "base",
            "model_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
            "adapter_scale": 0.0,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 128
          },
          "arm_b_config": {
            "arm_id": "arm_b",
            "label": "Base + RAG (docs)",
            "kind": "rag",
            "model_id": "mlx-community/Qwen2.5-3B-Instruct-4bit",
            "rag_collection_id": "col_docs",
            "rag_top_k": 5,
            "rag_rrf_alpha": 0.5,
            "rag_rrf_k": 60,
            "rag_allow_lexical_only": true,
            "adapter_scale": 1.0,
            "temperature": 0.1,
            "top_p": 0.95,
            "max_tokens": 256
          },
          "items": [
            {
              "item_id": "item_001",
              "prompt": "What is 17 * 23?",
              "seed": 42,
              "verifier_kind": "math",
              "arm_a": {
                "output": "390",
                "passed": false,
                "score": 0.0,
                "verifier_detail": "wrong",
                "ttft_ms": 11.5,
                "total_ms": 42.2,
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "rag_citations_count": 0,
                "provenance": "live_mlx"
              },
              "arm_b": {
                "output": "391",
                "passed": true,
                "score": 1.0,
                "verifier_detail": "exact match",
                "ttft_ms": 14.0,
                "total_ms": 49.5,
                "prompt_tokens": 22,
                "completion_tokens": 4,
                "rag_citations_count": 3,
                "provenance": "live_mlx"
              },
              "score_delta": 1.0,
              "latency_delta_ms": 7.3,
              "token_delta": 1,
              "winner": "arm_b"
            }
          ],
          "summary": {
            "total_items": 1,
            "arm_a_pass_rate": 0.0,
            "arm_b_pass_rate": 1.0,
            "arm_a_mean_score": 0.0,
            "arm_b_mean_score": 1.0,
            "mean_score_delta": 1.0,
            "wins": 1,
            "ties": 0,
            "losses": 0,
            "arm_a_mean_ttft_ms": 11.5,
            "arm_b_mean_ttft_ms": 14.0,
            "arm_a_mean_total_ms": 42.2,
            "arm_b_mean_total_ms": 49.5,
            "mean_latency_delta_ms": 7.3,
            "mean_token_delta": 1.0,
            "sign_test_p_value": 1.0,
            "ci_95_low": 1.0,
            "ci_95_high": 1.0,
            "verdict": "improved",
            "verdict_reason": "Arm B improved by +1.000"
          },
          "created_at_ms": 1700000000000,
          "completed_at_ms": 1700000001000,
          "elapsed_ms": 1000.0,
          "job_id": "job_1",
          "artifact_sha256": "2222222222222222222222222222222222222222222222222222222222222222"
        }
        """
        let decoded = try ChatJSON.decoder().decode(
            LabCompareEvaluationRecord.self,
            from: Data(json.utf8)
        )
        XCTAssertEqual(decoded.evaluationId, "eval_abc123")
        XCTAssertTrue(decoded.isHeldOut)
        XCTAssertTrue(decoded.isPromotionEligible)
        XCTAssertEqual(decoded.provenance, "live_mlx")
        XCTAssertEqual(decoded.provenanceLabel, "Live MLX Run")
        XCTAssertEqual(decoded.armBConfig.ragCollectionId, "col_docs")
        XCTAssertEqual(decoded.items.count, 1)
        XCTAssertEqual(decoded.items[0].armB.ragCitationsCount, 3)
        XCTAssertEqual(decoded.summary?.verdict, "improved")
        XCTAssertEqual(decoded.summary?.signTestPValue, 1.0)
        XCTAssertEqual(decoded.summary?.ci95Low, 1.0)
        XCTAssertEqual(decoded.summary?.ci95High, 1.0)

        let reencoded = try ChatJSON.encoder().encode(decoded)
        let roundTripped = try ChatJSON.decoder().decode(
            LabCompareEvaluationRecord.self,
            from: reencoded
        )
        XCTAssertEqual(roundTripped, decoded)
    }

    func testLessonCatalogAndLessonRunResultSnakeCaseDecodingAndRoundTrip() throws {
        let catalogJson = """
        {
          "lessons": [
            {
              "lesson_id": "logit_lens_layer_emergence",
              "title": "Logit Lens Layer Emergence",
              "subtitle": "Watch next-token probability crystallize",
              "concept": "Residual Stream Interpretability",
              "estimated_seconds": 5,
              "supports_live_mlx": true,
              "supports_numpy_reference": true,
              "default_prompt": "The capital of France is",
              "live_available": false,
              "live_unavailable_reason": "MLX not installed"
            }
          ],
          "default_model_id": "qwen-mlx-3b"
        }
        """
        let catalog = try ChatJSON.decoder().decode(
            LabLessonCatalogResponse.self,
            from: Data(catalogJson.utf8)
        )
        XCTAssertEqual(catalog.defaultModelId, "qwen-mlx-3b")
        XCTAssertEqual(catalog.lessons.count, 1)
        XCTAssertEqual(catalog.lessons[0].lessonId, "logit_lens_layer_emergence")
        XCTAssertFalse(catalog.lessons[0].liveAvailable)
        XCTAssertEqual(catalog.lessons[0].liveUnavailableReason, "MLX not installed")

        let catalogRT = try ChatJSON.decoder().decode(
            LabLessonCatalogResponse.self,
            from: try ChatJSON.encoder().encode(catalog)
        )
        XCTAssertEqual(catalogRT, catalog)

        let runJson = """
        {
          "lesson_id": "rag_lexical_vs_semantic_fusion",
          "title": "RAG Lexical vs Semantic Fusion",
          "provenance": "numpy_reference",
          "provenance_label": "NumPy Reference Lesson",
          "requested_mode": "numpy_reference",
          "model_id": "qwen-mlx-3b",
          "elapsed_ms": 14.2,
          "summary": "Hybrid RRF achieved MRR 1.00.",
          "metrics": { "mrr_hybrid": 1.0, "query_count": 3 },
          "columns": ["mode", "rrf_alpha", "mrr"],
          "rows": [
            { "mode": "Hybrid RRF (50/50)", "rrf_alpha": 0.5, "mrr": 1.0 }
          ],
          "takeaways": ["RRF fuses lexical and semantic ranks cleanly."],
          "warnings": []
        }
        """
        let runResult = try ChatJSON.decoder().decode(
            LabLessonRunResult.self,
            from: Data(runJson.utf8)
        )
        XCTAssertEqual(runResult.lessonId, "rag_lexical_vs_semantic_fusion")
        XCTAssertEqual(runResult.provenance, "numpy_reference")
        XCTAssertEqual(runResult.provenanceLabel, "NumPy Reference Lesson")
        XCTAssertEqual(runResult.columns, ["mode", "rrf_alpha", "mrr"])
        XCTAssertEqual(runResult.rows.count, 1)

        let runRT = try ChatJSON.decoder().decode(
            LabLessonRunResult.self,
            from: try ChatJSON.encoder().encode(runResult)
        )
        XCTAssertEqual(runRT, runResult)
    }

    func testProfilesPromoteAndRollbackResponsesSnakeCaseDecodingAndRoundTrip() throws {
        let profileJson = """
        {
          "schema_version": "p4.3.active_profile.v1",
          "profile_id": "prof_active_chat_v2_deadbeef",
          "profile_name": "active_chat",
          "model_id": "qwen-mlx-3b",
          "provider_preset": "mlx_local",
          "adapter_id": "lora_v2",
          "adapter_path": "/tmp/adapters/lora_v2",
          "adapter_scale": 0.85,
          "rag_collection_id": "col_docs",
          "rag_enabled": true,
          "decoder_preset": "precise",
          "temperature": 0.2,
          "top_p": 0.9,
          "max_tokens": 512,
          "version": 2,
          "previous_version": 1,
          "ancestor_ids": ["prof_active_chat_v1_00000001"],
          "evaluation_id": "eval_heldout_01",
          "evaluation_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "evaluation_split": "held_out",
          "evaluation_verdict": "improved",
          "evaluation_provenance": "live_mlx",
          "approved_by": "alice",
          "approval_note": "Verified on held-out split",
          "human_confirmed": true,
          "promoted_at_ms": 1700000005000,
          "action": "promote",
          "restored_from_version": null,
          "pointer_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
          "artifact_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
        }
        """

        let profilesPayload = """
        {
          "profile_name": "active_chat",
          "active_profile": \(profileJson),
          "version": 2,
          "can_rollback": true,
          "lineage": [\(profileJson)],
          "eligible_evaluations": []
        }
        """
        let profiles = try ChatJSON.decoder().decode(
            LabProfilesResponse.self,
            from: Data(profilesPayload.utf8)
        )
        XCTAssertEqual(profiles.profileName, "active_chat")
        XCTAssertEqual(profiles.version, 2)
        XCTAssertTrue(profiles.canRollback)
        XCTAssertEqual(profiles.activeProfile?.adapterId, "lora_v2")
        XCTAssertEqual(profiles.activeProfile?.ragCollectionId, "col_docs")
        XCTAssertEqual(profiles.activeProfile?.ragEnabled, true)
        XCTAssertEqual(
            try ChatJSON.decoder().decode(
                LabProfilesResponse.self,
                from: try ChatJSON.encoder().encode(profiles)
            ),
            profiles
        )

        let promotePayload = """
        {
          "promoted": true,
          "active_profile": \(profileJson),
          "previous_profile": null,
          "version": 2,
          "can_rollback": true
        }
        """
        let promoteResp = try ChatJSON.decoder().decode(
            LabPromoteProfileResponse.self,
            from: Data(promotePayload.utf8)
        )
        XCTAssertTrue(promoteResp.promoted)
        XCTAssertEqual(promoteResp.version, 2)
        XCTAssertEqual(
            try ChatJSON.decoder().decode(
                LabPromoteProfileResponse.self,
                from: try ChatJSON.encoder().encode(promoteResp)
            ),
            promoteResp
        )

        let rollbackPayload = """
        {
          "rolled_back": true,
          "active_profile": \(profileJson),
          "restored_from_version": 1,
          "previous_version": 2,
          "version": 3,
          "can_rollback": false
        }
        """
        let rollbackResp = try ChatJSON.decoder().decode(
            LabRollbackProfileResponse.self,
            from: Data(rollbackPayload.utf8)
        )
        XCTAssertTrue(rollbackResp.rolledBack)
        XCTAssertEqual(rollbackResp.restoredFromVersion, 1)
        XCTAssertEqual(rollbackResp.previousVersion, 2)
        XCTAssertEqual(rollbackResp.version, 3)
        XCTAssertFalse(rollbackResp.canRollback)
        XCTAssertEqual(
            try ChatJSON.decoder().decode(
                LabRollbackProfileResponse.self,
                from: try ChatJSON.encoder().encode(rollbackResp)
            ),
            rollbackResp
        )
    }

    // MARK: - 2. PipComparePromotionStore & PipChatStore Immediate Sync Tests
    func testOfflineStoreReportsOfflinePreviewAndRefusesLiveMutationsSafely() async {
        let store = PipComparePromotionStore(transport: nil)
        XCTAssertFalse(store.isConnected)
        XCTAssertFalse(store.isLiveMlxReady)
        XCTAssertEqual(store.provenanceDisclosureLabel, "Offline Sample Preview")

        let cmpResult = await store.startCompare()
        XCTAssertNil(cmpResult)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("offline") == true)

        let lessonResult = await store.runLesson(id: "logit_lens_layer_emergence", mode: "live_mlx")
        XCTAssertNil(lessonResult)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("offline") == true)

        store.selectedEvaluationIdForPromotion = "eval_01"
        store.reviewerName = "alice"
        store.humanConfirmed = true
        let promoted = await store.promoteSelectedEvaluation()
        XCTAssertFalse(promoted)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("offline") == true)

        let rolledBack = await store.rollback()
        XCTAssertFalse(rolledBack)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("offline") == true)
    }

    func testPairedCompareSynchronousAndSSEBackgroundStreaming() async {
        let transport = ComparePromotionLabsTransport()
        let store = PipComparePromotionStore(transport: transport)
        store.updateCapabilities(transport.capabilitiesResponse)
        XCTAssertTrue(store.isConnected)
        XCTAssertTrue(store.isLiveMlxReady)

        // 1. Synchronous paired compare populates selectedEvaluation, evaluations, and verdict immediately
        let syncEval = makeSampleEvaluation(id: "eval_sync_01", status: "completed", verdict: "improved")
        transport.evaluationsById[syncEval.evaluationId] = syncEval
        transport.evaluationSummaries = [makeSummary(from: syncEval)]
        transport.nextStartResponse = LabCompareRunStartResponse(
            job: LabJobRecord(id: "job_sync_1", kind: "paired_compare", title: syncEval.title, status: .completed),
            jobId: "job_sync_1",
            evaluationId: syncEval.evaluationId,
            evaluation: syncEval
        )

        let returned = await store.startCompare(synchronous: true)
        XCTAssertEqual(returned?.evaluationId, "eval_sync_01")
        XCTAssertFalse(store.isRunningCompare)
        XCTAssertEqual(store.selectedEvaluation?.evaluationId, "eval_sync_01")
        XCTAssertEqual(store.selectedEvaluation?.summary?.verdict, "improved")
        XCTAssertEqual(store.evaluations.count, 1)
        XCTAssertEqual(store.compareCompletedItems, 2)
        XCTAssertEqual(store.selectedEvaluationIdForPromotion, "eval_sync_01")

        // 2. Background SSE paired compare streams item_completed + completed and updates state
        let runningEval = makeSampleEvaluation(id: "eval_sse_02", status: "running")
        let completedEval = makeSampleEvaluation(id: "eval_sse_02", status: "completed", verdict: "improved")
        transport.evaluationsById[completedEval.evaluationId] = completedEval
        transport.evaluationSummaries = [makeSummary(from: completedEval), makeSummary(from: syncEval)]
        transport.nextStartResponse = LabCompareRunStartResponse(
            job: LabJobRecord(id: "job_sse_2", kind: "paired_compare", title: runningEval.title, status: .running),
            jobId: "job_sse_2",
            evaluationId: runningEval.evaluationId,
            evaluation: runningEval
        )
        transport.streamedJobEvents = [
            LabJobEvent(
                seq: 1,
                jobId: "job_sse_2",
                event: "item_completed",
                timestampMs: 100,
                data: ["completed_items": .int(1), "total": .int(2)]
            ),
            LabJobEvent(
                seq: 2,
                jobId: "job_sse_2",
                event: "item_completed",
                timestampMs: 200,
                data: ["completed_items": .int(2), "total": .int(2)]
            ),
            LabJobEvent(
                seq: 3,
                jobId: "job_sse_2",
                event: "completed",
                timestampMs: 300,
                data: ["evaluation_id": .string("eval_sse_02")]
            ),
        ]

        _ = await store.startCompare(synchronous: false)
        for _ in 0..<200 where store.isRunningCompare {
            await Task.yield()
            try? await Task.sleep(nanoseconds: 5_000_000)
        }

        XCTAssertFalse(store.isRunningCompare)
        XCTAssertNil(store.activeCompareJobId)
        XCTAssertEqual(store.selectedEvaluation?.evaluationId, "eval_sse_02")
        XCTAssertEqual(store.selectedEvaluation?.status, "completed")
        XCTAssertEqual(store.selectedEvaluation?.summary?.verdict, "improved")
        XCTAssertEqual(store.compareCompletedItems, 2)
        XCTAssertEqual(store.evaluations.count, 2)

        // 3. Verify daemon wire key `index`/`total` on item_completed also updates progress counters
        let wireRunning = makeSampleEvaluation(id: "eval_sse_wire_03", status: "running")
        let wireDone = makeSampleEvaluation(id: "eval_sse_wire_03", status: "completed", verdict: "improved")
        transport.evaluationsById[wireDone.evaluationId] = wireDone
        transport.nextStartResponse = LabCompareRunStartResponse(
            job: LabJobRecord(id: "job_sse_wire_3", kind: "paired_compare", title: wireRunning.title, status: .running),
            jobId: "job_sse_wire_3",
            evaluationId: wireRunning.evaluationId,
            evaluation: wireRunning
        )
        transport.streamedJobEvents = [
            LabJobEvent(
                seq: 1,
                jobId: "job_sse_wire_3",
                event: "item_completed",
                timestampMs: 100,
                data: ["index": .int(1), "total": .int(2)]
            ),
            LabJobEvent(
                seq: 2,
                jobId: "job_sse_wire_3",
                event: "item_completed",
                timestampMs: 200,
                data: ["index": .int(2), "total": .int(2)]
            ),
            LabJobEvent(
                seq: 3,
                jobId: "job_sse_wire_3",
                event: "completed",
                timestampMs: 300,
                data: ["evaluation_id": .string("eval_sse_wire_03")]
            ),
        ]
        _ = await store.startCompare(synchronous: false)
        for _ in 0..<200 where store.isRunningCompare {
            await Task.yield()
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertFalse(store.isRunningCompare)
        XCTAssertEqual(store.compareCompletedItems, 2)
        XCTAssertEqual(store.compareTotalItems, 2)
        XCTAssertEqual(store.selectedEvaluation?.evaluationId, "eval_sse_wire_03")
    }

    func testLessonsCatalogAndHonestProvenanceAcrossLiveMlxAndNumpyReference() async {
        let transport = ComparePromotionLabsTransport()
        transport.lessonCatalogResponse = LabLessonCatalogResponse(
            lessons: [
                LabLessonDescriptor(
                    lessonId: "rag_lexical_vs_semantic_fusion",
                    title: "RAG Lexical vs Semantic Fusion",
                    subtitle: "BM25 vs dense vs RRF",
                    concept: "Hybrid Retrieval",
                    liveAvailable: true
                ),
                LabLessonDescriptor(
                    lessonId: "logit_lens_layer_emergence",
                    title: "Logit Lens Layer Emergence",
                    subtitle: "Layer emergence",
                    concept: "Interpretability",
                    liveAvailable: true
                ),
            ],
            defaultModelId: "qwen-mlx-3b"
        )
        transport.lessonRunHandler = { req in
            let isLive = req.mode == "live_mlx"
            return LabLessonRunResult(
                lessonId: req.lessonId,
                title: isLive ? "Live Lesson" : "Reference Lesson",
                provenance: isLive ? "live_mlx" : "numpy_reference",
                provenanceLabel: isLive ? "Live MLX Run" : "NumPy Reference Lesson",
                requestedMode: req.mode,
                modelId: req.modelId ?? "qwen-mlx-3b",
                elapsedMs: isLive ? 420.0 : 8.5,
                summary: "Completed \(req.lessonId)",
                columns: ["step", "metric"],
                rows: [["step": .int(1), "metric": .double(0.9)]],
                takeaways: ["Honest provenance disclosed."]
            )
        }

        let store = PipComparePromotionStore(transport: transport)
        await store.refreshLessons()
        XCTAssertEqual(store.lessons.count, 2)
        XCTAssertEqual(store.defaultModelId, "qwen-mlx-3b")

        let liveRes = await store.runLesson(id: "logit_lens_layer_emergence", mode: "live_mlx")
        XCTAssertEqual(liveRes?.provenance, "live_mlx")
        XCTAssertEqual(liveRes?.provenanceLabel, "Live MLX Run")
        XCTAssertEqual(store.latestLessonResult?.provenance, "live_mlx")

        let refRes = await store.runLesson(id: "rag_lexical_vs_semantic_fusion", mode: "numpy_reference")
        XCTAssertEqual(refRes?.provenance, "numpy_reference")
        XCTAssertEqual(refRes?.provenanceLabel, "NumPy Reference Lesson")
        XCTAssertEqual(store.lessonResultsById["rag_lexical_vs_semantic_fusion"]?.provenance, "numpy_reference")
        XCTAssertEqual(store.lessonResultsById["logit_lens_layer_emergence"]?.provenance, "live_mlx")
    }

    func testPromotionClientSideGuardsServerRejectionAndResetConfirmation() async {
        let transport = ComparePromotionLabsTransport()
        let evalRecord = makeSampleEvaluation(id: "eval_promo_01", status: "completed", verdict: "improved")
        transport.evaluationsById[evalRecord.evaluationId] = evalRecord
        transport.evaluationSummaries = [makeSummary(from: evalRecord)]

        let store = PipComparePromotionStore(transport: transport)
        await store.selectEvaluation(id: evalRecord.evaluationId)

        // 1. Refuses client-side when humanConfirmed == false
        store.reviewerName = "alice"
        store.humanConfirmed = false
        var ok = await store.promoteSelectedEvaluation()
        XCTAssertFalse(ok)
        XCTAssertTrue(transport.promoteRequests.isEmpty)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("confirmation") == true)

        // 2. Refuses client-side when reviewerName is empty/whitespace
        store.reviewerName = "   "
        store.humanConfirmed = true
        ok = await store.promoteSelectedEvaluation()
        XCTAssertFalse(ok)
        XCTAssertTrue(transport.promoteRequests.isEmpty)

        // 3. Server rejection surfaces cleanly without mutating activeProfile
        store.reviewerName = "alice"
        store.humanConfirmed = true
        transport.promoteHandler = { _ in
            throw PipChatAPIError.http(
                status: 403,
                code: "evaluation_regressed",
                message: "Promotion blocked: held-out evaluation showed a regression."
            )
        }
        ok = await store.promoteSelectedEvaluation()
        XCTAssertFalse(ok)
        XCTAssertEqual(transport.promoteRequests.count, 1)
        XCTAssertNil(store.activeProfile)
        XCTAssertTrue(store.errorMessage?.localizedCaseInsensitiveContains("regression") == true)

        // 4. Valid promotion advances activeProfile, profileVersion, canRollback & resets humanConfirmed
        let promotedSnap = LabActiveProfileSnapshot(
            profileId: "prof_v2",
            profileName: store.profileName,
            modelId: "qwen-mlx-3b",
            providerPreset: "mlx_local",
            adapterId: "lora_v2",
            adapterPath: "/tmp/adapters/lora_v2",
            adapterScale: 0.85,
            ragCollectionId: "col_docs",
            ragEnabled: true,
            temperature: 0.25,
            topP: 0.92,
            maxTokens: 512,
            version: 2,
            previousVersion: 1,
            evaluationId: evalRecord.evaluationId,
            evaluationSha256: evalRecord.artifactSha256,
            evaluationSplit: "held_out",
            evaluationVerdict: "improved",
            approvedBy: "alice",
            humanConfirmed: true,
            action: "promote"
        )
        transport.promoteHandler = { req in
            XCTAssertTrue(req.humanConfirmed)
            XCTAssertEqual(req.reviewer, "alice")
            XCTAssertEqual(req.evaluationSha256, evalRecord.artifactSha256)
            transport.profilesResponse = LabProfilesResponse(
                profileName: req.profileName,
                activeProfile: promotedSnap,
                version: 2,
                canRollback: true,
                lineage: [promotedSnap],
                eligibleEvaluations: transport.evaluationSummaries
            )
            return LabPromoteProfileResponse(
                promoted: true,
                activeProfile: promotedSnap,
                previousProfile: nil,
                version: 2,
                canRollback: true
            )
        }

        ok = await store.promoteSelectedEvaluation()
        XCTAssertTrue(ok)
        XCTAssertEqual(store.activeProfile?.profileId, "prof_v2")
        XCTAssertEqual(store.profileVersion, 2)
        XCTAssertTrue(store.canRollback)
        XCTAssertFalse(store.humanConfirmed)
    }

    func testChatStoreRuntimeConfigAndThreadRagSyncImmediatelyOnPromoteAndRollback() async {
        let chatTransport = ComparePromotionChatTransport()
        let initialThread = ChatThread(
            id: "thread_chat_1",
            title: "Active Chat",
            workspacePath: "/tmp/work",
            modelId: "qwen-base-1.5b",
            providerPreset: "local_ollama",
            ragCollectionId: nil,
            ragConfig: ThreadRagConfig(enabled: false, collectionId: nil)
        )
        chatTransport.threads = [initialThread]
        chatTransport.details[initialThread.id] = ChatThreadDetail(thread: initialThread, turns: [])

        let labsTransport = ComparePromotionLabsTransport()
        let evalRecord = makeSampleEvaluation(id: "eval_sync_chat", status: "completed", verdict: "improved")
        labsTransport.evaluationsById[evalRecord.evaluationId] = evalRecord
        labsTransport.evaluationSummaries = [makeSummary(from: evalRecord)]

        let baselineSnap = LabActiveProfileSnapshot(
            profileId: "prof_v1_base",
            profileName: "active_chat",
            modelId: "qwen-base-1.5b",
            providerPreset: "local_ollama",
            adapterId: nil,
            adapterPath: nil,
            adapterScale: 1.0,
            ragCollectionId: nil,
            ragEnabled: false,
            temperature: 0.7,
            topP: 1.0,
            maxTokens: 1024,
            version: 1,
            previousVersion: nil,
            approvedBy: "alice",
            action: "bootstrap"
        )
        let promotedSnap = LabActiveProfileSnapshot(
            profileId: "prof_v2_promoted",
            profileName: "active_chat",
            modelId: "qwen-mlx-3b",
            providerPreset: "mlx_local",
            adapterId: "lora_grounded_v2",
            adapterPath: "/tmp/adapters/lora_grounded_v2",
            adapterScale: 0.75,
            ragCollectionId: "col_arch_docs",
            ragEnabled: true,
            temperature: 0.2,
            topP: 0.9,
            maxTokens: 512,
            version: 2,
            previousVersion: 1,
            evaluationId: evalRecord.evaluationId,
            evaluationSha256: evalRecord.artifactSha256,
            evaluationSplit: "held_out",
            evaluationVerdict: "improved",
            approvedBy: "alice",
            humanConfirmed: true,
            action: "promote"
        )
        let rolledBackSnap = LabActiveProfileSnapshot(
            profileId: "prof_v3_rollback",
            profileName: "active_chat",
            modelId: baselineSnap.modelId,
            providerPreset: baselineSnap.providerPreset,
            adapterId: nil,
            adapterPath: nil,
            adapterScale: 1.0,
            ragCollectionId: nil,
            ragEnabled: false,
            temperature: baselineSnap.temperature,
            topP: baselineSnap.topP,
            maxTokens: baselineSnap.maxTokens,
            version: 3,
            previousVersion: 2,
            approvedBy: "alice",
            action: "rollback",
            restoredFromVersion: 1
        )

        labsTransport.promoteHandler = { req in
            // Mirror daemon updating runtime config atomically on promote
            chatTransport.config = ChatRuntimeConfig(
                providerPreset: .mlxLocal,
                defaultModel: promotedSnap.modelId,
                temperature: promotedSnap.temperature ?? 0.2,
                topP: promotedSnap.topP ?? 0.9,
                maxTokens: promotedSnap.maxTokens ?? 512,
                adapterPath: promotedSnap.adapterPath,
                adapterScale: promotedSnap.adapterScale
            )
            labsTransport.profilesResponse = LabProfilesResponse(
                profileName: req.profileName,
                activeProfile: promotedSnap,
                version: 2,
                canRollback: true,
                lineage: [baselineSnap, promotedSnap],
                eligibleEvaluations: labsTransport.evaluationSummaries
            )
            return LabPromoteProfileResponse(
                promoted: true,
                activeProfile: promotedSnap,
                previousProfile: baselineSnap,
                version: 2,
                canRollback: true
            )
        }
        labsTransport.rollbackHandler = { req in
            chatTransport.config = ChatRuntimeConfig(
                providerPreset: .localOllama,
                defaultModel: baselineSnap.modelId,
                temperature: baselineSnap.temperature ?? 0.7,
                topP: baselineSnap.topP ?? 1.0,
                maxTokens: baselineSnap.maxTokens ?? 1024,
                adapterPath: nil,
                adapterScale: 1.0
            )
            labsTransport.profilesResponse = LabProfilesResponse(
                profileName: req.profileName,
                activeProfile: rolledBackSnap,
                version: 3,
                canRollback: false,
                lineage: [baselineSnap, promotedSnap, rolledBackSnap],
                eligibleEvaluations: labsTransport.evaluationSummaries
            )
            return LabRollbackProfileResponse(
                rolledBack: true,
                activeProfile: rolledBackSnap,
                restoredFromVersion: 1,
                previousVersion: 2,
                version: 3,
                canRollback: false
            )
        }

        let chatStore = PipChatStore(
            transport: chatTransport,
            labsTransport: labsTransport,
            secrets: ComparePromotionSecrets()
        )
        await chatStore.refreshConfigAndTools()
        await chatStore.refreshThreads()
        await chatStore.selectThread(initialThread.id)

        // Pre-promotion baseline assertions
        XCTAssertEqual(chatStore.runtimeConfig?.defaultModel, "qwen-base-1.5b")
        XCTAssertEqual(chatStore.runtimeConfig?.providerPreset, .localOllama)
        XCTAssertNil(chatStore.activeAdapterId)
        XCTAssertEqual(chatStore.selectedThread?.thread.ragConfig.enabled, false)
        XCTAssertNil(chatStore.selectedThread?.thread.ragConfig.collectionId)

        // Promote via comparePromotionStore -> Chat runtime & thread RAG sync IMMEDIATELY
        await chatStore.comparePromotionStore.selectEvaluation(id: evalRecord.evaluationId)
        chatStore.comparePromotionStore.reviewerName = "alice"
        chatStore.comparePromotionStore.humanConfirmed = true
        let promoted = await chatStore.comparePromotionStore.promoteSelectedEvaluation()
        XCTAssertTrue(promoted)

        XCTAssertEqual(chatStore.selectedModel, "qwen-mlx-3b")
        XCTAssertEqual(chatStore.runtimeConfig?.defaultModel, "qwen-mlx-3b")
        XCTAssertEqual(chatStore.runtimeConfig?.providerPreset, .mlxLocal)
        XCTAssertEqual(chatStore.runtimeConfig?.adapterPath, "/tmp/adapters/lora_grounded_v2")
        XCTAssertEqual(chatStore.runtimeConfig?.adapterScale, 0.75)
        XCTAssertEqual(chatStore.runtimeConfig?.temperature, 0.2)
        XCTAssertEqual(chatStore.runtimeConfig?.topP, 0.9)
        XCTAssertEqual(chatStore.runtimeConfig?.maxTokens, 512)
        XCTAssertEqual(chatStore.activeAdapterId, "lora_grounded_v2")
        XCTAssertEqual(chatStore.activeAdapterScale, 0.75)
        XCTAssertEqual(chatStore.selectedThread?.thread.ragConfig.enabled, true)
        XCTAssertEqual(chatStore.selectedThread?.thread.ragConfig.collectionId, "col_arch_docs")

        // 1-Click Rollback -> Chat runtime & thread RAG IMMEDIATELY revert to baseline
        let rolledBack = await chatStore.comparePromotionStore.rollback()
        XCTAssertTrue(rolledBack)

        XCTAssertEqual(chatStore.selectedModel, "qwen-base-1.5b")
        XCTAssertEqual(chatStore.runtimeConfig?.defaultModel, "qwen-base-1.5b")
        XCTAssertEqual(chatStore.runtimeConfig?.providerPreset, .localOllama)
        XCTAssertNil(chatStore.runtimeConfig?.adapterPath)
        XCTAssertEqual(chatStore.runtimeConfig?.adapterScale, 1.0)
        XCTAssertEqual(chatStore.runtimeConfig?.temperature, 0.7)
        XCTAssertEqual(chatStore.runtimeConfig?.topP, 1.0)
        XCTAssertEqual(chatStore.runtimeConfig?.maxTokens, 1024)
        XCTAssertNil(chatStore.activeAdapterId)
        XCTAssertEqual(chatStore.activeAdapterScale, 1.0)
        XCTAssertEqual(chatStore.selectedThread?.thread.ragConfig.enabled, false)
        XCTAssertNil(chatStore.selectedThread?.thread.ragConfig.collectionId)
        XCTAssertFalse(chatStore.comparePromotionStore.canRollback)
    }
}
