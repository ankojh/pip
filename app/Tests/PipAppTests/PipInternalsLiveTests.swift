// Pip v2 · P3·2 White-box MLX internals live-lab tests.
//
// Fully offline: a private `URLProtocol` stub drives `PipLabsAPIClient`, and a
// hand-written `PipLabsTransport` mock drives `PipInternalsStore` and
// `PipChatStore.inspectInInternals`. The JSON fixtures below were produced by the
// daemon's own synthetic numpy engine (`run_synthetic_internals`), so the shapes are
// the real wire shapes, but the numbers are `numpy_reference` fixture values — never
// evidence about a real model. No window, daemon, Python process, network or
// Keychain is touched, so a green run is synthetic fixture evidence only.

import Foundation
import PipSchema
import XCTest

@testable import PipShell

// MARK: - Wire fixtures (snake_case, as emitted by `POST /v1/labs/internals/*`)

let internalsFixture_tokenize = #"""
{"api_version":"p3.2.mlx-whitebox.v1","operation":"tokenize","provenance":"numpy_reference","backend":"fake","evidence":"synthetic_fixture","model_id":"mlx-community/test-4bit","adapter_path":null,"adapter_scale":null,"architecture":{"model_type":"synthetic_toy","family":"Synthetic numpy residual toy (causal running-mean mixer, tied head)","support_level":"synthetic_fixture","num_layers":4,"hidden_size":16,"vocab_size":260,"tied_embeddings":true,"final_norm":"RMSNorm","final_logit_softcap":null,"embedding_scale":null,"layer_kinds":["block","block","block","block"],"layer_kind_counts":{"block":4},"quantization":null,"notes":["Synthetic fixture: deterministic random weights, byte-level vocabulary. Results exercise the white-box contract only and are never evidence about a real model."]},"prompt":{"text":"hé","chat_template_applied":false,"token_count":3,"token_ids":[104,195,169]},"timing":{"total_ms":12.5},"memory":null,"disclosures":["Token ids come from the exact tokenizer object the MLX worker generates with, encoded with mlx_lm's own special-token rule (add_special_tokens=False).","These measurements describe only the inspected local checkpoint's own weights, activations, logits and gradients. They do not reveal the hidden internals of a closed, remote or black-box (e.g. Ollama) model."],"tokens":[{"index":0,"id":104,"piece":"h","text":"h","bytes_hex":"68","byte_length":1,"char_start":0,"char_end":1,"special":false,"added":false,"partial_char":false,"embedding_l2_norm":2.730528},{"index":1,"id":195,"piece":"<0xC3>","text":"�","bytes_hex":"c3","byte_length":1,"char_start":1,"char_end":2,"special":false,"added":false,"partial_char":true,"embedding_l2_norm":2.260499},{"index":2,"id":169,"piece":"<0xA9>","text":"�","bytes_hex":"a9","byte_length":1,"char_start":1,"char_end":2,"special":false,"added":false,"partial_char":true,"embedding_l2_norm":2.053619}],"token_count":3,"char_count":2,"byte_count":3,"add_special_tokens":false,"roundtrip_exact":true,"bytes_concat_exact":true,"span_method":"byte_alignment","tokenizer":{"class":"SyntheticByteTokenizer","wrapper":null,"detokenizer":"bytes","vocab_size":260,"bos_token":null,"eos_token_ids":[257],"special_token_count":4,"source":"synthetic fixture byte tokenizer"},"embedding_norm_stats":{"min":2.053619,"max":2.730528,"mean":2.348215},"lease":{"lease_id":"lease-int-1","estimated_bytes":1073741824,"evicted_ollama_models":["gemma:12b"]},"active_provider":"mlx_local","blackbox_active_provider":false}
"""#

let internalsFixture_logitLens = #"""
{"api_version":"p3.2.mlx-whitebox.v1","operation":"logit_lens","provenance":"numpy_reference","backend":"fake","evidence":"synthetic_fixture","model_id":"mlx-community/test-4bit","adapter_path":null,"adapter_scale":null,"architecture":{"model_type":"synthetic_toy","family":"Synthetic numpy residual toy (causal running-mean mixer, tied head)","support_level":"synthetic_fixture","num_layers":4,"hidden_size":16,"vocab_size":260,"tied_embeddings":true,"final_norm":"RMSNorm","final_logit_softcap":null,"embedding_scale":null,"layer_kinds":["block","block","block","block"],"layer_kind_counts":{"block":4},"quantization":null,"notes":["Synthetic fixture: deterministic random weights, byte-level vocabulary. Results exercise the white-box contract only and are never evidence about a real model."]},"prompt":{"text":"hi","chat_template_applied":false,"token_count":2,"token_ids":[104,105]},"timing":{"total_ms":12.5},"memory":null,"disclosures":["Baseline logit lens: each residual h_l is projected through the model's own final norm and LM head. Tuned lens and SAE feature probes are not used.","The LM head is tied to the embedding table, so the embedding row (layer -1) mostly predicts its own input token; that is a property of tied weights, not of the prompt.","These measurements describe only the inspected local checkpoint's own weights, activations, logits and gradients. They do not reveal the hidden internals of a closed, remote or black-box (e.g. Ollama) model."],"positions":[1],"position_tokens":[{"position":1,"id":105,"text":"i"}],"layers_analyzed":[1,3],"layer_stride":1,"top_k":2,"target":{"id":27,"text":"\u001b","source":"final_top1"},"final":{"positions":[{"position":1,"top":[{"id":27,"text":"\u001b","logit":5.727599,"prob":0.09617019},{"id":259,"text":"<|assistant|>","logit":5.490037,"prob":0.07583476}],"entropy_nats":3.89223}]},"layers":[{"layer":-1,"name":"embed","kind":"embedding","positions":[{"position":1,"top":[{"id":105,"text":"i","logit":8.401508,"prob":0.44256923},{"id":76,"text":"L","logit":7.923041,"prob":0.27427482}],"entropy_nats":2.175885,"target_logit":-3.078817,"target_prob":4.57e-06,"target_rank":228,"kl_to_final":4.613684,"top1_matches_final":false}]},{"layer":1,"name":"blocks.1.resid_post","kind":"block","positions":[{"position":1,"top":[{"id":76,"text":"L","logit":6.605381,"prob":0.1590491},{"id":11,"text":"\u000b","logit":6.523197,"prob":0.14650057}],"entropy_nats":3.375055,"target_logit":1.06775,"target_prob":0.00062599,"target_rank":89,"kl_to_final":2.542725,"top1_matches_final":false}]},{"layer":3,"name":"blocks.3.resid_post","kind":"block","positions":[{"position":1,"top":[{"id":27,"text":"\u001b","logit":5.727599,"prob":0.09617019},{"id":259,"text":"<|assistant|>","logit":5.490037,"prob":0.07583476}],"entropy_nats":3.89223,"target_logit":5.727599,"target_prob":0.09617019,"target_rank":1,"kl_to_final":0.0,"top1_matches_final":true}]}],"final_layer_check":{"max_abs_diff":0.0,"top1_match":true,"tolerance":0.001,"within_tolerance":true,"method":"full_sequence_projection","compared":"lens(h_L) = head(final_norm(h_L)) vs the model's own output logits"},"convergence":{"first_layer_top1_matches_final":3,"entropy_by_layer_last_position":[3.375055,3.89223]},"lease":{"lease_id":"lease-int-1","estimated_bytes":1073741824,"evicted_ollama_models":["gemma:12b"]},"active_provider":"mlx_local","blackbox_active_provider":false}
"""#

let internalsFixture_steer = #"""
{"api_version":"p3.2.mlx-whitebox.v1","operation":"steer","provenance":"numpy_reference","backend":"fake","evidence":"synthetic_fixture","model_id":"mlx-community/test-4bit","adapter_path":null,"adapter_scale":null,"architecture":{"model_type":"synthetic_toy","family":"Synthetic numpy residual toy (causal running-mean mixer, tied head)","support_level":"synthetic_fixture","num_layers":4,"hidden_size":16,"vocab_size":260,"tied_embeddings":true,"final_norm":"RMSNorm","final_logit_softcap":null,"embedding_scale":null,"layer_kinds":["block","block","block","block"],"layer_kind_counts":{"block":4},"quantization":null,"notes":["Synthetic fixture: deterministic random weights, byte-level vocabulary. Results exercise the white-box contract only and are never evidence about a real model."]},"prompt":{"text":"hi","chat_template_applied":false,"token_count":2,"token_ids":[104,105]},"timing":{"total_ms":12.5},"memory":null,"disclosures":["Steering adds alpha * v to the residual stream output of each selected block (every position); base weights are never modified and hooks are removed after every pass.","Continuations use greedy decoding so baseline and steered runs are directly comparable.","These measurements describe only the inspected local checkpoint's own weights, activations, logits and gradients. They do not reveal the hidden internals of a closed, remote or black-box (e.g. Ollama) model."],"layers":[1],"alpha":2.0,"inject_positions":"all","vector":{"mode":"contrastive","normalized":false,"positive_count":1,"negative_count":1,"contrast_position":"last","formula":"v_l = mean(h_l(positive)) - mean(h_l(negative))","contrast_tokenization":"raw text (no chat template), mlx_lm special-token rule","raw_norms":{"1":7.045593},"applied_norms":{"1":7.045593},"residual_norm_reference":{"1":3.215087}},"baseline":{"top":[{"id":27,"text":"\u001b","logit":5.727599,"prob":0.09617019},{"id":259,"text":"<|assistant|>","logit":5.490037,"prob":0.07583476}],"token_ids":[27,27],"text":"\u001b\u001b"},"steered":{"top":[{"id":1,"text":"\u0001","logit":7.311926,"prob":0.2614089},{"id":173,"text":"�","logit":6.689448,"prob":0.14027537}],"token_ids":[1,1],"text":"\u0001\u0001"},"logit_shift":{"max_abs_delta":12.448606,"kl_baseline_to_steered":8.01363,"top1_changed":true,"targets":[{"text":"a","id":97,"token_text":"a","baseline_logit":0.093848,"steered_logit":3.821061,"delta":3.727213,"baseline_prob":0.00034382,"steered_prob":0.0079663}]},"continuation_diff":{"identical":false,"first_divergence_index":0,"baseline_tokens":2,"steered_tokens":2},"alpha_zero_parity":{"checked":true,"bit_exact":true,"max_abs_diff":0.0,"compared":"alpha=0 injection through the same hooks vs the unhooked baseline forward"},"max_new_tokens":2,"decoding":"greedy","lease":{"lease_id":"lease-int-1","estimated_bytes":1073741824,"evicted_ollama_models":["gemma:12b"]},"active_provider":"mlx_local","blackbox_active_provider":false}
"""#

let internalsFixture_saliency = #"""
{"api_version":"p3.2.mlx-whitebox.v1","operation":"saliency","provenance":"numpy_reference","backend":"fake","evidence":"synthetic_fixture","model_id":"mlx-community/test-4bit","adapter_path":null,"adapter_scale":null,"architecture":{"model_type":"synthetic_toy","family":"Synthetic numpy residual toy (causal running-mean mixer, tied head)","support_level":"synthetic_fixture","num_layers":4,"hidden_size":16,"vocab_size":260,"tied_embeddings":true,"final_norm":"RMSNorm","final_logit_softcap":null,"embedding_scale":null,"layer_kinds":["block","block","block","block"],"layer_kind_counts":{"block":4},"quantization":null,"notes":["Synthetic fixture: deterministic random weights, byte-level vocabulary. Results exercise the white-box contract only and are never evidence about a real model."]},"prompt":{"text":"hi","chat_template_applied":false,"token_count":2,"token_ids":[104,105]},"timing":{"total_ms":12.5},"memory":null,"disclosures":["Gradient saliency is a local first-order sensitivity measure; it does not prove causal mechanism.","These measurements describe only the inspected local checkpoint's own weights, activations, logits and gradients. They do not reveal the hidden internals of a closed, remote or black-box (e.g. Ollama) model."],"target":{"id":27,"text":"\u001b","source":"model_argmax"},"foil":{"id":122,"text":"z"},"objective":"logit[target] - logit[foil]","objective_value":2.15816,"model_objective_value":2.15816,"objective_gap":0.0,"position":1,"sequence_length":2,"max_seq_len":256,"hard_cap":512,"tokens":[{"index":0,"id":104,"text":"h","special":false,"char_start":0,"char_end":1,"grad_l2":5.80928425,"grad_x_input":1.59303043,"normalized":0.9989},{"index":1,"id":105,"text":"i","special":false,"char_start":1,"char_end":2,"grad_l2":5.8156798,"grad_x_input":-4.11016405,"normalized":1.0}],"gradient":{"wrt":"synthetic input embeddings","dtype":"float64","quantized_embedding_table":false,"input_path":"analytic numpy backprop","linear_attention_path":"n/a","attention_path":"n/a (causal running-mean mixer)","nonfinite":false},"top_predictions":[{"id":27,"text":"\u001b","logit":5.727599,"prob":0.09617019},{"id":259,"text":"<|assistant|>","logit":5.490037,"prob":0.07583476}],"lease":{"lease_id":"lease-int-1","estimated_bytes":1073741824,"evicted_ollama_models":["gemma:12b"]},"active_provider":"mlx_local","blackbox_active_provider":false}
"""#


private let internalsTestModel = "mlx-community/test-4bit"

private func itDecode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try LabDecoderJSON.decoder().decode(T.self, from: Data(json.utf8))
}

private func itTokenize() throws -> LabInternalsTokenizeResponse {
    try itDecode(LabInternalsTokenizeResponse.self, internalsFixture_tokenize)
}
private func itLens() throws -> LabInternalsLogitLensResponse {
    try itDecode(LabInternalsLogitLensResponse.self, internalsFixture_logitLens)
}
private func itSteer() throws -> LabInternalsSteerResponse {
    try itDecode(LabInternalsSteerResponse.self, internalsFixture_steer)
}
private func itSaliency() throws -> LabInternalsSaliencyResponse {
    try itDecode(LabInternalsSaliencyResponse.self, internalsFixture_saliency)
}

private func itCaps(
    provider: String,
    kind: String,
    activeModel: String = "",
    loaded: String? = nil,
    local: [String] = []
) -> LabCapabilities {
    LabCapabilities(
        activeProvider: provider,
        providerKind: kind,
        activeModel: activeModel,
        loadedMlxModel: loaded,
        mlxInstalled: true,
        whiteboxSupported: true,
        loraSupported: true,
        provenance: .liveMLX,
        localMlxModels: local.map { LabLocalMLXModel(modelId: $0, path: "/models/\($0)") }
    )
}

// MARK: - Isolated URLProtocol stub

private final class InternalsStubURLProtocol: URLProtocol {
    static let lock = NSLock()
    static var handler: ((URLRequest, Data?) throws -> (Int, String))?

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
        do {
            let (status, body) = try current(request, Self.readBody(from: request))
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: status,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(body.utf8))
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

// MARK: - Mock transport

/// Records every internals call; `fail` makes every probe throw.
@MainActor
private final class MockInternalsTransport: PipLabsTransport {
    var capabilities: LabCapabilities
    var calls: [LabInternalsOperation] = []
    var tokenizeRequests: [LabInternalsTokenizeRequest] = []
    var lensRequests: [LabInternalsLogitLensRequest] = []
    var steerRequests: [LabInternalsSteerRequest] = []
    var saliencyRequests: [LabInternalsSaliencyRequest] = []
    var failure: Error?
    /// Called at the start of every probe (used to observe `running`).
    var onProbe: ((LabInternalsOperation) -> Void)?
    var beforeTokenize: ((LabInternalsTokenizeRequest) async throws -> Void)?

    init(capabilities: LabCapabilities) {
        self.capabilities = capabilities
    }

    nonisolated func fetchCapabilities() async throws -> LabCapabilities {
        await MainActor.run { self.capabilities }
    }

    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }

    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        LabJobRecord(id: id, kind: "internals", title: "Internals", status: .cancelled)
    }

    nonisolated func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    private func begin(_ op: LabInternalsOperation) throws {
        calls.append(op)
        onProbe?(op)
        if let failure { throw failure }
    }

    func tokenizeInternals(_ request: LabInternalsTokenizeRequest) async throws -> LabInternalsTokenizeResponse {
        tokenizeRequests.append(request)
        try begin(.tokenize)
        try await beforeTokenize?(request)
        return try itTokenize()
    }

    func runLogitLens(_ request: LabInternalsLogitLensRequest) async throws -> LabInternalsLogitLensResponse {
        lensRequests.append(request)
        try begin(.logitLens)
        return try itLens()
    }

    func steerActivations(_ request: LabInternalsSteerRequest) async throws -> LabInternalsSteerResponse {
        steerRequests.append(request)
        try begin(.steer)
        return try itSteer()
    }

    func computeSaliency(_ request: LabInternalsSaliencyRequest) async throws -> LabInternalsSaliencyResponse {
        saliencyRequests.append(request)
        try begin(.saliency)
        return try itSaliency()
    }
}

/// Implements only the required members: every internals call hits the protocol default.
private final class BareLabsTransport: PipLabsTransport {
    func fetchCapabilities() async throws -> LabCapabilities {
        itCaps(provider: "mlx_local", kind: "mlx")
    }
    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }
    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        LabJobRecord(id: id, kind: "x", title: "x", status: .cancelled)
    }
    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}

// MARK: - Decoding

final class PipInternalsModelsDecodingTests: XCTestCase {
    func testOperationPaths() {
        XCTAssertEqual(LabInternalsOperation.tokenize.path, "/v1/labs/internals/tokenize")
        XCTAssertEqual(LabInternalsOperation.logitLens.path, "/v1/labs/internals/logit-lens")
        XCTAssertEqual(LabInternalsOperation.steer.path, "/v1/labs/internals/steer")
        XCTAssertEqual(LabInternalsOperation.saliency.path, "/v1/labs/internals/saliency")
        XCTAssertEqual(LabInternalsOperation.logitLens.rawValue, "logit_lens")
        XCTAssertEqual(LabInternalsOperation.allCases.count, 4)
    }

    func testHeaderDecodesFromEveryFixture() throws {
        let headers = [
            try itTokenize().header, try itLens().header, try itSteer().header, try itSaliency().header,
        ]
        XCTAssertEqual(headers.map(\.operation), [.tokenize, .logitLens, .steer, .saliency])
        for header in headers {
            XCTAssertEqual(header.provenance, "numpy_reference")
            XCTAssertEqual(header.provenanceKind, .numpyReference)
            XCTAssertEqual(header.evidence, "synthetic_fixture")
            XCTAssertEqual(header.backend, "fake")
            XCTAssertFalse(header.isRealModelEvidence)
            XCTAssertEqual(header.modelId, internalsTestModel)
            XCTAssertEqual(header.architecture.numLayers, 4)
            XCTAssertEqual(header.architecture.hiddenSize, 16)
            XCTAssertTrue(header.architecture.tiedEmbeddings)
            XCTAssertNil(header.architecture.quantization)
            XCTAssertEqual(header.timing.totalMs, 12.5)
            XCTAssertEqual(header.lease?.leaseId, "lease-int-1")
            XCTAssertEqual(header.lease?.estimatedBytes, 1_073_741_824)
            XCTAssertEqual(header.lease?.evictedOllamaModels, ["gemma:12b"])
            XCTAssertEqual(header.activeProvider, "mlx_local")
            XCTAssertEqual(header.blackboxActiveProvider, false)
            XCTAssertFalse(header.disclosures.isEmpty)
            XCTAssertEqual(header.prompt.tokenCount, header.prompt.tokenIds.count)
        }
    }

    func testRealModelEvidenceRequiresLiveMlxAndRealModel() throws {
        let real = internalsFixture_tokenize
            .replacingOccurrences(of: "\"provenance\":\"numpy_reference\"", with: "\"provenance\":\"live_mlx\"")
            .replacingOccurrences(of: "\"evidence\":\"synthetic_fixture\"", with: "\"evidence\":\"real_model\"")
        let decoded = try itDecode(LabInternalsTokenizeResponse.self, real)
        XCTAssertEqual(decoded.provenanceKind, .liveMLX)
        XCTAssertTrue(decoded.header.isRealModelEvidence)

        let mislabelled = real.replacingOccurrences(
            of: "\"evidence\":\"real_model\"", with: "\"evidence\":\"synthetic_fixture\"")
        XCTAssertFalse(try itDecode(LabInternalsTokenizeResponse.self, mislabelled).header.isRealModelEvidence)
    }

    func testUnknownProvenanceDegradesToSampleFixture() throws {
        let odd = internalsFixture_tokenize.replacingOccurrences(
            of: "\"provenance\":\"numpy_reference\"", with: "\"provenance\":\"from_the_future\"")
        let decoded = try itDecode(LabInternalsTokenizeResponse.self, odd)
        XCTAssertEqual(decoded.provenanceKind, .sampleFixture)
        XCTAssertEqual(decoded.header.provenanceKind, .sampleFixture)
        XCTAssertFalse(decoded.header.isRealModelEvidence)
    }

    func testTokenizePayload() throws {
        let response = try itTokenize()
        XCTAssertEqual(response.tokenCount, 3)  // "hé" = h + two UTF-8 bytes
        XCTAssertEqual(response.tokens.count, 3)
        XCTAssertEqual(response.tokens[0].piece, "h")
        XCTAssertEqual(response.tokens[0].bytesHex, "68")
        XCTAssertEqual(response.tokens[1].tokenId, 195)
        XCTAssertTrue(response.tokens[1].partialChar)
        XCTAssertTrue(response.tokens[2].partialChar)
        XCTAssertEqual(response.tokens[1].charStart, 1)
        XCTAssertEqual(response.tokens[1].charEnd, 2)
        XCTAssertTrue(response.roundtripExact)
        XCTAssertTrue(response.bytesConcatExact)
        XCTAssertEqual(response.charCount, 2)
        XCTAssertEqual(response.byteCount, 3)
        XCTAssertEqual(response.spanMethod, "byte_alignment")
        XCTAssertNotNil(response.embeddingNormStats)
        // dynamic member lookup + id
        XCTAssertEqual(response.payload.tokenCount, response.tokenCount)
        XCTAssertEqual(response.modelId, internalsTestModel)
    }

    func testLogitLensPayload() throws {
        let response = try itLens()
        XCTAssertEqual(response.layersAnalyzed, [1, 3])
        XCTAssertEqual(response.layers.map(\.name), ["embed", "blocks.1.resid_post", "blocks.3.resid_post"])
        XCTAssertEqual(response.layers.first?.layer, -1)
        XCTAssertEqual(response.topK, 2)
        let check = response.finalLayerCheck
        XCTAssertTrue(check.withinTolerance)
        XCTAssertTrue(check.top1Match)
        XCTAssertLessThanOrEqual(check.maxAbsDiff, check.tolerance)
        XCTAssertEqual(check.method, "full_sequence_projection")
        let last = try XCTUnwrap(response.layers.last?.positions.last)
        XCTAssertTrue(last.top1MatchesFinal)
        XCTAssertEqual(last.top.count, 2)
        XCTAssertEqual(response.target.source, "final_top1")
        XCTAssertEqual(response.positions, [1])
        XCTAssertEqual(response.convergence.entropyByLayerLastPosition.count, 2)
    }

    func testSteerPayload() throws {
        let response = try itSteer()
        XCTAssertEqual(response.layers, [1])
        XCTAssertEqual(response.alpha, 2.0)
        XCTAssertEqual(response.injectPositions, "all")
        XCTAssertTrue(response.alphaZeroParity.checked)
        XCTAssertTrue(response.alphaZeroParity.bitExact)
        XCTAssertEqual(response.alphaZeroParity.maxAbsDiff, 0)
        XCTAssertGreaterThan(response.logitShift.maxAbsDelta, 0)
        XCTAssertEqual(response.logitShift.targets.count, 1)
        XCTAssertEqual(response.logitShift.targets.first?.text, "a")
        XCTAssertEqual(response.baseline.tokenIds.count, 2)
        XCTAssertEqual(response.steered.tokenIds.count, 2)
        XCTAssertEqual(response.maxNewTokens, 2)
        XCTAssertEqual(response.decoding, "greedy")
        XCTAssertEqual(response.vector.mode, "contrastive")
        // Layer-index-keyed maps keep their keys verbatim (no snake_case rewriting).
        XCTAssertNotNil(response.vector.rawNorms["1"])
        XCTAssertNotNil(response.vector.appliedNorms["1"])
    }

    func testSaliencyPayload() throws {
        let response = try itSaliency()
        XCTAssertEqual(response.sequenceLength, 2)
        XCTAssertEqual(response.tokens.count, 2)
        XCTAssertEqual(response.maxSeqLen, 256)
        XCTAssertEqual(response.hardCap, 512)
        XCTAssertEqual(response.foil?.text, "z")
        XCTAssertEqual(response.target.source, "model_argmax")
        XCTAssertEqual(response.position, 1)
        XCTAssertEqual(response.tokens.map(\.normalized).max() ?? 0, 1.0, accuracy: 1e-6)
        XCTAssertFalse(response.gradient.nonfinite)
        XCTAssertEqual(response.objectiveGap, 0, accuracy: 1e-4)
        XCTAssertEqual(response.topPredictions.count, 2)
    }

    func testRequestsEncodeSnakeCaseKeys() throws {
        let steer = LabInternalsSteerRequest(
            modelId: "m", prompt: "p", layers: [3, 5], alpha: -1.5,
            positivePrompts: ["a"], negativePrompts: ["b"], injectPositions: "last",
            maxNewTokens: 7, targetTokens: [" great"])
        let data = try LabDecoderJSON.encoder().encode(steer)
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["model_id"] as? String, "m")
        XCTAssertEqual(json["layers"] as? [Int], [3, 5])
        XCTAssertEqual(json["alpha"] as? Double, -1.5)
        XCTAssertEqual(json["positive_prompts"] as? [String], ["a"])
        XCTAssertEqual(json["negative_prompts"] as? [String], ["b"])
        XCTAssertEqual(json["inject_positions"] as? String, "last")
        XCTAssertEqual(json["max_new_tokens"] as? Int, 7)
        XCTAssertEqual(json["target_tokens"] as? [String], [" great"])
        XCTAssertEqual(json["vector_mode"] as? String, "contrastive")
        XCTAssertEqual(json["use_chat_template"] as? Bool, false)
        XCTAssertNil(json["modelId"])

        let saliency = LabInternalsSaliencyRequest(
            prompt: "p", targetTokenId: 4, foilToken: "z", objective: "logprob", maxSeqLen: 64)
        let sJson = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: LabDecoderJSON.encoder().encode(saliency)) as? [String: Any])
        XCTAssertEqual(sJson["target_token_id"] as? Int, 4)
        XCTAssertEqual(sJson["foil_token"] as? String, "z")
        XCTAssertEqual(sJson["objective"] as? String, "logprob")
        XCTAssertEqual(sJson["max_seq_len"] as? Int, 64)
    }
}

// MARK: - Client

final class PipInternalsClientTests: XCTestCase {
    private struct Captured {
        let method: String
        let path: String
        let authorization: String?
        let pipToken: String?
        let contentType: String?
        let timeout: TimeInterval
        let body: [String: Any]?
    }

    private var captured: [Captured] = []

    override func tearDown() {
        InternalsStubURLProtocol.lock.lock()
        InternalsStubURLProtocol.handler = nil
        InternalsStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    private func makeClient() -> PipLabsAPIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [InternalsStubURLProtocol.self]
        return PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:59997")!,
            token: "tok-internals",
            session: URLSession(configuration: config)
        )
    }

    private func stub(_ respond: @escaping (Captured) throws -> (Int, String)) {
        captured = []
        InternalsStubURLProtocol.lock.lock()
        InternalsStubURLProtocol.handler = { [unowned self] request, body in
            let item = Captured(
                method: request.httpMethod ?? "",
                path: request.url?.path ?? "",
                authorization: request.value(forHTTPHeaderField: "Authorization"),
                pipToken: request.value(forHTTPHeaderField: "X-Pip-Token"),
                contentType: request.value(forHTTPHeaderField: "Content-Type"),
                timeout: request.timeoutInterval,
                body: body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            )
            self.captured.append(item)
            return try respond(item)
        }
        InternalsStubURLProtocol.lock.unlock()
    }

    private func assertCommon(_ call: Captured, path: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(call.method, "POST", file: file, line: line)
        XCTAssertEqual(call.path, path, file: file, line: line)
        XCTAssertEqual(call.authorization, "Bearer tok-internals", file: file, line: line)
        XCTAssertEqual(call.pipToken, "tok-internals", file: file, line: line)
        XCTAssertEqual(call.contentType, "application/json", file: file, line: line)
        XCTAssertEqual(call.timeout, PipLabsAPIClient.internalsTimeout, file: file, line: line)
    }

    func testInternalsTimeoutIsFifteenMinutes() {
        XCTAssertEqual(PipLabsAPIClient.internalsTimeout, 900)
    }

    func testTokenizePostsAndDecodes() async throws {
        stub { _ in (200, internalsFixture_tokenize) }
        let response = try await makeClient().tokenizeInternals(
            LabInternalsTokenizeRequest(modelId: internalsTestModel, prompt: "hé", useChatTemplate: true))
        let call = try XCTUnwrap(captured.first)
        assertCommon(call, path: "/v1/labs/internals/tokenize")
        XCTAssertEqual(call.body?["model_id"] as? String, internalsTestModel)
        XCTAssertEqual(call.body?["prompt"] as? String, "hé")
        XCTAssertEqual(call.body?["use_chat_template"] as? Bool, true)
        XCTAssertEqual(call.body?["include_embedding_norms"] as? Bool, true)
        XCTAssertEqual(response.tokenCount, 3)
        XCTAssertEqual(response.provenanceKind, .numpyReference)
    }

    func testLogitLensPostsAndDecodes() async throws {
        stub { _ in (200, internalsFixture_logitLens) }
        let response = try await makeClient().runLogitLens(
            LabInternalsLogitLensRequest(prompt: "hi", topK: 2, layers: [1], positions: "all"))
        let call = try XCTUnwrap(captured.first)
        assertCommon(call, path: "/v1/labs/internals/logit-lens")
        XCTAssertEqual(call.body?["top_k"] as? Int, 2)
        XCTAssertEqual(call.body?["layers"] as? [Int], [1])
        XCTAssertEqual(call.body?["positions"] as? String, "all")
        XCTAssertEqual(call.body?["layer_stride"] as? Int, 1)
        XCTAssertTrue(response.finalLayerCheck.withinTolerance)
    }

    func testSteerPostsAndDecodes() async throws {
        stub { _ in (200, internalsFixture_steer) }
        let response = try await makeClient().steerActivations(
            LabInternalsSteerRequest(
                prompt: "hi", layers: [1], alpha: 2, positivePrompts: ["a"], negativePrompts: ["b"]))
        let call = try XCTUnwrap(captured.first)
        assertCommon(call, path: "/v1/labs/internals/steer")
        XCTAssertEqual(call.body?["layers"] as? [Int], [1])
        XCTAssertEqual(call.body?["alpha"] as? Double, 2)
        XCTAssertTrue(response.alphaZeroParity.bitExact)
    }

    func testSaliencyPostsAndDecodes() async throws {
        stub { _ in (200, internalsFixture_saliency) }
        let response = try await makeClient().computeSaliency(
            LabInternalsSaliencyRequest(prompt: "hi", foilToken: "z", maxSeqLen: 128))
        let call = try XCTUnwrap(captured.first)
        assertCommon(call, path: "/v1/labs/internals/saliency")
        XCTAssertEqual(call.body?["max_seq_len"] as? Int, 128)
        XCTAssertEqual(call.body?["foil_token"] as? String, "z")
        XCTAssertEqual(response.sequenceLength, 2)
    }

    func testBlackBoxProviderErrorSurfacesAs409() async throws {
        stub { _ in
            (409, #"{"error":{"code":"blackbox_provider","message":"Run Probe on Local MLX to inspect hidden states."}}"#)
        }
        do {
            _ = try await makeClient().tokenizeInternals(LabInternalsTokenizeRequest(prompt: "hi"))
            XCTFail("expected an error")
        } catch let PipChatAPIError.http(status, code, message) {
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "blackbox_provider")
            XCTAssertTrue(message.contains("Run Probe on Local MLX"))
        }
    }

    func testValidationAndUnavailableStatusesMap() async throws {
        stub { call in
            if call.path.hasSuffix("steer") {
                return (422, #"{"error":{"code":"unsupported_architecture","message":"mamba"}}"#)
            }
            return (503, #"{"error":{"code":"mlx_unavailable","message":"MLX is not installed"}}"#)
        }
        let client = makeClient()
        do {
            _ = try await client.steerActivations(
                LabInternalsSteerRequest(prompt: "x", layers: [0], positivePrompts: ["a"], negativePrompts: ["b"]))
            XCTFail("expected an error")
        } catch let PipChatAPIError.http(status, code, _) {
            XCTAssertEqual(status, 422)
            XCTAssertEqual(code, "unsupported_architecture")
        }
        do {
            _ = try await client.computeSaliency(LabInternalsSaliencyRequest(prompt: "x"))
            XCTFail("expected an error")
        } catch let PipChatAPIError.http(status, code, _) {
            XCTAssertEqual(status, 503)
            XCTAssertEqual(code, "mlx_unavailable")
        }
    }

    func testMalformedBodyIsADecodingError() async throws {
        stub { _ in (200, #"{"operation":"tokenize"}"#) }
        do {
            _ = try await makeClient().tokenizeInternals(LabInternalsTokenizeRequest(prompt: "hi"))
            XCTFail("expected an error")
        } catch let PipChatAPIError.decoding(detail) {
            XCTAssertFalse(detail.isEmpty)
        }
    }
}

// MARK: - Store

@MainActor
final class PipInternalsStoreTests: XCTestCase {
    private func blackBoxCaps(local: [String] = [], loaded: String? = nil) -> LabCapabilities {
        itCaps(provider: "local_ollama", kind: "ollama", activeModel: "gemma:12b", loaded: loaded, local: local)
    }

    private func mlxCaps(local: [String] = []) -> LabCapabilities {
        itCaps(provider: "mlx_local", kind: "mlx", activeModel: internalsTestModel, local: local)
    }

    // MARK: state transitions

    func testNoTransportReportsConnectMessage() async {
        let store = PipInternalsStore()
        XCTAssertFalse(store.isConnected)
        XCTAssertFalse(store.canRunProbes)
        await store.run(.tokenize)
        XCTAssertNotNil(store.error(for: .tokenize))
        XCTAssertTrue(store.error(for: .tokenize)?.contains("Connect the Pip engine") ?? false)
        XCTAssertNil(store.tokenizeResult)
        XCTAssertTrue(store.running.isEmpty)
        XCTAssertEqual(store.provenance(for: .tokenize), .sampleFixture)
    }

    func testDefaultTransportThrowsNotConnectedAndClearsRunning() async {
        let store = PipInternalsStore(transport: BareLabsTransport(), capabilities: mlxCaps())
        for op in LabInternalsOperation.allCases {
            if op == .steer { store.steerLayersText = "1" }
            await store.run(op)
            XCTAssertEqual(store.error(for: op), PipChatAPIError.notConnected.description, "\(op)")
            XCTAssertFalse(store.isRunning(op))
        }
        XCTAssertNil(store.tokenizeResult)
        XCTAssertNil(store.lensResult)
        XCTAssertNil(store.steerResult)
        XCTAssertNil(store.saliencyResult)
    }

    func testRunSetsRunningThenStoresResultAndStatus() async throws {
        let mock = MockInternalsTransport(capabilities: mlxCaps())
        let store = PipInternalsStore(transport: mock, capabilities: mlxCaps())
        var observedRunning: [Set<LabInternalsOperation>] = []
        mock.onProbe = { _ in observedRunning.append(store.running) }

        await store.run(.tokenize)
        XCTAssertEqual(observedRunning, [[.tokenize]])
        XCTAssertTrue(store.running.isEmpty)
        XCTAssertNil(store.error(for: .tokenize))
        XCTAssertEqual(store.tokenizeResult?.tokenCount, 3)
        XCTAssertEqual(store.provenance(for: .tokenize), .numpyReference)
        let status = try XCTUnwrap(store.statusMessage)
        XCTAssertTrue(status.contains("NumPy Reference"))
        XCTAssertTrue(status.contains(internalsTestModel))
        XCTAssertTrue(status.contains("3 tokens"))

        await store.run(.logitLens)
        XCTAssertNotNil(store.lensResult)
        XCTAssertTrue(store.statusMessage?.contains("within tolerance") ?? false)
        XCTAssertEqual(store.numLayersHint, 4)

        await store.run(.steer)  // default layer comes from numLayersHint (4 / 2)
        XCTAssertEqual(mock.steerRequests.first?.layers, [2])
        XCTAssertNotNil(store.steerResult)
        XCTAssertTrue(store.statusMessage?.contains("bit-exact") ?? false)

        await store.run(.saliency)
        XCTAssertNotNil(store.saliencyResult)
        XCTAssertTrue(store.statusMessage?.contains("2/256 tokens") ?? false)
        XCTAssertEqual(mock.calls, [.tokenize, .logitLens, .steer, .saliency])
    }

    func testRequestsCarryStoreControls() async throws {
        let mock = MockInternalsTransport(capabilities: mlxCaps())
        let store = PipInternalsStore(transport: mock, capabilities: mlxCaps())
        store.prompt = "  Why is the sky blue?  "
        store.systemPrompt = "  Be terse. "
        store.useChatTemplate = false
        store.lensTopK = 99
        store.lensLayerStride = 0
        store.lensAllPositions = true
        store.lensTargetToken = " Paris"
        store.saliencyUseLogprob = true
        store.saliencyMaxSeqLen = 9_999
        store.saliencyTargetToken = " "
        store.saliencyFoilToken = "Rome"

        await store.run(.logitLens)
        await store.run(.saliency)
        let lens = try XCTUnwrap(mock.lensRequests.first)
        XCTAssertEqual(lens.prompt, "  Why is the sky blue?  ")
        XCTAssertEqual(lens.systemPrompt, "Be terse.")
        XCTAssertFalse(lens.useChatTemplate)
        XCTAssertEqual(lens.topK, 20)  // clamped
        XCTAssertEqual(lens.layerStride, 1)  // clamped
        XCTAssertEqual(lens.positions, "all")
        XCTAssertEqual(lens.targetToken, " Paris")  // leading space preserved
        XCTAssertNil(lens.modelId)
        let saliency = try XCTUnwrap(mock.saliencyRequests.first)
        XCTAssertEqual(saliency.objective, "logprob")
        XCTAssertEqual(saliency.maxSeqLen, 512)  // clamped to the hard cap
        XCTAssertNil(saliency.targetToken)  // whitespace-only target dropped
        XCTAssertEqual(saliency.foilToken, "Rome")
    }

    func testErrorMappingFromDaemonAndBuildErrors() async {
        let mock = MockInternalsTransport(capabilities: mlxCaps())
        let store = PipInternalsStore(transport: mock, capabilities: mlxCaps())
        mock.failure = PipChatAPIError.http(status: 400, code: "sequence_too_long", message: "40 tokens > cap 8")
        await store.run(.saliency)
        XCTAssertTrue(store.error(for: .saliency)?.contains("sequence_too_long") ?? false)
        XCTAssertTrue(store.error(for: .saliency)?.contains("40 tokens") ?? false)
        XCTAssertNil(store.saliencyResult)
        XCTAssertFalse(store.isRunning(.saliency))

        store.prompt = "   "
        await store.run(.tokenize)
        XCTAssertEqual(store.error(for: .tokenize), PipInternalsStore.BuildError.emptyPrompt.description)

        store.prompt = "ok"
        store.steerLayersText = ""
        let before = mock.calls.count
        await store.run(.steer)  // no layers and no architecture hint yet
        XCTAssertTrue(store.error(for: .steer)?.contains("at least one steering layer") ?? false)
        XCTAssertEqual(mock.calls.count, before)

        store.steerLayersText = "a"
        await store.run(.steer)
        XCTAssertTrue(store.error(for: .steer)?.contains("block indices") ?? false)

        // A later success clears that operation's error and supplies an architecture hint.
        mock.failure = nil
        await store.run(.saliency)
        XCTAssertNil(store.error(for: .saliency))

        store.dismissMessages()
        XCTAssertTrue(store.errors.isEmpty)
        XCTAssertNil(store.statusMessage)
    }

    func testTransportDetachClearsResults() async {
        let mock = MockInternalsTransport(capabilities: mlxCaps())
        let store = PipInternalsStore(transport: mock, capabilities: mlxCaps())
        await store.run(.tokenize)
        XCTAssertNotNil(store.tokenizeResult)
        store.attachTransport(nil)
        XCTAssertFalse(store.isConnected)
        XCTAssertNil(store.tokenizeResult)
        XCTAssertNil(store.capabilities)
    }

    // MARK: parsing helpers

    func testParseHelpers() throws {
        XCTAssertEqual(try PipInternalsStore.parseLayers("8, 12 12\n3"), [8, 12, 3])
        XCTAssertEqual(try PipInternalsStore.parseLayers(""), [])
        XCTAssertThrowsError(try PipInternalsStore.parseLayers("-1"))
        XCTAssertThrowsError(try PipInternalsStore.parseLayers("x"))
        XCTAssertThrowsError(try PipInternalsStore.parseLayers("0,1,2,3,4,5,6,7,8"))
        XCTAssertEqual(PipInternalsStore.parseLines(" a \n\n b\n"), ["a", "b"])
        XCTAssertEqual(PipInternalsStore.parseList(" great,  terrible ,, "), [" great", "  terrible"])
    }

    // MARK: black-box gating

    func testBlackBoxProviderGatesProbesUntilLocalModelChosen() async throws {
        let mock = MockInternalsTransport(capabilities: blackBoxCaps(local: ["local/a"]))
        let store = PipInternalsStore(transport: mock, capabilities: blackBoxCaps(local: ["local/a"]))
        XCTAssertTrue(store.activeProviderIsBlackBox)
        XCTAssertTrue(store.isOllamaActive)
        XCTAssertTrue(store.needsLocalMlxChoice)
        XCTAssertFalse(store.canRunProbes)
        let disclosure = try XCTUnwrap(store.blackBoxDisclosure)
        XCTAssertTrue(disclosure.contains("Ollama"))
        XCTAssertTrue(disclosure.contains("gemma:12b"))
        XCTAssertTrue(disclosure.contains("black-box"))

        await store.run(.logitLens)
        XCTAssertTrue(mock.calls.isEmpty, "a black-box provider must never reach the daemon")
        XCTAssertTrue(store.error(for: .logitLens)?.contains("Run Probe on Local MLX") ?? false)

        store.probeModelId = "  local/a  "
        XCTAssertFalse(store.needsLocalMlxChoice)
        XCTAssertTrue(store.canRunProbes)
        XCTAssertEqual(store.requestModelId, "local/a")
        await store.run(.logitLens)
        XCTAssertEqual(mock.lensRequests.first?.modelId, "local/a")
        XCTAssertNotNil(store.lensResult)
    }

    func testLocalMlxProviderIsNotGated() {
        let store = PipInternalsStore(transport: MockInternalsTransport(capabilities: mlxCaps()), capabilities: mlxCaps())
        XCTAssertFalse(store.activeProviderIsBlackBox)
        XCTAssertNil(store.blackBoxDisclosure)
        XCTAssertFalse(store.needsLocalMlxChoice)
        XCTAssertTrue(store.canRunProbes)
        XCTAssertNil(store.requestModelId)  // daemon uses the active Local MLX model
    }

    func testUnknownCapabilitiesDoNotGate() {
        let store = PipInternalsStore(transport: MockInternalsTransport(capabilities: mlxCaps()))
        XCTAssertFalse(store.activeProviderIsBlackBox)
        XCTAssertTrue(store.canRunProbes)
    }

    func testRunProbeOnLocalMlxModelPreference() async {
        // override > preferred (if discovered) > loaded > first local
        let locals = ["local/a", "local/b", "local/c"]

        var store = PipInternalsStore(capabilities: blackBoxCaps(local: locals, loaded: "local/c"))
        store.setPreferredModelProvider { "local/b" }
        XCTAssertEqual(store.suggestedLocalModelId, "local/b")
        store.setPreferredModelProvider { "not/discovered" }
        XCTAssertEqual(store.suggestedLocalModelId, "local/c")  // falls through to loaded
        store.probeModelId = "local/a"
        XCTAssertEqual(store.suggestedLocalModelId, "local/a")

        store = PipInternalsStore(capabilities: blackBoxCaps(local: locals))
        XCTAssertEqual(store.suggestedLocalModelId, "local/a")  // first local; Ollama's model is not used

        store = PipInternalsStore(capabilities: blackBoxCaps())
        XCTAssertNil(store.suggestedLocalModelId)

        store = PipInternalsStore(capabilities: mlxCaps())
        XCTAssertEqual(store.suggestedLocalModelId, internalsTestModel)  // active model when not black-box
    }

    func testRunProbeOnLocalMlxRunsTokenizeAndLensWithChosenModel() async {
        let caps = blackBoxCaps(local: ["local/a", "local/b"])
        let mock = MockInternalsTransport(capabilities: caps)
        let store = PipInternalsStore(transport: mock, capabilities: caps)
        store.setPreferredModelProvider { "local/b" }

        await store.runProbeOnLocalMLX()
        XCTAssertEqual(store.probeModelId, "local/b")
        XCTAssertEqual(mock.calls, [.tokenize, .logitLens])
        XCTAssertEqual(mock.tokenizeRequests.first?.modelId, "local/b")
        XCTAssertEqual(mock.lensRequests.first?.modelId, "local/b")
        XCTAssertNotNil(store.tokenizeResult)
        XCTAssertNotNil(store.lensResult)
        XCTAssertFalse(store.needsLocalMlxChoice)
    }

    func testRunProbeOnLocalMlxWithoutAnyLocalModelExplains() async {
        let caps = blackBoxCaps()
        let mock = MockInternalsTransport(capabilities: caps)
        let store = PipInternalsStore(transport: mock, capabilities: caps)
        await store.runProbeOnLocalMLX()
        XCTAssertTrue(mock.calls.isEmpty)
        XCTAssertTrue(store.error(for: .logitLens)?.contains("No local MLX checkpoint") ?? false)
        XCTAssertEqual(store.probeModelId, "")
    }

    // MARK: inspect

    private func turns() -> [ChatTurn] {
        [
            ChatTurn(id: "u1", threadId: "t1", sequence: 1, role: "user", content: "first question"),
            ChatTurn(id: "a1", threadId: "t1", sequence: 2, role: "assistant", content: "first answer", modelId: "gemma:12b"),
            ChatTurn(id: "u2", threadId: "t1", sequence: 3, role: "user", content: "second question"),
            ChatTurn(id: "u3", threadId: "t1", sequence: 4, role: "user", content: "third question"),
            ChatTurn(id: "a2", threadId: "t1", sequence: 5, role: "assistant", content: "second answer", modelId: ""),
        ]
    }

    func testInspectRequestUsesNearestPrecedingUserTurn() throws {
        let first = try XCTUnwrap(PipInternalsInspectRequest.from(turns: turns(), assistantTurnId: "a1"))
        XCTAssertEqual(first.prompt, "first question")
        XCTAssertEqual(first.turnId, "a1")
        XCTAssertEqual(first.threadId, "t1")
        XCTAssertEqual(first.assistantText, "first answer")
        XCTAssertEqual(first.modelId, "gemma:12b")
        XCTAssertNil(first.systemPrompt)

        let second = try XCTUnwrap(
            PipInternalsInspectRequest.from(turns: turns(), assistantTurnId: "a2", systemPrompt: "  Be terse.  "))
        XCTAssertEqual(second.prompt, "third question")  // nearest, not the first
        XCTAssertEqual(second.systemPrompt, "Be terse.")
        XCTAssertNil(second.modelId)  // empty model id -> nil

        let blank = PipInternalsInspectRequest.from(turns: turns(), assistantTurnId: "a2", systemPrompt: "   ")
        XCTAssertNil(blank?.systemPrompt)
    }

    func testInspectRequestNilForUserTurnUnknownTurnOrNoPrecedingUser() {
        XCTAssertNil(PipInternalsInspectRequest.from(turns: turns(), assistantTurnId: "u1"))
        XCTAssertNil(PipInternalsInspectRequest.from(turns: turns(), assistantTurnId: "missing"))
        let lonely = [ChatTurn(id: "a0", threadId: "t", sequence: 1, role: "assistant", content: "hi")]
        XCTAssertNil(PipInternalsInspectRequest.from(turns: lonely, assistantTurnId: "a0"))
        XCTAssertNil(PipInternalsInspectRequest.from(turns: [], assistantTurnId: "a0"))
    }

    func testPrepareInspectPrepopulatesWithoutNetwork() {
        let caps = mlxCaps(local: ["gemma:12b"])
        let mock = MockInternalsTransport(capabilities: caps)
        let store = PipInternalsStore(transport: mock, capabilities: caps)
        store.useChatTemplate = false
        store.prepareInspect(
            PipInternalsInspectRequest(
                turnId: "a1", threadId: "t1", prompt: "Why?", systemPrompt: "Sys", modelId: "gemma:12b"))
        XCTAssertEqual(store.prompt, "Why?")
        XCTAssertEqual(store.systemPrompt, "Sys")
        XCTAssertTrue(store.useChatTemplate)
        XCTAssertEqual(store.requestedPanel, .logitLens)
        XCTAssertEqual(store.inspectSequence, 1)
        XCTAssertEqual(store.lastInspect?.turnId, "a1")
        XCTAssertEqual(store.probeModelId, "gemma:12b")  // turn model is a discovered local checkpoint
        XCTAssertTrue(mock.calls.isEmpty)
        store.prepareInspect(PipInternalsInspectRequest(turnId: "a2", prompt: "Again", modelId: "unavailable"))
        XCTAssertEqual(store.inspectSequence, 2)
        XCTAssertNil(store.requestModelId)
    }

    func testUnavailableTurnModelKeepsExplicitLocalChoice() {
        let store = PipInternalsStore(capabilities: blackBoxCaps(local: ["local/turn", "local/manual"]))
        store.prepareInspect(PipInternalsInspectRequest(turnId: "a1", prompt: "First", modelId: "local/turn"))
        store.probeModelId = "local/manual"
        store.prepareInspect(PipInternalsInspectRequest(turnId: "a2", prompt: "Second", modelId: "unavailable"))
        XCTAssertEqual(store.requestModelId, "local/manual")
        XCTAssertFalse(store.needsLocalMlxChoice)
    }

    func testSupersededInspectCannotPublishErrorClearNewRunOrStartLens() async {
        let caps = mlxCaps()
        let mock = MockInternalsTransport(capabilities: caps)
        let store = PipInternalsStore(transport: mock, capabilities: caps)
        let oldStarted = expectation(description: "old tokenizer suspended")
        let newStarted = expectation(description: "new tokenizer suspended")
        var pending: [String: CheckedContinuation<Void, Error>] = [:]
        mock.beforeTokenize = { request in
            try await withCheckedThrowingContinuation { continuation in
                pending[request.prompt] = continuation
                (request.prompt == "First" ? oldStarted : newStarted).fulfill()
            }
        }

        let oldRun = Task {
            await store.inspect(PipInternalsInspectRequest(turnId: "a1", prompt: "First"))
        }
        await fulfillment(of: [oldStarted], timeout: 2)
        let newRun = Task {
            await store.inspect(PipInternalsInspectRequest(turnId: "a2", prompt: "Second"))
        }
        await fulfillment(of: [newStarted], timeout: 2)

        pending.removeValue(forKey: "First")?.resume(throwing: PipChatAPIError.notConnected)
        await oldRun.value
        XCTAssertTrue(store.isRunning(.tokenize))
        XCTAssertNil(store.error(for: .tokenize))
        XCTAssertNil(store.statusMessage)
        XCTAssertTrue(mock.lensRequests.isEmpty)

        pending.removeValue(forKey: "Second")?.resume()
        await newRun.value
        XCTAssertEqual(mock.lensRequests.map(\.prompt), ["Second"])
        XCTAssertNotNil(store.tokenizeResult)
        XCTAssertNotNil(store.lensResult)
        XCTAssertTrue(store.running.isEmpty)
    }

    func testCancelledInspectIgnoresSuccessfulTokenizeAndSkipsLens() async {
        let caps = mlxCaps()
        let mock = MockInternalsTransport(capabilities: caps)
        let store = PipInternalsStore(transport: mock, capabilities: caps)
        let started = expectation(description: "tokenizer suspended")
        var pending: CheckedContinuation<Void, Error>?
        mock.beforeTokenize = { _ in
            try await withCheckedThrowingContinuation { continuation in
                pending = continuation
                started.fulfill()
            }
        }

        let run = Task { await store.runInspectProbes() }
        await fulfillment(of: [started], timeout: 2)
        run.cancel()
        pending?.resume()
        await run.value

        XCTAssertNil(store.tokenizeResult)
        XCTAssertNil(store.statusMessage)
        XCTAssertNil(store.error(for: .tokenize))
        XCTAssertEqual(mock.calls, [.tokenize])
        XCTAssertTrue(store.running.isEmpty)
    }
}

// MARK: - PipChatStore.inspectInInternals routing

@MainActor
final class PipInternalsInspectRoutingTests: XCTestCase {
    private func thread(system: String = "Be terse.") -> ChatThread {
        ChatThread(
            id: "t1", title: "Chat", workspacePath: "/tmp", modelId: "gemma:12b",
            providerPreset: ChatProviderPreset.localOllama.rawValue, systemPrompt: system,
            reasoningEffort: ChatReasoningEffort.off.rawValue, createdAtMs: 1, updatedAtMs: 2,
            turnCount: 2, toolCallCount: 0)
    }

    private func makeStore(
        caps: LabCapabilities,
        assistantModel: String = "gemma:12b"
    ) async -> (PipChatStore, MockInternalsTransport) {
        let fake = FakeChatTransport()
        let t = thread()
        fake.threads = [t]
        fake.details[t.id] = ChatThreadDetail(
            thread: t,
            turns: [
                ChatTurn(id: "u1", threadId: "t1", sequence: 1, role: "user", content: "What is 2+2?"),
                ChatTurn(id: "a1", threadId: "t1", sequence: 2, role: "assistant", content: "4", modelId: assistantModel),
            ])
        let labs = MockInternalsTransport(capabilities: caps)
        let store = PipChatStore(transport: fake, labsTransport: labs, secrets: FakeChatSecrets())
        await store.selectThread("t1")
        await store.refreshLabsTelemetry()
        return (store, labs)
    }

    func testRoutesToLlmLabPrepopulatesAndRunsProbes() async throws {
        let caps = itCaps(provider: "mlx_local", kind: "mlx", activeModel: internalsTestModel)
        let (store, labs) = await makeStore(caps: caps, assistantModel: internalsTestModel)

        let request = store.inspectInInternals(turnId: "a1")
        XCTAssertEqual(request?.prompt, "What is 2+2?")
        XCTAssertEqual(store.activeLabsTab, .llm)
        XCTAssertFalse(store.isInspectorVisible)
        let internals = store.internalsStore
        XCTAssertEqual(internals.prompt, "What is 2+2?")
        XCTAssertEqual(internals.systemPrompt, "Be terse.")
        XCTAssertEqual(internals.requestedPanel, .logitLens)
        XCTAssertEqual(internals.inspectSequence, 1)
        XCTAssertEqual(internals.lastInspect?.turnId, "a1")

        await store.internalsInspectTask?.value
        XCTAssertEqual(labs.calls, [.tokenize, .logitLens])
        XCTAssertEqual(labs.lensRequests.first?.prompt, "What is 2+2?")
        XCTAssertEqual(labs.lensRequests.first?.systemPrompt, "Be terse.")
        XCTAssertNotNil(internals.tokenizeResult)
        XCTAssertNotNil(internals.lensResult)
    }

    func testRunProbesFalseOnlyPrepopulates() async {
        let caps = itCaps(provider: "mlx_local", kind: "mlx", activeModel: internalsTestModel)
        let (store, labs) = await makeStore(caps: caps)
        XCTAssertNotNil(store.inspectInInternals(turnId: "a1", runProbes: false))
        XCTAssertNil(store.internalsInspectTask)
        XCTAssertEqual(store.activeLabsTab, .llm)
        XCTAssertEqual(store.internalsStore.prompt, "What is 2+2?")
        XCTAssertTrue(labs.calls.isEmpty)
    }

    func testBlackBoxWithoutLocalModelRunsNoProbeAndDisclosesWhy() async throws {
        let caps = itCaps(provider: "local_ollama", kind: "ollama", activeModel: "gemma:12b")
        let (store, labs) = await makeStore(caps: caps)

        XCTAssertNotNil(store.inspectInInternals(turnId: "a1"))
        XCTAssertNil(store.internalsInspectTask)
        XCTAssertEqual(store.activeLabsTab, .llm)
        XCTAssertEqual(store.internalsStore.prompt, "What is 2+2?")
        XCTAssertTrue(store.internalsStore.needsLocalMlxChoice)
        let status = try XCTUnwrap(store.internalsStore.statusMessage)
        XCTAssertTrue(status.contains("black-box"))
        XCTAssertTrue(status.contains("Run Probe on Local MLX"))
        await Task.yield()
        XCTAssertTrue(labs.calls.isEmpty)
        XCTAssertNil(store.internalsStore.lensResult)
    }

    func testBlackBoxWithDiscoveredTurnModelRunsOnThatLocalCheckpoint() async throws {
        let caps = itCaps(
            provider: "local_ollama", kind: "ollama", activeModel: "gemma:12b", local: [internalsTestModel])
        let (store, labs) = await makeStore(caps: caps, assistantModel: internalsTestModel)

        XCTAssertNotNil(store.inspectInInternals(turnId: "a1"))
        XCTAssertEqual(store.internalsStore.probeModelId, internalsTestModel)
        await store.internalsInspectTask?.value
        XCTAssertEqual(labs.calls, [.tokenize, .logitLens])
        XCTAssertEqual(labs.lensRequests.first?.modelId, internalsTestModel)
    }

    func testUserTurnAndUnknownTurnAreRejectedWithoutSideEffects() async {
        let caps = itCaps(provider: "mlx_local", kind: "mlx", activeModel: internalsTestModel)
        let (store, labs) = await makeStore(caps: caps)
        XCTAssertNil(store.inspectInInternals(turnId: "u1"))
        XCTAssertNil(store.inspectInInternals(turnId: "nope"))
        XCTAssertNil(store.activeLabsTab)
        XCTAssertEqual(store.internalsStore.inspectSequence, 0)
        XCTAssertNil(store.internalsInspectTask)
        XCTAssertTrue(labs.calls.isEmpty)
    }

    func testCapabilitiesFlowFromTelemetryIntoInternalsStore() async {
        let caps = itCaps(provider: "local_ollama", kind: "ollama", activeModel: "gemma:12b", local: ["x/y"])
        let (store, _) = await makeStore(caps: caps)
        XCTAssertEqual(store.internalsStore.capabilities?.activeProvider, "local_ollama")
        XCTAssertEqual(store.internalsStore.localMlxModelIds, ["x/y"])
    }
}
