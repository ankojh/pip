// Pip v2 · Chat·3 wire model tests.
//
// Round-trips the daemon's JSON shapes (snake_case wire keys, strict field
// names), the verbatim approval banner, and the markdown block splitter. All
// fixtures are invented; nothing here touches a socket or the Keychain.

import Foundation
import PipSchema
import PipShell
import XCTest

final class PipChatModelsTests: XCTestCase {
    func testDecodesThreadDetailFromDaemonShape() throws {
        let json = """
        {
          "thread": {
            "id": "thr_1",
            "title": "Refactor parser",
            "workspace_path": "/Users/dev/project",
            "model_id": "gemma:12b",
            "provider_preset": "local_ollama",
            "system_prompt": "",
            "reasoning_effort": "medium",
            "created_at_ms": 1000,
            "updated_at_ms": 2000,
            "turn_count": 2,
            "tool_call_count": 1
          },
          "turns": [
            {
              "id": "turn_1",
              "thread_id": "thr_1",
              "sequence": 0,
              "role": "user",
              "content": "hello",
              "reasoning_text": "",
              "reasoning_provenance": "unavailable",
              "thinking_tokens": null,
              "prompt_tokens": null,
              "completion_tokens": null,
              "ttft_ms": null,
              "total_ms": null,
              "model_id": "",
              "status": "completed",
              "config_snapshot": {},
              "created_at_ms": 1100,
              "tool_calls": []
            },
            {
              "id": "turn_2",
              "thread_id": "thr_1",
              "sequence": 1,
              "role": "assistant",
              "content": "hi there",
              "reasoning_text": "thought",
              "reasoning_provenance": "native",
              "thinking_tokens": 4,
              "prompt_tokens": 10,
              "completion_tokens": 6,
              "ttft_ms": 210.5,
              "total_ms": 1420.0,
              "model_id": "gemma:12b",
              "status": "completed",
              "config_snapshot": {"temperature": 0.7},
              "created_at_ms": 1200,
              "tool_calls": [
                {
                  "call_id": "c1",
                  "tool_name": "read_file",
                  "arguments": {"path": "a.py"},
                  "risk_level": "read",
                  "approval_status": "auto",
                  "output_text": "L1-L84",
                  "is_error": false,
                  "duration_ms": 8
                }
              ]
            }
          ]
        }
        """
        let detail = try ChatJSON.decoder().decode(ChatThreadDetail.self, from: Data(json.utf8))
        XCTAssertEqual(detail.thread.id, "thr_1")
        XCTAssertEqual(detail.thread.workspacePath, "/Users/dev/project")
        XCTAssertEqual(detail.thread.modelId, "gemma:12b")
        XCTAssertEqual(detail.thread.reasoningEffort, "medium")
        XCTAssertEqual(detail.turns.count, 2)
        let assistant = detail.turns[1]
        XCTAssertEqual(assistant.reasoningProvenance, "native")
        XCTAssertEqual(assistant.thinkingTokens, 4)
        XCTAssertEqual(assistant.ttftMs, 210.5)
        XCTAssertEqual(assistant.configSnapshot["temperature"], .double(0.7))
        XCTAssertEqual(assistant.toolCalls.count, 1)
        XCTAssertEqual(assistant.toolCalls[0].approvalStatus, .auto)
        XCTAssertEqual(assistant.toolCalls[0].durationMs, 8)
    }

    func testDecodesRuntimeConfigWithToolPolicies() throws {
        let json = """
        {
          "provider_preset": "remote_openai_compatible",
          "base_url": "https://api.deepseek.com/v1",
          "allow_remote": true,
          "default_model": "deepseek-chat",
          "reasoning_effort": "high",
          "temperature": 0.4,
          "top_p": 0.9,
          "max_tokens": 4096,
          "max_steps": 12,
          "system_prompt": "be concise",
          "tool_policies": {"write_file": "ask", "run_shell": "disabled"}
        }
        """
        let config = try ChatJSON.decoder().decode(ChatRuntimeConfig.self, from: Data(json.utf8))
        XCTAssertEqual(config.providerPreset, .remoteOpenAICompatible)
        XCTAssertEqual(config.baseUrl, "https://api.deepseek.com/v1")
        XCTAssertTrue(config.allowRemote)
        XCTAssertEqual(config.toolPolicies["run_shell"], .disabled)
        XCTAssertEqual(config.resolvedBaseURL, "https://api.deepseek.com/v1")
    }

    func testResolvedBaseURLFallsBackToPresetDefault() {
        let config = ChatRuntimeConfig(providerPreset: .localLMStudio, baseUrl: "")
        XCTAssertEqual(config.resolvedBaseURL, "http://127.0.0.1:1234/v1")
    }

    func testDecodesToolListing() throws {
        let json = """
        {
          "tools": [
            {
              "name": "run_shell",
              "description": "run a command",
              "risk_level": "shell",
              "policy": "ask",
              "parameters": {"type": "object"}
            }
          ]
        }
        """
        let response = try ChatJSON.decoder().decode(ChatToolListResponse.self, from: Data(json.utf8))
        XCTAssertEqual(response.tools.count, 1)
        XCTAssertEqual(response.tools[0].name, "run_shell")
        XCTAssertEqual(response.tools[0].riskLevel, .shell)
        XCTAssertEqual(response.tools[0].policy, .ask)
    }

    func testEncodesSendMessageRequestWithSnakeCaseAndNoNils() throws {
        let request = ChatSendMessageRequest(
            content: "hi",
            modelId: "gemma:12b",
            reasoningEffort: .low,
            workspacePath: nil
        )
        let data = try ChatJSON.encoder().encode(request)
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        XCTAssertEqual(object?["content"] as? String, "hi")
        XCTAssertEqual(object?["model_id"] as? String, "gemma:12b")
        XCTAssertEqual(object?["reasoning_effort"] as? String, "low")
        XCTAssertNil(object?["workspace_path"])
    }

    func testEncodesApprovalRequest() throws {
        let data = try ChatJSON.encoder().encode(
            ChatApprovalRequest(toolCallId: "c1", decision: .allowSession)
        )
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        XCTAssertEqual(object?["tool_call_id"] as? String, "c1")
        XCTAssertEqual(object?["decision"] as? String, "allow_session")
    }

    // MARK: - Approval banner verbatim payloads

    private func pending(arguments: [String: JSONValue]) -> ChatPendingApproval {
        ChatPendingApproval(
            runId: "r1",
            callId: "c1",
            toolName: "write_file",
            arguments: arguments,
            riskLevel: .write
        )
    }

    func testBannerShowsExactPathAndContentVerbatim() {
        let approval = pending(
            arguments: [
                "path": .string("/Users/dev/project/engine/pip_chat/reasoning.py"),
                "content": .string("def parse():\n    return 1"),
            ]
        )
        let entries = approval.bannerEntries
        XCTAssertEqual(
            entries.map(\.label),
            ["Path", "Content"]
        )
        XCTAssertEqual(entries[0].value, "/Users/dev/project/engine/pip_chat/reasoning.py")
        XCTAssertEqual(entries[1].value, "def parse():\n    return 1")
    }

    func testBannerShowsExactShellCommand() {
        let approval = pending(
            arguments: [
                "command": .string("pytest tests/chat/ -x --tb=short"),
            ]
        )
        XCTAssertEqual(approval.bannerEntries.first?.label, "Command")
        XCTAssertEqual(
            approval.bannerEntries.first?.value,
            "pytest tests/chat/ -x --tb=short"
        )
    }

    func testBannerFallsBackToFullArgumentJSONWhenShapeUnknown() {
        let approval = pending(
            arguments: [
                "pattern": .string("parse_stream"),
                "limit": .int(5),
            ]
        )
        XCTAssertEqual(approval.bannerEntries.first?.label, "Arguments")
        let value = approval.bannerEntries.first?.value ?? ""
        XCTAssertTrue(value.contains("parse_stream"))
        XCTAssertTrue(value.contains("limit"))
        XCTAssertTrue(value.contains("5"))
    }

    // MARK: - Markdown block parsing

    func testMarkdownParsesHeadingsBulletsNumberedItemsAndParagraphs() {
        let source = """
        # Title

        A paragraph with **bold** and `code`.

        - first
        - second

        1. one
        2. two
        """
        let blocks = ChatMarkdownParser.parse(source)
        XCTAssertEqual(blocks.count, 6)
        XCTAssertEqual(blocks[0], .heading(level: 1, text: "Title"))
        XCTAssertEqual(blocks[1], .paragraph(text: "A paragraph with **bold** and `code`."))
        XCTAssertEqual(blocks[2], .bullet(text: "first"))
        XCTAssertEqual(blocks[3], .bullet(text: "second"))
        XCTAssertEqual(blocks[4], .numbered(index: 1, text: "one"))
        XCTAssertEqual(blocks[5], .numbered(index: 2, text: "two"))
    }

    func testMarkdownKeepsFencedCodeBlocksIntactWithLanguage() {
        let source = """
        Before.

        ```swift
        let x = 1
        // line with `backticks` and # hashes
        ```

        After.
        """
        let blocks = ChatMarkdownParser.parse(source)
        XCTAssertEqual(blocks.count, 3)
        XCTAssertEqual(blocks[0], .paragraph(text: "Before."))
        XCTAssertEqual(
            blocks[1],
            .code(language: "swift", code: "let x = 1\n// line with `backticks` and # hashes")
        )
        XCTAssertEqual(blocks[2], .paragraph(text: "After."))
    }

    func testMarkdownUnterminatedFenceKeepsRestAsCode() {
        let blocks = ChatMarkdownParser.parse("```\nline one\nline two")
        XCTAssertEqual(blocks, [.code(language: nil, code: "line one\nline two")])
    }

    // MARK: - Time formatting

    func testDurationFormatting() {
        XCTAssertEqual(ChatTimeFormat.duration(ms: nil), "—")
        XCTAssertEqual(ChatTimeFormat.duration(ms: 8), "8ms")
        XCTAssertEqual(ChatTimeFormat.duration(ms: 1420), "1.4s")
    }

    func testRelativeTimeLabels() {
        let now = 200_000_000
        XCTAssertEqual(ChatTimeFormat.relativeLabel(nowMs: now, createdAtMs: 0), "just now")
        XCTAssertEqual(ChatTimeFormat.relativeLabel(nowMs: now, createdAtMs: now - 5_000), "just now")
        XCTAssertEqual(ChatTimeFormat.relativeLabel(nowMs: now, createdAtMs: now - 300_000), "5m ago")
        XCTAssertEqual(ChatTimeFormat.relativeLabel(nowMs: now, createdAtMs: now - 7_200_000), "2h ago")
        XCTAssertEqual(
            ChatTimeFormat.relativeLabel(nowMs: now, createdAtMs: now - 2 * 86_400_000),
            "2d ago"
        )
    }

    // MARK: - HTTP client wire regressions

    private final class StubURLProtocol: URLProtocol {
        static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            guard let handler = Self.handler else {
                client?.urlProtocol(self, didFailWithError: URLError(.unknown))
                return
            }
            do {
                let (response, data) = try handler(request)
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: data)
                client?.urlProtocolDidFinishLoading(self)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
            }
        }

        override func stopLoading() {}
    }

    func testHTTPClientGetRequestsSendNoBodyAndCarryToken() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubURLProtocol.self]
        let session = URLSession(configuration: config)

        var capturedMethod: String?
        var capturedBody: Data?
        var capturedStream: InputStream?
        var capturedToken: String?
        StubURLProtocol.handler = { req in
            capturedMethod = req.httpMethod
            capturedBody = req.httpBody
            capturedStream = req.httpBodyStream
            capturedToken = req.value(forHTTPHeaderField: "X-Pip-Token")
            let response = HTTPURLResponse(
                url: req.url!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            let body = Data(#"{"status":"ok","engine_version":"0.3.0","uptime_s":0.5,"provider_preset":"local_ollama","base_url":"http://127.0.0.1:11434/v1","model":"gemma4","model_count":1,"active_runs":0}"#.utf8)
            return (response, body)
        }
        defer { StubURLProtocol.handler = nil }

        let client = PipChatHTTPClient(
            baseURL: URL(string: "http://127.0.0.1:59999")!,
            token: "tok-test-123",
            session: session
        )
        let health = try await client.health()

        XCTAssertEqual(capturedMethod, "GET")
        XCTAssertNil(capturedBody, "GET requests must never attach an httpBody")
        XCTAssertNil(capturedStream, "GET requests must never attach an httpBodyStream")
        XCTAssertEqual(capturedToken, "tok-test-123")
        XCTAssertEqual(health.model, "gemma4")
    }
}
