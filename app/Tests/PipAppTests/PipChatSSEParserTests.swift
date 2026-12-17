// Pip v2 · Chat·3 SSE parser tests.
//
// Deterministic byte-level fixtures: the parser must decode frames identically
// no matter where chunk boundaries fall — including inside a multi-byte UTF-8
// character — and must survive comments, CRLF, malformed fields and streams
// that end without a blank terminator. All invented data; no network, no
// Python, no desktop effect.

import Foundation
import PipShell
import XCTest

final class PipChatSSEParserTests: XCTestCase {
    private let frameA = "event: run_started\ndata: {\"run_id\":\"r1\",\"thread_id\":\"t1\",\"turn_id\":\"u1\",\"model_id\":\"m1\"}\n\n"
    private let frameB = "event: content_delta\ndata: {\"run_id\":\"r1\",\"text\":\"héllo — Δ\",\"step\":1}\n\n"

    private func frames(_ source: String) -> [PipSSEFrame] {
        var parser = PipSSEParser()
        return parser.consume(Data(source.utf8))
    }

    func testSingleFrameInOneChunk() {
        let parsed = frames(frameA)
        XCTAssertEqual(parsed.count, 1)
        XCTAssertEqual(parsed[0].event, "run_started")
        XCTAssertEqual(
            parsed[0].data,
            #"{"run_id":"r1","thread_id":"t1","turn_id":"u1","model_id":"m1"}"#
        )
    }

    func testTwoFramesInOneChunk() {
        let parsed = frames(frameA + frameB)
        XCTAssertEqual(parsed.count, 2)
        XCTAssertEqual(parsed[0].event, "run_started")
        XCTAssertEqual(parsed[1].event, "content_delta")
    }

    func testDecodesIdenticallyAtEveryChunkBoundary() {
        let source = frameA + frameB
        let data = Data(source.utf8)
        let reference = frames(source)
        for split in 0...data.count {
            var parser = PipSSEParser()
            var result: [PipSSEFrame] = []
            result += parser.consume(Data(data.prefix(split)))
            result += parser.consume(Data(data.suffix(data.count - split)))
            XCTAssertEqual(result, reference, "boundary \(split) changed the parse")
        }
    }

    func testByteByByteFeedingIsEquivalent() {
        let source = frameA + frameB
        var parser = PipSSEParser()
        var result: [PipSSEFrame] = []
        for byte in Data(source.utf8) {
            result += parser.consume(Data([byte]))
        }
        XCTAssertEqual(result, frames(source))
    }

    func testMultiByteUTF8SplitAcrossChunks() {
        // "héllo — Δ" carries 2- and 3-byte sequences; every byte boundary must
        // still decode the exact same text.
        let source = frameA + frameB
        let data = Data(source.utf8)
        let reference = frames(source)
        for split in 0..<data.count {
            var parser = PipSSEParser()
            var result: [PipSSEFrame] = []
            result += parser.consume(Data(data.prefix(split)))
            result += parser.consume(Data(data.suffix(data.count - split)))
            XCTAssertEqual(result, reference, "boundary \(split) mangled UTF-8")
        }
    }

    func testCRLFLineEndings() {
        let source = frameA.replacingOccurrences(of: "\n", with: "\r\n")
        XCTAssertEqual(frames(source), frames(frameA))
    }

    func testMultiLineDataJoinsWithNewline() {
        let source = """
        event: turn_completed
        data: {"run_id":"r1","turn_id":"u1","content":"line one"}
        data: extra
        data: {"more":"yes"}


        """
        let parsed = frames(source)
        XCTAssertEqual(parsed.count, 1)
        XCTAssertEqual(parsed[0].event, "turn_completed")
        XCTAssertEqual(
            parsed[0].data,
            "{\"run_id\":\"r1\",\"turn_id\":\"u1\",\"content\":\"line one\"}\nextra\n{\"more\":\"yes\"}"
        )
    }

    func testCommentsAndUnknownFieldsAreIgnored() {
        let source = """
        : keep-alive comment
        id: 7
        retry: 100
        event: error
        data: {"run_id":"r1","code":"boom","message":"bad","step":1}


        """
        let parsed = frames(source)
        XCTAssertEqual(parsed.count, 1)
        XCTAssertEqual(parsed[0].event, "error")
        XCTAssertTrue(parsed[0].data.contains(#""code":"boom""#))
    }

    func testMalformedLineWithoutColonDoesNotBreakFollowingFrame() {
        let source = "garbage without a colon\n" + frameA
        XCTAssertEqual(frames(source), frames(frameA))
    }

    func testBlankLineWithoutDataEmitsNothing() {
        var parser = PipSSEParser()
        XCTAssertTrue(parser.consume(Data("\n\n\n".utf8)).isEmpty)
    }

    func testFieldValueLeadingSpaceIsStripped() {
        let source = "event: content_delta\ndata:{\"run_id\":\"r1\",\"text\":\"x\",\"step\":1}\n\n"
        let parsed = frames(source)
        XCTAssertEqual(parsed.count, 1)
        XCTAssertEqual(parsed[0].event, "content_delta")
        XCTAssertTrue(parsed[0].data.hasPrefix(#"{"run_id""#))
    }

    func testEventNameResetsToMessageAfterEachFrame() {
        let source = frameA + "data: bare-without-event\n\n"
        let parsed = frames(source)
        XCTAssertEqual(parsed.count, 2)
        XCTAssertEqual(parsed[0].event, "run_started")
        XCTAssertEqual(parsed[1].event, "message")
        XCTAssertEqual(parsed[1].data, "bare-without-event")
    }

    func testFinishEmitsTrailingFrameWithoutBlankTerminator() {
        var parser = PipSSEParser()
        var result = parser.consume(Data("event: cancelled\n".utf8))
        XCTAssertTrue(result.isEmpty)
        result = parser.consume(Data("data: {\"run_id\":\"r1\",\"reason\":\"user\"}\n".utf8))
        XCTAssertTrue(result.isEmpty)
        let final = parser.finish()
        XCTAssertEqual(final.count, 1)
        XCTAssertEqual(final[0].event, "cancelled")
        XCTAssertTrue(final[0].data.contains(#""reason":"user""#))
    }

    func testFinishWithNothingPendingEmitsNothing() {
        var parser = PipSSEParser()
        _ = parser.consume(Data(frameA.utf8))
        XCTAssertTrue(parser.finish().isEmpty)
    }

    func testUndecodableUTF8LineIsSkippedWithoutCorruptingNextFrame() {
        var parser = PipSSEParser()
        var bytes = Data([0xFF, 0xFE, 0x0A])
        bytes.append(Data(frameA.utf8))
        let parsed = parser.consume(bytes)
        XCTAssertEqual(parsed, frames(frameA))
    }

    // MARK: - Event decoding

    private func decode(_ eventName: String, _ data: String) -> ChatStreamEvent? {
        ChatStreamEvent.decode(eventName: eventName, data: data)
    }

    func testDecodesRunStartedEvent() {
        let event = decode(
            "run_started",
            #"{"run_id":"r1","thread_id":"t1","turn_id":"u1","model_id":"m1"}"#
        )
        guard case .runStarted(let payload)? = event else {
            return XCTFail("expected runStarted, got \(String(describing: event))")
        }
        XCTAssertEqual(payload.runId, "r1")
        XCTAssertEqual(payload.threadId, "t1")
        XCTAssertEqual(payload.turnId, "u1")
        XCTAssertEqual(payload.modelId, "m1")
    }

    func testDecodesTurnStartedEvent() {
        guard case .turnStarted(let payload)? = decode(
            "turn_started",
            #"{"run_id":"r1","turn_id":"u1","model_id":"m1","step":1}"#
        ) else {
            return XCTFail("expected turnStarted")
        }
        XCTAssertEqual(payload.step, 1)
    }

    func testDecodesReasoningDeltaEvent() {
        guard case .reasoningDelta(let payload)? = decode(
            "reasoning_delta",
            #"{"run_id":"r1","text":"think","provenance":"native","step":1}"#
        ) else {
            return XCTFail("expected reasoningDelta")
        }
        XCTAssertEqual(payload.text, "think")
        XCTAssertEqual(payload.provenance, .native)
    }

    func testDecodesContentDeltaEvent() {
        guard case .contentDelta(let payload)? = decode(
            "content_delta",
            #"{"run_id":"r1","text":"hi","step":1}"#
        ) else {
            return XCTFail("expected contentDelta")
        }
        XCTAssertEqual(payload.text, "hi")
    }

    func testDecodesToolCallStartedEvent() {
        guard case .toolCallStarted(let payload)? = decode(
            "tool_call_started",
            #"{"run_id":"r1","call_id":"c1","tool_name":"read_file","arguments":{"path":"a.py"},"risk_level":"read","step":1}"#
        ) else {
            return XCTFail("expected toolCallStarted")
        }
        XCTAssertEqual(payload.callId, "c1")
        XCTAssertEqual(payload.toolName, "read_file")
        XCTAssertEqual(payload.riskLevel, .read)
        XCTAssertEqual(payload.arguments["path"], .string("a.py"))
    }

    func testDecodesToolApprovalRequiredEvent() {
        guard case .toolApprovalRequired(let payload)? = decode(
            "tool_approval_required",
            #"{"run_id":"r1","call_id":"c2","tool_name":"run_shell","arguments":{"command":"rm -rf /tmp/x"},"risk_level":"shell","approval_metadata":{},"step":2}"#
        ) else {
            return XCTFail("expected toolApprovalRequired")
        }
        XCTAssertEqual(payload.toolName, "run_shell")
        XCTAssertEqual(payload.arguments["command"], .string("rm -rf /tmp/x"))
    }

    func testDecodesToolResultEvent() {
        guard case .toolResult(let payload)? = decode(
            "tool_result",
            #"{"run_id":"r1","call_id":"c1","tool_name":"read_file","output_text":"ok","is_error":false,"duration_ms":8,"approval_status":"auto","step":1}"#
        ) else {
            return XCTFail("expected toolResult")
        }
        XCTAssertEqual(payload.outputText, "ok")
        XCTAssertEqual(payload.durationMs, 8)
        XCTAssertEqual(payload.approvalStatus, .auto)
        XCTAssertFalse(payload.isError)
    }

    func testDecodesMetricsEvent() {
        guard case .metrics(let payload)? = decode(
            "metrics",
            #"{"run_id":"r1","metrics":{"ttft_ms":210.5,"total_ms":1420.0,"prompt_tokens":12,"completion_tokens":96,"thinking_tokens":284},"step":1}"#
        ) else {
            return XCTFail("expected metrics")
        }
        XCTAssertEqual(payload.metrics.ttftMs, 210.5)
        XCTAssertEqual(payload.metrics.thinkingTokens, 284)
    }

    func testDecodesTurnCompletedEvent() {
        guard case .turnCompleted(let payload)? = decode(
            "turn_completed",
            #"{"run_id":"r1","turn_id":"u1","content":"done","reasoning":{"text":"thought","provenance":"native","thinking_tokens":4},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
        ) else {
            return XCTFail("expected turnCompleted")
        }
        XCTAssertEqual(payload.turnId, "u1")
        XCTAssertEqual(payload.content, "done")
        XCTAssertEqual(payload.reasoning.provenance, .native)
        XCTAssertEqual(payload.status, .completed)
    }

    func testDecodesErrorEvent() {
        guard case .error(let payload)? = decode(
            "error",
            #"{"run_id":"r1","code":"provider_error","message":"boom","step":1}"#
        ) else {
            return XCTFail("expected error")
        }
        XCTAssertEqual(payload.code, "provider_error")
        XCTAssertEqual(payload.message, "boom")
    }

    func testDecodesCancelledEvent() {
        guard case .cancelled(let payload)? = decode(
            "cancelled",
            #"{"run_id":"r1","reason":"user"}"#
        ) else {
            return XCTFail("expected cancelled")
        }
        XCTAssertEqual(payload.reason, "user")
    }

    func testMalformedJSONDecodesAsNil() {
        XCTAssertNil(decode("content_delta", "not json at all"))
        XCTAssertNil(decode("content_delta", #"{"run_id":"r1","step":"wrong-type"}"#))
        XCTAssertNil(decode("metrics", #"{"run_id":"r1","metrics":42}"#))
    }

    func testUnknownEventTypeIsSurfacedNotDropped() {
        let event = decode("future_event", #"{"anything":true}"#)
        guard case .unknown(let type)? = event else {
            return XCTFail("expected unknown event, got \(String(describing: event))")
        }
        XCTAssertEqual(type, "future_event")
    }
}
