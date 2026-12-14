import Foundation
import XCTest
import PipSchema
@testable import PipShell

final class IPCClientTests: XCTestCase {
    func testOutboundCatalogueCoversEveryFrozenMessageType() {
        let expected: Set<String> = [
            "hello", "capabilities", "predict", "result", "error", "subscribe", "events",
            "prepare_dispatch", "ack", "query_intent", "intent_status", "cancel"
        ]
        XCTAssertEqual(Set(PipIPCMessage.allCases.map(\.rawValue)), expected)
        XCTAssertEqual(PipIPCMessage.prepareDispatch.rawValue, "prepare_dispatch")
        XCTAssertEqual(PipIPCMessage.queryIntent.rawValue, "query_intent")
        XCTAssertEqual(PipIPCMessage.intentStatus.rawValue, "intent_status")
    }

    func testLengthPrefixedFramingReassemblesByteByByte() throws {
        let body = Data("{\"message_type\":\"hello\"}".utf8)
        let frame = try PipIPCFraming.encodeFrame(body)
        XCTAssertEqual(frame.count, body.count + PipIPCFraming.headerBytes)
        XCTAssertEqual(frame[0], UInt8((body.count >> 24) & 0xFF))
        XCTAssertEqual(frame[3], UInt8(body.count & 0xFF))

        var buffer = Data()
        var frames: [Data] = []
        for byte in frame {
            buffer.append(byte)
            if let complete = try PipIPCFraming.nextFrame(from: &buffer) {
                frames.append(complete)
            }
        }
        XCTAssertEqual(frames, [body])
        XCTAssertTrue(buffer.isEmpty)
    }

    func testOversizedAndEmptyFramesFailClosedBeforeUse() throws {
        let tooLarge = Data(repeating: 0x20, count: 1_025)
        XCTAssertThrowsError(try PipIPCFraming.encodeFrame(tooLarge, maxFrameBytes: 1_024)) {
            XCTAssertEqual($0 as? PipIPCFrameError, .frameTooLarge(size: 1_025, limit: 1_024))
        }
        var zeroLength = Data([0, 0, 0, 0])
        XCTAssertThrowsError(try PipIPCFraming.nextFrame(from: &zeroLength)) {
            XCTAssertEqual($0 as? PipIPCFrameError, .emptyFrame)
        }
        var declaredTooLarge = Data([0, 0, 0x10, 0x00])
        declaredTooLarge.append(Data(repeating: 0x20, count: 16))
        XCTAssertThrowsError(
            try PipIPCFraming.nextFrame(from: &declaredTooLarge, maxFrameBytes: 1_024)
        ) {
            XCTAssertEqual($0 as? PipIPCFrameError, .frameTooLarge(size: 4_096, limit: 1_024))
        }
    }

    func testHelloNegotiatesCapabilitiesAndStartsMonotonicSequence() throws {
        let transport = PipLoopbackTransport()
        transport.respondToWrite = { frame in
            guard let requestId = PipTestSupport.requestId(fromFrame: frame) else { return nil }
            let reply = PipTestSupport.envelope(
                messageType: "capabilities",
                requestId: requestId,
                seq: 0,
                payload: PipTestSupport.capabilitiesPayload()
            )
            return try? PipTestSupport.frame(reply)
        }
        let client = PipIPCClient(
            transport: transport,
            configuration: .init(socketPath: "/tmp/pip-test.sock", clientBootId: "client_test"),
            clock: { 1_000 }
        )

        let capabilities = try client.hello()
        XCTAssertEqual(capabilities.sessionId, "ses_test")
        XCTAssertEqual(capabilities.negotiatedSchemaVersion, "1.0")
        XCTAssertEqual(capabilities.maxFrameBytes, 1_048_576)
        XCTAssertEqual(client.negotiatedSessionId, "ses_test")
        XCTAssertEqual(client.lastServerSeq, 0)
        XCTAssertEqual(client.nextOutboundSeq, 1)
        XCTAssertEqual(transport.writtenFrames.count, 1)

        var buffer = transport.writtenFrames[0]
        let body = try XCTUnwrap(try PipIPCFraming.nextFrame(from: &buffer))
        let object = try PipIPCFraming.decodeJSONObject(body)
        XCTAssertEqual(object["message_type"], .string("hello"))
        XCTAssertEqual(object["boot_id"], .string("client_test"))
        XCTAssertEqual(object["session_id"], PipTestSupport.notApplicableAbsent)
        XCTAssertEqual(object["seq"], .int(0))
        XCTAssertEqual(object["priority"], .string("high"))
        let payloadValue = try XCTUnwrap(object["payload"])
        let payloadObject = try XCTUnwrap(payloadValue.objectValue)
        XCTAssertEqual(payloadObject["client_boot_id"], .string("client_test"))
        XCTAssertEqual(
            payloadObject["supported_schema_versions"],
            .array([.string("1.0")])
        )
        XCTAssertEqual(payloadObject["accepts_artifacts"], .bool(true))
    }

    func testTypedEngineErrorBecomesAProtocolError() throws {
        let transport = PipLoopbackTransport()
        transport.respondToWrite = { frame in
            guard let requestId = PipTestSupport.requestId(fromFrame: frame) else { return nil }
            if Self.requestType(from: frame) == "hello" {
                let reply = PipTestSupport.envelope(
                    messageType: "capabilities",
                    requestId: requestId,
                    seq: 0,
                    payload: PipTestSupport.capabilitiesPayload()
                )
                return try? PipTestSupport.frame(reply)
            }
            let error = PipTestSupport.envelope(
                messageType: "error",
                requestId: requestId,
                seq: 1,
                payload: PipTestSupport.errorPayload()
            )
            return try? PipTestSupport.frame(error)
        }
        let client = PipIPCClient(
            transport: transport,
            configuration: .init(socketPath: "/tmp/pip-test.sock", clientBootId: "client_test"),
            clock: { 1_000 }
        )
        _ = try client.hello()

        XCTAssertThrowsError(try client.queryIntent(dispatchId: "dsp_test_0001")) { error in
            guard
                case .protocolError(let code, _, let retryable, _)? = error as? PipIPCClientError
            else {
                return XCTFail("unexpected error \(error)")
            }
            XCTAssertEqual(code, .staleGeneration)
            XCTAssertFalse(retryable)
        }
    }

    func testNonMonotonicServerSequenceIsRejected() throws {
        let transport = PipLoopbackTransport()
        transport.respondToWrite = { frame in
            guard let requestId = PipTestSupport.requestId(fromFrame: frame) else { return nil }
            let type = Self.requestType(from: frame)
            if type == "hello" {
                let reply = PipTestSupport.envelope(
                    messageType: "capabilities",
                    requestId: requestId,
                    seq: 0,
                    payload: PipTestSupport.capabilitiesPayload()
                )
                return try? PipTestSupport.frame(reply)
            }
            let reply = PipTestSupport.envelope(
                messageType: "ack",
                requestId: requestId,
                seq: 0,
                payload: [:]
            )
            return try? PipTestSupport.frame(reply)
        }
        let client = PipIPCClient(
            transport: transport,
            configuration: .init(socketPath: "/tmp/pip-test.sock", clientBootId: "client_test"),
            clock: { 1_000 }
        )
        _ = try client.hello()
        XCTAssertThrowsError(try client.queryIntent(dispatchId: "dsp_test_0001")) { error in
            XCTAssertEqual(
                error as? PipIPCClientError,
                .nonMonotonicSequence(previous: 0, received: 0)
            )
        }
    }

    func testRequestsBeforeHelloFailClosed() {
        let transport = PipLoopbackTransport()
        let client = PipIPCClient(
            transport: transport,
            configuration: .init(socketPath: "/tmp/pip-test.sock", clientBootId: "client_test")
        )
        XCTAssertThrowsError(try client.queryIntent(dispatchId: "dsp_test_0001")) { error in
            XCTAssertEqual(error as? PipIPCClientError, .sessionNotNegotiated)
        }
        XCTAssertTrue(transport.writtenFrames.isEmpty)
    }

    private static func requestType(from frame: Data) -> String? {
        var buffer = frame
        guard
            let body = try? PipIPCFraming.nextFrame(from: &buffer),
            let object = try? PipIPCFraming.decodeJSONObject(body),
            case .string(let type)? = object["message_type"]
        else {
            return nil
        }
        return type
    }
}

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }
}
