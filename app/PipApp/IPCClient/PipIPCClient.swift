// Length-prefixed JSON client for the frozen M0·1 private Unix-domain socket.
//
// Wire contract (engine/pip_core/ipc/framing.py): a 4-byte big-endian unsigned body
// length followed by that many UTF-8 JSON bytes, capped at 1 MiB. This client sends
// `hello` first, adopts the negotiated session and timebase, allocates strictly
// increasing `seq`, validates the server boot id, session id and monotonic reply
// sequence, and maps typed `error` replies to `PipIPCClientError.protocolError`.
//
// Message catalogue (frozen M0·1): hello, capabilities, predict, result, error,
// subscribe, events, prepare_dispatch, ack, query_intent, intent_status, cancel.
// `PipIPCMessage` mirrors those raw values and is checked against the Python enum by
// tests/swift/test_m1_shell_parity.py.
//
// M1 binds the ladder through a local NSEvent monitor while Pip's panel is key. A
// system-wide chord requires an authorized event tap and belongs to the native
// Stop/Take Over boundary (M3·2); this file does not claim one.
//
// No transport here posts desktop input or grants permission: prepare_dispatch is a
// recorded intent, and the M0·1 native gate explicitly refuses actuation.

import Foundation
import PipSchema

#if canImport(Darwin)
import Darwin
#endif

// MARK: - Message catalogue

public enum PipIPCMessage: String, Codable, CaseIterable {
    case hello
    case capabilities
    case predict
    case result
    case error
    case subscribe
    case events
    case prepareDispatch = "prepare_dispatch"
    case ack
    case queryIntent = "query_intent"
    case intentStatus = "intent_status"
    case cancel
}

// MARK: - Framing

public enum PipIPCFrameError: Error, Equatable, CustomStringConvertible {
    case emptyFrame
    case frameTooLarge(size: Int, limit: Int)
    case malformedJSON(String)
    case notAJSONObject

    public var description: String {
        switch self {
        case .emptyFrame:
            return "frame body is empty"
        case .frameTooLarge(let size, let limit):
            return "frame of \(size) bytes exceeds the \(limit)-byte cap"
        case .malformedJSON(let detail):
            return "frame body is not UTF-8 JSON: \(detail)"
        case .notAJSONObject:
            return "frame body must be a JSON object"
        }
    }
}

public enum PipIPCFraming {
    public static let headerBytes = 4
    public static let maximumFrameBytes = SchemaV1.maxFrameBytes
    public static let defaultReadChunkBytes = 64 * 1024

    public static func encodeFrame(
        _ body: Data,
        maxFrameBytes: Int = PipIPCFraming.maximumFrameBytes
    ) throws -> Data {
        guard !body.isEmpty else { throw PipIPCFrameError.emptyFrame }
        guard body.count <= maxFrameBytes else {
            throw PipIPCFrameError.frameTooLarge(size: body.count, limit: maxFrameBytes)
        }
        let length = UInt32(body.count)
        var frame = Data(capacity: headerBytes + body.count)
        frame.append(UInt8((length >> 24) & 0xFF))
        frame.append(UInt8((length >> 16) & 0xFF))
        frame.append(UInt8((length >> 8) & 0xFF))
        frame.append(UInt8(length & 0xFF))
        frame.append(body)
        return frame
    }

    /// Remove one complete frame body from `buffer`, or return nil when more bytes
    /// are needed. The declared length is checked before any body is consumed.
    public static func nextFrame(
        from buffer: inout Data,
        maxFrameBytes: Int = PipIPCFraming.maximumFrameBytes
    ) throws -> Data? {
        guard buffer.count >= headerBytes else { return nil }
        let header = [UInt8](buffer.prefix(headerBytes))
        let length = (UInt32(header[0]) << 24)
            | (UInt32(header[1]) << 16)
            | (UInt32(header[2]) << 8)
            | UInt32(header[3])
        guard length > 0 else { throw PipIPCFrameError.emptyFrame }
        guard Int(length) <= maxFrameBytes else {
            throw PipIPCFrameError.frameTooLarge(size: Int(length), limit: maxFrameBytes)
        }
        let end = headerBytes + Int(length)
        guard buffer.count >= end else { return nil }
        // `removeFirst` below leaves a slice whose indices do NOT restart at zero,
        // so every later frame must be sliced relative to `startIndex`. Absolute
        // offsets read past the end of the second frame and trap.
        let bodyStart = buffer.index(buffer.startIndex, offsetBy: headerBytes)
        let bodyEnd = buffer.index(bodyStart, offsetBy: Int(length))
        let body = Data(buffer[bodyStart..<bodyEnd])
        buffer.removeFirst(end)
        return body
    }

    public static func decodeJSONObject(_ body: Data) throws -> [String: JSONValue] {
        do {
            let decoded = try JSONDecoder().decode(JSONValue.self, from: body)
            guard case .object(let object) = decoded else {
                throw PipIPCFrameError.notAJSONObject
            }
            return object
        } catch let error as PipIPCFrameError {
            throw error
        } catch {
            throw PipIPCFrameError.malformedJSON(String(describing: error))
        }
    }
}

// MARK: - Transport

public protocol PipIPCByteTransport: AnyObject {
    func connect() throws
    func write(_ bytes: Data) throws
    func readChunk(maxBytes: Int) throws -> Data
    func close()
}

/// Test/offline transport. `respondToWrite` may queue server bytes as soon as a
/// request frame is written, which exercises framing and session validation without a
/// socket.
public final class PipLoopbackTransport: PipIPCByteTransport {
    public private(set) var writtenFrames: [Data] = []
    public var respondToWrite: ((Data) -> Data?)?
    private var inbound = Data()

    public init(initialInbound: Data = Data()) {
        self.inbound = initialInbound
    }

    public func connect() throws {}

    public func write(_ bytes: Data) throws {
        writtenFrames.append(bytes)
        if let response = respondToWrite?(bytes) {
            inbound.append(response)
        }
    }

    public func readChunk(maxBytes: Int) throws -> Data {
        guard !inbound.isEmpty else {
            throw PipIPCClientError.transport("loopback transport has no more bytes")
        }
        let count = min(maxBytes, inbound.count)
        let chunk = Data(inbound.prefix(count))
        inbound.removeFirst(count)
        return chunk
    }

    public func appendInbound(_ bytes: Data) {
        inbound.append(bytes)
    }

    public func close() {}
}

// MARK: - Errors

public enum PipIPCClientError: Error, Equatable, CustomStringConvertible {
    case notConnected
    case transport(String)
    case frame(PipIPCFrameError)
    case malformedEnvelope(String)
    case schema(String)
    case sessionNotNegotiated
    case alreadyNegotiated
    case staleBootId(String)
    case staleSessionId(String?)
    case nonMonotonicSequence(previous: Int, received: Int)
    case deadlineExceeded(String)
    case unexpectedMessage(expected: String, received: String)
    case protocolError(code: ErrorCode, message: String, retryable: Bool, detail: String?)
    case noReply(requestId: String)

    public var description: String {
        switch self {
        case .notConnected:
            return "IPC client is not connected"
        case .transport(let detail):
            return "IPC transport failure: \(detail)"
        case .frame(let error):
            return "IPC framing failure: \(error)"
        case .malformedEnvelope(let detail):
            return "IPC envelope failed to decode: \(detail)"
        case .schema(let detail):
            return "IPC payload failed schema validation: \(detail)"
        case .sessionNotNegotiated:
            return "IPC session is not negotiated; send hello first"
        case .alreadyNegotiated:
            return "IPC session is already negotiated; open a new connection"
        case .staleBootId(let detail):
            return "IPC reply came from an unexpected engine boot: \(detail)"
        case .staleSessionId(let session):
            return "IPC reply session \(session ?? "absent") does not match the negotiation"
        case .nonMonotonicSequence(let previous, let received):
            return "IPC server seq \(received) is not greater than \(previous)"
        case .deadlineExceeded(let detail):
            return "IPC deadline exceeded: \(detail)"
        case .unexpectedMessage(let expected, let received):
            return "expected IPC message \(expected) but received \(received)"
        case .protocolError(let code, let message, let retryable, let detail):
            let suffix = detail.map { " (\($0))" } ?? ""
            return "engine error \(code.rawValue): \(message)\(suffix) retryable=\(retryable)"
        case .noReply(let requestId):
            return "no matching IPC reply arrived for \(requestId)"
        }
    }
}

// MARK: - Wire helpers

public enum PipIPCWire {
    /// Explicit absence, matching `AbsentField(absent_reason=not_applicable)`.
    public static var absent: JSONValue {
        .object(["absent_reason": .string(AbsentReason.notApplicable.rawValue)])
    }

    public static func absentOr(_ value: String?) -> JSONValue {
        guard let value else { return absent }
        return .string(value)
    }

    public static func jsonValue<T: Encodable>(_ value: T) throws -> JSONValue {
        let data = try JSONEncoder().encode(value)
        return try JSONDecoder().decode(JSONValue.self, from: data)
    }

    public static func object<T: Decodable>(_ type: T.Type, from object: [String: JSONValue]) throws -> T {
        do {
            let data = try JSONEncoder().encode(object)
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
    }
}

/// Outbound envelope with the exact frozen wire keys.
public struct PipOutboundEnvelope: Encodable, Equatable {
    public let schemaVersion: String
    public let messageType: String
    public let requestId: String
    public let bootId: String
    public let sessionId: JSONValue
    public let runId: JSONValue
    public let stepId: JSONValue
    public let generation: Int
    public let dispatchId: JSONValue
    public let seq: Int
    public let sentAtMonotonicMS: Int
    public let deadlineMS: JSONValue
    public let priority: String
    public let payload: [String: JSONValue]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case messageType = "message_type"
        case requestId = "request_id"
        case bootId = "boot_id"
        case sessionId = "session_id"
        case runId = "run_id"
        case stepId = "step_id"
        case generation
        case dispatchId = "dispatch_id"
        case seq
        case sentAtMonotonicMS = "sent_at_monotonic_ms"
        case deadlineMS = "deadline_ms"
        case priority
        case payload
    }
}

// MARK: - Predict request

public struct PipPredictRequest: Equatable {
    public let predictionId: String
    public let observationId: String
    public let observationHash: String
    public let mode: String
    public let contextDigest: String?
    public let configSnapshotId: String?
    public let modelId: String?

    public init(
        predictionId: String,
        observationId: String,
        observationHash: String,
        mode: String = "predict",
        contextDigest: String? = nil,
        configSnapshotId: String? = nil,
        modelId: String? = nil
    ) {
        self.predictionId = predictionId
        self.observationId = observationId
        self.observationHash = observationHash
        self.mode = mode
        self.contextDigest = contextDigest
        self.configSnapshotId = configSnapshotId
        self.modelId = modelId
    }
}

// MARK: - Client

public final class PipIPCClient {
    public struct Configuration: Equatable {
        public var socketPath: String
        public var clientVersion: String
        public var clientBootId: String
        public var maxFrameBytes: Int
        public var heartbeatMS: Int?

        public init(
            socketPath: String,
            clientVersion: String = "0.1.0",
            clientBootId: String = "client_\(UUID().uuidString.prefix(8).lowercased())",
            maxFrameBytes: Int = PipIPCFraming.maximumFrameBytes,
            heartbeatMS: Int? = nil
        ) {
            self.socketPath = socketPath
            self.clientVersion = clientVersion
            self.clientBootId = clientBootId
            self.maxFrameBytes = maxFrameBytes
            self.heartbeatMS = heartbeatMS
        }
    }

    public let configuration: Configuration
    private let transport: PipIPCByteTransport
    private let clock: () -> Int

    private var didConnect = false
    private var sequence = 0
    private var requestCounter = 0
    private var lastServerSequence = -1
    private var sessionId: String?
    private var serverBootId: String?
    private var negotiation: CapabilitiesPayload?
    private var receiveBuffer = Data()
    private var generation = 0

    public private(set) var pendingEvents: [Event] = []

    public init(
        transport: PipIPCByteTransport,
        configuration: Configuration,
        clock: @escaping () -> Int = PipShellClock.monotonicMS
    ) {
        self.transport = transport
        self.configuration = configuration
        self.clock = clock
    }

    #if canImport(Darwin)
    public convenience init(
        configuration: Configuration,
        clock: @escaping () -> Int = PipShellClock.monotonicMS
    ) {
        self.init(
            transport: PipUnixSocketTransport(
                socketPath: configuration.socketPath,
                maxFrameBytes: configuration.maxFrameBytes
            ),
            configuration: configuration,
            clock: clock
        )
    }
    #endif

    public var capabilities: CapabilitiesPayload? {
        negotiation
    }

    public var negotiatedSessionId: String? {
        sessionId
    }

    public var lastServerSeq: Int {
        lastServerSequence
    }

    public var nextOutboundSeq: Int {
        sequence
    }

    public var currentGeneration: Int {
        generation
    }

    public func connect() throws {
        guard !didConnect else { return }
        do {
            try transport.connect()
            didConnect = true
        } catch let error as PipIPCClientError {
            throw error
        } catch {
            throw PipIPCClientError.transport(String(describing: error))
        }
    }

    public func close() {
        transport.close()
        didConnect = false
        receiveBuffer.removeAll(keepingCapacity: false)
    }

    // MARK: Negotiation

    public func hello() throws -> CapabilitiesPayload {
        guard negotiation == nil else { throw PipIPCClientError.alreadyNegotiated }
        try connect()
        var payload: [String: JSONValue] = [
            "schema_version": .string(SchemaV1.version),
            "client_boot_id": .string(configuration.clientBootId),
            "client_version": .string(configuration.clientVersion),
            "client_monotonic_ms": .int(clock()),
            "supported_schema_versions": .array([.string(SchemaV1.version)]),
            "max_frame_bytes": .int(configuration.maxFrameBytes),
            "accepts_artifacts": .bool(true),
            "heartbeat_ms": PipIPCWire.absent
        ]
        if let heartbeat = configuration.heartbeatMS {
            payload["heartbeat_ms"] = .int(heartbeat)
        }
        let reply = try request(
            messageType: .hello,
            payload: payload,
            expect: .capabilities,
            priority: .high
        )
        let capabilities: CapabilitiesPayload = try decodePayload(
            CapabilitiesPayload.self,
            from: reply
        )
        do {
            try capabilities.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        guard capabilities.negotiatedSchemaVersion == SchemaV1.version else {
            throw PipIPCClientError.schema(
                "engine negotiated unsupported schema_version \(capabilities.negotiatedSchemaVersion)"
            )
        }
        negotiation = capabilities
        sessionId = capabilities.sessionId
        serverBootId = capabilities.serverBootId
        return capabilities
    }

    // MARK: Requests

    @discardableResult
    public func predict(_ request: PipPredictRequest) throws -> ResultPayload {
        try requireNegotiated()
        guard isNonEmpty(request.predictionId, maxLength: 64) else {
            throw PipIPCClientError.schema("prediction_id must be 1..64 characters")
        }
        guard isNonEmpty(request.observationId, maxLength: 64) else {
            throw PipIPCClientError.schema("observation_id must be 1..64 characters")
        }
        guard isHex64(request.observationHash) else {
            throw PipIPCClientError.schema("observation_hash must be 64 lowercase hex characters")
        }
        guard request.mode == "predict" || request.mode == "step" else {
            throw PipIPCClientError.schema("predict mode must be predict or step")
        }
        let payload: [String: JSONValue] = [
            "prediction_id": .string(request.predictionId),
            "observation_id": .string(request.observationId),
            "observation_hash": .string(request.observationHash),
            "context_digest": PipIPCWire.absentOr(request.contextDigest),
            "config_snapshot_id": PipIPCWire.absentOr(request.configSnapshotId),
            "model_id": PipIPCWire.absentOr(request.modelId),
            "mode": .string(request.mode)
        ]
        // `self.` qualified: the `request` parameter shadows the transport method.
        let reply = try self.request(messageType: .predict, payload: payload, expect: .result)
        let result: ResultPayload = try decodePayload(ResultPayload.self, from: reply)
        do {
            try result.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        return result
    }

    @discardableResult
    public func subscribe(
        topics: [EventTopic],
        fromSeq: Int = 0
    ) throws -> EventsPayload {
        try requireNegotiated()
        guard !topics.isEmpty else {
            throw PipIPCClientError.schema("subscribe needs at least one topic")
        }
        let payload: [String: JSONValue] = [
            "topics": .array(topics.map { .string($0.rawValue) }),
            "from_seq": .int(fromSeq)
        ]
        let reply = try request(messageType: .subscribe, payload: payload, expect: .events)
        let events: EventsPayload = try decodePayload(EventsPayload.self, from: reply)
        do {
            try events.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        return events
    }

    @discardableResult
    public func prepareDispatch(_ intent: DispatchIntent) throws -> DispatchAck {
        try requireNegotiated()
        do {
            try intent.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        generation = max(generation, intent.generation)
        let intentValue: JSONValue
        do {
            intentValue = try PipIPCWire.jsonValue(intent)
        } catch {
            throw PipIPCClientError.schema("DispatchIntent is not encodable: \(error)")
        }
        let reply = try request(
            messageType: .prepareDispatch,
            payload: ["intent": intentValue],
            expect: .ack,
            dispatchId: intent.dispatchId,
            priority: .control
        )
        let ackPayload: AckPayload = try decodePayload(AckPayload.self, from: reply)
        do {
            try ackPayload.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        return ackPayload.ack
    }

    @discardableResult
    public func queryIntent(dispatchId: String) throws -> IntentStatusPayload {
        try requireNegotiated()
        guard isNonEmpty(dispatchId, maxLength: 64) else {
            throw PipIPCClientError.schema("dispatch_id must be 1..64 characters")
        }
        let reply = try request(
            messageType: .queryIntent,
            payload: ["dispatch_id": .string(dispatchId)],
            expect: .intentStatus,
            dispatchId: dispatchId
        )
        let status: IntentStatusPayload = try decodePayload(IntentStatusPayload.self, from: reply)
        do {
            try status.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        return status
    }

    @discardableResult
    public func cancel(
        dispatchId: String,
        reason: String = "user cancel"
    ) throws -> DispatchAck {
        try requireNegotiated()
        guard isNonEmpty(dispatchId, maxLength: 64) else {
            throw PipIPCClientError.schema("dispatch_id must be 1..64 characters")
        }
        guard isNonEmpty(reason, maxLength: 400) else {
            throw PipIPCClientError.schema("cancel reason must be 1..400 characters")
        }
        let reply = try request(
            messageType: .cancel,
            payload: [
                "dispatch_id": .string(dispatchId),
                "generation": .int(generation),
                "reason": .string(reason)
            ],
            expect: .ack,
            dispatchId: dispatchId,
            priority: .control
        )
        let ackPayload: AckPayload = try decodePayload(AckPayload.self, from: reply)
        do {
            try ackPayload.validate()
        } catch {
            throw PipIPCClientError.schema(String(describing: error))
        }
        return ackPayload.ack
    }

    // MARK: Internals

    private func requireNegotiated() throws {
        guard negotiation != nil, sessionId != nil else {
            throw PipIPCClientError.sessionNotNegotiated
        }
    }

    private func request(
        messageType: PipIPCMessage,
        payload: [String: JSONValue],
        expect: PipIPCMessage,
        dispatchId: String? = nil,
        priority: MessagePriority = .normal,
        deadlineMS: Int? = nil
    ) throws -> Envelope {
        let requestId = makeRequestId()
        let envelope = PipOutboundEnvelope(
            schemaVersion: SchemaV1.version,
            messageType: messageType.rawValue,
            requestId: requestId,
            bootId: configuration.clientBootId,
            sessionId: PipIPCWire.absentOr(sessionId),
            runId: PipIPCWire.absent,
            stepId: PipIPCWire.absent,
            generation: generation,
            dispatchId: PipIPCWire.absentOr(dispatchId),
            seq: nextSequence(),
            sentAtMonotonicMS: clock(),
            deadlineMS: deadlineMS.map { JSONValue.int($0) } ?? PipIPCWire.absent,
            priority: priority.rawValue,
            payload: payload
        )
        try send(envelope)

        var attempts = 0
        while attempts < 128 {
            attempts += 1
            let frame = try readFrame()
            let reply = try decodeEnvelope(frame)
            switch reply.messageType {
            case .error:
                let errorPayload: ErrorPayload = try decodePayload(ErrorPayload.self, from: reply)
                do {
                    try errorPayload.validate()
                } catch {
                    throw PipIPCClientError.schema(String(describing: error))
                }
                throw PipIPCClientError.protocolError(
                    code: errorPayload.code,
                    message: errorPayload.message,
                    retryable: errorPayload.retryable,
                    detail: errorPayload.detail.resolved
                )
            case .events where reply.requestId != requestId:
                let pushed: EventsPayload = try decodePayload(EventsPayload.self, from: reply)
                pendingEvents.append(contentsOf: pushed.events)
                continue
            default:
                guard reply.requestId == requestId else { continue }
                guard reply.messageType.rawValue == expect.rawValue else {
                    throw PipIPCClientError.unexpectedMessage(
                        expected: expect.rawValue,
                        received: reply.messageType.rawValue
                    )
                }
                return reply
            }
        }
        throw PipIPCClientError.noReply(requestId: requestId)
    }

    private func send(_ envelope: PipOutboundEnvelope) throws {
        let body: Data
        do {
            body = try JSONEncoder().encode(envelope)
        } catch {
            throw PipIPCClientError.schema("outbound envelope is not encodable: \(error)")
        }
        let frame: Data
        do {
            frame = try PipIPCFraming.encodeFrame(
                body,
                maxFrameBytes: configuration.maxFrameBytes
            )
        } catch let error as PipIPCFrameError {
            throw PipIPCClientError.frame(error)
        }
        do {
            try transport.write(frame)
        } catch let error as PipIPCClientError {
            throw error
        } catch {
            throw PipIPCClientError.transport(String(describing: error))
        }
    }

    private func readFrame() throws -> Data {
        while true {
            do {
                if let frame = try PipIPCFraming.nextFrame(
                    from: &receiveBuffer,
                    maxFrameBytes: configuration.maxFrameBytes
                ) {
                    return frame
                }
            } catch let error as PipIPCFrameError {
                throw PipIPCClientError.frame(error)
            }
            let chunk: Data
            do {
                chunk = try transport.readChunk(
                    maxBytes: PipIPCFraming.defaultReadChunkBytes
                )
            } catch let error as PipIPCClientError {
                throw error
            } catch {
                throw PipIPCClientError.transport(String(describing: error))
            }
            if chunk.isEmpty {
                throw PipIPCClientError.transport("engine closed the connection between frames")
            }
            receiveBuffer.append(chunk)
        }
    }

    private func decodeEnvelope(_ frame: Data) throws -> Envelope {
        let envelope: Envelope
        do {
            envelope = try JSONDecoder().decode(Envelope.self, from: frame)
            try envelope.validate()
        } catch let error as PipIPCClientError {
            throw error
        } catch {
            throw PipIPCClientError.malformedEnvelope(String(describing: error))
        }
        try validateServerReply(envelope)
        return envelope
    }

    private func validateServerReply(_ reply: Envelope) throws {
        if let serverBootId, reply.bootId != serverBootId {
            throw PipIPCClientError.staleBootId(reply.bootId)
        }
        if let sessionId {
            guard reply.sessionId.resolved == sessionId else {
                throw PipIPCClientError.staleSessionId(reply.sessionId.resolved)
            }
        }
        guard reply.seq > lastServerSequence else {
            throw PipIPCClientError.nonMonotonicSequence(
                previous: lastServerSequence,
                received: reply.seq
            )
        }
        lastServerSequence = reply.seq
    }

    private func decodePayload<T: Decodable>(_ type: T.Type, from envelope: Envelope) throws -> T {
        try PipIPCWire.object(type, from: envelope.payload)
    }

    private func nextSequence() -> Int {
        let current = sequence
        sequence += 1
        return current
    }

    private func makeRequestId() -> String {
        requestCounter += 1
        let suffix = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8)
        return "req_\(String(format: "%06d", requestCounter))_\(suffix)"
    }
}

// MARK: - Unix socket transport

#if canImport(Darwin)
public final class PipUnixSocketTransport: PipIPCByteTransport {
    private let socketPath: String
    private let maxFrameBytes: Int
    private let timeoutSeconds: Int32
    private var descriptor: Int32 = -1

    public init(
        socketPath: String,
        maxFrameBytes: Int = PipIPCFraming.maximumFrameBytes,
        timeoutSeconds: Int32 = 5
    ) {
        self.socketPath = socketPath
        self.maxFrameBytes = maxFrameBytes
        self.timeoutSeconds = timeoutSeconds
    }

    deinit {
        close()
    }

    public func connect() throws {
        guard descriptor < 0 else { return }
        let descriptor = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard descriptor >= 0 else {
            throw PipIPCClientError.transport("socket() failed: errno \(errno)")
        }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = socketPath.utf8CString
        let pathCapacity = MemoryLayout.size(ofValue: address.sun_path)
        guard pathBytes.count <= pathCapacity else {
            Darwin.close(descriptor)
            throw PipIPCClientError.transport("socket path is longer than sun_path")
        }
        withUnsafeMutablePointer(to: &address.sun_path) { pointer in
            pointer.withMemoryRebound(to: CChar.self, capacity: pathCapacity) { destination in
                pathBytes.withUnsafeBufferPointer { source in
                    guard let base = source.baseAddress else { return }
                    _ = memcpy(destination, base, pathBytes.count)
                }
            }
        }
        var timeout = timeval(tv_sec: Int(timeoutSeconds), tv_usec: 0)
        _ = setsockopt(
            descriptor,
            SOL_SOCKET,
            SO_RCVTIMEO,
            &timeout,
            socklen_t(MemoryLayout<timeval>.size)
        )
        _ = setsockopt(
            descriptor,
            SOL_SOCKET,
            SO_SNDTIMEO,
            &timeout,
            socklen_t(MemoryLayout<timeval>.size)
        )
        let result = withUnsafePointer(to: &address) { pointer -> Int32 in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { socketAddress in
                Darwin.connect(
                    descriptor,
                    socketAddress,
                    socklen_t(MemoryLayout<sockaddr_un>.size)
                )
            }
        }
        guard result == 0 else {
            let code = errno
            Darwin.close(descriptor)
            throw PipIPCClientError.transport("connect() failed: errno \(code)")
        }
        self.descriptor = descriptor
    }

    public func write(_ bytes: Data) throws {
        guard descriptor >= 0 else { throw PipIPCClientError.notConnected }
        var offset = 0
        while offset < bytes.count {
            let written = bytes.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.send(
                    descriptor,
                    base.advanced(by: offset),
                    bytes.count - offset,
                    0
                )
            }
            if written < 0 {
                if errno == EINTR { continue }
                throw PipIPCClientError.transport("send() failed: errno \(errno)")
            }
            offset += written
        }
    }

    public func readChunk(maxBytes: Int) throws -> Data {
        guard descriptor >= 0 else { throw PipIPCClientError.notConnected }
        while true {
            var buffer = [UInt8](repeating: 0, count: max(1, maxBytes))
            let received = buffer.withUnsafeMutableBufferPointer { pointer -> Int in
                guard let base = pointer.baseAddress else { return -1 }
                return Darwin.recv(descriptor, base, pointer.count, 0)
            }
            if received == 0 { return Data() }
            if received < 0 {
                if errno == EINTR { continue }
                throw PipIPCClientError.transport("recv() failed: errno \(errno)")
            }
            return Data(buffer.prefix(received))
        }
    }

    public func close() {
        guard descriptor >= 0 else { return }
        Darwin.close(descriptor)
        descriptor = -1
    }

    public var frameLimit: Int {
        maxFrameBytes
    }
}
#endif
