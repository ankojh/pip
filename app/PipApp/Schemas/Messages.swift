// The frozen Schema v1 IPC envelope and typed message payloads.

public struct Envelope: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let messageType: MessageType
    public let requestId: String
    public let bootId: String
    public let sessionId: AbsentString
    public let runId: AbsentString
    public let stepId: AbsentString
    public let generation: Int
    public let dispatchId: AbsentString
    public let seq: Int
    public let sentAtMonotonicMS: Int
    public let deadlineMS: AbsentInt
    public let priority: MessagePriority
    public let payload: [String: JSONValue]

    public enum CodingKeys: String, CodingKey, CaseIterable {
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
        case priority, payload
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(requestId, maxLength: 64), "request_id must be 1..64 characters")
        try require(isNonEmpty(bootId, maxLength: 64), "boot_id must be 1..64 characters")
        try require(generation >= 0, "generation must be non-negative")
        try require(seq >= 0, "seq must be non-negative")
        try require(sentAtMonotonicMS >= 0, "sent_at_monotonic_ms must be non-negative")
        if let deadline = deadlineMS.resolved {
            try require(deadline > sentAtMonotonicMS, "deadline_ms must be later than sent_at_monotonic_ms")
        }
    }
}

public struct Capability: Codable, Equatable, StrictRecord {
    public let name: String
    public let version: String
    public let supported: Bool
    public let reason: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case name, version, supported, reason
    }

    public func validate() throws {
        try require(isNonEmpty(name, maxLength: 64), "capability name must be 1..64 characters")
        try require(isNonEmpty(version, maxLength: 32), "capability version must be 1..32 characters")
        try require(reason.isAbsent, "a capability cannot carry a present reason string")
    }
}

public struct HelloPayload: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let clientBootId: String
    public let clientVersion: String
    public let clientMonotonicMS: Int
    public let supportedSchemaVersions: [String]
    public let maxFrameBytes: Int
    public let acceptsArtifacts: Bool
    public let heartbeatMS: AbsentInt

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case clientBootId = "client_boot_id"
        case clientVersion = "client_version"
        case clientMonotonicMS = "client_monotonic_ms"
        case supportedSchemaVersions = "supported_schema_versions"
        case maxFrameBytes = "max_frame_bytes"
        case acceptsArtifacts = "accepts_artifacts"
        case heartbeatMS = "heartbeat_ms"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(clientBootId, maxLength: 64), "client_boot_id must be 1..64 characters")
        try require(isNonEmpty(clientVersion, maxLength: 32), "client_version must be 1..32 characters")
        try require(clientMonotonicMS >= 0, "client_monotonic_ms must be non-negative")
        try require(!supportedSchemaVersions.isEmpty && supportedSchemaVersions.count <= 4, "supported_schema_versions must hold 1..4 entries")
        try require(supportedSchemaVersions.allSatisfy { $0 == SchemaV1.version }, "unsupported schema version in hello")
        try require(maxFrameBytes >= 1_024 && maxFrameBytes <= 64 * 1_024 * 1_024, "max_frame_bytes outside [1024, 64 MiB]")
        if let heartbeat = heartbeatMS.resolved {
            try require(heartbeat >= 100 && heartbeat <= 120_000, "heartbeat_ms outside [100, 120000]")
        }
    }
}

public struct CapabilitiesPayload: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let serverBootId: String
    public let serverVersion: String
    public let serverMonotonicMS: Int
    public let sessionId: String
    public let timebaseOffsetMS: Int
    public let negotiatedSchemaVersion: String
    public let maxFrameBytes: Int
    public let controlQueueCapacity: Int
    public let artifactQueueCapacity: Int
    public let heartbeatMS: Int
    public let capabilities: [Capability]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case serverBootId = "server_boot_id"
        case serverVersion = "server_version"
        case serverMonotonicMS = "server_monotonic_ms"
        case sessionId = "session_id"
        case timebaseOffsetMS = "timebase_offset_ms"
        case negotiatedSchemaVersion = "negotiated_schema_version"
        case maxFrameBytes = "max_frame_bytes"
        case controlQueueCapacity = "control_queue_capacity"
        case artifactQueueCapacity = "artifact_queue_capacity"
        case heartbeatMS = "heartbeat_ms"
        case capabilities
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(serverBootId, maxLength: 64), "server_boot_id must be 1..64 characters")
        try require(isNonEmpty(serverVersion, maxLength: 32), "server_version must be 1..32 characters")
        try require(serverMonotonicMS >= 0, "server_monotonic_ms must be non-negative")
        try require(isNonEmpty(sessionId, maxLength: 64), "session_id must be 1..64 characters")
        try require(negotiatedSchemaVersion == SchemaV1.version, "unsupported negotiated schema version")
        try require(maxFrameBytes >= 1_024 && maxFrameBytes <= 64 * 1_024 * 1_024, "max_frame_bytes outside [1024, 64 MiB]")
        try require(controlQueueCapacity >= 1 && controlQueueCapacity <= 100_000, "control_queue_capacity outside [1, 100000]")
        try require(artifactQueueCapacity >= 1 && artifactQueueCapacity <= 100_000, "artifact_queue_capacity outside [1, 100000]")
        try require(heartbeatMS >= 100 && heartbeatMS <= 120_000, "heartbeat_ms outside [100, 120000]")
        try require(!capabilities.isEmpty && capabilities.count <= 64, "capabilities must hold 1..64 entries")
        try require(isUnique(capabilities.map(\.name)), "duplicate capability name in capabilities payload")
        for capability in capabilities { try capability.validate() }
    }
}

public struct PredictPayload: Codable, Equatable, StrictRecord {
    public let predictionId: String
    public let observationId: String
    public let observationHash: String
    public let contextDigest: AbsentString
    public let configSnapshotId: AbsentString
    public let modelId: AbsentString
    public let mode: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case predictionId = "prediction_id"
        case observationId = "observation_id"
        case observationHash = "observation_hash"
        case contextDigest = "context_digest"
        case configSnapshotId = "config_snapshot_id"
        case modelId = "model_id"
        case mode
    }

    public func validate() throws {
        try require(isNonEmpty(predictionId, maxLength: 64), "prediction_id must be 1..64 characters")
        try require(isNonEmpty(observationId, maxLength: 64), "observation_id must be 1..64 characters")
        try require(isHex64(observationHash), "observation_hash must be 64 lowercase hex characters")
        try require(["predict", "step"].contains(mode), "predict mode must be predict or step")
    }
}

public struct StepTimings: Codable, Equatable, StrictRecord {
    public let captureMS: AbsentInt
    public let preprocessMS: AbsentInt
    public let prefillMS: AbsentInt
    public let decodeMS: AbsentInt
    public let policyMS: AbsentInt
    public let totalMS: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case captureMS = "capture_ms"
        case preprocessMS = "preprocess_ms"
        case prefillMS = "prefill_ms"
        case decodeMS = "decode_ms"
        case policyMS = "policy_ms"
        case totalMS = "total_ms"
    }

    public func validate() throws {
        try require(totalMS >= 0, "total_ms must be non-negative")
    }
}

public struct ResultPayload: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let predictionId: String
    public let proposal: Proposal
    public let reasoningTrace: ReasoningTrace
    public let timings: StepTimings
    public let parseOK: Bool

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case predictionId = "prediction_id"
        case proposal
        case reasoningTrace = "reasoning_trace"
        case timings
        case parseOK = "parse_ok"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(predictionId, maxLength: 64), "prediction_id must be 1..64 characters")
        try proposal.validate()
        try reasoningTrace.validate()
        try timings.validate()
    }
}

public struct ErrorPayload: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let code: ErrorCode
    public let message: String
    public let retryable: Bool
    public let detail: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case code, message, retryable, detail
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(message, maxLength: 2_000), "error message must be 1..2000 characters")
    }
}

public struct SubscribePayload: Codable, Equatable, StrictRecord {
    public let topics: [EventTopic]
    public let fromSeq: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case topics
        case fromSeq = "from_seq"
    }

    public func validate() throws {
        try require(!topics.isEmpty && topics.count <= 8, "subscribe must list 1..8 topics")
        try require(isUnique(topics), "subscribe topics must be unique")
        try require(fromSeq >= 0, "from_seq must be non-negative")
    }
}

public struct EventsPayload: Codable, Equatable, StrictRecord {
    public let events: [Event]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case events
    }

    public func validate() throws {
        try require(events.count <= 10_000, "events payload is limited to 10000 events")
        for event in events { try event.validate() }
    }
}

public struct PrepareDispatchPayload: Codable, Equatable, StrictRecord {
    public let intent: DispatchIntent

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case intent
    }

    public func validate() throws {
        try intent.validate()
    }
}

public struct AckPayload: Codable, Equatable, StrictRecord {
    public let ack: DispatchAck

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case ack
    }

    public func validate() throws {
        try ack.validate()
    }
}

public struct QueryIntentPayload: Codable, Equatable, StrictRecord {
    public let dispatchId: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case dispatchId = "dispatch_id"
    }

    public func validate() throws {
        try require(isNonEmpty(dispatchId, maxLength: 64), "dispatch_id must be 1..64 characters")
    }
}

public struct IntentStatusPayload: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let dispatchId: String
    public let status: DispatchStatus
    public let unresolved: Bool
    public let ackPresent: Bool
    public let ackMissingReason: AbsentReason?
    public let outcome: Outcome?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case dispatchId = "dispatch_id"
        case status, unresolved
        case ackPresent = "ack_present"
        case ackMissingReason = "ack_missing_reason"
        case outcome
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(dispatchId, maxLength: 64), "dispatch_id must be 1..64 characters")
        if status == .unresolved {
            try require(unresolved, "an unresolved dispatch must set unresolved=true")
        } else {
            try require(!unresolved, "only the unresolved status may set unresolved=true")
        }
        if status == .posted || status == .verified {
            try require(ackPresent, "a \(status.rawValue) dispatch must have a native acknowledgement")
        }
        try require(!(ackPresent && ackMissingReason != nil), "a present acknowledgement cannot carry a missing reason")
        try require(ackPresent || ackMissingReason != nil, "a missing acknowledgement requires an explicit reason")
        if status == .verified {
            try require(outcome != nil, "a verified dispatch requires an outcome")
        }
        if let outcome {
            try outcome.validate()
            try require(outcome.dispatchId.resolved == dispatchId, "outcome dispatch_id must match the queried dispatch")
        }
    }
}

public struct CancelPayload: Codable, Equatable, StrictRecord {
    public let dispatchId: String
    public let generation: Int
    public let reason: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case dispatchId = "dispatch_id"
        case generation, reason
    }

    public func validate() throws {
        try require(isNonEmpty(dispatchId, maxLength: 64), "dispatch_id must be 1..64 characters")
        try require(generation >= 0, "generation must be non-negative")
        try require(isNonEmpty(reason, maxLength: 400), "cancel reason must be 1..400 characters")
    }
}
