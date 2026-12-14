import Foundation

/// Typed view of one committed golden fixture, keyed by the manifest's model name.
public enum GoldenRecord: Equatable {
    case absentField(AbsentField)
    case approvalGrant(ApprovalGrant)
    case artifactRef(ArtifactRef)
    case configCatalog(ConfigCatalog)
    case configItem(ConfigItem)
    case configSnapshot(ConfigSnapshot)
    case constraint(Constraint)
    case contextBlock(ContextBlock)
    case dispatchAck(DispatchAck)
    case dispatchIntent(DispatchIntent)
    case envelope(Envelope)
    case event(Event)
    case goal(Goal)
    case hookContractFixture(HookContractFixture)
    case hookInvocationRecord(HookInvocationRecord)
    case hookRegistration(HookRegistration)
    case observation(Observation)
    case outcome(Outcome)
    case policyDecision(PolicyDecision)
    case proposal(Proposal)
    case reasoningTrace(ReasoningTrace)

    /// Decode and semantically validate one golden fixture.
    public static func decode(model: String, data: Data) throws -> GoldenRecord {
        switch model {
        case "AbsentField[str]":
            let value = try decodeStrict(AbsentField.self, from: data)
            return .absentField(value)
        case "ApprovalGrant":
            let value = try decodeStrict(ApprovalGrant.self, from: data)
            try value.validate()
            return .approvalGrant(value)
        case "ArtifactRef":
            let value = try decodeStrict(ArtifactRef.self, from: data)
            try value.validate()
            return .artifactRef(value)
        case "ConfigCatalog":
            let value = try decodeStrict(ConfigCatalog.self, from: data)
            try value.validate()
            return .configCatalog(value)
        case "ConfigItem":
            let value = try decodeStrict(ConfigItem.self, from: data)
            try value.validate()
            return .configItem(value)
        case "ConfigSnapshot":
            let value = try decodeStrict(ConfigSnapshot.self, from: data)
            try value.validate()
            return .configSnapshot(value)
        case "Constraint":
            let value = try decodeStrict(Constraint.self, from: data)
            try value.validate()
            return .constraint(value)
        case "ContextBlock":
            let value = try decodeStrict(ContextBlock.self, from: data)
            try value.validate()
            return .contextBlock(value)
        case "DispatchAck":
            let value = try decodeStrict(DispatchAck.self, from: data)
            try value.validate()
            return .dispatchAck(value)
        case "DispatchIntent":
            let value = try decodeStrict(DispatchIntent.self, from: data)
            try value.validate()
            return .dispatchIntent(value)
        case "Envelope":
            let value = try decodeStrict(Envelope.self, from: data)
            try value.validate()
            return .envelope(value)
        case "Event":
            let value = try decodeStrict(Event.self, from: data)
            try value.validate()
            return .event(value)
        case "Goal":
            let value = try decodeStrict(Goal.self, from: data)
            try value.validate()
            return .goal(value)
        case "HookContractFixture":
            let value = try decodeStrict(HookContractFixture.self, from: data)
            try value.validate()
            return .hookContractFixture(value)
        case "HookInvocationRecord":
            let value = try decodeStrict(HookInvocationRecord.self, from: data)
            try value.validate()
            return .hookInvocationRecord(value)
        case "HookRegistration":
            let value = try decodeStrict(HookRegistration.self, from: data)
            try value.validate()
            return .hookRegistration(value)
        case "Observation":
            let value = try decodeStrict(Observation.self, from: data)
            try value.validate()
            return .observation(value)
        case "Outcome":
            let value = try decodeStrict(Outcome.self, from: data)
            try value.validate()
            return .outcome(value)
        case "PolicyDecision":
            let value = try decodeStrict(PolicyDecision.self, from: data)
            try value.validate()
            return .policyDecision(value)
        case "Proposal":
            let value = try decodeStrict(Proposal.self, from: data)
            try value.validate()
            return .proposal(value)
        case "ReasoningTrace":
            let value = try decodeStrict(ReasoningTrace.self, from: data)
            try value.validate()
            return .reasoningTrace(value)
        default:
            throw SchemaValidationError.unknownModel(model)
        }
    }

    /// Canonical re-encoding used by the round-trip test.
    public func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        switch self {
        case .absentField(let value): return try encoder.encode(value)
        case .approvalGrant(let value): return try encoder.encode(value)
        case .artifactRef(let value): return try encoder.encode(value)
        case .configCatalog(let value): return try encoder.encode(value)
        case .configItem(let value): return try encoder.encode(value)
        case .configSnapshot(let value): return try encoder.encode(value)
        case .constraint(let value): return try encoder.encode(value)
        case .contextBlock(let value): return try encoder.encode(value)
        case .dispatchAck(let value): return try encoder.encode(value)
        case .dispatchIntent(let value): return try encoder.encode(value)
        case .envelope(let value): return try encoder.encode(value)
        case .event(let value): return try encoder.encode(value)
        case .goal(let value): return try encoder.encode(value)
        case .hookContractFixture(let value): return try encoder.encode(value)
        case .hookInvocationRecord(let value): return try encoder.encode(value)
        case .hookRegistration(let value): return try encoder.encode(value)
        case .observation(let value): return try encoder.encode(value)
        case .outcome(let value): return try encoder.encode(value)
        case .policyDecision(let value): return try encoder.encode(value)
        case .proposal(let value): return try encoder.encode(value)
        case .reasoningTrace(let value): return try encoder.encode(value)
        }
    }
}

/// Reject unknown keys, then decode. Nested records rely on their own `validate()`;
/// Python remains the strict `extra="forbid"` reference for every nested object.
public func decodeStrict<T: StrictRecord>(_ type: T.Type, from data: Data) throws -> T {
    let raw = try JSONSerialization.jsonObject(with: data)
    guard let object = raw as? [String: Any] else {
        throw SchemaValidationError.invalid("expected a JSON object for \(T.self)")
    }
    let unexpected = Set(object.keys).subtracting(T.wireKeys)
    if !unexpected.isEmpty {
        throw SchemaValidationError.invalid("unknown keys for \(T.self): \(unexpected.sorted())")
    }
    return try JSONDecoder().decode(T.self, from: data)
}

public struct GoldenFixture: Codable, Equatable {
    public let file: String
    public let model: String

    public init(file: String, model: String) {
        self.file = file
        self.model = model
    }
}

public struct GoldenManifest: Codable, Equatable {
    public let fixtures: [GoldenFixture]

    public init(fixtures: [GoldenFixture]) {
        self.fixtures = fixtures
    }
}

public enum GoldenCatalog {
    /// Load `manifest.json`, decode/validate every fixture, and prove that the
    /// canonical re-encoding decodes back to an equal record.
    public static func verify(directory: URL) throws -> Int {
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let manifest = try JSONDecoder().decode(GoldenManifest.self, from: Data(contentsOf: manifestURL))
        for fixture in manifest.fixtures {
            let url = directory.appendingPathComponent(fixture.file)
            let data = try Data(contentsOf: url)
            let first = try GoldenRecord.decode(model: fixture.model, data: data)
            let second = try GoldenRecord.decode(model: fixture.model, data: try first.encoded())
            guard first == second else {
                throw SchemaValidationError.invalid("round trip changed \(fixture.file)")
            }
        }
        return manifest.fixtures.count
    }
}
