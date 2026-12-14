// Schema v1 stage-hook contracts (PLAN §04). M0.1 freezes the contracts and their
// fixtures only; the executable bus is M0.3. A mutating hook result is always a
// fresh untrusted proposal that must pass the same policy and native pre-dispatch
// gates again — never a policy override.

public struct HookRegistration: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let hookId: String
    public let label: String
    public let stage: HookStage
    public let mode: HookMode
    public let provenance: HookProvenance
    public let enabled: Bool
    public let priority: Int
    public let timeoutMS: Int
    public let maxMutationBytes: Int
    public let requiresFreshRevalidation: Bool

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case hookId = "hook_id"
        case label, stage, mode, provenance, enabled, priority
        case timeoutMS = "timeout_ms"
        case maxMutationBytes = "max_mutation_bytes"
        case requiresFreshRevalidation = "requires_fresh_revalidation"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isValidHookId(hookId), "hook_id must match ^[a-z][a-z0-9_.:-]{2,63}$")
        try require(isNonEmpty(label, maxLength: 128), "hook label must be 1..128 characters")
        try require(priority >= SchemaV1.minHookPriority && priority <= SchemaV1.maxHookPriority, "hook priority outside [-1000, 1000]")
        try require(timeoutMS >= 1 && timeoutMS <= SchemaV1.maxHookTimeoutMS, "hook timeout_ms outside [1, 5000]")
        try require(maxMutationBytes >= 0 && maxMutationBytes <= SchemaV1.maxHookMutationBytes, "hook mutation budget outside [0, 1 MiB]")
        try require(requiresFreshRevalidation, "a hook result always requires fresh revalidation")
        if mode == .readOnlyTap {
            try require(maxMutationBytes == 0, "a read_only_tap may not declare a mutation budget")
        } else {
            try require(maxMutationBytes > 0, "a mutating_middleware hook needs a non-zero bounded mutation budget")
        }
    }
}

public struct HookInvocationRecord: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let invocationId: String
    public let hookId: String
    public let stage: HookStage
    public let mode: HookMode
    public let provenance: HookProvenance
    public let priority: Int
    public let orderIndex: Int
    public let startedAtMonotonicMS: Int
    public let durationMS: Int
    public let timeoutMS: Int
    public let outcome: HookOutcome
    public let beforeHash: String
    public let afterHash: AbsentString
    public let mutationBytes: Int
    public let mutated: Bool
    public let diffMetadata: [String: JSONValue]
    public let errorMessage: AbsentString
    public let requiresFreshRevalidation: Bool
    public let resultIsUntrustedProposal: Bool
    public let resultAuthority: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case invocationId = "invocation_id"
        case hookId = "hook_id"
        case stage, mode, provenance, priority
        case orderIndex = "order_index"
        case startedAtMonotonicMS = "started_at_monotonic_ms"
        case durationMS = "duration_ms"
        case timeoutMS = "timeout_ms"
        case outcome
        case beforeHash = "before_hash"
        case afterHash = "after_hash"
        case mutationBytes = "mutation_bytes"
        case mutated
        case diffMetadata = "diff_metadata"
        case errorMessage = "error_message"
        case requiresFreshRevalidation = "requires_fresh_revalidation"
        case resultIsUntrustedProposal = "result_is_untrusted_proposal"
        case resultAuthority = "result_authority"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(invocationId, maxLength: 64), "invocation_id must be 1..64 characters")
        try require(isNonEmpty(hookId, maxLength: 64), "hook_id must be 1..64 characters")
        try require(priority >= SchemaV1.minHookPriority && priority <= SchemaV1.maxHookPriority, "hook priority outside [-1000, 1000]")
        try require(orderIndex >= 0 && orderIndex <= 10_000, "order_index outside [0, 10000]")
        try require(startedAtMonotonicMS >= 0, "started_at_monotonic_ms must be non-negative")
        try require(durationMS >= 0 && durationMS <= SchemaV1.maxHookTimeoutMS + 1_000, "duration_ms outside [0, 6000]")
        try require(timeoutMS >= 1 && timeoutMS <= SchemaV1.maxHookTimeoutMS, "timeout_ms outside [1, 5000]")
        try require(mutationBytes >= 0 && mutationBytes <= SchemaV1.maxHookMutationBytes, "mutation_bytes outside [0, 1 MiB]")
        try require(isHex64(beforeHash), "before_hash must be 64 lowercase hex characters")
        try require(requiresFreshRevalidation, "a hook result always requires fresh revalidation")
        try require(resultIsUntrustedProposal, "a hook result is always an untrusted proposal")
        try require(resultAuthority == "none", "a hook result carries no authority")
        if durationMS > timeoutMS && outcome == .applied {
            try require(false, "an applied hook cannot exceed its declared timeout")
        }
        if mode == .readOnlyTap {
            try require(!mutated && mutationBytes == 0 && afterHash.isAbsent, "a read_only_tap cannot mutate or produce an after_hash")
        }
        if mutated {
            try require(!afterHash.isAbsent, "a mutated hook result requires after_hash evidence")
            try require(mutationBytes > 0, "a mutated hook result requires a positive mutation_bytes")
            try require(outcome == .applied, "only an applied hook may report a mutation")
        } else {
            try require(afterHash.isAbsent, "an unmutated invocation cannot carry after_hash")
            try require(mutationBytes == 0, "an unmutated invocation cannot report mutation_bytes")
        }
        if outcome == .timeout || outcome == .error {
            try require(!errorMessage.isAbsent, "timeout/error invocations must record an error_message")
        }
        if outcome == .applied {
            try require(errorMessage.isAbsent, "an applied invocation cannot carry an error_message")
        }
    }
}

public struct HookContractFixture: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let fixtureId: String
    public let stage: HookStage
    public let registrations: [HookRegistration]
    public let expectedOrder: [String]
    public let invocationRecords: [HookInvocationRecord]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case fixtureId = "fixture_id"
        case stage, registrations
        case expectedOrder = "expected_order"
        case invocationRecords = "invocation_records"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(fixtureId, maxLength: 64), "fixture_id must be 1..64 characters")
        try require(!registrations.isEmpty && registrations.count <= 32, "fixture needs 1..32 registrations")
        try require(!expectedOrder.isEmpty && expectedOrder.count <= 32, "expected_order needs 1..32 entries")
        try require(invocationRecords.count <= 64, "invocation_records is limited to 64 entries")
        try require(isUnique(registrations.map(\.hookId)), "duplicate hook_id in fixture registrations")
        try require(isUnique(invocationRecords.map(\.invocationId)), "duplicate invocation_id in fixture records")
        for registration in registrations {
            try registration.validate()
            try require(registration.stage == stage, "every registration must target the fixture's stage")
        }
        let ids = registrations.map(\.hookId)
        try require(Set(ids) == Set(expectedOrder), "expected_order must list exactly the registered hook_ids")
        let derived = registrations
            .sorted { lhs, rhs in
                if lhs.priority != rhs.priority { return lhs.priority > rhs.priority }
                return lhs.hookId < rhs.hookId
            }
            .map(\.hookId)
        try require(derived == expectedOrder, "expected_order must be priority-descending then hook_id ascending")
        let registered = Set(ids)
        for record in invocationRecords {
            try record.validate()
            try require(registered.contains(record.hookId), "invocation records name an unregistered hook \(record.hookId)")
        }
    }
}

private func isValidHookId(_ value: String) -> Bool {
    guard value.count >= 3 && value.count <= 64 else { return false }
    guard let first = value.first, ("a"..."z").contains(first) else { return false }
    let allowedAfter = Set("abcdefghijklmnopqrstuvwxyz0123456789_.:-")
    return value.dropFirst().allSatisfy { allowedAfter.contains($0) }
}
