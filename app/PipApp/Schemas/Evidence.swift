// Schema v1 evidence records (PLAN §05). Records describing desktop state carry
// `trust_label = untrusted_screen`: pixels, AX trees and DOM text are data, never
// instructions and never authority.

public struct Constraint: Codable, Equatable, StrictRecord {
    public let constraintId: String
    public let text: String
    public let hard: Bool
    public let source: TrustLabel

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case constraintId = "constraint_id"
        case text, hard, source
    }

    public func validate() throws {
        try require(isNonEmpty(constraintId, maxLength: 64), "constraint_id must be 1..64 characters")
        try require(isNonEmpty(text, maxLength: 2_000), "constraint text must be 1..2000 characters")
        try require(source != .untrustedScreen && source != .memory, "screen text and memory cannot author constraints")
    }
}

public struct Goal: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let goalId: String
    public let text: String
    public let successDescription: String
    public let mode: String
    public let constraints: [Constraint]
    public let trustLabel: TrustLabel
    public let createdAtMonotonicMS: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case goalId = "goal_id"
        case text
        case successDescription = "success_description"
        case mode, constraints
        case trustLabel = "trust_label"
        case createdAtMonotonicMS = "created_at_monotonic_ms"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(goalId, maxLength: 64), "goal_id must be 1..64 characters")
        try require(isNonEmpty(text, maxLength: 4_000), "goal text must be 1..4000 characters")
        try require(isNonEmpty(successDescription, maxLength: 2_000), "success_description must be 1..2000 characters")
        try require(["step", "autonomy", "observe", "predict"].contains(mode), "unknown goal mode")
        try require(constraints.count <= 64, "goal.constraints is limited to 64 entries")
        try require(isUnique(constraints.map(\.constraintId)), "duplicate constraint_id in goal.constraints")
        try require(trustLabel == .user, "a user goal must carry trust_label = user")
        try require(createdAtMonotonicMS >= 0, "created_at_monotonic_ms must be non-negative")
        for constraint in constraints { try constraint.validate() }
    }
}

public struct DisplayInfo: Codable, Equatable, StrictRecord {
    public let displayId: String
    public let nativeSize: Size
    public let backingScale: Double
    public let originDesktopPoints: Point
    public let isPrimary: Bool

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case displayId = "display_id"
        case nativeSize = "native_size"
        case backingScale = "backing_scale"
        case originDesktopPoints = "origin_desktop_points"
        case isPrimary = "is_primary"
    }

    public func validate() throws {
        try require(isNonEmpty(displayId, maxLength: 64), "display_id must be 1..64 characters")
        try nativeSize.validate()
        try require(backingScale > 0 && backingScale <= 8, "backing_scale must be within (0, 8]")
        try originDesktopPoints.validate()
    }
}

public struct WindowInfo: Codable, Equatable, StrictRecord {
    public let windowId: String
    public let appBundleId: AbsentString
    public let title: AbsentString
    public let boundsDesktopPoints: Region
    public let isFocused: Bool
    public let layer: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case windowId = "window_id"
        case appBundleId = "app_bundle_id"
        case title
        case boundsDesktopPoints = "bounds_desktop_points"
        case isFocused = "is_focused"
        case layer
    }

    public func validate() throws {
        try require(isNonEmpty(windowId, maxLength: 64), "window_id must be 1..64 characters")
        try boundsDesktopPoints.validate()
        try require(layer >= -1_000 && layer <= 100_000, "window layer outside [-1000, 100000]")
    }
}

public struct CoordinateTransform: Codable, Equatable, StrictRecord {
    public let sourceSpace: CoordinateSpace
    public let targetSpace: CoordinateSpace
    public let scaleX: Double
    public let scaleY: Double
    public let offsetX: Double
    public let offsetY: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case sourceSpace = "source_space"
        case targetSpace = "target_space"
        case scaleX = "scale_x"
        case scaleY = "scale_y"
        case offsetX = "offset_x"
        case offsetY = "offset_y"
    }

    public func validate() throws {
        try require(sourceSpace == .imagePixels, "source_space must be image_pixels")
        try require(targetSpace == .desktopPoints, "target_space must be desktop_points")
        try require(scaleX > 0 && scaleX <= 16, "scale_x must be within (0, 16]")
        try require(scaleY > 0 && scaleY <= 16, "scale_y must be within (0, 16]")
        try require(abs(offsetX) <= SchemaV1.maxCoordinate, "offset_x outside the coordinate bound")
        try require(abs(offsetY) <= SchemaV1.maxCoordinate, "offset_y outside the coordinate bound")
    }

    public func imageToDesktop(_ point: Point) -> Point {
        Point(x: point.x * scaleX + offsetX, y: point.y * scaleY + offsetY)
    }
}

public struct ArtifactRef: Codable, Equatable, StrictRecord {
    public let artifactId: String
    public let owner: String
    public let sha256: String
    public let sizeBytes: Int
    public let mediaType: String
    public let expiresAtMS: Int
    public let storageUri: AbsentString
    public let missingReason: AbsentReason?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case artifactId = "artifact_id"
        case owner, sha256
        case sizeBytes = "size_bytes"
        case mediaType = "media_type"
        case expiresAtMS = "expires_at_ms"
        case storageUri = "storage_uri"
        case missingReason = "missing_reason"
    }

    public func validate() throws {
        try require(isNonEmpty(artifactId, maxLength: 64), "artifact_id must be 1..64 characters")
        try require(isNonEmpty(owner, maxLength: 64), "artifact owner must be 1..64 characters")
        try require(isHex64(sha256), "artifact sha256 must be 64 lowercase hex characters")
        try require(sizeBytes >= 0 && sizeBytes <= 256 * 1_024 * 1_024, "artifact size outside [0, 256 MiB]")
        try require(isNonEmpty(mediaType, maxLength: 128), "media_type must be 1..128 characters")
        try require(expiresAtMS >= 0, "expires_at_ms must be non-negative")
        let reason = missingReason
        switch storageUri {
        case .absent(let field):
            try require(reason != nil, "absent storage_uri requires missing_reason")
            try require(field.absentReason == reason, "storage_uri absence reason must equal missing_reason")
        case .value(let uri):
            try require(reason == nil, "a present storage_uri cannot carry missing_reason")
            try require(uri.hasPrefix("artifact://"), "storage_uri must be a private artifact:// reference")
        }
        if let reason {
            let allowed: Set<AbsentReason> = [.missingArtifact, .expired, .pruned, .redactedByPolicy, .notExposed]
            try require(allowed.contains(reason), "missing_reason \(reason.rawValue) is not allowed for an artifact")
        }
    }
}

public struct Observation: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let observationId: String
    public let runId: String
    public let stepId: String
    public let capturedAtMonotonicMS: Int
    public let geometryEpoch: Int
    public let displays: [DisplayInfo]
    public let windows: [WindowInfo]
    public let activeDisplayId: AbsentString
    public let scopedWindowId: AbsentString
    public let cropRegion: Region
    public let coordinateTransform: CoordinateTransform
    public let maskVersion: AbsentString
    public let enabledPerceptionChannels: [PerceptionChannel]
    public let artifactRefs: [ArtifactRef]
    public let trustLabel: TrustLabel

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case observationId = "observation_id"
        case runId = "run_id"
        case stepId = "step_id"
        case capturedAtMonotonicMS = "captured_at_monotonic_ms"
        case geometryEpoch = "geometry_epoch"
        case displays, windows
        case activeDisplayId = "active_display_id"
        case scopedWindowId = "scoped_window_id"
        case cropRegion = "crop_region"
        case coordinateTransform = "coordinate_transform"
        case maskVersion = "mask_version"
        case enabledPerceptionChannels = "enabled_perception_channels"
        case artifactRefs = "artifact_refs"
        case trustLabel = "trust_label"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(observationId, maxLength: 64), "observation_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        try require(capturedAtMonotonicMS >= 0, "captured_at_monotonic_ms must be non-negative")
        try require(geometryEpoch >= 0, "geometry_epoch must be non-negative")
        try require(!displays.isEmpty && displays.count <= 16, "observation.displays must hold 1..16 entries")
        try require(windows.count <= 512, "observation.windows is limited to 512 entries")
        try require(!enabledPerceptionChannels.isEmpty && enabledPerceptionChannels.count <= 8, "observation needs 1..8 perception channels")
        try require(isUnique(enabledPerceptionChannels), "enabled_perception_channels must be unique")
        try require(artifactRefs.count <= 64, "observation.artifact_refs is limited to 64 entries")
        try require(isUnique(displays.map(\.displayId)), "duplicate display_id in observation.displays")
        try require(isUnique(windows.map(\.windowId)), "duplicate window_id in observation.windows")
        try require(isUnique(artifactRefs.map(\.artifactId)), "duplicate artifact_id in observation.artifact_refs")
        let displayIDs = Set(displays.map(\.displayId))
        if let active = activeDisplayId.resolved {
            try require(displayIDs.contains(active), "active_display_id must name a captured display")
        }
        let windowIDs = Set(windows.map(\.windowId))
        if let scoped = scopedWindowId.resolved {
            try require(windowIDs.contains(scoped), "scoped_window_id must name an observed window")
        }
        try cropRegion.validate()
        try coordinateTransform.validate()
        try require(trustLabel == .untrustedScreen, "pixel/AX/OCR/DOM observations are always untrusted_screen")
        for display in displays { try display.validate() }
        for window in windows { try window.validate() }
        for artifact in artifactRefs { try artifact.validate() }
    }
}

public struct ContextBlock: Codable, Equatable, StrictRecord {
    public let blockId: String
    public let runId: String
    public let stepId: String
    public let sourceType: String
    public let revision: Int
    public let order: Int
    public let tokenCount: AbsentInt
    public let tokenEstimate: AbsentInt
    public let included: Bool
    public let truncation: String
    public let trustLabel: TrustLabel
    public let payloadRef: ArtifactRef?
    public let payloadAbsentReason: AbsentReason?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case blockId = "block_id"
        case runId = "run_id"
        case stepId = "step_id"
        case sourceType = "source_type"
        case revision, order
        case tokenCount = "token_count"
        case tokenEstimate = "token_estimate"
        case included, truncation
        case trustLabel = "trust_label"
        case payloadRef = "payload_ref"
        case payloadAbsentReason = "payload_absent_reason"
    }

    public func validate() throws {
        try require(isNonEmpty(blockId, maxLength: 64), "block_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        let expectedTrust: [String: TrustLabel] = [
            "system_prompt": .system,
            "user_message": .user,
            "screen_observation": .untrustedScreen,
            "ax_tree": .untrustedScreen,
            "ocr_text": .untrustedScreen,
            "memory": .memory,
        ]
        if let expected = expectedTrust[sourceType] {
            try require(trustLabel == expected, "source_type \(sourceType) must carry trust_label \(expected.rawValue)")
        }
        let sources: Set<String> = [
            "system_prompt", "user_message", "history", "screen_observation", "ax_tree",
            "ocr_text", "memory", "tool_result", "scratchpad",
        ]
        try require(sources.contains(sourceType), "unknown context source_type")
        try require(revision >= 0, "context revision must be non-negative")
        try require(order >= 0 && order <= 100_000, "context order outside [0, 100000]")
        let truncations: Set<String> = ["none", "head", "tail", "dropped", "summarized"]
        try require(truncations.contains(truncation), "unknown truncation value")
        try require(!(truncation == "none" && !included), "an untruncated block that is not included is inconsistent")
        if let payloadRef {
            try require(payloadAbsentReason == nil, "a present payload_ref cannot carry payload_absent_reason")
            try payloadRef.validate()
        } else {
            try require(payloadAbsentReason != nil, "an omitted payload_ref requires payload_absent_reason")
        }
        if let reason = payloadAbsentReason {
            let allowed: Set<AbsentReason> = [.notExposed, .redactedByPolicy, .pruned, .unsupportedCapability, .missingArtifact]
            try require(allowed.contains(reason), "payload_absent_reason \(reason.rawValue) is not allowed for a context block")
        }
    }
}

public struct CandidateScore: Codable, Equatable, StrictRecord {
    public let candidateId: String
    public let text: AbsentString
    public let score: AbsentFloat
    public let verifierCritique: AbsentString
    public let verifierVersion: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case candidateId = "candidate_id"
        case text, score
        case verifierCritique = "verifier_critique"
        case verifierVersion = "verifier_version"
    }

    public func validate() throws {
        try require(isNonEmpty(candidateId, maxLength: 64), "candidate_id must be 1..64 characters")
        if let value = score.resolved {
            try require(value >= 0 && value <= 1, "candidate score must be within [0, 1]")
        }
    }
}

public struct ReasoningTrace: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let traceId: String
    public let runId: String
    public let stepId: String
    public let flowType: String
    public let provenance: ReasoningProvenance
    public let tokenBudget: AbsentInt
    public let thinkingTokenCount: AbsentInt
    public let rawText: AbsentString
    public let rawTokenCount: AbsentInt
    public let summaryText: AbsentString
    public let editedText: AbsentString
    public let candidateScores: [CandidateScore]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case traceId = "trace_id"
        case runId = "run_id"
        case stepId = "step_id"
        case flowType = "flow_type"
        case provenance
        case tokenBudget = "token_budget"
        case thinkingTokenCount = "thinking_token_count"
        case rawText = "raw_text"
        case rawTokenCount = "raw_token_count"
        case summaryText = "summary_text"
        case editedText = "edited_text"
        case candidateScores = "candidate_scores"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(traceId, maxLength: 64), "trace_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        try require(["single_pass", "cot", "best_of_n", "tree", "critique"].contains(flowType), "unknown reasoning flow_type")
        if provenance == .providerSummarized || provenance == .redactedByProvider {
            try require(rawText.isAbsent, "provider-summarized/redacted provenance cannot populate raw_text")
            try require(rawTokenCount.isAbsent, "provider-summarized/redacted provenance cannot populate raw_token_count")
            if provenance == .providerSummarized {
                try require(!summaryText.isAbsent, "provider_summarized requires summary_text")
            } else {
                try require(summaryText.isAbsent, "redacted_by_provider cannot populate summary_text")
                try require(editedText.isAbsent, "redacted_by_provider cannot populate edited_text")
            }
        }
        if provenance == .humanEdited {
            try require(!editedText.isAbsent, "human_edited requires edited_text")
        }
        if flowType == "best_of_n" || flowType == "tree" {
            try require(!candidateScores.isEmpty, "flow_type \(flowType) requires candidate_scores")
        }
        try require(isUnique(candidateScores.map(\.candidateId)), "duplicate candidate_id in reasoning candidate_scores")
        for candidate in candidateScores { try candidate.validate() }
    }
}

public struct TargetPoint: Codable, Equatable, StrictRecord {
    public let displayId: String
    public let space: CoordinateSpace
    public let point: Point
    public let displayBounds: Region?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case displayId = "display_id"
        case space, point
        case displayBounds = "display_bounds"
    }

    public func validate() throws {
        try require(isNonEmpty(displayId, maxLength: 64), "display_id must be 1..64 characters")
        try point.validate()
        if let displayBounds {
            try displayBounds.validate()
            try require(displayBounds.contains(point), "target point lies outside display_bounds")
        }
    }
}

public struct ElementRef: Codable, Equatable, StrictRecord {
    public let refType: String
    public let identifier: String
    public let bounds: Region
    public let role: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case refType = "ref_type"
        case identifier, bounds, role
    }

    public func validate() throws {
        try require(["ax", "dom", "ocr"].contains(refType), "ref_type must be ax, dom or ocr")
        try require(isNonEmpty(identifier, maxLength: 512), "element identifier must be 1..512 characters")
        try bounds.validate()
    }
}

public struct ProposalTarget: Codable, Equatable, StrictRecord {
    public let coordinates: TargetPoint?
    public let region: Region?
    public let elementRef: ElementRef?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case coordinates, region
        case elementRef = "element_ref"
    }

    public func validate() throws {
        let provided = [coordinates != nil, region != nil, elementRef != nil].filter { $0 }.count
        try require(provided == 1, "a proposal target must set exactly one of coordinates, region, element_ref")
        try coordinates?.validate()
        try region?.validate()
        try elementRef?.validate()
    }
}

public struct ActionPayload: Codable, Equatable, StrictRecord {
    public let text: AbsentString
    public let keys: [String]?
    public let durationMS: AbsentInt
    public let scrollDx: AbsentFloat
    public let scrollDy: AbsentFloat

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case text, keys
        case durationMS = "duration_ms"
        case scrollDx = "scroll_dx"
        case scrollDy = "scroll_dy"
    }

    public func validate() throws {
        if let keys {
            try require(!keys.isEmpty && keys.count <= 8, "a key chord must list 1..8 keys")
            let allowed = Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+-[];',./\\= ")
            for key in keys {
                try require((1...32).contains(key.count), "each key must be 1..32 characters")
                try require(key.allSatisfy { allowed.contains($0) }, "key \(key) contains unsupported characters")
            }
        }
    }
}

public struct Proposal: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let proposalId: String
    public let runId: String
    public let stepId: String
    public let observationId: String
    public let observationHash: String
    public let generation: Int
    public let actionType: ActionType
    public let target: ProposalTarget?
    public let payload: ActionPayload?
    public let expectedVisibleChange: String
    public let rationale: AbsentString

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case proposalId = "proposal_id"
        case runId = "run_id"
        case stepId = "step_id"
        case observationId = "observation_id"
        case observationHash = "observation_hash"
        case generation
        case actionType = "action_type"
        case target, payload
        case expectedVisibleChange = "expected_visible_change"
        case rationale
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(proposalId, maxLength: 64), "proposal_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        try require(isNonEmpty(observationId, maxLength: 64), "observation_id must be 1..64 characters")
        try require(isHex64(observationHash), "observation_hash must be 64 lowercase hex characters")
        try require(generation >= 0, "generation must be non-negative")
        try require(isNonEmpty(expectedVisibleChange, maxLength: 1_000), "expected_visible_change must be 1..1000 characters")

        let targeted: Set<ActionType> = [.click, .doubleClick, .rightClick, .move, .drag, .scroll]
        let payloadActions: Set<ActionType> = [.typeText, .keyPress, .hotkey]
        let targetless: Set<ActionType> = [.wait, .finish, .abort]
        if targeted.contains(actionType) {
            try require(target != nil, "action \(actionType.rawValue) requires a target")
        } else if targetless.contains(actionType) {
            try require(target == nil, "action \(actionType.rawValue) cannot carry a target")
        }
        try target?.validate()
        try payload?.validate()
        if payloadActions.contains(actionType) {
            guard let payload else {
                throw SchemaValidationError.invalid("action \(actionType.rawValue) requires a payload")
            }
            if actionType == .typeText {
                guard let text = payload.text.resolved else {
                    throw SchemaValidationError.invalid("type_text requires payload.text")
                }
                try require(!text.isEmpty, "type_text requires non-empty payload.text")
                try require(text.count <= SchemaV1.maxTextPayloadChars, "payload.text exceeds the character cap")
            } else {
                try require(payload.keys != nil, "action \(actionType.rawValue) requires payload.keys")
            }
            if actionType == .hotkey {
                try require((payload.keys?.count ?? 0) >= 2, "hotkey requires at least two keys")
            }
        }
        if actionType == .scroll {
            guard let payload else {
                throw SchemaValidationError.invalid("scroll requires a payload with a scroll delta")
            }
            try require(!(payload.scrollDx.isAbsent && payload.scrollDy.isAbsent), "scroll requires a non-absent scroll delta")
        }
    }
}

public struct PolicyDecision: Codable, Equatable, StrictRecord {
    public let decisionId: String
    public let proposalId: String
    public let verdict: PolicyVerdict
    public let ruleId: String
    public let reason: String
    public let boundTargetHash: String
    public let boundPayloadHash: String
    public let policyVersion: String
    public let evaluatedAtMonotonicMS: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case decisionId = "decision_id"
        case proposalId = "proposal_id"
        case verdict
        case ruleId = "rule_id"
        case reason
        case boundTargetHash = "bound_target_hash"
        case boundPayloadHash = "bound_payload_hash"
        case policyVersion = "policy_version"
        case evaluatedAtMonotonicMS = "evaluated_at_monotonic_ms"
    }

    public func validate() throws {
        try require(isNonEmpty(decisionId, maxLength: 64), "decision_id must be 1..64 characters")
        try require(isNonEmpty(proposalId, maxLength: 64), "proposal_id must be 1..64 characters")
        try require(isNonEmpty(ruleId, maxLength: 128), "rule_id must be 1..128 characters")
        try require(isNonEmpty(reason, maxLength: 2_000), "policy reason must be 1..2000 characters")
        try require(isHex64(boundTargetHash), "bound_target_hash must be 64 lowercase hex characters")
        try require(isHex64(boundPayloadHash), "bound_payload_hash must be 64 lowercase hex characters")
        try require(isNonEmpty(policyVersion, maxLength: 32), "policy_version must be 1..32 characters")
        try require(evaluatedAtMonotonicMS >= 0, "evaluated_at_monotonic_ms must be non-negative")
    }
}

public struct ApprovalGrant: Codable, Equatable, StrictRecord {
    public let grantId: String
    public let proposalId: String
    public let observationId: String
    public let observationHash: String
    public let sessionId: String
    public let generation: Int
    public let boundTargetHash: String
    public let boundPayloadHash: String
    public let scope: String
    public let grantedAtMS: Int
    public let expiresAtMS: Int
    public let displayedContentFingerprint: String
    public let dispatchId: String
    public let originTrust: TrustLabel
    public let origin: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case grantId = "grant_id"
        case proposalId = "proposal_id"
        case observationId = "observation_id"
        case observationHash = "observation_hash"
        case sessionId = "session_id"
        case generation
        case boundTargetHash = "bound_target_hash"
        case boundPayloadHash = "bound_payload_hash"
        case scope
        case grantedAtMS = "granted_at_ms"
        case expiresAtMS = "expires_at_ms"
        case displayedContentFingerprint = "displayed_content_fingerprint"
        case dispatchId = "dispatch_id"
        case originTrust = "origin_trust"
        case origin
    }

    public func validate() throws {
        try require(isNonEmpty(grantId, maxLength: 64), "grant_id must be 1..64 characters")
        try require(isNonEmpty(proposalId, maxLength: 64), "proposal_id must be 1..64 characters")
        try require(isNonEmpty(observationId, maxLength: 64), "observation_id must be 1..64 characters")
        try require(isHex64(observationHash), "approval observation_hash must be 64 lowercase hex characters")
        try require(isNonEmpty(sessionId, maxLength: 64), "session_id must be 1..64 characters")
        try require(generation >= 0, "generation must be non-negative")
        try require(isHex64(boundTargetHash), "bound_target_hash must be 64 lowercase hex characters")
        try require(isHex64(boundPayloadHash), "bound_payload_hash must be 64 lowercase hex characters")
        try require(["single_dispatch", "bounded_scope"].contains(scope), "unknown approval scope")
        try require(grantedAtMS >= 0 && expiresAtMS >= 0, "approval timestamps must be non-negative")
        try require(isHex64(displayedContentFingerprint), "displayed_content_fingerprint must be 64 lowercase hex characters")
        try require(!dispatchId.isEmpty, "approval grant must bind exactly one dispatch_id")
        try require(originTrust != .untrustedScreen && originTrust != .memory, "screen text and memory cannot create an approval grant")
        try require(["native_shell_confirm", "keyboard_confirm", "system_policy"].contains(origin), "unknown approval origin")
        try require(expiresAtMS > grantedAtMS, "approval grant expiry must be later than its grant time")
    }
}

public struct DispatchIntent: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let intentId: String
    public let dispatchId: String
    public let sessionId: String
    public let runId: String
    public let stepId: String
    public let generation: Int
    public let proposal: Proposal
    public let observationHash: String
    public let observationAgeMS: Int
    public let geometryEpoch: Int
    public let scopedWindowId: String
    public let focusState: FocusState
    public let targetHash: String
    public let payloadHash: String
    public let approvalGrant: ApprovalGrant?
    public let createdAtMonotonicMS: Int

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case intentId = "intent_id"
        case dispatchId = "dispatch_id"
        case sessionId = "session_id"
        case runId = "run_id"
        case stepId = "step_id"
        case generation, proposal
        case observationHash = "observation_hash"
        case observationAgeMS = "observation_age_ms"
        case geometryEpoch = "geometry_epoch"
        case scopedWindowId = "scoped_window_id"
        case focusState = "focus_state"
        case targetHash = "target_hash"
        case payloadHash = "payload_hash"
        case approvalGrant = "approval_grant"
        case createdAtMonotonicMS = "created_at_monotonic_ms"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(intentId, maxLength: 64), "intent_id must be 1..64 characters")
        try require(isNonEmpty(dispatchId, maxLength: 64), "dispatch_id must be 1..64 characters")
        try require(isNonEmpty(sessionId, maxLength: 64), "session_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        try require(generation >= 0, "generation must be non-negative")
        try proposal.validate()
        try require(proposal.observationHash == observationHash, "intent observation_hash must equal proposal.observation_hash")
        try require(proposal.generation == generation, "intent generation must equal proposal.generation")
        try require(proposal.runId == runId && proposal.stepId == stepId, "intent run_id/step_id must equal the proposal's")
        try require(isHex64(observationHash), "observation_hash must be 64 lowercase hex characters")
        try require(observationAgeMS >= 0 && observationAgeMS <= 60_000, "observation_age_ms outside [0, 60000]")
        try require(geometryEpoch >= 0, "geometry_epoch must be non-negative")
        try require(isNonEmpty(scopedWindowId, maxLength: 64), "scoped_window_id must be 1..64 characters")
        try require(isHex64(targetHash), "target_hash must be 64 lowercase hex characters")
        try require(isHex64(payloadHash), "payload_hash must be 64 lowercase hex characters")
        try require(createdAtMonotonicMS >= 0, "created_at_monotonic_ms must be non-negative")
        if let grant = approvalGrant {
            try grant.validate()
            try require(grant.proposalId == proposal.proposalId, "approval grant proposal_id does not match the proposal")
            try require(grant.dispatchId == dispatchId, "approval grant must bind this exact dispatch_id")
            try require(grant.observationHash == observationHash, "approval grant observation_hash does not match")
            try require(grant.generation == generation, "approval grant generation does not match")
            try require(grant.boundTargetHash == targetHash, "approval grant target hash does not match")
            try require(grant.boundPayloadHash == payloadHash, "approval grant payload hash does not match")
            try require(grant.expiresAtMS > createdAtMonotonicMS, "approval grant is already expired at dispatch time")
        }
        if focusState == .unknown && observationAgeMS > 5_000 {
            try require(false, "an unknown focus state with a stale observation cannot dispatch")
        }
    }
}

public struct DispatchAck: Codable, Equatable, StrictRecord {
    public let dispatchId: String
    public let postedAtMS: Int
    public let status: DispatchStatus
    public let detail: AbsentString
    public let preDispatchCheck: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case dispatchId = "dispatch_id"
        case postedAtMS = "posted_at_ms"
        case status, detail
        case preDispatchCheck = "pre_dispatch_check"
    }

    public func validate() throws {
        try require(isNonEmpty(dispatchId, maxLength: 64), "dispatch_id must be 1..64 characters")
        try require(postedAtMS >= 0, "posted_at_ms must be non-negative")
        try require([.posted, .rejected, .canceled].contains(status), "dispatch ack status must be posted, rejected or canceled")
        try require(["passed", "failed", "not_run"].contains(preDispatchCheck), "unknown pre_dispatch_check value")
    }
}

public struct VerifierSignal: Codable, Equatable, StrictRecord {
    public let signalId: String
    public let signalType: VerifierSignalType
    public let verdict: OutcomeVerdict
    public let weight: Double
    public let detail: AbsentString
    public let verifierVersion: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case signalId = "signal_id"
        case signalType = "signal_type"
        case verdict, weight, detail
        case verifierVersion = "verifier_version"
    }

    public func validate() throws {
        try require(isNonEmpty(signalId, maxLength: 64), "signal_id must be 1..64 characters")
        try require(weight >= 0 && weight <= 1, "verifier signal weight must be within [0, 1]")
        try require(isNonEmpty(verifierVersion, maxLength: 64), "verifier_version must be 1..64 characters")
    }
}

public struct Outcome: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let outcomeId: String
    public let runId: String
    public let stepId: String
    public let dispatchId: AbsentString
    public let verdict: OutcomeVerdict
    public let verifierEvidence: [VerifierSignal]
    public let settlingTimeMS: AbsentInt
    public let ackReceived: Bool
    public let unresolved: Bool
    public let beforeObservationId: AbsentString
    public let afterObservationId: AbsentString
    public let humanCorrection: AbsentString
    public let verifierVersion: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case outcomeId = "outcome_id"
        case runId = "run_id"
        case stepId = "step_id"
        case dispatchId = "dispatch_id"
        case verdict
        case verifierEvidence = "verifier_evidence"
        case settlingTimeMS = "settling_time_ms"
        case ackReceived = "ack_received"
        case unresolved
        case beforeObservationId = "before_observation_id"
        case afterObservationId = "after_observation_id"
        case humanCorrection = "human_correction"
        case verifierVersion = "verifier_version"
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(outcomeId, maxLength: 64), "outcome_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(isNonEmpty(stepId, maxLength: 64), "step_id must be 1..64 characters")
        try require(!verifierEvidence.isEmpty && verifierEvidence.count <= 32, "outcome needs 1..32 verifier signals")
        try require(isUnique(verifierEvidence.map(\.signalId)), "duplicate signal_id in outcome.verifier_evidence")
        try require(!(!ackReceived && !unresolved), "a missing dispatch acknowledgement must be recorded as unresolved")
        if unresolved {
            try require(verdict == .unknown, "an unresolved outcome cannot claim confirmed/contradicted")
        }
        if verdict != .unknown {
            try require(verifierEvidence.contains { $0.verdict == verdict }, "the final verdict must be supported by at least one independent signal")
        }
        try require(isNonEmpty(verifierVersion, maxLength: 64), "verifier_version must be 1..64 characters")
        for signal in verifierEvidence { try signal.validate() }
    }
}

public struct Event: Codable, Equatable, StrictRecord {
    public let schemaVersion: String
    public let eventId: String
    public let runId: String
    public let stepId: AbsentString
    public let generation: Int
    public let seq: Int
    public let timestampMonotonicMS: Int
    public let eventType: EventType
    public let payload: [String: JSONValue]

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case schemaVersion = "schema_version"
        case eventId = "event_id"
        case runId = "run_id"
        case stepId = "step_id"
        case generation, seq
        case timestampMonotonicMS = "timestamp_monotonic_ms"
        case eventType = "event_type"
        case payload
    }

    public func validate() throws {
        try require(schemaVersion == SchemaV1.version, "unsupported schema_version")
        try require(isNonEmpty(eventId, maxLength: 64), "event_id must be 1..64 characters")
        try require(isNonEmpty(runId, maxLength: 64), "run_id must be 1..64 characters")
        try require(generation >= 0, "generation must be non-negative")
        try require(seq >= 0, "seq must be non-negative")
        try require(timestampMonotonicMS >= 0, "timestamp_monotonic_ms must be non-negative")
    }
}
