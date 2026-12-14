// Frozen Schema v1 and IPC enums. Raw values are the only wire representation and
// must match the Python contracts byte for byte (tests/swift/test_swift_parity.py).

public enum AbsentReason: String, Codable, CaseIterable {
    case notExposed = "not_exposed"
    case redactedByProvider = "redacted_by_provider"
    case redactedByPolicy = "redacted_by_policy"
    case pruned
    case unsupportedCapability = "unsupported_capability"
    case missingArtifact = "missing_artifact"
    case expired
    case notApplicable = "not_applicable"
}

public enum TrustLabel: String, Codable, CaseIterable {
    case system
    case user
    case untrustedScreen = "untrusted_screen"
    case memory
}

public enum ReasoningProvenance: String, Codable, CaseIterable {
    case nativeThinking = "native_thinking"
    case promptedCot = "prompted_cot"
    case humanEdited = "human_edited"
    case providerSummarized = "provider_summarized"
    case redactedByProvider = "redacted_by_provider"
}

public enum ActionType: String, Codable, CaseIterable {
    case click
    case doubleClick = "double_click"
    case rightClick = "right_click"
    case move
    case drag
    case scroll
    case typeText = "type_text"
    case keyPress = "key_press"
    case hotkey
    case wait
    case finish
    case abort
}

public enum PolicyVerdict: String, Codable, CaseIterable {
    case allow
    case ask
    case deny
}

public enum DispatchStatus: String, Codable, CaseIterable {
    case prepared
    case posted
    case rejected
    case canceled
    case unresolved
    case verified
}

public enum OutcomeVerdict: String, Codable, CaseIterable {
    case confirmed
    case contradicted
    case unknown
}

public enum PerceptionChannel: String, Codable, CaseIterable {
    case pixels
    case ax
    case ocr
    case dom
}

public enum CoordinateSpace: String, Codable, CaseIterable {
    case desktopPoints = "desktop_points"
    case imagePixels = "image_pixels"
}

public enum FocusState: String, Codable, CaseIterable {
    case focused
    case unfocused
    case unknown
}

public enum VerifierSignalType: String, Codable, CaseIterable {
    case pixelDiff = "pixel_diff"
    case axTreeDiff = "ax_tree_diff"
    case windowTitle = "window_title"
    case elementState = "element_state"
    case ocrText = "ocr_text"
    case modelCritique = "model_critique"
    case humanCorrection = "human_correction"
}

public enum ConfigStage: String, Codable, CaseIterable {
    case perception
    case context
    case decoding
    case reasoning
    case actions
    case memory
    case execution
}

public enum DisclosureLevel: String, Codable, CaseIterable {
    case l1 = "L1"
    case l3Common = "L3_common"
    case l3Advanced = "L3_advanced"
    case l4 = "L4"
}

public enum ConfigValueType: String, Codable, CaseIterable {
    case bool
    case int
    case float
    case string
    case enumeration = "enum"
}

public enum ConfigResetRule: String, Codable, CaseIterable {
    case resetToDefault = "reset_to_default"
    case resetToProfile = "reset_to_profile"
    case notResettable = "not_resettable"
}

public enum EffectScope: String, Codable, CaseIterable {
    case nextPrediction = "next_prediction"
    case nextStep = "next_step"
    case modelReload = "model_reload"
    case newRun = "new_run"
}

public enum EventType: String, Codable, CaseIterable {
    case runStarted = "run_started"
    case runFinished = "run_finished"
    case observationCaptured = "observation_captured"
    case contextAssembled = "context_assembled"
    case reasoningRecorded = "reasoning_recorded"
    case proposalCreated = "proposal_created"
    case policyDecided = "policy_decided"
    case approvalGranted = "approval_granted"
    case dispatchPrepared = "dispatch_prepared"
    case dispatchPosted = "dispatch_posted"
    case dispatchRejected = "dispatch_rejected"
    case outcomeVerified = "outcome_verified"
    case hookInvoked = "hook_invoked"
    case configApplied = "config_applied"
    case error
    case cancelled
    case unresolved
}

public enum HookStage: String, Codable, CaseIterable {
    case onObserve = "on_observe"
    case onContext = "on_context"
    case onPrompt = "on_prompt"
    case onReason = "on_reason"
    case onPropose = "on_propose"
    case onReview = "on_review"
    case onVerify = "on_verify"
    case onMemory = "on_memory"
}

public enum HookMode: String, Codable, CaseIterable {
    case readOnlyTap = "read_only_tap"
    case mutatingMiddleware = "mutating_middleware"
}

public enum HookProvenance: String, Codable, CaseIterable {
    case builtin
    case userConfig = "user_config"
    case skillPackage = "skill_package"
    case workbench
}

public enum HookOutcome: String, Codable, CaseIterable {
    case applied
    case skipped
    case timeout
    case error
    case rejected
}

public enum MessageType: String, Codable, CaseIterable {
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

public enum MessagePriority: String, Codable, CaseIterable {
    case control
    case high
    case normal
    case low
}

public enum EventTopic: String, Codable, CaseIterable {
    case runEvents = "run_events"
    case dispatchEvents = "dispatch_events"
    case hookEvents = "hook_events"
    case configEvents = "config_events"
    case artifactEvents = "artifact_events"
}

public enum ErrorCode: String, Codable, CaseIterable {
    case schemaVersionUnsupported = "schema_version_unsupported"
    case unknownMessageType = "unknown_message_type"
    case invalidEnvelope = "invalid_envelope"
    case malformedPayload = "malformed_payload"
    case expiredDeadline = "expired_deadline"
    case duplicateRequestId = "duplicate_request_id"
    case duplicateDispatchId = "duplicate_dispatch_id"
    case nonMonotonicSeq = "non_monotonic_seq"
    case staleBootId = "stale_boot_id"
    case staleSessionId = "stale_session_id"
    case staleGeneration = "stale_generation"
    case sessionNotNegotiated = "session_not_negotiated"
    case alreadyNegotiated = "already_negotiated"
    case frameTooLarge = "frame_too_large"
    case backpressureRejected = "backpressure_rejected"
    case deadlineExceeded = "deadline_exceeded"
    case unsupportedCapability = "unsupported_capability"
    case unknownDispatchId = "unknown_dispatch_id"
    case cancelled
    case internalError = "internal_error"
}
