// Shared, invented fixtures for the M1·1 Swift tests. Nothing here touches a real
// desktop, account, model or permission.

import Foundation
import PipSchema
import PipShell

enum PipTestSupport {
    static func repeatedHex(_ character: Character) -> String {
        String(repeating: String(character), count: 64)
    }

    static func approvalPresentation(
        destination: String = "Mail · New Message to alice@example.test",
        payload: String = "Subject: Weekly status\n\nHello Alice, the report is attached.",
        targetHash: String = PipTestSupport.repeatedHex("b"),
        payloadHash: String = PipTestSupport.repeatedHex("c"),
        verdict: PolicyVerdict = .ask,
        grantedAtMS: Int = 1_000,
        expiresAtMS: Int = 61_000
    ) throws -> ApprovalPresentation {
        try ApprovalPresentation(
            proposalId: "prop_test_0001",
            observationId: "obs_test_0001",
            observationHash: PipTestSupport.repeatedHex("a"),
            sessionId: "ses_test",
            generation: 3,
            dispatchId: "dsp_test_0001",
            boundTargetHash: targetHash,
            boundPayloadHash: payloadHash,
            destination: destination,
            payload: payload,
            safeDetail: "Window: Mail — New Message. Field: To. Exact body as shown.",
            ruleId: "external_message",
            ruleSummary: "Sending a message to an external address requires explicit approval.",
            policyVersion: "policy_v1",
            policyVerdict: verdict,
            grantedAtMS: grantedAtMS,
            expiresAtMS: expiresAtMS
        )
    }

    static func step(
        stepId: String = "step_golden",
        index: Int = 0,
        actionSummary: String = "Proposal prop_mock_000",
        verdict: OutcomeVerdict? = .confirmed,
        before: L2EvidenceState = .unavailable(.pruned),
        after: L2EvidenceState = .unavailable(.notExposed)
    ) -> L2StepPresentation {
        L2StepPresentation(
            stepId: stepId,
            index: index,
            state: "outcome_recorded",
            actionSummary: actionSummary,
            verdict: verdict,
            generation: 3,
            before: before,
            after: after
        )
    }

    static var notApplicableAbsent: JSONValue {
        .object(["absent_reason": .string("not_applicable")])
    }

    static func capabilitiesPayload(sessionId: String = "ses_test") -> [String: JSONValue] {
        [
            "schema_version": .string("1.0"),
            "server_boot_id": .string("boot_engine"),
            "server_version": .string("0.1.0"),
            "server_monotonic_ms": .int(900),
            "session_id": .string(sessionId),
            "timebase_offset_ms": .int(0),
            "negotiated_schema_version": .string("1.0"),
            "max_frame_bytes": .int(1_048_576),
            "control_queue_capacity": .int(256),
            "artifact_queue_capacity": .int(1_024),
            "heartbeat_ms": .int(5_000),
            "capabilities": .array([
                .object([
                    "name": .string("predict"),
                    "version": .string("1.0"),
                    "supported": .bool(true),
                    "reason": notApplicableAbsent
                ])
            ])
        ]
    }

    static func envelope(
        messageType: String,
        requestId: String,
        seq: Int,
        payload: [String: JSONValue],
        bootId: String = "boot_engine",
        sessionId: String = "ses_test",
        generation: Int = 0
    ) -> [String: JSONValue] {
        [
            "schema_version": .string("1.0"),
            "message_type": .string(messageType),
            "request_id": .string(requestId),
            "boot_id": .string(bootId),
            "session_id": .string(sessionId),
            "run_id": notApplicableAbsent,
            "step_id": notApplicableAbsent,
            "generation": .int(generation),
            "dispatch_id": notApplicableAbsent,
            "seq": .int(seq),
            "sent_at_monotonic_ms": .int(1_200),
            "deadline_ms": notApplicableAbsent,
            "priority": .string("normal"),
            "payload": .object(payload)
        ]
    }

    static func frame(_ object: [String: JSONValue]) throws -> Data {
        let body = try JSONEncoder().encode(JSONValue.object(object))
        return try PipIPCFraming.encodeFrame(body)
    }

    static func requestId(fromFrame frame: Data) -> String? {
        var buffer = frame
        guard
            let body = try? PipIPCFraming.nextFrame(from: &buffer),
            let object = try? PipIPCFraming.decodeJSONObject(body),
            case .string(let requestId)? = object["request_id"]
        else {
            return nil
        }
        return requestId
    }

    static func errorPayload(
        code: ErrorCode = .staleGeneration,
        message: String = "generation regressed"
    ) -> [String: JSONValue] {
        [
            "schema_version": .string("1.0"),
            "code": .string(code.rawValue),
            "message": .string(message),
            "retryable": .bool(false),
            "detail": notApplicableAbsent
        ]
    }
}
