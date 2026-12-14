// Consequence approval at L0 (PLAN §10 Consequence-based approval).
//
// The L0 card renders the exact destination and exact payload that the user is
// approving. It never renders a model paraphrase and never returns a bare boolean:
// the only positive decision value is `ApprovalDecision.allowOnce(ApprovalGrant)`,
// and the grant binds proposal, observation, session, generation, exact target and
// payload hashes, one dispatch id and the fingerprint of the text that was actually
// displayed. M2·1 owns the engine round trip; M3·2 revalidates the grant natively at
// the last possible point.
//
// If the displayed destination or payload changes, the recomputed fingerprint
// changes, so a grant minted for the old text cannot be presented as approval of the
// new text.

import Foundation
import PipSchema

public enum ApprovalGrantMintingError: Error, Equatable, CustomStringConvertible {
    case invalid(String)
    case policyDidNotAsk
    case expired(nowMS: Int, expiresAtMS: Int)

    public var description: String {
        switch self {
        case .invalid(let message): return "approval grant rejected: \(message)"
        case .policyDidNotAsk: return "approval grant rejected: the policy decision did not ask"
        case .expired(let now, let expiry):
            return "approval grant rejected: now \(now)ms is at or past expiry \(expiry)ms"
        }
    }
}

/// The exact text and identity of one approval prompt.
public struct ApprovalPresentation: Equatable {
    public static let scopeSingleDispatch = "single_dispatch"
    public static let originNativeShell = "native_shell_confirm"

    public let proposalId: String
    public let observationId: String
    public let observationHash: String
    public let sessionId: String
    public let generation: Int
    public let dispatchId: String
    public let boundTargetHash: String
    public let boundPayloadHash: String
    public let schemaVersion: String
    public let destination: String
    public let payload: String
    public let safeDetail: String?
    public let ruleId: String
    public let ruleSummary: String
    public let policyVersion: String
    public let policyVerdict: PolicyVerdict
    public let grantedAtMS: Int
    public let expiresAtMS: Int

    public init(
        proposalId: String,
        observationId: String,
        observationHash: String,
        sessionId: String,
        generation: Int,
        dispatchId: String,
        boundTargetHash: String,
        boundPayloadHash: String,
        schemaVersion: String = SchemaV1.version,
        destination: String,
        payload: String,
        safeDetail: String?,
        ruleId: String,
        ruleSummary: String,
        policyVersion: String,
        policyVerdict: PolicyVerdict,
        grantedAtMS: Int,
        expiresAtMS: Int
    ) throws {
        guard isNonEmpty(proposalId, maxLength: 64) else {
            throw ApprovalGrantMintingError.invalid("proposal_id must be 1..64 characters")
        }
        guard isNonEmpty(observationId, maxLength: 64) else {
            throw ApprovalGrantMintingError.invalid("observation_id must be 1..64 characters")
        }
        guard isHex64(observationHash) else {
            throw ApprovalGrantMintingError.invalid("observation_hash must be 64 lowercase hex characters")
        }
        guard isNonEmpty(sessionId, maxLength: 64) else {
            throw ApprovalGrantMintingError.invalid("session_id must be 1..64 characters")
        }
        guard generation >= 0 else {
            throw ApprovalGrantMintingError.invalid("generation must be non-negative")
        }
        guard !dispatchId.isEmpty else {
            throw ApprovalGrantMintingError.invalid("one dispatch_id must be bound")
        }
        guard isHex64(boundTargetHash) else {
            throw ApprovalGrantMintingError.invalid("bound_target_hash must be 64 lowercase hex characters")
        }
        guard isHex64(boundPayloadHash) else {
            throw ApprovalGrantMintingError.invalid("bound_payload_hash must be 64 lowercase hex characters")
        }
        guard schemaVersion == SchemaV1.version else {
            throw ApprovalGrantMintingError.invalid("unsupported schema_version \(schemaVersion)")
        }
        guard !destination.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ApprovalGrantMintingError.invalid("the exact destination must be displayed")
        }
        guard !payload.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ApprovalGrantMintingError.invalid("the exact payload must be displayed")
        }
        guard payload.count <= SchemaV1.maxTextPayloadChars else {
            throw ApprovalGrantMintingError.invalid("displayed payload exceeds the schema cap")
        }
        guard isNonEmpty(ruleId, maxLength: 128) else {
            throw ApprovalGrantMintingError.invalid("rule_id must be 1..128 characters")
        }
        guard !ruleSummary.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ApprovalGrantMintingError.invalid("a rule summary must be shown")
        }
        guard isNonEmpty(policyVersion, maxLength: 32) else {
            throw ApprovalGrantMintingError.invalid("policy_version must be 1..32 characters")
        }
        guard expiresAtMS > grantedAtMS else {
            throw ApprovalGrantMintingError.invalid("approval expiry must be later than grant time")
        }
        self.proposalId = proposalId
        self.observationId = observationId
        self.observationHash = observationHash
        self.sessionId = sessionId
        self.generation = generation
        self.dispatchId = dispatchId
        self.boundTargetHash = boundTargetHash
        self.boundPayloadHash = boundPayloadHash
        self.schemaVersion = schemaVersion
        self.destination = destination
        self.payload = payload
        self.safeDetail = safeDetail
        self.ruleId = ruleId
        self.ruleSummary = ruleSummary
        self.policyVersion = policyVersion
        self.policyVerdict = policyVerdict
        self.grantedAtMS = grantedAtMS
        self.expiresAtMS = expiresAtMS
    }

    /// SHA-256 of exactly the strings shown on L0, in this order:
    /// schema version, destination, payload. Nothing else is mixed in, so a reader
    /// can recompute it from the rendered text.
    public var displayedContentFingerprint: String {
        Self.fingerprint(
            schemaVersion: schemaVersion,
            destination: destination,
            payload: payload
        )
    }

    public static func fingerprint(
        schemaVersion: String,
        destination: String,
        payload: String
    ) -> String {
        PipDigest.sha256Hex([schemaVersion, destination, payload])
    }

    /// Mint the M0·1 `ApprovalGrant` for the exact text above.
    ///
    /// This is the only positive approval value the UI can return. It fails closed
    /// when the policy did not ask, when the grant has expired, or when an identity
    /// field is missing.
    public func mintGrant(
        nowMS: Int,
        grantId: String,
        origin: String = ApprovalPresentation.originNativeShell
    ) throws -> ApprovalGrant {
        guard policyVerdict == .ask else {
            throw ApprovalGrantMintingError.policyDidNotAsk
        }
        guard nowMS >= grantedAtMS else {
            throw ApprovalGrantMintingError.invalid("grant time precedes the recorded prompt time")
        }
        guard nowMS < expiresAtMS else {
            throw ApprovalGrantMintingError.expired(nowMS: nowMS, expiresAtMS: expiresAtMS)
        }
        guard isNonEmpty(grantId, maxLength: 64) else {
            throw ApprovalGrantMintingError.invalid("grant_id must be 1..64 characters")
        }
        let wire: [String: JSONValue] = [
            "grant_id": .string(grantId),
            "proposal_id": .string(proposalId),
            "observation_id": .string(observationId),
            "observation_hash": .string(observationHash),
            "session_id": .string(sessionId),
            "generation": .int(generation),
            "bound_target_hash": .string(boundTargetHash),
            "bound_payload_hash": .string(boundPayloadHash),
            "scope": .string(ApprovalPresentation.scopeSingleDispatch),
            "granted_at_ms": .int(grantedAtMS),
            "expires_at_ms": .int(expiresAtMS),
            "displayed_content_fingerprint": .string(displayedContentFingerprint),
            "dispatch_id": .string(dispatchId),
            "origin_trust": .string(TrustLabel.user.rawValue),
            "origin": .string(origin)
        ]
        do {
            let data = try JSONEncoder().encode(wire)
            let grant = try JSONDecoder().decode(ApprovalGrant.self, from: data)
            try grant.validate()
            return grant
        } catch {
            throw ApprovalGrantMintingError.invalid(
                "the grant could not be encoded as an M0·1 ApprovalGrant: \(error)"
            )
        }
    }
}

/// The only two answers to an approval prompt. There is deliberately no `Bool`.
public enum ApprovalDecision: Equatable {
    case allowOnce(ApprovalGrant)
    case deny(reason: String)

    public var grant: ApprovalGrant? {
        if case .allowOnce(let grant) = self { return grant }
        return nil
    }
}

public enum ApprovalGrantMinter {
    /// Returns a grant, never a boolean, so a caller cannot accidentally treat
    /// "user clicked the primary button" as a general permission.
    public static func allowOnce(
        _ presentation: ApprovalPresentation,
        nowMS: Int,
        grantId: String
    ) throws -> ApprovalDecision {
        return .allowOnce(try presentation.mintGrant(nowMS: nowMS, grantId: grantId))
    }

    public static func deny(reason: String) -> ApprovalDecision {
        .deny(reason: reason)
    }
}
