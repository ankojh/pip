// Native ApprovalGrant revalidation at the last possible point.
//
// The L0 card mints a grant that binds the *displayed* destination and payload to
// one dispatch id. Python revalidates it; this file revalidates it again inside the
// native process, immediately before dispatch:
//
//   proposal / observation / session / generation identity
//   exact bound target and payload hashes (recomputed here, not trusted)
//   displayed-content fingerprint attested by the minting shell
//   scope, expiry, non-screen origin, single-use dispatch id
//
// A post-grant proposal, target, payload, display or key-chord mutation therefore
// fails natively even when Python-side checks are bypassed.

import Foundation
import PipSchema

/// Native record of the exact text the L0 approval card displayed.
///
/// The fingerprint cannot be recomputed from a `DispatchIntent` (it hashes the
/// displayed destination and payload strings, which are deliberately not copied
/// into the IPC intent). The native shell therefore keeps a short-lived attestation
/// per dispatch id. A grant whose fingerprint has no attestation fails closed.
public protocol DisplayedApprovalContentProviding: AnyObject {
    func displayedFingerprint(forDispatchId dispatchId: String) -> String?
}

public final class InMemoryDisplayedApprovalRegistry: DisplayedApprovalContentProviding {
    public static let defaultCapacity = 1_024

    private let lock = NSLock()
    private let capacity: Int
    private var fingerprints: [String: String] = [:]
    private var order: [String] = []

    public init(capacity: Int = InMemoryDisplayedApprovalRegistry.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    /// Called by the native approval card when it mints a grant. The fingerprint is
    /// the same SHA-256 the grant carries.
    public func record(dispatchId: String, fingerprint: String) {
        lock.lock()
        defer { lock.unlock() }
        if fingerprints[dispatchId] == nil {
            order.append(dispatchId)
        }
        fingerprints[dispatchId] = fingerprint
        while order.count > capacity {
            let evicted = order.removeFirst()
            fingerprints.removeValue(forKey: evicted)
        }
    }

    public func displayedFingerprint(forDispatchId dispatchId: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return fingerprints[dispatchId]
    }

    public func forget(dispatchId: String) {
        lock.lock()
        defer { lock.unlock() }
        fingerprints.removeValue(forKey: dispatchId)
        order.removeAll { $0 == dispatchId }
    }
}

// MARK: - Context

public struct GrantRecheckContext: Equatable {
    public let nowMS: Int
    public let sessionId: String
    public let generation: Int
    public let intent: DispatchIntent
    public let recomputedTargetHash: String
    public let recomputedPayloadHash: String
    public let displayedFingerprint: String?

    public init(
        nowMS: Int,
        sessionId: String,
        generation: Int,
        intent: DispatchIntent,
        recomputedTargetHash: String,
        recomputedPayloadHash: String,
        displayedFingerprint: String?
    ) {
        self.nowMS = nowMS
        self.sessionId = sessionId
        self.generation = generation
        self.intent = intent
        self.recomputedTargetHash = recomputedTargetHash
        self.recomputedPayloadHash = recomputedPayloadHash
        self.displayedFingerprint = displayedFingerprint
    }
}

// MARK: - Recheck

public enum ApprovalGrantRecheck {
    public static let singleDispatchScope = "single_dispatch"
    public static let allowedOrigins: Set<String> = [
        "native_shell_confirm", "keyboard_confirm", "system_policy"
    ]

    /// Returns nil when the grant still binds the exact proposal and dispatch, or a
    /// typed rejection otherwise. Fails closed on every missing field.
    public static func failure(
        grant: ApprovalGrant,
        context: GrantRecheckContext
    ) -> ActuatorRejection? {
        do {
            try grant.validate()
        } catch {
            return .invalidIntent
        }
        let intent = context.intent
        let proposal = intent.proposal

        guard !grant.grantId.isEmpty,
              grant.proposalId == proposal.proposalId,
              grant.dispatchId == intent.dispatchId,
              grant.observationId == proposal.observationId,
              grant.observationHash == intent.observationHash,
              grant.observationHash == proposal.observationHash,
              grant.sessionId == intent.sessionId,
              grant.sessionId == context.sessionId,
              grant.generation == intent.generation,
              grant.generation == proposal.generation,
              grant.generation == context.generation else {
            return .approvalMismatch
        }
        guard isHex64(grant.observationHash),
              isHex64(grant.boundTargetHash),
              isHex64(grant.boundPayloadHash),
              isHex64(grant.displayedContentFingerprint) else {
            return .approvalMismatch
        }
        guard grant.boundTargetHash == intent.targetHash,
              grant.boundTargetHash == context.recomputedTargetHash,
              grant.boundPayloadHash == intent.payloadHash,
              grant.boundPayloadHash == context.recomputedPayloadHash else {
            return .approvalMismatch
        }
        guard grant.scope == singleDispatchScope else {
            return .approvalMismatch
        }
        guard grant.grantedAtMS <= context.nowMS, context.nowMS < grant.expiresAtMS else {
            return .expiredApproval
        }
        guard let displayed = context.displayedFingerprint,
              displayed == grant.displayedContentFingerprint else {
            return .displayedFingerprintUnattested
        }
        guard grant.originTrust != .untrustedScreen,
              grant.originTrust != .memory,
              allowedOrigins.contains(grant.origin) else {
            return .approvalMismatch
        }
        return nil
    }
}

// MARK: - Intent binding

public enum IntentBindingCheck {
    /// Rechecks the intent's own identity/hash bindings before any effect. This is
    /// independent of whether a grant is present: a mutated proposal can never be
    /// dispatched even when policy did not ask for approval.
    public static func failure(
        intent: DispatchIntent,
        runtime: ActuatorRuntimeContext,
        recomputedTargetHash: String,
        recomputedPayloadHash: String
    ) -> ActuatorRejection? {
        do {
            try intent.validate()
        } catch {
            return .invalidIntent
        }
        let proposal = intent.proposal
        guard intent.sessionId == runtime.sessionId,
              intent.generation == runtime.generation,
              proposal.generation == intent.generation,
              proposal.observationHash == intent.observationHash,
              proposal.proposalId.isEmpty == false,
              proposal.observationId.isEmpty == false else {
            return .invalidIntent
        }
        guard intent.observationAgeMS >= 0 else { return .invalidIntent }
        guard isHex64(intent.observationHash),
              isHex64(intent.targetHash),
              isHex64(intent.payloadHash),
              intent.targetHash == recomputedTargetHash,
              intent.payloadHash == recomputedPayloadHash else {
            return .approvalMismatch
        }
        return nil
    }
}
