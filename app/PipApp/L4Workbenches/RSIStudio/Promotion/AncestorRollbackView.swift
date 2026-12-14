// One-click ancestor rollback and CAS pointer version surface (M9·2).
//
// Shows the exact expected current pointer, immutable lineage history, verified
// ancestor targets and CAS conflict review banner. Rollback restores a verified
// ancestor atomically as a new monotonic pointer version through the single M5·3
// AtomicProfilePointerService; stale expected pointers fail without clobbering.

import SwiftUI

public enum RSIPromotionAction: String, CaseIterable, Sendable {
    case promote
    case rollback

    public var label: String {
        switch self {
        case .promote: return "Promote"
        case .rollback: return "Rollback"
        }
    }
}

public struct RSIPointerSnapshot: Identifiable, Equatable, Sendable {
    public let profileName: String
    public let version: Int
    public let artifactID: String
    public let artifactSHA256: String
    public let pointerSHA256: String
    public let previousVersion: Int?

    public var id: String { "\(profileName)-v\(version)-\(String(pointerSHA256.prefix(8)))" }

    public init(
        profileName: String = "production",
        version: Int = 2,
        artifactID: String = "rsi-profile-candidate-2",
        artifactSHA256: String = "2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f70819",
        pointerSHA256: String = "c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2",
        previousVersion: Int? = 1
    ) {
        self.profileName = profileName
        self.version = version
        self.artifactID = artifactID
        self.artifactSHA256 = artifactSHA256
        self.pointerSHA256 = pointerSHA256
        self.previousVersion = previousVersion
    }

    public var versionLabel: String {
        if let previous = previousVersion {
            return "v\(version) (from v\(previous))"
        }
        return "v\(version)"
    }
}

public struct RSIAncestorNodeSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let lineageNodeID: String
    public let candidateID: String
    public let tier: RSIPromotionTier
    public let pointerVersion: Int
    public let artifactSHA256: String
    public let pointerSHA256: String
    public let isActive: Bool
    public let isVerifiedAncestor: Bool

    public init(
        lineageNodeID: String,
        candidateID: String,
        tier: RSIPromotionTier,
        pointerVersion: Int,
        artifactSHA256: String,
        pointerSHA256: String,
        isActive: Bool = false,
        isVerifiedAncestor: Bool = true
    ) {
        self.id = lineageNodeID
        self.lineageNodeID = lineageNodeID
        self.candidateID = candidateID
        self.tier = tier
        self.pointerVersion = pointerVersion
        self.artifactSHA256 = artifactSHA256
        self.pointerSHA256 = pointerSHA256
        self.isActive = isActive
        self.isVerifiedAncestor = isVerifiedAncestor
    }
}

public struct RSIAncestorRollbackSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let currentPointer: RSIPointerSnapshot
    public let expectedCurrentPointer: RSIPointerSnapshot
    public let ancestors: [RSIAncestorNodeSnapshot]
    public let casConflictDetected: Bool
    public let stalePointerRejected: Bool
    public let lineageHistoryPreserved: Bool
    public let targetVersion: Int?

    public init(
        currentPointer: RSIPointerSnapshot = RSIPointerSnapshot(),
        expectedCurrentPointer: RSIPointerSnapshot = RSIPointerSnapshot(),
        ancestors: [RSIAncestorNodeSnapshot] = [
            RSIAncestorNodeSnapshot(
                lineageNodeID: "1111111111111111111111111111111111111111111111111111111111111111",
                candidateID: "baseline",
                tier: .tierA,
                pointerVersion: 1,
                artifactSHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                pointerSHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                isActive: false,
                isVerifiedAncestor: true
            )
        ],
        casConflictDetected: Bool = false,
        stalePointerRejected: Bool = false,
        lineageHistoryPreserved: Bool = true,
        targetVersion: Int? = 1
    ) {
        self.id = "\(currentPointer.profileName)-rollback"
        self.currentPointer = currentPointer
        self.expectedCurrentPointer = expectedCurrentPointer
        self.ancestors = ancestors
        self.casConflictDetected = casConflictDetected
        self.stalePointerRejected = stalePointerRejected
        self.lineageHistoryPreserved = lineageHistoryPreserved
        self.targetVersion = targetVersion
    }

    public static func sample() -> RSIAncestorRollbackSnapshot {
        RSIAncestorRollbackSnapshot()
    }

    public var casConflictMessage: String {
        casConflictDetected
            ? "CAS conflict: expected pointer \(expectedCurrentPointer.versionLabel) no longer matches active \(currentPointer.versionLabel); newer update preserved, review required."
            : "CAS ready: exact expected_current_pointer \(expectedCurrentPointer.versionLabel) matches active pointer."
    }
}

public struct AncestorRollbackView: View {
    public let snapshot: RSIAncestorRollbackSnapshot
    public let onOneClickRollback: (String) -> Void

    public init(
        snapshot: RSIAncestorRollbackSnapshot = .sample(),
        onOneClickRollback: @escaping (String) -> Void = { _ in }
    ) {
        self.snapshot = snapshot
        self.onOneClickRollback = onOneClickRollback
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                header
                casBanner
                pointerSummary
                ancestorList
                rollbackSection
            }
            .padding(4)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.rollback.root")
        .accessibilityLabel(
            Text("Ancestor rollback. CAS pointer version \(snapshot.currentPointer.version), one-click verified ancestor rollback. \(L4Isolation.badge). Isolated predict-only rollback view.")
        )
        .accessibilityHint(
            Text("Inspect pointer versions, CAS conflict review banner and immutable lineage history. One-click rollback restores a verified ancestor through the single M5.3 AtomicProfilePointerService.")
        )
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Ancestor rollback")
                .font(.system(size: 14, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
            Spacer()
            Text("lineage history preserved=\(snapshot.lineageHistoryPreserved ? "true" : "false")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var casBanner: some View {
        Label(
            snapshot.casConflictMessage,
            systemImage: snapshot.casConflictDetected ? "exclamationmark.triangle" : "arrow.triangle.2.circlepath"
        )
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(snapshot.casConflictDetected ? Color.red : Color.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.rollback.cas-banner")
        .accessibilityLabel(Text(snapshot.casConflictMessage))
    }

    private var pointerSummary: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Active pointer \(snapshot.currentPointer.versionLabel) · artifact \(snapshot.currentPointer.artifactID)")
                .font(.system(size: 11, weight: .semibold))
            Text("pointer_sha256=\(snapshot.currentPointer.pointerSHA256)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("artifact_sha256=\(snapshot.currentPointer.artifactSHA256)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("stale_expected_pointer_rejected=\(snapshot.stalePointerRejected ? "true" : "false")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.rollback.pointer")
        .accessibilityLabel(Text("Active pointer version \(snapshot.currentPointer.version) with pointer and artifact SHA-256 hashes."))
    }

    private var ancestorList: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Immutable lineage ancestors")
                .font(.system(size: 12, weight: .semibold))
            ForEach(snapshot.ancestors) { ancestor in
                HStack(alignment: .top, spacing: 6) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(ancestor.candidateID) · \(ancestor.tier.label) · v\(ancestor.pointerVersion)")
                            .font(.system(size: 10, weight: .semibold))
                        Text("lineage=\(String(ancestor.lineageNodeID.prefix(16)))… artifact=\(String(ancestor.artifactSHA256.prefix(16)))…")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text(
                        ancestor.isActive
                            ? "active"
                            : (ancestor.isVerifiedAncestor ? "verified ancestor" : "unverified")
                    )
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(ancestor.isVerifiedAncestor ? Color.accentColor : Color.red)
                    Button("Rollback to ancestor") {
                        onOneClickRollback(ancestor.lineageNodeID)
                    }
                    .disabled(
                        ancestor.isActive
                            || !ancestor.isVerifiedAncestor
                            || snapshot.casConflictDetected
                    )
                    .accessibilityIdentifier("rsi.promotion.rollback.ancestor.\(String(ancestor.lineageNodeID.prefix(12)))")
                    .accessibilityLabel(Text("One-click rollback to ancestor \(ancestor.candidateID) version \(ancestor.pointerVersion)"))
                }
                .padding(.vertical, 2)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.rollback.ancestors")
    }

    private var rollbackSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("One-click ancestor rollback")
                .font(.system(size: 12, weight: .semibold))
            Text(
                "Rollback restores a verified ancestor atomically as a new monotonic pointer version via M5·3 AtomicProfilePointerService compare-and-swap; outdated expected pointers fail cleanly without clobbering newer updates."
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.rollback.one-click")
        .accessibilityLabel(Text("One-click ancestor rollback via AtomicProfilePointerService with CAS and preserved lineage history."))
    }
}
