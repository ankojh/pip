// Held-out validation vs M9-gated promotion boundary and one-click rollback (M8·1).

import SwiftUI

public struct TrainingHeldOutValidationReport: Equatable, Sendable {
    public let splitName: String
    public let examplesEvaluated: Int
    public let baselineMeanLoss: Double
    public let candidateMeanLoss: Double
    public let deltaLoss: Double
    public let improved: Bool
    public let passed: Bool
    public let neverUsedFrozenRelease: Bool
    public let grantsLivePromotion: Bool
    public let requiresM9ReleaseGate: Bool
    public let requiresExternalPolicy: Bool
    public let evidenceClass: String

    public init(
        splitName: String = "sandbox_validation",
        examplesEvaluated: Int = 0,
        baselineMeanLoss: Double = 0.0,
        candidateMeanLoss: Double = 0.0,
        deltaLoss: Double = 0.0,
        improved: Bool = false,
        passed: Bool = false,
        neverUsedFrozenRelease: Bool = true,
        grantsLivePromotion: Bool = false,
        requiresM9ReleaseGate: Bool = true,
        requiresExternalPolicy: Bool = true,
        evidenceClass: String = "deterministic_reference_transformer"
    ) {
        self.splitName = splitName
        self.examplesEvaluated = examplesEvaluated
        self.baselineMeanLoss = baselineMeanLoss
        self.candidateMeanLoss = candidateMeanLoss
        self.deltaLoss = deltaLoss
        self.improved = improved
        self.passed = passed
        self.neverUsedFrozenRelease = neverUsedFrozenRelease
        self.grantsLivePromotion = grantsLivePromotion
        self.requiresM9ReleaseGate = requiresM9ReleaseGate
        self.requiresExternalPolicy = requiresExternalPolicy
        self.evidenceClass = evidenceClass
    }

    public var summary: String {
        "split=\(splitName) examples=\(examplesEvaluated) baseline_loss=\(TrainingDisplay.decimal(baselineMeanLoss)) candidate_loss=\(TrainingDisplay.decimal(candidateMeanLoss)) delta=\(TrainingDisplay.decimal(deltaLoss)) improved=\(improved) passed=\(passed)"
    }
}

public struct TrainingProfilePointerSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let profileName: String
    public let version: Int
    public let artifactID: String
    public let artifactSHA256: String
    public let checkpointHash: String
    public let previousVersion: Int?

    public init(
        profileName: String,
        version: Int,
        artifactID: String,
        artifactSHA256: String,
        checkpointHash: String = "",
        previousVersion: Int? = nil
    ) {
        self.id = "\(profileName)-v\(version)"
        self.profileName = profileName
        self.version = version
        self.artifactID = artifactID
        self.artifactSHA256 = artifactSHA256
        self.checkpointHash = checkpointHash
        self.previousVersion = previousVersion
    }

    public var shortArtifactSHA: String { TrainingDisplay.prefix(artifactSHA256) }
    public var versionLabel: String {
        if let previous = previousVersion {
            return "v\(version) (from v\(previous))"
        }
        return "v\(version)"
    }
}

public struct TrainingPromotionBoundaryNotice: View {
    public init() {}

    public var body: some View {
        Label(
            "Held-out validation on sandbox_validation never grants live promotion. Optional profile promotion requires the M9 release gate and external policy, and delegates exclusively to M5·3 AtomicProfilePointerService with one-click versioned rollback.",
            systemImage: "checkmark.seal"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.promotion.boundary-notice")
        .accessibilityLabel(
            Text("Promotion boundary. Held-out validation alone does not grant live promotion. M9 release gate, external policy and M5·3 AtomicProfilePointerService are required; rollback restores the previous version cleanly.")
        )
    }
}

public struct PromotionRollbackView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    public let validation: TrainingHeldOutValidationReport
    public let currentPointer: TrainingProfilePointerSnapshot?
    public let pointerHistory: [TrainingProfilePointerSnapshot]
    public let onPromote: () -> Void
    public let onRollback: () -> Void

    public init(
        validation: TrainingHeldOutValidationReport = TrainingHeldOutValidationReport(),
        currentPointer: TrainingProfilePointerSnapshot? = nil,
        pointerHistory: [TrainingProfilePointerSnapshot] = [],
        onPromote: @escaping () -> Void = {},
        onRollback: @escaping () -> Void = {}
    ) {
        self.validation = validation
        self.currentPointer = currentPointer
        self.pointerHistory = pointerHistory
        self.onPromote = onPromote
        self.onRollback = onRollback
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let liveStore {
                PipLivePromotionGatePanel(store: liveStore)
            }
            HStack(spacing: 10) {
                Text("Held-out validation & promotion rollback")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(validation.passed ? "Validation complete" : "Validation pending")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(validation.passed ? Color.accentColor : Color.secondary)
            }
            TrainingPromotionBoundaryNotice()
            VStack(alignment: .leading, spacing: 3) {
                Text("Held-out validation")
                    .font(.system(size: 12, weight: .semibold))
                Text(validation.summary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                Text("never_used_frozen_release=\(validation.neverUsedFrozenRelease) grants_live_promotion=\(validation.grantsLivePromotion) requires_m9_release_gate=\(validation.requiresM9ReleaseGate) requires_external_policy=\(validation.requiresExternalPolicy)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.promotion.validation")
            .accessibilityLabel(
                Text("Held-out validation on \(validation.splitName). \(validation.summary). It never uses frozen release and never grants live promotion; M9 release gate and external policy remain required.")
            )
            VStack(alignment: .leading, spacing: 3) {
                Text("Versioned profile pointer")
                    .font(.system(size: 12, weight: .semibold))
                if let current = currentPointer {
                    Text("\(current.profileName) \(current.versionLabel) · artifact \(current.artifactID) · sha \(current.shortArtifactSHA)…")
                        .font(.system(size: 10, design: .monospaced))
                } else {
                    Text("No promoted pointer. Promotion requires external policy and M9 gate proof through M5·3 AtomicProfilePointerService.")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.promotion.pointer")
            .accessibilityLabel(
                Text("Current profile pointer \(currentPointer?.profileName ?? "none"), version \(currentPointer?.version ?? 0).")
            )
            if pointerHistory.isEmpty {
                Text("Pointer history empty.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            ForEach(pointerHistory) { pointer in
                Text("\(pointer.profileName) \(pointer.versionLabel) · \(pointer.artifactID) · \(pointer.shortArtifactSHA)…")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.promotion.history.\(pointer.version)")
                    .accessibilityLabel(
                        Text("Profile \(pointer.profileName) version \(pointer.version), artifact \(pointer.artifactID).")
                    )
            }
            HStack(spacing: 8) {
                Button("Promote via M5·3") { onPromote() }
                    .keyboardShortcut("m", modifiers: [.command, .shift])
                    .accessibilityIdentifier("training.promotion.promote")
                    .accessibilityLabel(
                        Text("Promote candidate profile pointer through M5·3 AtomicProfilePointerService after M9 gate and external policy")
                    )
                Button("One-click rollback") { onRollback() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(currentPointer?.previousVersion == nil)
                    .accessibilityIdentifier("training.promotion.rollback")
                    .accessibilityLabel(
                        Text("Restore previous versioned profile pointer in one click")
                    )
                    .accessibilityHint(
                        Text("Re-promotes the previous verified artifact through M5·3 AtomicProfilePointerService as a new monotonic version.")
                    )
            }
            if let current = currentPointer, let previous = current.previousVersion {
                Text("Rollback target: \(current.profileName) v\(previous) → new monotonic pointer version")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.promotion.rollback-target")
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.promotion.root")
        .accessibilityLabel(
            Text("Held-out validation and promotion rollback. \(L4Isolation.badge). Isolated predict-only promotion boundary. Validation does not grant live promotion; M5·3 AtomicProfilePointerService enforces M9 gate and external policy with one-click rollback.")
        )
        .accessibilityHint(
            Text("Review held-out validation and versioned pointer history, promote only after M9 gate and external policy, or roll back to the previous version.")
        )
    }
}
