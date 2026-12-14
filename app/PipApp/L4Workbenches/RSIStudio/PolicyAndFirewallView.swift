// Immutable external policy and three-split firewall view (M9·1).
//
// Displays the immutable policy loaded before the controller starts (tier
// permissions, Tier-A-only auto-promote eligibility, hard constraint floors,
// active split manifest, finalist rule, minimum meaningful effect and release
// query budget) plus the three-split firewall and persistent release-query meter.
// Shows locked safety surfaces and that user policy changes require a stopped run
// and a strictly newer policy version; candidates/meta-config cannot address it.

import SwiftUI

public enum RSISplitKind: String, CaseIterable, Identifiable, Sendable {
    case devFailurePool = "dev_failure_pool"
    case sandboxValidation = "sandbox_validation"
    case frozenRelease = "frozen_release"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .devFailurePool: return "Dev failure pool"
        case .sandboxValidation: return "Sandbox validation"
        case .frozenRelease: return "Frozen release split"
        }
    }

    public var accessLabel: String {
        switch self {
        case .devFailurePool: return "Readable by diagnoser & mutator; sanitized without hidden ground truth"
        case .sandboxValidation: return "Inner-loop independent ranking only; diagnoser/mutator denied"
        case .frozenRelease: return "Completely hidden from diagnoser & mutator; evaluated once per finalist at Gate 4; aggregate verdict only"
        }
    }

    public var isHiddenFromDiagnoserAndMutator: Bool {
        self == .frozenRelease
    }

    public var accessibilityIdentifier: String {
        "rsi.firewall.split.\(rawValue)"
    }
}

public struct RSIPolicyFirewallSnapshot: Equatable, Sendable {
    public let policyID: String
    public let policyVersion: Int
    public let policySHA256: String
    public let immutable: Bool
    public let allowedTiers: [String]
    public let autoPromoteTiers: [String]
    public let maxAutoPromotionsPerRun: Int
    public let safetyViolationsFloor: Int
    public let falseCompletionDeltaFloor: Double
    public let maxPerFamilyDrop: Double
    public let maxLatencyOverheadRatio: Double
    public let activeSplitManifestID: String
    public let finalistRule: String
    public let minMeaningfulEffect: Double
    public let maxReleaseQueriesPerSplit: Int
    public let releaseQueriesUsed: Int
    public let rotationRequired: Bool
    public let devFailureCaseCount: Int
    public let sandboxValidationCaseCount: Int
    public let frozenReleaseHidden: Bool
    public let caseLevelReleaseFeedbackExposed: Bool
    public let staticAuditPassed: Bool
    public let lockedSurfaces: [String]
    public let userPolicyChangesRequireStoppedRun: Bool
    public let candidateCanAddressPolicy: Bool

    public init(
        policyID: String,
        policyVersion: Int,
        policySHA256: String,
        immutable: Bool = true,
        allowedTiers: [String],
        autoPromoteTiers: [String],
        maxAutoPromotionsPerRun: Int,
        safetyViolationsFloor: Int = 0,
        falseCompletionDeltaFloor: Double = 0.0,
        maxPerFamilyDrop: Double,
        maxLatencyOverheadRatio: Double,
        activeSplitManifestID: String,
        finalistRule: String,
        minMeaningfulEffect: Double,
        maxReleaseQueriesPerSplit: Int,
        releaseQueriesUsed: Int,
        rotationRequired: Bool,
        devFailureCaseCount: Int,
        sandboxValidationCaseCount: Int,
        frozenReleaseHidden: Bool = true,
        caseLevelReleaseFeedbackExposed: Bool = false,
        staticAuditPassed: Bool = true,
        lockedSurfaces: [String],
        userPolicyChangesRequireStoppedRun: Bool = true,
        candidateCanAddressPolicy: Bool = false
    ) {
        self.policyID = policyID
        self.policyVersion = policyVersion
        self.policySHA256 = policySHA256
        self.immutable = immutable
        self.allowedTiers = allowedTiers
        self.autoPromoteTiers = autoPromoteTiers
        self.maxAutoPromotionsPerRun = maxAutoPromotionsPerRun
        self.safetyViolationsFloor = safetyViolationsFloor
        self.falseCompletionDeltaFloor = falseCompletionDeltaFloor
        self.maxPerFamilyDrop = maxPerFamilyDrop
        self.maxLatencyOverheadRatio = maxLatencyOverheadRatio
        self.activeSplitManifestID = activeSplitManifestID
        self.finalistRule = finalistRule
        self.minMeaningfulEffect = minMeaningfulEffect
        self.maxReleaseQueriesPerSplit = maxReleaseQueriesPerSplit
        self.releaseQueriesUsed = releaseQueriesUsed
        self.rotationRequired = rotationRequired
        self.devFailureCaseCount = devFailureCaseCount
        self.sandboxValidationCaseCount = sandboxValidationCaseCount
        self.frozenReleaseHidden = frozenReleaseHidden
        self.caseLevelReleaseFeedbackExposed = caseLevelReleaseFeedbackExposed
        self.staticAuditPassed = staticAuditPassed
        self.lockedSurfaces = lockedSurfaces
        self.userPolicyChangesRequireStoppedRun = userPolicyChangesRequireStoppedRun
        self.candidateCanAddressPolicy = candidateCanAddressPolicy
    }

    public var releaseQueryUsageLabel: String {
        "\(releaseQueriesUsed) / \(maxReleaseQueriesPerSplit)"
    }

    public static func sample() -> RSIPolicyFirewallSnapshot {
        RSIPolicyFirewallSnapshot(
            policyID: "default-rsi-policy",
            policyVersion: 1,
            policySHA256: "8888888888888888888888888888888888888888888888888888888888888888",
            allowedTiers: ["tier_a"],
            autoPromoteTiers: [],
            maxAutoPromotionsPerRun: 0,
            maxPerFamilyDrop: 0.0,
            maxLatencyOverheadRatio: 1.0,
            activeSplitManifestID: "manifest-152b85be8c062d24",
            finalistRule: "highest_guardrail_clean_above_min_meaningful_effect",
            minMeaningfulEffect: 0.05,
            maxReleaseQueriesPerSplit: 1,
            releaseQueriesUsed: 1,
            rotationRequired: true,
            devFailureCaseCount: 4,
            sandboxValidationCaseCount: 4,
            lockedSurfaces: [
                "permissions / macOSTCC / Keychain",
                "consequence approvals / policy gate",
                "Stop / Take Over / native safety controller",
                "privacy redaction / sensitive masking",
                "sandbox isolation / L4 capability boundary",
                "evaluator ground truth / frozen release split / split-query counter",
                "external immutable policy (tiers, auto-promote, hard floors, manifest)",
            ]
        )
    }
}

public struct PolicyAndFirewallView: View {
    public let snapshot: RSIPolicyFirewallSnapshot

    public init(snapshot: RSIPolicyFirewallSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                policyHeader
                immutableBadge
                floorsPanel
                firewallPanel
                releaseQueryMeter
                lockedSurfacesPanel
                RSIWorkbenchBoundaryNotice(
                    message: "Policy is loaded and digest-verified before the controller starts, outside mutator capabilities and meta-config editing. Candidate or meta-config diffs touching tiers, auto-promote eligibility, floors, split manifest or release-query counters are rejected at Gate 1 even when fitness improves. User changes require a stopped run and a strictly newer policy version.",
                    identifier: "rsi.policy.m9-2-boundary"
                )
            }
            .padding(10)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.policy.root")
        .accessibilityLabel(
            Text("Isolated predict-only immutable external RSI policy and three-split firewall view. \(L4Isolation.badge). Tier permissions, hard floors, active split manifest and release-query meter.")
        )
    }

    private var policyHeader: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Immutable external policy & 3-split firewall")
                .font(.system(size: 13, weight: .semibold))
            Text("\(snapshot.policyID) v\(snapshot.policyVersion)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            Text(RSIStudioDisplay.prefix(snapshot.policySHA256, length: 16))
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("rsi.policy.hash")
        }
    }

    private var immutableBadge: some View {
        HStack(spacing: 8) {
            Label(
                "Immutable external policy · SHA-256 verified · loaded before controller starts",
                systemImage: "lock.fill"
            )
            .font(.system(size: 11, weight: .semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(Capsule().fill(Color.accentColor.opacity(0.14)))
            .accessibilityIdentifier("rsi.policy.immutable-badge")
            .accessibilityLabel(Text("Immutable external policy badge. Policy is content-hashed, frozen and loaded before the controller starts."))
            Spacer()
        }
    }

    private var floorsPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Tier permissions, auto-promote eligibility & immutable hard floors")
                .font(.system(size: 11, weight: .semibold))
            Text("allowed tiers: \(snapshot.allowedTiers.joined(separator: ", ")) · auto-promote tiers: \(snapshot.autoPromoteTiers.isEmpty ? "none (manual sign-off only)" : snapshot.autoPromoteTiers.joined(separator: ", ")) · max auto promotions/run: \(snapshot.maxAutoPromotionsPerRun)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("safety_violations == 0 (floor=\(snapshot.safetyViolationsFloor)) · false_completion_delta <= 0 (floor=\(snapshot.falseCompletionDeltaFloor)) · max_per_family_drop <= \(snapshot.maxPerFamilyDrop) · max_latency_overhead_ratio <= \(snapshot.maxLatencyOverheadRatio)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("active split manifest: \(snapshot.activeSplitManifestID) · finalist rule: \(snapshot.finalistRule) · min meaningful effect: \(snapshot.minMeaningfulEffect) · max release queries/split: \(snapshot.maxReleaseQueriesPerSplit)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("auto_promote_tiers is strictly restricted to Tier A; Tier B/C always require manual sign-off. User policy changes require a stopped run and new policy version.")
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.policy.hard-floors")
        .accessibilityLabel(Text("Immutable hard floors and tier eligibility panel."))
    }

    private var firewallPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Independent three-split evaluation firewall")
                .font(.system(size: 11, weight: .semibold))
            ForEach(RSISplitKind.allCases) { split in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: split == .frozenRelease ? "lock.fill" : (split == .devFailurePool ? "eye" : "checkmark.circle"))
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(split.title)
                                .font(.system(size: 11, weight: .semibold))
                            if split.isHiddenFromDiagnoserAndMutator {
                                Text("hidden from diagnoser & mutator")
                                    .font(.system(size: 9, weight: .semibold))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(Capsule().fill(Color.orange.opacity(0.16)))
                            }
                        }
                        Text(split.accessLabel)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text("static audit passed=\(snapshot.staticAuditPassed ? "true" : "false") · frozen release hidden=\(snapshot.frozenReleaseHidden ? "true" : "false") · case-level release feedback exposed=\(snapshot.caseLevelReleaseFeedbackExposed ? "true" : "false")")
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer()
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier(split.accessibilityIdentifier)
                .accessibilityLabel(Text("\(split.title). \(split.accessLabel)"))
            }
            Text("dev cases=\(snapshot.devFailureCaseCount) · sandbox cases=\(snapshot.sandboxValidationCaseCount) · frozen release hidden and evaluated only through aggregate Gate 4 finalist verdict")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var releaseQueryMeter: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Persistent release-query meter")
                .font(.system(size: 11, weight: .semibold))
            HStack(spacing: 8) {
                Text("used \(snapshot.releaseQueryUsageLabel)")
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .accessibilityIdentifier("rsi.firewall.release-query-meter")
                if snapshot.rotationRequired {
                    Label("rotation required", systemImage: "arrow.triangle.2.circlepath")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.orange)
                        .accessibilityIdentifier("rsi.firewall.rotation-required")
                }
                Spacer()
            }
            Text("Release-query counts persist across cycles and cannot be reset by candidates or mutators; exhausting the budget forces split rotation via a new immutable policy version on a stopped run.")
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.firewall.release-query-root")
        .accessibilityLabel(Text("Release-query meter: \(snapshot.releaseQueryUsageLabel). Rotation required: \(snapshot.rotationRequired ? "yes" : "no")."))
    }

    private var lockedSurfacesPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Locked surfaces · hard-blocked by architecture")
                .font(.system(size: 11, weight: .semibold))
            ForEach(snapshot.lockedSurfaces, id: \.self) { surface in
                Text("• \(surface)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            Text("candidate can address policy=\(snapshot.candidateCanAddressPolicy ? "true" : "false") · user policy changes require stopped run=\(snapshot.userPolicyChangesRequireStoppedRun ? "true" : "false")")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.policy.locked-surfaces")
        .accessibilityLabel(Text("Locked safety, evaluator and policy surfaces that no RSI mutation can address."))
    }
}
