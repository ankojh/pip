// Speculative draft/verify protocol view (M7·3).
//
// Shows pinned draft/target identities, strict vocabulary/tokenizer
// compatibility and typed IncompatibleDraftTargetError reasons, the exact
// lossless acceptance rule min(1, p_target/p_draft) with residual resampling,
// greedy verification mode, and the full cost ledger including ALL draft AND
// target forward steps (slower/null results reported honestly).

import SwiftUI

public enum SpeculativeVerificationMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case lossless
    case greedy

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .lossless: return "Lossless acceptance"
        case .greedy: return "Greedy verification"
        }
    }

    public var detail: String {
        switch self {
        case .lossless:
            return "Accepts x with min(1, p_target(x) / p_draft(x)); on rejection samples residual normalize(max(0, p_target - p_draft))."
        case .greedy:
            return "Accepts draft tokens matching the target argmax; replaces on mismatch and reproduces target-greedy output exactly."
        }
    }
}

public struct SpeculativeDraftTargetSummary: Equatable, Sendable {
    public let draftIdentity: String
    public let targetIdentity: String
    public let draftVocabSize: Int
    public let targetVocabSize: Int
    public let tokenizerID: String
    public let compatible: Bool
    public let incompatibilityReasons: [String]

    public init(
        draftIdentity: String,
        targetIdentity: String,
        draftVocabSize: Int,
        targetVocabSize: Int,
        tokenizerID: String,
        compatible: Bool,
        incompatibilityReasons: [String]
    ) {
        self.draftIdentity = draftIdentity
        self.targetIdentity = targetIdentity
        self.draftVocabSize = draftVocabSize
        self.targetVocabSize = targetVocabSize
        self.tokenizerID = tokenizerID
        self.compatible = compatible
        self.incompatibilityReasons = incompatibilityReasons
    }
}

public struct SpeculativeCostLedger: Equatable, Sendable {
    public let draftForwardSteps: Int
    public let targetForwardSteps: Int
    public let draftTokensProcessed: Int
    public let targetTokensProcessed: Int
    public let draftTokensProposed: Int
    public let acceptedDraftTokens: Int
    public let rejectedDraftTokens: Int
    public let bonusTokens: Int
    public let speedupStatus: String
    public let speedupRatio: Double?
    public let targetOnlyForwardSteps: Int?

    public var totalForwardSteps: Int { draftForwardSteps + targetForwardSteps }
    public var totalTokensProcessed: Int { draftTokensProcessed + targetTokensProcessed }
    public var acceptanceRate: Double? {
        guard draftTokensProposed > 0 else { return nil }
        return Double(acceptedDraftTokens) / Double(draftTokensProposed)
    }

    public static let costNote =
        "Total cost includes ALL draft AND target forward steps and tokens processed; no speedup is assumed and slower/null results are reported honestly."

    public init(
        draftForwardSteps: Int,
        targetForwardSteps: Int,
        draftTokensProcessed: Int,
        targetTokensProcessed: Int,
        draftTokensProposed: Int,
        acceptedDraftTokens: Int,
        rejectedDraftTokens: Int,
        bonusTokens: Int,
        speedupStatus: String,
        speedupRatio: Double?,
        targetOnlyForwardSteps: Int?
    ) {
        self.draftForwardSteps = draftForwardSteps
        self.targetForwardSteps = targetForwardSteps
        self.draftTokensProcessed = draftTokensProcessed
        self.targetTokensProcessed = targetTokensProcessed
        self.draftTokensProposed = draftTokensProposed
        self.acceptedDraftTokens = acceptedDraftTokens
        self.rejectedDraftTokens = rejectedDraftTokens
        self.bonusTokens = bonusTokens
        self.speedupStatus = speedupStatus
        self.speedupRatio = speedupRatio
        self.targetOnlyForwardSteps = targetOnlyForwardSteps
    }
}

public struct SpeculativeDraftVerifyModel: Equatable, Sendable {
    public let summary: SpeculativeDraftTargetSummary
    public let ledger: SpeculativeCostLedger
    public let verificationMode: SpeculativeVerificationMode

    public init(
        summary: SpeculativeDraftTargetSummary = SpeculativeDraftVerifyModel.sampleSummary(),
        ledger: SpeculativeCostLedger = SpeculativeDraftVerifyModel.sampleLedger(),
        verificationMode: SpeculativeVerificationMode = .lossless
    ) {
        self.summary = summary
        self.ledger = ledger
        self.verificationMode = verificationMode
    }

    public static func sampleSummary() -> SpeculativeDraftTargetSummary {
        SpeculativeDraftTargetSummary(
            draftIdentity: "pip-draft-seed1@m5.3-v1 [reference_transformer_numpy, float64]",
            targetIdentity: "pip-target-seed0@m5.3-v1 [reference_transformer_numpy, float64]",
            draftVocabSize: 262,
            targetVocabSize: 262,
            tokenizerID: "pip-byte-tokenizer-v1",
            compatible: true,
            incompatibilityReasons: []
        )
    }

    public static func sampleLedger() -> SpeculativeCostLedger {
        SpeculativeCostLedger(
            draftForwardSteps: 9,
            targetForwardSteps: 4,
            draftTokensProcessed: 692,
            targetTokensProcessed: 315,
            draftTokensProposed: 9,
            acceptedDraftTokens: 0,
            rejectedDraftTokens: 9,
            bonusTokens: 0,
            speedupStatus: "slower",
            speedupRatio: 0.30,
            targetOnlyForwardSteps: 4
        )
    }
}

public struct SpeculativeDraftVerifyView: View {
    public let model: SpeculativeDraftVerifyModel
    @State private var selectedMode: SpeculativeVerificationMode

    public init(model: SpeculativeDraftVerifyModel = SpeculativeDraftVerifyModel()) {
        self.model = model
        _selectedMode = State(initialValue: model.verificationMode)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                identityCard
                compatibilityCard
                modePicker
                acceptanceRule
                costLedger
                slowerNullNotice
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.speculative.root")
        .accessibilityLabel(
            Text("Speculative draft and verify protocol. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Shows pinned identities, compatibility, acceptance rule and full draft plus target cost accounting.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Speculative draft / verify")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Text("not an ordinary logit processor")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var identityCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Pinned model identities")
                .font(.system(size: 12, weight: .semibold))
            Text("draft: \(model.summary.draftIdentity)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.draft-identity")
            Text("target: \(model.summary.targetIdentity)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.target-identity")
            Text("vocab sizes: draft=\(model.summary.draftVocabSize) target=\(model.summary.targetVocabSize) · tokenizer=\(model.summary.tokenizerID)")
                .font(.system(size: 10, design: .monospaced))
        }
    }

    private var compatibilityCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(model.summary.compatible ? "Strict vocabulary/tokenizer compatibility verified" : "IncompatibleDraftTargetError")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(model.summary.compatible ? Color.green : Color.red)
                .accessibilityIdentifier("decoder.speculative.compatibility")
            ForEach(model.summary.incompatibilityReasons, id: \.self) { reason in
                Text(reason)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("decoder.speculative.compatibility-reason")
            }
            if !model.summary.compatible {
                Text("IncompatibleDraftTargetError — draft and target are rejected before any proposal work.")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("decoder.speculative.compatibility-error")
            }
        }
    }

    private var modePicker: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Verification mode")
                .font(.system(size: 12, weight: .semibold))
            HStack(spacing: 8) {
                ForEach(SpeculativeVerificationMode.allCases) { mode in
                    Button {
                        selectedMode = mode
                    } label: {
                        Text(mode.title)
                            .font(.system(size: 11, weight: .medium))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(
                                Capsule().fill(
                                    selectedMode == mode
                                        ? Color.accentColor.opacity(0.16)
                                        : Color.secondary.opacity(0.08)
                                )
                            )
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("decoder.speculative.mode.\(mode.rawValue)")
                    .accessibilityAddTraits(selectedMode == mode ? [.isSelected] : [])
                }
            }
            Text(selectedMode.detail)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityIdentifier("decoder.speculative.mode-picker")
    }

    private var acceptanceRule: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Exact acceptance and residual resampling")
                .font(.system(size: 12, weight: .semibold))
            Text("accept(x) = min(1, p_target(x) / p_draft(x))")
                .font(.system(size: 11, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.acceptance-rule")
            Text("residual(x) = normalize(max(0, p_target(x) - p_draft(x)))")
                .font(.system(size: 11, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.residual-rule")
            Text("Lossless mode samples draft tokens from p_draft and verifies with the target distribution; greedy verification reproduces target-greedy tokens exactly.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var costLedger: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Cost-matched resource envelope")
                .font(.system(size: 12, weight: .semibold))
            Text("draft forward steps: \(model.ledger.draftForwardSteps) · draft tokens processed: \(model.ledger.draftTokensProcessed)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.cost-draft")
            Text("target forward steps: \(model.ledger.targetForwardSteps) · target tokens processed: \(model.ledger.targetTokensProcessed)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.cost-target")
            Text("total forward steps: \(model.ledger.totalForwardSteps) · total tokens processed: \(model.ledger.totalTokensProcessed)")
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.cost-total")
            Text("draft proposed: \(model.ledger.draftTokensProposed) · accepted: \(model.ledger.acceptedDraftTokens) · rejected: \(model.ledger.rejectedDraftTokens) · bonus: \(model.ledger.bonusTokens)")
                .font(.system(size: 10, design: .monospaced))
            Text("acceptance rate: \(model.ledger.acceptanceRate.map { String(format: "%.2f", $0) } ?? "n/a") · speedup status: \(model.ledger.speedupStatus)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.speculative.speedup-status")
            Text(SpeculativeCostLedger.costNote)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.speculative.cost-note")
        }
    }

    private var slowerNullNotice: some View {
        Label(
            "A valid protocol does not require a speedup. Slower, equal or null_unmeasured outcomes are shown verbatim; no faster-than-target claim is fabricated.",
            systemImage: "exclamationmark.triangle"
        )
        .font(.system(size: 10))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("decoder.speculative.slower-null-notice")
    }
}

struct SpeculativeDraftVerifyView_Previews: PreviewProvider {
    static var previews: some View {
        SpeculativeDraftVerifyView()
    }
}
