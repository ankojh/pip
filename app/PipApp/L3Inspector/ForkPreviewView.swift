// Fork preview (M1·3): immutable baseline vs. predict-only variant.
//
// The preview is strictly read-only: it shows the baseline and variant proposals,
// desktop coordinates, timings, every bound hash, the exact config diff and the
// cache-invalidation evidence. It cannot dispatch anything. When the frozen input
// was pruned or is missing, it shows a typed blocked notice and offers the only
// honest remedy: switch recording depth to Inspect for future steps.

import Foundation
import PipSchema
import SwiftUI

// MARK: - Blocked replay

public struct L3BlockedReplayNotice: Equatable {
    /// Mirrors `pip_core.catalog.errors.INSPECT_RECORDING_SUGGESTION`.
    public static let inspectSuggestion =
        "Switch recording depth to Inspect for future steps so their exact model "
        + "input is retained; frames discarded by Minimal cannot be reconstructed."

    public let reason: AbsentReason
    public let detail: String
    public let suggestion: String

    public init(
        reason: AbsentReason,
        detail: String,
        suggestion: String = L3BlockedReplayNotice.inspectSuggestion
    ) {
        self.reason = reason
        self.detail = detail
        self.suggestion = suggestion
    }

    public var canSwitchToInspect: Bool { true }

    public var title: String {
        switch reason {
        case .pruned:
            return "Replay blocked · capture pruned"
        case .missingArtifact:
            return "Replay blocked · artifact missing"
        case .expired:
            return "Replay blocked · artifact expired"
        case .redactedByPolicy:
            return "Replay blocked · redacted by policy"
        default:
            return "Replay blocked"
        }
    }
}

// MARK: - Fork comparison

/// Flat presentation of `pip_core.catalog.fork.ForkComparisonResult`.
public struct L3ForkPreview: Decodable, Equatable {
    public let baselineLabel: String
    public let baselineAction: String
    public let baselineX: Double?
    public let baselineY: Double?
    public let baselineTotalMS: Double
    public let baselineProposal: String
    public let variantLabel: String
    public let variantAction: String
    public let variantX: Double?
    public let variantY: Double?
    public let variantTotalMS: Double
    public let variantProposal: String
    public let deltaX: Double?
    public let deltaY: Double?
    public let timingDeltaMS: Double
    public let observationHash: String
    public let configHash: String
    public let interventionHash: String
    public let cacheKey: String
    public let cacheKeyChanged: Bool
    public let cacheHit: Bool
    public let baselineUnchanged: Bool
    public let changedControls: [String]
    public let invalidationReasons: [String]
    public let blockedReason: String?
    public let blockedDetail: String?
    public let inspectSuggestion: String?

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case baselineLabel = "baseline_label"
        case baselineAction = "baseline_action"
        case baselineX = "baseline_x"
        case baselineY = "baseline_y"
        case baselineTotalMS = "baseline_total_ms"
        case baselineProposal = "baseline_proposal"
        case variantLabel = "variant_label"
        case variantAction = "variant_action"
        case variantX = "variant_x"
        case variantY = "variant_y"
        case variantTotalMS = "variant_total_ms"
        case variantProposal = "variant_proposal"
        case deltaX = "delta_x"
        case deltaY = "delta_y"
        case timingDeltaMS = "timing_delta_ms"
        case observationHash = "observation_hash"
        case configHash = "config_hash"
        case interventionHash = "intervention_hash"
        case cacheKey = "cache_key"
        case cacheKeyChanged = "cache_key_changed"
        case cacheHit = "cache_hit"
        case baselineUnchanged = "baseline_unchanged"
        case changedControls = "changed_controls"
        case invalidationReasons = "invalidation_reasons"
        case blockedReason = "blocked_reason"
        case blockedDetail = "blocked_detail"
        case inspectSuggestion = "inspect_suggestion"
    }

    /// A decoded blocked notice, when the engine returned one instead of a run.
    public var blockedNotice: L3BlockedReplayNotice? {
        guard let blockedReason,
              let reason = AbsentReason(rawValue: blockedReason)
        else { return nil }
        return L3BlockedReplayNotice(
            reason: reason,
            detail: blockedDetail ?? "The frozen input for this step is unavailable.",
            suggestion: inspectSuggestion ?? L3BlockedReplayNotice.inspectSuggestion
        )
    }
}

public enum L3ForkPreviewState: Equatable, Identifiable {
    case comparison(L3ForkPreview)
    case blocked(L3BlockedReplayNotice)

    public var id: String {
        switch self {
        case .comparison: return "comparison"
        case .blocked: return "blocked"
        }
    }

    public var comparison: L3ForkPreview? {
        if case .comparison(let preview) = self { return preview }
        return nil
    }

    public var blockedNotice: L3BlockedReplayNotice? {
        if case .blocked(let notice) = self { return notice }
        return nil
    }
}

// MARK: - View

public struct ForkPreviewView: View {
    public let state: L3ForkPreviewState
    public let onSwitchToInspect: () -> Void
    public let onDismiss: () -> Void

    @Environment(\.pipTheme) private var theme

    public init(
        state: L3ForkPreviewState,
        onSwitchToInspect: @escaping () -> Void,
        onDismiss: @escaping () -> Void
    ) {
        self.state = state
        self.onSwitchToInspect = onSwitchToInspect
        self.onDismiss = onDismiss
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
            header
            switch state {
            case .comparison(let preview):
                comparison(preview)
            case .blocked(let notice):
                blocked(notice)
            }
            HStack {
                Spacer()
                Button("Close") { onDismiss() }
                    .accessibilityLabel(Text("Close fork preview"))
            }
        }
        .padding(PipSpacing.betweenSections)
        .frame(minWidth: 460, minHeight: 340)
        .background(PipSurfaceBackground(cornerRadius: PipRadius.large))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.large, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Fork preview, predict only, zero desktop input"))
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
            Text("Fork Preview")
                .font(PipTypeRole.title.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text("Predict Only")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(theme.palette.accent.swiftUIColor))
            Text("Zero Desktop Input")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            Text("Fork preview. Predict only. Zero desktop input. The baseline is immutable.")
        )
    }

    private func comparison(_ preview: L3ForkPreview) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            HStack(alignment: .top, spacing: PipSpacing.betweenSections) {
                runColumn(
                    title: preview.baselineLabel,
                    action: preview.baselineAction,
                    x: preview.baselineX,
                    y: preview.baselineY,
                    totalMS: preview.baselineTotalMS,
                    proposalId: preview.baselineProposal
                )
                runColumn(
                    title: preview.variantLabel,
                    action: preview.variantAction,
                    x: preview.variantX,
                    y: preview.variantY,
                    totalMS: preview.variantTotalMS,
                    proposalId: preview.variantProposal
                )
            }
            deltas(preview)
            hashes(preview)
            if !preview.changedControls.isEmpty {
                Text("Changed controls: \(preview.changedControls.joined(separator: ", "))")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            if !preview.invalidationReasons.isEmpty {
                Text(
                    "Cache invalidated by: "
                        + preview.invalidationReasons.joined(separator: ", ")
                )
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            Text(
                preview.baselineUnchanged
                    ? "Baseline unchanged: the frozen frames, proposal and hashes are identical after the fork."
                    : "Warning: the baseline changed during the fork. Do not trust this comparison."
            )
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(
                preview.baselineUnchanged
                    ? theme.palette.muted.swiftUIColor
                    : theme.palette.danger.swiftUIColor
            )
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Baseline and variant comparison"))
    }

    private func runColumn(
        title: String,
        action: String,
        x: Double?,
        y: Double?,
        totalMS: Double,
        proposalId: String
    ) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text(title.capitalized)
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(action)
                .font(PipTypeRole.monospaced.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            if let x, let y {
                PipMonoReadout(
                    String(format: "desktop (%.1f, %.1f)", x, y),
                    accessibleLabel: "\(title) desktop coordinates"
                )
            } else {
                Text("No coordinate target")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            PipMonoReadout(
                String(format: "%.1f ms", totalMS),
                accessibleLabel: "\(title) total time"
            )
            PipMonoReadout(
                String(proposalId.prefix(18)) + "…",
                accessibleLabel: "\(title) proposal id"
            )
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.canvas.swiftUIColor.opacity(0.35))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private func deltas(_ preview: L3ForkPreview) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            if let deltaX = preview.deltaX, let deltaY = preview.deltaY {
                PipMonoReadout(
                    String(format: "Δ desktop (%.2f, %.2f)", deltaX, deltaY),
                    accessibleLabel: "Desktop coordinate delta"
                )
            } else {
                Text("Coordinate delta unavailable: one run had no target point.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            PipMonoReadout(
                String(format: "Δ timing %+.1f ms", preview.timingDeltaMS),
                accessibleLabel: "Timing delta"
            )
        }
    }

    private func hashes(_ preview: L3ForkPreview) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            PipMonoReadout(
                "observation \(String(preview.observationHash.prefix(12)))…",
                accessibleLabel: "Observation hash prefix"
            )
            PipMonoReadout(
                "config \(String(preview.configHash.prefix(12)))…",
                accessibleLabel: "Config hash prefix"
            )
            PipMonoReadout(
                "intervention \(String(preview.interventionHash.prefix(12)))…",
                accessibleLabel: "Intervention hash prefix"
            )
            PipMonoReadout(
                "cache \(String(preview.cacheKey.prefix(12)))… · "
                    + (preview.cacheKeyChanged ? "invalidated" : "unchanged")
                    + (preview.cacheHit ? " · hit" : " · miss"),
                accessibleLabel: "Prediction cache key and state"
            )
        }
    }

    private func blocked(_ notice: L3BlockedReplayNotice) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                Image(systemName: "eye.slash")
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
                    .accessibilityHidden(true)
                Text(notice.title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            Text(notice.detail)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            Text(notice.suggestion)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            Button("Switch to Inspect recording") {
                onSwitchToInspect()
            }
            .accessibilityLabel(Text("Switch recording depth to Inspect for future steps"))
            Text("Already discarded frames cannot be reconstructed.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .padding(PipSpacing.betweenControls)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.warning.swiftUIColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("\(notice.title). \(notice.detail). \(notice.suggestion)"))
    }
}
