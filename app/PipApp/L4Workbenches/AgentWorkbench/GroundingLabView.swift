// Perception and grounding lab view (M5·1).
//
// Mixes channels, shows a Set-of-Mark overlay count drawn on an isolated copy,
// compares grounding backends side by side on one frozen capture, and debugs the
// exact model_px <-> capture_px <-> desktop_pt transform. It never captures a
// screen or changes a capture; all work reads frozen bytes.

import Foundation
import SwiftUI

public enum L4PerceptionChannel: String, CaseIterable, Identifiable, Codable {
    case pixels
    case zoomCrop = "zoom_crop"
    case ax
    case ocr
    case setOfMark = "set_of_mark"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .pixels: return "Pixels"
        case .zoomCrop: return "Zoom crop"
        case .ax: return "AX tree"
        case .ocr: return "OCR boxes"
        case .setOfMark: return "Set-of-Mark"
        }
    }

    public var detail: String {
        switch self {
        case .pixels: return "Mandatory baseline channel."
        case .zoomCrop: return "Native-resolution crop re-grounding (M4·1)."
        case .ax: return "Optional Accessibility elements; untrusted screen data."
        case .ocr: return "Optional OCR text boxes; untrusted screen data."
        case .setOfMark: return "Labelled target boxes drawn on an isolated copy."
        }
    }

    /// Pixels are the universal baseline and can never be switched off.
    public var isMandatory: Bool { self == .pixels }

    /// Set-of-Mark is an overlay, not a perception capture channel.
    public var isOverlay: Bool { self == .setOfMark }
}

public enum L4GrounderStatus: String, Codable, Equatable {
    case succeeded
    case failed
}

public struct L4GrounderComparisonRow: Identifiable, Equatable {
    public let id: String
    public let label: String
    public let status: L4GrounderStatus
    public let pointX: Double?
    public let pointY: Double?
    public let latencyMS: Double
    public let errorPT: Double?
    public let withinTolerance: Bool?
    public let failureDetail: String?

    public init(
        id: String,
        label: String,
        status: L4GrounderStatus,
        pointX: Double?,
        pointY: Double?,
        latencyMS: Double,
        errorPT: Double?,
        withinTolerance: Bool?,
        failureDetail: String? = nil
    ) {
        self.id = id
        self.label = label
        self.status = status
        self.pointX = pointX
        self.pointY = pointY
        self.latencyMS = latencyMS
        self.errorPT = errorPT
        self.withinTolerance = withinTolerance
        self.failureDetail = failureDetail
    }

    public var pointLabel: String {
        guard let pointX, let pointY else { return "no point" }
        return String(format: "(%.1f, %.1f) pt", pointX, pointY)
    }

    public var errorLabel: String {
        guard let errorPT else { return "not scored" }
        return String(format: "%.2f pt", errorPT)
    }
}

public struct L4RetinaCoordinateRow: Identifiable, Equatable {
    public let space: String
    public let x: Double
    public let y: Double

    public var id: String { space }
}

/// Pure view model for the grounding lab. No capture, no input, no model call.
public struct L4GroundingLabModel: Equatable {
    public static let mandatoryChannel: L4PerceptionChannel = .pixels
    public static let overlayNote =
        "Set-of-Mark is drawn on an isolated copy; the frozen capture bytes never change."
    public static let compareNote =
        "All backends receive the same frozen bytes and exact transform; latency is local only."
    public static let transformNote =
        "Exact model_px ↔ capture_px ↔ desktop_pt transform, including the half-model-pixel bound."

    public private(set) var enabledChannels: Set<L4PerceptionChannel>
    public private(set) var comparisonRows: [L4GrounderComparisonRow]
    public private(set) var coordinateRows: [L4RetinaCoordinateRow]
    public private(set) var overlayMarkCount: Int

    public init(
        enabledChannels: Set<L4PerceptionChannel> = [.pixels],
        comparisonRows: [L4GrounderComparisonRow] = [],
        coordinateRows: [L4RetinaCoordinateRow] = [],
        overlayMarkCount: Int = 0
    ) {
        var channels = enabledChannels
        channels.insert(Self.mandatoryChannel)
        self.enabledChannels = channels
        self.comparisonRows = comparisonRows
        self.coordinateRows = coordinateRows
        self.overlayMarkCount = overlayMarkCount
    }

    /// Pixels stay enabled; every other channel toggles freely.
    @discardableResult
    public mutating func toggle(_ channel: L4PerceptionChannel) -> Bool {
        guard !channel.isMandatory else { return false }
        if enabledChannels.contains(channel) {
            enabledChannels.remove(channel)
        } else {
            enabledChannels.insert(channel)
        }
        return true
    }

    public mutating func setComparisonRows(_ rows: [L4GrounderComparisonRow]) {
        comparisonRows = rows
    }

    public mutating func setRetinaDebug(
        rows: [L4RetinaCoordinateRow],
        overlayMarkCount: Int? = nil
    ) {
        coordinateRows = rows
        if let overlayMarkCount {
            self.overlayMarkCount = max(0, overlayMarkCount)
        }
    }

    public var channelSummary: String {
        L4PerceptionChannel.allCases
            .filter { enabledChannels.contains($0) }
            .map(\.title)
            .joined(separator: " + ")
    }

    public var successfulRows: [L4GrounderComparisonRow] {
        comparisonRows.filter { $0.status == .succeeded }
    }

    public var hasFailure: Bool {
        comparisonRows.contains { $0.status == .failed }
    }

    public var coordinateSpaces: [String] {
        coordinateRows.map(\.space)
    }
}

public struct L4GroundingLabView: View {
    @Environment(\.pipTheme) private var theme
    @State private var model: L4GroundingLabModel

    public init(model: L4GroundingLabModel = L4GroundingLabModel()) {
        _model = State(initialValue: model)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
                header
                channelMixer
                overlaySection
                comparisonSection
                retinaSection
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Grounding lab, frozen captures only"))
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Perception & grounding lab")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text("Active channels: \(model.channelSummary)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var channelMixer: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Channel mixer")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            ForEach(L4PerceptionChannel.allCases) { channel in
                channelRow(channel)
            }
        }
    }

    private func channelRow(_ channel: L4PerceptionChannel) -> some View {
        let enabled = model.enabledChannels.contains(channel)
        return HStack(spacing: PipSpacing.withinGroup) {
            Button {
                _ = model.toggle(channel)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: enabled ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(
                            enabled
                                ? theme.palette.accent.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                        .accessibilityHidden(true)
                    Text(channel.title)
                        .font(PipTypeRole.metadata.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    if channel.isMandatory {
                        Text("required")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
            }
            .buttonStyle(.plain)
            .disabled(channel.isMandatory)
            .accessibilityLabel(
                Text(
                    channel.isMandatory
                        ? "\(channel.title), required baseline channel"
                        : "\(channel.title), \(enabled ? "enabled" : "disabled")"
                )
            )
            Text(channel.detail)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Spacer(minLength: 0)
        }
    }

    private var overlaySection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Set-of-Mark overlay")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(spacing: PipSpacing.withinGroup) {
                PipMonoReadout(
                    "\(model.overlayMarkCount) marks",
                    accessibleLabel: "Set of Mark target count"
                )
                Text(L4GroundingLabModel.overlayNote)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer(minLength: 0)
            }
        }
    }

    private var comparisonSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Head-to-head grounding compare")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(L4GroundingLabModel.compareNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if model.comparisonRows.isEmpty {
                Text("No comparison rows yet. Frozen capture comparisons stay here.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.comparisonRows) { row in
                    HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
                        Text(row.label)
                            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        Text(row.status.rawValue)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(
                                row.status == .succeeded
                                    ? theme.palette.success.swiftUIColor
                                    : theme.palette.danger.swiftUIColor
                            )
                        PipMonoReadout(row.pointLabel, accessibleLabel: "\(row.label) point")
                        PipMonoReadout(
                            String(format: "%.1f ms", row.latencyMS),
                            accessibleLabel: "\(row.label) local latency"
                        )
                        PipMonoReadout(row.errorLabel, accessibleLabel: "\(row.label) error")
                        if let within = row.withinTolerance {
                            Text(within ? "within tolerance" : "outside tolerance")
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(
                                    within
                                        ? theme.palette.success.swiftUIColor
                                        : theme.palette.danger.swiftUIColor
                                )
                        }
                        Spacer(minLength: 0)
                    }
                    if let detail = row.failureDetail {
                        Text(detail)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
            }
        }
    }

    private var retinaSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Retina coordinate debugger")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(L4GroundingLabModel.transformNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if model.coordinateRows.isEmpty {
                Text("No coordinate probe yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.coordinateRows) { row in
                    HStack(spacing: PipSpacing.withinGroup) {
                        Text(row.space)
                            .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        PipMonoReadout(
                            String(format: "(%.2f, %.2f)", row.x, row.y),
                            accessibleLabel: "\(row.space) coordinate"
                        )
                        Spacer(minLength: 0)
                    }
                }
            }
        }
    }
}
