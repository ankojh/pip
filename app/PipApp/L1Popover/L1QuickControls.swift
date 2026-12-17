// L1 Quick Controls (PLAN §02 Minimalism budget, L1 row).
//
// Exactly five high-leverage rows, in this order: Profile, Mode, Perception,
// Reasoning Effort, Action Budget. Exactly two quiet deep links: Timeline (L2) and
// Side Tools (L4), which is unavailable until M5 and explains why without opening an
// empty workbench. Recording depth is deliberately not a sixth row: it lives on the
// L2 status control (M1·1 ticket, implementation sequence step 3).

import Foundation
import SwiftUI

// MARK: - Values

public enum PipExecutionMode: String, Codable, CaseIterable {
    case observe
    case step
    case auto

    public var displayName: String {
        switch self {
        case .observe: return "Observe"
        case .step: return "Step"
        case .auto: return "Auto"
        }
    }

    public var detail: String {
        switch self {
        case .observe: return "Read observations only; zero desktop input."
        case .step: return "One reviewed action plus verification, then pause."
        case .auto: return "Bounded autonomy inside the visible scope."
        }
    }

    /// M1 is predict-only. Step and Auto stay visible with their real milestone
    /// rather than letting an unbuilt mode masquerade as active.
    public var unavailableReason: String? {
        switch self {
        case .observe:
            return nil
        case .step:
            return "Step mode dispatches desktop input and arrives in M2; M1 is predict-only."
        case .auto:
            return "Auto mode arrives in M3; M1 is predict-only."
        }
    }
}

public enum PipPerceptionMode: String, Codable, CaseIterable {
    case pixelsOnly = "pixels_only"
    case hybrid

    public var displayName: String {
        switch self {
        case .pixelsOnly: return "Pixels only"
        case .hybrid: return "Hybrid · AX/OCR"
        }
    }

    /// Hybrid channels are M4 work; M1 keeps the control visible but disabled with a
    /// reason rather than silently ignoring it.
    public var unavailableReason: String? {
        switch self {
        case .pixelsOnly: return nil
        case .hybrid: return "Accessibility and OCR channels arrive in M4; pixels are the M1 baseline."
        }
    }
}

public enum PipReasoningEffort: String, Codable, CaseIterable {
    case off
    case low
    case medium
    case high

    public var displayName: String {
        rawValue.capitalized
    }

    /// The M1 catalog has direct/low, caller-base/medium and checkpoint-native
    /// thinking/high. "Off" is not wired to a real M1 phase, so it is shown
    /// disabled with the actual mapping instead of being silently accepted.
    public var unavailableReason: String? {
        switch self {
        case .off:
            return "Off is not wired in M1; Low is the direct typed-action baseline."
        case .low, .medium, .high:
            return nil
        }
    }
}

// MARK: - Rows and links

public enum L1QuickRow: String, Codable, CaseIterable {
    case profile
    case mode
    case perception
    case reasoningEffort = "reasoning_effort"
    case actionBudget = "action_budget"

    public var label: String {
        switch self {
        case .profile: return "Profile"
        case .mode: return "Mode"
        case .perception: return "Perception"
        case .reasoningEffort: return "Reasoning Effort"
        case .actionBudget: return "Action Budget"
        }
    }

    public var symbolName: String {
        switch self {
        case .profile: return "person.crop.circle"
        case .mode: return "figure.walk"
        case .perception: return "eye"
        case .reasoningEffort: return "brain"
        case .actionBudget: return "gauge.with.dots.needle.33percent"
        }
    }
}

public enum L1DeepLink: String, Codable, CaseIterable {
    case timelineL2 = "timeline_l2"
    case sideToolsL4 = "side_tools_l4"

    public var label: String {
        switch self {
        case .timelineL2: return "Timeline · L2"
        case .sideToolsL4: return "Side Tools · L4"
        }
    }
}

public enum L1DeepLinkOutcome: Equatable {
    case open(PipDepth)
    case unavailable(surface: String, reason: String)
}

public struct L1RowDefinition: Equatable {
    public let row: L1QuickRow
    public let label: String
    public let hint: String

    public init(row: L1QuickRow, label: String, hint: String) {
        self.row = row
        self.label = label
        self.hint = hint
    }
}

public enum L1ControlAvailability: Equatable {
    case available(summary: String)
    case disabled(reason: String)

    public var summary: String {
        switch self {
        case .available(let summary): return summary
        case .disabled(let reason): return reason
        }
    }

    public var isEnabled: Bool {
        if case .available = self { return true }
        return false
    }
}

// MARK: - Model

public struct L1QuickControlsModel: Equatable {
    /// Hard caps from PLAN §02; a test asserts both.
    public static let maximumRows = 5
    public static let maximumQuietLinks = 2
    public static let rows: [L1QuickRow] = L1QuickRow.allCases
    public static let quietLinks: [L1DeepLink] = L1DeepLink.allCases
    public static let sideToolsUnavailableReason = PipKeyboardLadder.sideToolsUnavailableReason

    /// Exactly the five rows, in order, with their plain-language labels.
    public static let definitions: [L1RowDefinition] = [
        L1RowDefinition(row: .profile, label: "Profile", hint: "Active profile and model."),
        L1RowDefinition(row: .mode, label: "Mode", hint: "Observe, Step or Auto."),
        L1RowDefinition(row: .perception, label: "Perception", hint: "Pixel baseline or hybrid channels."),
        L1RowDefinition(row: .reasoningEffort, label: "Reasoning Effort", hint: "Off, Low, Medium or High."),
        L1RowDefinition(row: .actionBudget, label: "Action Budget", hint: "Maximum actions in this run.")
    ]

    public let profileName: String
    public let modelName: String
    public let mode: PipExecutionMode
    public let perception: PipPerceptionMode
    public let reasoningEffort: PipReasoningEffort
    public let actionBudget: Int
    /// Controls that the active backend cannot honor stay visible and disabled with
    /// this exact reason.
    public let disabledReasons: [L1QuickRow: String]

    public init(
        profileName: String,
        modelName: String,
        mode: PipExecutionMode,
        perception: PipPerceptionMode,
        reasoningEffort: PipReasoningEffort,
        actionBudget: Int,
        disabledReasons: [L1QuickRow: String] = [:]
    ) {
        self.profileName = profileName
        self.modelName = modelName
        self.mode = mode
        self.perception = perception
        self.reasoningEffort = reasoningEffort
        self.actionBudget = actionBudget
        self.disabledReasons = disabledReasons
    }

    public func availability(for row: L1QuickRow) -> L1ControlAvailability {
        if let reason = disabledReasons[row] {
            return .disabled(reason: reason)
        }
        switch row {
        case .profile:
            return .available(summary: "\(profileName) · \(modelName)")
        case .mode:
            return .available(summary: mode.displayName)
        case .perception:
            return .available(summary: perception.displayName)
        case .reasoningEffort:
            return .available(summary: reasoningEffort.displayName)
        case .actionBudget:
            return .available(summary: "\(actionBudget) actions")
        }
    }

    /// Deep-link resolution. L4 never opens in M1; it returns the reason shown in the
    /// notice instead.
    public func open(_ link: L1DeepLink) -> L1DeepLinkOutcome {
        switch link {
        case .timelineL2:
            return .open(.l2)
        case .sideToolsL4:
            return .unavailable(surface: "Side Tools (L4)", reason: Self.sideToolsUnavailableReason)
        }
    }

    /// Options that must render disabled inside a row, with a reason.
    public var disabledPerceptionModes: [PipPerceptionMode: String] {
        var reasons: [PipPerceptionMode: String] = [:]
        for mode in PipPerceptionMode.allCases {
            if let reason = mode.unavailableReason {
                reasons[mode] = reason
            }
        }
        return reasons
    }
}

// MARK: - View

public struct L1QuickControlsView: View {
    @ObservedObject private var store: PipShellStore
    @Environment(\.pipTheme) private var theme

    public init(store: PipShellStore) {
        self.store = store
    }

    private var model: L1QuickControlsModel {
        store.l1Model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                header
                Divider()
                    .overlay(theme.palette.hairline.swiftUIColor)
                VStack(spacing: 0) {
                    ForEach(L1QuickControlsModel.rows, id: \.rawValue) { row in
                        rowView(row)
                        if row != L1QuickControlsModel.rows.last {
                            Divider()
                                .overlay(theme.palette.hairline.swiftUIColor)
                                .padding(.leading, 30)
                        }
                    }
                }
                Divider()
                    .overlay(theme.palette.hairline.swiftUIColor)
                links
                Text("Recording depth lives on the L2 status control.")
                    .font(.caption)
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .padding(.horizontal, PipSpacing.betweenControls)
                    .padding(.bottom, PipSpacing.withinGroup)
                    .accessibilityLabel(
                        Text("Recording depth is set on the L2 status control, not here.")
                    )
            }
        }
        .frame(minWidth: 260, idealWidth: 360, maxWidth: 360)
        .background(PipSurfaceBackground(cornerRadius: PipRadius.medium))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Quick controls"))
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            Text("Quick Controls")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Spacer()
            Text("L1")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .padding(.horizontal, PipSpacing.betweenControls)
        .padding(.vertical, PipSpacing.withinGroup)
    }

    @ViewBuilder
    private func rowView(_ row: L1QuickRow) -> some View {
        let availability = model.availability(for: row)
        let definition = L1QuickControlsModel.definitions.first { $0.row == row }
        HStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: row.symbolName)
                .font(.system(size: 13))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .frame(width: 18)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(definition?.label ?? row.label)
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(availability.summary)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(2)
            }
            Spacer(minLength: PipSpacing.withinGroup)
            rowMenu(row)
        }
        .padding(.horizontal, PipSpacing.betweenControls)
        .padding(.vertical, PipSpacing.withinGroup)
        .opacity(availability.isEnabled ? 1 : 0.55)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text(definition?.label ?? row.label))
        .accessibilityValue(Text(availability.summary))
        .accessibilityHint(Text(availability.isEnabled
            ? (definition?.hint ?? "")
            : "Unavailable: \(availability.summary)"))
    }

    @ViewBuilder
    private func rowMenu(_ row: L1QuickRow) -> some View {
        let availability = model.availability(for: row)
        Menu {
            switch row {
            case .profile:
                if store.state.availableModels.isEmpty {
                    Button("Default") {
                        store.send(.setProfile(name: "Default", model: store.state.activeModelName))
                    }
                } else {
                    ForEach(store.state.availableModels, id: \.self) { modelName in
                        Button(modelName == store.state.activeModelName ? "✓ \(modelName)" : modelName) {
                            store.send(.setProfile(name: "Local VLM", model: modelName))
                        }
                    }
                }
            case .mode:
                ForEach(PipExecutionMode.allCases, id: \.self) { mode in
                    if !store.state.availableExecutionModes.contains(mode),
                       let reason = mode.unavailableReason {
                        Button("\(mode.displayName) — \(reason)") {}
                            .disabled(true)
                    } else {
                        Button(mode == store.state.mode ? "✓ \(mode.displayName)" : mode.displayName) {
                            store.send(.setMode(mode))
                        }
                    }
                }
            case .perception:
                ForEach(PipPerceptionMode.allCases, id: \.self) { mode in
                    if let reason = mode.unavailableReason {
                        Button("\(mode.displayName) — \(reason)") {}
                            .disabled(true)
                    } else {
                        Button(mode.displayName) { store.send(.setPerception(mode)) }
                    }
                }
            case .reasoningEffort:
                ForEach(PipReasoningEffort.allCases, id: \.self) { effort in
                    if let reason = effort.unavailableReason {
                        Button("\(effort.displayName) — \(reason)") {}
                            .disabled(true)
                    } else {
                        Button(effort.displayName) { store.send(.setReasoningEffort(effort)) }
                    }
                }
            case .actionBudget:
                ForEach([5, 10, 20, 40], id: \.self) { budget in
                    Button("\(budget) actions") { store.send(.setActionBudget(budget)) }
                }
            }
        } label: {
            Image(systemName: "chevron.up.chevron.down")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(!availability.isEnabled)
        .accessibilityLabel(Text("Change \(row.label)"))
    }

    private var links: some View {
        HStack(spacing: PipSpacing.betweenControls) {
            ForEach(L1QuickControlsModel.quietLinks, id: \.rawValue) { link in
                Button(link.label) {
                    if link == .sideToolsL4, store.state.sideToolsEnabled {
                        store.onOpenSideTools?()
                        return
                    }
                    switch model.open(link) {
                    case .open(let depth):
                        store.send(.open(depth))
                    case .unavailable(_, let reason):
                        store.send(.notice(reason))
                    }
                }
                .buttonStyle(.plain)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help(link == .sideToolsL4 ? L1QuickControlsModel.sideToolsUnavailableReason : "")
                .accessibilityLabel(Text(link.label))
                .accessibilityHint(Text(link == .sideToolsL4
                    ? L1QuickControlsModel.sideToolsUnavailableReason
                    : "Opens the L2 step and run drawer."))
            }
            Spacer()
        }
        .padding(.horizontal, PipSpacing.betweenControls)
        .padding(.vertical, PipSpacing.withinGroup)
    }
}
