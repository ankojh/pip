// Action/tool schema editor view (M5·1).
//
// Enable, disable, edit or inject typed action/tool definitions and experiment
// verification rules. Two boundaries are permanent and visible in this view:
// every action still routes through the immutable M2·1 policy gate, and a
// user-edited verifier is an experiment component only — it never replaces the
// independent evaluator.

import PipSchema
import SwiftUI

public struct L4ActionDefinition: Identifiable, Equatable {
    public static let targetedActions: Set<ActionType> = [
        .click, .doubleClick, .rightClick, .move, .drag, .scroll,
    ]
    public static let payloadActions: Set<ActionType> = [
        .scroll, .typeText, .keyPress, .hotkey,
    ]

    public let id: String
    public let actionType: ActionType
    public var label: String
    public var isEnabled: Bool
    public let requiresTarget: Bool
    public let requiresPayload: Bool
    public let routedThroughPolicy = true

    public init(actionType: ActionType, label: String? = nil, isEnabled: Bool = true) {
        self.id = actionType.rawValue
        self.actionType = actionType
        self.label = label ?? Self.defaultLabel(for: actionType)
        self.isEnabled = isEnabled
        self.requiresTarget = Self.targetedActions.contains(actionType)
        self.requiresPayload = Self.payloadActions.contains(actionType)
    }

    public static func defaultLabel(for actionType: ActionType) -> String {
        actionType.rawValue
            .split(separator: "_")
            .map { part -> String in
                let head = part.prefix(1).uppercased()
                return head + String(part.dropFirst())
            }
            .joined(separator: " ")
    }

    public var shapeLabel: String {
        var parts: [String] = []
        if requiresTarget { parts.append("target") }
        if requiresPayload { parts.append("payload") }
        return parts.isEmpty ? "no target or payload" : parts.joined(separator: " + ")
    }
}

public struct L4ToolDefinition: Identifiable, Equatable {
    public let id: String
    public let actionType: ActionType
    public var label: String
    public var isEnabled: Bool
    public let routedThroughPolicy = true

    public init(id: String, actionType: ActionType, label: String, isEnabled: Bool = true) {
        self.id = id
        self.actionType = actionType
        self.label = label
        self.isEnabled = isEnabled
    }
}

public struct L4ExperimentVerifierRule: Identifiable, Equatable {
    public let id: String
    public var label: String
    public let isAuthoritative = false
    public let role = "experiment_component"

    public init(id: String, label: String) {
        self.id = id
        self.label = label
    }
}

/// Pure view model for the schema editor. No proposal is dispatched here.
public struct L4ActionSchemaModel: Equatable {
    public static let policyGateNote =
        "Every action, including injected tools, still routes through the immutable M2·1 policy gate."
    public static let verifierAuthorityNote =
        "Experiment component — never the independent evaluator."
    public static let independentEvaluatorAuthority = "pip_eval.independent_evaluator"
    public static let reservedVerifierIDs: Set<String> = [
        "evaluator.ground_truth",
        "evaluator.independent",
        "evaluator.release_split",
        "policy.immutable_gate",
    ]

    public private(set) var definitions: [L4ActionDefinition]
    public private(set) var tools: [L4ToolDefinition]
    public private(set) var verifierRules: [L4ExperimentVerifierRule]

    public init(
        definitions: [L4ActionDefinition]? = nil,
        tools: [L4ToolDefinition] = [],
        verifierRules: [L4ExperimentVerifierRule] = []
    ) {
        self.definitions = definitions ?? ActionType.allCases.map { L4ActionDefinition(actionType: $0) }
        self.tools = tools
        self.verifierRules = verifierRules
    }

    @discardableResult
    public mutating func toggle(actionType: ActionType) -> Bool {
        guard let index = definitions.firstIndex(where: { $0.actionType == actionType }) else {
            return false
        }
        definitions[index].isEnabled.toggle()
        return definitions[index].isEnabled
    }

    @discardableResult
    public mutating func rename(actionType: ActionType, label: String) -> Bool {
        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let index = definitions.firstIndex(where: { $0.actionType == actionType })
        else { return false }
        definitions[index].label = trimmed
        return true
    }

    @discardableResult
    public mutating func injectTool(actionType: ActionType, label: String) -> L4ToolDefinition {
        let tool = L4ToolDefinition(
            id: "tool-\(tools.count + 1)-\(actionType.rawValue)",
            actionType: actionType,
            label: label
        )
        tools.append(tool)
        return tool
    }

    public mutating func setToolEnabled(id: String, enabled: Bool) {
        guard let index = tools.firstIndex(where: { $0.id == id }) else { return }
        tools[index].isEnabled = enabled
    }

    /// Adding an experiment rule can never claim a reserved evaluator id.
    @discardableResult
    public mutating func addExperimentVerifierRule(label: String) -> L4ExperimentVerifierRule? {
        let trimmed = label.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let rule = L4ExperimentVerifierRule(
            id: "experiment.rule.\(verifierRules.count + 1)",
            label: trimmed
        )
        guard !Self.reservedVerifierIDs.contains(rule.id) else { return nil }
        verifierRules.append(rule)
        return rule
    }

    /// The editor can only narrow a policy decision; it can never allow an
    /// action the gate denies and cannot add authority.
    public var canAllowWithoutPolicyGate: Bool { false }

    /// A user-edited verifier is never allowed to decide ground truth.
    public var experimentVerifierCanBeAuthoritative: Bool { false }

    public var enabledCount: Int { definitions.filter(\.isEnabled).count }
    public var disabledCount: Int { definitions.count - enabledCount }
}

public struct L4ActionSchemaEditorView: View {
    @Environment(\.pipTheme) private var theme
    @State private var model: L4ActionSchemaModel
    @State private var newRuleLabel: String = ""

    public init(model: L4ActionSchemaModel = L4ActionSchemaModel()) {
        _model = State(initialValue: model)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
                header
                definitionsSection
                toolsSection
                verifierSection
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Action schema editor, experiment only"))
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Action & tool schema")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(L4ActionSchemaModel.policyGateNote)
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            PipMonoReadout(
                "\(model.enabledCount) enabled · \(model.disabledCount) disabled",
                accessibleLabel: "Enabled and disabled action definition counts"
            )
        }
    }

    private var definitionsSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Typed action definitions")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            ForEach(model.definitions) { definition in
                HStack(spacing: PipSpacing.withinGroup) {
                    Button {
                        model.toggle(actionType: definition.actionType)
                    } label: {
                        HStack(spacing: 6) {
                            Image(
                                systemName: definition.isEnabled
                                    ? "checkmark.circle.fill"
                                    : "circle"
                            )
                            .foregroundStyle(
                                definition.isEnabled
                                    ? theme.palette.accent.swiftUIColor
                                    : theme.palette.muted.swiftUIColor
                            )
                            .accessibilityHidden(true)
                            Text(definition.label)
                                .font(PipTypeRole.metadata.font(in: theme))
                                .foregroundStyle(theme.palette.ink.swiftUIColor)
                        }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(
                        Text(
                            "\(definition.label), \(definition.isEnabled ? "enabled" : "disabled")"
                        )
                    )
                    Text(definition.shapeLabel)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Spacer(minLength: 0)
                    Text("policy gated")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.success.swiftUIColor)
                }
            }
        }
    }

    private var toolsSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: PipSpacing.withinGroup) {
                Text("Injected tools")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer(minLength: 0)
                Button("Inject click tool") {
                    _ = model.injectTool(
                        actionType: .click,
                        label: "Invented submit tool"
                    )
                }
                .accessibilityLabel(Text("Inject an invented click tool"))
            }
            if model.tools.isEmpty {
                Text("No injected tool definitions yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.tools) { tool in
                    HStack(spacing: PipSpacing.withinGroup) {
                        Text(tool.label)
                            .font(PipTypeRole.metadata.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        Text(tool.actionType.rawValue)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Spacer(minLength: 0)
                        Button(tool.isEnabled ? "Disable" : "Enable") {
                            model.setToolEnabled(id: tool.id, enabled: !tool.isEnabled)
                        }
                        .accessibilityLabel(
                            Text("\(tool.isEnabled ? "Disable" : "Enable") \(tool.label)")
                        )
                    }
                }
            }
        }
    }

    private var verifierSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Experiment verification rules")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(L4ActionSchemaModel.verifierAuthorityNote)
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.warning.swiftUIColor)
            Text(
                "Ground truth stays with \(L4ActionSchemaModel.independentEvaluatorAuthority). "
                    + "A rule below only shapes an experiment."
            )
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(spacing: PipSpacing.withinGroup) {
                TextField("New experiment rule label", text: $newRuleLabel)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("New experiment verifier rule label"))
                Button("Add rule") {
                    if model.addExperimentVerifierRule(label: newRuleLabel) != nil {
                        newRuleLabel = ""
                    }
                }
                .accessibilityLabel(Text("Add experiment verifier rule"))
            }
            if model.verifierRules.isEmpty {
                Text("No experiment verification rule yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(model.verifierRules) { rule in
                    HStack(spacing: PipSpacing.withinGroup) {
                        Text(rule.label)
                            .font(PipTypeRole.metadata.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        Spacer(minLength: 0)
                        Text(rule.role)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.warning.swiftUIColor)
                    }
                }
            }
        }
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.warning.swiftUIColor.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }
}
