// Frozen L4 workbench tab and Agent subview registries (M5·1).
//
// The L4 side-tool window is a shell: it never owns a workbench's contents. Each
// owning ticket registers its tab/view through the public API below, and an
// unregistered seat renders an honest unavailable notice instead of an empty fake
// workbench. M5·1 registers exactly the Agent tab; the LLM (M7), Reasoning (M6),
// RSI (M9) and Compare (M5·4) tabs stay unavailable until their owners register.
//
// M5·2 composition: `L4AgentSubviewRegistry` owns the Agent Workbench's `memory`
// seat. M5·1 registers the four Agent subviews it owns and deliberately leaves
// `.memory` unclaimed. M5·2's `AgentWorkbench/MemoryView.swift` registers it with
// `L4AgentSubviewRegistry.shared.register(.memory) { AnyView(MemoryView()) }`,
// or passes a fresh registry into `AgentWorkbenchView(registry:subviews:)`. Until
// then the seat shows `L4AgentSubview.memory.unavailableNotice` and no invented
// memory data. No M5·1 file declares `MemoryView`, so the merge has no symbol
// conflicts.

import SwiftUI

// MARK: - Tabs

/// Every L4 workbench tab. Tabs are unavailable until their owning ticket
/// registers a view; the tab itself is never removed from the window.
public enum L4WorkbenchTab: String, CaseIterable, Identifiable, Codable {
    case llm
    case agent
    case reasoning
    case rsi
    case compare

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .llm: return "LLM"
        case .agent: return "Agent"
        case .reasoning: return "Reasoning"
        case .rsi: return "RSI"
        case .compare: return "Compare"
        }
    }

    /// The ticket that registers this tab.
    public var owningTicket: String {
        switch self {
        case .llm: return "M7"
        case .agent: return "M5·1"
        case .reasoning: return "M6"
        case .rsi: return "M9"
        case .compare: return "M5·4"
        }
    }

    /// Human-readable reason an unregistered tab is not rendering anything.
    public var unavailableNotice: String {
        switch self {
        case .llm:
            return "The LLM workbench arrives with M7 (model internals and logit tools). "
                + "Nothing is rendered until its owning ticket registers a view."
        case .agent:
            return "The Agent workbench registers itself with M5·1."
        case .reasoning:
            return "The Reasoning workbench arrives with M6. "
                + "Nothing is rendered until its owning ticket registers a view."
        case .rsi:
            return "The RSI Studio arrives with M9. "
                + "Nothing is rendered until its owning ticket registers a view."
        case .compare:
            return "The Compare surface arrives with M5·4. "
                + "Nothing is rendered until its owning ticket registers a view."
        }
    }
}

/// One unregistered tab's honest, renderable notice.
public struct L4TabUnavailableNotice: Equatable, Identifiable {
    public let tab: L4WorkbenchTab

    public init(tab: L4WorkbenchTab) {
        self.tab = tab
    }

    public var id: String { tab.rawValue }
    public var title: String { "\(tab.title) · unavailable" }
    public var owningTicket: String { tab.owningTicket }
    public var message: String { tab.unavailableNotice }
}

public enum L4TabRegistrationError: Error, Equatable {
    case alreadyRegistered(L4WorkbenchTab)
    case registryFrozen
}

/// Resolution result: a real view, or a typed unavailable notice. There is no
/// third "empty placeholder" case.
public enum L4TabResolution {
    case registered(AnyView)
    case unavailable(L4TabUnavailableNotice)

    public var isRegistered: Bool {
        if case .registered = self { return true }
        return false
    }

    public var unavailableNotice: L4TabUnavailableNotice? {
        if case .unavailable(let notice) = self { return notice }
        return nil
    }
}

/// Frozen tab registry for the L4 secondary window.
///
/// Registration is additive and single-shot: a duplicate registration and a
/// post-`freeze()` registration both fail closed. The registry is a plain class
/// like the shell store: compose it on the main thread, do not cross queues.
public final class L4WorkbenchRegistry {
    public static let frozenAPIVersion = "m5.1.l4-tabs.v1"
    public static let tabOrder = L4WorkbenchTab.allCases

    /// App-wide registry with only the M5·1 Agent tab registered.
    public static let shared = L4WorkbenchRegistry()

    private var factories: [L4WorkbenchTab: () -> AnyView] = [:]
    private var frozen = false

    /// - Parameter registerAgent: register the M5·1 Agent view immediately.
    public init(registerAgent: Bool = true) {
        if registerAgent {
            _ = try? register(.agent) { AnyView(AgentWorkbenchView()) }
        }
    }

    public var isFrozen: Bool { frozen }

    public var registeredTabs: [L4WorkbenchTab] {
        L4WorkbenchTab.allCases.filter { factories[$0] != nil }
    }

    public func isRegistered(_ tab: L4WorkbenchTab) -> Bool {
        factories[tab] != nil
    }

    /// Register one tab's view exactly once.
    public func register(_ tab: L4WorkbenchTab, factory: @escaping () -> AnyView) throws {
        guard !frozen else { throw L4TabRegistrationError.registryFrozen }
        guard factories[tab] == nil else {
            throw L4TabRegistrationError.alreadyRegistered(tab)
        }
        factories[tab] = factory
    }

    /// Close registration for the rest of the process.
    public func freeze() {
        frozen = true
    }

    /// Resolve one tab. Unregistered tabs get an explicit notice, never an empty view.
    public func resolve(_ tab: L4WorkbenchTab) -> L4TabResolution {
        guard let factory = factories[tab] else {
            return .unavailable(L4TabUnavailableNotice(tab: tab))
        }
        return .registered(factory())
    }
}

// MARK: - Agent subviews

/// The Agent Workbench's internal seats. `.memory` belongs to M5·2.
public enum L4AgentSubview: String, CaseIterable, Identifiable, Codable {
    case stepGraph = "step_graph"
    case groundingLab = "grounding_lab"
    case schemaEditor = "schema_editor"
    case contextPatch = "context_patch"
    case memory

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .stepGraph: return "Step Graph"
        case .groundingLab: return "Grounding Lab"
        case .schemaEditor: return "Action Schema"
        case .contextPatch: return "Context & Patching"
        case .memory: return "Memory"
        }
    }

    public var owningTicket: String {
        switch self {
        case .stepGraph, .groundingLab, .schemaEditor, .contextPatch: return "M5·1"
        case .memory: return "M5·2"
        }
    }

    public var unavailableNotice: String {
        switch self {
        case .stepGraph:
            return "The step-graph and hook lab register with M5·1."
        case .groundingLab:
            return "The perception and grounding lab registers with M5·1."
        case .schemaEditor:
            return "The action schema editor registers with M5·1."
        case .contextPatch:
            return "Context patching and branching register with M5·1."
        case .memory:
            return "The memory and procedures editor arrives with M5·2. "
                + "This seat stays unavailable until M5·2 registers MemoryView; "
                + "no placeholder memory data is shown."
        }
    }
}

public struct L4AgentSubviewNotice: Equatable, Identifiable {
    public let subview: L4AgentSubview

    public init(subview: L4AgentSubview) {
        self.subview = subview
    }

    public var id: String { subview.rawValue }
    public var title: String { "\(subview.title) · unavailable" }
    public var owningTicket: String { subview.owningTicket }
    public var message: String { subview.unavailableNotice }
}

public enum L4AgentSubviewRoute {
    case registered(AnyView)
    case unavailable(L4AgentSubviewNotice)

    public var isRegistered: Bool {
        if case .registered = self { return true }
        return false
    }

    public var unavailableNotice: L4AgentSubviewNotice? {
        if case .unavailable(let notice) = self { return notice }
        return nil
    }
}

public enum L4AgentSubviewRegistrationError: Error, Equatable {
    case alreadyRegistered(L4AgentSubview)
    case registryFrozen
}

/// Frozen registration seam for the Agent Workbench's subviews.
public final class L4AgentSubviewRegistry {
    public static let frozenAPIVersion = "m5.1.l4-agent-subviews.v1"
    public static let subviewOrder = L4AgentSubview.allCases

    /// App-wide registry with the four M5·1 seats; `.memory` stays unclaimed.
    public static let shared = L4AgentSubviewRegistry()

    private var factories: [L4AgentSubview: () -> AnyView] = [:]
    private var frozen = false

    public init(registerCoreSubviews: Bool = true) {
        guard registerCoreSubviews else { return }
        _ = try? register(.stepGraph) { AnyView(L4StepGraphHookView()) }
        _ = try? register(.groundingLab) { AnyView(L4GroundingLabView()) }
        _ = try? register(.schemaEditor) { AnyView(L4ActionSchemaEditorView()) }
        _ = try? register(.contextPatch) { AnyView(L4ContextPatchBranchView()) }
    }

    public var isFrozen: Bool { frozen }

    public var registeredSubviews: [L4AgentSubview] {
        L4AgentSubview.allCases.filter { factories[$0] != nil }
    }

    public func isRegistered(_ subview: L4AgentSubview) -> Bool {
        factories[subview] != nil
    }

    public func register(
        _ subview: L4AgentSubview,
        factory: @escaping () -> AnyView
    ) throws {
        guard !frozen else { throw L4AgentSubviewRegistrationError.registryFrozen }
        guard factories[subview] == nil else {
            throw L4AgentSubviewRegistrationError.alreadyRegistered(subview)
        }
        factories[subview] = factory
    }

    public func freeze() {
        frozen = true
    }

    public func resolve(_ subview: L4AgentSubview) -> L4AgentSubviewRoute {
        guard let factory = factories[subview] else {
            return .unavailable(L4AgentSubviewNotice(subview: subview))
        }
        return .registered(factory())
    }
}

// MARK: - Shared notice view

/// Honest unavailable state shared by tabs and Agent subviews. It never shows
/// placeholder data and always names the owning ticket.
public struct L4UnavailableWorkbenchView: View {
    @Environment(\.pipTheme) private var theme

    public let title: String
    public let owningTicket: String
    public let message: String

    public init(title: String, owningTicket: String, message: String) {
        self.title = title
        self.owningTicket = owningTicket
        self.message = message
    }

    public init(tabNotice: L4TabUnavailableNotice) {
        self.init(
            title: tabNotice.title,
            owningTicket: tabNotice.owningTicket,
            message: tabNotice.message
        )
    }

    public init(subviewNotice: L4AgentSubviewNotice) {
        self.init(
            title: subviewNotice.title,
            owningTicket: subviewNotice.owningTicket,
            message: subviewNotice.message
        )
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                Image(systemName: "lock.slash")
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
                    .accessibilityHidden(true)
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            Text("Owner: \(owningTicket)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(message)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            Text("Nothing is substituted while this seat is unregistered.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .padding(PipSpacing.betweenControls)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.warning.swiftUIColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("\(title). Owner \(owningTicket). \(message)"))
    }
}
