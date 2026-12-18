// Pip · plain-language vocabulary and quiet shared building blocks.
//
// Everyday surfaces speak in terms of the conversation ("what Pip sees",
// "actions", "think harder") instead of engine jargon. Technical names stay
// one disclosure deeper (tooltips, "Technical details" folds) so nothing is
// hidden, only moved out of the way. Pure helpers are unit-tested in
// `PipChatPlainLanguageTests`.

import PipSchema
import SwiftUI

public enum ChatPlainLanguage {
    // MARK: Actions (tools)

    /// Friendly verb phrase for a tool; unknown tools fall back to their name.
    public static func actionTitle(_ toolName: String) -> String {
        switch toolName {
        case "read_file": return "Read a file"
        case "list_directory": return "Look in a folder"
        case "search_files": return "Search files"
        case "calculate": return "Do a calculation"
        case "get_current_time": return "Check the time"
        case "write_file": return "Write a file"
        case "edit_file": return "Edit a file"
        case "run_shell": return "Run a command"
        case "http_fetch": return "Open a web page"
        default:
            let spaced = toolName.replacingOccurrences(of: "_", with: " ")
            return spaced.prefix(1).uppercased() + spaced.dropFirst()
        }
    }

    /// Past-tense label for an action Pip already took.
    public static func actionDoneTitle(_ toolName: String) -> String {
        switch toolName {
        case "read_file": return "Read"
        case "list_directory": return "Looked in"
        case "search_files": return "Searched for"
        case "calculate": return "Calculated"
        case "get_current_time": return "Checked the time"
        case "write_file": return "Wrote"
        case "edit_file": return "Edited"
        case "run_shell": return "Ran"
        case "http_fetch": return "Opened"
        default: return actionTitle(toolName)
        }
    }

    /// The single most telling argument (path, query, command, URL…), if any.
    public static func actionTarget(_ arguments: [String: JSONValue]) -> String? {
        for key in ["path", "query", "pattern", "command", "url", "expression"] {
            if case let .string(value)? = arguments[key] {
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { return trimmed }
            }
        }
        return nil
    }

    public static func actionSymbol(_ risk: ChatToolRiskLevel) -> String {
        switch risk {
        case .read: return "doc.text.magnifyingglass"
        case .write: return "pencil.line"
        case .shell: return "terminal"
        case .network: return "globe"
        }
    }

    /// What a risk tier means to someone who never heard of "risk tiers".
    public static func riskExplanation(_ risk: ChatToolRiskLevel) -> String {
        switch risk {
        case .read: return "Only looks; changes nothing"
        case .write: return "Can change files in your folder"
        case .shell: return "Can run programs on this Mac"
        case .network: return "Can reach the internet"
        }
    }

    // MARK: Permissions

    public static func permissionTitle(_ policy: ChatToolPolicy) -> String {
        switch policy {
        case .auto: return "Allowed"
        case .ask: return "Ask me first"
        case .disabled: return "Off"
        }
    }

    public static func outcomeTitle(_ status: ChatApprovalStatus, isError: Bool) -> String {
        if isError { return "Failed" }
        switch status {
        case .auto: return "Done"
        case .allowOnce: return "You allowed it"
        case .allowSession: return "Allowed for this chat"
        case .denied: return "You said no"
        case .pending: return "Waiting for you"
        }
    }

    // MARK: Thinking

    public static func thinkTitle(_ effort: ChatReasoningEffort) -> String {
        switch effort {
        case .off: return "Off"
        case .low: return "A little"
        case .medium: return "Normal"
        case .high: return "Hard"
        }
    }

    public static func thinkExplanation(_ effort: ChatReasoningEffort) -> String {
        switch effort {
        case .off: return "Answer straight away"
        case .low: return "Think briefly first"
        case .medium: return "Think it through"
        case .high: return "Take time on hard problems"
        }
    }

    public static func provenanceExplanation(_ provenance: ChatReasoningProvenance) -> String {
        switch provenance {
        case .native: return "The model shared its thinking."
        case .tagParsed: return "Pip found the model's thinking inside its reply."
        case .unavailable: return "This model doesn't show its thinking."
        }
    }

    // MARK: Where models run (provider presets)

    public static func providerExplanation(_ preset: ChatProviderPreset) -> String {
        switch preset {
        case .localOllama:
            return "Ollama is a free app that runs AI models on this Mac. Nothing leaves your computer."
        case .mlxLocal:
            return "Runs a model directly inside Pip using Apple's MLX. Nothing leaves your computer, and it's the only option that lets Labs look inside the model or train it."
        case .localLMStudio:
            return "LM Studio is a free app that runs AI models on this Mac. Nothing leaves your computer."
        case .localCustom:
            return "Any other model server running on this Mac. Enter its address below."
        case .remoteOpenAICompatible:
            return "A paid online service. Your messages and any file contents Pip reads are sent over the internet to that company."
        }
    }

    // MARK: Creativity (temperature)

    public static func creativityTitle(_ temperature: Double) -> String {
        switch temperature {
        case ..<0.35: return "Precise"
        case ..<0.95: return "Balanced"
        case ..<1.45: return "Creative"
        default: return "Wild"
        }
    }

    // MARK: Context

    public static func segmentSymbol(_ kind: ChatContextSegmentKind, role: String) -> String {
        switch kind {
        case .instructions: return "text.quote"
        case .message: return role == "user" ? "person" : "sparkles"
        case .tools: return "hammer"
        case .documents: return "books.vertical"
        }
    }

    /// "≈1.2k words-pieces" style phrasing for estimated sizes.
    public static func approxTokens(_ tokens: Int) -> String {
        "≈\(ChatContextBudget.compact(tokens))"
    }

    public static func windowSummary(_ window: ChatContextWindowInfo) -> String? {
        guard let tokens = window.effectiveTokens else { return nil }
        return "\(ChatContextBudget.compact(tokens)) tokens"
    }
}

// MARK: - Quiet shared building blocks

/// Small uppercase-free section header with an optional one-line explanation.
struct ChatSectionHeader: View {
    @Environment(\.pipTheme) private var theme
    let title: String
    var subtitle: String? = nil
    var trailing: AnyView? = nil

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            if let trailing { trailing }
        }
        .accessibilityElement(children: .combine)
    }
}

/// A soft card used across the Details panel.
struct ChatCard<Content: View>: View {
    @Environment(\.pipTheme) private var theme
    var padding: CGFloat = 12
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            content()
        }
        .padding(padding)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .fill(theme.palette.canvas.swiftUIColor)
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
    }
}

/// A fold for technical detail: closed by default, plain label.
struct ChatTechnicalFold<Content: View>: View {
    @Environment(\.pipTheme) private var theme
    let title: String
    @ViewBuilder let content: () -> Content
    @State private var isExpanded = false

    var body: some View {
        DisclosureGroup(isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 8) {
                content()
            }
            .padding(.top, 6)
        } label: {
            Text(title)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }
}

/// Context fill gauge: a thin capsule bar, accent normally, warning near full,
/// and an empty track with no fill when the window size is unknown.
struct ChatContextGauge: View {
    @Environment(\.pipTheme) private var theme
    let fraction: Double?
    var height: CGFloat = 6

    var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.palette.hairline.swiftUIColor)
                if let fraction, fraction > 0 {
                    Capsule()
                        .fill(
                            fraction >= 0.8
                                ? theme.palette.warning.swiftUIColor
                                : theme.palette.accent.swiftUIColor
                        )
                        .frame(width: max(height, proxy.size.width * fraction))
                }
            }
        }
        .frame(height: height)
        .accessibilityHidden(true)
    }
}
