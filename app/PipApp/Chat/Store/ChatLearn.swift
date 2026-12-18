// Pip · Learn: what happened in one reply, step by step, and experiments that
// change one thing and re-run it.
//
// `ChatTurnWalkthrough` turns a stored reply (and the message before it) into
// ordered steps that use only recorded facts: the turn's text, its measured
// token counts and timings, its reasoning provenance, its tool calls, its
// retrieved passages and its config snapshot. Missing facts are said to be
// missing, never filled in. `ChatExperimentChange` is the one thing an
// experiment changes; `PipChatStore.runExperiment` branches the chat before the
// message and re-sends it, so the original chat is never modified.

import Foundation
import PipSchema

// MARK: - Experiments

public enum ChatExperimentChange: Codable, Equatable, Hashable, Sendable {
    case creativity(Double)
    case think(ChatReasoningEffort)
    case model(String)
    case instructions(String)

    /// Short label used in experiment chat titles and buttons.
    public var shortLabel: String {
        switch self {
        case .creativity(let value):
            return "creativity \(String(format: "%.2f", value))"
        case .think(let effort):
            return "think \(ChatPlainLanguage.thinkTitle(effort).lowercased())"
        case .model(let model):
            return "model \(model)"
        case .instructions:
            return "new instructions"
        }
    }

    /// Button title for a "Try it" action.
    public var tryTitle: String {
        switch self {
        case .creativity(let value):
            return value < 0.5
                ? "Re-run more precise (\(String(format: "%.1f", value)))"
                : "Re-run more creative (\(String(format: "%.1f", value)))"
        case .think(let effort):
            return effort == .off ? "Re-run without thinking" : "Re-run thinking \(ChatPlainLanguage.thinkTitle(effort).lowercased())"
        case .model(let model):
            return "Re-run with \(model)"
        case .instructions:
            return "Re-run with these instructions"
        }
    }

    /// What to look for in the comparison.
    public var whatToNotice: String {
        switch self {
        case .creativity(let value):
            return value < 0.5
                ? "Lower creativity usually gives a plainer, more predictable answer. Re-running it again should give nearly the same text."
                : "Higher creativity usually varies the wording more and can wander. Re-running it again may give a different answer each time."
        case .think(let effort):
            return effort == .off
                ? "Without thinking the answer usually starts sooner. On hard questions it may be less careful."
                : "More thinking usually takes longer before the first word, and can help on tricky questions."
        case .model:
            return "Different models differ in knowledge, style and speed — compare tone, accuracy and time."
        case .instructions:
            return "Instructions shape tone, length and focus. Check whether the answer followed them."
        }
    }
}

public struct ChatExperiment: Codable, Equatable, Sendable {
    public let experimentThreadId: String
    public let originalThreadId: String
    public let originalReplyTurnId: String
    public let message: String
    public let change: ChatExperimentChange

    public init(
        experimentThreadId: String,
        originalThreadId: String,
        originalReplyTurnId: String,
        message: String,
        change: ChatExperimentChange
    ) {
        self.experimentThreadId = experimentThreadId
        self.originalThreadId = originalThreadId
        self.originalReplyTurnId = originalReplyTurnId
        self.message = message
        self.change = change
    }
}

/// Persists the experiment ↔ original links (ids only, no message content
/// beyond the experiment's own prompt) in UserDefaults.
public enum ChatExperimentLedger {
    public static let defaultsKey = "pip.learn.experiments.v1"

    public static func load(_ defaults: UserDefaults = .standard) -> [String: ChatExperiment] {
        guard let data = defaults.data(forKey: defaultsKey),
              let decoded = try? JSONDecoder().decode([String: ChatExperiment].self, from: data) else {
            return [:]
        }
        return decoded
    }

    public static func save(_ experiments: [String: ChatExperiment], _ defaults: UserDefaults = .standard) {
        if let data = try? JSONEncoder().encode(experiments) {
            defaults.set(data, forKey: defaultsKey)
        }
    }
}

// MARK: - Reading a turn's recorded settings

public struct ChatTurnSettings: Equatable, Sendable {
    public let model: String
    public let temperature: Double?
    public let effort: ChatReasoningEffort?

    public init(turn: ChatTurn) {
        let snapshot = turn.configSnapshot
        if case .string(let model)? = snapshot["model_id"], !model.isEmpty {
            self.model = model
        } else {
            self.model = turn.modelId
        }
        switch snapshot["temperature"] {
        case .double(let value)?: temperature = value
        case .int(let value)?: temperature = Double(value)
        default: temperature = nil
        }
        if case .string(let raw)? = snapshot["reasoning_effort"] {
            effort = ChatReasoningEffort(rawValue: raw)
        } else {
            effort = nil
        }
    }
}

// MARK: - Walkthrough

public enum ChatWalkthroughTry: Equatable, Hashable, Identifiable, Sendable {
    case experiment(ChatExperimentChange)
    case instructionsExperiment
    case modelExperiment
    case openContext
    case openActions
    case openDecoderLab
    case lookInside

    public var id: String {
        switch self {
        case .experiment(let change): return "exp:\(change.shortLabel)"
        case .instructionsExperiment: return "instructions"
        case .modelExperiment: return "model"
        case .openContext: return "context"
        case .openActions: return "actions"
        case .openDecoderLab: return "decoder"
        case .lookInside: return "inside"
        }
    }
}

public struct ChatWalkthroughStep: Equatable, Identifiable, Sendable {
    public enum Kind: String, Sendable {
        case message, packing, documents, thinking, actions, writing, done
    }

    public let kind: Kind
    public let title: String
    public let body: String
    /// One technical line for people who want the real term.
    public let technical: String
    public let tries: [ChatWalkthroughTry]
    public var id: String { kind.rawValue }

    public var symbol: String {
        switch kind {
        case .message: return "person"
        case .packing: return "shippingbox"
        case .documents: return "books.vertical"
        case .thinking: return "lightbulb"
        case .actions: return "hammer"
        case .writing: return "text.cursor"
        case .done: return "checkmark.circle"
        }
    }
}

public enum ChatTurnWalkthrough {
    public static func steps(user: ChatTurn?, reply: ChatTurn) -> [ChatWalkthroughStep] {
        let settings = ChatTurnSettings(turn: reply)
        let model = settings.model.isEmpty ? "the model" : settings.model
        var steps: [ChatWalkthroughStep] = []

        // 1 · Your message
        if let user {
            let words = user.content.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).count
            let estimate = ChatContextBudget.estimate(chars: user.content.count)
            steps.append(ChatWalkthroughStep(
                kind: .message,
                title: "You sent a message",
                body: "“\(snippet(user.content, 140))” — \(words) word\(words == 1 ? "" : "s"), about \(estimate) token\(estimate == 1 ? "" : "s").",
                technical: "Models read text as tokens: small chunks of about ¾ of a word. ≈ estimate at 4 characters per token.",
                tries: []
            ))
        }

        // 2 · Packing the request
        var packing = "Pip sent your message to \(model) together with this chat's instructions, the earlier messages and short descriptions of the actions Pip may take."
        if let prompt = reply.promptTokens {
            packing += reply.toolCalls.isEmpty
                ? " The model server counted \(prompt.formatted()) tokens of input."
                : " The model server counted \(prompt.formatted()) tokens of input, added up over several rounds because it used actions."
        } else {
            packing += " The model server didn't report how much it read."
        }
        steps.append(ChatWalkthroughStep(
            kind: .packing,
            title: "Pip packed everything the model reads",
            body: packing,
            technical: "This is the prompt / context window. The model remembers nothing between messages — everything it knows about the chat is re-sent each time.",
            tries: [.openContext, .instructionsExperiment]
        ))

        // 3 · Documents
        if !reply.ragCitations.isEmpty {
            let sources = Array(Set(reply.ragCitations.map(\.sourceBasename))).sorted().prefix(3).joined(separator: ", ")
            let count = reply.ragCitations.count
            steps.append(ChatWalkthroughStep(
                kind: .documents,
                title: "Looked things up in your documents",
                body: "\(count) passage\(count == 1 ? " was" : "s were") found and added to your message before the model saw it (from \(sources)).",
                technical: "Retrieval-augmented generation (RAG): search first, then answer with the found text in view.",
                tries: [.openContext]
            ))
        }

        // 4 · Thinking
        let thinkTries: [ChatWalkthroughTry] = [ChatReasoningEffort.high, .off]
            .filter { $0 != settings.effort }
            .map { .experiment(.think($0)) }
        if !reply.reasoningText.isEmpty {
            var body = ChatPlainLanguage.provenanceExplanation(reply.provenanceValue)
            if let thinking = reply.thinkingTokens {
                body += " It used \(thinking.formatted()) tokens of thinking."
            }
            body += " It began: “\(snippet(reply.reasoningText, 120))”"
            steps.append(ChatWalkthroughStep(
                kind: .thinking,
                title: "Thought before answering",
                body: body,
                technical: "Reasoning trace (provenance: \(reply.provenanceValue.rawValue)). Thinking is extra text the model writes for itself; it's not sent back on later messages.",
                tries: thinkTries
            ))
        } else {
            let wasOff = settings.effort == nil || settings.effort == .off
            steps.append(ChatWalkthroughStep(
                kind: .thinking,
                title: wasOff ? "Answered without thinking first" : "No thinking was shown",
                body: wasOff
                    ? "Think was off for this reply, so the model went straight to the answer."
                    : "Think was set to \(ChatPlainLanguage.thinkTitle(settings.effort ?? .off)), but this model didn't show any thinking. Some models can't, or keep it hidden.",
                technical: "reasoning_effort = \(settings.effort?.rawValue ?? "not recorded")",
                tries: thinkTries
            ))
        }

        // 5 · Actions
        if !reply.toolCalls.isEmpty {
            let lines = reply.toolCalls.prefix(4).map { call -> String in
                let target = ChatPlainLanguage.actionTarget(call.arguments).map { " \(snippet($0, 40))" } ?? ""
                return "\(ChatPlainLanguage.actionDoneTitle(call.toolName))\(target) — \(ChatPlainLanguage.outcomeTitle(call.approvalStatus, isError: call.isError).lowercased())"
            }
            let more = reply.toolCalls.count > 4 ? " (+\(reply.toolCalls.count - 4) more)" : ""
            steps.append(ChatWalkthroughStep(
                kind: .actions,
                title: "Used \(reply.toolCalls.count) action\(reply.toolCalls.count == 1 ? "" : "s")",
                body: lines.joined(separator: "; ") + more + ". After each one, the result went back to the model so it could decide what to do next.",
                technical: "Tool calls in an agent loop: model → tool → result → model, until it answers or hits the step limit.",
                tries: [.openActions]
            ))
        }

        // 6 · Writing
        var writing = "The model writes one token at a time: it scores every possible next token and picks one."
        if let temperature = settings.temperature {
            writing += " Creativity was \(String(format: "%.2f", temperature)) (\(ChatPlainLanguage.creativityTitle(temperature)))."
        }
        var timing: [String] = []
        if let ttft = reply.ttftMs { timing.append("the first words came after \(ChatTimeFormat.duration(ms: ttft))") }
        if let completion = reply.completionTokens { timing.append("\(completion.formatted()) tokens in total") }
        let speed = ChatMetricsFormatting.tokensPerSecond(completionTokens: reply.completionTokens, totalMs: reply.totalMs)
        if speed != "—" { timing.append("about \(speed) tokens a second") }
        if !timing.isEmpty {
            let sentence = timing.joined(separator: ", ")
            writing += " " + sentence.prefix(1).uppercased() + sentence.dropFirst() + "."
        }
        var writeTries: [ChatWalkthroughTry] = []
        let current = settings.temperature ?? 0.7
        if current > 0.35 { writeTries.append(.experiment(.creativity(0.2))) }
        if current < 1.15 { writeTries.append(.experiment(.creativity(1.3))) }
        writeTries.append(.openDecoderLab)
        steps.append(ChatWalkthroughStep(
            kind: .writing,
            title: "Wrote the answer, one token at a time",
            body: writing,
            technical: "Sampling: logits → temperature / top-p → pick. Creativity is the temperature.",
            tries: writeTries
        ))

        // 7 · Done
        var done = "Model: \(model)."
        if let total = reply.totalMs { done = "Finished in \(ChatTimeFormat.duration(ms: total)). " + done }
        switch reply.turnStatus {
        case .cancelled: done += " You stopped it early."
        case .error: done += " It didn't finish because of an error."
        default: break
        }
        steps.append(ChatWalkthroughStep(
            kind: .done,
            title: "Done",
            body: done,
            technical: "Everything above is stored with the reply, so this walkthrough is the record, not a guess.",
            tries: [.modelExperiment, .lookInside]
        ))
        return steps
    }

    static func snippet(_ text: String, _ limit: Int) -> String {
        let flat = text.split(whereSeparator: { $0.isNewline }).joined(separator: " ")
            .trimmingCharacters(in: .whitespaces)
        return flat.count > limit ? String(flat.prefix(limit - 1)) + "…" : flat
    }
}
