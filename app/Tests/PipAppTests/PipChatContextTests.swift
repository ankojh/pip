// Pip · context preview, plain-language vocabulary, live per-chat controls and
// Labs ↔ chat binding.
//
// Everything runs against `FakeChatTransport` and invented fixtures: no
// daemon, socket, model or Keychain entry is touched (synthetic evidence).

import Foundation
import PipSchema
import PipShell
import XCTest

@MainActor
private func contextThread(
    id: String = "c1",
    systemPrompt: String = "",
    effort: ChatReasoningEffort = .off,
    turnCount: Int = 2
) -> ChatThread {
    ChatThread(
        id: id,
        title: "Context chat",
        workspacePath: "/Users/dev/project",
        modelId: "gemma:12b",
        providerPreset: ChatProviderPreset.localOllama.rawValue,
        systemPrompt: systemPrompt,
        reasoningEffort: effort.rawValue,
        createdAtMs: 1_000,
        updatedAtMs: 2_000,
        turnCount: turnCount,
        toolCallCount: 0
    )
}

private func samplePreview(threadId: String = "c1", window: ChatContextWindowInfo = .init()) -> ChatContextPreview {
    ChatContextPreview(
        threadId: threadId,
        modelId: "gemma:12b",
        instructionsSource: "chat",
        segments: [
            ChatContextSegment(kind: .instructions, label: "Instructions for this chat", chars: 40, estimatedTokens: 10),
            ChatContextSegment(kind: .message, label: "You", role: "user", turnId: "u1", chars: 400, estimatedTokens: 100),
            ChatContextSegment(kind: .message, label: "Pip", role: "assistant", turnId: "a1", chars: 800, estimatedTokens: 200),
            ChatContextSegment(kind: .tools, label: "Descriptions of 8 actions", chars: 2_000, estimatedTokens: 500),
        ],
        totalEstimatedTokens: 810,
        lastMeasuredPromptTokens: 777,
        lastMeasuredTurnId: "a1",
        window: window
    )
}

@MainActor
final class PipChatContextTests: XCTestCase {
    // MARK: Wire decoding

    func testContextPreviewDecodesTheEngineWireShape() throws {
        let json = """
        {
          "thread_id": "c1",
          "model_id": "gemma:12b",
          "instructions_source": "app_default",
          "estimate_method": "chars_div_4",
          "segments": [
            {"kind": "instructions", "label": "Default instructions (all chats)", "role": "system",
             "turn_id": null, "chars": 9, "estimated_tokens": 3, "preview": "Be kind.", "detail": ""},
            {"kind": "documents", "label": "Up to 500 from “Docs”", "role": "", "turn_id": null,
             "chars": 0, "estimated_tokens": 500, "preview": "", "detail": "Before each message…"}
          ],
          "total_estimated_tokens": 503,
          "last_measured_prompt_tokens": null,
          "last_measured_turn_id": null,
          "last_measured_multi_step": false,
          "window": {"model_max_tokens": 131072, "runtime_tokens": 8192, "source": "ollama_show", "note": ""},
          "not_included": ["Earlier thinking is not sent back to the model."]
        }
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let preview = try decoder.decode(ChatContextPreview.self, from: Data(json.utf8))
        XCTAssertEqual(preview.instructionsSource, "app_default")
        XCTAssertEqual(preview.segments.map(\.kind), [.instructions, .documents])
        XCTAssertEqual(preview.segments[1].estimatedTokens, 500)
        XCTAssertEqual(preview.window.effectiveTokens, 8192)
        XCTAssertNil(preview.lastMeasuredPromptTokens)
        XCTAssertEqual(preview.notIncluded.count, 1)
    }

    // MARK: Budget presentation

    func testBudgetAddsTheDraftAndOnlyShowsAFillWhenTheWindowIsKnown() {
        let unknown = ChatContextBudget(preview: samplePreview(), draft: "  hello world!  ")
        XCTAssertEqual(unknown.draftTokens, 3)  // 12 chars → ⌈12/4⌉
        XCTAssertEqual(unknown.estimatedTokens, 813)
        XCTAssertNil(unknown.fraction)
        XCTAssertEqual(unknown.shortLabel, "≈813")

        let known = ChatContextBudget(
            preview: samplePreview(window: ChatContextWindowInfo(modelMaxTokens: 1_000)),
            draft: ""
        )
        XCTAssertEqual(known.fraction ?? 0, 0.81, accuracy: 0.0001)
        XCTAssertTrue(known.isNearlyFull)
        XCTAssertEqual(known.shortLabel, "81%")

        XCTAssertEqual(ChatContextBudget(preview: nil, draft: "").estimatedTokens, 0)
        XCTAssertEqual(ChatContextBudget.compact(950), "950")
        XCTAssertEqual(ChatContextBudget.compact(1_250), "1.2k")
        XCTAssertEqual(ChatContextBudget.compact(131_072), "131k")
    }

    func testCompositionGroupsSegmentsInAStableOrder() {
        let slices = ChatContextComposition.slices(preview: samplePreview(), draftTokens: 4)
        XCTAssertEqual(slices.map(\.kind), [.instructions, .messages, .tools, .draft])
        XCTAssertEqual(slices.first(where: { $0.kind == .messages })?.tokens, 300)
        XCTAssertTrue(ChatContextComposition.slices(preview: nil, draftTokens: 0).isEmpty)

        let budget = ChatContextBudget(
            preview: samplePreview(window: ChatContextWindowInfo(modelMaxTokens: 8_192, runtimeTokens: 4_096)),
            draft: ""
        )
        XCTAssertEqual(ChatContextComposition.headline(budget), "≈810 of 4.1k tokens")
    }

    // MARK: Plain language

    func testPlainLanguageNamesForActionsPermissionsAndThinking() {
        XCTAssertEqual(ChatPlainLanguage.actionTitle("read_file"), "Read a file")
        XCTAssertEqual(ChatPlainLanguage.actionTitle("run_shell"), "Run a command")
        XCTAssertEqual(ChatPlainLanguage.actionTitle("custom_tool"), "Custom tool")
        XCTAssertEqual(ChatPlainLanguage.actionDoneTitle("edit_file"), "Edited")
        XCTAssertEqual(ChatPlainLanguage.actionTarget(["path": .string("notes.md"), "content": .string("x")]), "notes.md")
        XCTAssertEqual(ChatPlainLanguage.actionTarget(["command": .string("  ls -la ")]), "ls -la")
        XCTAssertNil(ChatPlainLanguage.actionTarget(["path": .string("  ")]))
        XCTAssertEqual(ChatToolPolicy.allCases.map(ChatPlainLanguage.permissionTitle), ["Allowed", "Ask me first", "Off"])
        XCTAssertEqual(ChatPlainLanguage.outcomeTitle(.denied, isError: false), "You said no")
        XCTAssertEqual(ChatPlainLanguage.outcomeTitle(.auto, isError: true), "Failed")
        XCTAssertEqual(ChatReasoningEffort.allCases.map(ChatPlainLanguage.thinkTitle), ["Off", "A little", "Normal", "Hard"])
        XCTAssertEqual(ChatPlainLanguage.creativityTitle(0.2), "Precise")
        XCTAssertEqual(ChatPlainLanguage.creativityTitle(0.7), "Balanced")
        XCTAssertEqual(ChatPlainLanguage.creativityTitle(1.2), "Creative")
        XCTAssertEqual(ChatPlainLanguage.creativityTitle(1.8), "Wild")
        XCTAssertEqual(L4WorkbenchTab.llm.friendlyTitle, "Model")
        XCTAssertTrue(L4WorkbenchTab.allCases.allSatisfy { !$0.friendlySummary.isEmpty })
    }

    func testComposerGrowsWithItsTextWithinBounds() {
        XCTAssertEqual(ChatComposerSizing.editorHeight(for: "", compact: false), 34)
        XCTAssertEqual(ChatComposerSizing.editorHeight(for: "a\nb\nc", compact: false), 66)
        XCTAssertEqual(ChatComposerSizing.editorHeight(for: String(repeating: "x\n", count: 40), compact: false), 156)
        XCTAssertEqual(ChatComposerSizing.editorHeight(for: String(repeating: "x", count: 100), compact: true), 66)
    }

    func testInstructionsAutosaveDirtyRules() {
        XCTAssertFalse(ChatInstructionsAutosave.isDirty(draft: "Be brief. ", stored: "Be brief."))
        XCTAssertTrue(ChatInstructionsAutosave.isDirty(draft: "Be brief!", stored: "Be brief."))
        XCTAssertEqual(ChatInstructionsAutosave.label(.failed), "Couldn't save")
    }

    func testSettingsDraftKeepsPendingEditsButAdoptsLiveFields() {
        let previous = ChatRuntimeConfig(defaultModel: "a", temperature: 0.7)
        var edited = previous
        edited.baseUrl = "http://127.0.0.1:1234/v1"
        var incoming = previous
        incoming.temperature = 1.3
        incoming.maxSteps = 4

        let kept = ChatSettingsDraftMerge.merge(draft: edited, previous: previous, incoming: incoming)
        XCTAssertEqual(kept.baseUrl, "http://127.0.0.1:1234/v1")
        XCTAssertEqual(kept.temperature, 1.3)
        XCTAssertEqual(kept.maxSteps, 4)

        let followed = ChatSettingsDraftMerge.merge(draft: previous, previous: previous, incoming: incoming)
        XCTAssertEqual(followed, incoming)
    }

    // MARK: Store: context + live per-chat controls

    private func makeStore(_ thread: ChatThread, turns: [ChatTurn] = []) -> (PipChatStore, FakeChatTransport) {
        let fake = FakeChatTransport()
        fake.threads = [thread]
        fake.details[thread.id] = ChatThreadDetail(thread: thread, turns: turns)
        fake.contextPreviews[thread.id] = samplePreview(threadId: thread.id)
        return (PipChatStore(transport: fake, secrets: FakeChatSecrets()), fake)
    }

    func testSelectingAChatLoadsItsContextAndRemembersItsThinkLevel() async {
        let (store, fake) = makeStore(contextThread(effort: .high))
        store.reasoningEffort = .off
        await store.selectThread("c1")
        XCTAssertEqual(fake.contextRequests, ["c1"])
        XCTAssertEqual(store.contextPreview?.totalEstimatedTokens, 810)
        XCTAssertEqual(store.reasoningEffort, .high)
        XCTAssertEqual(store.inspectorTab, .context)

        store.composerDraft = "12345678"
        XCTAssertEqual(store.contextBudget.estimatedTokens, 812)
    }

    func testContextFailureClearsInsteadOfShowingStaleNumbers() async {
        let (store, fake) = makeStore(contextThread())
        await store.selectThread("c1")
        XCTAssertNotNil(store.contextPreview)
        fake.contextPreviews = [:]
        await store.refreshContext()
        XCTAssertNil(store.contextPreview)
        XCTAssertEqual(store.contextBudget.estimatedTokens, 0)
    }

    func testInstructionsForThisChatPatchTheThreadAndRefreshContext() async {
        let (store, fake) = makeStore(contextThread())
        await store.selectThread("c1")
        let saved = await store.updateSelectedThreadInstructions("Explain simply.")
        XCTAssertTrue(saved)
        XCTAssertEqual(fake.patches.last?.request.systemPrompt, "Explain simply.")
        XCTAssertEqual(store.selectedThread?.thread.systemPrompt, "Explain simply.")
        XCTAssertEqual(fake.contextRequests.count, 2)

        // Unchanged text is a no-op (no extra PATCH).
        let patchCount = fake.patches.count
        _ = await store.updateSelectedThreadInstructions("Explain simply.")
        XCTAssertEqual(fake.patches.count, patchCount)
    }

    func testThinkLevelIsSavedOnTheSelectedChat() async {
        let (store, fake) = makeStore(contextThread())
        await store.selectThread("c1")
        await store.setReasoningEffort(.medium)
        XCTAssertEqual(store.reasoningEffort, .medium)
        XCTAssertEqual(fake.patches.last?.request.reasoningEffort, .medium)
        XCTAssertEqual(store.selectedThread?.thread.reasoningEffort, "medium")
    }

    func testLiveGenerationEditsSaveImmediatelyAndRejectInvalidValues() async {
        let (store, fake) = makeStore(contextThread())
        await store.bootstrap()
        let ok = await store.updateGeneration { $0.temperature = 1.25 }
        XCTAssertTrue(ok)
        XCTAssertEqual(fake.savedConfigs.last?.temperature, 1.25)
        XCTAssertEqual(store.runtimeConfig?.temperature, 1.25)

        let saves = fake.savedConfigs.count
        let rejected = await store.updateGeneration { $0.temperature = 5 }
        XCTAssertFalse(rejected)
        XCTAssertEqual(fake.savedConfigs.count, saves)
    }

    // MARK: Labs follow the chat

    func testOpeningLabsSeedsInternalsAndTrainingFromTheSelectedChat() async {
        let turns = [
            ChatTurn(id: "u1", threadId: "c1", sequence: 0, role: "user", content: "What is a cat?"),
            ChatTurn(id: "a1", threadId: "c1", sequence: 1, role: "assistant", content: "A small feline."),
        ]
        let (store, _) = makeStore(contextThread(systemPrompt: "Be brief."), turns: turns)
        await store.selectThread("c1")
        store.openLabs(.llm)

        XCTAssertEqual(store.internalsStore.lastInspect?.turnId, "a1")
        XCTAssertEqual(store.internalsStore.prompt, "What is a cat?")
        XCTAssertEqual(store.internalsStore.systemPrompt, "Be brief.")
        XCTAssertEqual(store.trainingStore.selectedThreadIds, ["c1"])
        XCTAssertEqual(store.labsFollowedTurnId, "a1")
    }

    func testLabsDoNotOverrideADeliberatelyInspectedReply() async {
        let turns = [
            ChatTurn(id: "u1", threadId: "c1", sequence: 0, role: "user", content: "First?"),
            ChatTurn(id: "a1", threadId: "c1", sequence: 1, role: "assistant", content: "One."),
            ChatTurn(id: "u2", threadId: "c1", sequence: 2, role: "user", content: "Second?"),
            ChatTurn(id: "a2", threadId: "c1", sequence: 3, role: "assistant", content: "Two."),
        ]
        let (store, _) = makeStore(contextThread(turnCount: 4), turns: turns)
        await store.selectThread("c1")
        store.inspectInInternals(turnId: "a1", runProbes: false)
        XCTAssertEqual(store.internalsStore.lastInspect?.turnId, "a1")

        store.bindLabsToSelectedChat()
        XCTAssertEqual(store.internalsStore.lastInspect?.turnId, "a1")
        XCTAssertEqual(store.internalsStore.prompt, "First?")
    }
}

// MARK: - Lab guide coverage

final class PipLabGuideTests: XCTestCase {
    private func assertCovered(_ lab: String, _ sections: [String], file: StaticString = #filePath, line: UInt = #line) {
        for section in sections {
            guard let entry = PipLabGuide.entry(lab, section) else {
                XCTFail("No plain-language guide for \(lab).\(section)", file: file, line: line)
                continue
            }
            XCTAssertFalse(entry.plainTitle.isEmpty, file: file, line: line)
            XCTAssertFalse(entry.whatItDoes.isEmpty, file: file, line: line)
            XCTAssertFalse(entry.useItWhen.isEmpty, file: file, line: line)
            for term in entry.terms {
                XCTAssertFalse(term.meaning.isEmpty, "\(lab).\(section): \(term.term)", file: file, line: line)
            }
        }
    }

    func testEverySectionOfEveryLabHasAGuide() {
        assertCovered("llm", ["internals", "dpo", "grpo"])
        assertCovered("weights", WeightsSection.allCases.map(\.rawValue))
        assertCovered("decoder", DecoderLabSection.allCases.map(\.rawValue))
        assertCovered("netext", NetworkExtensionsSection.allCases.map(\.rawValue))
        assertCovered("training", TrainingLabSection.allCases.map(\.rawValue))
        assertCovered("reasoning", ReasoningSection.allCases.map(\.rawValue))
        assertCovered("agent", L4AgentSubview.allCases.map(\.rawValue))
        assertCovered("compare", CompareSection.allCases.map(\.rawValue))
        assertCovered("rsi_studio", RSIStudioSection.allCases.map(\.rawValue))
        assertCovered("rsi_promotion", RSIPromotionSection.allCases.map(\.rawValue))
    }

    func testGuideIdsAreUniqueAndSampleBadgesAreLimitedToVerifiedSections() {
        XCTAssertEqual(PipLabGuide.byID.count, PipLabGuide.entries.count)
        let sampled = Set(PipLabGuide.entries.filter(\.usesSampleData).map(\.id))
        XCTAssertEqual(sampled, ["rsi_studio.pipeline", "rsi_studio.gates", "rsi_studio.lineage", "rsi_studio.policy"])
    }

    func testEveryProviderHasAPlainExplanation() {
        for preset in ChatProviderPreset.allCases {
            XCTAssertFalse(ChatPlainLanguage.providerExplanation(preset).isEmpty)
        }
    }
}

// MARK: - Learn: walkthrough and experiments

@MainActor
final class PipChatLearnTests: XCTestCase {
    private func reply(
        reasoning: String = "",
        effort: String = "off",
        temperature: Double = 0.7,
        tools: [ChatToolCallRecord] = [],
        citations: [RagCitation] = []
    ) -> ChatTurn {
        ChatTurn(
            id: "a1", threadId: "t1", sequence: 1, role: "assistant",
            content: "Lisbon has trams.",
            reasoningText: reasoning,
            reasoningProvenance: reasoning.isEmpty ? "unavailable" : "native",
            thinkingTokens: reasoning.isEmpty ? nil : 12,
            promptTokens: 300, completionTokens: 40, ttftMs: 250, totalMs: 2_000,
            modelId: "qwen3:8b",
            configSnapshot: [
                "model_id": .string("qwen3:8b"),
                "temperature": .double(temperature),
                "reasoning_effort": .string(effort),
            ],
            toolCalls: tools,
            ragCitations: citations
        )
    }

    private let user = ChatTurn(id: "u1", threadId: "t1", sequence: 0, role: "user", content: "Tell me about Lisbon")

    func testWalkthroughUsesOnlyRecordedFacts() {
        let steps = ChatTurnWalkthrough.steps(user: user, reply: reply())
        XCTAssertEqual(steps.map(\.kind), [.message, .packing, .thinking, .writing, .done])
        XCTAssertTrue(steps[0].body.contains("4 words"))
        XCTAssertTrue(steps[1].body.contains("300 tokens of input"))
        XCTAssertEqual(steps[2].title, "Answered without thinking first")
        XCTAssertTrue(steps[3].body.contains("Creativity was 0.70 (Balanced)"))
        XCTAssertTrue(steps[3].body.contains("40 tokens in total"))
        XCTAssertTrue(steps[4].body.hasPrefix("Finished in"))
        // Think experiments never offer the setting that was already used.
        XCTAssertEqual(steps[2].tries, [.experiment(.think(.high))])
        XCTAssertTrue(steps[3].tries.contains(.experiment(.creativity(0.2))))
        XCTAssertTrue(steps[3].tries.contains(.experiment(.creativity(1.3))))
    }

    func testWalkthroughAddsThinkingActionsAndDocumentsWhenPresent() {
        let call = ChatToolCallRecord(callId: "c1", toolName: "read_file", arguments: ["path": .string("trips.md")], durationMs: 9)
        let steps = ChatTurnWalkthrough.steps(
            user: user,
            reply: reply(reasoning: "They want highlights.", effort: "high", tools: [call])
        )
        XCTAssertEqual(steps.map(\.kind), [.message, .packing, .thinking, .actions, .writing, .done])
        XCTAssertEqual(steps[2].title, "Thought before answering")
        XCTAssertTrue(steps[2].body.contains("12 tokens of thinking"))
        XCTAssertEqual(steps[2].tries, [.experiment(.think(.off))])
        XCTAssertTrue(steps[1].body.contains("added up over several rounds"))
        XCTAssertTrue(steps[3].body.hasPrefix("Read trips.md — done"))
    }

    func testMissingMeasurementsAreSaidToBeMissing() {
        let bare = ChatTurn(id: "a1", threadId: "t1", sequence: 1, role: "assistant", content: "Hi")
        let steps = ChatTurnWalkthrough.steps(user: nil, reply: bare)
        XCTAssertTrue(steps.first { $0.kind == .packing }?.body.contains("didn't report") ?? false)
        XCTAssertFalse(steps.first { $0.kind == .writing }?.body.contains("Creativity was") ?? true)
    }

    func testComparisonRowsShowTheChangedSettingFirst() {
        let rows = ChatExperimentComparison.rows(
            original: reply(temperature: 0.7),
            experiment: reply(temperature: 1.3),
            change: .creativity(1.3)
        )
        XCTAssertEqual(rows.first, .init(label: "Creativity", before: "0.70", after: "1.30"))
        XCTAssertEqual(rows.map(\.label).last, "Answer tokens")
    }

    func testRunExperimentBranchesBeforeTheMessageAndResendsWithOneChange() async {
        let thread = ChatThread(
            id: "t1", title: "Lisbon", workspacePath: "/tmp", modelId: "qwen3:8b",
            createdAtMs: 1, updatedAtMs: 1, turnCount: 2, toolCallCount: 0
        )
        let fake = FakeChatTransport()
        fake.threads = [thread]
        fake.details["t1"] = ChatThreadDetail(thread: thread, turns: [user, reply()])
        var sent: [ChatSendMessageRequest] = []
        fake.streamHandler = { request in
            sent.append(request)
            return AsyncThrowingStream { $0.finish() }
        }
        let store = PipChatStore(transport: fake, secrets: FakeChatSecrets())
        await store.bootstrap()
        await store.selectThread("t1")
        store.composerDraft = "my unsent draft"

        let forkId = await store.runExperiment(replyTurnId: "a1", change: .creativity(1.3))

        XCTAssertNotNil(forkId)
        XCTAssertEqual(fake.forkRequests.first?.request.fromTurnId, "u1")
        XCTAssertEqual(fake.forkRequests.first?.request.includeTarget, false)
        XCTAssertTrue(fake.forkRequests.first?.request.title?.hasPrefix("Experiment · creativity 1.30") ?? false)
        XCTAssertEqual(store.selectedThreadId, forkId)
        XCTAssertEqual(store.inspectorTab, .learn)
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(sent.first?.content, "Tell me about Lisbon")
        XCTAssertEqual(sent.first?.temperature, 1.3)
        XCTAssertEqual(store.experiments[forkId ?? ""]?.originalReplyTurnId, "a1")
        XCTAssertEqual(store.composerDraft, "my unsent draft")
        // The global creativity setting was not touched.
        XCTAssertTrue(fake.savedConfigs.allSatisfy { $0.temperature != 1.3 })
        store.forgetExperiment(threadId: forkId ?? "")
    }

    func testThinkExperimentIsSavedOnTheBranchNotTheOriginal() async {
        let thread = ChatThread(
            id: "t1", title: "Lisbon", workspacePath: "/tmp", modelId: "qwen3:8b",
            createdAtMs: 1, updatedAtMs: 1, turnCount: 2, toolCallCount: 0
        )
        let fake = FakeChatTransport()
        fake.threads = [thread]
        fake.details["t1"] = ChatThreadDetail(thread: thread, turns: [user, reply()])
        var sent: [ChatSendMessageRequest] = []
        fake.streamHandler = { request in
            sent.append(request)
            return AsyncThrowingStream { $0.finish() }
        }
        let store = PipChatStore(transport: fake, secrets: FakeChatSecrets())
        await store.bootstrap()
        await store.selectThread("t1")

        let forkId = await store.runExperiment(replyTurnId: "a1", change: .think(.high)) ?? ""

        XCTAssertEqual(fake.patches.last?.id, forkId)
        XCTAssertEqual(fake.patches.last?.request.reasoningEffort, .high)
        XCTAssertFalse(fake.patches.contains { $0.id == "t1" })
        XCTAssertEqual(sent.first?.reasoningEffort, .high)
        XCTAssertNil(sent.first?.temperature)
        store.forgetExperiment(threadId: forkId)
    }
}

// MARK: - Cache strip

final class PipChatCacheSummaryTests: XCTestCase {
    func testMemoryLineSaysOnlyWhatTheServerReported() {
        XCTAssertEqual(ChatCacheSummary.memoryLine(nil), "Model memory: not known yet")
        XCTAssertTrue(
            ChatCacheSummary.memoryLine(ChatModelMemoryInfo(loaded: false, source: "ollama_ps"))
                .hasPrefix("Model not loaded")
        )
        XCTAssertEqual(
            ChatCacheSummary.memoryLine(ChatModelMemoryInfo(note: "This model server doesn't report what it has loaded.")),
            "This model server doesn't report what it has loaded."
        )
        let loaded = ChatCacheSummary.memoryLine(
            ChatModelMemoryInfo(loaded: true, sizeBytes: 6_000_000_000, expiresAt: "2999-01-01T00:00:00Z", source: "ollama_ps"),
            now: Date(timeIntervalSince1970: 0)
        )
        XCTAssertTrue(loaded.hasPrefix("Model loaded in memory ("), loaded)
        XCTAssertTrue(loaded.contains("stays until"), loaded)
    }

    func testPromptCacheLine() {
        XCTAssertNil(ChatCacheSummary.promptCacheLine(nil))
        XCTAssertNil(ChatCacheSummary.promptCacheLine(ChatContextPreview(threadId: "t")))
        XCTAssertEqual(
            ChatCacheSummary.promptCacheLine(ChatContextPreview(threadId: "t", lastMeasuredPromptTokens: 900)),
            "Prompt cache: this server doesn't report reuse"
        )
        XCTAssertEqual(
            ChatCacheSummary.promptCacheLine(
                ChatContextPreview(threadId: "t", lastMeasuredPromptTokens: 900, lastCachedPromptTokens: 640)
            ),
            "Last reply reused 640 of 900 input tokens from cache (71%)"
        )
    }

    func testLocalMlxCacheLinesAreHonestAboutPipsOwnRunner() {
        let memory = ChatModelMemoryInfo(
            loaded: true, sizeBytes: 3_000_000_000, cacheBytes: 400_000_000,
            rereadsWholeChat: true, source: "mlx_worker"
        )
        let line = ChatCacheSummary.memoryLine(memory)
        XCTAssertTrue(line.hasPrefix("Model loaded in Pip ("), line)
        XCTAssertTrue(line.contains("Metal cache"), line)
        XCTAssertEqual(
            ChatCacheSummary.promptCacheLine(ChatContextPreview(threadId: "t", memory: memory)),
            "Prompt cache: not used — Pip re-reads the whole chat on every message"
        )
        let notLoaded = ChatModelMemoryInfo(
            loaded: false, rereadsWholeChat: true, source: "mlx_worker",
            note: "Not loaded yet — Pip loads it on your next message, which takes a moment."
        )
        XCTAssertEqual(ChatCacheSummary.memoryLine(notLoaded), notLoaded.note)
    }

    func testPreviewDecodesCacheAndMemory() throws {
        let json = #"{"thread_id":"t","total_estimated_tokens":1,"last_cached_prompt_tokens":30,"memory":{"loaded":true,"context_tokens":8192,"source":"ollama_ps"}}"#
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let preview = try decoder.decode(ChatContextPreview.self, from: Data(json.utf8))
        XCTAssertEqual(preview.lastCachedPromptTokens, 30)
        XCTAssertEqual(preview.memory.loaded, true)
        XCTAssertEqual(preview.memory.contextTokens, 8192)
    }

    @MainActor
    func testDetailsReturnsAfterLabsUnlessTheUserHidIt() {
        let store = PipChatStore(transport: nil, secrets: FakeChatSecrets())
        XCTAssertTrue(store.isInspectorVisible)
        store.openLabs(.llm)
        XCTAssertFalse(store.isInspectorVisible)
        store.closeLabs()
        XCTAssertTrue(store.isInspectorVisible)

        store.closeInspector()
        store.openLabs(.rsi)
        store.closeLabs()
        XCTAssertFalse(store.isInspectorVisible)
    }
}

// MARK: - Editing what the model sees

@MainActor
final class PipChatContextEditingTests: XCTestCase {
    func testTurnAndSegmentDecodeTheEditState() throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let turn = try decoder.decode(
            ChatTurn.self,
            from: Data(#"{"id":"u1","thread_id":"t","role":"user","content":"orig","context_excluded":true,"context_override":"new"}"#.utf8)
        )
        XCTAssertTrue(turn.contextExcluded)
        XCTAssertEqual(turn.contextOverride, "new")
        let old = try decoder.decode(ChatTurn.self, from: Data(#"{"id":"u1","thread_id":"t","role":"user"}"#.utf8))
        XCTAssertFalse(old.contextExcluded)
        XCTAssertNil(old.contextOverride)

        let preview = try decoder.decode(
            ChatContextPreview.self,
            from: Data(#"{"thread_id":"t","total_estimated_tokens":3,"raw_request":"{}","segments":[{"kind":"message","label":"You","turn_id":"u1","text":"new","edited":true,"original_text":"orig","estimated_tokens":3},{"kind":"message","label":"Pip","turn_id":"a1","text":"hi","excluded":true,"estimated_tokens":0}]}"#.utf8)
        )
        XCTAssertEqual(preview.rawRequest, "{}")
        XCTAssertEqual(preview.segments[0].text, "new")
        XCTAssertTrue(preview.segments[0].edited)
        XCTAssertEqual(preview.segments[0].originalText, "orig")
        XCTAssertTrue(preview.segments[1].excluded)
        // Left-out pieces don't fill the bar.
        XCTAssertEqual(ChatContextComposition.slices(preview: preview, draftTokens: 0).map(\.tokens), [3])
    }

    func testEditLeaveOutAndResetGoThroughTheEngineAndRefresh() async {
        let thread = ChatThread(id: "t1", title: "Edit", workspacePath: "/tmp", createdAtMs: 1, updatedAtMs: 1, turnCount: 2, toolCallCount: 0)
        let fake = FakeChatTransport()
        fake.threads = [thread]
        fake.details["t1"] = ChatThreadDetail(thread: thread, turns: [
            ChatTurn(id: "u1", threadId: "t1", sequence: 0, role: "user", content: "original question"),
            ChatTurn(id: "a1", threadId: "t1", sequence: 1, role: "assistant", content: "an answer"),
        ])
        fake.contextPreviews["t1"] = ChatContextPreview(threadId: "t1")
        let store = PipChatStore(transport: fake, secrets: FakeChatSecrets())
        await store.bootstrap()
        await store.selectThread("t1")
        let before = fake.contextRequests.count

        let edited = await store.editTurnContext(turnId: "u1", text: "shorter question")
        XCTAssertTrue(edited)
        XCTAssertEqual(fake.contextPatches.last?.request.overrideText, "shorter question")
        XCTAssertEqual(store.selectedThread?.turns.first?.contextOverride, "shorter question")
        XCTAssertEqual(store.selectedThread?.turns.first?.content, "original question")
        XCTAssertGreaterThan(fake.contextRequests.count, before)

        await store.setTurnExcluded(turnId: "a1", excluded: true)
        XCTAssertEqual(store.selectedThread?.turns.last?.contextExcluded, true)

        await store.resetTurnContext(turnId: "u1")
        XCTAssertNil(store.selectedThread?.turns.first?.contextOverride)
        XCTAssertEqual(fake.contextPatches.map(\.turnId), ["u1", "a1", "u1"])
    }
}
