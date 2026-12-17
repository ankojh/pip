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
