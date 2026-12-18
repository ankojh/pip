# Working on Pip

Pip is a native macOS **Agentic Chat app**: a local-first LLM conversation window with
honest reasoning traces, structured tool calling behind approval gates, durable threads,
and expandable detail panes that reach deep LLM / agent / reasoning / RSI research
workbenches on demand. Follow the user's current request first.

**Read [PLAN.md](./PLAN.md) before changing the engine under `engine/pip_core/` or the L4
workbenches.** It is the specification for Pip's earlier macOS computer-use operator
(milestones M0·1–M9·2) and still governs the contracts that survived the pivot: frozen
Schema v1, the [customization contract](./PLAN.md#06-customization), the
[evidence rules](./PLAN.md#05-evidence), the [side tools](./PLAN.md#07-side-tools)
workbenches, the [boundaries](./PLAN.md#10-boundaries) and the
[verification checks](./PLAN.md#12-verification). Its *delivery phases* describe the
retired default experience: ScreenCaptureKit capture, HID actuation, the floating
operator bar and the macOS privacy prompts are no longer on any launch path. The plan
describes intended behavior; verify the actual state of the checkout before assuming
anything exists.

## Layout

| Path | Role |
| --- | --- |
| `engine/pip_chat/` | The chat engine: providers, reasoning extraction, tool registry + workspace sandbox, agent loop, SQLite store, loopback HTTP+SSE daemon. |
| `app/PipApp/Chat/` | The SwiftUI chat app: models, streaming client + SSE parser, engine process manager, store, window/sidebar/transcript/composer views, the Details panel (Context / Thinking / Actions / Settings / Learn) and the plain-language vocabulary in `Views/ChatPlainLanguage.swift`. Learn (`Store/ChatLearn.swift`, `Inspector/LearnInspectorPaneView.swift`) walks one stored reply step by step from recorded facts only, and its "Try it" experiments branch the chat *before* the message (`POST /threads/{id}/fork` with `include_target: false`) and re-send it with one change — creativity rides on the per-message `temperature` override of `SendMessageRequest`, never the app-wide config; experiment ↔ original links live in UserDefaults (`ChatExperimentLedger`). |
| `app/PipApp/Main/` | The executable entry point: `main.swift` CLI flags, `PipChatAppCoordinator`, `PipAppMenuBuilder`, `PipCompositionRoot`. |
| `engine/pip_core/`, `app/PipApp/{Capture,Actuator,Safety,Permissions,IPCClient,L0Bar,L1Popover,L2Drawer,L3Inspector}` | The retired computer-use engine and floating shell. Kept compiled and under test; never started from the launch path. |
| `engine/pip_workbenches/`, `app/PipApp/L4Workbenches/` | Deep research workbenches ("Labs"), opened from the Details panel footer, the toolbar or ⌘⇧L, and bound to the selected chat (`PipChatStore.bindLabsToSelectedChat`). Every lab section opens with a plain-language explainer from `L4Workbenches/Shell/PipLabGuide.swift` (what it does, when to use it, words on the screen, a Sample data badge only where verified); add an entry for any new section — `PipLabGuideTests` fails otherwise. |

## Start a change

1. Check the working tree, applicable instructions, and existing tests. Preserve unrelated edits. For planning-only requests, edit documentation only.
2. Identify the requested capability and the smallest surface that delivers it. Work on the chat app (engine, window, panes) unless the request is explicitly about the dormant computer-use engine or a workbench. Do not scaffold future subsystems early, and do not revive a retired computer-use path into the launch loop without being asked.
3. State the user outcome (main chat capability vs. secondary workbench), where it sits on the disclosure ladder (`Chat Window → Sidebar → Details Panel → L4 Labs`), the evidence it produces (stored turn, tool call row, reasoning trace, SSE event), and how success will be tested. Define an independent evaluation condition before tuning.
4. For any customizable control or preset, follow the [customization contract](./PLAN.md#06-customization). For LLM, agent, reasoning, or RSI workbenches, read [side tools](./PLAN.md#07-side-tools). For schema or trace changes, review [evidence](./PLAN.md#05-evidence). Chat wire contracts live in `engine/pip_chat/contracts.py` and are mirrored by `app/PipApp/Chat/Models/ChatModels.swift`; change both together. `GET /threads/{id}/context` (`engine/pip_chat/context.py`) is the single source for what the next message sends — `turn_context_text` / `history_messages` build both the real request (`ChatDaemon._history`) and the preview, each segment carries its full `text`, and `raw_request` is the exact messages + tool JSON. Users edit it per turn with `PATCH /threads/{id}/turns/{turn_id}/context` (`context_override` replaces what the model gets, `context_excluded` leaves the turn out, `reset` undoes both); the transcript `content` is never rewritten and the chat badges any edited or left-out message; its sizes are a labeled ≈4-chars-per-token estimate, the only measured number is a past reply's `prompt_tokens`, and the context window is reported only when a loopback Ollama / LM Studio server states it or, for Local MLX, when the checkpoint's own `config.json` does (`max_position_embeddings` and friends) — never guessed. The same preview carries the cache: `last_cached_prompt_tokens` (the server's own `prompt_tokens_details.cached_tokens`, stored per turn as `cached_prompt_tokens`, absent when unreported) and `memory` (loopback Ollama `/api/ps`: loaded, size, running context, keep-alive; Local MLX: Pip's own worker — loaded model, active and Metal cache bytes, and `rereads_whole_chat` because the MLX runner re-sends the full chat with no prompt cache). The Details panel sits right of the transcript (chat stays in the middle), opens by default on Context, and pins a context-window + cache strip above every tab.
5. Use the project's actual build and test tools in [Runnable commands](#runnable-commands). Keep those commands accurate when setup, lint, type-check, test, or launch behavior changes, and verify them from a clean checkout.

## Runnable commands

Verified on macOS 27.2 arm64 with Python 3.12 through `uv` (synthetic fixtures and
deterministic local checks only). The pre-pivot engine milestones (M0·1–M9·2) were also
verified on linux-x64; the chat engine under `engine/pip_chat/` and `tests/chat/` has
**not** been run on linux-x64 and is unverified there. The SwiftPM app is macOS 14+
only; see the Swift section below.

```bash
# 1. Create the environment and install the editable engine + dev tools.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Lint, type-check and test (what `make check` runs).
.venv/bin/ruff check engine tests
.venv/bin/mypy engine
.venv/bin/pytest -v

# 3. Run the chat engine by hand on loopback (prints one PIP_CHAT_READY line).
.venv/bin/python -m pip_chat.daemon

# 4. Launch the permission-free IPC handshake of the retired computer-use
#    transport (no screen capture, no desktop effect).
.venv/bin/python -m pip_core.ipc.handshake

# 5. Regenerate the committed Schema v1 goldens after a contract change.
.venv/bin/python -m pip_core.schemas.generate_goldens
```

Equivalent Make targets: `make setup`, `make lint`, `make typecheck`, `make test`,
`make chat-daemon`, `make handshake`, `make check`.

Expected result: `ruff` and `mypy` report no issues (289 source files), and `pytest`
passes the full suite with only the real-model weight-dependent paths skipped
(macOS 27.2 arm64: **2758 passed, 8 skipped, 0 failed** in ~261s). The suite covers the
chat engine (providers/reasoning/tools/agent loop, store, daemon, context preview + editing, cache/memory, parent-watch, Learn experiments — 331 tests under
`tests/chat/`), schema goldens/validation/hooks, catalog/perception/models,
IPC framing/envelope/session/queues/ledger/control-plane/live socket/subprocess
handshake, operator state machine/context/ledger/policy,
contracts, store, the M2 decision stack and closed-loop benchmark,
experiments/compare, decoder lab, eval, memory, reasoning, LLM internals,
research session, network extensions, training (SFT/DPO/GRPO), weights,
M4 crash-safe checkpoints and Phase 1 release suite, M8 training firewalls,
M9 RSI policy/safety-lock/split-firewall/gates/lessons, M9·2 promotion,
search, watchdog and Tier B/C extensions, workbench/customization surfaces,
and Python-Swift parity. The skipped paths require a local open-weight checkpoint
(`PIP_RESEARCH_MODEL_PATH` / `PIP_TRAINING_REAL_MODEL_PATH`) plus an MLX or
torch+transformers runtime, neither of which is installed here, and each skip
prints the exact reason and the command to run once they are; the handshake prints
six steps and exits 0 while confirming socket mode `0o600` and
`pre_dispatch_check=not_run`.

Two checks are architecture-scoped rather than host-independent, and say so where
they live: `tests/research_session/test_parity.py` compares the committed reference
golden bit-exactly only on `linux-x86_64` (the platform it was generated on) and
within the declared float64 parity tolerance elsewhere, because numpy routes the
reference forward through the host BLAS; and the M1/M4 suites report a
host-specific honest gate status (`unverified_excluded_on_linux` /
`blocked_unverified_on_linux_x64` on linux, `unverified_manual_required` /
`blocked_missing_real_model_and_native_evidence` on macOS). Those two gates belong to
the retired computer-use operator and are not claims about the chat app.

Evidence boundaries are explicit: every automated check above is
`synthetic_automated` fixture evidence. The chat tests drive a fake
in-process OpenAI-compatible SSE server and scripted providers, so they establish
protocol, store, policy and approval behavior — **not** real-model answer quality,
tool-use competence on a live model, or any third-party endpoint's behavior. They also
do not establish native macOS capture/input-dispatch reliability or native
Stop/Take Over behaviour; the skips are the real-model paths that need local weights
no host here has.

Swift: `cd app && swift build && swift test` (also `make swift-test`) requires
macOS 14+ with a Swift 5.9+ toolchain, so it stays **unverified on linux-x64**,
where no Swift toolchain exists. It is **verified on macOS 27.2 arm64 with Swift
6.4.2**: `swift build` is clean and `swift test` passes 600 tests with 0 failures
across all five bundles (`PipSchemaTests` 13, `PipAppTests` 453,
`NativeIntegrationTests` 6, `CaptureTests` 49, `ActuatorTests` 79). Those bundles
are harness/fake-driven: they contain no capture, actuation, AX or permission call,
no window is opened and no daemon process is spawned, so a green `swift test` is still
**synthetic fixture** evidence and never native actuation or live-GUI evidence. The app
lives in `app/` and shares the committed goldens under `schemas/v1/goldens/`;
`app/.build/out/Products/Debug/PipApp --verify-goldens schemas/v1/goldens` decodes all
40 of them from the compiled binary, and `--print` and `--help` exit 0 without opening a
window or touching a permission. Cross-language contract parity (wire keys, enum raw
values, shared constants, manifest coverage, `Main/` import isolation and the
entry-point cutover) is checked by `tests/swift/test_swift_parity.py`,
`tests/swift/test_composition_root_parity.py` and `tests/swift/test_m1_shell_parity.py`,
which read the Swift sources as text and therefore run on any host, Linux included.
Labels used in reports: synthetic fixture / unverified platform — never claim native
actuation evidence from this suite.

```bash
# 6. Assemble the macOS app bundle (macOS only).
make app-bundle
app/build/Pip.app/Contents/MacOS/PipApp --help
app/build/Pip.app/Contents/MacOS/PipApp --print
app/build/Pip.app/Contents/MacOS/PipApp --verify-goldens schemas/v1/goldens
```

`make app-bundle` builds `app/build/Pip.app` at `CFBundleShortVersionString 0.3.0` with
an `Info.plist` that declares **no** `NSScreenCaptureUsageDescription` and **no**
`NSAppleEventsUsageDescription`, because the chat app never captures the screen, posts
synthetic input or sends Apple Events. `Contents/Resources/pip-config.json` carries
`repo_root`, `python_path` and `chat_base_url`; `chat_base_url` seeds the provider
endpoint on a **first** launch only (after that the value persisted by the Settings pane
wins, so a user's endpoint survives restarts). All three CLI flags above exit 0 from the
bundled binary without opening a window or reaching a permission.

A live loopback smoke check of the engine (`.venv/bin/python -m pip_chat.daemon --db
<throwaway>`) confirms the one-line `PIP_CHAT_READY` payload, a 64-hex per-launch token,
`401` for an unauthenticated request, `200` for authenticated `GET /health` and
`GET /tools` (nine built-in tools, with `write_file`/`edit_file`/`run_shell` at `ask` and
`http_fetch` at `disabled`), a `0o600` database file, and exit code 0 on `SIGTERM`. The app launches the daemon with `--parent-pid <app pid>`, so the daemon exits on its own if the app crashes or is force-quit (`test_daemon_exits_when_the_app_that_launched_it_dies`), and the app routes SIGTERM/SIGINT through `applicationWillTerminate` (`PipTerminationSignalForwarder`) so a signalled quit stops the engine too; both paths were also checked by hand against the built `Pip.app`. Run
it against a temporary database — never the user's `~/Library/Application Support/Pip/`
one — and no model needs to be reachable: discovery fails soft to an empty model list.

Launching the app itself (`PipApp` with no arguments, or opening `Pip.app`) starts the
Dock app, the chat window and the loopback chat daemon. That path is **unverified**
here: no automated check in this repository opens a window, clicks a control, or
observes a macOS permission prompt, so "zero permission prompts on launch" rests on
source-level facts (no privacy keys in `Info.plist`; `PipCompositionRoot.nativeRuntime`
is lazy and unread on the chat path; parity tests assert the entry point dispatches to
`PipChatAppMain`) plus manual review — never on a test result. Real-model answers need a
local OpenAI-compatible server (Ollama / LM Studio) that no test starts.

## Core engineering principles

- **Agentic chat first.** The main product is a rock-solid local-first chat app—streaming conversation, honest reasoning traces, structured multi-step tool calling with approval gates, durable forkable threads, and instant cancel. Deep research workbenches for LLM, agent, reasoning, and RSI manipulation are secondary surfaces built on the same typed runtime contracts, reachable from the Labs pane; never let them slow down, destabilize, or clutter the chat.
- **Minimal by default, deep on demand.** The default window is sidebar + transcript + composer + Details (Context), with thinking blocks collapsed; the window opens filling the visible screen. Reveal deeper controls strictly through progressive disclosure (`Chat Window → Sidebar → Details Panel (Context / Thinking / Actions / Settings / Learn) → L4 Labs`). Everyday surfaces use plain language about the conversation; technical names stay one fold deeper (tooltips, "Technical details"). Never push advanced knobs, telemetry panels, or workbench chrome onto everyday surfaces.
- **Keep Pip general.** Any OpenAI-compatible endpoint and any model the endpoint serves. No privileged provider, hardcoded model list, lookup table of answers, or scripted success path. Tools are general-purpose and workspace-scoped, and the agent loop must cope with models that stream tool calls natively, emit them as fenced blocks, or emit none at all.
- **Local-first baseline, honest capabilities.** A loopback provider (Ollama / LM Studio) is the universal default; a remote endpoint requires an explicit `allow_remote` opt-in plus a Keychain-stored key, and must be visibly labeled. Never fabricate reasoning traces, token counts, model internals, logprobs, scores, or tool results. Reasoning provenance is reported as `native`, `tag_parsed` or `unavailable`, never inferred.
- **Real, reversible customization.** Every user-facing knob, hook, or override—model, endpoint, reasoning effort, system prompt, temperature, step budget, per-tool policy, workspace root—must reach real runtime behavior, show up in the stored thread/turn record, persist cleanly, and support reset. Disable unsupported controls with a clear reason instead of silently ignoring them. Support keyboard access and safe previews without requiring source edits.
- **Strict execution boundaries.** Separate generation from side effects. Every filesystem-write, edit, or shell tool call passes the per-tool policy (`auto` / `ask` / `disabled`) and a verbatim approval banner before it runs; a denial is returned to the model as a tool error, never silently skipped. The workspace sandbox canonicalizes paths and rejects `..` and symlink escapes; `http_fetch` stays disabled by default and refuses loopback, private, link-local and cloud-metadata addresses. The daemon binds loopback only with a per-launch `X-Pip-Token`, and API keys live in the macOS Keychain—never in SQLite, arguments, or logs.
- **Retired paths stay retired.** ScreenCaptureKit capture, HID actuation, event taps, the floating operator bar and their permission prompts are out of the default experience. Their modules stay compiled and under test for contract parity, but nothing on the launch path constructs or starts them, and the bundle declares no screen-capture or Apple Events privacy key. Reviving any of it is a product decision, not a refactor.
- **Strict RSI boundaries.** Keep replays, interventions, weight surgery/merges, standalone training jobs, and RSI cycles isolated on cloned checkpoints with live input disabled and base weights immutable. An RSI flow must never weaken tool-approval gates, permission gates, cancellation, privacy redaction, or evaluator isolation; any promoted self-improvement must pass held-out regression checks and remain versioned with one-click rollback.
- **Safe test environments and privacy.** Develop against synthetic, resettable worlds, fake loopback servers, and disposable temporary directories. Never exercise live personal accounts, call paid external APIs, grant system permissions, publish private artifacts, or send external communications as part of tests. Keep personal transcripts, chat databases, prompts, model weights, API keys, and local traces outside the repository. Use invented fixtures and keep test examples from becoming production assumptions.

## Shared contracts and handoff

Name one producer/consumer contract owner, its golden fixture and exact integration command before parallel construction. Shared package manifests, entry points and integration suites have one writer per wave; acceptance waits for all consumed peers to merge. Label evidence as synthetic, real-model, already-authorized disposable-native, or unverified. Proposed commands in tickets are not results: the first runnable component must document and verify setup, tests and launch from a clean checkout. Keep runtime captures, weights and results outside the repository.

## Finish a change

Apply the relevant [verification checks](./PLAN.md#12-verification). Report the surface changed, the changed files, the disclosure level touched, commands actually run, results, remaining gaps, and next dependency. Distinguish automated checks, manual review, and untested claims. Never mark a milestone complete on the strength of a mock alone, and never report a GUI behavior as verified when no automated check opened a window.

Keep the plan and these links current whenever an interface, constraint, or decision changes. Record important tradeoffs where the affected requirement lives. Do not duplicate the whole plan in this file or create a second roadmap. Commit or publish only within the scope of the current request.
