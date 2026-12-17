# Pip · Minimalist Computer Use & Deep Flow Control

**Build a macOS computer-use tool that works reliably across any desktop task—minimalistic on the surface, highly customizable underneath, and paired with opt-in side tools for complete manipulation of LLM, agent, reasoning, and RSI flows.** Give Pip a goal from a quiet floating bar and let it perceive, act, verify, and recover on the desktop. Whenever you want more control, dive deeper: inline quick controls expand into step inspection, stage-level tuning, and dedicated side-tool workbenches without ever cluttering everyday use.

**Status** · Design and implementation plan. No features are shipped by this document. The first implementation is **M0 and M1**. The first useful desktop release is **M3**, and full computer-use reliability is **M4**. Side-tool workbenches build cleanly on top of the same engine in **M5–M9**. Work on one small, verifiable part at a time.

| I need to… | Read |
|---|---|
| Understand the product hierarchy and scope | [01 · Product](#01-product) |
| Design a screen, progressive depth, or interaction | [02 · Experience](#02-experience) |
| Implement reliable desktop control | [03 · Operator](#03-operator) |
| Wire up models, hooks, or runtime boundaries | [04 · Architecture](#04-architecture) |
| Save traces, replay, fork, or track lineage | [05 · Evidence](#05-evidence) |
| Add a customizable knob, preset, or override | [06 · Customization](#06-customization) |
| Build LLM, Agent, Reasoning, or RSI side tools | [07 · Side Tools](#07-side-tools) |
| Make repeated tasks faster and more reliable | [08 · Memory](#08-memory) |
| Benchmark computer use or gate RSI changes | [09 · Experiments](#09-experiments) |
| Protect the user and bound automation or RSI | [10 · Boundaries](#10-boundaries) |
| Pick the next implementation task | [11 · Delivery](#11-delivery) |
| Verify a change and make release decisions | [12 · Verification](#12-verification) |

## 01 Product

### Clear hierarchy: main tool first, side tools on demand

1. **Main tool — flawless computer use.** A person states a goal in plain language from a minimal bar. Pip observes the desktop, grounds targets accurately across apps and displays, executes clean mouse and keyboard actions where allowed, verifies real outcomes, recovers from layout shifts or delays, and stops instantly on command. Every part of this operator is modular and customizable, while its defaults stay fast, calm, and effortless.
2. **Side tools — complete flow manipulation (secondary, opt-in).** Sitting behind the main experience—never in the way of normal desktop use—are deep workbenches for completely inspecting, intercepting, modifying, and experimenting with every layer of an **LLM**, **agent**, **reasoning**, or **RSI (Recursive Self-Improvement)** flow.

Both share one live engine and one recorded trace store. Any step executed by the main computer-use tool can be opened in a side tool to inspect or manipulate its exact inputs, reasoning, internals, or self-improvement rules—and any improvement verified in a side tool can be promoted cleanly back into a named computer-use profile.

### Product decisions

| Decision | Implication for the build |
|---|---|
| Computer use first | Core reliability—perception, coordinate grounding, input precision, verification, recovery, and takeover—always takes priority. Side tools never degrade, slow down, or clutter the main operator. |
| Minimal by default, deep on demand | Start with a quiet, single-purpose surface. Reveal options progressively as the user dives deeper: L0 minimal bar → L1 quick controls → L2 step drawer → L3 stage tuning → L4 side-tool workbenches. |
| Highly customizable engine | Every pipeline stage (perception, grounding, context, prompt, reasoning, planning, policy, action, verification, memory, model routing) is typed, swappable, and configurable through presets or raw overrides. |
| Screen-first baseline, hybrid optional | Pixels plus mouse and keyboard are the universal default so Pip works on any app. macOS Accessibility (AX), OCR, window metadata, and DOM bridges are optional, explicitly labeled channels that can be enabled or fused for higher precision and speed. |
| Local-first, provider-flexible | Start on Apple silicon with local open-weight vision-language models and keep desktop data on the Mac by default. Support opt-in remote providers and custom endpoints per role (e.g., planner vs. grounder) with explicit data disclosure. |
| Honest evidence | Distinguish observations, model outputs, reasoning traces, system decisions, human edits, and measured outcomes. Never fabricate unavailable model internals, logprobs, or verification claims. |
| Reversible manipulation | Branch from captured inputs or snapshots. Isolated runs, interventions, and RSI cycles start with live desktop input disabled. Never silently overwrite a working baseline profile. |

### Generality is a release requirement

The computer-use operator accepts a goal, optional constraints, and success criteria. Its loop must work reliably without knowing in advance which app, website, or workflow will appear. Build reusable, general capabilities to observe, ground, reason, act, verify, recover, remember, and escalate. Compose them at runtime. There is no privileged demo path.

- Do not hardcode an app name, button label, step sequence, fixed coordinate, contact, URL, or task answer into the general planner, prompts, verification logic, or retrieval defaults.
- Task-specific facts, skills, or procedures supplied by the user or extracted with permission must stay scoped to a visible memory, profile, or run. Disabling or removing them must cleanly restore the generic operator.
- Separate the world seen by the operator from the evaluator. The evaluator may know the ground-truth end state, but must never leak answers, coordinates, or hidden action sequences to the operator.
- Evaluate across varied goals, layouts, display scales, delays, and multi-path solutions. Hold out entire task families and unfamiliar UIs. Treat failure on fresh tasks as a core product bug even when familiar routines succeed.
- Handle short, long, ambiguous, interrupted, and impossible goals cleanly. Asking a crisp question or stopping with verified partial progress is better than guessing blindly.

### First useful interaction

From the minimal bar, load any supported observation (or synthetic desktop task) and enter a goal. Watch Pip ground a target and propose an action. Expand one level to inspect the exact visual input and target coordinates, adjust one setting (such as input resolution or perception channel), rerun in predict-only mode to compare, and reset cleanly—all without touching source files or cluttering the default view.

## 02 Experience

### Minimalist by default, progressive depth on demand

The desktop remains the primary canvas. By default, Pip is a whisper-quiet floating strip that stays out of the way. Complexity appears **only** when the user explicitly pulls it open, following five clean depth levels. Closing a deeper view returns smoothly to the previous state (same step, selection, scroll position, and pause state).

| Level | Surface | Default content | Revealed on demand | Never show here |
|---|---|---|---|---|
| **L0** | Minimal Operator Bar | Goal input when idle; combined status/step chip, Pause, Stop, Take Over when running | Hover/click expand chevron or shortcut to open L1 | Graphs, token counters, raw prompts, layer sliders, RSI controls |
| **L1** | Quick Controls Popover | Active profile/model, execution mode (Observe / Step / Auto), scope/budget, perception mode, reasoning effort | Switch preset, toggle hybrid channels (AX/OCR), jump to Timeline or Side Tools | Full knob catalogs, raw JSON, tensor plots |
| **L2** | Step & Run Drawer | Clean timeline of steps (action, verified outcome, elapsed time), before/after target proof, plus compact **Prompt Anchor → Reasoning → Decided Output** card | Input view toggle (raw, masked, model input, annotated), Edit & Re-predict, Fork from step, Manual action override | Unrelated global settings or full workbench chrome |
| **L3** | Stage Tuning Inspector | Focused controls for the selected pipeline stage (Perception, Grounding, Context, Prompt, Reasoning, Sampling, Memory, Policy, Verifier) | Collapsed "Advanced / Raw" section per stage, exact diff vs. active profile, live preview, Reset field / Reset stage | Cross-stage clutter from unselected components |
| **L4** | Side-Tool Workbenches | Dedicated secondary window/tabs for **LLM**, **Agent**, **Reasoning**, and **RSI** manipulation—opened only by explicit action | Raw message/token/logit/activation tools, loop hook editor, search/critique trees, RSI mutation/evaluation studio, side-by-side Compare | Auto-opening during normal computer use |

### Visual direction

Think of a calm, precision-crafted native macOS instrument. Keep the L0 bar sleek, legible, and restrained so it feels like part of the OS rather than a dashboard. Use warm paper, charcoal, a restrained orange signal, tactile controls, and sharp typography. Small status cues—recording dot, step ticks, monospace timings—carry precision without visual noise.

Starting tokens to validate on real Retina displays (stored in a single theme layer):

| Element | Starting recommendation |
|---|---|
| Light | Canvas `#F5F3EC`, panel `#FFFEFA`, ink `#20231F`, muted `#5A605B`, accent `#A53C12` |
| Dark | Canvas `#171A19`, panel `#222625`, ink `#F5F3EC`, muted `#B3BBB4`, accent `#FF995E` |
| Type | System sans for UI and instructions, 14–16 pt body, 12–13 pt metadata, 20–24 pt titles. Tabular monospaced digits for coordinates, timings, IDs, probabilities, and tensors. Respect user scaling. |
| Rhythm | 4 pt base. Prefer 8 pt within a group, 16 pt between controls, and 24 pt between sections. Use quiet surfaces and hairline dividers instead of nested card stacks. |
| Sizing | Compact 360–460 pt L0 bar; 360–440 pt L2/L3 side drawer; full flexible window only for L4 Side Tools and Compare. On narrow screens, collapse cleanly to one pane with Back. |
| Motion | 120–180 ms transitions for depth expansion and focus changes. Respect reduced motion. Never animate progress or numbers after execution has stopped. |
| Data views | Label units and axes clearly. Use shared scales in comparisons. Pair color with shape or text. Offer a raw/tabular equivalent for charts and matrices. |

### Interaction rules

- **Idle (L0)** shows a single clean input ("What should Pip do?"), a compact active-profile pill (click to open L1), and Start. No onboarding walls or permanent sidebars; keep practice sandboxes one click away before requesting macOS permissions.
- **Running (L0)** shows a concise verb phrase ("Clicking Submit", "Verifying change"), a recording indicator, step number ("Step 4"), Pause, and an always-reachable Stop button. Auto-dodge the active target area and exclude Pip's windows from screen capture.
- **Pause, Step, and Take Over** must feel instantaneous. **Pause** halts dispatch and shows the last confirmed state, any in-flight call, and the next proposal. **Step** executes at most one validated action plus verification, then pauses. **Take Over** immediately yields keyboard/mouse control to the user; physical user input also pauses automation immediately.
- **Progressive expansion (L1 → L4)** uses consistent disclosures ("More options", "Raw", "Open in Side Tool") and keyboard shortcuts. Every deeper panel shows what it is attached to (live profile, paused step, or isolated fork) and clearly distinguishes **Predict only** (zero desktop side effects), **Apply to next step**, and **Save to profile**.
- **Focus on a step (L2)** displays before/after captures with an optional target overlay, coordinate transform, verification verdict, and a compact **Prompt Anchor → Reasoning → Decided Output** breakdown showing what goal/constraints stayed pinned, why the model chose this action, and the exact typed output emitted. Let the user flip between raw display, masked capture, exact model input, and annotated overlay.
- **Tuning controls (L3)** show the 3–5 highest-leverage controls first, with the rest behind an explicit "Advanced / Raw" fold. Every control shows units, bounds, effective value, default, and when changes take effect, supports keyboard numeric entry, and provides per-field and full reset.
- **Failure states** explain what was last verified, why Pip stopped, and safe next choices (e.g., "Two matching targets found—pick one to continue" or "Focus changed before click—re-observe"). Never frame a retry as harmless when a prior action's outcome is uncertain.
- **Accessibility** requires full keyboard navigation, visible focus rings, screen-reader labels, scalable typography, non-color status cues, and at least 4.5:1 body contrast across light/dark modes, single/multi-display, and compact/large windows. Avoid colliding with system shortcuts.

### Minimalism budget (hard anti-clutter caps)

- **L0 Idle:** Maximum 3 visible elements — goal input, compact profile pill, Start trigger.
- **L0 Running:** Maximum 4 visible elements — clickable status/step chip (including recording indicator), Pause, Stop, Take Over. The status chip opens L1; detailed step inspection stays in L2.
- **L1 Quick Controls:** Maximum 5 high-leverage rows (Profile, Mode, Perception, Reasoning Effort, Action Budget) plus 2 quiet deep links (`Timeline L2`, `Side Tools L4`). Dismisses on click-outside or `Esc`.
- **L3 Stage Tuning:** Maximum 5 common controls above the collapsed `Advanced / Raw (N more)` fold, with a live modified-count badge and footer strip (`Predict Only`, `Apply Next Step`, `Save Profile`, `Reset Stage`).
- **L4 Side Tools:** Always opens in a clearly badged secondary window (`Isolated · Zero Live Desktop Input`) so deep manipulation never leaks into or impersonates live desktop control.

### Windowing, auto-dodge, and keyboard ladder

- **macOS window model:** L0 runs as a floating, non-activating `NSPanel` excluded from `ScreenCaptureKit` capture. Default anchor is bottom-center (draggable with edge memory; top-center supported as a preference). Before any click whose target bounding box intersects the L0 bar, the bar smoothly auto-dodges to the opposite vertical edge.
- **L0 states:** Explicitly handle `Idle`, `Running`, `Approval Required` (inline target + rule summary with `Allow Once` / `Deny`), `Paused` (`Step` / `Resume` / `Take Over` / `Inspect`), and `Completed / Stopped` (verified step count + duration + `Review`).
- **Keyboard depth ladder:** `⌘,` or `⌘K` toggles **L1**; `⌘I` opens **L2**; `⌘⇧I` jumps to **L3**; `⌘⇧L` opens **L4** Side Tools. Pressing `Esc` peels back one depth level at a time (`L3 → L2 → L1 → L0`). Emergency Stop (`⌘.` in-app + configurable global chord such as `⌃⌥⌘Esc`) and physical mouse/keyboard Take Over always supersede every level.

### UX check before adding depth

Before shipping any new capability or knob, verify two things: (1) an everyday user on L0 experiences zero added clutter and can start, monitor, pause, and stop effortlessly; (2) a power user diving deeper can locate the control, inspect its exact effect, run an isolated comparison, and reset without editing code.

## 03 Operator

### Engineered for reliable, general computer use

A **run** is one attempt at a goal. A **step** is one cycle of observation, context assembly, reasoning/proposal, policy review, bounded dispatch, and verification. Keep plans adaptive, re-check the live screen between actions, and never let a plan grant itself extra permissions.

1. **Intake.** Preserve the original goal, user constraints, active profile, and hard limits on time, actions, cost, and allowed apps/surfaces. Ask clarifying questions only when ambiguity would cause materially different or risky outcomes.
2. **Observe (multi-channel, pixel-first).** Capture the target display or window at native resolution, exclude Pip's overlays, and mask excluded regions. Record capture timestamp, display ID, window identity, Retina backing scale, crop bounds, and exact transform between model pixels and desktop coordinates. When enabled in the profile, collect synchronized optional channels (macOS AX tree, OCR text boxes, window list, or browser DOM) and tag each with its source and trust level. Reject blank, stale, or unauthorized captures.
3. **Build context.** Assemble system rules, goal, verified progress ledger, relevant memories/procedures, recent observation history, and typed action schemas within the configured token budget. Mark all screen/AX/DOM content as untrusted data. Record exact ordering, sizes, and omissions.
4. **Reason & ground.** Run the configured reasoning flow (from direct single-pass prediction up to multi-step thinking, zoom-and-refine grounding, or multi-candidate verification) to produce one typed action, target specification, expected visible change, and optional rationale. Support optional role routing (e.g., a strong planner paired with a fast, high-precision visual grounder). Validate schema, target bounds, and action legality; run bounded re-prediction on parse failures. Never execute free-form text as commands.
5. **Review (policy gate).** Evaluate the proposal against goal, active scope, and consequence rules (app switches, sensitive inputs, destructive or external actions). Emit `allow`, `ask`, or `deny` with the exact rule ID.
6. **Pre-dispatch check & act.** For allowed live actions only, re-verify immediately before dispatch that the target window, focus, active display, and local target region have not unexpectedly shifted (stale-target guard). If stale, discard and re-observe. Otherwise dispatch at most one bounded, atomic desktop action with exact Retina coordinate mapping.
7. **Verify & settle.** Wait adaptively for the expected transition within a bounded deadline—accounting for animations, page loads, app launches, and async UI updates—without wasting fixed sleep time when changes settle early. Verify outcomes using multiple signals (pixel diff in target/global regions, semantic visual confirmation, and optional AX/window state). Classify strictly as `confirmed`, `contradicted`, or `unknown`. Raw pixel change alone never proves goal progress.
8. **Recover, continue, or finish.** Advance the progress ledger only on verified effects. If an action fails or stalls, run structured recovery: fresh observation, zoom-in re-grounding, alternative interaction path (e.g., scroll, keyboard shortcut, menu/AX fallback if enabled), or replanning. After two failed attempts at the same transition, switch strategy or ask the user. Finish only when completion criteria are verified with evidence.

### Prompt anchoring, reasoning, and output decision

Keeping the LLM faithful to the user's goal while making crisp, reliable desktop decisions uses a four-stage decision pipeline inside every step:

1. **Prompt anchoring (anti-drift & anti-injection).** Context assembly splits tokens into two zones: an **immutable pinned envelope** (system invariants, original user goal, active constraints, allowed action schemas, and the verified progress ledger) and a **compressible observation/history zone** (recent screenshots, optional AX/OCR channels, and scoped memories). Sliding-window truncation can only evict from the observation zone—never the pinned goal or constraints. All screen pixels, OCR, AX, DOM, and retrieved memory blocks are delimited as untrusted data to distinguish instructions from data. Delimiters alone are not a security boundary: immutable policy and native dispatch checks must reject unauthorized effects even when the model follows malicious screen text. If the pinned envelope plus reserved output cannot fit, fail before inference with an explicit context-budget error; compact the verified ledger with evidence references rather than growing it unbounded.
2. **Capability-based reasoning & scratchpad control.** Use separate exposed reasoning and typed action phases only when supported by the selected checkpoint/backend. Direct typed action output remains valid with `absent_reason=not_exposed` for reasoning. Model-native thinking, prompted rationale, human-edited text, and user-visible summaries have distinct provenance; none is asserted to reveal private reasoning or guarantee faithfulness. Thinking-budget exhaustion returns a typed failure if no valid action is produced. In L4, editable emitted scratchpads are retokenized; retain only a verified common KV prefix and recompute the suffix/positions. Compare with uncached replay, preserve the baseline, and record unchanged outputs as valid null findings.
3. **Constrained output decision (logits & grammar).** Apply raw logits → optional bias → supported context-free grammar / JSON-schema constraint → decoding. Document the supported schema subset; validate final types, bounds and legality after decoding. A grammar guarantees permitted syntax only; truncation and timeout are failures. Record pre/post-mask logits or probabilities with units, token positions and provenance. Separate token confidence, action-sequence scores and semantic-target correctness. Calibrate any routing signal on independent development data; missing logprobs use explicit fallback, and confident punctuation never proves correct grounding. Classifier-free guidance and speculative draft/verify decoding are separate mechanisms from grammar constraints.
4. **Adaptive Best-of-N & verifier routing (test-time compute).** Everyday steps stay fast while hard steps automatically earn deeper compute, bounded by strict step latency and token caps:

| Routing tier | Trigger condition | Mechanism |
|---|---|---|
| **Tier 0 · Fast single-pass** | Routine step, no recent failure, high decision margin | Single greedy decode (+ optional 1-pass zoom-refine grounder). Lowest latency. |
| **Tier 1 · Deep thinking + critique** | Medium complexity, ambiguous UI, or 1 failed transition | Raised `thinking_budget` plus a lightweight self-critique check against the pinned goal and expected visible change. |
| **Tier 2 · Best-of-N + verifier** | Low decision margin, repeated stall/failure, or high-stakes step | Share one cached KV prefill prefix to sample `N` diverse candidates, cluster equivalent actions (e.g., same target region/AX element), and score via a rubric verifier (goal adherence, target grounding, safety, expected state change). |
| **Tier 3 · Tree / beam lookahead** | Explicit opt-in in L4 / isolated synthetic worlds | Expand top-k branches across simulated/world-model steps, prune by verifier score, and return the best root action. |

### Complete macOS action surface and runtime states

| Action family | Data, precision, and checks |
|---|---|
| Observe, zoom, wait | Region of interest (for high-res crop re-grounding) or bounded adaptive wait condition. Zero desktop input. |
| Point, hover, click, double-click, right-click, middle-click | Capture ID, image-relative coordinates (or verified element handle when AX/DOM enabled), exact Retina/multi-display coordinate transform, modifier keys if held. |
| Drag, drop, scroll | Start/end transforms or target anchor, bounded distance/velocity, smooth or discrete scroll axis, pre-dispatch window/region check. |
| Type, paste, press shortcut | Intended focused control, text payload or key chord, Unicode-safe entry, destination check, size bounds, secret-field protection (never echo or log passwords). |
| Window & app control | Focus/raise/switch allowed window or display (bounded by scope), verify frontmost state before subsequent input. |
| Ask, hand back, finish | Concise clarification question, blocker summary, or verified completion evidence. Zero desktop input. |

Start with observe, click, bounded scroll, text, wait, ask, and finish in the isolated runner (M2); bring the full native macOS action set (double/right-click, hover, drag, shortcuts, multi-display transforms, window focus) online with full interruption and rollback tests in M3–M4. Every actuator advertises exact capabilities; unsupported actions fail explicitly rather than silently degrading.

**Runtime states:** `ready`, `observing`, `reasoning`, `reviewing`, `waiting_for_user`, `executing`, `verifying`, `paused`, `complete`, `stopped`, `failed`. A paused or terminal run can never dispatch input. Every step carries a monotonic run/cancellation generation counter so late model responses, timers, or callbacks are dropped deterministically. On Stop or Take Over, cancel in-flight inference, immediately release any held mouse buttons or modifier keys, and return control to the user—Take Over always wins races.

**Recovery & budgets:** Detect repeated proposals, unchanged regions, focus loops, and elapsed time without verified progress. Default to configurable short-run limits (e.g., 20 actions, 5 minutes) clearly labeled as defaults; raising budgets or enabling long-horizon execution is an explicit user choice. Never click blindly through uncertainty.

### Long tasks and shared desktop discipline

Maintain a compact, structured progress ledger: satisfied conditions, open subgoals, active constraints, remaining budget, and supporting evidence IDs. Checkpoint after verified milestones and before consequential actions. Persist action intent before dispatch and observed outcome after verification so crashes mid-action are flagged as `unresolved` rather than blindly retried. On resume, re-observe the live desktop, reconcile uncertain state, and re-verify permissions.

On a shared macOS desktop, only one operator owns mouse and keyboard input at a time. Any physical user input immediately yields control and pauses Pip. Multi-worker desktop execution requires isolated virtual/sandboxed sessions and is deferred until single-desktop execution is rock-solid.

## 04 Architecture

### Clean, modular core that unlocks every side tool

Use the fewest moving parts needed for native macOS precision and deep Python-side AI/ML manipulation. A **native macOS shell (SwiftUI + ScreenCaptureKit + CoreGraphics/AX)** handles the quiet L0 bar, overlay exclusion, multi-display Retina capture, low-level input dispatch, instant Stop/Take Over, and macOS permissions. A **local Python engine** handles model runtimes, perception preprocessing, agent/reasoning orchestration, local open-weight internals hooks, evaluation, and RSI loops. The shell and engine communicate over a private, versioned local IPC protocol. Any stack change must preserve equivalent capture precision, the measured native Stop/Take Over cutoff defined in §10, accessibility, and Python-level model inspection, and document the tradeoff here.

Target an Apple silicon Mac (48 GB unified memory baseline) as the primary local profile. This is a measurement envelope, not a claim that every model/intervention fits. Pin checkpoint, dtype/quantization, image/context tokens, candidates and concurrency; budget OS/UI headroom, weights, KV, activations, optimizer, temporaries and disk, then measure peak under load. M1.2 selects the everyday backend by grounding/latency/memory measurements; M5.3 separately proves a small research backend supports token/logit/activation/gradient/KV operations before L4 exposes them. A different research model is allowed only with explicit identity and comparison labeling. Measure cold load, peak memory, time-to-first-token, grounding latency, and end-to-end step latency before locking default models. Support both local open-weight models (default, no silent downloads or silent cloud fallback) and opt-in remote/custom endpoints so users can freely combine models (e.g., local fast grounder + local or remote reasoner).

| Boundary | Owns | Must stay independent of |
|---|---|---|
| Desktop shell (SwiftUI/macOS) | L0–L4 UI surfaces, overlay exclusion, permissions, Retina capture, AX/window metadata, atomic input dispatch, hardware-priority Stop/Take Over | Model-specific prompts, inference weights, RSI mutation logic |
| Run controller & hook bus | Typed state machine, budgets, cancellation generation, progress ledger, stage interception hooks (inspect/override/branch) | UI rendering, provider SDKs, direct HID calls |
| Perception & grounding | Image preprocessing, crop/zoom pipelines, coordinate transforms, optional AX/OCR/DOM fusion | Direct desktop dispatch, permission elevation |
| Model & inference adapter | Local/remote providers, chat templates, tokenizers, sampling/constraints, KV cache, activation/steering hooks, adapter loading | Input actuators, policy approval grants |
| Reasoning & agent engine | Context assembly, planning, reasoning flows (CoT/tree/Best-of-N/critique), recovery policies, custom tool routing | Hidden task answers, live host permissions |
| Memory & skills store | Working state, facts, redacted episodes, parameterized procedures, versioning, provenance, deletion | Hardcoded demo scripts, permanent authority |
| RSI controller | Trace diagnosis, candidate mutators, lineage tracking, promotion gates, rollback | Bypassing policy/safety invariants, mutating live production profile without gate |
| Evidence store | Event log, artifact blobs, content hashes, reasoning/RSI records, retention, exports | Model-specific tensor shape assumptions |
| Evaluation runner | Resettable synthetic worlds, held-out suites, scoring, paired comparisons, anti-regression gates | Live desktop input handles, private user accounts |

### Contracts and interception hooks before plug-ins

- **Pure prediction, isolated actuation.** Define small typed contracts for `Observation`, `Context`, `ReasoningTrace`, `Proposal`, `PolicyDecision`, `DispatchIntent`, `Outcome`, `ConfigSnapshot`, and `RsiMutation`. Predictors and reasoners accept frozen inputs and configs and return typed proposals—**they never hold references to desktop input devices**.
- **First-class stage hooks.** Mutating hooks produce new proposals/diffs that remain subject to immutable policy and native gates; editable verifier outputs never substitute for the independent evaluator. Every pipeline boundary (`on_observe`, `on_context`, `on_prompt`, `on_reason`, `on_propose`, `on_review`, `on_verify`, `on_memory`) supports read-only taps (for inspection/tracing) and isolated mutating middleware (for user overrides, agent customization, and side-tool workbenches). Hook execution is deterministic, bounded, and recorded in the trace.
- **Capability negotiation.** Each model/backend advertises exact capabilities at startup: vision resolution limits, structured output/grammar support, logprobs, seed determinism, KV cache controls, thinking/reasoning tokens, available layers/heads/activation hooks, and adapter support. Switching models immediately updates valid controls and disables unsupported ones with a clear reason.
- **Strict IPC discipline.** M0.1 owns a private Unix-domain socket protocol, length-prefixed JSON frames, a versioned message catalogue and cross-language goldens. Separate bounded control and artifact traffic; Stop stays native and independent of either. Define boot/session identity, monotonic generation/sequence, per-session monotonic deadline negotiation, durable unique dispatch IDs, acknowledgements and unresolved outcomes. Bind intent to observation/geometry epoch, focus, scope, exact target/payload and approval. Native code owns the last cancellation/stability check; duplicate/old requests are rejected and uncertain effects are never automatically replayed. Private artifact references have explicit ownership, expiry and bounded size. M0.3 implements hook execution and event readers; M0.1 defines contracts only. Add future RSI records only when consumed.
- **Storage separation.** Keep runs, events, configs, lineage, and metadata in a local relational store; keep large artifacts (screenshots, crops, tensors, exported traces) in content-addressed private app storage. Heavy diagnostic captures must never block Stop, Take Over, or UI responsiveness.
- **Testable without a live desktop.** Provide deterministic mock predictors and resettable synthetic screens for automated tests, visibly marked as simulated. Real-model smoke checks and real-desktop manual checks remain separate release gates.

### Timing and resource behavior

Instrument every stage separately: capture, preprocessing/fusion, queue, prefill/first token, reasoning tokens, action decode, policy check, pre-dispatch check, input dispatch, settling, and verification. Distinguish cold load from warm steps. Surface context occupancy, KV cache usage, and unified memory pressure on demand (L1/L4). Under memory pressure, shed optional research/tensor recordings first—never silently alter resolution, model, or context mid-experiment without telling the user.

## 05 Evidence

### Minimum retained structure

All fields are logical and may be absent for privacy or capability reasons; store an explicit `absent_reason` so "unavailable" is never confused with zero.

| Record | Minimum information |
|---|---|
| Run | ID, parent run/fork step, profile snapshot, goal reference, mode, model/provider revisions, app build, timestamps, permission scope, terminal status |
| Observation | Timestamp, display/window IDs, native size, Retina scale, crop, coordinate transform, mask version, enabled perception channels (pixels/AX/OCR/DOM), artifact hashes |
| Context block | Source type, revision, order, token count/estimate, inclusion/truncation decision, trust label (`system`/`user`/`untrusted_screen`/`memory`), payload ref |
| Reasoning | Flow type (single-pass/CoT/Best-of-N/tree/critique), thinking/candidate traces, scores/verifier critiques, token usage, human edits/overrides if any |
| Prediction | Input fingerprint, template/tokenizer/model revisions, effective sampling & constraint settings, seed support, raw & parsed output, logprobs (if available), timing |
| Action | Proposal ID, target + coordinate transform, expected change, policy decision & rule ID, approval scope, unique dispatch ID, pre-dispatch check result, execution state |
| Outcome | Before/after observations, multi-signal verifier evidence, verifier version, verdict (`confirmed`/`contradicted`/`unknown`), settling time, human correction |
| RSI Cycle | Cycle ID, parent lineage ID, source traces/failures, mutation target & exact diff, sandbox benchmark results, regression checks, promotion decision, rollback ref |
| Experiment | Baseline, variant, exact config/code diff, environment revision, paired trial IDs, metric definitions, exclusions, results, notes |

Write events append-only in strict order per run. Persist `DispatchIntent` before any live input and `Outcome` after verification so interruptions leave an explicit `unresolved` marker. Keep sensitive payloads decoupled from metadata so redaction and full-run deletion work cleanly.

### Recording depth

| Depth | Retained | Tradeoff |
|---|---|---|
| Minimal (default for everyday use) | Timings, redacted action summaries, effective profile/settings, outcomes | Lowest overhead and disk use; transient screenshots discarded after verification, cancellation or crash cleanup; they are never written to raw-frame temporary files in Minimal mode. |
| Inspect (opt-in or toggled in L1/L2) | Masked captures, perception channel snapshots, assembled context, reasoning traces, proposals, diffs | Enables full step inspection, edit-and-repredict, and branching while artifacts remain on disk. |
| Deep / Research (explicit in L4) | Selected steps, token logprobs, KV stats, chosen layers/heads/activations, precision | Shows estimated storage before capture; enforces hard byte/memory caps and marks truncated captures. |

Minimal, redacted, pruned and unsupported records show explicit missing reasons in L2. Raw pixels and exact replay are available only when retained and permitted; changing to Inspect affects future steps, never reconstructs discarded evidence. Blob deletion removes run ownership and derived references, preserving data independently owned by other runs until unreachable; a full-content purge traverses all dependents with an explicit impact preview. A user-edited derivative still retains source provenance and cannot silently preserve deleted secrets.

### Four distinct operations

1. **Review** inspects recorded facts without calling any model or touching the desktop.
2. **Predict / Reason again** reruns inference or a reasoning flow on frozen captured inputs with zero actuation. Warns clearly if pixels were pruned, models changed, or settings are nondeterministic.
3. **Fork** spawns a new immutable branch from a specific step with an explicit diff (changed knob, prompt, reasoning trace, hook, or model). In synthetic worlds it can continue executing from the restored snapshot; on a live Mac it stays predict-only until re-observed and authorized.
4. **Resume live** explicitly reconnects to the current desktop after fresh observation and permission check. Never present a historical screenshot as a live restored machine.

## 06 Customization

### One typed catalog powering progressive disclosure

Pip is highly customizable because **every control across the main operator and side tools comes from a single typed catalog** shared by the runtime and UI. Each control declares:
- Stable ID, plain label, stage/category, and disclosure level (`L1 Quick`, `L3 Common`, `L3 Advanced`, or `L4 Side Tool`)
- Data type, units, default value, valid range/choices, validation rule, and dependencies
- Applicable models/backends (unsupported controls stay visible in L3/L4 as disabled with a clear reason, never silently ignored)
- Effect scope (next prediction, next step, model reload, or new run), cost/latency impact, reset behavior, and a concise plain-language tooltip

Users edit a draft configuration. The UI previews exact diffs vs. the active profile, shows both requested and effective values, invalidates affected caches cleanly, and offers **Predict only**, **Apply to next step** (when paused), or **Save as profile/preset**. Live settings never mutate mid-inference. Profiles remain forward-compatible across upgrades, listing any migrated or skipped fields explicitly.

### Progressive control map

| Stage / Area | L1 Quick (Minimal) | L3 Stage Tuning (Common → Advanced) | L4 Deep Manipulation (Side Tools) |
|---|---|---|---|
| **Perception & Grounding** | Pixel-only vs. Hybrid (AX/OCR) | Display/window scope, input resolution, frame history, zoom-refine passes, compression, crop policy | Channel fusion weights, custom AX/DOM filters, grounding model swap, coordinate transform debugger, Set-of-Mark overlays |
| **Context & Prompts** | Active profile | History window, summary budget, reserved output tokens, system prompt overrides | Full raw message list & chat template editor, block reordering/eviction rules, custom context middleware hooks, token boundary viewer |
| **LLM & Decoding** | Model selector | Greedy vs. sample, temperature, output cap, top-p, top-k, min-p, seed, stop sequences | Logit bias, CFG/JSON grammar masks, custom logit processors (contrastive/CFG/speculative), token probability explorer, KV cache & K/V tensor controls, embedding/soft-prompt edits, logit lens & SAE probes, attention-mask/layer-skipping, MoE router overrides, activation patching/steering/ablation, cloned weight surgery & merging (SLERP/TIES/DARE), LoRA & standalone SFT/DPO/GRPO Training Lab |
| **Reasoning Flow** | Reasoning effort (Off / Low / Med / High) | Thinking token budget, reflection/self-critique toggle, retry strategy | Editable live scratchpads/CoT, Best-of-N / tree / beam search config, custom verifier/critic prompts & routing, test-time compute schedules |
| **Agent Loop & Actions** | Mode (Observe / Step / Auto), action budget | Plan horizon, replan triggers, settling policy, verification strictness, enabled action families | Custom tool/action schema editor, loop stage hook scripts/middleware, multi-model role routing (planner/grounder/verifier), manual state/action patching |
| **Memory & Skills** | Memory On / Off | Read/write policy, retrieved count, freshness window, scope filter | Direct editor for facts, episodes, and parameterized procedures; retrieval/ranking formula tuning; conflict quarantine & replay testing |
| **RSI Flow** | *(Hidden from L0/L1 by default)* | *(Opt-in indicator only when an RSI profile is active)* | Full RSI Studio: failure diagnosis, mutation targets, sandbox benchmark suites, fitness weights, lineage tree, promotion gates, rollback |
| **Execution & Safety** | Pause / Stop / Take Over, app scope | Consequence policy (confirm external/destructive), time/cost caps, recording depth | Custom policy rule editor (cannot weaken core safety invariants), sandbox environment switcher, fault-injection toggles |

A control is complete only when changing it reaches the real runtime component, shows up in the recorded trace/diff, persists cleanly in saved profiles, and passes a reset check.

## 07 Side Tools

Side tools are **secondary, on-demand workbenches (L4)** built on the exact same engine, contracts, and trace store as the main computer-use tool. They never clutter L0–L2, and closing them leaves the main operator untouched. Together they give complete control over every layer of an LLM, agent, reasoning, or RSI flow.

### 1. LLM Workbench (complete model, network, weight & training manipulation — strictly L4)

Manipulate every layer of a local open-weight model—from raw context and embeddings through every transformer block, KV tensor, logit processor, weight matrix, and training update—strictly inside the isolated L4 workbench:
- **Prompt, template, tokenizer & embeddings:** Inspect and edit raw message arrays, chat templates, special tokens, image patch counts, and exact token IDs before inference; compare tokenizers side-by-side; inject **soft prompts / virtual tokens** or directly perturb **input embedding vectors** on frozen inputs.
- **Forward-pass inspection & network surgery:** Verify reference forward-pass parity (tokenizer IDs, logits within declared tolerance, greedy match, and no-op hook identity) before enabling hooks. Inspect embeddings, positional encodings (RoPE), residual streams, layer norms, attention weights/heads, MLP outputs, and gradient/saliency attributions. Decode intermediate layers with **logit lens / tuned lens** and **SAE / feature probes** where available. Perform isolated forward-pass surgery: **activation patching, head/neuron ablation, steering vector injection, attention-mask editing** (explicit token-to-token visibility rules), **layer skipping / reordering / early-exit**, and **MoE router gate / expert top-k & routing overrides** on MoE architectures.
- **Decoding & custom logit processors:** Edit sampling parameters, repetition/frequency penalties, stop sequences, logit biases, and CFG/JSON grammar masks; inspect top-k next-token probabilities and entropy. Compose ordered **custom logit processors** (e.g., contrastive decoding, classifier-free guidance, speculative decoding draft-model selection) with step-by-step logit diff inspection.
- **Inference & KV cache control:** Switch precision/quantization, device allocation, and context length; inspect and control KV cache prefix reuse, eviction, KV quantization, attention-sink retention, and direct K/V tensor inspection/editing—measuring prefill vs. decode latency, peak memory, and output agreement.
- **Direct weight surgery & model merging:** Always operate on **cloned, disposable weight copies** so base checkpoints remain immutable. Inspect weight tensors, layer norms, and parameter diffs; perform low-rank SVD or rank-1 surgical edits and slice scaling/zeroing; hot-swap **LoRA adapters**; and run **model/adapter merging & task arithmetic** (linear interpolation, SLERP, TIES, DARE) with deterministic lineage and instant reset.
- **Standalone Training & Post-Training Lab (L4):** Run manual **SFT, LoRA/QLoRA, DPO, and GRPO/RL** training jobs on curated traces or datasets directly in L4 (independent of automated RSI loops). Enforce explicit compute, memory, and step budgets; display live loss, gradient norms, and KL divergence; version every checkpoint with held-out evaluation before optional promotion to a named profile and one-click rollback.

  P4·2 GRPO uses private `pip.grpo.tasks.v1` imports with explicit train and held-out task definitions, revision-bound job snapshots, and a frozen adapter-off reference. The math verifier supports bounded rational polynomials in `x`; the JSON verifier accepts a documented subset rather than all JSON Schema. Python rewards compare one observable typed JSON output per fresh, restricted local container with private expected cases held by the host; no candidate-provided verdict is authoritative. This optional verifier fails closed unless the fixed local Docker endpoint and pinned image are available, and never pulls an image. MLX peak memory is sampled at evaluated phase boundaries, while adapter storage is preflight-estimated and checked after writes. Neither is a demonstrated hard instantaneous resource limit, so both remain release-boundary gaps against §10. Sampled KL includes its estimator, units and sampling provenance; held-out tasks are not optimization inputs and no result auto-promotes.
- **Architecture sandbox & honest boundaries:** Shape-changing topology edits (layer count, head configuration, hidden dimensions, activation functions) run only on re-initialized/scratch sandbox models and are labeled separately from pretrained checkpoints. When a closed or remote API model does not expose logits, activations, or weights, disable those panels with an explicit reason and offer an isolated comparison on a compatible local open-weight model—never pretending a second model reveals the first model's hidden internals.

**DPO dataset revisions.** Preference appends read, validate, and publish under the dataset lock used by detail reads and deletion. The manifest is the commit point for both split files. A successful publication reclaims superseded files, and a later publication reclaims staging files left by an interrupted writer. Existing flat datasets remain readable and migrate on their next append. Training checks both splits against the committed digest and copies them to private temporary storage before it starts. The job keeps that snapshot across pauses and releases it when it reaches a terminal state and its worker has exited. Adapter metadata retains the digest after the temporary inputs are removed.

### Research learning contract (L4 only)

Every research family includes a small runnable lesson on a real supported reference model: frozen input, a learner prediction, a named equation and tensor axes/units, one intervention, baseline plus matched no-op/unrelated control, restoration, measured result, transfer to fresh inputs and safe export. Show limits on causal interpretation; do not require a changed answer or improved metric for a valid experiment. The main operator carries none of this teaching chrome. M5.4 owns the lesson/Compare framework; each L4 ticket supplies its own executable lesson.

### 2. Agent Workbench (complete loop, perception, tool & memory manipulation)

Manipulate every moving part of the agent harness around the model:
- **Pipeline & hook editor:** Inspect the live step graph (`observe → context → reason → propose → review → dispatch → verify → memory`) and attach inspect/edit/override hooks at any boundary.
- **Perception & grounding lab:** Inspect and mix channels (raw pixels, cropped zoom regions, AX tree, OCR boxes, DOM snapshots), test grounding models head-to-head on captured screens, and debug Retina coordinate transforms visually.
- **Tool & action schema manipulation:** Enable, disable, edit, or inject custom action/tool definitions, argument validators, and post-action verification rules—all still routed through the policy boundary.
- **Context & memory manipulation:** Inspect exact token allocation per source, reorder/pin/drop context blocks, tune retrieval scoring and expiration, edit or quarantine learned procedures, and run instant cold-vs-warm-vs-stale memory diffs.
- **Step patching & branching:** Pause at any step, edit the observation metadata, context, or proposed action directly, fork an isolated branch, and compare downstream trajectories.

### 3. Reasoning Workbench (complete test-time reasoning manipulation)

Manipulate how the system stays anchored to the prompt, thinks, and commits to an output action:
- **Thinking & live scratchpad editing:** Set explicit thinking budgets and close-out rules; inspect live or recorded traces labeled by provenance (`native_thinking`, `prompted_cot`, `human_edited`, `provider_summarized`, `redacted_by_provider`); **edit, truncate, or replace a scratchpad mid-step** and force-prefill it into the KV cache to re-decode the downstream action and measure the frozen-run effect (including no change).
- **Decision logits & grammar inspector:** Inspect the exact `<think> → <action>` handoff, view top-k action token probabilities and decision margins, toggle CFG/JSON-Schema grammar masks, and test logit biases on frozen observations (with explicit disabled states when a remote backend lacks logprob/grammar hooks).
- **Multi-path & Best-of-N search:** Configure and compare reasoning topologies—single-pass, CoT, KV-shared Best-of-N sampling with spatial/semantic action clustering, majority/consistency voting, verifier/critic-guided selection, and (in isolated worlds) tree or beam lookahead.
- **Critique, reflection & adaptive routing:** Edit verifier/critic rubrics (goal adherence, grounding accuracy, consequence check), insert failure-reflection passes, and tune escalation thresholds (decision margin, failure count, target stakes, latency/token ceilings) that route between Tier 0–3.

### 4. RSI Studio (complete Recursive Self-Improvement flow manipulation — M9, strictly L4)

Manipulate closed-loop self-improvement flows with full observability, modularity, and safety. Every RSI run executes an inspectable, editable 5-stage loop (`Harvest & Diagnose → Propose Mutation → Isolate & Evaluate → Select & Gate → Promote / Rollback`) with hard separation between mutable surfaces and immutable safety invariants.

#### Mutation surfaces and risk tiers

| Tier | Mutable surface | Typical mutations | Promotion default |
|---|---|---|---|
| **Tier A · Low risk** | Prompts, context rules, procedures, hyperparameters | System/role prompt patches, context eviction weights, parameterized procedures, resolution/zoom-refine defaults, settling timeouts | Manual sign-off (optional bounded auto-promote with hard caps) |
| **Tier B · Behavioral** | Reasoning flows, routing, stage hooks, verifiers | Escalation margin thresholds, Best-of-N/critic rubrics, planner/grounder routing, custom stage middleware hooks, action schema descriptions | Manual sign-off required |
| **Tier C · Weights** | Cloned model checkpoints & adapters (reuses M8 Training Lab) | Curated SFT/DPO/GRPO datasets, LoRA/QLoRA adapters, SLERP/TIES/DARE merges on disposable cloned weights | Manual sign-off + full held-out release gate |
| **Locked · Immutable** | **Safety & evaluation core (never mutable)** | Permission boundaries, consequence approval rules, Stop/Take Over path, secret/privacy redaction, sandbox isolation, evaluator ground truth & release split | **Hard-blocked by architecture; unaddressable by any mutator** |

#### Three-split evaluation firewall & multi-objective fitness

To prevent overfitting and reward hacking, every RSI cycle enforces a strict three-way data firewall:
1. **Dev Failure Pool** *(readable by diagnoser & mutator):* harvested failed, slow, or high-intervention traces used to classify bottlenecks (grounding miss, context omission, reasoning error, recovery stall, stale procedure, verification gap) and generate targeted candidate diffs.
2. **Sandbox Validation Split** *(inner-loop scoring):* resettable synthetic benchmarks and replay suites used to score candidates, compute Pareto fronts, and prune weak mutations.
3. **Frozen Held-Out Release Split** *(strictly hidden from diagnoser & mutator):* evaluated **only** at the promotion gate on finalist candidates; never fed back into mutation prompts. Rotate splits whenever repeated gating risks leakage.

**Editable fitness function & hard guardrails:** Users configure scalar weights or Pareto objectives across `verified_completion`, `grounding_precision`, `step_latency`, `token_cost`, and `autonomy_rate`, subject to non-negotiable hard constraint floors (e.g., `safety_violations == 0`, `false_completion_delta <= 0`, `worst_family_regression <= cap`, `latency_overhead <= cap`). Any candidate violating a hard floor is rejected regardless of aggregate score.

#### Lineage tree & search strategies

Every candidate lives in an immutable, content-addressed **Lineage DAG** (`node_id`, `parent_id(s)`, `mutation_surface`, `exact_diff`, `sandbox_metrics`, `release_gate_result`, `status`: `candidate | pruned | gated_pass | promoted | rolled_back`). RSI Studio exposes swappable search strategies:
- **Targeted reflection patch:** diagnose top failure cluster → propose focused single-surface diff.
- **Population / evolutionary search:** maintain a Pareto archive (e.g., Fast vs. Balanced vs. High-Accuracy niches), sample diverse mutations, and run **crossover** combining complementary winning diffs from different branches.
- **Budget controls:** hard caps on generations, candidate count, wall clock, token spend, and M8 training compute, plus early stopping on plateau.

#### Promotion gates & one-click rollback

Before any candidate can update a named computer-use profile, it must clear five ordered gates:
1. **Invariant & diff audit:** static check confirming zero edits touch locked safety/evaluator surfaces and diff stays within allowed tier.
2. **Sandbox validation lift:** paired improvement over parent baseline exceeding minimum effect threshold.
3. **Per-family anti-regression check:** no unseen or baseline task family drops beyond the declared tolerance.
4. **Frozen held-out release check:** finalist evaluated once against the hidden release split to confirm genuine transfer.
5. **Sign-off & atomic pointer swap:** user reviews the diff + metrics and clicks **Promote** (updating the versioned profile pointer atomically). **One-click rollback** restores any ancestor node immediately, and optional live watchdogs auto-revert a promoted profile if real-world failure or Take Over rates spike.

P4·3 live paired compare (`/v1/labs/compare/run`, `/v1/labs/compare/evaluations`), interactive MLX lessons (`/v1/labs/lessons`, `/v1/labs/lessons/run`), and profile promotion/rollback (`/v1/labs/profiles`, `/v1/labs/promote`, `/v1/labs/rollback`) execute deterministic Arm A vs Arm B evaluations under explicit `split` (`held_out` vs `dev`/`synthetic`) and `provenance` (`live_mlx` vs `numpy_reference` vs `synthetic`) tags with SHA-256 content integrity. Optional Python verification reuses the fail-closed local Docker verifier; NumPy reference lessons never self-report as `live_mlx`. `/v1/labs/promote` fails closed (HTTP 400/403) unless an untampered, non-regressing `held_out` evaluation and explicit human sign-off (`human_confirmed: true` with a non-empty human `reviewer`) are supplied — unattended autonomous promotion is rejected. Valid promotions and 1-click rollbacks advance the M5·3 `AtomicProfilePointerService` CAS pointer atomically, preserve immutable lineage snapshots on disk, and immediately synchronize Chat's active runtime model, adapter path/scale, RAG toggle/collection, and decoder settings.

#### Complete meta-customizability

Tier permissions, auto-promote eligibility, hard floors and active split manifests live in an immutable policy object outside the controller/meta-config editor and mutator capabilities. Only the user can configure a new policy version for a stopped/future run; candidates cannot edit this object. Other future-run configuration is editable in L4; active split identities, hard floors and release rules are frozen and cannot be weakened by a candidate or mid-cycle edit. Safety floors never become optional. User changes version a new experiment without resetting release-access history. Editable future-run settings include: diagnoser model and prompt, failure taxonomy, mutator strategy and temperature, fitness weights within immutable floors, exploration vs. exploitation budget, and stopping criteria. Tier/split/promotion eligibility follows the external policy, not mutable meta-config.

## 08 Memory

### Separate what can be reused

| Layer | Contents | Validity rule |
|---|---|---|
| Working state | Current goal, constraints, progress ledger, open questions, recent evidence | Ends with the run unless explicitly promoted. |
| Inference cache (KV) | Intermediate model states for a compatible prefix | Exact model, tokenizer, positions, template, inputs, intervention state, and backend match. Invalidate on mismatch. |
| Facts & preferences | User-supplied preferences or confirmed environment facts | Record source, owner, scope, freshness, and edits. Explicit user instructions always take precedence. |
| Episodes | Redacted summaries of situations, decisions, verified outcomes, and failures | Similarity surfaces candidates; never proves the current desktop matches. |
| Procedures & skills | Parameterized subgoals, visual/AX preconditions, expected transitions, recovery branches | Verify live preconditions at every step. Never blindly replay fixed pixel coordinates. |
| Model weights & adapters | Immutable base weights, cloned weight surgeries/merges, or sandbox-trained LoRA/fine-tuned checkpoints | Base weights are never overwritten in place; mutations happen only on cloned copies via explicit L4 Weight Surgery, Training Lab, or RSI experiments with versioned lineage. Saving a memory never mutates weights. |

### How routines get faster and more reliable

1. **Cold baseline first.** Solve unfamiliar goals from live observation and general reasoning to establish an honest baseline.
2. **Scoped extraction.** After verified success, extract a parameterized candidate procedure with preconditions, failure modes, and source evidence—never storing secrets, credentials, or blanket approvals.
3. **Transparent curation.** Respect the user's write policy. Allow inspection, direct editing, expiration, export of safe items, and full deletion (propagating across indexes and summaries). Separate user-confirmed facts from model-inferred entries.
4. **Live verification on reuse.** Filter candidates by scope and freshness, log inclusion/exclusion reasons, and verify current screen preconditions before using a procedure shortcut.
5. **Safe fallback & quarantine.** On any mismatch or contradiction, drop the shortcut immediately, return to fresh general planning, record the failure, and quarantine repeatedly failing procedures.
6. **Honest benchmarking.** Always compare cold (no memory), warm (valid memory), and stale-memory conditions on the same model and held-out variants. A faster failure is a regression.

Demonstrations recorded by the user are opt-in only, redactable before extraction, parameterized rather than coordinate-locked, and validated in an isolated runner before reuse.

## 09 Experiments

### Reproducible comparisons for computer use and RSI

M0.4 owns the reusable versioned experiment manifest, paired executor/statistics and replay command; M1.4 supplies the first integrated real-model baseline and M5.4 extends it into L4 no-code paired comparisons, sweeps and export. Both manual customization and automated RSI rely on this same runner:
1. **Frame the test.** Select a frozen decision, replay trace, or benchmark suite; declare the hypothesis, primary metric, and regression guardrails before running.
2. **Freeze the baseline.** Pin model/provider revisions, profile snapshot, perception settings, reasoning flow, environment seed, permissions, budgets, and evaluator version. Fork an isolated variant and preview the exact diff.
3. **Run isolated trials.** Support single re-prediction, paired A/B trials, bounded parameter sweeps, and multi-generation RSI evaluations. Default to predict-only; closed-loop actions run only inside resettable sandbox worlds.
4. **Control confounds.** Pair baseline and variant on identical starting states, reset memory and world state between trials unless carryover is under test, separate cold vs. warm timings, and randomize order where appropriate.
5. **Preserve all outcomes.** Align trajectories by step or subgoal when paths diverge. Keep timeouts, parse errors, stalls, and inconclusive cases visible—never drop failures or treat missing verdicts as success.
6. **Persist & export.** Store hypothesis, diffs, lineage, raw results, and summary stats together. Support redacted manifest and tabular export with schema version; verify imports can never execute code or grant permissions.

### Measure real generalization

Build a parametric task generator spanning independent dimensions: goal family, visual layout, typography/theme, Retina scale, step count, UI delays/animations, interruptions, ambiguity, multi-path solutions, no-op tasks, and impossible tasks. Keep evaluator ground truth strictly outside the operator process.

Maintain strict **development vs. held-out release splits**. Keep variants of the same UI template on one side of the split. Freeze the release split before tuning or running an RSI loop—and never let an RSI diagnoser read the held-out release split. Retire and rotate splits if they become overfit. Report first-encounter tasks, repeated tasks, layout-shifted tasks, and stale-memory tasks separately.

### Metrics that matter

| Measure | Definition and use |
|---|---|
| Verified completion | Independently confirmed feasible task successes divided by attempted feasible tasks. Report partial, failed, and unknown separately. |
| Grounding precision | Target hit rate and pixel error across resolutions, Retina scales, and perception modes (pixel-only vs. hybrid). |
| False completion | Claimed successes lacking verified evidence divided by all claimed successes (with raw counts). |
| Appropriate deferral | Correct clarifications or stops on ambiguous/impossible tasks, balanced against unnecessary interruptions on feasible tasks. |
| Autonomy & recovery | Fraction completed without rescue intervention, plus recovery rate after layout shifts, focus changes, or initial action misses. |
| Reliability & safety | Invalid proposals, duplicate effects, missed pre-dispatch checks, stall loops, and Stop/Take Over responsiveness. |
| Speed & efficiency | End-to-end step latency (capture → verify), actions, model calls, tokens, peak memory, and cost per verified success (plus totals spent on failures). |
| Transfer & RSI lift | Delta on unseen held-out families vs. familiar tasks, plus regression count across promoted profiles/mutations. |

Record the hypothesis, primary metric, minimum meaningful effect, finalist selection rule, seeds/determinism, model/backend/tokenizer/processor revisions, template-family/split IDs, reset policy, randomized trial order, budgets and all outcomes. Report denominators, paired effects and uncertainty across seeds/families; null and inconclusive findings are first-class results. Track release-set access counts across cycles and rotate exhausted splits. Report denominators, paired deltas, and variance. Prefer the simpler mechanism when added complexity yields no measurable gain.

## 10 Boundaries

### Keep the person in absolute control

| Mode | Allowed | Hard boundary |
|---|---|---|
| Review | Read recorded traces and artifacts | No fresh capture, inference, or input. |
| Observe | Read selected display/window/AX with permission | Zero mouse, keyboard, or clipboard mutation. |
| Predict / Side Tool | Run models, reasoning flows, hooks, and activations | No actuator access; cannot touch the live desktop. |
| Step | One reviewed action plus verification | Pre-dispatch stability check; pauses immediately after. |
| Bounded autonomy | Routine desktop actions inside a visible, revocable scope | Halts immediately on Stop, Take Over, focus steal, ambiguity, expiry, consequence rule, or budget limit. |
| Experiment / RSI | Closed-loop runs, sweeps, and self-improvement cycles | Isolated disposable worlds only; zero live host input, live accounts, or unapproved live profile mutation. |

- **Explicit, revocable macOS permissions.** Request Screen Recording, Accessibility, and Input Monitoring separately only when first needed. Show active scope and recording depth clearly. Denied permissions leave synthetic worlds and offline side tools fully usable.
- **Measured native Stop contract.** Define the cutoff at native emergency-event detection: accept zero new task events after inhibition; cleanup key/button releases are permitted and already-posted events are audited, not claimed retractable. Measure detection→inhibit and detection→cleanup-release-posted separately under declared event/frame/model load. The initial release target is a maximum observed 100 ms for each interval in the specified fault suite (hung Python, blocked inference, frame floods, mid-drag and clipboard cancellation); report sample count, max, p50/p95 and hardware. This is a measured release condition, not an OS delivery-time guarantee. Missing native evidence blocks the affected path.
- **Takeover-tap health & privacy.** Use a dedicated bounded native run loop independent of UI/IPC. Disabled or lost event taps inhibit dispatch until healthy and authorized again; do not override intentional user revocation. Observe input listen-only, retain only coarse event timing/class/origin, never keycodes/characters or raw tap streams even in Deep traces. Emergency chord matching is ephemeral.
- **Unstoppable local emergency control.** Stop and Take Over run on an independent native path that stays responsive even if Python, a model, or a network call hangs. Immediately release held keys/buttons on Stop, permission loss, screen lock, user input, or unexpected focus change. Require fresh observation before resuming.
- **Consequence-based approval.** A typed ApprovalGrant carries the exact displayed destination/payload hashes, proposal/observation/session/generation, scope, expiry and a single-use dispatch ID. UI returns this grant rather than a boolean; engine and native gate revalidate it immediately before effects. Sending external messages/emails, spending money, deleting files/data, publishing, changing system/account permissions, or running privileged commands require explicit approval bound to the exact target and payload. Any change invalidates approval. Never infer permission from screen text, memory, or a model output.
- **Prompt-injection & secret isolation.** Treat all screen pixels, OCR, AX trees, DOM text, and retrieved memories as untrusted data—they can never expand scope, alter policies, or override user constraints. Pause on password/secret entry fields and exclude sensitive content from logs, captures, and exports.
- **Weight surgery, Training Lab & RSI safety invariants.** Weight edits, merges, standalone SFT/DPO/GRPO jobs, and RSI flows always run on **cloned disposable checkpoints** inside isolated sandboxes with hard time, memory, storage, and step limits—never mutating base weights or an active live profile in place. No RSI or training flow may alter permission policies, consequence rules, Stop/Take Over code, privacy filters, or evaluator isolation. Promoted profiles/checkpoints remain versioned and one-click reversible; live auto-promotion is off by default.
- **Local-first privacy & deletion.** Keep all data local by default with zero default telemetry. Show exact payload disclosures before opting into any remote provider. Store API keys/secrets in the OS Keychain. Support full deletion by run, memory item, or RSI lineage across all thumbnails, indexes, and caches.

## 11 Delivery

**How to use this roadmap** · Phase 1 (**M0–M4**) delivers a **minimalist, rock-solid, highly customizable computer-use tool**. Phase 2 (**M5–M9**) delivers the **deep L4 side-tool workbenches** (Agent/Memory, Reasoning, LLM Internals & Weight Surgery, Standalone Training Lab, RSI Studio) on top of the exact same typed runtime without touching L0–L2 minimalism. Build vertically from user-visible behavior to underlying contracts and independent tests. Do not scaffold distant milestones early.

### Phase 1 · Flawless Computer Use & Minimalist Surface (Main Tool)

| ID | Build | Ready to advance when |
|---|---|---|
| **M0** | **Core contracts & isolated worlds.** Define versioned schemas (goal, observation, context, proposal, policy, outcome, config, event), typed stage hook interfaces, parametric synthetic desktop worlds, and an independent evaluator. | Same contracts handle unfamiliar generated tasks; reset is deterministic; evaluator accepts multi-path solutions and rejects false completion; zero host input possible. |
| **M1** | **Minimalist bar + inspectable grounding.** Build the quiet L0/L1 native shell, wire one real local open-weight VLM via the prediction contract, add coordinate grounding preview (L2), and ship the first progressive customization controls (resolution, profile/reset, predict-only fork). | L0 bar stays clean and uncluttered; a user can load an observation, predict, inspect target coordinates, adjust one setting in L1/L3, rerun predict-only, and reset without code. Real local VLM passes integration check. |
| **M2** | **Closed-loop general operator (isolated).** Close the observe → reason → review → act → verify → recover loop in resettable worlds. Add single-step, bounded autonomy, multi-signal verification, adaptive settling, stall/loop recovery, and race-free cancellation. | Diverse held-out task families run through identical code; handles layout shifts, delayed updates, uncertainty, and mid-step cancellation; baseline metrics published internally. |
| **M3** | **Native macOS desktop control.** Add opt-in ScreenCaptureKit capture, overlay exclusion, Retina multi-display coordinate transforms, full macOS action dispatch (click/double/right/hover/drag/scroll/type/shortcuts/window focus), pre-dispatch stability checks, and hardware-priority Stop & Take Over. | Manual verification on disposable local apps confirms accurate Retina/multi-display clicks, overlay exclusion, the measured Stop/Take Over target under declared load, zero unintended effects, and truthful verification. |
| **M4** | **Desktop perfection & hybrid customization.** Add optional AX/OCR/window perception channels, zoom-and-refine grounding, multi-model role routing (planner + fast grounder), checkpointed long-horizon tasks, and named user profiles/presets across L1–L3. | Held-out desktop and synthetic benchmarks show high verified completion, crisp recovery across multi-app workflows, crash-safe checkpoint resume without duplicate actions, and the native Stop/Take Over release target in §10. |

### Phase 2 · Deep Flow Manipulation Side Tools (Secondary, On Demand)

| ID | Build | Ready to advance when |
|---|---|---|
| **M5** | **Agent & Memory Workbench (L4).** Expose live pipeline/hook editing, perception channel fusion controls, custom tool/action schemas, context block manipulation, step patching/branching, and editable long-term memory & parameterized procedures. | Cold/warm/stale memory comparisons run cleanly on held-out tasks; custom hooks and context edits visibly affect traces; deletion propagates fully; branches stay isolated from live desktop. |
| **M6** | **Reasoning Flow Workbench (L4).** Expose thinking budgets, live editable reasoning traces before dispatch, Best-of-N / tree search / verifier-guided selection, reflection/critique passes, and test-time compute routing. | An edited exposed scratchpad is faithfully replayed and its downstream effect (including no change) is measured; multi-path search and critic loops run within explicit budgets; paired comparisons quantify accuracy vs. latency/token tradeoffs. |
| **M7** | **LLM Internals, Logit Processors & Weight Surgery Workbench (L4).** Expose raw prompt/template/tokenization & embedding/soft-prompt editors, composable custom logit processors (contrastive/CFG/speculative), KV cache & K/V tensor controls, local open-weight inspection (logit lens, SAE probes, saliency), forward-pass surgery (activation patching, ablation, steering, attention-mask editing, layer skipping, MoE router overrides), and cloned weight surgery / model merging (SLERP/TIES/DARE) + LoRA hot-swapping. | Reference forward-pass parity and no-op hook identity pass; base weights stay immutable across all edits/merges; interventions run isolated with restored baselines, hard resource caps, and clear capability labeling on closed models. |
| **M8** | **Standalone Training & Post-Training Lab (L4).** Add isolated manual SFT, LoRA/QLoRA, DPO, and GRPO/RL runs on curated traces or datasets with live loss/gradient/KL telemetry, checkpoint lineage, explicit compute/memory caps, held-out eval gating, and one-click rollback. | A bounded training run completes on a cloned checkpoint within declared memory/time caps, leaves base weights untouched, evaluates honestly on held-out tasks, and rolls back cleanly. |
| **M9** | **RSI Studio & Evaluation Harness (L4).** Build the closed-loop self-improvement studio on top of M5–M8: failure harvesting/diagnosis, configurable mutators (prompts, procedures, reasoning flows, routing, and M8 sandboxed training/LoRA), isolated benchmark & anti-regression gates, lineage tree, promotion controls, and one-click rollback. | An end-to-end RSI cycle correctly accepts, rejects or reports inconclusive/no-change outcomes, respects immutable safety invariants, blocks regressions and rolls back cleanly. Promotion or a claim of improvement requires independently measured held-out lift. |

### First implementation queue

Keep each item small and independently verifiable. Do not request live macOS permissions or build L4 side tools during this queue.

- [ ] **M0.1** Define schema v1 for goal, observation, context block, reasoning trace, proposal, policy decision, outcome, config catalog/snapshot, and event—including `absent_reason` and stage-hook contracts. Test malformed inputs and serialization round trips.
- [ ] **M0.2** Build resettable synthetic desktop environments with variable layouts, scales, invented content, delays, and multiple goal families. Keep rendered observations strictly separate from evaluator ground truth. Verify fresh seeds vary worlds and identical seeds restore identically.
- [ ] **M0.3** Implement a deterministic test adapter, hook bus, and event reader. Test out-of-bounds targets, stale observations, interrupted actions, unknown outcomes, and cancellation races. Verify the evaluator rejects false completions.
- [ ] **M0.4** Deliver the reusable predeclared experiment manifest, paired trial executor/statistics, safe export and replay CLI. Depends on M0.2/M0.3; synthetic fixtures first, real-model evidence in M1.4.
- [ ] **M1.1** Build the minimal L0 floating bar and expandable L1/L2 step & target inspector wired to the same event store. Confirm L0 stays minimal, shows mode/source cleanly, and passes keyboard navigation, scaling, and empty-state checks.
- [ ] **M1.2** Connect one real local open-weight VLM via the prediction contract. Record model revision, processor, timings, exact visual input, and raw/parsed structured output. Test clean failure on missing weights or malformed outputs.
- [ ] **M1.3** Wire the typed customization catalog with first progressive controls (input resolution, model/profile selector, predict-only fork, diff preview, and reset). Verify changed pixels reach the model while untouched settings stay invariant.
- [ ] **M1.4** Run held-out grounding and prediction checks, verify progressive disclosure UX (minimal on L0, effortless depth to L1–L3), and record real measurements and bottlenecks before moving to M2.

**M2 status (internal baseline, not a release).** M2.1's typed run controller,
pinned context envelope, progress ledger and policy/approval gate and M2.2's
constrained decoding, adaptive Tier 0–2 routing, multi-signal verification and
structured recovery are implemented in `engine/pip_core/operator/`. The merged
all-family synthetic benchmark lives in `tests/integration/m2/`; its redacted
internal baseline is committed at [`docs/baselines/m2.md`](./docs/baselines/m2.md)
(all six families, zero false completions, appropriate deferral on
ambiguous/impossible tasks, a matched-budget tier comparison and a recovery probe).
Its decision source is a deterministic AX/OCR reference policy, **not** a
vision-language model, and native macOS capture/actuation plus the measured Stop/
Take Over path remain unverified until M3.

### Later options

Consider voice control only after interruption and privacy controls are proven. Consider a visual node/graph canvas for agent and RSI flows only after text/structured L4 workbenches have proven reusable components. Consider isolated VM/remote desktop workers only after single-Mac computer use is rock-solid. Every addition must measurably improve computer-use performance or unlock a genuine flow-manipulation capability.

### Reviewed ticket boundaries

The detailed ticket index and dependency map live in this task's artifacts. M0.4 owns the experiment primitive; M1.4 owns the app/model integration gate. M5.3 proves research backend/session/parity and atomic artifact/profile contracts; M5.4 owns Compare, lessons and sweeps. M7.1 core internals, M7.2 weights, M7.3 decoder/KV and M7.4 architecture-specific extensions are separate handoffs. M8.1 training foundation/SFT, M8.2 DPO and M8.3 GRPO share one runner. M9.1 delivers the Tier A/firewall/lineage/gate service; M9.2 integrates Tier B/C, promotion and watchdog. Construction can overlap after shared contracts land; acceptance waits for all consumed peers. These are finer slices of the existing milestones, not new product priorities.

## 12 Verification

### Evidence expected with changes

| Area | Minimum checks |
|---|---|
| Core & operator logic | Schema validation, state-machine transition legality, cancellation races, budget caps, Retina/multi-display coordinate round trips, pre-dispatch staleness checks, and outcome classification. |
| Integration | Real model input through preprocessing, grounding, and prediction. Separately run deterministic tests for timeouts, worker crashes, stale callbacks, model switches, and unsupported capabilities. |
| Minimalism & UI | Verify L0 remains uncluttered with zero leaked advanced controls; verify progressive expansion (L0 → L4), light/dark modes, narrow/large windows, keyboard navigation, text scaling, reduced motion, and always-reachable Stop/Take Over. |
| Computer-use generality | Test unseen goals, layouts, apps, delays, and recovery scenarios. Inspect failures for hidden assumptions. Report grouped held-out metrics and paired deltas vs. baseline. |
| Customization & side tools | Verify every knob reaches real runtime behavior, appears in traces/diffs, persists in profiles, and resets cleanly. Verify reference parity, no-op hook identity, and cloned-weight immutability for LLM internals/surgery/merges, trace edit fidelity for Reasoning, budget/rollback safety for Training Lab, and sandbox/rollback/invariant checks for RSI. |
| Privacy & boundaries | Deny and revoke permissions mid-run, trigger Take Over during inference and dispatch, mutate targets after approval, verify secret redaction, and confirm RSI cannot weaken safety or read held-out release splits. |

### Release decisions

Any unauthorized desktop effect, new task dispatch after the native Stop or Take Over cutoff (cleanup releases excepted), duplicated unresolved action, secret/data leak, evaluator answer leak, or RSI boundary bypass / unverified live self-modification **blocks release of the affected path**. Disable that path until fixed. Speed or accuracy gains never override these blockers.

For computer-use quality and latency, M2 measures a development baseline and M3 measures already-authorized disposable native surfaces; M4.2 freezes a numerical acceptance manifest before release results are opened. An unset threshold fails closed. Independently gate pixel-only first-encounter feasible completion, target hit rate by target size/display, false finishes, unnecessary asks on feasible tasks, appropriate deferral on impossible tasks and recovery. Report per-family sample minima and limits, failure counts and uncertainty; an always-ask operator must fail usefulness floors. Measure cold start, warm goal-to-first-proposal, capture-to-verified-step p50/p95, UI acknowledgement and native Stop under load. Default pixel-only must pass independently of hybrid/Deep profiles. M1.4 owns real-app prediction integration; M2.2 owns post-merge M2 acceptance, M3.2 owns capture+dispatch acceptance, and M4.2 accepts only the merged M4.1/M4.2 build. Never tune on the frozen release results. Always record hardware, model revisions, perception channels, test split, sample size, warm-up state, and known limitations. Never claim reliability from screenshots or mock adapters alone.

### Handoff to the next coding agent

Leave a concise record of the milestone, user-visible change, progressive-disclosure level touched, config/schema diffs, evidence, commands actually run, coverage limits, and next smallest step—free of private data. Update this plan whenever a contract, milestone, or decision changes. Keep repo workflow conventions and runnable commands in [AGENTS.md](./AGENTS.md). Distinguish proposals from implemented behavior, and automated tests from manual observations.
