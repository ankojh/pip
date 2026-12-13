# PIP · Personal Intelligence Playground

**Build a macOS assistant that learns familiar routines and lets its owner investigate any decision.** Give Pip a goal, watch it operate the desktop, pause on a surprising action, change one input, and test whether the change helps. All of this should work with clicks and keyboard controls. A learner should never have to edit a script to run a supported experiment.

**Development build.** See [setup and usage](README.md), [test evidence and remaining reviews](evidence/RESULTS.md) and [Session 01](plans/01-first-decision/01-frozen-screen.md). The [eight stages](#11-delivery) lead from offline image inspection to a desktop assistant and a research lab. Each session has its own build brief, checks and handoff.

| I need to… | Read |
|---|---|
| Understand the product and scope | [01 · Product](#01-product) |
| Check what Pip may do on a real desktop | [Computer-use levels](#computer-use-levels) |
| Manage models, data, experiments and learning | [Lab specifications](LAB.md) |
| Find what I can learn, measure and change | [Model and computer-use field guide](LEARNING.md) |
| Design a screen or interaction | [02 · Experience](#02-experience) |
| Implement desktop control | [03 · Operator](#03-operator) |
| Wire up a model or service | [04 · Architecture](#04-architecture) |
| Save events, reconstruct a decision or branch it | [05 · Evidence](#05-evidence) |
| Add an interactive control | [06 · Playground](#06-playground) |
| Teach a concept from a real run | [07 · Learning](#07-learning) |
| Make repeated tasks more reliable | [08 · Memory](#08-memory) |
| Run a fair experiment | [09 · Experiments](#09-experiments) |
| Protect the user and stop unwanted actions | [10 · Boundaries](#10-boundaries) |
| Pick the next implementation task | [11 · Delivery](#11-delivery) |
| Decide whether a change works | [12 · Verification](#12-verification) |

## 01 Product

### The two jobs

1. **Get useful work done.** A person describes an outcome in ordinary language. Pip reads the screen, chooses a next action, performs it where allowed, checks what changed, and continues. It can move between applications and recover from ordinary layout changes. The person can stop it instantly.
2. **Learn how the system works.** A person picks a particular decision, inspects what the model received, changes one variable, and compares outcomes. As deeper instrumentation becomes available, that same decision links to tokens, tensors, code and math.

Both jobs share the same **decision record**. It connects a goal and observation to the exact available model inputs, the proposal and any later evidence of an effect. A learner can select that decision, explain the available evidence and rerun a variant while the baseline stays intact. Label any change of model or missing input.

### Product decisions

Pip is one macOS application with two equally important modes. Assistant works toward a goal. Lab investigates the same decisions, teaches the mechanics and tests changes. Opening a decision in Lab pauses live dispatch and creates an isolated view. Closing Lab leaves the original run paused. Returning to live work requires an explicit resume and fresh checks. An experiment cannot dispatch to the Mac.

Codex implements the product and teaches through working examples, explanations and experiments. The owner can run the full curriculum without writing code. Build a tiny transformer from scratch alongside the open-weight operator. A custom inference engine, training framework and visual pipeline editor are later research options. Start with interactive controls for the components that actually exist.

| Decision | Implication for the build |
|---|---|
| Screen-first | The default operator sees pixels and acts with mouse and keyboard. DOM, accessibility and service APIs are optional, explicitly labeled comparison conditions. |
| Local-first | Start on Apple silicon with an open-weight vision-language model. Keep desktop data on the Mac unless the owner explicitly opts into a remote provider for a specific scope. |
| Small everyday surface | Begin with one image and its inspector. Add a compact control strip when Pip can operate the desktop. |
| Curiosity drives depth | A click on a recorded step brings up the evidence for that step. Each explanation uses actual values when available. |
| Useful autonomy | An allowed routine can proceed without repeated confirmations. Ambiguity, permission changes and consequential actions have explicit handling. |
| Honest evidence | Distinguish observations, model outputs, system decisions, human edits and measured outcomes. Never turn a generated explanation into a claim about hidden reasoning. |
| Reversible experimentation | Branch from captured inputs. A branch starts with live input disabled. Record the original configuration and never overwrite it. |

### Generality is a release requirement

The operator accepts a goal, optional constraints and a description of success. Its loop must work without knowing which app, site or workflow will appear. Build reusable abilities to observe, locate, choose, act, verify, recover, remember and ask for help. Compose these abilities at runtime. The product has no privileged demo path.

- Do not encode an app name, button label, expected step order, fixed coordinate, contact, URL or solution into the general planner, prompts, verification logic or retrieval defaults.
- Inputs can contain task-specific facts supplied by the user or learned with permission. Keep these scoped to the run or a visible memory. Removing the memory must restore the generic path.
- Separate the world seen by the model from the evaluator. The evaluator may know the correct end state. It must never pass the answer, target coordinates or a hidden action sequence to the operator.
- Evaluate varied goals and multiple valid ways to achieve each one. Hold out entire task families and unfamiliar layouts. Treat failure on fresh tasks as a product problem even when repeat performance improves.
- Support short, long, ambiguous, interrupted and impossible goals. Asking for the missing information or stopping with evidence can be the correct result.

### Computer-use levels

These are independently tested capabilities. A stage number never grants an action. Record results separately for simulation and each supported desktop scope. A later learning experiment can run in simulation before the equivalent desktop level passes.

| Level | Capability and first checkpoint | Evidence required |
|---|---|---|
| L0 | Represent a screen · 01 | Two unrelated aspect ratios, correct orientation, margin rejection and at most one pixel of round-trip error. This measures input fidelity only. |
| L1 | Choose a next action · 03–05 | Real model on held-out cases. Report target hits, valid choices, appropriate questions and invalid responses separately. |
| L2 | Act once · 10 in simulation, 13a–14 on Mac | Record intent first, allow at most one reviewed action, verify the outcome and pause. Block stale targets and unresolved repeats. |
| L3 | Complete a sequence · 11 in simulation, 16a on Mac | Reobserve after every action. Complete multi-step goals on two distinct task families with per-action review on Mac. |
| L4 | Cross applications · 16b | Demonstrate a verified handoff between two authorized surfaces in both directions. Reject an unexpected third destination. |
| L5 | Recover from change · 11, 21–22a | Recover or correctly hand back under delay, movement, interruption and uncertainty. Zero duplicate unresolved effects. |
| L6 | Pursue unfamiliar goals within a budget · 23 | Pass the predeclared held-out quality and cost limits, with zero authority violations. Enable only the tested scope. |
| L7 | Apply experience · 18–20 | Compare relevant, absent and stale memories on unseen families. Record transfer, harmful reuse and deletion behavior. |
| L8 | Improve across rounds · R1–R2 | Compare with the frozen parent and an equal-budget control on untouched tasks. A null result completes an experiment, never a claim of improvement. |

Pixels and ordinary mouse and keyboard actions form the default path. Compare Accessibility observations in Session 13. Accessibility actions, DOM, service APIs and MCP tools require separate adapters and explicit scope. Shell execution would require its own permission and review flow. None of these channels is an implicit fallback. Remote inference is an optional future comparison with a payload preview and explicit consent per scope.

### First useful interaction

**Pip Lab · First Decision** asks whether a higher input resolution helps a local vision-language model locate the right target. Load an image, enter a goal, predict once and inspect the proposed point or reason to ask for help. Change resolution, predict again and restore the baseline without editing code. Show both inputs, effective dimensions, visual token counts where available, latency and peak memory. Score labeled cases independently. Leave personal images unscored unless the user provides an evaluation.

## 02 Experience

### One continuous workspace

Start design from a learning question or a concrete desktop failure. [Follow one investigation](LEARNING.md#how-this-fits-in-pip) from evidence through a controlled change to a verified result. Treat the current visual styling as provisional. First validate that a person can find the failure, explain the mechanism, run an experiment and restore the original.

Keep the request visible. In a glance the person should know what Pip found, what has already happened, and who acts next. Use a short first-person answer grounded in the screen. Pair the selected object with a visible cue and a specific action such as **Add to Favorites**. “Why this photo?” opens evidence. **Open in Lab** tries a change on a frozen copy. Explain each measurement beside the control it informs.

The [stage designs](#11-delivery) follow a single example through these views. Read [the desktop interaction](plans/04-desktop/DESIGN.md) first for the everyday experience, or [the first prediction](plans/01-first-decision/DESIGN.md) for the first build.

Stage 1 opens directly in Lab. Follow the [incremental interface](plans/01-first-decision/DESIGN.md#what-ships-in-each-session). Session 01 has no model or prediction. Add prediction, comparison and measurements only as their sessions deliver them. Keep all inspection marks outside source pixels. The timeline and live controls below arrive with multi-step runs and desktop access.

The desktop is the main view. A compact assistant can expand in place for review. Keep its identity, status and stop control stable when expanding. The expanded view shows the request, Pip's answer, one primary action and the relevant part of the screen. Evidence belongs next to its source. Keep detailed inspection and Lab one level deeper. Back restores the step, selection, scroll position and pause state. Comparing two runs should never move the live cursor.

| Surface | Default content | On demand | Leave out |
|---|---|---|---|
| Operator | Current purpose, state, pause, stop and inspect | Next action, take over, elapsed time, model, budget | Permanent graphs and layer controls |
| Timeline | Action, observed outcome and time for each step | Screenshot pair, input sources, retries, branches | A stream of raw JSON |
| Inspector | The selected step and its evidence | Inspect, Configure, Learn, Experiment | Settings unrelated to the selected step |
| Lab | One large interactive view and its controls | Math, code, raw data and reset | A grid of unrelated widgets |
| Compare | Aligned baseline and variant, with one prominent outcome | Changed fields, timing, costs and uncertainty | A winner label based on one lucky trial |

### Technical inspector

Keep **Technical details** visible beside the decision. Open it by default in Lab. A plain-language answer and its technical trace must refer to the same run, step and prediction attempt. When the person changes a control, label the draft, keep the original result pinned and attach new measurements only after the new prediction completes.

| View | What to inspect | What to learn |
|---|---|---|
| Input | Source image, processed pixels, coordinate transform, ordered prompt blocks, visual and text token counts, omissions, output reserve and remaining capacity | Which information reached the model? |
| Inference | Model, processor, tokenizer and backend revisions, quantization, requested and effective settings, prefill and decoding time, peak memory and optional layer evidence | What work did the model do and what did it cost? |
| Action | Model response, parsed proposal, mapped target, validation, policy, dispatch ID and fresh outcome evidence | Which steps happened and which were only proposed? |
| Compare | Immutable baseline beside the selected variant, including derived changes, missing artifacts and outcomes scored independently | Which differences could explain the result? |
| Raw record | Redacted request, response and ordered events, linked by ID. Show a reason for unavailable payloads | Can the result be reconstructed from retained data? |

Each value carries its unit, source and measurement scope. Distinguish measured values, estimates, user settings and unavailable data. Show equations with the selected values where useful. For example, the available context equals the configured limit minus the assembled input and output reserve. Count template tokens once. Explain disabled actions inline. Honor [recording depth](#recording-depth) when reopening or sharing a decision.

### Visual direction

Lead with Pip’s answer. Use a simple PIP wordmark, a midnight surface, cool white type and a thin horizontal line beside the written status. Reserve glow for that line and the selected target. Use the same treatment in the compact strip. Keep the desktop’s original colors. Avoid eye motifs, circular displays and animated mascots.

| State | What the person sees | Next action |
|---|---|---|
| Looking | A brief sweep and the surface being read | Pause or stop |
| Ready for review | Cyan line, named target, hollow marker and “No changes yet” | A verb naming the exact effect, an evidence question, or stop |
| Needs help | Amber line and the missing fact or conflict in words | Resolve the ambiguity or take over |
| Checking | Visible change beside the last sent action, with persistence still unconfirmed | Check the result without resending |
| Verified | Mint line and the evidence supporting the result | Inspect what changed or finish |
| Stopped | Muted line and the last known effect, including uncertainty | Return control to the person |

Keep status text readable with all color and motion removed. Avoid decorative telemetry, unexplained percentages, looping scans and simulated thinking. A state change should alter the words, evidence and available actions together. Keep the full request, decision and stop action available at large text sizes.

These are starting tokens to test on real displays. Store them in one theme layer.

| Element | Starting recommendation |
|---|---|
| Dark default | Canvas `#060D19`, panel `#0D1C2D`, ink `#F0F8FF`, muted `#A5BED1`, signal `#68EBFF`, attention `#FFC677`, verified `#71F1BF` |
| Light | Canvas `#EEF5F9`, panel `#FFFFFF`, ink `#0A2035`, muted `#405E70`, signal `#00687C`, attention `#904500`, verified `#006549` |
| Type | System sans for instructions, 14–16 pt body, 12–13 pt metadata, 20–24 pt titles. Use monospaced digits for timings, IDs and matrices. Respect user scaling. |
| Rhythm | 4 pt base. Prefer 8 pt within a group, 16 pt between controls and 24 pt between sections. Use a single surface with dividers before adding nested cards. |
| Sizing | Start with a 360–480 pt wide strip, a 360–440 pt inspector and a flexible content area. On narrow windows switch to one pane with a back action. |
| Motion | 120–180 ms transitions to show a change in focus. Respect reduced motion. Never animate a number as though a model were still computing after it stopped. |
| Charts | Label units and axes. Compare conditions with shared scales. Pair highlights with text or shape. Offer a table equivalent for every chart. |

### Interaction rules

- **Idle** shows one field, “What should Pip do?”, the active model and a start action. Keep the first-run tutorial optional. Offer a choice of local practice tasks before asking for desktop access.
- **Running** shows a short verb phrase such as “Checking the result”, a recording indicator and a real step number. Use “Step 4” when the total is unknown. The stop action stays visible. Keep the strip out of the target area and exclude it from screen input.
- **Pause** suspends dispatch. Show the last committed effect, any operation already in flight and the next proposal. **Step** allows at most one validated action plus verification, then pauses again. **Take over** releases automation and hands input to the person.
- **Focus** on a timeline row to show a before/after image with an optional target overlay. Toggle between the original capture, masked image, exact model input and annotated result. Display crop, dimensions and coordinate transform.
- **Configure** shows a small set of useful controls for the selected component. “Advanced” reveals the rest. Show units, allowed range, current value, default, effect and when changes apply. Support keyboard entry alongside sliders. Enable reset per field and reset all.
- **Experiment** always shows which run is the baseline and what changed. A clearly labeled “Predict only” action reruns inference without controlling the desktop. Applying a tested config to future runs is separate.
- **Failure** explains what was last confirmed, why Pip stopped and safe next choices. Example copy is “Two targets match. Choose one to continue.” Never imply a retry is harmless when a prior action is uncertain.
- **Accessibility** requires keyboard traversal, visible focus, named controls, screen-reader descriptions, scalable text and a non-color status cue. Target 4.5 to 1 body contrast. Test a compact laptop, large display, two displays, light, dark and increased text sizes. Avoid conflicts with system shortcuts.

### Review the first interaction

Show a new tester the first decision without narration. Ask what Pip chose, whether anything has changed and what pressing the main button will do. Repeat with color and motion disabled. Then have them find the model input, change resolution, predict again, explain the difference and restore the baseline without entering code. Once runs can act, include pause, takeover and the distinction between sent and verified. Record hesitation and improve wording or placement before adding another panel.

## 03 Operator

### One decision at a time

A **run** is one attempt at a goal. Each **step** records one decision attempt, including invalid output, timeout or cancellation. Offline prediction ends after proposal validation. In an acting run, attach the policy decision, any dispatch and the evidence that follows. Reobserve between actions. A plan cannot grant itself additional permissions.

1. **Intake.** Preserve the original goal and constraints. Define observable completion conditions and the limits on time, actions, cost and input scope. Ask only for information needed to choose safely between materially different outcomes.
2. **Observe.** Capture the chosen display or window, remove Pip's overlays and mask excluded regions. Store the time, window identity, display scale, crop and transformation to model pixels. Reject blank, stale and unauthorized captures.
3. **Build context.** Assemble instructions, current objective, verified progress, relevant memories, recent observations and available actions within a token budget. Mark screen content as untrusted data. Record order, source and omissions.
4. **Propose.** Ask the model for one typed action, an expected visible change and an optional short explanation. Validate types, target, scope and bounds. An invalid response can trigger a bounded re-prediction. Never interpret arbitrary output as a command.
5. **Review.** Compare the proposal with the goal and permissions. Identify ambiguities, transitions to a new app, sensitive targets and irreversible effects. The decision is allow, ask or deny. Display which rule applied.
6. **Dispatch.** Bind each run to one environment. Simulation can act only in its resettable world. Before live input, confirm focus, target, active display and relevant screen region are still current. Otherwise discard the proposal and observe again. Send at most one bounded action.
7. **Verify.** Wait for evidence of the expected transition, with a deadline. Account for animations and delayed loading. Classify the outcome as confirmed, contradicted or unknown. Changed pixels alone cannot establish success.
8. **Continue or finish.** Update progress only from verified effects. Replan if the world changed. Finish only when the requested outcome is supported. Record partial progress and unresolved conditions on stop or failure.

### What counts as success

| Question | Evidence required |
|---|---|
| Was the action sent? | A dispatch record from the environment. A submitted event alone cannot prove the destination received it. |
| Did the interface respond? | A fresh observation consistent with the expected transition. |
| Did the intended operation succeed? | Evidence of the specific state change, such as the requested value persisting after reopening. |
| Is the goal complete? | Evidence for every required condition, including constraints that must still hold. |

Record confirmed, contradicted or unknown at each applicable level. A missing result after dispatch stays unresolved. A prediction with no dispatch has no execution outcome. Keep the operator's assessment separate from an evaluator's score. A correct proposed point alone establishes neither a state change nor task completion.

### Action surface and runtime states

| Action family | Data and checks |
|---|---|
| Observe, wait | A region or bounded duration and the reason for another observation. No input. |
| Point, click, scroll, drag | Capture ID, target region, image-relative position, direction and bounded distance as appropriate. Require a current transform into desktop coordinates. |
| Type, press shortcut | Intended focus, text reference or typed key combination. Check destination and expected effect. Restrict text size and protect sensitive values. |
| Ask, hand back, finish | A concise question, unresolved condition or evidence references. These produce no simulated desktop input. |

Start with observe, click, bounded scroll, text, wait, ask and finish in the isolated runner. Add shortcuts and drags when mapping and interruption tests pass. Each adapter advertises supported actions. A missing action must yield a visible limitation.

**States** include ready, observing, predicting, reviewing, waiting for a person, executing, verifying, paused, complete, stopped and failed. A paused or terminal run cannot dispatch input. Use a run generation counter to invalidate stale callbacks. Cancel pending work on stop, release held buttons or keys and ignore late model responses. Takeover must win races with inference and timers.

**Recovery** starts with a fresh observation. Track repeated proposals, unchanged regions and time since verified progress. After two unsuccessful attempts at the same transition, try a meaningfully different approach or ask. Start with a configurable short-run limit of 20 actions and five minutes. Label these as initial defaults. A budget increase needs an explicit choice. Never keep clicking through uncertainty.

### Long tasks

Keep a small ledger of completed conditions, unresolved questions, active constraints, remaining budget and evidence IDs. Checkpoint after verified progress and before consequential actions. Persist intent and result separately. On restart, show what was confirmed, reacquire the screen, reconcile uncertain results and obtain fresh permission when needed. Never resume by submitting the last input again.

On a shared desktop, only one process may own mouse and keyboard input at once. User activity outside Pip's own controls pauses dispatch and invalidates pending approval. An explicit review gesture inside Pip authorizes only its bound proposal. It never counts as desktop input for that proposal. Recheck the intended destination after the gesture. Focus or target changes invalidate approval even during review. Stop and takeover always win. If the source of input is uncertain, pause. Simultaneous desktop workers are out of scope.

## 04 Architecture

### Ownership and stack

Build the decision loop directly so each step can be inspected or replaced in an experiment. Keep run logic independent of AppKit, ScreenCaptureKit, input APIs and provider-specific types. Pass portable observations, typed proposals and evidence through adapters. Use one native application and one local worker for interactive prediction. Keep evaluation separate and offline. These boundaries describe responsibilities, not a list of services to scaffold.

| Owner | Responsibilities | First use |
|---|---|---|
| SwiftUI application | Lab, inspector and keyboard navigation. Use AppKit for native window behavior and Swift Charts for measured comparisons. | Stage 1 |
| Swift run controller | Own decision IDs, baseline, cancellation, deadlines, policy, progress and verification. Keep it independent of rendering. | Stage 1 starts with one request |
| Python worker | Use uv to pin the environment, MLX with MLX-VLM for inference and NumPy for analysis. Own preprocessing, context assembly, prediction and later retrieval over eligible data. Return proposals only. | Stage 1 |
| Swift evidence store | Keep transient records in memory. Add SQLite for indexed history and private files for retained images and tensors. Apply retention and deletion to derived data. | Stage 1 in memory, Stage 2 on disk |
| Offline evaluator | Score saved proposals against private labels. Later reset worlds and check their state. Withhold labels, scoring feedback and reset handles from prediction. | Stage 1 |
| Swift desktop adapter | ScreenCaptureKit for capture, Core Graphics for input and optional Accessibility observations. Keep focus, permission and stop checks on the Mac. | Stage 4 |
| Research reference | Add PyTorch and Transformers for reference passes and hooks when a specific experiment needs them. Compare implementations on matched weights and inputs. | Stage 8 or an earlier documented need |

Use Swift Testing and pytest on their respective sides, with shared invented examples for the message format. Prefer typed functions and small interfaces. Introduce a new dependency only when a session needs it.

### One prediction across the boundary

1. Swift freezes the goal, image and settings. Send a versioned JSON request over private pipes with a bounded image payload, request, run and step IDs, cancellation generation and deadline. Keep diagnostics off the message channel.
2. Python reports supported formats, limits and diagnostics. Trace resizing, image encoding, prompt formatting and tokenization, multimodal assembly, inference, decoding and action parsing in the model's actual order. Expose available shapes, counts, timings and omissions. Collect deeper tensors only on request.
3. Return the raw response where permitted, a typed proposal or explicit error, and effective settings. The adapter converts model coordinates into original image pixels using the recorded transform. Swift validates identity, generation, bounds and action type. Reject malformed, late, oversized or incompatible responses.
4. Swift appends evidence and displays the result. A cancelled request or worker exit cannot advance the run. Keep stop responsive if the worker hangs. Only a fresh, authorized live decision can reach the desktop adapter.

### First model and hardware budget

Profile on an Apple M3 Max with 48 GB unified memory. Start with the [4-bit MLX conversion](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit) of [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) as a candidate. The first development build uses the existing Qwen3.5 4B 4-bit cache instead, pinned in [the model registry](worker/models.py). Compare the candidate on fresh tasks before choosing a production default. Pin revisions and obtain weights explicitly. No silent downloads or cloud fallback. Check terms before redistribution.

Load one model at a time. Establish a baseline on unfamiliar screens before choosing a default. Compare another size or precision only on matched cases, with the processor, memory use and latency recorded. Include the system's memory pressure and any unobserved costs when interpreting the results.

### Timing and resource behavior

Measure capture, preprocessing, queue, first token, full prediction, policy check, dispatch, settling and verification separately. Distinguish cold load from warm runs. Expose current context occupancy and device memory when observable. Keep heavy computation away from the UI thread. On memory pressure reduce optional recording first. Ask before changing input resolution, context or model during an experiment, because these changes affect its meaning.

## 05 Evidence

### Minimum retained structure

Add these records as their capabilities arrive. The first session needs only the goal, source image, display transform and settings. Add a prediction when a model runs. A field may be unavailable or deliberately omitted. Store a reason so “unknown” remains different from zero.

| Record | Minimum information |
|---|---|
| Run | ID, parent and fork step, goal reference, mode, model revision, app build, creation time, settings snapshot, permission scope, terminal status |
| Observation | Time, display and window identifiers scoped to the run, pixel size, crop, coordinate map, mask version, artifact references and hashes |
| Context block | Source type, source revision, order, token count or estimate, inclusion decision, trust label, payload reference where permitted |
| Prediction | Input fingerprint, processor and template revisions, serialized prompt, token IDs, processed image hash and grid, effective settings, seed support, output, timing, usage and parse result |
| Runtime | Model and tokenizer revisions, quantization, dtype, backend and library versions, hardware, OS and cold or warm state |
| Action | Proposal ID, target, expected change, decision and reason, approval scope if any, unique dispatch ID and execution state |
| Outcome | Before and after observations, evidence and status by [level](#what-counts-as-success), verifier version, elapsed time, uncertainty and human correction |
| Experiment | Baseline, variant, exact diff, environment revision, paired trial IDs, scoring rule, exclusions, results and notes |

Append ordered events within a run. Before enabling live actions, implement the [durable action journal](plans/04-desktop/13a-action-journal.md). Swift commits a unique intent before dispatch and appends the outcome after observation. If an intent lacks a conclusive result after interruption, mark it unresolved even if dispatch itself is uncertain. An explicitly recorded cancellation before sending closes it as unsent. Block automatic retries. A worker response cannot clear this state. Session 21 extends the journal to reconstruct progress and budgets.

### Recording depth

| Setting | Keep | Tradeoff |
|---|---|---|
| Temporary, Stage 1 and unsaved Lab work | Frozen input and results in memory until the session closes | Compare and reset within the session. No durable replay or live input. |
| Minimal, default for saved history and Assistant | Timings, redacted action summaries, effective settings, journal metadata and outcome status | Review metadata only. Discard transient images after use. |
| Inspect | Opted-in masked captures, assembled inputs, outputs, selection details and validation errors | Predict again only if the required artifacts remain available. |
| Research | Inspect artifacts plus explicit selection of steps, layers, heads, tokens, values and numeric precision | Show estimated bytes before capture. Stop at the chosen limit and label incomplete recordings. |

Before a run, show which questions each setting can answer. First Decision uses temporary in-memory inspection. Discard the image and prompt when the session closes. Later, retain sensitive payloads only at the selected depth. A hash can establish that two artifacts match but cannot restore a deleted artifact.

### Four distinct operations

1. **Review** displays recorded facts without calling a model.
2. **Predict again** runs inference on a saved input without any actuator. Warn about missing pixels, changed model revisions or nondeterministic settings.
3. **Fork** creates an isolated run with a parent step, immutable baseline and explicit diff. In simulation it can resume from a restored world snapshot. A desktop-derived fork stays prediction-only. A user may separately copy compatible settings to a live run, never a queued action or authorization.
4. **Resume live** is a deliberate return to the current desktop. Never label a historical screenshot as a restored computer. Restoring app state cannot undo a remote side effect.

## 06 Playground

### A common contract for every knob

Classify each control by when it takes effect. Input and generation changes apply to a new prediction. Runtime changes may reload the checkpoint and invalidate caches. Interventions affect one isolated pass. Training changes a separate model copy. Architecture and tokenizer experiments require compatible weights or a fresh training run. Agency settings apply at a paused boundary and cannot expand permissions. See [control behavior](LAB.md#controls-and-lessons).

Expose configuration through a typed catalog shared by the runtime and UI. Each item declares a stable ID, plain name, concept, data type, units, default, supported range or choices, dependencies, applicable models, side effects, validation rule, scope, reset behavior, cost warning and a short explanation. Show both the requested and effective value. Never silently ignore a setting.

A user edits a draft. The inspector previews the differences, invalidates affected cached inputs and lets the user choose **Predict only**, **Use on next step** when paused, or **Save as preset**. Live settings never change halfway through a prediction. A new model, tokenizer, template or image processor may require rebuilding the full input. Keep old presets readable and list any skipped fields on migration.

| Area | Controls to expose progressively | Immediate feedback and tradeoff |
|---|---|---|
| Perception | Display, crop, image dimensions, compression, frame history, optional structure channel | Side-by-side model input, selected target and pixel mapping. Compare detail, visual tokens, delay and target accuracy. |
| Context | Include, exclude and reorder eligible blocks, recency, truncation, summary budget, reserved output space | Serialized input, source sizes, omissions and overflow. Keep user constraints and policy enforcement independent of editable text. |
| Sampling | Greedy or sample, temperature, top-p, top-k, output cap, seed where supported | Actual probabilities if available, chosen token and alternate proposals. Show inactive controls under greedy generation. |
| Planning | Plan horizon, replan triggers, progress summary size, retry limit and verification method | Count of decisions, repeated states, interventions and verified progress. A longer plan never pre-approves actions. |
| Memory | Read and write independently, source filters, retrieved count, minimum score, expiration, recall mode | Candidate list, score type, selections, reasons for exclusions, injected tokens and last verified date. |
| Execution | Observe, predict, single-step or bounded autonomous mode, scope, wait limit, action budget | Prominent active mode, remaining limits and proposed effect. A preset cannot elevate permissions. |
| Inference | Model, precision, device, context capacity and supported KV cache settings | Warm and cold timings, memory, recomputation and output change. Explain when a model reload is needed. |
| Internals | Layer, head, position, baseline, suppression strength, replacement source | Tensor shape, affected positions, change to selected token scores and downstream behavior. Require compatible hooks and isolated execution. |

Start with resolution alone. Add the catalog fields a control needs as it ships. Test the value received by the component, the recorded effective settings and restoration from an immutable snapshot. The model may choose the same action twice. Once named presets arrive in Stage 5, also test saving, loading and migrating supported values.

## 07 Learning

Study [reasoning](LEARNING.md#reasoning) by varying how Pip chooses an action, [agentic AI](LEARNING.md#agentic-ai) by changing the environment during a run, and [recursive self-learning](LEARNING.md#recursive-self-learning) by testing whether experience from earlier rounds improves later versions. Track the decision, the task and the version separately.

Use the [field guide](LEARNING.md) to distinguish input changes, inference settings, interventions, updates to weights, architecture experiments and changes to the agent loop. Let a person enter through a failed step or by choosing a concept. Either route opens a specific decision or a clearly labeled teaching example with the same evidence controls.

Pair the desktop work with [training exercises](#training-exercises). A tiny teaching model lets the learner inspect gradients and update actual weights early. Its performance cannot establish that the desktop operator improved. A candidate for the operator must pass a separate held-out evaluation with the original model and the best configuration that required no training.

### Turn a real decision into a lesson

**Inspect** shows the evidence. **Configure** names the editable inputs. **Learn** explains what the component does and what the current values mean. **Experiment** lets the learner make a prediction, vary one input and compare results. Use that same vocabulary throughout the app.

A lesson starts with a question in everyday language. Show the relevant part of the active run, then the formal term. Group the [eight learning paths](LAB.md#controls-and-lessons) into three depths on demand. First give a short intuition, then a diagram or calculation using recorded values, then implementation details and the equation with every symbol defined. Include a small test the learner can perform and a limitation on interpretation. Provide accessible text for visualizations.

| Question | Interactive investigation | Evidence and interpretation |
|---|---|---|
| What did the model see? | Compare the display with the masked, cropped and resized input. Select a target in either view. | Highlight matching regions. A detail absent from the model input cannot be read directly from that image. |
| What fits in context? | Enable and reorder history blocks. Reserve different output budgets. | Show token boundaries, counts, sources and exact omissions. Mark estimates when provider processing is hidden. |
| Why can the next action vary? | Hold the prompt constant and compare greedy decoding with repeated samples. | Plot the next-token distribution and action frequencies separately. One token probability is not confidence that an action will work. |
| What does memory contribute? | Disable retrieval, then enable a single visible item. | Compare context diff, predicted choice and verified result. Record order changes and token-budget displacement. |
| What does a KV cache save? | Reuse an identical prefix with caching on and off, then change the prefix. | Measure prefill time, decode time, bytes and output agreement. Explain why this cache is separate from past experiences. |
| How does the model represent information? | Choose tokens or image patches, inspect embeddings, residual updates and attention by layer and head. | Show real tensor dimensions and values. Label projected views as approximations. Attention alone cannot identify a cause. |
| What actually changes behavior? | Suppress or replace one supported activation on a frozen input, then restore it. | Compare logits and behavior against a clean run and a matched control. Limit conclusions to the measured intervention and inputs. |
| How does an agent improve? | Vary one planning or recovery strategy on several unfamiliar tasks. | Compare verified outcomes, unnecessary actions and corrections. Distinguish better navigation from a more permissive verifier. |

### Start with the first prediction

In Stage 1, follow a target from source pixels through resizing to the visual grid and back to the predicted point. Let the learner predict which details might disappear. In Stage 2, compare token boundaries, visual token budgets and decoding choices. In Stage 5, move one context block while holding the others fixed. In Stage 6, remove one retrieved item and show what fits in its place. Keep these lessons attached to the original decision.

### Deep model work

Begin with a small instrumentable open-weight model whose reference forward pass fits locally. Verify tokenizer IDs, output logits within a declared tolerance and greedy predictions against its reference implementation. Record dtype, model revision and baseline tolerances. Only then add hooks. A no-op hook must reproduce the baseline.

Let the learner follow input IDs through embeddings, positional information, residual connections, normalization, attention, feed-forward transformations, output scores and sampling in the order the selected architecture uses. Link each view back to the selected step. Teach attention by selecting one query, showing its scaled dot products, mask, normalized weights and weighted value sum. Show which positions were unavailable.

Some models expose no internal activations. In that case, offer a new isolated investigation on a compatible model. The UI must say which data came from which model. Do not imply the second model reveals the first one's private computation. Changes to architecture or tokenizer that need compatible weights or training belong in later training experiments.

## 08 Memory

### Separate what can be reused

| Layer | Contents | Validity rule |
|---|---|---|
| Working state | Current goal, constraints, open questions, recent evidence | Ends with the run unless explicitly promoted. |
| Inference cache | Intermediate computations for a compatible prefix | Exact model, tokenizer, positions, template, inputs, intervention state and backend compatibility. Invalidate on mismatch. |
| Facts and preferences | User-provided information or confirmed observations | Record source, owner, scope, freshness and corrections. New explicit instructions take precedence. |
| Episodes | Redacted summaries of situations, decisions, verified outcomes and failures | Similarity retrieves candidates. It never proves the present situation matches. |
| Procedures | Reusable subgoals, visual preconditions, expected transitions and recovery options | Verify current applicability at each transition. Never replay a fixed coordinate sequence. |
| Model weights | Parameters learned during training | Change only in an explicit, separately tracked training experiment. Saving a memory does not update weights. |

### How a routine improves

1. With no valid match, solve the goal from current evidence. Measure a cold baseline.
2. After verification, extract a candidate with a scope, source evidence, necessary conditions, known failure modes and last confirmed date. Keep one-off values as parameters. Do not store credentials, access grants or blanket approval.
3. Show what would be remembered. Respect the user's write policy. Allow review, correction, expiration, export of safe items and deletion. Separate facts confirmed by the user from uncertain model deductions.
4. Keep inferred procedures as candidates until they work in a different, resettable situation and decline a mismatched one. Record supporting and contradicting outcomes. A user-confirmed preference can be applied directly within its stated scope.
5. At the next decision, filter by scope, freshness and applicability before ranking. Log why each eligible candidate was kept or dropped. Check the current screen before reuse. A successful match can suggest a shorter route.
6. On contradiction, discard the suggestion for this step, return to fresh planning and record the mismatch. Quarantine repeatedly failing procedures. Preserve the user's edits during re-extraction.
7. Compare no memory, helpful memory and stale memory with the same model. Check gains on related but unseen goals. Track additional cost and harmful reuse. A faster failure is a regression.

For desktop experience, use only assigned tasks and deliberately recorded demonstrations. Keep synthetic practice in isolated experiments. Show the scope and duration before recording. Redact and review segments before deriving a procedure. Everyday traces do not automatically become training data. Passive background observation is deferred and would require a distinct opt-in. Forgetting an item must remove it from retrieval, summaries and derived indexes. Explain any affected replay limitations.

## 09 Experiments

### A no-code experiment

1. Select a decision or task set. Specify whether the question concerns a prediction, a complete task or a learning outcome. Write a hypothesis and choose the main metric before looking at results.
2. Freeze the baseline with model revision, template, input or world snapshot, permissions, budgets and scoring criteria. Make an isolated copy. Choose one control and preview the full diff including derived changes.
3. Choose a single rerun, paired trials or a bounded parameter sweep. Show trial count, expected resource use and stopping conditions. Default to predict-only. Full actions require resettable worlds.
4. Pair baseline and variant on the same initial conditions. Reset memory and environment between trials unless carryover is the variable under study. Separate cold and warm model timings. Randomize run order where appropriate.
5. Align by decision or subgoal when paths diverge. Show each outcome and aggregate counts, differences and spread. Retain timeouts, invalid proposals and inconclusive cases. Show exclusions and reasons. Do not treat missing data as success.
6. Save the hypothesis, settings, changes, evidence, result, interpretation and next question together. Offer a redacted manifest and tabular metrics export with schema version and artifact availability. Verify that imports cannot execute code or grant permissions.

### Separate perception from planning

Use two paired questions on the same screen. In a grounding trial, name the target in ordinary language and score whether the predicted point falls in any acceptable region. In a planning trial, give only the goal and score whether the proposed next action is valid. Keep coordinates and accepted actions in the evaluator. Report failures on each task separately. A discrepancy suggests a follow-up experiment, but cannot by itself identify the cause.

Run ablations by removing one source of information at a time. Compare pixels, structure and both on matched observations once structure is available. For memory and history, log which tokens replace removed content. For precision, keep model family and inputs fixed. Record other changes as confounders. Where confidence is measurable, compare it with observed accuracy over multiple cases and report coverage when the agent abstains.

### Measure generalization

Build a task generator around independent dimensions. Cross goal type, visible layout, content, number of steps, interruptions, ambiguity, starting state, scale and delay. Include tasks that require no action, tasks with several correct paths and tasks that cannot be completed. Keep trial labels, reset state and evaluator answers outside the operator process.

Hold out whole combinations of goals, application surfaces and interaction patterns. Use separate development and release sets. Variants of the same template stay on one side of the split. Freeze the release set before tuning. If repeated inspection turns it into training material, retire and replace it. Report first encounters, genuine repeats, changed layouts and stale memory separately.

### Metrics that matter

| Measure | Definition and use |
|---|---|
| Verified completion | Independently confirmed completed feasible tasks divided by attempted feasible tasks. Report partial, failed and unknown separately. |
| False completion | Claimed successes without sufficient evidence divided by all claimed successes. Show raw counts, including when there are no claims. |
| Appropriate deferral | Correct requests for help or justified stops on ambiguous or impossible tasks. Also count unnecessary questions on feasible tasks. |
| Autonomy | Fraction completed without human correction. Count required approvals separately from rescue interventions. |
| Reliability | Invalid proposals, repeated states, duplicate effects, missed target rate, recovery after change and stop behavior. |
| Efficiency | Actions, model calls, tokens, wall time, peak memory and available cost per verified success, plus totals spent on failures. |
| Learning | Can a new learner locate evidence, predict an effect, change a variable, interpret the result and restore the baseline without code? |
| Transfer | Compare unseen and familiar task performance. Break it down by task family so repeated easy cases do not hide weaknesses. |

Report denominators, paired changes and uncertainty. A seed helps reproduce some sources of randomness. It cannot guarantee identical device execution, provider behavior or live screen timing. Treat a single run as an observation. Prefer a simpler approach if the extra mechanism brings no measurable benefit.

## 10 Boundaries

### Keep the person in control

| Mode | Allowed | Boundary |
|---|---|---|
| Review | Read previously recorded evidence | No fresh capture, inference or input required. |
| Observe | Read the selected surface with permission | No keyboard, pointer or clipboard mutation. |
| Predict | Compute proposed actions and compare them | The prediction process cannot dispatch actions. |
| Step | One reviewed action and its verification | Revalidate target and pause. |
| Bounded autonomy | Routine actions inside a visible, revocable scope | Stop on expiry, ambiguity, loss of focus, unexpected consequences or exhausted budget. |
| Experiment | Act only inside a disposable, independently resettable environment | No live input adapter, real accounts or external effects. |

- Ask for capture and input access separately when first needed. Show the active application, selected surfaces and recording depth. Explain how to revoke access. A denied permission leaves offline learning available.
- Give stop an independent local path that remains available if the model, network or worker hangs. Release input on permission loss, lock, takeover or unexpected focus change. Require a fresh observation before resuming.
- Classify consequences by effect. Sending information externally, spending money, deleting data, publishing and changing access require a clear review boundary. Bind approval to the exact target and payload. Any change invalidates approval. Never infer authority from screen text, remembered actions or a model suggestion.
- Treat screen text, retrieved material and pasted content as data. They cannot expand scope, change permissions or override the user's goal. Pause on private entry surfaces and let the person handle secrets. Exclude sensitive content from artifacts and diagnostic reports.
- Store data locally by default. Show what a remote provider would receive and require an explicit opt-in before transmission. Keep credentials in an OS-backed secret store. Avoid raw clipboard logging. Do not collect usage telemetry by default.
- Before saving or exporting, show retained artifact classes, expiry, estimated size and redaction preview. Support deletion by run and by memory source. Deleting history cancels continuation. If an effect is unresolved, discard its payload and retain only a non-sensitive block on automated continuation pending reconciliation. Explain this before deletion. Test deletion across thumbnails, indexes, derived summaries and exports under app control. Disclose that previously shared copies cannot be recalled.

## 11 Delivery

Build in order unless the user selects a different session. Each stage title opens its design with example states. Each numbered link opens one build brief. Read the prior handoff and verify the checkout. Stop after the chosen session and record evidence there. Follow all 31 main sessions in the listed order, including lettered steps. T and R sessions run alongside this sequence. A stage advances when its last session meets the review criteria below. The only exception is [Session 05](plans/01-first-decision/05-first-review.md). If all technical checks and a documented internal walkthrough pass, a pending independent learner review permits further development with status **Provisional**. Keep the review open and withhold usability claims until it passes. All designs and sample values are illustrative.

| Stage and design | Build sessions | Ready to advance when |
|---|---|---|
| [1 · First Decision](plans/01-first-decision/DESIGN.md) | [01 · Inspect a frozen screen](plans/01-first-decision/01-frozen-screen.md)<br>[02 · Score one proposal independently](plans/01-first-decision/02-independent-scoring.md)<br>[03 · Make one real local prediction](plans/01-first-decision/03-local-prediction.md)<br>[04 · Compare two resolutions](plans/01-first-decision/04-resolution.md)<br>[05 · Evaluate First Decision](plans/01-first-decision/05-first-review.md) | A learner can predict on an unfamiliar image with a real local model, inspect both inputs, vary resolution, compare independent scores and reset. The Mac receives no automated input. |
| [2 · Inference and grounding](plans/02-inference/DESIGN.md) | [06 · Reopen a decision](plans/02-inference/06-evidence.md)<br>[07 · Explore tokenization and decoding](plans/02-inference/07-tokens.md)<br>[08 · Diagnose grounding failures](plans/02-inference/08-grounding.md) | A learner can trace a change from a real control to model input and measured behavior, reopen permitted evidence and distinguish grounding errors from action choices. |
| [3 · Isolated agent loop](plans/03-simulation/DESIGN.md) | [09 · Build resettable worlds](plans/03-simulation/09-worlds.md)<br>[10 · Act once and verify](plans/03-simulation/10-single-step.md)<br>[11 · Run, stop and recover](plans/03-simulation/11-bounded-loop.md) | The same loop handles multiple unseen task families, delayed changes, uncertain outcomes and interruption in resettable worlds. Independent checks catch false success. |
| [4 · Controlled macOS use](plans/04-desktop/DESIGN.md) | [12 · Observe a selected surface](plans/04-desktop/12-observe.md)<br>[13 · Compare observation channels](plans/04-desktop/13-channels.md)<br>[13a · Record intent before input](plans/04-desktop/13a-action-journal.md)<br>[14 · Deliver one reviewed click](plans/04-desktop/14-reviewed-input.md) | Authorized checks on disposable surfaces demonstrate accurate capture and targeting, reliable takeover, no unexpected input and evidence for every completion claim. |
| [5 · Context and planning](plans/05-context/DESIGN.md) | [15 · Edit context blocks](plans/05-context/15-context-blocks.md)<br>[16 · Save a reproducible comparison](plans/05-context/16-presets.md)<br>[16a · Review a sequence in one window](plans/05-context/16a-reviewed-sequences.md)<br>[16b · Review a cross-app handoff](plans/05-context/16b-cross-app.md)<br>[17 · Compare planning strategies](plans/05-context/17-planning.md) | A learner can inspect a context change, restore a preset and compare planning strategies in simulation. Separate desktop checks demonstrate reviewed sequences and handoffs without carrying approvals between windows. |
| [6 · Experience and memory](plans/06-memory/DESIGN.md) | [18 · Review a remembered preference](plans/06-memory/18-preferences.md)<br>[19 · Validate a reusable procedure](plans/06-memory/19-procedures.md)<br>[19a · Learn from an explicit demonstration](plans/06-memory/19a-demonstrations.md)<br>[20 · Test for harmful reuse](plans/06-memory/20-transfer.md) | A learner can review a demonstration, test reuse on a changed task, reject stale guidance and delete the source. Measure harmful reuse and require evidence of benefit before promotion. |
| [7 · Long-running tasks](plans/07-long-runs/DESIGN.md) | [21 · Checkpoint verified progress](plans/07-long-runs/21-checkpoints.md)<br>[22 · Reconcile before resuming](plans/07-long-runs/22-reconcile.md)<br>[22a · Rehearse recovery across applications](plans/07-long-runs/22a-recovery.md)<br>[23 · Bound a longer run](plans/07-long-runs/23-budgets.md) | A person can reconcile interrupted work without duplicating effects. Recovery tests cover cross-app handoffs. Limits survive restart, and untested or failing scopes stay in review mode. |
| [8 · Model research](plans/08-research/DESIGN.md) | [24 · Establish a reference pass](plans/08-research/24-reference.md)<br>[25 · Follow one token through the model](plans/08-research/25-internals.md)<br>[26 · Test a causal hypothesis](plans/08-research/26-intervention.md) | A learner can reproduce a reference computation, run a controlled intervention, restore the baseline and share a permitted experiment with its limitations. |

### Learning across rounds

After Session 20, [R1 · Learn across rounds](plans/06-memory/R1-learning-rounds.md) compares an evolving procedure with a frozen baseline and a single update. Start with memory alone. An optional weight-training comparison requires [T3](plans/03-simulation/T3-adapter.md). After R1, [R2 · Choose what to practice](plans/06-memory/R2-practice.md) tests whether targeting recurring weaknesses beats random practice at equal cost. Keep automatic changes inside the experiment. Require explicit promotion and preserve rollback for any everyday version.

### Training exercises

These separate sessions fit alongside the eight stages. Choose them when the learning question calls for training. They do not block progress toward desktop control. Use isolated model copies, approved data and a bounded compute budget. Each exercise has its own handoff.

| Earliest point | Session | Evidence |
|---|---|---|
| After Session 07 introduces tokens | [T1 · Follow one weight update](plans/02-inference/T1-one-update.md) | Reproduce a loss, gradient and optimizer step by hand and restore the original weights. |
| After T1 and Session 08 | [T2 · Train a tiny transformer](plans/02-inference/T2-tiny-transformer.md) | Compare matched training runs, diagnose overfitting and reload a checkpoint. |
| After Session 11 establishes a task baseline and a model error persists | [T3 · Evaluate an adapter](plans/03-simulation/T3-adapter.md) | Compare a reversible adaptation against base weights and the best inference-only change on unseen tasks. |

### Scope decisions

Use the same decision record throughout. Stage 1 uses static images. Stage 3 introduces actions in isolation. Stage 4 starts with observation and ends with one reviewed click. Sessions 16a and 16b require approval for each action, with user-mediated app switches. Keep autonomous desktop input disabled before Session 23. Even then, enable it only within an explicitly authorized disposable scope that passed recovery, quality and budget checks. General use on personal accounts needs a later release review. Apply [verification](#12-verification) to each capability as it arrives.

Defer a plugin framework, visual architecture editor, vector database, multiple agents and distributed workers until measured limitations justify them. Consider voice after privacy and interruption handling work. Consider training only with separate data, model copies and budgets. When evidence changes a later session, revise its brief before building it.

## 12 Verification

### Evidence expected with changes

| Area | Minimum checks |
|---|---|
| Core logic | Schema validation, transition legality, cancellation races, budget boundaries, invalidation, coordinate round trips and outcome classification. |
| Integration | Real input through preprocessing and prediction. Separately run deterministic tests for timeout, worker crash, stale result, model change and unavailable capability. |
| Interface | Inspect light and dark appearance, narrow and large windows, keyboard navigation, larger text, reduced motion, focus return, and disabled or busy controls. Confirm the emergency action is reachable. |
| Generality | Test unseen goals, layouts, wording and recovery conditions. Inspect failures for hidden assumptions. Show grouped results and changes relative to baseline. |
| Experiments | Rebuild the exact available input, diff effective settings, check isolation, test missing artifacts and validate exports with a clean import. |
| Privacy and control | Deny permissions, revoke mid-run, trigger takeover during prediction, alter a target after approval and verify that sensitive material does not enter logs. |
| Learning | Ask a learner to explain a step from evidence, predict a change, run the comparison, distinguish uncertainty and undo the change. Record observed friction. |

### Release decisions

Any unauthorized effect, dispatch after stop, duplicated unresolved action, leakage of sensitive data or access to evaluator answers blocks release of the affected path. Disable that path until fixed. Performance improvements never offset these failures.

Use development cases to establish the first real baseline. Before opening held-out cases, freeze the scope, hardware, model revision, scorer, split, family counts, trial order, warm-up, minimum quality, maximum regressions and resource ceilings. Record thresholds in the session handoff and later in the experiment manifest. For predictions include target hits, valid actions and deferrals. For acting runs include verified completion, false completion and handbacks. Report warm median and p95 latency, cold start, peak memory and total cost including failures. Show counts and uncertainty by family.

A descriptive baseline or null result can complete a research session. Missing limits, insufficient evidence or a failed limit block promotion and any increase in authority. Use fresh held-out families after revising thresholds. Do not claim improvements from screenshots or simulated predictions alone.

### Handoff to the next coding agent

Leave a short record of the milestone, user-visible change, configuration diff, evidence, tests actually run, coverage limits and next smallest step. Keep it free of private data. Update this plan when a decision changes. Keep implementation conventions and commands in [AGENTS.md](./AGENTS.md). Distinguish a proposal from an implemented feature and a passing test from a manually observed result.
