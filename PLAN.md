# PIP · Personal Intelligence Playground

**Build a macOS assistant that learns familiar routines and lets its owner investigate any decision.** Give Pip a goal, watch it operate the desktop, pause on a surprising action, change one input, and test whether the change helps. All of this should work with clicks and keyboard controls. A learner should never have to edit a script to run a supported experiment.

**Status** · Design and implementation plan. No features are shipped by this document. The first implementation is **M0 and M1**. The first useful desktop release is **M3**. Work on one small, verifiable part at a time.

| I need to… | Read |
|---|---|
| Understand the product and scope | [01 · Product](#01-product) |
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

Both jobs share one recorded run. Never make the learner recreate a failure in a separate toy project. When a toy model helps explain something unavailable from the original model, clearly label the model change and the new run.

### Product decisions

| Decision | Implication for the build |
|---|---|
| Screen-first | The default operator sees pixels and acts with mouse and keyboard. DOM, accessibility and service APIs are optional, explicitly labeled comparison conditions. |
| Local-first | Start on Apple silicon with an open-weight vision-language model. Keep desktop data on the Mac unless the owner explicitly opts into a remote provider for a specific scope. |
| Small everyday surface | A compact control strip and an on-demand inspector come first. Defer the architecture canvas until there are working parts to rearrange. |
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

### First useful interaction

Start from any supported captured observation and a new goal. Let Pip propose one action. Inspect the exact input it received, change one control and rerun without side effects. Compare the proposed actions and evaluate them independently. Restore the original configuration. A different person should be able to repeat this sequence on another observation without changing code, prompts or the UI.

## 02 Experience

### One continuous workspace

The desktop is the main view. A small floating strip follows the task. Selecting a step opens a side inspector. “Open in Lab” gives one component the full window. Back returns to the same step, selection, scroll position and pause state. Comparing two runs should never move the live cursor.

| Surface | Default content | On demand | Leave out |
|---|---|---|---|
| Operator | Current purpose, state, pause, stop and inspect | Next action, take over, elapsed time, model, budget | Permanent graphs and layer controls |
| Timeline | Action, observed outcome and time for each step | Screenshot pair, input sources, retries, branches | A stream of raw JSON |
| Inspector | The selected step and its evidence | Inspect, Configure, Learn, Experiment | Settings unrelated to the selected step |
| Lab | One large interactive view and its controls | Math, code, raw data and reset | A grid of unrelated widgets |
| Compare | Aligned baseline and variant, with one prominent outcome | Changed fields, timing, costs and uncertainty | A winner label based on one lucky trial |

### Visual direction

Think of a small, well-made desktop instrument. Use warm paper, charcoal, a restrained orange signal, tactile controls and precise typography. Make the retro influence visible in small details such as the recording light, timeline ticks and step counter. Keep long reading surfaces calm.

These are starting tokens to test on real displays. Store them in one theme layer.

| Element | Starting recommendation |
|---|---|
| Light | Canvas `#F5F3EC`, panel `#FFFEFA`, ink `#20231F`, muted `#5A605B`, accent `#A53C12` |
| Dark | Canvas `#171A19`, panel `#222625`, ink `#F5F3EC`, muted `#B3BBB4`, accent `#FF995E` |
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

### Review the first interaction before adding features

Ask a new tester to find the last screenshot, pause the run, change one setting, predict again and explain the difference without entering code. Record where they hesitate. If they cannot find a control, improve its placement or wording before adding another panel.

## 03 Operator

### One decision at a time

A **run** is one attempt at a goal. A **step** contains one observation, one proposed action, any policy decision and the outcome. Keep planning horizons flexible, but check the active screen between actions. A plan can change. It cannot grant itself additional permissions.

1. **Intake.** Preserve the original goal and constraints. Define observable completion conditions and the limits on time, actions, cost and input scope. Ask only for information needed to choose safely between materially different outcomes.
2. **Observe.** Capture the chosen display or window, remove Pip's overlays and mask excluded regions. Store the time, window identity, display scale, crop and transformation to model pixels. Reject blank, stale and unauthorized captures.
3. **Build context.** Assemble instructions, current objective, verified progress, relevant memories, recent observations and available actions within a token budget. Mark screen content as untrusted data. Record order, source and omissions.
4. **Propose.** Ask the model for one typed action, an expected visible change and an optional short explanation. Validate types, target, scope and bounds. An invalid response can trigger a bounded re-prediction. Never interpret arbitrary output as a command.
5. **Review.** Compare the proposal with the goal and permissions. Identify ambiguities, transitions to a new app, sensitive targets and irreversible effects. The decision is allow, ask or deny. Display which rule applied.
6. **Dispatch.** For allowed live actions only, confirm that focus, target, active display and relevant screen region are still current. Otherwise discard the proposal and observe again. Send at most one bounded action.
7. **Verify.** Wait for evidence of the expected transition, with a deadline. Account for animations and delayed loading. Classify the outcome as confirmed, contradicted or unknown. Changed pixels alone cannot establish success.
8. **Continue or finish.** Update progress only from verified effects. Replan if the world changed. Finish only when the requested outcome is supported. Record partial progress and unresolved conditions on stop or failure.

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

On a shared desktop, only one process may own mouse and keyboard input at once. User activity pauses Pip. Background inference can continue if permitted. Simultaneous desktop workers require separate isolated sessions and are out of the initial scope.

## 04 Architecture

### Proposed starting point

Choose the fewest moving parts that can prove the next milestone. A native macOS shell in SwiftUI is a good first choice for overlay placement, window selection, input ownership and permission state. A local Python worker makes model inspection and numerical experiments easier. Start with one shell and one worker communicating over private, versioned local messages. A different stack is acceptable if it demonstrates equivalent capture, cancellation, accessibility and model inspection. Record the reason before changing the boundary.

Target an Apple silicon laptop with 48 GB unified memory as the first performance profile. Measure peak memory, startup, time to first action and sustained latency before choosing a default model. Keep one model loaded initially. Test a small open-weight vision-language model on unfamiliar screen inputs. Evaluate a more capable model against the same held-out criteria when justified. Check model terms before distributing weights. No silent downloads or cloud fallback.

| Boundary | Owns | Must stay independent of |
|---|---|---|
| Desktop shell | Windows, focus, stop control, permissions, capture and input | Model-specific prompts and model-generated code |
| Run controller | State machine, budgets, cancellation, progress, verified action history | UI rendering and provider internals |
| Model adapter | Preprocessing, template, tokenizer, generation, supported diagnostics | Direct input dispatch and permission grants |
| Context and memory | Selection, versioning, provenance, size accounting and deletion | Hidden task solutions and permanent authority |
| Evidence store | Event metadata, local artifacts, retention and migrations | Model-specific assumptions about tensor shapes |
| Evaluation runner | Resetting worlds, held-out cases, scoring and comparisons | Live desktop handles or production account data |

### Contracts before plug-ins

- Implement small typed interfaces for observation, context assembly, prediction, authorization, dispatch, verification and persistence. A pure predictor accepts a frozen input and config and returns a proposal. **It has no access to input devices.**
- Negotiate capabilities at startup. Include image formats, maximum input, supported sampling controls, seed behavior, token counts, probabilities, available layers and activation hooks. A change of model invalidates incompatible options and displays the differences.
- Each request carries a schema version, request ID, run ID, step ID, cancellation generation and deadline. Match responses by ID. Reject unknown versions, oversized payloads and invalid enums. Treat a worker exit as recoverable with input disabled.
- Use a local relational index for runs, events, config versions and artifact references. Store large artifacts separately under private app data. Keep stable IDs and content hashes. Detailed tensors should never block stop, pause or ordinary use.
- For tests supply a deterministic predictor and a resettable screen. Mark simulated model output visibly. A real-model smoke test is a separate release check. Avoid infrastructure for distributed execution or a generic graph editor until real usage justifies it.

### Timing and resource behavior

Measure capture, preprocessing, queue, first token, full prediction, policy check, dispatch, settling and verification separately. Distinguish cold load from warm runs. Expose current context occupancy and device memory when observable. Keep heavy computation away from the UI thread. On memory pressure reduce optional recording first. Ask before changing input resolution, context or model during an experiment, because these changes affect its meaning.

## 05 Evidence

### Minimum retained structure

These are logical fields. A field may be unavailable or deliberately omitted. Store a reason so “unknown” remains different from zero.

| Record | Minimum information |
|---|---|
| Run | ID, parent and fork step, goal reference, mode, model revision, app build, creation time, settings snapshot, permission scope, terminal status |
| Observation | Time, display and window identifiers scoped to the run, pixel size, crop, coordinate map, mask version, artifact references and hashes |
| Context block | Source type, source revision, order, token count or estimate, inclusion decision, trust label, payload reference where permitted |
| Prediction | Input fingerprint, template version, model and tokenizer revisions, effective sampling settings, seed support, output, timing, usage and parse result |
| Action | Proposal ID, target, expected change, decision and reason, approval scope if any, unique dispatch ID and execution state |
| Outcome | Before and after observations, evidence, verifier version, result, elapsed time, remaining uncertainty and human correction |
| Experiment | Baseline, variant, exact diff, environment revision, paired trial IDs, scoring rule, exclusions, results and notes |

Append ordered events within a run. Preserve event ordering across restarts. Write the intention before external input and the result after observation. If the worker stops between these records, flag the action as unresolved. Keep deletion possible by separating sensitive payloads from event metadata and honoring deletion of the entire run.

### Recording depth

| Setting | Keep | Tradeoff |
|---|---|---|
| Minimal, default | Timings, redacted action summaries, effective settings and outcome status | Limited reconstruction. Discard transient images after use. |
| Inspect | Opted-in masked captures, assembled inputs, outputs, selection details and validation errors | Predict again only if the required artifacts remain available. |
| Research | Explicit selection of steps, layers, heads, tokens, values and numeric precision | Show estimated bytes before capture. Stop at the chosen limit and label incomplete recordings. |

Before a run, show which questions each setting can answer. Offer a temporary in-memory inspection session. A hash can establish that two artifacts match but cannot restore a deleted artifact.

### Four distinct operations

1. **Review** displays recorded facts without calling a model.
2. **Predict again** runs inference on a saved input without any actuator. Warn about missing pixels, changed model revisions or nondeterministic settings.
3. **Fork** creates a new run with a parent step, immutable baseline and explicit diff. In simulation it can resume from a restored world snapshot. On a real Mac it can only propose until the current state is observed and authorized anew.
4. **Resume live** is a deliberate return to the current desktop. Never label a historical screenshot as a restored computer. Restoring app state cannot undo a remote side effect.

## 06 Playground

### A common contract for every knob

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

Start with a few controls that teach different concepts. Prioritize input resolution, history count and output limit. A new control is finished when changing it reaches a real component, changes the trace, survives a saved preset and has a verified reset path. Do not require output differences when a model happens to choose the same action.

## 07 Learning

### Turn a real decision into a lesson

**Inspect** shows the evidence. **Configure** names the editable inputs. **Learn** explains what the component does and what the current values mean. **Experiment** lets the learner make a prediction, vary one input and compare results. Use that same vocabulary throughout the app.

A lesson starts with a question in everyday language. Show the relevant part of the active run, then the formal term. Offer three depths on demand. First give a short intuition, then a diagram or calculation using recorded values, then implementation details and the equation with every symbol defined. Include a small test the learner can perform and a limitation on interpretation. Provide accessible text for visualizations.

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
4. At the next decision, filter by scope, freshness and applicability before ranking. Log why each eligible candidate was kept or dropped. Check the current screen before reuse. A successful match can suggest a shorter route.
5. On contradiction, discard the suggestion for this step, return to fresh planning and record the mismatch. Quarantine repeatedly failing procedures. Preserve the user's edits during re-extraction.
6. Compare no memory, helpful memory and stale memory with the same model. Check gains on related but unseen goals. Track additional cost and harmful reuse. A faster failure is a regression.

For learning from demonstrations, capture only during an explicit recording session. Let the person redact segments and mark which choices were incidental. Infer a parameterized procedure, show its assumptions, and test it in an isolated world before offering reuse. Forgetting an item must remove it from retrieval, summaries and derived indexes. Explain any affected replay limitations.

## 09 Experiments

### A no-code experiment

1. Select a decision or task set. Specify whether the question concerns a prediction, a complete task or a learning outcome. Write a hypothesis and choose the main metric before looking at results.
2. Freeze the baseline with model revision, template, input or world snapshot, permissions, budgets and scoring criteria. Make an isolated copy. Choose one control and preview the full diff including derived changes.
3. Choose a single rerun, paired trials or a bounded parameter sweep. Show trial count, expected resource use and stopping conditions. Default to predict-only. Full actions require resettable worlds.
4. Pair baseline and variant on the same initial conditions. Reset memory and environment between trials unless carryover is the variable under study. Separate cold and warm model timings. Randomize run order where appropriate.
5. Align by decision or subgoal when paths diverge. Show each outcome and aggregate counts, differences and spread. Retain timeouts, invalid proposals and inconclusive cases. Show exclusions and reasons. Do not treat missing data as success.
6. Save the hypothesis, settings, changes, evidence, result, interpretation and next question together. Offer a redacted manifest and tabular metrics export with schema version and artifact availability. Verify that imports cannot execute code or grant permissions.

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
- Before saving or exporting, show retained artifact classes, expiry, estimated size and redaction preview. Support deletion by run and by memory source. Test deletion across thumbnails, indexes, derived summaries and exports under app control. Disclose that previously shared copies cannot be recalled.

## 11 Delivery

**How to use this roadmap** · Each milestone has an outcome, a learning objective and a release gate. Work vertically from visible interaction to underlying behavior and an independent test. Later items describe direction and dependencies. They do not authorize building everything at once.

| ID | Build and learn | Ready to advance when |
|---|---|---|
| M0 | Define observations, typed proposals, outcomes and events. Build multiple generated test surfaces and an independent evaluator. Learn why proposed and verified results differ. | The same interfaces accept unfamiliar inputs. Reset is deterministic. The evaluator accepts multiple valid paths and rejects false success. No host input is possible. |
| M1 | Create an inspectable prediction from an open-weight vision-language model. Add one adjustable perception setting, a step inspector and a frozen-input comparison. Learn what the model sees. | A person can load a new observation, predict, inspect, change one value, rerun and restore without code. A real model passes the integration check. |
| M2 | Close the loop in resettable environments. Add single-step, bounded runs, verification, recovery and cancellation. Learn why agents repeat mistakes. | Different task families run through identical code. Handle changes, delayed results, uncertainty and interruptions. Publish baseline metrics internally. |
| M3 | Add opt-in macOS capture, observe-only previews and limited live actions. Introduce the compact strip and takeover. Learn how desktop perception and action differ. | Authorized manual review on disposable local surfaces verifies focus, scale, overlay exclusion, no unexpected effects, reliable stop and truthful completion. |
| M4 | Expose context composition, sampling and selective recordings. Add named presets and side-by-side branches. Learn what changed a prediction. | Input differences are visible, baseline remains immutable, unsupported controls are marked and branches cannot act on the host. |
| M5 | Add editable long-term memory and reusable procedures. Learn the difference between recall and fresh reasoning. | Cold, warm and stale-memory comparisons run on held-out families. Deletion works. Report harmful reuse and gains separately. |
| M6 | Add persistent long tasks, checkpoint recovery, bounded replanning and deliberate model switching. Learn where accumulated context and failures matter. | Interruption at every state is recoverable without duplicate effects. The user can inspect progress, remaining budget and unresolved steps after restart. |
| M7 | Add local model inspection, interactive lessons and isolated interventions. Learn how internal computations change outputs. | Reference parity, no-op intervention checks, restored baselines, explicit resource limits and measured comparisons pass. |
| M8 | Add multi-run evaluations, controlled sweeps, reproducible exports and learning assessments. Learn to form and test a research claim. | Another person can reproduce a comparison from permitted data, understand caveats and distinguish simulated results from live observations. |

### First implementation queue

Each item should be small enough for independent review. Do not start desktop permissions or a full visual builder in this queue.

- [ ] **M0.1** Define schema version 1 for a goal, observation, proposal, policy decision, outcome, configuration and event. Include absent-data reasons. Test malformed data and round trips.
- [ ] **M0.2** Create an isolated environment with variable layouts, invented content and multiple goal families. Separate the rendered input from the ground truth. Test that a fresh seed changes the world but replaying it restores the initial state.
- [ ] **M0.3** Implement a deterministic test adapter and event reader. Test out-of-bounds predictions, stale observations, incomplete actions, unknown results and cancellation. Demonstrate an evaluator rejecting a false claim.
- [ ] **M1.1** Wire a compact observation viewer and proposal inspector to the same records. Show mode and source on screen. Verify keyboard selection, scaling and empty states.
- [ ] **M1.2** Connect one real local model via the prediction interface. Record revision, processor, timings, exact available input and raw structured response. Validate failure on unavailable weights or incompatible output.
- [ ] **M1.3** Add resolution selection, effective dimensions, baseline reference, fork, predict-only and reset. Verify that the changed pixels reach the model and that adjacent settings remain constant.
- [ ] **M1.4** Run held-out checks, review the interface with a learner and document real measurements and limitations. Decide what must improve before enabling actions.

### Later options

Consider voice after interruption and privacy controls work. Consider a visual architecture editor after several interchangeable components exist. Add a training sandbox only with separate datasets, model copies and resource budgets. Consider isolated remote workers only when local experiments demonstrate a need. Every addition must answer a specific learning question or measurably improve real task outcomes.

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

For quality and speed, collect a baseline before setting numerical targets. Freeze the acceptance criteria for a comparison before evaluating variants. Include hardware, model revision, test split, sample size, warm-up and known gaps. Do not claim improvements from screenshots or simulated predictions alone.

### Handoff to the next coding agent

Leave a short record of the milestone, user-visible change, configuration diff, evidence, tests actually run, coverage limits and next smallest step. Keep it free of private data. Update this plan when a decision changes. Keep implementation conventions and commands in [AGENTS.md](./AGENTS.md). Distinguish a proposal from an implemented feature and a passing test from a manually observed result.
