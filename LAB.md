# Pip Lab · From a decision to an experiment

[Product and delivery](PLAN.md) / [Learning field guide](LEARNING.md) / [Build sessions](PLAN.md#11-delivery)

Start from a question such as “Why did Pip miss the button?” Keep the goal, selected evidence, baseline and return path visible. Open the controls beside the evidence they affect. These requirements belong to the linked sessions. Build each when first needed, without introducing seven separate dashboards.

## Controls and lessons

Use the [typed control catalog](PLAN.md#06-playground). Show what applies now, what needs a new prediction, reload, isolated intervention or training run, and what the current configuration cannot do. If a capability is unavailable, name the missing input, permission or backend feature. Keep the original decision intact when offering a compatible teaching model.

For every supported concept, provide the following paths through one inspector as the underlying evidence becomes available. Group them under the existing Inspect, Configure, Learn and Experiment views. Start with the question. Let the learner open the math or implementation directly.

| Path | Example from a missed click |
|---|---|
| Understand | Could resizing have made this target too small to distinguish? |
| Observe | Select the same target on the original and the processed input. Identify retained, derived and missing values. |
| Visualize | Link the two regions at native scale. Mark padding and provide source bounds as text. |
| Mathematics | For a resize without cropping, a width of 12 source pixels at scale 0.5 covers 6 output pixels before rounding. Show the actual scale, rounding and any offsets. |
| Implementation | Link the versioned transform and its test. Step through this point with actual operands when retained. |
| Experiment | Predict the effect of a sharper input. Change resolution, preview effective dimensions and run a frozen variant. |
| Compare | Align points, target hits, token usage and elapsed time. Show every derived change. |
| Evaluate | Check the effect on unseen small targets and larger controls. Explain uncertainty and restore the original. |

An unsupported or inapplicable path gets a reason. A generated rationale is a model output. Only observed transitions, measured interventions and independent scores can support the corresponding behavioral claims.

## Model management

[03](plans/01-first-decision/03-local-prediction.md) registers an explicitly selected local model. Record identifier, source, revision, file checksums, license reference, processor, tokenizer, template, format, quantization and compatible runtime. Check completeness and compatibility before loading. Display available controls and diagnostics from the loaded adapter. A missing model leaves offline inspection available.

[23](plans/07-long-runs/23-budgets.md) adds managed acquisition, switching and removal. Preview source, revision, terms, bytes and disk headroom before an explicit download. Verify integrity before registering. Switching requires a paused run and fresh context. Keep old decisions tied to their original revisions. Removing a registration leaves user-owned files alone. Confirm deletion of managed files separately and identify affected runs. Test an interrupted download, corrupt weights, incompatible processor, failed switch and missing revision.

## Dataset management

[02](plans/01-first-decision/02-independent-scoring.md) creates a versioned manifest with source rights, consent for each use, lineage, content hashes, family, split and label revision. Keep relatives, crops and near duplicates together. Separate development from sealed evaluation. Add distinct training or practice and validation pools before any fitting or candidate selection. Partition by family before generating variants. Reject overlap across pools. Private images start unscored and ineligible for reuse.

[09](plans/03-simulation/09-worlds.md) adds world versions, seeds and reset conditions. Only the scorer sees expected outcomes. [19a](plans/06-memory/19a-demonstrations.md) adds reviewed demonstrations. Preview redaction and require separate permission for training. Revoking a source excludes it from future datasets and invalidates derived candidates. Identify affected checkpoints and require a clean rebuild before reuse. Deletion alone cannot undo a weight update.

## Experiment management

[04](plans/01-first-decision/04-resolution.md) keeps one temporary pair. [16](plans/05-context/16-presets.md) saves versioned, immutable baselines and child trials. Capture the question, hypothesis, split, scorer, runtime, requested and effective diff, seed support, trial order, budget, exclusions and stopping rule. Preview total trials and cost before a sweep. Run sequentially. Retain incomplete, failed and cancelled trials with reasons. Plot paired results by family and show raw counts.

A minimal record supports review. Rerunning requires the appropriate retained inputs and compatible runtime. Reproduce a pair from a permitted export, then remove a required artifact and check that only the affected operation becomes unavailable. Follow the [release rules](PLAN.md#release-decisions) before choosing a default.

## Knowledge management

[18](plans/06-memory/18-preferences.md) separates permission to retrieve from permission to write. Show each item's type, scope, source, last verification, expiry and revision. Let the owner inspect, edit, quarantine, forget or export reviewed items. Explicit current instructions take priority. Show conflicts and omitted evidence.

[19](plans/06-memory/19-procedures.md) requires a verified match and a deliberate mismatch before recommending reuse. [20](plans/06-memory/20-transfer.md) tests transfer and deletion. Trace a selected memory through retrieval, inserted tokens and displaced content. Forget its source and verify all dependent suggestions, indexes and summaries are removed or invalidated. Retain only permitted metadata explaining any gaps.

## Agent debugging

[06](plans/02-inference/06-evidence.md) reconstructs the available evidence for one decision. [10](plans/03-simulation/10-single-step.md) separates prediction, policy, dispatch, observation and verification. [11](plans/03-simulation/11-bounded-loop.md) adds breakpoints before dispatch and after verification in a resettable world. Show the first divergence, elapsed time, remaining budget and reason for stopping. Step once, inject a delay, then stop with a callback pending. Confirm no further effect.

[16](plans/05-context/16-presets.md) forks from a retained decision. A simulation can restore a compatible world. A desktop fork can only predict. Show the first differing input, proposed action and independently observed result where available. A historical approval has no effect.

## Resource management

[03](plans/01-first-decision/03-local-prediction.md) profiles one resident model on the M3 Max with 48 GB unified memory. Separate estimated from measured bytes, identify the measurement source and report missing counters. Track cold load, preprocessing, time to first token, total generation, peak memory and system pressure. Keep the UI responsive during cancellation.

[11](plans/03-simulation/11-bounded-loop.md) bounds time and actions. [23](plans/07-long-runs/23-budgets.md) enforces cumulative limits across switches and restarts. Include model calls, tokens, recording bytes and applicable costs. Stop optional traces first under pressure, mark gaps and pause if the run cannot fit. Never silently change the experimental condition. Test exhausted storage, memory pressure, cancellation and failed reload. Training requires a measured trial step and a separate cap.

## Learning curriculum

| Question | When to explore it | Evidence of understanding |
|---|---|---|
| What did the model see? | 01–05 | Map a pixel, predict a change and explain a hit, miss or tie. |
| How does text become a choice? | 06–08 | Trace token IDs and decoding, then separate grounding from choosing the action. |
| How does a model learn? | [T1 and T2](PLAN.md#training-exercises) | Calculate one update, train a tiny transformer from scratch and diagnose overfitting. |
| What turns a prediction into an agent? | 09–14 including 13a | Stop a loop, explain a failed verification and distinguish intent from effect. |
| When does reasoning help? | 15–17 including 16a and 16b | Compare plans under equal budgets. Explain a divergence and review a handoff. |
| Can experience help a new task? | 18–20 including 19a | Demonstrate a procedure, reject a stale match and measure transfer after deletion. |
| Can Pip improve its own learning? | [R1 and R2](PLAN.md#learning-across-rounds), optionally T3 | Separate extra practice from a better strategy and roll back a rejected version. |
| When should an agent stop? | 21–23 including 22a | Reconcile an interruption and explain the authority and budget remaining. |
| What caused the prediction to change? | 24–26 | Validate a reference pass, intervene and compare against a matched control. |

Record a learner's prediction, observed result, explanation and next question only when saved. Completing a lesson requires the learner to reproduce the comparison and restore the baseline. The teaching model, adapter and recursive exercises can be taken independently of desktop permission.
