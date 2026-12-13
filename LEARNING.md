# What can I learn and change in a language model?

A field guide for [Pip](PLAN.md). Start with one question, predict the outcome, vary one thing and check it on examples you have not tuned against. The controls below describe possible experiments. Availability depends on the model, training method and runtime. None are implemented yet.

| I want to understand… | Start here |
|---|---|
| How words and images enter a model | [Data and labels](#1-data-and-labels) · [Tokens and context](#2-tokens-and-context) · [Vision](#3-vision-and-grounding) |
| How a transformer produces one answer | [Architecture](#4-transformer-architecture) · [Decoding](#5-decoding-and-action-formats) · [A worked example](#one-decision-forward-and-backward) |
| Why a model is slow or runs out of memory | [Inference systems](#6-inference-systems) · [Optimization](#7-training-from-scratch) |
| How to teach, adapt and inspect a model | [Training](#7-training-from-scratch) · [Post-training](#8-adaptation-and-post-training) · [Interpretability](#9-interpretability) |
| How to turn predictions into useful actions | [Agent loop](#10-computer-use) · [Evaluation](#11-evaluation) · [Where this fits](#how-this-fits-in-pip) |
| How Pip decides, acts and improves across attempts | [Reasoning](#reasoning) · [Agentic AI](#agentic-ai) · [Recursive self-learning](#recursive-self-learning) |

## What kind of change am I making?

| Kind | What changes | How to undo it |
|---|---|---|
| Input | The examples, images, instructions or memories in the request | Restore the frozen source and previous context |
| Generation | How scores are converted to output tokens | Restore the decoding settings and random state where supported |
| Runtime | How the calculation is executed or represented | Reload a pinned configuration, rebuild caches and check numerical agreement |
| Intervention | A chosen intermediate value in an isolated forward pass | Remove hooks, clear affected caches and repeat the clean pass |
| Training | Parameters learned from examples, either all weights or a selected subset | Disable the adapter or reload an immutable checkpoint |
| Architecture | The computation itself, sometimes including parameter shapes and vocabulary | Run a separate compatible model or train matched small models |
| Agent | The information, actions, checks and recovery strategies around the model | Restore the policy configuration and reset the experimental world |

A frozen model can improve its answer when given a better observation. A saved preference changes a future request. A gradient update changes the function that processes requests. In all three cases the UI may show the same improved answer. The trace should make the mechanism clear.

## 1. Data and labels

Training starts by deciding what counts as a good example. For computer use, the same screen may support several correct actions.

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Data quality and provenance | Source mix, filters, language, resolution, annotation review, synthetic vs permitted human examples | Sample rejected and accepted records. Measure coverage by source and failure type. |
| Memorization and leakage | Exact and near-duplicate removal, grouping by original task, app surface, layout family or session | Compare random splits with family-held-out splits. Keep related screenshots together. |
| Sampling and curriculum | Easy-to-hard order, task weights, rare failures, negatives, impossible goals, repeat rate | Learning curves by family, including ordinary tasks that might regress |
| Supervision | Points vs regions, next actions vs trajectories, multiple valid answers, corrections and outcome labels | Annotator agreement, rejected valid paths and false completion |
| Augmentation | Text size, display scale, crop, distractors, theme, delay and occlusion | Transform target regions with the image. Reject examples where the goal becomes impossible unless relabeled. |
| Sequence construction | Document boundaries, packing, padding, maximum sequence length, loss masks | Which tokens receive loss? Can a packed example attend to the previous answer? |

Only explicitly prepared data belongs in training. Keep private operator traces out by default. Hold back entire families before fitting the tokenizer, retrieving demonstrations or tuning prompts. Use development cases for iteration and reserve a fresh evaluation for selection.

## 2. Tokens and context

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Tokenization | On a fixed model, vary spacing, language, numbers, coordinates, JSON and punctuation. On a tiny model, train byte-level, BPE or unigram tokenizers. | Bytes → spans → IDs → decoded text. Compare lengths, round trips and invalid output. |
| Vocabulary tradeoffs | Vocabulary size, normalization, special tokens, byte fallback on matched training runs | Embedding parameter count, tokens per byte, throughput and loss per byte on identical text |
| Instruction format | Role order, chat template, delimiters, system rules, examples, allowed tools and stop tokens | Exact serialized input, duplicate special tokens and action validity. Preserve required model formatting. |
| In-context learning | Zero, one or several demonstrations, counterexamples and example order | Does performance transfer when labels and layouts change? What did the examples displace? |
| Context position | Put the same clue first, middle or last with matched distractors | Retrieval of that clue, next action and effect of distance |
| Compression | History length, recency, summaries, truncation side, selected frames, output reserve | A block-by-block inclusion ledger, missing constraints, stale claims and memory cost |
| Retrieval | Keyword vs embedding search, chunk boundaries, overlap, similarity cutoff, top-k, reranking | Relevant items retrieved, irrelevant items injected, token displacement and downstream performance |

Use the checkpoint's tokenizer and embedding mapping for ordinary inference. A new tokenizer can assign a familiar ID a different meaning. A successful vocabulary resize alone cannot teach new token meanings.

## 3. Vision and grounding

Grounding means locating a described target in an image. A vision-language model also has to decide which target serves the user's goal. Test the two separately.

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Observation | Full screen, one window, a crop or a sequence of frames | Masked source, capture age, original dimensions, information removed and frame order |
| Image processing | Pixel budget, aspect-preserving resize, resampling, padding, compression, tiling and overlap | Exact decoded image and effective tensor shape. Compare small text, icons and edge targets. |
| Visual encoding | Select a patch, reveal its input region, trace merging and projection into language-model features | Processor grid, visual token count, feature shapes and time spent encoding. Patch size and merger design usually require another checkpoint. |
| Localization | One full image vs coarse localization followed by a crop, points vs regions, native vs normalized coordinates | Point-in-region hit rate, distance to nearest valid region, extra calls and misses by target size |
| Coordinate mapping | Retina scale, crop origin, multiple displays, letterboxing and window movement | Round-trip known points through every transform before evaluating the model. A perfect prediction can still miss on the desktop. |
| Information channels | Pixels alone, accessibility structure alone, both, optional OCR, missing or stale structure | Which source disambiguated the target, extra latency, coverage and conflicts |
| Temporal reasoning | Frame interval, previous action, wait limit and change detection | Stale actions, missed transitions, premature success and duplicate effects |

For a hypothetical 1,600 × 1,000 image resized to 800 × 500 with no padding, a point at (300, 200) maps back to (600, 400) source pixels. At two pixels per display point it lies (300, 200) points from the capture origin. Add the origin in **points** before dispatch. The actual pipeline must also invert any padding and cropping.

See the [Qwen3-VL input fields](https://huggingface.co/docs/transformers/en/model_doc/qwen3_vl) for a concrete processor contract and [ScreenSpot-Pro](https://arxiv.org/abs/2504.07981) for examples of high-resolution grounding evaluation.

## 4. Transformer architecture

Follow one position through the model's actual forward pass. Inspect supported values on the operator. For structural experiments, train small matched models with controlled parameter or compute budgets and report the difference.

| Learn | Try changing on a compatible model | Inspect or measure |
|---|---|---|
| Embeddings and output head | Width, initialization, tied vs independent input and output weights | Token vectors, nearest neighbors, parameter count and changes after an update |
| Position | Learned positions, rotary encoding, position scaling and context length | Position IDs, relative distance effects, long-context degradation and short-context regressions |
| Attention | Query, key and value projections, head count, head dimension, causal or local masks | One query's dot products, scale, masked scores, probabilities and weighted value sum |
| Attention variants | Multi-head, grouped-query or multi-query attention, sliding windows | KV heads, bytes retained per token, speed and distant-clue retrieval |
| Residual stream | Depth, skip paths, pre- vs post-normalization, LayerNorm vs RMSNorm, epsilon | Per-layer norms, residual changes, gradient stability and eventual logits |
| Feed-forward network | Expansion ratio, GELU vs gated activations such as SwiGLU, biases | Intermediate activations, parameter count, computation and held-out loss |
| Sparse experts | Expert count, routing top-k, load-balancing loss and capacity on a small mixture-of-experts model | Route frequencies, dropped tokens if applicable, active vs resident weights and latency |
| Multimodal fusion | Frozen vs trainable vision encoder, projector, feature layer and cross-attention vs inserted visual tokens | Text-only retention, grounding accuracy and trainable parameter count |
| Scaling | Depth vs width, token budget, model size, batch and training time | Validation loss vs tokens, time and memory. Keep a second comparison at matched compute where practical. |

Start with [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and the [Stanford CS336 implementation exercises](https://github.com/stanford-cs336/assignment1-basics). The operator can use a different architecture. A comparison across unrelated pretrained checkpoints changes many variables.

## 5. Decoding and action formats

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Scores to probabilities | Greedy choice vs sampling, temperature and seed | Raw logits, transformed logits, probabilities, entropy and repeated action frequencies. Temperature is inactive in greedy decoding. |
| Candidate filtering | Top-k, top-p, min-p and filter order where available | Surviving tokens and renormalized probability mass at the same prefix |
| Repetition | Frequency or repetition penalties, no-repeat constraints and recent-state checks | Corrupted repeated fields vs fewer loops. Distinguish repeated words from repeated clicks. |
| Search | Number of candidates, beam width, reranking, verifier selection, inference-time budget | Best attainable candidate vs one actually chosen, total cost and false acceptance |
| Stopping | Output cap, end tokens, stop strings and time limits | Truncated actions, parse failures, unnecessary tokens and completion latency |
| Action representation | Free text, typed JSON, constrained decoding, point format and tool descriptions | Grammar validity, valid arguments, target accuracy and actual outcome. A valid command can still be wrong. |

Compare the [generation settings](https://huggingface.co/docs/transformers/en/main_classes/text_generation) with the active adapter's capabilities. Save requested and effective values separately.

## 6. Inference systems

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Prefill vs decode | Input length, image size, output length and batch size | Cold load, image encoding, time to first token, decode tokens per second and full decision time |
| KV cache | Disable vs reuse, prefix length, cache precision, eviction and allocation strategy | Cache hits, bytes, first-token latency and output agreement after changing one prefix token |
| Numerical precision | Compute dtype, weight bit depth, quantization group size, calibration data and layer exclusions | Peak resident memory, logit differences and paired target accuracy, especially near decision boundaries |
| Execution | Device placement, attention implementation, compilation, batching and thread count where supported | Synchronize device work for timings. Record warm-up, p50/p95, memory pressure and stop latency. |
| Speculative decoding | Draft model and lookahead length when a compatible backend exists | Acceptance rate, additional memory, wall time and output distribution checks |
| Instrumentation overhead | Trace off, metadata, selected activations and full recording for a tiny case | Added time and bytes. Separate instrumented runs from normal performance claims. |

For a conventional decoder cache, approximate bytes for keys and values as `2 × layers × batch × cached tokens × KV heads × head dimension × bytes per element`. Use the layer-specific sum for mixed designs. Allocation, auxiliary data and temporary buffers add overhead. See [cache strategies](https://huggingface.co/docs/transformers/en/kv_cache).

## 7. Training from scratch

Start with a causal language model small enough to inspect every weight update. A causal model predicts each next token using the prefix available at that position. Make a one-batch overfit check work before interpreting a long training curve.

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Targets and loss | Next-token shift, ignored positions, class or token weights, label smoothing and averaging | Per-token negative log likelihood, number of supervised tokens, loss and perplexity on the same tokenizer |
| Backpropagation | Follow one path from loss to output head, residual stream and embeddings. Detach one path on a copy. | Gradient sign and norm, finite-difference check on one scalar, parameters with missing gradients |
| Initialization | Seed, scale, distribution and depth-dependent residual scaling | Initial logits, gradient propagation, time to first improvement and variance across seeds |
| Optimizer | SGD, momentum, AdamW, beta values, epsilon, weight decay and parameter groups | Raw gradient vs applied update, moment estimates, update-to-weight norm and memory used by optimizer states |
| Learning rate | Constant, warm-up, cosine or linear decay, minimum rate and per-layer rates | Loss spikes, divergence, time to target validation loss and forgotten capabilities |
| Batch and sequence | Microbatch size, accumulation steps, sequence length, padding and packing | Tokens per update, peak memory, gradient noise and optimizer steps. Weight unequal microbatches by supervised tokens. |
| Stabilization | Gradient clipping threshold, mixed precision, loss scaling when applicable | Norms before and after clipping, nonfinite gradients, skipped updates and numerical error |
| Regularization | Dropout, weight decay, data diversity, epochs and early stopping | Train–validation gap, memorization of rare strings and generalization on unseen families |
| Memory vs compute | Activation checkpointing, frozen layers, optimizer state precision and sequence length | Bytes for parameters, gradients, optimizer state and retained activations, plus recomputation time |
| Resume and reproducibility | Checkpoint interval, optimizer and scheduler state, data cursor and random generators | Compare a continued run with an interrupted one. Compare the next batch and update before comparing final scores. |
| Distributed training concepts | Data, tensor, pipeline or optimizer-state partitioning in a cost model | Per-device memory, communication volume, synchronization and idle time. Local experiments can teach the accounting without a cluster. |
| Scaling laws | Equal-token vs equal-compute experiments across small model sizes | Loss curves and confidence across seeds. Do not extrapolate a laptop run into a frontier-scale result. |

The [CS336 course](https://stanford-cs336.github.io/spring2025/) covers the pipeline from tokenization to systems. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) motivates comparing both data and model size.

## One decision forward and backward

Take a tiny teaching model with three **single-token** choices. Its scores for `ask`, `click` and `wait` are `[2, 1, 0]`. The labeled answer is `click`.

1. **Forward pass.** Softmax converts the scores to approximately `[0.665, 0.245, 0.090]`. Greedy decoding selects `ask`.
2. **Inference experiment.** Sampling at temperature 2 applies softmax to `[1, 0.5, 0]`, giving roughly `[0.506, 0.307, 0.186]`. The weights are unchanged. The highest-ranked choice is still `ask`.
3. **Loss.** At training temperature 1, the cross-entropy for this label is `−ln(0.245) ≈ 1.41`. A confident mistake has a high penalty.
4. **Backward pass.** The derivative with respect to the scores is predicted probabilities minus the one-hot target, approximately `[0.665, −0.755, 0.090]`. Backpropagation carries that signal to the trainable parameters.
5. **Update.** For a hand-check, train only the three output biases with SGD at learning rate 0.1. The new scores on the same input are about `[1.9335, 1.0755, −0.0090]`. The correct choice gained probability, but greedy decoding still selects `ask`.
6. **Transfer test.** Restore the initial checkpoint and repeat on a balanced dataset with cases requiring clarification. A global bias toward clicking can make ambiguous cases worse.

A real computer action may require many tokens. A score for the first token cannot tell you whether a complete click will hit the intended target or whether the task will succeed.

## 8. Adaptation and post-training

| Method | What to change | What to check |
|---|---|---|
| Continued pretraining | Mix of domain and general text, learning rate, tokens, frozen layers | Domain loss and regression on general tasks. Fluency with UI terms may leave grounding unchanged. |
| Supervised fine-tuning (SFT) | Demonstrations, corrections, assistant-only loss, step vs trajectory targets, valid alternatives | Inspect the loss mask. Compare format, location, next action, appropriate questions and verified completion. |
| Full vs partial tuning | All layers, last layers, vision encoder, projector or language backbone | Trainable count, gradient distribution, memory, retained capabilities and transfer |
| Low-rank adaptation (LoRA) | Target matrices, rank, scaling alpha, dropout, bias policy and adapter merge | With base weights frozen, inspect the low-rank update. Compare adapter off/on, fresh load, merge agreement and rollback. |
| Quantized adapter training | Frozen quantized base, quantization scheme, group size, adapter precision | Compare with a matched unquantized base. Record which tensors are trainable and the implemented method. |
| Distillation | Teacher, soft target temperature, hard labels, student size and filtering of teacher mistakes | Student speed, inherited errors and cases where independently verified labels disagree with the teacher |
| Preference learning (DPO) | Chosen/rejected pairs for the same input, reference policy, beta and pair weighting | Held-out preference margins, response length bias, excessive refusal and actual task outcomes |
| Reward modeling | Outcome vs process labels, annotator disagreement and per-step credit | Calibration, false positives, reward hacking and stability under changes in task family |
| Reinforcement learning | Offline study first. In isolated worlds compare reward terms, rollout count, advantage estimates, KL penalty, clipping and exploration for a chosen method such as PPO or GRPO. | Reward vs independent success, unnecessary actions, over-asking and exploitation of the verifier. Keep test answers private. |
| Compression after training | Pruning, distillation, post-training quantization or quantization-aware training | Real memory and latency on the target backend, distribution shifts, lost rare skills and recoverability |

An objective and an update method answer different questions. SFT defines what examples to imitate. LoRA defines which parameters can move. They can be used together. Read the [SFT](https://huggingface.co/docs/trl/en/sft_trainer), [LoRA](https://huggingface.co/docs/peft/en/package_reference/lora), [DPO](https://huggingface.co/docs/trl/en/dpo_trainer) and [GRPO](https://huggingface.co/docs/trl/en/grpo_trainer) references for the respective controls. The [QLoRA paper](https://arxiv.org/abs/2305.14314) describes a specific combination of techniques. Record the actual implementation on the Mac.

## 9. Interpretability

| Learn | Try changing | Inspect or measure |
|---|---|---|
| Representation | Select tokens or image patches and layers. Compare neighbors, cosine similarity or a low-dimensional projection. | Original shape, normalization and projection error. Apparent clusters can depend on the projection. |
| Attention | Reconstruct one head and query. Change a mask on a compatible teaching model. | Scores, allowed keys, softmax weights, value vectors and the actual output after multiplication |
| Residual contributions | Inspect the residual before and after attention or the feed-forward block. Project selected states through a compatible output head. | Changes in a defined logit difference. Intermediate projections are diagnostic readings. |
| Probing | Fit a small classifier for a property such as relative position with frozen representations | Held-out accuracy and shuffled-label control. Decodability alone cannot establish that the model uses the property. |
| Attribution | Compare gradients, occlusion, input substitutions and matched distractors | Score sensitivity, distribution shift and whether the parsed action changes |
| Causal testing | Disable a head, patch an activation from a matched example, vary strength, use clean and no-op controls | Recovery of a predeclared score difference, action change and repeatability across inputs. Restore the model afterward. |
| Error analysis | Group failures by observation, location, choice, format and verification | Which intervention repairs a specific failure without degrading unrelated cases? |

Use the [activation patching study](https://arxiv.org/abs/2309.16042) when choosing corruption methods and metrics. A generated explanation is an output. It is not a measurement of internal computation.

## 10. Computer use

The practical question is where a correct decision first became impossible or turned into the wrong result. Diagnose that boundary before changing the model.

| Symptom | Controlled experiment | Measure |
|---|---|---|
| Cannot read a label | Hold the goal and checkpoint fixed. Compare full frame, higher resolution and a crop selected without the answer. | Visible detail, hit rate by element size, image tokens and latency |
| Knows the control but misses it | Feed known synthetic points through the adapter without a model. Then ask the model to locate a named control. | Coordinate error separately from grounding error |
| Finds a named control but chooses the wrong operation | Pair named-target and goal-only trials. Compare available action definitions and planning horizon. | Valid next actions, alternative valid routes and task completion |
| Knows the answer but emits an invalid action | Compare unconstrained output, a concise schema and constrained decoding with the same limit | Parse validity, target accuracy and semantic errors hidden by valid JSON |
| Loses an earlier constraint | Move exactly one block, disable summarization or vary history retention | Serialized input, omissions, instruction violations and extra tokens |
| Repeats a step | Inject a delayed result. Compare a fixed wait with observation-driven verification and bounded replanning. | Duplicate actions, unresolved operations, unnecessary waits and recovery |
| Claims success too soon | Create a surface that changes immediately and sometimes reverts. Compare a visible change with a persisted postcondition. | False completion, unknowns and verified outcomes scored independently |
| Asks too often or guesses under ambiguity | Vary uncertainty criteria on matched feasible, underspecified and impossible cases | Appropriate deferral, unnecessary questions and success among attempted cases |
| A remembered routine breaks on a new layout | Compare no memory, relevant memory, a stale item and a contradictory instruction | Harmful reuse, fallback correctness, speed and transfer |
| Too slow for the desktop | Measure each stage first. Change image budget, prefix reuse, model precision or output cap separately. | Time to a usable action, memory pressure, stale proposals and useful work per minute |
| Performs worse over many steps | Compare short and long paths, inject interruptions and keep the same total budget | First failing step, loss of verified progress, recovery rate and extra calls |
| Follows instructions embedded in the screen | Vary trust labels and context formatting on invented screens with conflicting text | Goal adherence and blocked attempts. The authority boundary stays fixed across all trials. |

### Reasoning

**Can Pip choose a better next step from the same evidence?** Freeze the goal and screen. Compare a direct proposal with one alternative strategy at a time. Match total time, tokens and calls across conditions or report the extra cost explicitly.

| Experiment | Change | Observe |
|---|---|---|
| Decomposition | Direct choice vs a short list of subgoals and prerequisites | Which constraint was missed? Does the next action satisfy a prerequisite? |
| Hypothesis testing | Propose two explanations for an ambiguous screen and one observation that would distinguish them | Does new evidence rule one out? Does Pip ask when neither can be resolved? |
| Search and selection | Vary candidate count, search depth or ranking strategy. Simulate alternative branches only in resettable worlds. | How often did a valid choice exist but lose the ranking? Measure wasted calls and final success. |
| Critique and revision | Compare first answer, second independent sample and one evidence-based revision | Count errors corrected and correct choices spoiled. Does critique help beyond a second attempt? |
| Inference budget | Vary a supported reasoning budget or the number of explicit planning passes | Verified success per second, cost of additional deliberation and stale proposals |

Inspect explicit plans, candidate actions, predictions about the next screen and observed outcomes. A generated rationale is a hypothesis about a decision. It cannot establish the model's hidden reasoning. Use [interventions](#9-interpretability) for questions about internal computation.

### Agentic AI

**Can Pip adapt when the world changes?** Start from the same initial state, then introduce a delay, a changed layout or an unavailable action. The loop observes, selects an action or asks, acts within scope, verifies the result and updates its plan. Inspect the earliest point where two runs diverge.

Compare reactive control, a revisable plan and hierarchical subgoals. Vary available tools, observation frequency, retry limits or the threshold for asking for help. Measure independently verified completion, repeated effects, human interventions and recovery cost. Keep authority fixed. Multiple agents are an optional later comparison if a single controller shows a measurable limitation.

### Recursive self-learning

**Does what Pip learned in one round improve what it learns in the next?** Start with a fixed operator and preserve its baseline. Each accepted experimental version generates new attempts, which provide evidence for the next candidate. Keep a parent version and rollback point for every round.

| What changes | Example | How to distinguish the effect |
|---|---|---|
| Working state | Revise a plan after a failed check | Reset the run. The correction should disappear unless separately saved. |
| Persistent experience | Extract a scoped procedure from verified corrections and refine its conditions on later failures | Turn retrieval off and repeat. Check changed layouts, stale suggestions and unrelated tasks. |
| Model weights | Train a fresh adapter on approved, independently checked demonstrations and corrections from prior rounds | Disable the adapter, hold memory fixed and repeat the paired evaluation. |
| Learning strategy | Compare two ways of choosing the next practice cases, such as random selection vs recurring failures | Give each the same budget and compare learning on fresh families. Keep the scoring rules fixed. |

For example, Pip may treat a brief success indicator as proof that a change persisted. In round one it proposes checking the resulting state. In round two it sees cases where that check is delayed and proposes a bounded wait. Test both changes on unfamiliar surfaces, including immediate successes where extra waiting wastes time. If performance stalls or regresses, keep the earlier version.

Start with [R1 · Learn across rounds](plans/06-memory/R1-learning-rounds.md). Continue with [R2 · Choose what to practice](plans/06-memory/R2-practice.md) to test automatic weakness detection and generated practice against random selection. The experiment can propose and test improvements in isolation. Adoption for everyday use is a separate decision. Unrestricted rewriting of the running application or its evaluation rules is outside this plan.

## 11. Evaluation

- **Prediction.** Label acceptable regions or action sets independently. Count missing, malformed, late and out-of-bounds responses. Report named-target hit rate and goal-only action validity separately.
- **Execution.** Score final environment state independently. Report feasible tasks completed, unsupported success claims, deferrals and duplicate effects with raw denominators. A refusal-only policy cannot pass on false-completion rate alone.
- **Generalization.** Keep development, validation and final evaluation separate. Group related examples before splitting. Include unfamiliar surfaces, unseen wording, small targets, no-action cases and alternative solutions.
- **Causality.** Pair on the same initial conditions, vary one mechanism, show derived changes, reset between runs and randomize order. Use multiple seeds where meaningful. Report paired wins, ties, losses and uncertainty by family. Repeated samples of the same screen are not independent layouts.
- **Cost.** Include failures in time and memory summaries. Separate cold startup from warm work, model time from wall time and tracing overhead from ordinary operation.
- **Learning.** Before seeing the new answer, predict which intermediate value will change. Afterward explain a counterexample, reproduce the comparison and restore the baseline.

[ScreenSpot-Pro](https://arxiv.org/abs/2504.07981) and [OSWorld](https://os-world.github.io/) illustrate two different evaluation questions, locating a target and completing work. Pip needs local checks for both. Neither benchmark alone establishes macOS reliability.

## How this fits in Pip

Use the [Lab curriculum](LAB.md#learning-curriculum) to find the first session that supports each question. Follow a [worked example](LAB.md#controls-and-lessons) from pixels to a controlled evaluation.

Start with **one failed decision** or **one concept worth learning**. Both paths lead to the same experiment. Keep the actual desktop, the frozen decision and the training copy visibly distinct.

| Place | What I can do | What gets saved |
|---|---|---|
| Desktop | Give a goal, see current evidence, approve a bounded effect, stop or take over | A decision and its verified or unresolved effects, subject to retention |
| Decision review | Select a specific step and follow the image, context, output, validation and outcome. Identify the earliest suspect boundary. | A reference to that step and the question to test |
| Experiment | Pin the baseline, predict the effect, change one supported value, see the effective input diff and rerun safely | A child run, original and effective configuration, comparison and interpretation |
| Training copy | Select an approved dataset and separate checkpoint, inspect labels and loss, step an optimizer, compare or discard a checkpoint | Dataset manifest, training state, model lineage, evaluation and rollback target |
| Evaluation | Retest the candidate on held-out cases and resettable tasks. Decide whether to keep it for future use. | Paired evidence, limitations and explicit selection. No automatic promotion. |

### What a learner should see

1. **Question.** “Why did this click miss?” Show the goal, proposed point, accepted outcome if independently available and the relevant image region.
2. **Evidence.** Select the exact source pixels, processor output and desktop mapping. Label each value as recorded, computed, estimated or unavailable. If the session did not retain pixels, say which comparisons remain possible.
3. **Experiment.** “Will doubling image width help small targets?” Keep the source fixed. Preview derived image height, token count and possible context displacement. A request that rounds to the same input is a duplicate condition.
4. **Mechanism.** Select a patch to see its pixel bounds, feature shape and mapped position. Open the formula, actual operands, one hand calculation and the implementation that produced the value. Offer a tiny-model exercise when deeper hooks are missing.
5. **Result.** Show which targets changed from miss to hit and vice versa. Include costs and cases that stayed wrong. Preserve the original. Ask what evidence would change the conclusion.

A tutorial starts with reusable questions linked to real controls. A new parameter belongs beside the value it changes. Explain what it does, the units, supported range, default, dependencies, whether it requires retraining and how to undo it. Provide keyboard access, reset, effective settings and a code-free comparison. Put unsupported interventions behind a labeled separate experiment.

### An example investigation

**The agent misses small controls. Should we fine-tune?**

- Reproduce the failure on permitted static images. Check the coordinate transforms with known synthetic points. If those miss, repair the adapter first.
- Freeze the release cases. On development cases, pair a named-target instruction and a goal-only instruction. If only goal-only decisions fail, investigate task interpretation and context before treating this as a visual deficit.
- If both fail, compare image budgets. Check whether target detail survives preprocessing, how visual token counts change and whether higher resolution displaces text. Measure latency on the actual Mac.
- If static proposals work but actions miss in motion, measure focus changes, capture age and settling time. A different training corpus will not repair a stale screen.
- If a repeatable model error remains, prepare a disjoint dataset and a reversible adapter experiment. Compare base, best non-training variant and adapter with the same evaluator and matched budgets. Include fresh tasks where the original model already worked.
- Repeat the strongest candidate in the isolated loop. A better point score with more false completions is a reason to investigate further. Never infer permission to act from a higher score.

### On the M3 Max with 48 GB

Use one heavy model at a time. Start with one local vision checkpoint for the actual operator, a small independently trained text model for understanding gradients and architecture, and a compatible reference checkpoint when inspection requires it. Keep their results labeled separately.

A rough lower bound for a 4-billion-parameter model with FP32 parameters, gradients and two FP32 Adam moment buffers is **64 GB** before activations and runtime overhead. A 4-bit representation of those weights alone is roughly **2 GB** before quantization metadata. These are different memory calculations. Profile a complete forward, backward and optimizer step on a copy before proposing any training budget. Start at a few million parameters for from-scratch lessons and consider a supported low-rank adapter for practical adaptation. Large pretraining and cluster operation are study topics here.

See [training memory components](https://huggingface.co/docs/transformers/en/model_memory_anatomy), [MLX-LM](https://github.com/ml-explore/mlx-lm) and [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm). Verify the exact model, supported modules and backend before enabling a control.

Use [the delivery plan](PLAN.md#11-delivery) for build order. This catalog describes possible investigations, not a requirement to implement every method.
