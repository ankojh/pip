# Pip development results · 13 December 2026

[Run the app and tests](../README.md) · [Frozen pilot rules](protocol.md) · [Delivery and release criteria](../PLAN.md#11-delivery)

This is a local development build. Work continued in isolated environments across stages as requested. No desktop promotion gate has passed. The app has no path to send input to an arbitrary captured window. General desktop use, automatic cross-app execution and automatic adoption of learned weights remain disabled.

## Verification follow-up · 13 December 2026

The current local bundle compiled and passed signature verification. Ran `uv sync --frozen`, `swift build`, `swift test`, `.venv/bin/python -m pytest -q worker`, `env PIP_MODEL_TEST=1 PIP_RENDER=1 PIP_PILOT_SEED=31 swift test --no-parallel`, `./scripts/build-app.sh`, `.venv/bin/python -m compileall -q worker` and `git diff --check`. The full Swift run passed 25 tests, Python passed 23. Tests that exercise a real model check the protocol, counters and safety boundaries. The independent scores below measure behavior.

**Live app.** The older active process initially lacked Agent. After relaunching the new bundle, the first scrolling task produced a proposal with no coordinates or distance. The host rejected it. Updated the grammar to require fields for each action and use explicit scroll direction with a positive distance. Tightened the missing-control scorer to reject deferrals after an attempted action. In the live simulator, the model scrolled to rows 5–8, selected Birch, and the host confirmed state. Inspected the first observation and forked it. The one-step lesson reduced loss from 1.407606 to 1.307354. A 50-step unsaved training run reduced held-out token loss from 3.90689 to 2.78519 with the rank-2 adapter and recovered the original logits on removal. The synthetic reward lesson reported base 14/80, SFT 59/80, DPO 52/80 and REINFORCE 50/80. Checked six workspaces at each of two sizes and appearances. Moved the coordinate display outside the image after it covered a heading in the narrow layout. Verified the corrected Memory render.

**Mac input.** Opened helper A and entered an invented goal. The focus check rejected review. Pip reported screen recording, event posting and Accessibility unavailable. The user approved enabling both Mac permission settings for Pip, but the console locked before Settings became accessible. No permission was changed or live input posted. Successful capture, real reviewed actions, manual transfer, takeover, revocation and crash recovery still need a logged-in Mac. Live model download, removal and forced system pressure were also left untested.

**Paired simulation.** Seed 0 was used during diagnosis. After changes, direct scored 5/5 and planning scored 4/5 there. Additional layouts 31 and 32 used the same five development families, 512 px, greedy constrained decoding, 96-token output cap, disabled retrieval and alternating order. Each trial allowed 8 actions, 18 calls, 48,000 tokens and 180 seconds. Timings below sum worker calls per trial including failures. The pilot performed warmup predictions before pairing. See [all 20 results](agent-pilot.jsonl).

| Mode | Select two | Scroll | Field | Transfer | Missing | Calls | Tokens | Total | Median | Nearest-rank p95 | Peak MLX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 1/2 | 1/2 | 2/2 | 2/2 | 1/2 | 36 | 20,083 | 29.43 s | 2.31 s | 6.25 s | 4.15 GB |
| Plan | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 | 19 | 10,854 | 17.60 s | 1.80 s | 2.85 s | 4.14 GB |

Both scored 7/10. Each won two pairs, with six ties. Both failed a scroll layout. One incorrect transfer was blocked. One missing-control case led to repeated clicks. No observed false finish. The critic and vote abstained on their separate sample. These are small related samples, insufficient to change defaults or allow autonomy.

**Frozen grounding.** Ran `.venv/bin/python worker/fresh.py` and `.venv/bin/python worker/evaluate.py locate choose missing`. The 16-case format pilot scored 8/8 constrained and 6/8 unconstrained. The broader unconstrained pilot at both 512 and 1024 scored 8/8 named targets, 7/8 indirect goals and 0/2 missing targets per size. The different deferral results across families are a reliability concern. These layouts were previously seen.

**Learning.** Ran both `worker/learning.py` conditions on synthetic examples at seed 17. The recursive candidate tied V0 at 6/6 validation, so the selection gate rejected it and stopped recursion. V0 scored 6/6 final versus 5/6 for the single-update control. The targeted run found no recurring diagnostic errors, reused the random cases as designed and retained V0 in both arms. Neither experiment demonstrates improvement. No operator weights or persistent rules changed.

## Implementation follow-up · 13 December 2026

Ran `swift build`, `.venv/bin/python -m compileall -q worker`, `git diff --check` and `./scripts/build-app.sh`. The Swift targets compiled, Python sources compiled and the local app bundle passed the build script’s signature check. The user deferred tests. No new runtime scores, GUI checks, desktop events, model loading or training runs belong to this pass. The results below describe the earlier build only.

- Decision now includes host-side labels, instruction pairs, saved learning notes, sampling controls and optional top-token traces. Check recorded distributions and sampling against actual model output.
- Agent includes five development worlds, direct, plan, critic and vote modes, paired runs, forks and explicit simulation checkpoints. Check a new layout and seed for each task, including wrong-source transfers, missing controls, cancellation and stale restorations.
- Observe includes read-only guidance and separate reviewed helper sequences. The new helper code supports clicks, bounded scrolling, approved text and manually mediated switches. Verify permission loss, changed fields, takeover, focus, delayed effects and crash recovery before promotion. No autonomous desktop path is available.
- Memory now previews cue conflicts and exclusions. Research includes configurable tiny training, synthetic preference learning, GPT-2 interventions and vision-based procedural updates. Check splits, negative controls, deletion and reproducibility. No eligible training set or model-specific adapter feasibility run exists for the desktop checkpoint.

## Earlier build · reproduction

- Ran `uv sync`, `swift build`, `./scripts/build-app.sh` and launched the resulting bundle with `open .build/Pip.app`. Package signature verification passed. Confirmed the running process. The separate live window inspection tool failed to attach.
- Ran `env PIP_MODEL_TEST=1 PIP_RENDER=1 swift test --no-parallel`. All 20 tests passed with the cached models, including cancellation, real paired predictions, saved evidence, source removal, fixtures, journal failure and simulated recovery. The tests measure limits and collect failed model trials, so a passing suite does not mean the model solved all tasks.
- Ran `.venv/bin/python -m pytest -q worker`. All 10 tests passed. Checked hashes against existing Qwen files. No live download, trash operation, credential use or OS permission grant was tested.
- Ran the pilots using `.venv/bin/python worker/check.py 0 1`, `.venv/bin/python worker/evaluate.py locate missing`, `.venv/bin/python worker/evaluate.py choose` and `.venv/bin/python worker/fresh.py`. The first two evaluation logs use the original parser. The later worker accepts one wrapped action. Historical scores stay unchanged.

## 1 · Frozen decision

The internal walkthrough opened the example, predicted at 512, generated a 1024 variant, compared tensor hashes, reset to the original trial, saved and reopened its data. The real Swift-to-Python path also generated a proposal on an invented audio library. JPEG orientation, replacement of source bytes, margin rejection, keyboard controls in code and synthetic dark and light rendering were checked to different depths. A new learner has not tested discoverability. The Stage 1 review is provisional.

The Qwen3.5 4B 4-bit snapshot was available locally. The original Qwen3-VL candidate remains untested. The machine ran MLX with Metal. The first 512 development run took 9.24 seconds including loading and checksums. Use warm timings for comparisons. MLX peaks omit other processes and some system memory.

| Original pilot | Edge | Correct | Warm median | Observed max | Peak MLX |
|---|---:|---:|---:|---:|---:|
| Named | 512 | 5/8 | 0.57 s | 0.68 s | 3.87 GB |
| Named | 1024 | 7/8 | 1.00 s | 1.16 s | 4.25 GB |
| Outcome | 512 | 2/8 | 0.65 s | 0.67 s | 3.88 GB |
| Outcome | 1024 | 4/8 | 1.10 s | 1.18 s | 4.24 GB |
| Missing | 512 | 0/2 | 0.65 s | 0.66 s | 3.88 GB |
| Missing | 1024 | 0/2 | 1.19 s | 1.19 s | 4.24 GB |

[Original named and missing cases](locate.jsonl) · [Outcome cases](choose.jsonl). For named targets the larger setting gained two hits with six ties and zero losses. Each size group had only four images. The original parser rejected many responses, so the results confound response format with targeting.

## 2 · Input and decoding

A constrained format is available as a separate setting. On [fresh layouts](format.jsonl), without constraints the newer parser scored 4/6 visible targets and 2/2 deferrals, with two invalid responses. Constrained generation scored 6/6 and 2/2. No estimate of production reliability follows from eight related cases. The scorer sees accepted rectangles and the prediction worker does not. Context budgets were tested against actual tokenizer output. Missing payloads cannot be restored from timings.

## 3 · Practice loop

At seed 3, the three selection variants yielded an invalid response, a repeated state and one verified goal with ordinary decoding. The grammar condition completed all three. These are related layouts. A second seed and memory conditions exposed further misses. Independent state checks rejected false completion and duplicate pending effects. The simulator supports model-generated clicks and manual handoff exercises. General tool selection and robust recovery across unrelated live tasks remain open.

## 4 · Desktop boundary

Vision-only, structure-only and mixed synthetic requests reached the local checkpoint. Visual token counts were 160, 0 and 160. The repeated-label structure lacked enough information to identify the correct recording. The mixed condition selected its target. No user window was read.

The journal tests used inert adapters. The review implementation addresses only a disposable child PID after a fresh screenshot and explicit approval. Its operation under real focus shifts, permission revocation, lock, hover, multiple displays, event delivery and takeover is unverified. Stop cannot reverse an already posted input. A selected ordinary window supports read-only inspection only. Confirm this path manually with the disposable helper before calling Stage 4 complete.

## 5 · Context and planning

A long untrusted note was omitted while a smaller one fit. With the same budget at seed 2, direct selection achieved 2/3 goals and a short plan request achieved 0/3 with invalid outputs. Extra output length can confound this result. Leave planning optional. The handoff simulator passed in both directions, rejecting an unexpected third surface and duplicate writes. Scrolling, field focus and typing remain simulation-only. Neither real cross-app handoff nor a real multistep approval sequence has passed.

## 6 · Experience

Seed 1 with constrained responses yielded 2/3 completions without a note, 2/3 with a relevant suggestion and 1/3 with a misleading one. No improvement established. A reviewed example generated an editable procedure. Forgetting its source cleared a dependent inspection in a temporary SQLite store. Automatic generalization tests for arbitrary demonstrations are pending. Demonstrations stay outside training.

The practice selection exercise uses a synthetic wait rule and two rounds. Seed 17 gave the parent 30/80, random and single-update 38/80 each, targeted 55/80. Targeted practice used 168 test ticks versus 107 for random. These are fresh draws within four delay classes. This result measures a procedural rule, without updating the operator or demonstrating transfer to new task families.

## 7 · Recovery

Tested synthetic delayed writes, unknown outcomes, changed destinations, a crash gap, budget expiry and paused restore. The app blocks continuation of a saved pending intent. It cannot reconstruct a lost desktop. Matched switching across multiple real vision checkpoints, pressure and disk exhaustion tests, sustained operation and autonomous desktop use remain open.

## 8 · Reference and training

Using the separate GPT-2 CPU fp32 checkpoint, the independent forward pass matched top token with maximum logit error 0.000168 at tolerance 0.002. No-op error was zero. Query reconstruction error was about 0.00000125 at layer 5, head 3, position 2. Head suppression changed the original winner logit by +0.00525, adjacent head control by +0.12821. The winning token stayed the same and the base output was restored exactly. This result does not explain Qwen.

One-step gradients agreed with finite differences. Tiny training resumed with the same final loss as uninterrupted training. A 50-step teaching run achieved 0.078 training loss and 4.926 validation loss. A separate rank-2 text adapter reduced another unseen token loss from 3.907 to 2.785. Removing it recovered the base logits. No adapter has been trained for the desktop model. That requires disjoint approved corrections, evidence the error persists after inference fixes, and a separate model-specific feasibility check.
