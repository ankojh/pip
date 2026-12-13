# Pip handoff · 13 December 2026

**Resume with one reviewed click in a disposable Mac window.** The simulator and local research tools run. No real input has been delivered by Pip in the latest test pass. Keep personal applications read-only and leave autonomous desktop control disabled.

Read [AGENTS.md](AGENTS.md), [the desktop boundaries](PLAN.md#10-boundaries) and [the latest measurements](evidence/RESULTS.md#verification-follow-up--13-december-2026). The stage files contain the individual acceptance checks. This file gives the order in which to run the outstanding work.

## 1. Get the right build running

The implementation is on `codex/session-01-frozen-screen`. The original documentation commit is `ee562d4`. The development machine is an Apple M3 Max with 48 GB unified memory. Use a logged-in, unlocked graphical session for live testing. Keep the Mac awake through the review.

For an existing checkout, start here. Inspect any local edits before switching branches or updating.

```sh
cd ~/b12/pip
git status --short --branch
git log -4 --oneline
git rev-parse HEAD
```

For a fresh checkout only, use the implementation branch explicitly.

```sh
git clone --branch codex/session-01-frozen-screen https://github.com/ankojh/pip.git ~/b12/pip
cd ~/b12/pip
```

Use macOS 15 or newer, Swift 6, uv and Python 3.12. Quit any older Pip process normally after checking for unresolved input. Reuse the current bundle if it is already built from this checkout. To build from source, run

```sh
uv sync --frozen
./scripts/build-app.sh
codesign --verify --strict .build/Pip.app
open .build/Pip.app
```

The launch window should have **Agent**, **Decision**, **History**, **Practice**, **Observe**, **Memory** and **Research**. An older running process previously hid the Agent tab even after a successful rebuild. Quit and reopen the bundle if that happens. The app references this checkout’s Python worker and virtual environment. Rebuild if the checkout moves. Keep the bundled PipSurface executable alongside Pip.

- The local vision checkpoint is `mlx-community/Qwen3.5-4B-4bit`, revision `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`. See [the model manifest](worker/models.py). The pinned cache is the default. A managed download is optional.
- The separate GPT-2 CPU lessons use `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Both models were cached on the development Mac. No model weights are in Git.
- Keep `~/Library/Application Support/Pip/` private. It contains local history, the input journal and any saved teaching checkpoint. Never clear it to make a blocked test pass.

## 2. Resume the blocked Mac session

Last observed state: helper A launched, the goal field accepted invented text and the focus check stopped review. **Check access** reported Screen recording, Event posting and Accessibility unavailable. The owner confirmed both permission changes for Pip in the previous session. The Mac locked before System Settings became accessible. No permissions were changed. That confirmation did not authorize input in personal apps.

1. Open **Observe → Reviewed practice → Check access**. Record all three statuses separately. Check the final bundle at `~/b12/pip/.build/Pip.app` with identifier `dev.ankojh.pip`.
2. If access is missing, complete the approved setup in **System Settings → Privacy & Security → Screen & System Audio Recording** and **Accessibility** for that Pip bundle only. The owner handles any authentication prompt directly on the Mac. Follow the active session’s permission rules. Do not edit the privacy database or grant the terminal or Python broad access.
3. Relaunch Pip and check access again. Event posting is a separate preflight result. If it still fails, record the exact status and stop the live input path. Recheck after a rebuild or a change of bundle location.
4. Inspect **Recent input history**. If an intent is unresolved, compare it with the actual helper before deciding whether the effect occurred. If evidence is insufficient, leave it unresolved. Do not replay it or start a second write.

## 3. Run the live checks in order

Use invented content only. Disable memory reads and clear Decision notes for this baseline. Start with the default checkpoint, 512 px, greedy decoding and Direct mode. Set a small action and time budget. Record the actual settings and visible outcome for each attempt. The helper shuffles its rows and generates a new reference, so use the labels visible in the current window.

| Check | Procedure | Evidence required |
|---|---|---|
| Read-only capture | Open helper A from Reviewed practice. Switch to read-only observation, list windows and select only that practice surface. Capture once with the default mask. Inspect Guide me on the copy. | The title area is masked. The selected window alone is shown. No input or background recapture occurs. |
| Cancel and expiry | Return to Reviewed practice. Choose a visible unselected row. Enter a goal to select that row. Begin review and use **Show selected window** during the five-second countdown. Cancel the first proposal. On a fresh proposal wait over 15 seconds. | Both attempts leave the selection count unchanged. A new approval requires a new observation. |
| One real click | Repeat on a visible row. Review the goal, helper letter, highlighted point and expected effect. Approve once only if they all agree. | Exactly one row changes, the count increases by one and the journal shows pending then sent. Compare the actual window with both captures before recording the verdict. |
| Scroll and reobserve | Ask for a currently hidden row. Approve at most four lines over the list. Verify visible rows, then choose **Observe & resume**. | The list moves in the indicated direction. A later selection needs a fresh proposal and approval. |
| Focus and type | Start with a fresh empty title. Enter an invented phrase of up to 24 printable ASCII characters. Review focus and typing separately. | The focused ordinary field receives the exact phrase once. A populated, changed or unverified field must block typing. No submission or clipboard transfer. |
| Transfer in both directions | Open A and B before beginning. Enable manual handoff. Use the source’s displayed reference as the approved phrase. Begin on the source. Verify the proposed fact, manually select the destination and resume. Repeat in reverse with fresh helpers. | Require exact source text, a fresh destination observation, separate focus and write approvals and one matching destination value. A different reference or third window must block the write. |
| Stop and takeover | Exercise Stop during prediction. On separate proposals move the helper, change focus or intervene before approval. | No stale proposal dispatches. No later callback sends input. Stop cannot undo an already posted event. |
| Recovery | First run the isolated journal and recovery tests below. Rehearse a pending or sent outcome only on a disposable test setup where the outcome can be checked independently. | Restart restores a read-only receipt and blocks repetition. No previous approval returns. Record verified, contradicted and unresolved outcomes separately. |

If a check fails, record the first divergent step and stop dependent live tests. Never treat changed pixels or a model’s finish response as proof of success. Keep [Session 14](plans/04-desktop/14-reviewed-input.md), [16a](plans/05-context/16a-reviewed-sequences.md), [16b](plans/05-context/16b-cross-app.md) and [22a](plans/07-long-runs/22a-recovery.md) open until their acceptance checks pass.

## 4. Reproduce the automated results

Run from the repository root. The full Swift command includes the model and render checks. The two Swift runs overlap, so count the full suite once.

```sh
uv sync --frozen
swift build
swift test
.venv/bin/python -m pytest -q worker
env PIP_MODEL_TEST=1 PIP_RENDER=1 PIP_PILOT_SEED=31 swift test --no-parallel
.venv/bin/python worker/fresh.py
.venv/bin/python worker/evaluate.py locate choose missing
.venv/bin/python -m compileall -q worker
git diff --check
```

For a shorter investigation, run just the paired simulator or recovery checks.

```sh
env PIP_MODEL_TEST=1 PIP_PILOT_SEED=31 swift test --no-parallel --filter agentPilot
swift test --filter 'journalReceiptSurvivesRestart|interruptedClick|commitAndCrashBoundaries|reconcile'
```

The last full run passed **25 Swift tests and 23 Python tests**. The [paired results](evidence/agent-pilot.jsonl) contain every trial for seeds 31 and 32. Both modes completed 7/10. Direct used 36 calls and Plan used 19. Both missed the same scrolling layout. One handoff was blocked for a wrong reference. One missing-control case triggered repeated clicks. The broader grounding pilot deferred correctly on 0/2 absent targets at each resolution. These weaknesses block promotion.

The same five task families and previously inspected grounding cases are development examples. For a new generalization claim, reserve unseen families and freeze the scoring rules, limits and regression criteria before inspecting outputs. Keep both failed and cancelled trials.

## 5. Remaining work after the first live pass

1. **Debug incorrect clicks and scrolling.** Reproduce seeds 31 and 32, inspect the first differing proposal, then compare source pixels, transformed coordinates and actual state. Keep the scorer independent. A missing target earns deferral credit only before attempted action. Avoid label-specific or application-specific fixes.
2. **Verify resource and interruption behavior.** Exercise a failed model switch, interrupted managed download, missing shard, low-storage handling and memory-pressure pause in isolation. Do not remove the owner’s cached models or deliberately exhaust the personal Mac. Check deadline and token reservations after restore. See [Session 23](plans/07-long-runs/23-budgets.md).
3. **Verify data handling.** Use invented inputs to check preset export and reimport, restoration after deleting an artifact, memory conflicts, expired cues, quarantine and dependent inspection deletion. Check that minimal exports exclude prompts, local paths and screenshots.
4. **Repeat the learning controls.** In **Research → Self-learning**, enable the local vision model and run seed 17 with targeted practice off, then on. The last recursive candidate tied validation and was rejected. Targeting found no recurring error. Exercise a fresh diagnostic condition with repeated errors before claiming a benefit. No rule should be adopted automatically.
5. **Keep operator adaptation isolated.** The reversible teaching adapter passed its restoration check. The desktop checkpoint still needs approved disjoint corrections, an inference-only comparison and a measured feasibility run under [T3](plans/03-simulation/T3-adapter.md). Do not train on private captures by default.
6. **Finish human review.** Check keyboard-only use, larger text, reduced motion, focus return, multi-display behavior and the first-use learning walkthrough. Keep autonomous control disabled until the [release criteria](PLAN.md#release-decisions) are met.

## 6. Where to look and what to leave behind

| Symptom | First files to inspect |
|---|---|
| Capture, focus, countdown or stale approval | [Desktop.swift](Sources/Pip/Desktop.swift), [Rehearsal.swift](Sources/Pip/Rehearsal.swift), [RehearsalView.swift](Sources/Pip/RehearsalView.swift) |
| Duplicate or uncertain effect | [Journal.swift](Sources/Engine/Journal.swift), [Vault.swift](Sources/Engine/Vault.swift), [journal tests](Tests/EngineTests/JournalTests.swift) |
| Invalid proposal or disagreement | [Planner.swift](Sources/Pip/Planner.swift), [agent.py](worker/agent.py), [vision.py](worker/vision.py) |
| Incorrect score or budget | [AgentLab.swift](Sources/Pip/AgentLab.swift), [Scenario.swift](Sources/Pip/Scenario.swift), [agent tests](Tests/EngineTests/AgentTests.swift) |
| Worker exit, model or training issue | [Bridge.swift](Sources/Pip/Bridge.swift), [models.py](worker/models.py), [research.py](worker/research.py), [learning.py](worker/learning.py) |

Append a dated entry to [evidence/RESULTS.md](evidence/RESULTS.md) and the affected session file. Include the commit, runtime, model revision, permissions, synthetic case, command or UI steps, expected versus observed effect, journal transitions, budget used, pass or failure and the next dependency. Keep real screenshots, prompts, keys, model files and local databases outside Git. Leave an unresolved effect blocked if its outcome is unknown.
