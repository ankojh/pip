# Working on Pip

**Read [PLAN.md](./PLAN.md) before changing this repository.** It is the product specification and delivery plan for Pip: a minimalist, highly customizable macOS computer-use tool built to work reliably across any desktop task, paired with opt-in side tools for deep manipulation of LLM, agent, reasoning, and RSI flows. Follow the user's current request first. The plan describes intended behavior; verify the actual state of the checkout before assuming anything exists.

## Start a change

1. Check the working tree, applicable instructions, and existing tests. Preserve unrelated edits. For planning-only requests, edit documentation only.
2. Identify the requested capability and the smallest relevant item in [delivery](./PLAN.md#11-delivery). With no more specific direction, start at the earliest unmet milestone (Phase 1 builds flawless computer use before Phase 2 adds L4 side-tool workbenches). Do not scaffold future subsystems early.
3. State the user outcome (main computer-use capability vs. secondary side tool), the progressive-disclosure level it lives at (L0–L4), the trace/evidence it produces, and how success will be tested. Define an independent evaluation condition before tuning.
4. Read [experience](./PLAN.md#02-experience), [boundaries](./PLAN.md#10-boundaries), and the relevant technical sections. For any customizable control or preset, follow the [customization contract](./PLAN.md#06-customization). For LLM, agent, reasoning, or RSI workbenches, read [side tools](./PLAN.md#07-side-tools). For schema or trace changes, review [evidence](./PLAN.md#05-evidence).
5. Use the project's actual build and test tools in [Runnable commands](#runnable-commands). Keep those commands accurate when setup, lint, type-check, test, or launch behavior changes, and verify them from a clean checkout.

## Runnable commands

Verified on linux-x64 with Python 3.12 through `uv` across the implemented engine milestones M0·1 through M9·2 (synthetic fixtures and deterministic local checks only). The SwiftPM app is macOS 14+ only; see the caveat below.

```bash
# 1. Create the environment and install the editable engine + dev tools.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Lint, type-check and test (what `make check` runs).
.venv/bin/ruff check engine tests
.venv/bin/mypy engine
.venv/bin/pytest -v

# 3. Launch the permission-free IPC handshake (no screen capture, no desktop effect).
.venv/bin/python -m pip_core.ipc.handshake

# 4. Regenerate the committed Schema v1 goldens after a contract change.
.venv/bin/python -m pip_core.schemas.generate_goldens
```

Equivalent Make targets: `make setup`, `make lint`, `make typecheck`, `make test`, `make handshake`, `make check`.

Expected result across the M0·1–M9·2 engine: `ruff` and `mypy` report no issues,
and `pytest` passes the full Linux-runnable suite with only the real-model
Apple-silicon paths skipped. The suite covers schema goldens/validation/hooks,
IPC framing/envelope/session/queues/ledger/control-plane/live socket/subprocess
handshake, catalog/perception/models, operator state machine/context/ledger/
policy, contracts, store, the M2 decision stack and closed-loop benchmark,
experiments/compare, decoder lab, eval, memory, reasoning, LLM internals,
research session, network extensions, training (SFT/DPO/GRPO), weights,
M4 crash-safe checkpoints and Phase 1 release suite, M8 training firewalls,
M9 RSI policy/safety-lock/split-firewall/gates/lessons, M9·2 promotion,
search, watchdog and Tier B/C extensions, workbench/customization surfaces,
and Python-Swift parity. The skipped paths require local Apple-silicon
real-model weights and native macOS capture/actuation; the handshake prints six
steps and exits 0 while confirming socket mode `0o600` and
`pre_dispatch_check=not_run`.

Evidence boundaries are explicit: all Linux-runnable checks are
`synthetic_automated` fixture evidence. They do not establish real-model VLM
accuracy, native macOS capture/input-dispatch reliability, or native
Stop/Take Over behaviour under load. The three skips are the real-model
Apple-silicon paths that no Linux host can exercise.

Swift caveat: `swift build && swift test` requires macOS 14+ with a Swift 5.9+
toolchain and is **unverified (macOS/SwiftUI excluded on linux-x64)** here. The
scaffold lives in `app/` and shares the committed goldens under
`schemas/v1/goldens/`. Cross-language contract parity (wire keys, enum raw values,
shared constants, manifest coverage) is still checked automatically on Linux by
`tests/swift/test_swift_parity.py`. Labels used in reports: synthetic fixture /
unverified platform — never claim native actuation evidence from this suite.

## Core engineering principles

- **Computer use first.** The main product is a rock-solid, general macOS computer-use operator—accurate perception and Retina/multi-display grounding, reliable input dispatch, multi-signal verification, recovery, and instant Stop/Take Over. Side tools for LLM, agent, reasoning, and RSI manipulation are secondary workbenches built on the same typed runtime contracts; never let them slow down, destabilize, or clutter the main operator.
- **Minimal by default, deep on demand.** Keep the default L0 floating bar whisper-quiet and uncluttered. Reveal deeper controls strictly through progressive disclosure (`L0 Minimal Bar → L1 Quick Controls → L2 Step Drawer → L3 Stage Tuning → L4 Side-Tool Workbenches`). Never push advanced knobs, telemetry panels, or side-tool chrome onto everyday surfaces.
- **Keep Pip general.** Build an operator that can observe, ground, reason, act, verify, and recover across unfamiliar apps and workflows. No privileged app, hardcoded target, lookup table of answers, or scripted success path. Keep evaluator ground truth strictly outside the operator's inputs.
- **Screen-first baseline, honest capabilities.** Pixels plus mouse/keyboard are the universal default; optional channels (macOS AX, OCR, window metadata, DOM) must be explicitly labeled and composable. Use startup capability detection. Never fabricate model internals, logprobs, scores, or verification outcomes.
- **Real, reversible customization.** Every user-facing knob, hook, or override must reach real runtime behavior, show up in recorded traces/diffs, persist cleanly in profiles, and support reset. Disable unsupported controls with a clear reason instead of silently ignoring them. Support keyboard access and safe predict-only previews without requiring source edits.
- **Strict execution and RSI boundaries.** Separate prediction/reasoning from actuation. Route every real desktop effect through the permission, consequence, and pre-dispatch stability boundary. Keep replays, interventions, weight surgery/merges, standalone training jobs, and RSI cycles isolated on cloned checkpoints with live input disabled and base weights immutable. An RSI flow must never weaken permission gates, consequence approvals, Stop/Take Over, privacy redaction, or evaluator isolation; any promoted self-improvement must pass held-out regression checks and remain versioned with one-click rollback.
- **Safe test environments and privacy.** Develop against synthetic, resettable worlds or disposable local surfaces. Never exercise live personal accounts, grant system permissions, publish private artifacts, or send external communications as part of tests. Keep personal captures, traces, prompts, model weights, API keys, and local databases outside the repository. Use invented fixtures and keep test examples from becoming production assumptions.

## Shared contracts and handoff

Name one producer/consumer contract owner, its golden fixture and exact integration command before parallel construction. Shared package manifests, entry points and integration suites have one writer per wave; acceptance waits for all consumed peers to merge. Label evidence as synthetic, real-model, already-authorized disposable-native, or unverified. Proposed commands in tickets are not results: the first runnable component must document and verify setup, tests and launch from a clean checkout. Keep runtime captures, weights and results outside the repository.

## Finish a change

Apply the relevant [verification checks](./PLAN.md#12-verification). Report the milestone, changed files, progressive-disclosure level touched, commands actually run, results, remaining gaps, and next dependency. Distinguish automated checks, manual review, and untested claims. Never mark a milestone complete on the strength of a mock alone.

Keep the plan and these links current whenever an interface, constraint, or decision changes. Record important tradeoffs where the affected requirement lives. Do not duplicate the whole plan in this file or create a second roadmap. Commit or publish only within the scope of the current request.
