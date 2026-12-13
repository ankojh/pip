# 11 · Run, stop and recover

[Stage 3 · Isolated agent loop](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [10 · Act once and verify](../../plans/03-simulation/10-single-step.md). Verify the checkout before continuing.

## When does a second attempt help?

Run the same step repeatedly under time and action budgets. Track verified conditions and repeated states. Reobserve after interruptions. Stop on unresolved effects and surface a useful question on ambiguity. Add a timeline and independent local cancellation. Implement [simulation breakpoints](../../LAB.md#agent-debugging) before dispatch and after verification.

Use the [agentic AI exercise](../../LEARNING.md#agentic-ai) to pair an ordinary run with one interrupted at the same step. Show the expected transition, new evidence, selected recovery and remaining budget together.

**Scope limit** · Keep execution inside disposable worlds. Do not enable macOS input.

## Acceptance checks

- Pause at each breakpoint. Confirm one step yields at most one action and a stopped callback cannot advance the world.
- Inject a hung worker, delayed callback, unexpected layout, exhausted budget and takeover during each active state. Verify zero dispatches after stop and no repeated uncertain effects.
- Run real-model trials on held-out worlds. Report verified completion, false claims, deferrals, actions, time and repeated states by family.

## Handoff

**2026-12-13 · Implementation follow-up.** Scenario.swift, AgentLab.swift and AgentView.swift add five synthetic tasks, independent outcomes, bounded stepping and simulation forks. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise new seeds and false completion, handoff failure, cancellation and stale state.

**2026-12-13 · Practice.swift.** Repeated state pauses. Constrained decoding solved three seed 3 examples. More disruption trials needed. See [verification commands and evidence](../../evidence/RESULTS.md).

Summarize the recovery baseline and any failures that block the move to desktop observation.

**Stage review** · The same loop handles multiple unseen task families, delayed changes, uncertain outcomes and interruption in resettable worlds. Independent checks catch false success.

After review · [12 · Observe a selected surface](../../plans/04-desktop/12-observe.md)
