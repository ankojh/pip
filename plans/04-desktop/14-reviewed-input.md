# 14 · Deliver one reviewed click

[Stage 4 · Controlled macOS use](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Blocked

Read the handoff from [13a · Record intent before input](../../plans/04-desktop/13a-action-journal.md). Verify the checkout before continuing.

## Can a person interrupt the decision before it changes the desktop?

Allow one bounded Core Graphics click on a disposable authorized surface after explicit review. Bind approval to the observation, position, target and action. Use a review surface that preserves destination focus. Recognize only the explicit approval gesture inside Pip for the bound proposal. Outside or unattributable activity cancels approval. Commit the intent through the Session 13a journal. Recheck cancellation, focus, scope, transforms and freshness immediately before posting. Afterward verify and pause. Provide an independent stop path.

**Scope limit** · No typing, shortcuts, external effects, live accounts or unattended desktop runs.

## Acceptance checks

- Confirm that the review gesture itself allows one action, double approval cannot send twice and a journal failure prevents dispatch. Verify a missing outcome blocks replay after restart.
- Simulate focus change, shifted target, lock, permission loss and user activity between approval and dispatch. Require a fresh decision. Confirm late responses cannot act.
- In authorized manual review, inspect one successful click, takeover and a hung worker. Record any untested race and block unsafe paths.

## Handoff

**2026-12-13 · Rehearsal.swift and PipSurface.** Built disposable review path. No real clicks tested. Requires permissioned focus and interruption review. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the tested surface scope, stop behavior and remaining limitations before expanding input.

**Stage review** · Authorized checks on disposable surfaces demonstrate accurate capture and targeting, reliable takeover, no unexpected input and evidence for every completion claim.

After review · [15 · Edit context blocks](../../plans/05-context/15-context-blocks.md)
