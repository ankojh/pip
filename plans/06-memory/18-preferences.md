# 18 · Review a remembered preference

[Stage 6 · Experience and memory](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [17 · Compare planning strategies](../../plans/05-context/17-planning.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## Which facts are allowed to outlive a run?

Let the user review a candidate preference, its source, scope and expiry. Follow [knowledge management](../../LAB.md#knowledge-management). Separate read and write permissions. Support edit, reject, approve, quarantine, reviewed export and delete. Keep working state, inference caches and approved knowledge separate. Begin with local structured lookup and show retrieval reasons.

**Scope limit** · No implicit write permission, secrets or stored approvals.

## Acceptance checks

- Change the active goal to conflict with a saved preference. Verify the latest explicit instruction wins.
- Reject an expired or out-of-scope item. Delete an item and check derived indexes, summaries and subsequent input.

## Handoff

**2026-12-13 · Experience.swift.** Read consent, scope and expiry checked. Verify owner review and export. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the write policy, deletion coverage and one before-and-after context diff.

Next session · [19 · Validate a reusable procedure](../../plans/06-memory/19-procedures.md)
