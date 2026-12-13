# Stage 3 · Isolated agent loop

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## Can Pip check its own work?

A practice library looks and behaves like a photo app. Its contents are disposable. The real library stays untouched.

### What you see

Pip has picked the June 18 heart. The timeline is paused just before the click. The goal is still open.

### What you do

Choose **Run one step**. The heart fills. The next state says “Checking whether it saved.” Choose **Check Favorites** to see whether the intended photo appears there.

### What you can inspect

Select the timeline row to compare before and after. Show the independent practice-world result after the run. **Reset world** restores the original library. **Stop** cancels queued actions.

### Technical details · State transitions

Select one simulated action. Follow its intent ID through dispatch, the next observation and the verifier. Show the expected transition, observed difference, deadline and outstanding uncertainty. After the trial, compare the agent claim with the independent world score. Keep hidden state out of future model inputs.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If saving times out, show “The heart changed, but I could not confirm the save.” Offer a fresh observation or handback. Do not toggle it again.

### What this teaches

The filled heart is immediate feedback. Seeing the same photo in Favorites after reopening is stronger evidence.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

## Build sessions

- [09 · Build resettable worlds](./09-worlds.md)
- [10 · Act once and verify](./10-single-step.md)
- [11 · Run, stop and recover](./11-bounded-loop.md)
