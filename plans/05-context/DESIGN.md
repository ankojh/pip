# Stage 5 · Context and planning

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## What if Pip forgets what “that one” means?

You first say “I like the June 18 sunset.” Later you say “Favorite that one.” The screen contains two sunsets.

### What you see

The selected decision shows the current sentence and picture. The earlier message is missing. Pip asks which sunset you mean.

### What you do

Choose **Include earlier message**. The earlier sentence appears just above the new request. Predict again. The June 18 photo now has a proposed pointer. Keep the heart empty in Lab.

### What you can inspect

Inspect the ordered input. Highlight included and omitted blocks, token costs and the output reserve. Show the exact difference before running. **Save preset** remembers settings without granting authority.

### Technical details · Context assembly

Show every eligible block in assembly order, including omitted blocks. For each block show source, trust, token cost, inclusion reason and the exact available text. Compare the serialized prompts with template overhead included. Break down the context limit into input, output reserve and unused capacity. Show an overflow before inference. Keep sampling settings and image hash aligned across the pair.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If adding history removes an older summary, highlight both changes. When required content cannot fit, show the exact shortfall and block the run.

### What this teaches

The model received a clue from this conversation. The next run still starts without a saved preference.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

### Reviewed sequences

In Assistant, review each step on a disposable surface. At a handoff show the source fact, proposed text and destination side by side. **Switch windows yourself** pauses the run. After the person resumes, show a fresh preview of the destination and request approval for just the next action. Keep Lab comparisons isolated.

## Build sessions

- [15 · Edit context blocks](./15-context-blocks.md)
- [16 · Save a reproducible comparison](./16-presets.md)
- [16a · Review a sequence in one window](./16a-reviewed-sequences.md)
- [16b · Review a cross-app handoff](./16b-cross-app.md)
- [17 · Compare planning strategies](./17-planning.md)
