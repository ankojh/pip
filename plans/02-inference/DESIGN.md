# Stage 2 · Inference and grounding

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## Did Pip misunderstand the request or miss the target?

Reopen the June 16 mistake. You want to know whether Pip can locate a specific heart when you tell it exactly which one.

### What you see

The original instruction and answer sit above the saved picture. The date, proposed point and actual model input are visible together.

### What you do

Choose **Give a precise instruction**. Ask for the heart on the June 18 sunset directly. In this example Pip locates it. Keep the image identical and highlight only the words that changed.

### What you can inspect

Open **Inspect input** to see the prompt broken into tokens, the small pieces the model reads. Step through the image grid, output tokens and parsed point. Compare repeated samples or a shorter output limit separately.

### Technical details · Prompt and decoding

Highlight each changed prompt span in the serialized input and map it to tokenizer IDs. Show the output cap, stop reason, generated tokens, raw action and parse status. Compare named-target grounding and goal-only validity separately. Only show token probabilities when the backend exposes them.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

When the saved image has expired, explain what was discarded. Keep the saved timing visible and disable a rerun until a source is supplied. Show partial output as invalid when the response limit cuts off a coordinate.

### What this teaches

A more explicit request helped on this picture. More examples are needed to separate language, visual detail and chance.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

## Build sessions

- [06 · Reopen a decision](./06-evidence.md)
- [07 · Explore tokenization and decoding](./07-tokens.md)
- [08 · Diagnose grounding failures](./08-grounding.md)
