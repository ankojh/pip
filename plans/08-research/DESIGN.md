# Stage 8 · Model research

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## Which internal change affects the choice?

You open the saved sunset decision in a separate research model. The question is whether one internal signal carries useful date information.

### What you see

The same two photos stay visible. The word or token being studied is highlighted. The panel identifies the reference model and shows whether the clean and no-change checks agree.

### What you do

Choose **Swap the date signal**. At one selected layer, substitute a recorded activation from the matched June 16 request while the visible request still says June 18. Compare the predicted target with the original and a matched control.

### What you can inspect

Inspect the selected position, layer, head and scores. Separate a change in numerical output from a change in selected photo. **Restore clean run** must recover the original within tolerance.

### Technical details · Activation experiment

Identify the reference checkpoint, tokenizer, dtype and baseline tolerance. Link the selected token to its position, layer, head, tensor shape and mask. Compare clean, no-op, donor and matched-control runs at the same output position. Display the selected logit difference and final action separately. Expose the intervention site, replacement source and restoration check.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If the no-change check fails, disable the experiment and explain the mismatch. When the recording limit is reached, mark which values are missing. Never fill gaps with invented model data.

### What this teaches

A changed choice suggests the selected signal mattered in this example. It does not explain every decision or another model’s reasoning.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

## Build sessions

- [24 · Establish a reference pass](./24-reference.md)
- [25 · Follow one token through the model](./25-internals.md)
- [26 · Test a causal hypothesis](./26-intervention.md)
