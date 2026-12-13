# Stage 1 · First Decision

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## What ships in each session

| Session | What the learner can do | Limit |
|---|---|---|
| 01 | Open an image or practice example, enter a goal, choose **Inspect**, select pixels, edit a draft and reset. | Offline only. Show dimensions and coordinates. No prediction controls. |
| 02 | Inspect a clearly labeled simulated choice and an independent score on labeled fixtures. | No model performance claim. |
| 03 | Choose **Predict** with local weights. Inspect actual input, response, token evidence and mapped proposal. | One prediction, no desktop action. |
| 04 | Try a second effective resolution, compare the pair and restore the original result. | A matching answer is a valid finding. |
| 05 | Run the sealed comparison and test the walkthrough with a new learner. | Keep independent review status separate from technical results. |

## Can Pip tell the two sunsets apart?

You load a screenshot of a photo library and type “Favorite the sunset I took on June 18.” Two sunsets look similar. One is from June 16.

### What you see

Pip marks June 16 on a copy of the screenshot. Its hollow pointer means “I would click here.” Both hearts stay empty. The rest of the Mac is inaccessible.

### What you do

Choose **Try a sharper image**. Keep the original screenshot and instruction fixed. Show the same date crop at the same zoom before and after. In this illustration the second prediction lands on June 18. Always show the real output, even when both guesses coincide.

### What you can inspect

Open **Compare** to see the effective width, visual tokens, timing and measured memory. Show the two guesses side by side. Score only if a separate label exists. **Restore original** returns to the first prediction without running again.

### Technical details · Pixels and coordinates

Toggle source, processed image and overlay. Select a pixel to follow it through orientation, crop, resize and padding. Show requested versus effective dimensions, visual grid and source-space point. Flag points in padding. Link the two trials by source hash and compare hit or miss, warm latency and peak memory.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

When both size settings produce the same image, say “Pip saw the same pixels both times.” Disable redundant comparison. When weights are missing, keep image inspection available.

### What this teaches

The input changed and the proposed target changed. No photo was edited. One comparison cannot tell us whether more pixels usually help.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

## Build sessions

- [01 · Inspect a frozen screen](./01-frozen-screen.md)
- [02 · Score one proposal independently](./02-independent-scoring.md)
- [03 · Make one real local prediction](./03-local-prediction.md)
- [04 · Compare two resolutions](./04-resolution.md)
- [05 · Evaluate First Decision](./05-first-review.md)
