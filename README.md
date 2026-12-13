# Pip · Personal Intelligence Playground

A local SwiftUI workbench for investigating computer-use decisions, training a small transformer, and testing an agent on disposable surfaces. This development build has experiments across all eight stages. See [observed results and limits](evidence/RESULTS.md) before interpreting a score or testing desktop input.

For the next development session, see the [running and testing handoff](HANDOFF.md) for the current blocker, reproducible commands and ordered Mac checks.

## Start on this Mac

Use Apple silicon, macOS 15 or newer, the Swift 6 toolchain, uv and Python 3.12. From the checkout run

```sh
uv sync --frozen
./scripts/build-app.sh
open .build/Pip.app
```

The locally signed bundle references the checkout and its virtual environment. Rebuild after moving the checkout. Keep both executables together. The helper is a separate disposable process. The bundle is for local development only.

- **Vision** uses the pinned mlx-community/Qwen3.5-4B-4bit snapshot in the standard Hugging Face cache. See [the pin and hashes](worker/models.py). To use another compatible Qwen snapshot with one weights file or an indexed set of shards, open **Decision → Decoding & checkpoint → Choose folder**. The optional managed download requests Hugging Face model files after confirmation. There is no automatic model download or fallback inference service.
- **Attention** uses the separate openai-community/gpt2 snapshot at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. It must already be in the local Hugging Face cache. The example image, pixel inspector, manual simulator, gradient lesson, tiny training and practice selection work without downloaded checkpoints.
- **Data** lives in `~/Library/Application Support/Pip/`. Explicitly saved inspection records include the image, goal, local paths, model outputs and prompts. The SQLite store is local and unencrypted. Use invented inputs. Access to stored files follows your account permissions. Exported files remain separate. The teaching checkpoint uses a single opt-in replacement slot.

## Start with a task

Open **Agent → Follow a task**. Pick a task and layout, then choose **One step**. The agent sees the rendered image and a goal. The host independently checks the state after each action. Try **Run to stop** to see how it handles a list, missing item, title field or window handoff. Select an action to inspect the original observation, fork the simulation or study the pixels in Decision. A fork starts a new budget. A saved checkpoint retains its original deadline and counters.

**Agent → Compare agents** runs both configurations on the same five development tasks. Freeze A, change Decision settings for B, and select reasoning strategies. Both arms use constrained JSON and exclude personal memory. Plan requests visible subgoals. Vote samples three times. Critic samples twice and uses a third greedy pass to choose or abstain. At a zero temperature setting the sampling arms use 0.65. Inspect per-pass outputs and costs. Agreement does not establish correctness. Metrics export includes the hypothesis, so keep it shareable.

## Explore the model

1. **Decision** opens a frozen, invented audio library. Predict a point, select a pixel, inspect output tokens, then change 512 to 1024 and run a variant. Choose **Compare**. Notice how latency, image detail and the target change. **Reset** selects the original trial. A marker is a proposal. No audio plays. Under **Mark correct answers**, choose two corners for each acceptable rectangle or allow a deferral. Compare a direct instruction with the original goal. The scorer keeps labels separate. **Sampling & probabilities** records optional top-five probabilities after repetition penalties and before grammar and sampling filters. The timing strip shows measured intervals. Select a stage to inspect its calculation.
2. **History** shows saved decisions. Minimal entries retain a metrics summary only. Open an inspection copy to review retained inputs offline. New predictions use the currently available checkpoint and memory state. Compare the recorded revision and prompt before attributing a change to one setting.
3. **Practice** runs the model in a resettable selection task. Start with **One step** and enable **Constrain JSON**. Compare moving controls with delaying a result. Use the timeline to inspect the first divergence. The separate handoff simulator lets you review scrolling, focus and text transfer, switch windows, and interrupt a write without touching the Mac.
4. **Memory** accepts a scoped preference or a deliberate demonstration in the simulator. Select a point, apply it, then stop and review. Remove unwanted steps before asking for a local suggestion. Check the rule on a new layout and a mismatch before enabling it. Reads start off. Procedures enter the prompt as suggestions. They cannot grant authority.
5. **Research** offers a one-step gradient lesson, tiny causal transformer, attention intervention and two-round practice selection. Predict the result before running. Change a single value, rerun and expand the previous result. Change the block count, attention heads, normalization, optimizer, clipping, warmup and schedule in the tiny model. Its optional adapter applies only to the output projection. Compare supervised updates, direct preference optimization and reward learning on a synthetic linear policy. The separate GPT-2 lessons expose a causal attention matrix, layer projections, head replacement and MLP suppression.

In **Research → Self-learning**, choose the local vision model for disposable procedural experiments. The recursive condition compares up to two accepted revisions with a one-update control. The practice-selection condition compares targeted cases with a random draw. Each condition uses separate synthetic practice, validation and final groups. Repeating a seed reuses cases. These are development exercises. Neither the procedure nor any weights become part of the operator.

## Desktop scope

**Observe** requests window access only on demand. Capture a disposable window once and review what the mask covers. Optional button names and coordinates require an unambiguous matching window and existing Accessibility authorization. The default pixel path excludes these. **Guide me** uses a frozen copy and your observations to suggest a next step. You operate the window and explicitly request any recapture. Neither this tab's read-only view nor a saved decision can operate an arbitrary app.

**Reviewed practice** launches a disposable helper. This experimental path requires existing screen and input permissions and a manual review. Use invented content only. Select the destination, give a goal such as “Select Orchard”, prepare the review and bring that helper to the front. The floating panel asks for a single click, a scroll of up to four lines or insertion of one approved phrase. Text requires a focused, empty standard field in the helper and existing Accessibility access. Use up to 24 printable ASCII characters. Cancel if anything is unclear. Compare the before and after images, verify the actual effect and explicitly resume for another proposal.

For two-window practice, open both helpers and enter the source reference as the approved phrase. Select the source before starting. A handoff requires an exact match and a manual switch. The approval expires after 15 seconds. A stop cannot undo an already posted event. Unresolved input blocks later submissions across restarts. The local journal retains the helper slot, operation kind, timestamps and remaining budget. It cannot replay an effect. General desktop autonomy and account operations remain disabled.

## Verification

```sh
swift test
.venv/bin/python -m pytest -q worker
env PIP_MODEL_TEST=1 PIP_RENDER=1 swift test --no-parallel
.venv/bin/python worker/fresh.py
```

The full Swift suite requires both local checkpoints, a logged-in macOS session and Metal. It uses synthetic fixtures and renders views into the temporary directory. It never grants permissions or posts a live event. The final command repeats the small format pilot. These cases are now known. Reserve new families for any promotion decision.

[Plan](PLAN.md) · [Lab requirements](LAB.md) · [Learning guide](LEARNING.md) · [Agent instructions](AGENTS.md)
