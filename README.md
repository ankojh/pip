# Pip · Personal Intelligence Playground

A local SwiftUI workbench for investigating computer-use decisions, training a small transformer, and testing an agent on disposable surfaces. This development build has experiments across all eight stages. See [observed results and limits](evidence/RESULTS.md) before interpreting a score or testing desktop input.

## Start on this Mac

Use Apple silicon, macOS 15 or newer, the Swift 6 toolchain, uv and Python 3.12. From the checkout run

```sh
uv sync --frozen
./scripts/build-app.sh
open .build/Pip.app
```

The locally signed bundle references the checkout and its virtual environment. Rebuild after moving the checkout. Keep both executables together. The helper is a separate disposable process. The bundle is for local development only.

- **Vision** uses the pinned mlx-community/Qwen3.5-4B-4bit snapshot in the standard Hugging Face cache. See [the pin and hashes](worker/models.py). To use another compatible single-file Qwen snapshot, open **Decision → Decoding & checkpoint → Choose folder**. The optional managed download requests Hugging Face model files after confirmation. There is no automatic model download or fallback inference service.
- **Attention** uses the separate openai-community/gpt2 snapshot at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. It must already be in the local Hugging Face cache. The example image, pixel inspector, manual simulator, gradient lesson, tiny training and practice selection work without downloaded checkpoints.
- **Data** lives in `~/Library/Application Support/Pip/`. Explicitly saved inspection records include the image, goal, local paths, model outputs and prompts. The SQLite store is local and unencrypted. Use invented inputs. Access to stored files follows your account permissions. Exported files remain separate. The teaching checkpoint uses a single opt-in replacement slot.

## Five things to try

1. **Decision** opens a frozen, invented audio library. Predict a point, select a pixel, inspect output tokens, then change 512 to 1024 and run a variant. Choose **Compare**. Notice how latency, image detail and the target change. **Reset** selects the original trial. A marker is a proposal. No audio plays.
2. **History** shows saved decisions. Minimal entries retain a metrics summary only. Open an inspection copy to review retained inputs offline. New predictions use the currently available checkpoint and memory state. Compare the recorded revision and prompt before attributing a change to one setting.
3. **Practice** runs the model in a resettable selection task. Start with **One step** and enable **Constrain JSON**. Compare moving controls with delaying a result. Use the timeline to inspect the first divergence. The separate handoff simulator lets you review scrolling, focus and text transfer, switch windows, and interrupt a write without touching the Mac.
4. **Memory** accepts a scoped preference or a deliberate demonstration in the simulator. Select a point, apply it, then stop and review. Remove unwanted steps before asking for a local suggestion. Check the rule on a new layout and a mismatch before enabling it. Reads start off. Procedures enter the prompt as suggestions. They cannot grant authority.
5. **Research** offers a one-step gradient lesson, tiny causal transformer, attention intervention and two-round practice selection. Predict the result before running. Change a single value, rerun and expand the previous result. The optional rank-2 adapter is for the tiny text model only. Teaching examples cannot modify Qwen.

## Desktop scope

**Observe** requests window access only on demand. Capture a disposable window once and review what the mask covers. Optional button names and coordinates require an unambiguous matching window and existing Accessibility authorization. The default pixel path excludes these. Neither this tab's read-only view nor a saved decision can operate an arbitrary app.

**Reviewed practice** launches a disposable helper. This experimental path requires existing screen and input permissions and a manual review. Use invented content only. Select the destination, give a goal such as “Select Orchard”, prepare the review and bring that helper to the front. A nonactivating panel displays one proposed click. Cancel if anything is unclear. Check the actual result and leave uncertain actions unresolved. A stop cannot undo an already posted event. No general desktop autonomy, live typing, background recording or account operations are enabled.

## Verification

```sh
swift test
.venv/bin/python -m pytest -q worker
env PIP_MODEL_TEST=1 PIP_RENDER=1 swift test --no-parallel
.venv/bin/python worker/fresh.py
```

The full Swift suite requires both local checkpoints, a logged-in macOS session and Metal. It uses synthetic fixtures and renders views into the temporary directory. It never grants permissions or posts a live event. The final command repeats the small format pilot. These cases are now known. Reserve new families for any promotion decision.

[Plan](PLAN.md) · [Lab requirements](LAB.md) · [Learning guide](LEARNING.md) · [Agent instructions](AGENTS.md)
