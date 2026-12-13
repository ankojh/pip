# Working on Pip

**Read [PLAN.md](./PLAN.md) before changing this repository.** It is the product specification and delivery plan for PIP, Personal Intelligence Playground. Follow the user's current request first. The plan describes intended behavior. Verify the actual state of the checkout before assuming anything exists.

## Start a change

1. Check the working tree, applicable instructions and existing tests. Preserve unrelated edits. For planning-only requests, edit documentation only.
2. For implementation, choose the requested session in [delivery](./PLAN.md#11-delivery) or resume the earliest unfinished one. Follow the linked order including lettered steps such as 13a. T and R sessions are separate learning tracks. Read the stage design, build brief, relevant [Lab specifications](./LAB.md) and previous handoff. Use [the observed build results](./evidence/RESULTS.md) to distinguish isolated progress from passed release checks. Treat sample screens and measurements as illustrations. Never hard-code them into Pip.
3. State the user outcome, the concept someone can explore, the evidence they can inspect, and how success will be tested. Identify an independent evaluation condition before tuning.
4. Read [experience](./PLAN.md#02-experience), [boundaries](./PLAN.md#10-boundaries) and the relevant technical sections. For a new control, use the [playground contract](./PLAN.md#06-playground). For data format changes, review [evidence](./PLAN.md#05-evidence).
5. Use the project's actual build and test tools. Run `uv sync --frozen`, `swift build`, `swift test` and `.venv/bin/python -m pytest -q worker`. For the model and UI checks on a logged-in Mac with local weights use `env PIP_MODEL_TEST=1 PIP_RENDER=1 swift test --no-parallel`. Build the local bundle with `./scripts/build-app.sh` and launch with `open .build/Pip.app`. See [setup](./README.md).
6. Work within the selected session unless the user asks for more. Respect its scope limit. Keep [architecture](./PLAN.md#04-architecture) decisions in the plan, interface details in the stage design and build progress in the session file.
7. For learning controls or training, read the relevant [field guide](./LEARNING.md) section. Identify whether the experiment changes inputs, inference, activations, weights, architecture or the agent loop. [Training exercises](./PLAN.md#training-exercises) are optional sessions. Keep teaching checkpoints, adapters and live operator weights separate. A better training curve alone does not establish better computer use.

## Keep Pip general

- Build an operator that can perceive, decide, act, verify and recover across unfamiliar tasks. No privileged app, workflow, fixed target, lookup table of answers or scripted success path. Keep evaluator state outside the model's inputs.
- Keep the default operator screen-first. Label any extra information channel. Use capability detection. Never invent model internals, scores or measurements.
- Keep the everyday controls compact. Put advanced controls behind the selected step. Support keyboard access, reset, comparison and a useful explanation without requiring source edits.
- A user-facing control must affect real behavior. Test the value received by the component. Disable unsupported options with a reason.
- Separate prediction from execution. Route every real effect through the permission and input boundary. Replay and experiments are isolated by default. Never repeat an uncertain external effect.
- Develop against synthetic, resettable environments. Do not exercise live accounts, grant system permissions, publish private artifacts or send external communications as part of a test. A request to build automation does not grant that automation permission to operate a person's accounts.
- Keep personal captures, traces, prompts, model files, keys and local databases outside the repository. Use invented fixtures. Keep examples in tests from becoming production assumptions.

## Finish a change

Apply the relevant [verification checks](./PLAN.md#12-verification). For build work, update the session status from Planned to In progress, Blocked or Complete. Append a short handoff with changed files, commands actually run, results, outstanding checks and the next dependency. Keep private inputs out. Resume partial work in the same file. Mark Complete only after its checks pass, including any stage review. Session 05 alone may be Provisional under the [delivery rule](./PLAN.md#11-delivery). Continue with 06 in that case and keep the independent review outstanding. Distinguish automatic checks, manual review and untested claims. A mock cannot establish real model performance.

Keep the plan and these links current when an interface, constraint or decision changes. Record important tradeoffs where the affected requirement lives. Do not copy the whole plan into this file or create a second roadmap. Commit or publish only within the scope of the current request.
