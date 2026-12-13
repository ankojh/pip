# Working on Pip

**Read [PLAN.md](./PLAN.md) before changing this repository.** It is the product specification and delivery plan for PIP, Personal Intelligence Playground. Follow the user's current request first. The plan describes intended behavior. Verify the actual state of the checkout before assuming anything exists.

## Start a change

1. Check the working tree, applicable instructions and existing tests. Preserve unrelated edits. For planning-only requests, edit documentation only.
2. Identify the requested capability and the smallest relevant item in [delivery](./PLAN.md#11-delivery). With no more specific direction, start at the earliest unmet milestone. Do not scaffold every future subsystem.
3. State the user outcome, the concept someone can explore, the evidence they can inspect, and how success will be tested. Identify an independent evaluation condition before tuning.
4. Read [experience](./PLAN.md#02-experience), [boundaries](./PLAN.md#10-boundaries) and the relevant technical sections. For a new control, use the [playground contract](./PLAN.md#06-playground). For data format changes, review [evidence](./PLAN.md#05-evidence).
5. Use the project's actual build and test tools. At the documentation-only stage there is no prescribed executable command. When adding the first runnable component, document reproducible setup, test and launch commands here and verify them in a clean environment.

## Keep Pip general

- Build an operator that can perceive, decide, act, verify and recover across unfamiliar tasks. No privileged app, workflow, fixed target, lookup table of answers or scripted success path. Keep evaluator state outside the model's inputs.
- Keep the default operator screen-first. Label any extra information channel. Use capability detection. Never invent model internals, scores or measurements.
- Keep the everyday controls compact. Put advanced controls behind the selected step. Support keyboard access, reset, comparison and a useful explanation without requiring source edits.
- A user-facing control must affect real behavior. Test the value received by the component. Disable unsupported options with a reason.
- Separate prediction from execution. Route every real effect through the permission and input boundary. Replay and experiments are isolated by default. Never repeat an uncertain external effect.
- Develop against synthetic, resettable environments. Do not exercise live accounts, grant system permissions, publish private artifacts or send external communications as part of a test. A request to build automation does not grant that automation permission to operate a person's accounts.
- Keep personal captures, traces, prompts, model files, keys and local databases outside the repository. Use invented fixtures. Keep examples in tests from becoming production assumptions.

## Finish a change

Apply the relevant [verification checks](./PLAN.md#12-verification). Report the milestone, changed files, commands actually run, results, remaining gaps and next dependency. Distinguish automatic checks, manual review and untested claims. Never mark a milestone complete on the strength of a mock alone.

Keep the plan and these links current when an interface, constraint or decision changes. Record important tradeoffs where the affected requirement lives. Do not copy the whole plan into this file or create a second roadmap. Commit or publish only within the scope of the current request.
