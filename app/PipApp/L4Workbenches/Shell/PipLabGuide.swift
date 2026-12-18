// Pip · Lab guide: plain-language explanations for every Labs section.
//
// Labs keep their exact technical labels; this guide sits on top of each
// section and says, for someone new to AI: what the section does, when you'd
// use it, and what the words on the screen mean. All wording lives here so it
// stays consistent and testable (`PipLabGuideTests` checks every section of
// every lab has an entry). `usesSampleData` is set only where the section is
// verified to render a built-in sample rather than the user's own data.

import SwiftUI

public struct PipLabTerm: Equatable, Sendable, Identifiable {
    public let term: String
    public let meaning: String
    public var id: String { term }

    public init(_ term: String, _ meaning: String) {
        self.term = term
        self.meaning = meaning
    }
}

public struct PipLabGuideEntry: Equatable, Sendable, Identifiable {
    public let id: String
    public let plainTitle: String
    public let whatItDoes: String
    public let useItWhen: String
    public let terms: [PipLabTerm]
    public let usesSampleData: Bool

    public init(
        id: String,
        plainTitle: String,
        whatItDoes: String,
        useItWhen: String,
        terms: [PipLabTerm] = [],
        usesSampleData: Bool = false
    ) {
        self.id = id
        self.plainTitle = plainTitle
        self.whatItDoes = whatItDoes
        self.useItWhen = useItWhen
        self.terms = terms
        self.usesSampleData = usesSampleData
    }
}

public enum PipLabGuide {
    /// Stable id for a lab section, e.g. `id("weights", "surgical_edit")`.
    public static func id(_ lab: String, _ section: String) -> String {
        "\(lab).\(section)"
    }

    public static func entry(_ lab: String, _ section: String) -> PipLabGuideEntry? {
        byID[id(lab, section)]
    }

    public static let byID: [String: PipLabGuideEntry] = Dictionary(
        uniqueKeysWithValues: entries.map { ($0.id, $0) }
    )

    // Shared vocabulary reused across sections.
    private static let token = PipLabTerm("Token", "A small piece of text the model reads or writes — roughly ¾ of a word.")
    private static let logit = PipLabTerm("Logit", "The model's raw score for each possible next token, before it becomes a probability.")
    private static let layer = PipLabTerm("Layer", "One of the many stacked processing steps inside the model. Early layers handle wording, later ones meaning.")
    private static let checkpoint = PipLabTerm("Checkpoint", "A saved copy of a model's weights at one moment.")
    private static let weights = PipLabTerm("Weights", "The millions of numbers the model learned. Changing them changes how it behaves.")
    private static let clone = PipLabTerm("Clone", "A throw-away copy. Experiments change the copy; your original model is never touched.")
    private static let lora = PipLabTerm("LoRA adapter", "A small add-on file that nudges a model's behaviour without rewriting the whole model.")
    private static let hash = PipLabTerm("SHA-256 / hash", "A fingerprint of a file. If even one byte changes, the fingerprint changes — so Pip can prove what was tested.")
    private static let heldOut = PipLabTerm("Held-out set", "Test questions kept hidden during training, so a good score means it really learned and didn't just memorise.")
    private static let promote = PipLabTerm("Promote", "Make a tested version the one your chats actually use.")
    private static let rollback = PipLabTerm("Rollback", "Go back to an earlier version in one click.")
    private static let sandbox = PipLabTerm("Sandbox", "A sealed-off practice area. Nothing done there affects your real chats or files.")
    private static let mlx = PipLabTerm("MLX", "Apple's framework for running models on your Mac's chip. Needed for looking inside a model.")
    private static let kv = PipLabTerm("KV cache", "The model's short-term memory of what it has already read in this conversation, so it doesn't re-read everything for each new word.")

    public static let entries: [PipLabGuideEntry] = [
        // MARK: Model lab (LLM)
        PipLabGuideEntry(
            id: id("llm", "internals"),
            plainTitle: "Look inside the model",
            whatItDoes: "Shows how the model turns your last message into an answer: how it splits the text into tokens, what it is \"thinking\" at each layer, which words mattered most, and lets you gently steer it.",
            useItWhen: "You're curious why Pip answered the way it did, or want to see the model's guesses form step by step. Pip loads your chat's latest message here automatically.",
            terms: [token, layer, logit,
                    PipLabTerm("Logit lens", "Peeks at the model's best guess for the next word after every layer, so you can watch the answer take shape."),
                    PipLabTerm("Saliency", "Highlights which words in your message most influenced the answer."),
                    PipLabTerm("Steering vector", "A small push added inside the model to nudge its tone or topic — e.g. more formal."),
                    PipLabTerm("Activation", "The numbers flowing between layers while the model works."),
                    mlx]
        ),
        PipLabGuideEntry(
            id: id("llm", "dpo"),
            plainTitle: "Teach it which answers you prefer",
            whatItDoes: "Trains a small add-on from pairs of answers where you said \"this one is better\". The model learns to lean towards the kind of answer you picked.",
            useItWhen: "You've marked a few A/B choices in chat (••• → Compare with another answer) and want Pip to learn your taste.",
            terms: [PipLabTerm("DPO", "Direct Preference Optimization — training from \"A is better than B\" pairs instead of perfect example answers."),
                    PipLabTerm("Preference pair", "One question with a chosen answer and a rejected answer."),
                    PipLabTerm("β (beta)", "How strongly training is allowed to move away from the original model. Higher = more cautious."),
                    PipLabTerm("Reference model", "The frozen original the training is compared against, so it doesn't drift too far."),
                    lora, heldOut]
        ),
        PipLabGuideEntry(
            id: id("llm", "grpo"),
            plainTitle: "Practice with automatic grading",
            whatItDoes: "Lets the model attempt the same task several times, grades each attempt with an automatic checker, and trains it towards the attempts that scored best.",
            useItWhen: "The task has a clear right answer a program can check (maths, formats, tests), so you don't need to label preferences by hand.",
            terms: [PipLabTerm("GRPO", "Group Relative Policy Optimization — compare a group of attempts at one task and reward the better-than-average ones."),
                    PipLabTerm("Rollout", "One attempt by the model at a task."),
                    PipLabTerm("Reward / verifier", "The automatic checker that scores an attempt."),
                    PipLabTerm("Advantage", "How much better or worse an attempt did than the group average."),
                    PipLabTerm("Reward hacking", "When a model finds a trick to score well without truly solving the task. Pip re-checks with an independent judge.")]
        ),

        // MARK: Weights
        PipLabGuideEntry(
            id: id("weights", "inspector"),
            plainTitle: "Browse the model's numbers",
            whatItDoes: "A read-only view of the model's weights: their shapes, sizes and how they are spread out, plus exact differences between the original and any copy.",
            useItWhen: "You want to see what an edit or training run actually changed.",
            terms: [weights, layer, PipLabTerm("Tensor", "A block of numbers arranged in rows and columns (or more dimensions)."), PipLabTerm("Norm", "One number summarising how large a block of weights is."), checkpoint]
        ),
        PipLabGuideEntry(
            id: id("weights", "surgical_edit"),
            plainTitle: "Hand-edit a copy of the model",
            whatItDoes: "Makes small, precise changes to a cloned copy of the weights — shrinking, scaling or switching off a specific part — so you can see what that part does.",
            useItWhen: "You're experimenting with \"what happens if this piece is turned down?\". Always on a copy.",
            terms: [clone, weights, PipLabTerm("SVD truncation", "Keeps only the most important patterns in a block of weights and drops the rest."), PipLabTerm("Rank", "How many independent patterns a block of weights can hold.")]
        ),
        PipLabGuideEntry(
            id: id("weights", "adapters"),
            plainTitle: "Add-ons that change behaviour",
            whatItDoes: "Attach, swap, mix or detach small add-on files (LoRA adapters) on the model, and set how strongly each one applies.",
            useItWhen: "You trained an add-on (e.g. in Training or DPO) and want your chat to use it — or compare with and without it.",
            terms: [lora, PipLabTerm("Scale", "How strongly the add-on applies. 0 = off, 1 = as trained."), PipLabTerm("Bake / fuse", "Permanently merge the add-on into a cloned copy of the model."), kv]
        ),
        PipLabGuideEntry(
            id: id("weights", "merge"),
            plainTitle: "Blend two models",
            whatItDoes: "Combines compatible model copies into a new one — for example mixing a model good at code with one good at writing.",
            useItWhen: "You have two fine-tuned versions of the same base model and want one that does both.",
            terms: [PipLabTerm("SLERP / TIES / DARE", "Different recipes for blending models; each handles conflicts between them differently."), PipLabTerm("Task vector", "The difference a fine-tune made, which can be added to or subtracted from another model."), clone, checkpoint]
        ),

        // MARK: Decoder
        PipLabGuideEntry(
            id: id("decoder", "pipeline"),
            plainTitle: "How the next word is picked",
            whatItDoes: "Shows, token by token, the model's list of candidate next words and how each setting (creativity, top-p, penalties…) narrows that list before one is chosen.",
            useItWhen: "You want to understand what Creativity and the other settings really do to the answer.",
            terms: [token, logit,
                    PipLabTerm("Temperature", "The Creativity setting. Low = always pick the likeliest word; high = more surprising choices."),
                    PipLabTerm("Top-k / top-p / min-p", "Rules that throw away unlikely candidates before picking."),
                    PipLabTerm("Entropy", "How unsure the model is about the next word. High = many plausible options."),
                    PipLabTerm("Margin", "How far ahead the top choice was. A big margin is not the same as being correct.")]
        ),
        PipLabGuideEntry(
            id: id("decoder", "protocols"),
            plainTitle: "Special answer modes",
            whatItDoes: "Lists advanced ways of generating text — forcing valid JSON, steering with a second prompt, comparing against a weaker model — and says which ones work with your current model and why not if they don't.",
            useItWhen: "You need answers in a strict format, or want to try an advanced decoding method.",
            terms: [PipLabTerm("Grammar / JSON schema", "A rule that only lets the model write text matching a format."),
                    PipLabTerm("CFG guidance", "Classifier-free guidance — strengthens the effect of the prompt by comparing with and without it."),
                    PipLabTerm("Contrastive decoding", "Prefers words a strong model likes but a weak model doesn't, to reduce bland answers.")]
        ),
        PipLabGuideEntry(
            id: id("decoder", "speculative"),
            plainTitle: "Speed-up by guessing ahead",
            whatItDoes: "A small fast model drafts a few words; the big model checks them all at once and keeps the ones it agrees with. Same answer, sometimes faster — and Pip shows honestly when it is slower.",
            useItWhen: "You want to know whether a draft model would speed up replies on your Mac.",
            terms: [PipLabTerm("Draft model", "The small, fast model that guesses ahead."), PipLabTerm("Target model", "The real model that checks the guesses."), PipLabTerm("Acceptance rate", "How many drafted words the target kept.")]
        ),
        PipLabGuideEntry(
            id: id("decoder", "kv"),
            plainTitle: "The model's short-term memory",
            whatItDoes: "Inspects and edits the model's cache of what it has already read, and tests compressing it to save memory.",
            useItWhen: "Long chats feel slow or use too much memory, or you want to see what the model is holding on to.",
            terms: [kv, PipLabTerm("Quantization", "Storing numbers with less precision to save memory, at a small cost in accuracy."), PipLabTerm("Attention sink", "The first few tokens the model always keeps paying attention to; keeping them helps long chats stay stable.")]
        ),

        // MARK: Network extensions
        PipLabGuideEntry(
            id: id("netext", "asset_registry"),
            plainTitle: "What this model supports",
            whatItDoes: "A checklist of extra tools that need files made for this exact model, showing which ones are available and exactly why the others aren't.",
            useItWhen: "A tool in this area says \"unavailable\" and you want to know why.",
            terms: [checkpoint, hash, PipLabTerm("Asset", "An extra file built for one specific model, like a trained probe.")]
        ),
        PipLabGuideEntry(
            id: id("netext", "sae_and_tuned_lens"),
            plainTitle: "Find concepts inside the model",
            whatItDoes: "Uses specially trained probes to name the concepts active inside the model (e.g. \"talking about France\") and to read its guesses more accurately at each layer.",
            useItWhen: "You want a more precise view than the basic logit lens — and a probe exists for your model.",
            terms: [PipLabTerm("SAE", "Sparse autoencoder — a probe that breaks the model's internal signals into human-readable features."), PipLabTerm("Tuned lens", "A logit lens with a small correction trained per layer, so early-layer guesses read better."), layer]
        ),
        PipLabGuideEntry(
            id: id("netext", "moe_router"),
            plainTitle: "Specialists inside the model",
            whatItDoes: "Some models are made of many \"expert\" sub-networks and a router that picks a few per word. This shows and overrides those picks. Normal (dense) models don't have experts, so it stays off for them.",
            useItWhen: "You're running a mixture-of-experts model and want to see which experts handle what.",
            terms: [PipLabTerm("MoE", "Mixture of experts — a model split into specialist parts."), PipLabTerm("Router / gate", "The part that decides which experts handle each token."), PipLabTerm("Top-k experts", "How many experts are used per token.")]
        ),
        PipLabGuideEntry(
            id: id("netext", "flow_surgery"),
            plainTitle: "Re-route the model's steps",
            whatItDoes: "Experiments with skipping or reordering layers, stopping early, or hiding parts of the text from the model — then checks everything returns to normal afterwards.",
            useItWhen: "You want to see which layers matter for an answer, or whether the model can answer with fewer steps.",
            terms: [layer, PipLabTerm("Attention mask", "Controls which earlier words each word is allowed to look at."), PipLabTerm("Early exit", "Stopping before the last layer to save time.")]
        ),
        PipLabGuideEntry(
            id: id("netext", "topology_sandbox"),
            plainTitle: "Build a toy model from scratch",
            whatItDoes: "Lets you change a model's shape (more layers, wider layers…) — but only on brand-new untrained toy models, never on your real one.",
            useItWhen: "You're learning how model size and shape affect things.",
            terms: [PipLabTerm("Topology", "The model's shape: how many layers, how wide, how many attention heads."), PipLabTerm("Attention head", "One of several parallel \"readers\" in a layer, each looking for different relationships between words."), sandbox]
        ),

        // MARK: Training
        PipLabGuideEntry(
            id: id("training", "datasets"),
            plainTitle: "Choose what to train on",
            whatItDoes: "Turns chats (this one is pre-selected) into training examples, and keeps a separate hidden test set so results can be trusted.",
            useItWhen: "You want the model to pick up the style or knowledge in your chats.",
            terms: [PipLabTerm("Dataset", "The collection of examples the model learns from."), PipLabTerm("Split / firewall", "Keeping training examples and test examples strictly apart."), heldOut, PipLabTerm("SFT", "Supervised fine-tuning — learning by copying good example answers.")]
        ),
        PipLabGuideEntry(
            id: id("training", "telemetry"),
            plainTitle: "Watch training happen",
            whatItDoes: "Live charts while the model trains: how wrong it still is, how big each update is, speed and memory use, with hard limits that stop runaway runs.",
            useItWhen: "A training run is going and you want to know if it's working.",
            terms: [PipLabTerm("Loss", "How wrong the model still is on the examples. It should go down."), PipLabTerm("Learning rate", "How big each learning step is."), PipLabTerm("Gradient norm", "How strongly the model is being pushed on this step. Spikes can mean trouble."), PipLabTerm("KL divergence", "How far the model has drifted from the original.")]
        ),
        PipLabGuideEntry(
            id: id("training", "checkpoints"),
            plainTitle: "Saved points during training",
            whatItDoes: "The list of saved snapshots from training runs, with everything needed to resume or compare them. The original model is never overwritten.",
            useItWhen: "You want to go back to an earlier point of a training run or resume one.",
            terms: [checkpoint, hash]
        ),
        PipLabGuideEntry(
            id: id("training", "promotion"),
            plainTitle: "Use the trained version — or undo",
            whatItDoes: "Shows whether a trained version passed its hidden test, lets it become the version your chats use, and undoes that in one click.",
            useItWhen: "Training finished and the test results look good.",
            terms: [promote, rollback, heldOut]
        ),

        // MARK: Thinking lab (Reasoning)
        PipLabGuideEntry(
            id: id("reasoning", "inspector"),
            plainTitle: "Read the model's thinking",
            whatItDoes: "Shows the step-by-step thinking a model writes before answering, labelled by where it came from — and reminds you that written thinking isn't proof of how the model really decided.",
            useItWhen: "You want to follow a model's reasoning on a hard question.",
            terms: [PipLabTerm("CoT", "Chain of thought — the model writing out its reasoning before the answer."), PipLabTerm("Provenance", "Where the thinking text came from: the model itself, pulled out of the reply, or edited by you.")]
        ),
        PipLabGuideEntry(
            id: id("reasoning", "scratchpad"),
            plainTitle: "Edit the thinking and replay",
            whatItDoes: "Change, cut or replace a step of the model's thinking, then let it continue from there to see how the answer changes.",
            useItWhen: "You suspect one wrong step led to a wrong answer and want to test that.",
            terms: [PipLabTerm("Scratchpad", "The model's working-out area before the final answer."), PipLabTerm("Prefill", "Feeding text in as if the model had written it itself."), kv]
        ),
        PipLabGuideEntry(
            id: id("reasoning", "searchTree"),
            plainTitle: "Try several answers, keep the best",
            whatItDoes: "Has the model produce several candidate answers or explore branching lines of thought, with a judge picking the best — all inside strict time and size limits.",
            useItWhen: "One attempt isn't reliable enough and you're willing to spend more time for a better answer.",
            terms: [PipLabTerm("Best-of-N", "Generate N answers and keep the best one."), PipLabTerm("Critic", "A judge (often another model prompt) that scores candidates."), PipLabTerm("Tree / beam search", "Exploring several reasoning paths in parallel and pruning weak ones."), PipLabTerm("Tier 3", "Pip's most expensive reasoning level; only used in a sandbox.")]
        ),
        PipLabGuideEntry(
            id: id("reasoning", "costCompare"),
            plainTitle: "Is extra thinking worth it?",
            whatItDoes: "Compares plain answering against the more expensive methods at the same budget, so you see whether the extra cost actually bought better answers — including when it didn't.",
            useItWhen: "You're deciding whether to turn on harder thinking for a kind of task.",
            terms: [PipLabTerm("Cost-matched", "Giving each method the same budget of tokens or time so the comparison is fair."), PipLabTerm("Null result", "No measurable difference — a valid, honest outcome.")]
        ),

        // MARK: Actions & memory lab (Agent)
        PipLabGuideEntry(
            id: id("agent", "step_graph"),
            plainTitle: "Pip's steps, one by one",
            whatItDoes: "Shows the stages Pip goes through when acting (look, plan, act, check…) and lets you attach observers or experimental changes to a stage — on a separate copy only.",
            useItWhen: "You want to see or tweak how Pip works through a multi-step task.",
            terms: [PipLabTerm("Hook", "A plug-in point where you can watch or change one stage."), PipLabTerm("Fork", "A separate copy of a run you can change without affecting the original."), hash]
        ),
        PipLabGuideEntry(
            id: id("agent", "grounding_lab"),
            plainTitle: "Matching words to things on screen",
            whatItDoes: "From Pip's earlier screen-control mode: checks how well a model finds the thing you describe (\"the blue Save button\") in a saved screenshot. It never takes new screenshots.",
            useItWhen: "You're researching on-screen pointing. Not needed for normal chat.",
            terms: [PipLabTerm("Grounding", "Linking a description to an exact spot on an image."), PipLabTerm("Set-of-Mark", "Drawing numbered labels on an image so the model can refer to items by number.")]
        ),
        PipLabGuideEntry(
            id: id("agent", "schema_editor"),
            plainTitle: "Edit the actions Pip knows",
            whatItDoes: "Turn actions on or off, edit how they're described to the model, or add experimental ones. Every action still passes your permission rules.",
            useItWhen: "Pip misuses an action and you suspect its description confuses the model.",
            terms: [PipLabTerm("Schema", "The exact description of an action and its inputs that the model reads."), PipLabTerm("Verifier", "A check that decides whether an action worked.")]
        ),
        PipLabGuideEntry(
            id: id("agent", "context_patch"),
            plainTitle: "Edit what Pip sees, then branch",
            whatItDoes: "Shows the blocks that make up what the model sees and their sizes. You can pin, reorder or drop the optional ones and replay from there on a separate branch. Safety rules and the goal can't be removed.",
            useItWhen: "An answer went wrong and you suspect something in the context — too much, too little, wrong order.",
            terms: [PipLabTerm("Context", "Everything the model reads before answering — see Details → Context in chat."), PipLabTerm("Branch", "A separate copy of the run that continues from your edit."), token]
        ),
        PipLabGuideEntry(
            id: id("agent", "memory"),
            plainTitle: "What Pip remembers",
            whatItDoes: "View and edit Pip's long-term memory: facts and preferences, summaries of past sessions, saved how-tos, and the documents it can look things up in. Memory is information, never permission.",
            useItWhen: "Pip remembers something wrong, or you want to add documents for it to search.",
            terms: [PipLabTerm("Facts & preferences", "Things Pip should know about you or your work."), PipLabTerm("Episodes", "Short summaries of past sessions, with private details removed."), PipLabTerm("Procedures", "Saved step-by-step how-tos."), PipLabTerm("RAG / retrieval", "Looking up passages from your documents and adding them to what the model reads."), PipLabTerm("Cold / warm / stale", "Testing Pip with no memory, with fresh memory, and with outdated memory.")]
        ),

        // MARK: Compare
        PipLabGuideEntry(
            id: id("compare", "setup"),
            plainTitle: "Set up a fair comparison",
            whatItDoes: "Pick a fixed input, a normal setup and one or more variations, and write down beforehand what you expect and how you'll measure it.",
            useItWhen: "You want to know whether a change (model, setting, instructions) really makes answers better.",
            terms: [PipLabTerm("Baseline", "The normal setup you compare against."), PipLabTerm("Variant / arm", "One version being tested."), PipLabTerm("Control", "A version where nothing meaningful changes, to catch random noise."), PipLabTerm("Hypothesis", "What you expect to happen, written before running."), PipLabTerm("Minimum effect", "The smallest difference that would count as real.")]
        ),
        PipLabGuideEntry(
            id: id("compare", "trajectory"),
            plainTitle: "Side by side, step by step",
            whatItDoes: "Lines up the runs step by step and shows how often each succeeded, how uncertain that is, and the cost — including failures and timeouts.",
            useItWhen: "The comparison finished and you want to see where the runs went differently.",
            terms: [PipLabTerm("Trajectory", "The full sequence of steps in one run."), PipLabTerm("Confidence interval", "A range that likely contains the true result; wide = uncertain.")]
        ),
        PipLabGuideEntry(
            id: id("compare", "sweeps"),
            plainTitle: "Try many settings at once",
            whatItDoes: "Runs a batch of variations within strict limits on count, memory and time, and can be stopped safely at any point.",
            useItWhen: "You want to find a good value for a setting instead of guessing.",
            terms: [PipLabTerm("Sweep", "Running the same test over a range of settings."), PipLabTerm("Preflight", "A check before starting that there's enough memory and time.")]
        ),
        PipLabGuideEntry(
            id: id("compare", "lessons"),
            plainTitle: "Guided mini-experiments",
            whatItDoes: "Short hands-on lessons: you predict what will happen, run it, and compare with the real result.",
            useItWhen: "You want to build intuition for how models behave.",
            terms: [PipLabTerm("No-op control", "A step that should change nothing, to check the experiment itself is sound."), PipLabTerm("Transfer", "Checking a lesson still holds on new inputs.")]
        ),
        PipLabGuideEntry(
            id: id("compare", "conclusions"),
            plainTitle: "What we learned",
            whatItDoes: "A locked summary card: what you predicted, what actually happened, how far it can be trusted, and what to try next.",
            useItWhen: "You want a record of the result to keep or share.",
            terms: [PipLabTerm("Valid null", "\"No difference found\" is a legitimate result, not a failure."), hash]
        ),

        // MARK: Self-improve (RSI)
        PipLabGuideEntry(
            id: id("rsi_studio", "pipeline"),
            plainTitle: "One round of \"try to get better\"",
            whatItDoes: "Pip finds what went wrong in past runs, suggests a tweak, tests it on a copy, checks it against five gates, and only then switches over — or rolls back.",
            useItWhen: "You want to see how a self-improvement round works from start to finish.",
            terms: [PipLabTerm("RSI", "Recursive self-improvement — the system proposing and testing improvements to itself."),
                    PipLabTerm("Harvest & diagnose", "Collect failed or slow runs and sort them by cause."),
                    PipLabTerm("Mutation", "One proposed tweak."),
                    PipLabTerm("Isolate & evaluate", "Test the tweak on a copy against practice tasks."),
                    PipLabTerm("Tier A", "The safest kind of change: instructions and settings only (Tier B = how it reasons, Tier C = the model itself)."),
                    PipLabTerm("Inconclusive / no change", "The test couldn't tell, or the tweak made no difference — both normal outcomes.")],
            usesSampleData: true
        ),
        PipLabGuideEntry(
            id: id("rsi_studio", "gates"),
            plainTitle: "The five checks a change must pass",
            whatItDoes: "1 it didn't touch safety rules · 2 it really helped on practice tasks · 3 it made nothing worse · 4 it passes a hidden exam it never saw · 5 you approved exactly this version. Failing one rejects it.",
            useItWhen: "You want to know why a proposed improvement was accepted or rejected.",
            terms: [PipLabTerm("Invariant", "A rule that must always hold, like \"never skip approval prompts\"."),
                    PipLabTerm("Lift", "How much better the change did than the original."),
                    PipLabTerm("Anti-regression", "Making sure nothing got worse elsewhere."),
                    PipLabTerm("Frozen release split", "The hidden exam — used only at this gate, never during tuning."),
                    PipLabTerm("Sign-off", "Your explicit yes, tied to the exact tested files."),
                    hash],
            usesSampleData: true
        ),
        PipLabGuideEntry(
            id: id("rsi_studio", "lineage"),
            plainTitle: "Family tree of versions",
            whatItDoes: "Every tested version and the version it came from, with its results — so you can see the history and roll back to any ancestor.",
            useItWhen: "You want to see how the current version evolved, or pick one to return to.",
            terms: [PipLabTerm("DAG", "A family-tree style diagram where arrows only point from parent to child."), PipLabTerm("Crossover", "A new version made by combining two parents."), PipLabTerm("Pareto", "Versions that are best at some trade-off (e.g. fastest without being worse)."), hash],
            usesSampleData: true
        ),
        PipLabGuideEntry(
            id: id("rsi_studio", "policy"),
            plainTitle: "Locked rules and walled-off tests",
            whatItDoes: "The rules no improvement can change (permissions, approvals, Stop, privacy), and the three separate sets of tasks: failures to learn from, practice tasks, and the hidden exam.",
            useItWhen: "You want to check what self-improvement is and isn't allowed to touch.",
            terms: [PipLabTerm("Policy", "The fixed rule book, loaded before a round starts."), PipLabTerm("Firewall", "The wall between practice data and the hidden exam."), PipLabTerm("Hard floor", "A limit that rejects a change regardless of its score, e.g. zero safety violations.")],
            usesSampleData: true
        ),
        PipLabGuideEntry(
            id: id("rsi_promotion", "sign_off"),
            plainTitle: "Review and approve a change",
            whatItDoes: "Shows exactly what a tested change would alter, with fingerprints of the tested files. Approving switches your chats to it; any later edit cancels the approval.",
            useItWhen: "A change passed its checks and is waiting for you.",
            terms: [promote, PipLabTerm("Diff", "The exact before/after differences."), hash]
        ),
        PipLabGuideEntry(
            id: id("rsi_promotion", "rollback"),
            plainTitle: "Go back to an earlier version",
            whatItDoes: "Lists earlier verified versions and restores any of them in one click, without overwriting someone else's newer change.",
            useItWhen: "The current version behaves worse than before.",
            terms: [rollback, PipLabTerm("Pointer", "The marker that says which version your chats use right now.")]
        ),
        PipLabGuideEntry(
            id: id("rsi_promotion", "watchdog"),
            plainTitle: "Safety monitor after a switch",
            whatItDoes: "After a new version goes live, watches real results for a while and automatically rolls back if things get worse.",
            useItWhen: "You just approved a change and want to know it's being watched.",
            terms: [PipLabTerm("Watchdog", "An automatic monitor that can undo a change."), PipLabTerm("Measurement window", "How long and over how many results it watches.")]
        ),
        PipLabGuideEntry(
            id: id("rsi_promotion", "tier_bc_search"),
            plainTitle: "Bigger changes: reasoning and the model itself",
            whatItDoes: "Searches for Tier B changes (how Pip reasons and routes) and Tier C changes (trained add-ons on a copy of the model). These always need your approval.",
            useItWhen: "Instruction-level (Tier A) tweaks aren't enough.",
            terms: [PipLabTerm("Tier B", "Changes to how Pip reasons, routes and judges its own answers."), PipLabTerm("Tier C", "Changes to the model's weights, on a cloned copy."), PipLabTerm("Pareto archive", "The set of best versions across trade-offs."), lora]
        ),
    ]
}

// MARK: - Explainer card

/// Plain-language card shown at the top of a Labs section. The section's own
/// technical content stays exactly as it was underneath.
public struct PipLabExplainer: View {
    @Environment(\.pipTheme) private var theme
    @AppStorage("pip.labs.guide.compact") private var isCompact = false
    @State private var showsTerms = false
    private let entry: PipLabGuideEntry?
    private let insetsItself: Bool

    /// `insetsItself: false` when the container already pads its content.
    public init(lab: String, section: String, insetsItself: Bool = false) {
        entry = PipLabGuide.entry(lab, section)
        self.insetsItself = insetsItself
    }

    public var body: some View {
        if let entry {
            card(entry)
                .padding(.horizontal, insetsItself ? PipSpacing.betweenControls : 0)
                .padding(.top, insetsItself ? 10 : 0)
                .id(entry.id)
        }
    }

    private func card(_ entry: PipLabGuideEntry) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: "lightbulb")
                    .font(.system(size: 11))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityHidden(true)
                Text(entry.plainTitle)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if entry.usesSampleData {
                    Text("Sample data")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(theme.palette.warning.swiftUIColor.opacity(0.12)))
                        .help("This section shows a built-in example run, not your own chats.")
                }
                Spacer(minLength: 0)
                Button(isCompact ? "Explain" : "Hide") {
                    isCompact.toggle()
                }
                .buttonStyle(.borderless)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help(isCompact ? "Show plain-language explanations in Labs" : "Shrink explanations to one line in every lab")
                .accessibilityLabel(isCompact ? "Show explanation" : "Hide explanations")
            }

            if isCompact {
                Text(entry.whatItDoes)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(1)
            } else {
                Text(entry.whatItDoes)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                (Text("When to use it: ").fontWeight(.medium) + Text(entry.useItWhen))
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                if entry.usesSampleData {
                    Text("The numbers below are a built-in example run to show how it works — not results from your chats.")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if !entry.terms.isEmpty {
                    DisclosureGroup(isExpanded: $showsTerms) {
                        VStack(alignment: .leading, spacing: 5) {
                            ForEach(entry.terms) { term in
                                (Text(term.term).fontWeight(.semibold) + Text(" — ") + Text(term.meaning))
                                    .font(PipTypeRole.caption.font(in: theme))
                                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        .padding(.top, 4)
                    } label: {
                        Text("Words on this screen (\(entry.terms.count))")
                            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                            .foregroundStyle(theme.palette.accent.swiftUIColor)
                    }
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .fill(theme.palette.accent.swiftUIColor.opacity(0.05))
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.accent.swiftUIColor.opacity(0.18), lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("About this section: \(entry.plainTitle)")
    }
}
