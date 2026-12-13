"""Controlled procedural learning in disposable delayed-effect worlds.

The policy only observes elapsed ticks and a visible state. The evaluator owns
the arrival time. Post-trial evidence from practice can update a wait rule.
"""

import random


def world(policy, family, delay):
    bound = policy.get(family, 1)
    for tick in range(1, bound + 1):
        if tick == delay:
            return True, tick
    return False, bound


def data(rng, count):
    return [
        (k, rng.randint(1, cap))
        for k, cap in enumerate([1, 3, 5, 7])
        for _ in range(count)
    ]


def evaluate(policy, cases):
    results = [world(policy, *c) for c in cases]
    return sum(int(s) for s, t in results), sum(t for s, t in results)


def rounds(q):
    seed = q.get("seed", 17)
    if not isinstance(seed, int) or not 0 <= seed <= 999:
        raise ValueError("Use an integer seed up to 999")
    size = 4
    frozen = {}
    valid = data(random.Random(seed + 1000), 10)
    test = data(random.Random(seed + 2000), 20)
    lines = [
        "Learn a wait limit from delayed confirmations in a synthetic world. No desktop input or model training.",
        "4 classes · 2 rounds · 4 practice cases per round · one unmodified scorer",
    ]
    versions = {}
    for method in ["random", "targeted", "single"]:
        policy = {}
        evidence = []
        rng = random.Random(seed)
        for r in range(2):
            pool = data(rng, 6)
            probe = data(rng, 2)
            failures = [k for k, d in probe if not world(policy, k, d)[0]]
            rng.shuffle(pool)
            if method == "targeted" and r == 1:
                pool.sort(key=lambda row: -failures.count(row[0]))
            batch = pool[:size]
            # Debrief after the simulated trial, never expose future observations to the policy.
            evidence.extend((k, d) for k, d in batch if not world(policy, k, d)[0])
            if method == "single" and r == 0:
                continue
            candidate = policy.copy()
            for k, d in evidence:
                candidate[k] = max(candidate.get(k, 1), min(d, 7))
            before = evaluate(policy, valid)
            after = evaluate(candidate, valid)
            accepted = after[0] > before[0] and after[1] <= 7 * len(valid)
            if accepted:
                policy = candidate
            versions[f"{method} · round {r + 1}"] = policy.copy()
            lines.append(
                f"{method} · round {r + 1} · {'accepted' if accepted else 'retained parent'} · limits {[policy.get(i, 1) for i in range(4)]} · validation {evaluate(policy, valid)[0]}/{len(valid)}"
            )
    lines.append("Frozen test · independent draws from the same four classes")
    for name, p in [("Parent", frozen), *versions.items()]:
        hits, ticks = evaluate(p, test)
        lines.append(f"{name} · {hits}/{len(test)} verified · {ticks} ticks")
    lines.append(
        "All branches discarded. This tests bounded within-family adaptation. New task families require a separate test."
    )
    return dict(title="Practice selection", lines=lines)
