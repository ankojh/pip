"""Offline procedural self-learning. Only synthetic practice outcomes enter the proposer."""

from time import monotonic
import random
from PIL import Image, ImageDraw, ImageFont
from vision import b64, predict, procedure
from dataset import score, manifest

WORDS = {
    "practice": ["Canvas", "Paper", "Pencil", "Chalk", "Paint"],
    "validation": ["Violin", "Piano", "Guitar", "Flute", "Drums"],
    "release": ["Orbit", "Moon", "Venus", "Mars", "Earth"],
}


def fixtures(split, seed, n):
    rng = random.Random(seed)
    rows = []
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    for i in range(n):
        names = rng.sample(WORDS[split], 5)
        missing = i % 3 == 2
        layout = {"practice": 0, "validation": 1, "release": 2}[split]
        image = Image.new("RGB", (960, 600), ["#132533", "#F4EBDD", "#18233E"][layout])
        d = ImageDraw.Draw(image)
        boxes = []
        for j, name in enumerate(names[:4]):
            if layout == 0:
                x, y = 50 + j % 2 * 454, 80 + j // 2 * 235
            elif layout == 1:
                x, y = 276, 26 + j * 144
            else:
                x, y = 58 + (j % 2) * 448, 48 + (j // 2) * 264
            x += rng.randrange(-12, 13)
            y += rng.randrange(-12, 13)
            box = (x, y, x + 393, y + 106)
            boxes.append(box)
            d.rounded_rectangle(box, 14, ["#2f526c", "#4B5E3E", "#633E6A"][layout])
            d.text((x + 196, y + 53), name, fill="white", font=font, anchor="mm")
        idx = 4 if missing else rng.randrange(4)
        goal = f"Choose {names[idx]}. Ask for help if it is absent."
        regions = (
            []
            if missing
            else [
                [
                    v * 1000 / (960 if j % 2 == 0 else 600)
                    for j, v in enumerate(boxes[idx])
                ]
            ]
        )
        rows.append((dict(goal=goal, image=b64(image)), regions, missing))
    return rows


def learning(q):
    seed = q["seed"]
    if type(seed) is not int or seed not in range(1000):
        raise ValueError("Choose a seed from 0 to 999")
    start = monotonic()
    inputs = {
        split: fixtures(split, seed + i * 1024, n)
        for i, (split, n) in enumerate(
            [
                ("practice", 24 if q.get("targeted", False) else 6),
                ("validation", 6),
                ("release", 6),
            ]
        )
    }
    provenance = manifest(
        (split, split, split + str(i), case["image"])
        for split, rows in inputs.items()
        for i, (case, _, _) in enumerate(rows)
    )
    lines = [
        "Synthetic click or defer · three disjoint vocabularies and layouts. Greedy constrained decoding, 512 px, 96 output tokens.",
        "Accept a rule only with at least one new validation hit and zero regressions. Two rounds maximum. No persistent adoption.",
    ]
    model = q.get("model", "")
    calls = 0
    tokens = 0

    def charge():
        nonlocal calls
        if calls >= 60 or monotonic() - start > 480:
            raise ValueError(
                "Experiment reached the 60-call or 8-minute limit. No procedure saved."
            )
        calls += 1

    def evaluate(name, rows, rule):
        nonlocal tokens
        evidence = []
        hits = []
        false_claims = 0
        for case, regions, missing in rows:
            charge()
            out = predict(
                dict(
                    **case,
                    model=model,
                    edge=512,
                    limit=96,
                    temperature=0,
                    structured=True,
                    blocks=[rule] if rule else [],
                )
            )
            tokens += len(out["inputs"]) + len(out["outputs"])
            if rule and not out["blocks"][0]["kept"]:
                raise ValueError("Candidate did not fit in context")
            false_claims += int((out["action"] or {}).get("kind") == "finish")
            result = score(out["action"], regions, missing)
            hits.append(result == "hit")
            evidence.append(
                f"{case['goal']} · {(out['action'] or {}).get('kind', 'invalid')} · {result}"
            )
        lines.append(
            f"{name} · {sum(hits)}/{len(hits)} · {false_claims} false claims · "
            + " ".join("✓" if h else "×" for h in hits)
        )
        return hits, evidence

    def suggest(parent, records):
        charge()
        return procedure(
            dict(
                model=model,
                evidence=["Earlier procedure: " + (parent or "none")] + records,
            )
        )["text"]

    base, _ = evaluate("Validation V0", inputs["validation"], "")
    best = base
    versions = {"V0": ""}
    rule = ""
    practice = inputs["practice"]
    if q.get("targeted", False):
        diagnostic = practice[:6]
        hits, observed = evaluate("Shared diagnostic", diagnostic, "")
        lines.extend(observed)
        groups = []
        for missing in [False, True]:
            errors = [not h for h, row in zip(hits, diagnostic) if row[2] == missing]
            groups.append(
                (sum(errors) / len(errors) if sum(errors) >= 2 else 0, missing)
            )
            lines.append(
                f"{'Absent' if missing else 'Visible'} · {sum(errors)} failures in {len(errors)}. Two required for targeting."
            )
        rate, priority = max(groups)
        pool = practice[6:]
        random.Random(seed + 7077).shuffle(pool)
        random_rows = pool[:6]
        focused = (
            sorted(pool, key=lambda row: row[2] != priority)[:6]
            if rate
            else random_rows
        )
        if not rate:
            lines.append(
                "No recurring category. Both branches receive the same random cases."
            )
        for branch, rows in [("Random", random_rows), ("Targeted", focused)]:
            lines.append(
                f"{branch} · {sum(row[2] for row in rows)} absent out of {len(rows)}"
            )
            _, observed = evaluate(branch + " practice", rows, "")
            lines.extend(observed)
            candidate = suggest("", observed)
            lines.append(branch + " candidate · " + candidate)
            validation, _ = evaluate(
                branch + " validation", inputs["validation"], candidate
            )
            losses = sum(a and not b for a, b in zip(base, validation))
            keep = sum(validation) > sum(base) and not losses
            lines.append(
                f"{branch} · {losses} regressions · "
                + ("accepted in isolation" if keep else "retained V0")
            )
            versions[branch] = candidate if keep else ""
    else:
        for r in (1, 2):
            rows = practice[3 * (r - 1) : 3 * r]
            _, observed = evaluate(f"Practice round {r}", rows, rule)
            lines.extend(observed)
            candidate = suggest(rule, observed)
            lines.append(f"V{r} candidate · {candidate}")
            hits, _ = evaluate(f"Validation V{r}", inputs["validation"], candidate)
            regressions = sum(a and not b for a, b in zip(best, hits))
            if sum(hits) <= sum(best) or regressions:
                lines.append(
                    f"Rejected · {regressions} regressions. Retain parent. Stop recursion."
                )
                break
            versions[f"V{r}"] = candidate
            rule = candidate
            best = hits
            lines.append(f"V{r} accepted in this experiment only.")
        # The control collects its own episodes from V0 over the identical practice rows.
        _, observed = evaluate("Single update practice", practice[: 3 * r], "")
        versions["Single"] = suggest("", observed)
        lines.append("Single update control · " + versions["Single"])
    lines.append("Final family · one paired evaluation after selection")
    parent = None
    for name, version in versions.items():
        hits, _ = evaluate(name, inputs["release"], version)
        if parent is None:
            parent = hits
        else:
            gains = sum(not a and b for a, b in zip(parent, hits))
            regressions = sum(a and not b for a, b in zip(parent, hits))
            lines.append(f"{name} vs V0 · {gains} gains · {regressions} regressions")
    lines.extend(
        [
            f"{calls} model calls · {tokens} prediction tokens excluding rule generation · {monotonic() - start:.1f} s",
            f"{len(provenance)} synthetic cases · too few to select production defaults. V0 restored by dropping all rule inputs.",
        ]
    )
    return dict(title="Local vision model · learning across rounds", lines=lines)
