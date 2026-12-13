"""Offline fixture bookkeeping. No evaluator labels are passed to the worker."""

import hashlib
import base64


def manifest(cases):
    seen = {}
    rows = []
    for split, family, ancestor, encoded in cases:
        if split not in {"development", "practice", "validation", "release"}:
            raise ValueError("Unknown split")
        digest = hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
        for identity in [("family", family), ("parent", ancestor), ("image", digest)]:
            if seen.setdefault(identity, split) != split:
                raise ValueError("Related cases cross a split")
        rows.append(
            dict(
                version=1,
                labelRevision=1,
                split=split,
                family=family,
                source=ancestor,
                hash=digest,
                rights="generated practice fixture",
                training=split == "practice",
            )
        )
    return rows


def score(proposal, regions, allow_ask=False):
    if not proposal:
        return "invalid"
    if regions is None:
        return "unscored"
    if proposal["kind"] == "ask":
        return "hit" if allow_ask else "unnecessary deferral"
    if proposal["kind"] != "click":
        return "unsupported claim"
    x, y = proposal["x"], proposal["y"]
    return (
        "hit"
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in regions)
        else "miss"
    )
