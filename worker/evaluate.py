"""Frozen review v1. Use the two development cases for warmup only."""

from check import fixture
from vision import b64, predict
from PIL import Image, ImageDraw, ImageFont
import json


def cases():
    for family in ("vertical", "grid"):
        for n in range(4):
            im = Image.new("RGB", (960, 640), "#f2f6fb")
            d = ImageDraw.Draw(im)
            regions = {}
            for j, name in enumerate(
                ("Save", "Print", "Cancel", "Open")
                if family == "vertical"
                else ("Add", "Remove", "Undo", "Redo")
            ):
                x, y = (
                    (315, 64 + 135 * j)
                    if family == "vertical"
                    else (160 + j % 2 * 480, 100 + j // 2 * 300)
                )
                w, h = (126, 42) if n % 2 else (240, 82)
                rect = (x, y, x + w, y + h)
                d.rounded_rectangle(rect, 9, fill="#204272")
                d.text(
                    (x + w / 2, y + h / 2),
                    name,
                    "white",
                    ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20),
                    anchor="mm",
                )
                regions[name] = rect
            target = list(regions)[n]
            indirect = (
                [
                    "Keep my changes",
                    "Make a paper copy",
                    "Abandon this dialog",
                    "Load a document",
                ]
                if family == "vertical"
                else [
                    "Insert an item",
                    "Delete an item",
                    "Reverse the previous edit",
                    "Repeat the undone edit",
                ]
            )
            for task, goal in [("locate", "Click " + target), ("choose", indirect[n])]:
                yield family, n, task, dict(image=b64(im), goal=goal), regions[target]
            if n == 3:
                yield (
                    family,
                    n,
                    "missing",
                    dict(image=b64(im), goal="Select a folder called Peaches"),
                    None,
                )


def evaluate(tasks):
    predict(dict(fixture(0)[0], edge=512))
    for family, n, task, q, box in cases():
        if task not in tasks:
            continue
        for edge in [512, 1024] if n % 2 == 0 else [1024, 512]:
            r = predict(dict(q, edge=edge))
            a = r["action"] or {}
            x, y = a.get("x", -1) * 0.96, a.get("y", -1) * 0.64
            correct = (
                box[0] <= x <= box[2] and box[1] <= y <= box[3]
                if box
                else a.get("kind") == "ask"
            )
            print(
                json.dumps(
                    dict(
                        family=family,
                        case=n,
                        task=task,
                        edge=edge,
                        point=[x, y],
                        region=box,
                        kind=a.get("kind", "invalid"),
                        correct=correct,
                        seconds=round(r["total"], 4),
                        gb=round(r["peak"], 3),
                        tokens=r["visual"],
                        model=r["model"],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    evaluate(sys.argv[1:])
