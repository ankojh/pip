"""Invented UI fixtures. Labels and case IDs stay in this evaluator."""

from PIL import Image, ImageDraw, ImageFont
from vision import b64, predict


def fixture(index):
    names = [
        ["Aster", "Birch", "Maple"],
        ["Flight", "Train", "Boat"],
        ["June", "July", "May"],
        ["Cyan", "Teal", "Indigo"],
    ][index]
    im = Image.new("RGB", (960, 480), "#101d30")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    regions = []
    for i, name in enumerate(names):
        x = 40 + 305 * i
        box = (x, 175, x + 262, 290)
        regions.append(box)
        d.rounded_rectangle(box, 15, "#29618b")
        d.text((x + 131, 230), name, "white", font, anchor="mm")
    i = [0, 2, 1, 0][index]
    return dict(image=b64(im), goal="Click " + names[i]), regions[i]


def check(q, box):
    r = predict(q)
    a = r["action"] or {}
    x, y = a.get("x", -1) * 0.96, a.get("y", -1) * 0.48
    print(
        q["goal"],
        q["edge"],
        r["raw"],
        r["grid"],
        r["reason"],
        len(r["outputs"]),
        r["model"][:65],
        round(r["total"], 3),
        round(r["peak"], 3),
        box[0] <= x <= box[2] and box[1] <= y <= box[3],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for n in map(int, sys.argv[1:]):
        q, box = fixture(n)
        for edge in [512, 1024] if n % 2 == 0 else [1024, 512]:
            check(dict(q, edge=edge), box)
