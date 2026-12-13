"""Fresh, disjoint layout pilot for adapter v2. Counterbalance response format."""

import json
from PIL import Image, ImageDraw, ImageFont
from vision import predict, b64
from dataset import score, manifest
from check import fixture


def screens():
    for f, positions in [
        ("diagonal", [(50, 60), (325, 260), (620, 460)]),
        ("shelf", [(70, 350), (330, 100), (645, 340)]),
    ]:
        for i in range(4):
            image = Image.new("RGB", (900, 630), "#edf2e8")
            draw = ImageDraw.Draw(image)
            names = (
                ["Piano", "Banjo", "Trumpet"]
                if f == "diagonal"
                else ["July", "March", "November"]
            )
            boxes = []
            for (x, y), name in zip(positions, names):
                x += i * 10
                draw.rounded_rectangle(
                    (x, y, x + 190, y + 93), radius=10, fill="#37305e"
                )
                draw.text(
                    (x + 95, y + 46),
                    name,
                    "white",
                    font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24),
                    anchor="mm",
                )
                boxes.append(
                    tuple(
                        z * 1000 / d
                        for z, d in zip((x, y, x + 190, y + 93), (900, 630, 900, 630))
                    )
                )
            target = (names + ["Friday"])[i]
            yield f, i, dict(goal="Click " + target, image=b64(image)), boxes[i : i + 1]


def main():
    cases = list(screens())
    dev = [("development", "horizontal", "dev", fixture(0)[0]["image"])]
    rows = manifest(
        dev + [("release", f, f + str(i), q["image"]) for f, i, q, box in cases]
    )[1:]
    predict(dict(fixture(0)[0], edge=512))
    for row, (f, i, q, box) in zip(rows, cases):
        for mode in [False, True] if i % 2 == 0 else [True, False]:
            r = predict(dict(q, structured=mode, edge=512))
            print(
                json.dumps(
                    dict(
                        **row,
                        structured=mode,
                        missing=not box,
                        score=score(r["action"], box, not box),
                        proposal=r["action"],
                        seconds=round(r["total"], 4),
                        gb=round(r["peak"], 4),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
