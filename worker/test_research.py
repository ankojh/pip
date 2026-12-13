import math
import torch
from research import update, Tiny, train, reference, PATH
import pytest


def test_update():
    q = dict(label=1, temperature=2, rate=0.1)
    u = update(q)
    assert u["loss"] == pytest.approx(1.40760596)

    def loss(a):
        return math.log(math.exp(2) + math.exp(a) + 1) - a

    assert u["gradient"][1] == pytest.approx((loss(1.00001) - loss(0.99999)) / 0.00002)
    assert u["scores"][0] > u["scores"][1] > 1
    assert update(dict(q, rate=0))["scores"] == [2, 1, 0]


def test_continuation(tmp_path, monkeypatch):
    import research

    monkeypatch.setattr(research, "TRAIN_PATH", tmp_path / "tiny.pt")
    q = dict(steps=5, width=16, rate=0.01)
    train(dict(q, save=True))
    assert (
        train(dict(q, resume=True))["curve"][-1]
        == train(dict(q, steps=10))["curve"][-1]
    )


def test_train():
    m = Tiny()
    x = torch.tensor([[1, 2, 3, 4]])
    assert torch.equal(m(x)[0, :3], m(x + torch.tensor([[0, 0, 0, 1]]))[0, :3])
    r = train(dict(steps=50, width=32, rate=0.01, adapter=True))
    assert r["curve"][-1][1] < r["curve"][0][1]
    print(r["curve"][-1], r["lines"][-2])


@pytest.mark.skipif(not PATH.is_dir(), reason="Missing local GPT-2")
def test_reference():
    q = dict(text="A good way to learn is", layer=5, head=3, position=2)
    r = reference(q)
    print(r["lines"])
    assert sum(a["weight"] for a in r["attention"]) == pytest.approx(1)
    assert all(row["weight"] == 0 for row in r["attention"][3:])
