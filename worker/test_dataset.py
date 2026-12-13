import pytest
from dataset import manifest, score


def test_split():
    dev = ("development", "one", "a", "YQ==")
    for case in [("one", "b", "Yg=="), ("two", "a", "Yg=="), ("two", "b", "YQ==")]:
        with pytest.raises(ValueError):
            manifest([dev, ("release", *case)])
    assert not manifest([dev])[0]["training"]


def test_proposals():
    boxes = [(100, 100, 150, 150), (200, 200, 300, 300)]
    for x in [140, 280]:
        assert score(dict(kind="click", x=x, y=x), boxes) == "hit"
    assert score(dict(kind="finish"), boxes) == "unsupported claim"
    assert score(dict(kind="ask"), [], True) == "hit"
    assert score(dict(kind="ask"), None) == "unscored"
