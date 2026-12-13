import pytest
from main import dispatch
from vision import parse, resize, load_local
from check import fixture
from PIL import Image


def test_parse():
    assert parse('{"kind":"click","x":50.5,"y":821,"expected":"ok"}')["y"] == 821
    import json

    one = {"kind": "click", "x": 12, "y": 12, "expected": "ok"}
    assert parse(json.dumps([one])) == one
    assert parse(json.dumps([one, one])) is None
    for text in [
        "[",
        "[]",
        '{"kind":"click","x":true,"y":1,"expected":"ok"}',
        '{"kind":"click","x":1001,"y":1,"expected":"ok"}',
        '{"kind":"run"}',
    ]:
        assert parse(text) is None


def test_wire(tmp_path):
    for v in [0, None, 2]:
        with pytest.raises(ValueError):
            dispatch(dict(version=v, id="a"))
    with pytest.raises(ValueError):
        load_local(tmp_path)
    assert resize(Image.new("RGB", (900, 450)), 512).size == (512, 256)
    assert set(fixture(0)[0]) == {"goal", "image"}
