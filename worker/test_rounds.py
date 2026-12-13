from rounds import rounds, world


def test_rounds():
    assert rounds({"seed": 1}) == rounds({"seed": 1})
    assert world({}, 1, 2) == (False, 1)
    assert world({1: 3}, 1, 2) == (True, 2)
