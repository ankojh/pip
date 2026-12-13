"""Worker contract checks only use disposable inputs and an isolated checkpoint."""

import json
import pytest
import agent
import research
import learning
from alignment import compare


def test_action_branches(monkeypatch):
    received = []

    def simulate(q, instruction, schema):
        received.append(schema)
        return dict(
            raw=json.dumps(
                {
                    "kind": "scroll",
                    "expected": "change",
                    "x": 500,
                    "y": 400,
                    "direction": "up",
                    "lines": 2,
                }
            ),
            reason="stop",
            outputs=[5],
        )

    monkeypatch.setattr(agent, "predict", simulate)
    q = dict(
        strategy="direct",
        limit=96,
        history=[],
        canType=True,
        phrase="Abc",
        handoff=True,
    )
    assert agent.agent(q)["proposal"]["lines"] == -2
    branches = {b["properties"]["kind"]["enum"][0]: b for b in received[0]["anyOf"]}
    for b in branches.values():
        assert set(b["required"]) == set(b["properties"])
        assert b["additionalProperties"] is False
    assert set(branches["scroll"]["required"]) == {
        "x",
        "y",
        "kind",
        "direction",
        "lines",
        "expected",
    }
    assert branches["type"]["properties"]["text"] == {"enum": ["Abc"]}
    agent.agent(dict(q, canType=False, handoff=False))
    assert len(received[1]["anyOf"]) == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "scroll"},
        {"kind": "scroll", "x": 4, "y": 12, "lines": 0},
        {"kind": "type", "text": "different"},
        {"kind": "click", "x": 500, "y": 1200},
        {"kind": "click", "x": True, "y": 2},
        {"kind": "click", "x": 1, "y": 1, "text": "a"},
        {"kind": "handoff"},
        {"kind": "submit"},
    ],
)
def test_invalid_moves(monkeypatch, payload):
    monkeypatch.setattr(
        agent,
        "predict",
        lambda *a: dict(
            raw=json.dumps(dict(expected="try", **payload)), reason="stop", outputs=[1]
        ),
    )
    assert (
        agent.agent(
            dict(
                strategy="direct",
                limit=96,
                history=[],
                canType=True,
                phrase="Abc",
                handoff=True,
            )
        )["proposal"]
        is None
    )


def test_optimization_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "TRAIN_PATH", tmp_path / "tiny.pt")
    q = dict(
        steps=5,
        width=16,
        rate=0.01,
        heads=2,
        depth=2,
        expansion=4,
        norm="RMSNorm",
        optimizer="SGD",
        schedule="Cosine",
        warmup=3,
        decay=0.03,
        clip=0.5,
        seed=9,
    )
    r = research.train(dict(q, save=True, adapter=True, rank=4))
    assert len(r["diagnostics"]) == 5 and "Rank 4" in r["lines"][-2]
    assert (
        research.train(dict(q, resume=True))["curve"][-1]
        == research.train(dict(q, steps=10))["curve"][-1]
    )
    with pytest.raises(ValueError):
        research.train(dict(q, resume=True, depth=1))


def test_alignment():
    q = dict(seed=17, rate=0.1, beta=0.5, steps=25, noise=0.1)
    r = compare(q)
    assert r == compare(q) and len(r["trajectory"]) == 75
    assert all(0 <= p["accuracy"] <= 1 for p in r["trajectory"])


@pytest.mark.skipif(not research.PATH.is_dir(), reason="Missing GPT-2")
def test_reference_variants():
    q = dict(
        text="A good way to learn is",
        donor="A good way to teach is",
        layer=4,
        head=3,
        position=4,
    )
    assert research.tokenize(q)["lines"]
    for mode in ("mlp", "patch"):
        r = research.reference(dict(q, intervention=mode))
        assert len(r["lens"]) == 12
        assert all(abs(sum(row) - 1) < 1e-5 for row in r["matrix"])
        assert any(line.startswith("Restored") for line in r["lines"])


def test_learning_isolation(monkeypatch):
    requests = []

    def predict(**q):
        requests.append(q)
        return dict(
            inputs=[3], outputs=[4], blocks=[{"kept": True}], action={"kind": "ask"}
        )

    monkeypatch.setattr(learning, "predict", lambda q: predict(**q))
    monkeypatch.setattr(
        learning, "procedure", lambda q: {"text": "Check the label first"}
    )
    for targeted in (False, True):
        requests.clear()
        r = learning.learning(dict(seed=3, targeted=targeted))
        assert len(requests) < 60
        assert all(
            not {"regions", "missing", "label", "split", "expected"}.intersection(q)
            for q in requests
        )
        assert any("retained V0" in line or "Rejected" in line for line in r["lines"])
