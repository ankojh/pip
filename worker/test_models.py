import hashlib
import pytest
import models


def test_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "FILES", {"a": hashlib.sha256(b"weight").hexdigest()})
    (tmp_path / "a").write_bytes(b"weight")
    models.verify(tmp_path)
    (tmp_path / "a").write_bytes(b"changed")
    with pytest.raises(ValueError):
        models.verify(tmp_path)
