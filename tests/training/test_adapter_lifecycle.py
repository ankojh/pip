"""Tests for P2·2 LoRA adapter lifecycle: hot-swap, scaling, fuse, and delete."""

from __future__ import annotations

import hashlib
import http.client
import json
from pathlib import Path
from typing import Any

import pytest

from pip_chat.daemon import ChatDaemon
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    discover_local_mlx_models,
)
from pip_workbenches.training.errors import BaseWeightMutationError
from pip_workbenches.training.mlx_lora import (
    LORA_ADAPTER_MANIFEST_SCHEMA,
    fuse_fake_lora_adapter,
)


def _request(
    daemon: ChatDaemon,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    token: str | None = None,
    use_bearer: bool = True,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=15)
    headers: dict[str, str] = {}
    if token is not None:
        if use_bearer:
            headers["Authorization"] = f"Bearer {token}"
        else:
            headers["X-Pip-Token"] = token
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    if raw is not None:
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        return resp.status, json.loads(data) if data else {}
    finally:
        conn.close()


def _create_fake_base_model(models_root: Path, name: str = "demo-qwen-4b") -> Path:
    model_dir = models_root / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE"}}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    return model_dir


def _create_fake_adapter(
    adapters_dir: Path,
    adapter_id: str,
    *,
    base_model: str,
    name: str | None = None,
    val_loss: float = 0.42,
) -> Path:
    adapter_dir = adapters_dir / adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": 4,
                "lora_parameters": {
                    "rank": 8,
                    "scale": 2.0,
                    "dropout": 0.0,
                    "keys": ["self_attn.q_proj", "self_attn.v_proj"],
                },
            }
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapters.safetensors").write_bytes(
        b"\x02\x00\x00\x00\x00\x00\x00\x00{}"
    )
    manifest = {
        "schema_version": LORA_ADAPTER_MANIFEST_SCHEMA,
        "adapter_id": adapter_id,
        "name": name or f"Adapter {adapter_id}",
        "base_model": base_model,
        "base_model_path": base_model,
        "dataset_id": "ds_test01",
        "dataset_sha256": "a" * 64,
        "created_at_ms": 1_700_000_000_000,
        "updated_at_ms": 1_700_000_000_000,
        "provenance": "live_mlx",
        "status": "completed",
        "hyperparameters": {
            "base_model": base_model,
            "lora_rank": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.0,
            "num_layers": 4,
            "target_modules": ["q_proj", "v_proj"],
        },
        "steps_completed": 10,
        "total_steps": 10,
        "initial_train_loss": 2.1,
        "final_train_loss": 0.55,
        "initial_val_loss": 2.2,
        "final_val_loss": val_loss,
        "adapter_path": str(adapter_dir),
        "weights_file": "adapters.safetensors",
        "config_file": "adapter_config.json",
        "weights_sha256": "b" * 64,
        "base_weights_verified_untouched": True,
    }
    (adapter_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return adapter_dir


def _dir_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_adapter_endpoints_require_bearer_auth(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    base_dir = _create_fake_base_model(models_dir)
    worker = MlxWorkerClient(backend="fake", search_dirs=[models_dir])
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        models_dir=models_dir,
        mlx_search_dirs=[models_dir],
        mlx_worker=worker,
        mlx_installed_check=lambda: True,
    )
    daemon.start()
    try:
        _create_fake_adapter(daemon.adapters_dir, "lora_auth", base_model=str(base_dir))
        routes = [
            ("GET", "/v1/labs/adapters", None),
            ("GET", "/v1/labs/adapters/lora_auth", None),
            ("POST", "/v1/labs/adapters/lora_auth/activate", {"scale": 1.0}),
            ("POST", "/v1/labs/adapters/detach", {}),
            ("POST", "/v1/labs/adapters/lora_auth/fuse", {"scale": 1.0}),
            ("DELETE", "/v1/labs/adapters/lora_auth", None),
        ]
        for method, path, body in routes:
            status_no_tok, _ = _request(daemon, method, path, body=body, token=None)
            assert status_no_tok == 401, f"{method} {path} allowed without token"

            status_bad_tok, _ = _request(daemon, method, path, body=body, token="wrong")
            assert status_bad_tok == 401, f"{method} {path} allowed with bad token"
    finally:
        daemon.shutdown()


def test_worker_hotswap_scale_zero_and_detach_without_reloading_base(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    base_dir = _create_fake_base_model(models_dir)
    adapters_dir = tmp_path / "adapters"
    adapter_a = _create_fake_adapter(adapters_dir, "lora_a", base_model=str(base_dir))
    adapter_b = _create_fake_adapter(adapters_dir, "lora_b", base_model=str(base_dir))

    def _collect_text(
        client: MlxWorkerClient,
        *,
        adapter_path: str | None = None,
        adapter_scale: float | None = None,
    ) -> str:
        pieces: list[str] = []
        for ev in client.stream_chat(
            model_id="demo-qwen-4b",
            messages=[{"role": "user", "content": "hello"}],
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
        ):
            if ev.kind == "delta":
                pieces.append(str(ev.data.get("text", "")))
        return "".join(pieces)

    with MlxWorkerClient(backend="fake", search_dirs=[models_dir]) as worker:
        load_res = worker.load_model("demo-qwen-4b")
        assert load_res["base_load_count"] == 1
        assert load_res["base_reloaded"] is True

        base_output = _collect_text(worker)
        assert "[adapter=" not in base_output

        # Hot-swap adapter A onto already-loaded base model -> zero base reload!
        attach_a = worker.attach_adapter(str(adapter_a), scale=1.0)
        assert attach_a["attached"] is True
        assert attach_a["base_reloaded"] is False
        assert attach_a["base_load_count"] == 1

        lora_a_output = _collect_text(worker, adapter_path=str(adapter_a), adapter_scale=1.0)
        assert str(adapter_a) in lora_a_output
        assert "scale=1.0" in lora_a_output

        # Scale to 0.0 -> matches Base output verbatim, still zero base reload!
        scale_zero = worker.set_adapter_scale(0.0)
        assert scale_zero["adapter_scale"] == 0.0
        assert scale_zero["base_load_count"] == 1
        scale_zero_output = _collect_text(worker, adapter_path=str(adapter_a), adapter_scale=0.0)
        assert scale_zero_output == base_output

        # Scale to 1.5
        scale_high = worker.set_adapter_scale(1.5)
        assert scale_high["adapter_scale"] == 1.5
        assert scale_high["base_load_count"] == 1

        # Hot-swap to adapter B without base reload
        attach_b = worker.attach_adapter(str(adapter_b), scale=0.8)
        assert attach_b["attached"] is True
        assert attach_b["base_reloaded"] is False
        assert attach_b["base_load_count"] == 1

        # Detach reverts cleanly to Base weights without base reload
        det = worker.detach_adapter()
        assert det["detached"] is True
        assert det["adapter_path"] is None
        assert det["adapter_scale"] == 1.0
        assert det["base_load_count"] == 1

        after_detach_output = _collect_text(worker)
        assert after_detach_output == base_output


def test_daemon_adapter_activate_scale_detach_fuse_and_delete(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    base_dir = _create_fake_base_model(models_dir, name="qwen-test-4b")
    before_hashes = _dir_hashes(base_dir)

    worker = MlxWorkerClient(backend="fake", search_dirs=[models_dir])
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        models_dir=models_dir,
        mlx_search_dirs=[models_dir],
        mlx_worker=worker,
        mlx_installed_check=lambda: True,
    )
    daemon.start()
    try:
        tok = daemon.token
        # Configure provider to mlx_local and preload base model
        status, _ = _request(
            daemon,
            "PUT",
            "/config",
            body={"provider_preset": "mlx_local", "default_model": "qwen-test-4b"},
            token=tok,
        )
        assert status == 200
        worker.load_model("qwen-test-4b")

        adapter_dir = _create_fake_adapter(
            daemon.adapters_dir,
            "lora_custom",
            base_model="qwen-test-4b",
            name="Pip Style LoRA",
            val_loss=0.31,
        )

        # Invalid scale rejected
        st_bad, _ = _request(
            daemon,
            "POST",
            "/v1/labs/adapters/lora_custom/activate",
            body={"scale": 2.5},
            token=tok,
        )
        assert st_bad == 400

        # Activate at scale 1.25 -> hot-swaps loaded worker without reloading base
        st_act, act_body = _request(
            daemon,
            "POST",
            "/v1/labs/adapters/lora_custom/activate",
            body={"scale": 1.25},
            token=tok,
        )
        assert st_act == 200
        assert act_body["active_adapter_id"] == "lora_custom"
        assert act_body["adapter_scale"] == pytest.approx(1.25)
        assert act_body["hot_swapped"] is True
        assert act_body["worker_result"]["base_load_count"] == 1

        # Reflected in GET /v1/labs/adapters and GET /v1/labs/capabilities
        st_list, list_body = _request(daemon, "GET", "/v1/labs/adapters", token=tok)
        assert st_list == 200
        assert list_body["active_adapter_id"] == "lora_custom"
        assert list_body["adapter_scale"] == pytest.approx(1.25)
        assert list_body["adapters"][0]["is_active"] is True

        st_caps, caps_body = _request(daemon, "GET", "/v1/labs/capabilities", token=tok)
        assert st_caps == 200
        assert caps_body["active_adapter_id"] == "lora_custom"
        assert caps_body["active_adapter_name"] == "Pip Style LoRA"
        assert caps_body["adapter_scale"] == pytest.approx(1.25)

        # DELETE while active fails closed with 409!
        st_del_active, del_err = _request(
            daemon, "DELETE", "/v1/labs/adapters/lora_custom", token=tok
        )
        assert st_del_active == 409
        assert del_err["error"]["code"] == "adapter_active"
        assert adapter_dir.is_dir()

        # Fuse adapter into immutable cloned checkpoint under models/fused-lora_custom
        st_fuse, fuse_body = _request(
            daemon,
            "POST",
            "/v1/labs/adapters/lora_custom/fuse",
            body={"scale": 1.25},
            token=tok,
        )
        assert st_fuse == 200
        assert fuse_body["fused_model_id"] == "fused-lora_custom"
        fused_path = Path(fuse_body["fused_model_path"])
        assert fused_path.is_dir()
        assert (fused_path / "config.json").is_file()
        assert (fused_path / "model.safetensors").is_file()
        assert (fused_path / "fused_manifest.json").is_file()
        assert fuse_body["base_weights_verified_untouched"] is True

        # Base model directory untouched byte-for-byte
        assert _dir_hashes(base_dir) == before_hashes

        # Fused checkpoint is immediately discoverable via discover_local_mlx_models & /v1/models
        discovered_ids = [m.model_id for m in discover_local_mlx_models([models_dir])]
        assert "fused-lora_custom" in discovered_ids
        st_models, models_body = _request(
            daemon, "GET", "/v1/models?preset=mlx_local", token=tok
        )
        assert st_models == 200
        assert "fused-lora_custom" in models_body["models"]

        # Detach reverts cleanly to Base
        st_det, det_body = _request(
            daemon, "POST", "/v1/labs/adapters/detach", body={}, token=tok
        )
        assert st_det == 200
        assert det_body["detached"] is True
        assert det_body["active_adapter_id"] is None
        assert det_body["adapter_scale"] == pytest.approx(1.0)

        # Now DELETE succeeds with 200 and removes adapter directory
        st_del, del_body = _request(
            daemon, "DELETE", "/v1/labs/adapters/lora_custom", token=tok
        )
        assert st_del == 200
        assert del_body["deleted"] == "lora_custom"
        assert not adapter_dir.exists()

        st_list2, list_body2 = _request(daemon, "GET", "/v1/labs/adapters", token=tok)
        assert st_list2 == 200
        assert list_body2["adapters"] == []
    finally:
        daemon.shutdown()


def test_fuse_refuses_mutating_base_model_directory(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    base_dir = _create_fake_base_model(models_dir, name="immutable-base")
    adapters_dir = tmp_path / "adapters"
    adapter_dir = _create_fake_adapter(adapters_dir, "lora_imm", base_model=str(base_dir))

    with pytest.raises(BaseWeightMutationError):
        fuse_fake_lora_adapter(
            base_model=str(base_dir),
            adapter_path=adapter_dir,
            output_dir=base_dir,
            scale=1.0,
            resolved_base_path=base_dir,
            overwrite=True,
        )
