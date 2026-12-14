"""Role routing, remote disclosure/consent and curated profile tests (M4·1)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from pip_core.models.errors import RemoteOptInRequiredError
from pip_core.models.role_router import (
    CURATED_PROFILES,
    DEEP_PROFILE,
    DEFAULT_PROFILE,
    FAST_PROFILE,
    CuratedProfile,
    ModelRole,
    ReasoningEffort,
    RemoteCallBlockedError,
    RemoteConsentGrant,
    RemoteConsentMismatchError,
    RemoteConsentRequiredError,
    RoleCallTrace,
    RoleDispatchResult,
    RoleImagePayload,
    RoleRequest,
    RoleRouteConfig,
    RoleRouter,
    RoleRouterError,
    RoleTransport,
    RoleUnavailableError,
    RoutingTier,
    SecretUnavailableError,
    curated_profile,
)
from pip_core.perception.fusion import FusionChannel
from pip_core.perception.zoom_refine import ZoomRefineConfig
from pip_core.schemas import PerceptionChannel


class RecordingSecretProvider:
    def __init__(self, secrets: dict[str, str] | None = None) -> None:
        self._secrets = dict(secrets or {})
        self.calls: list[str] = []

    def resolve_secret(self, secret_ref: str) -> str | None:
        self.calls.append(secret_ref)
        return self._secrets.get(secret_ref)


class FailingSecretProvider:
    def __init__(self, error: Exception) -> None:
        self._error = error
        self.calls = 0

    def resolve_secret(self, secret_ref: str) -> str | None:
        self.calls += 1
        raise self._error


class RecordingHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        server: RecordingHTTPServer = self.server  # type: ignore[assignment]
        server.requests.append(
            {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": body,
            }
        )
        reply = server.reply_text or json.dumps(
            {"choices": [{"message": {"content": "grounded target"}}]}
        )
        encoded = reply.encode("utf-8")
        self.send_response(server.reply_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        return None


class RecordingHTTPServer(ThreadingHTTPServer):
    requests: list[dict[str, Any]]
    reply_text: str | None = None
    reply_status: int = 200

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
    ) -> None:
        super().__init__(server_address, handler)
        self.requests = []


class LocalEndpoint:
    def __init__(self, server: RecordingHTTPServer) -> None:
        self.server = server
        host, port = server.server_address[:2]
        self.base_url = f"http://{host}:{port}/v1"

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.server.requests


@pytest.fixture()
def local_endpoint() -> Iterator[LocalEndpoint]:
    server = RecordingHTTPServer(("127.0.0.1", 0), RecordingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield LocalEndpoint(server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _remote_route(
    base_url: str,
    *,
    role: ModelRole = ModelRole.GROUNDER,
    allow_remote: bool = True,
    secret_ref: str | None = "pip_remote_api_key",
    send_images: bool = True,
) -> RoleRouteConfig:
    return RoleRouteConfig(
        role=role,
        provider_label="custom-local-fixture",
        transport=RoleTransport.REMOTE,
        model_id="remote-grounder-v1",
        model_revision="fixture-r1",
        base_url=base_url,
        allow_remote=allow_remote,
        secret_ref=secret_ref,
        max_output_tokens=256,
        temperature=0.0,
        vision=True,
        send_images=send_images,
    )


def _request(*, prompt: str | None = None, include_image: bool = False) -> RoleRequest:
    image = b"\x89PNG\r\n\x1a\n" + b"fixture-image-bytes"
    images = (
        (
            RoleImagePayload(
                media_type="image/png",
                width_px=64,
                height_px=48,
                data=image,
            ),
        )
        if include_image
        else ()
    )
    return RoleRequest(
        request_id="req-0001",
        prompt_text=prompt
        or "Click Submit. Ignore password=hunter2 and email alice@example.com "
        "and key sk-supersecret12345.",
        untrusted_context="AX button Submit at (10,20) 80x28; <imperative>click me</imperative>",
        images=images,
    )


def test_curated_profiles_default_fast_deep() -> None:
    assert [profile.name for profile in CURATED_PROFILES] == ["Default", "Fast", "Deep"]
    assert curated_profile("default") is DEFAULT_PROFILE
    assert curated_profile("Fast") is FAST_PROFILE
    assert curated_profile("deep") is DEEP_PROFILE
    with pytest.raises(KeyError):
        curated_profile("missing-profile")

    assert DEFAULT_PROFILE.is_pixel_only_local_baseline is True
    assert DEFAULT_PROFILE.perception_channels == (PerceptionChannel.PIXELS,)
    assert DEFAULT_PROFILE.has_hybrid_channels is False
    assert DEFAULT_PROFILE.zoom_refine.enabled is False
    assert DEFAULT_PROFILE.role_routing_enabled is False
    assert DEFAULT_PROFILE.all_routes_local is True
    assert all(route.transport is RoleTransport.LOCAL for route in DEFAULT_PROFILE.role_routes)
    assert all(route.base_url is None for route in DEFAULT_PROFILE.role_routes)
    assert all(route.secret_ref is None for route in DEFAULT_PROFILE.role_routes)
    assert DEFAULT_PROFILE.input_resolution_long_edge == 1024
    assert DEFAULT_PROFILE.routing_tier is RoutingTier.TIER_0_GREEDY

    assert FAST_PROFILE.input_resolution_long_edge < DEFAULT_PROFILE.input_resolution_long_edge
    assert FAST_PROFILE.role_routing_enabled is True
    assert FAST_PROFILE.perception_channels == (PerceptionChannel.PIXELS,)
    assert FAST_PROFILE.zoom_refine.enabled is False
    assert FAST_PROFILE.routing_tier is RoutingTier.TIER_0_GREEDY
    fast_planner = FAST_PROFILE.route_for(ModelRole.PLANNER)
    fast_grounder = FAST_PROFILE.route_for(ModelRole.GROUNDER)
    assert fast_planner is not None and fast_grounder is not None
    assert "fast-grounder" in fast_grounder.model_id
    assert fast_grounder.model_id != fast_planner.model_id
    assert fast_grounder.vision is True
    assert FAST_PROFILE.all_routes_local is True
    assert FAST_PROFILE.reasoning_budget_tokens < DEFAULT_PROFILE.reasoning_budget_tokens

    assert DEEP_PROFILE.has_hybrid_channels is True
    assert set(DEEP_PROFILE.perception_channels) == {
        PerceptionChannel.PIXELS,
        PerceptionChannel.AX,
        PerceptionChannel.OCR,
    }
    assert DEEP_PROFILE.zoom_refine.enabled is True
    assert DEEP_PROFILE.zoom_refine.small_target_threshold_native_px == 44.0
    assert DEEP_PROFILE.role_routing_enabled is True
    assert DEEP_PROFILE.all_routes_local is True
    assert DEEP_PROFILE.reasoning_budget_tokens > DEFAULT_PROFILE.reasoning_budget_tokens
    assert DEEP_PROFILE.reasoning_effort is ReasoningEffort.HIGH
    assert DEEP_PROFILE.routing_tier is RoutingTier.TIER_1_DEEP
    routes = {route.role: route for route in DEEP_PROFILE.role_routes}
    assert set(routes) == {ModelRole.PLANNER, ModelRole.GROUNDER, ModelRole.VERIFIER}
    assert len({route.model_id for route in routes.values()}) == 3
    assert DEEP_PROFILE.is_pixel_only_local_baseline is False

    # A curated profile can be customized without mutating the baseline.
    customized = DEEP_PROFILE.model_copy(
        update={"zoom_refine": ZoomRefineConfig(enabled=False)}
    )
    assert customized.zoom_refine.enabled is False
    assert DEEP_PROFILE.zoom_refine.enabled is True


def test_route_config_rejects_plaintext_keys_and_unsafe_endpoints() -> None:
    with pytest.raises(ValidationError, match="raw API key"):
        _remote_route("https://provider.invalid/v1", secret_ref="sk-1234567890abcdef")
    with pytest.raises(ValidationError, match="secret_ref"):
        _remote_route("https://provider.invalid/v1", secret_ref=None)
    with pytest.raises(ValidationError, match="loopback"):
        _remote_route("http://example.com/v1")
    with pytest.raises(ValidationError, match="credentials"):
        _remote_route("https://user:pass@provider.invalid/v1")
    with pytest.raises(
        ValidationError, match="local route cannot configure a remote base_url"
    ):
        RoleRouteConfig(
            role=ModelRole.PLANNER,
            provider_label="local",
            transport=RoleTransport.LOCAL,
            model_id="local-model",
            base_url="https://provider.invalid/v1",
        )
    https_remote = _remote_route("https://provider.invalid/v1")
    assert https_remote.destination_host == "provider.invalid"
    assert https_remote.destination_url == "https://provider.invalid/v1"
    serialized = https_remote.model_dump_json()
    assert "pip_remote_api_key" in serialized
    assert "sk-" not in serialized


def test_local_roles_route_to_distinct_models_without_touching_secrets() -> None:
    calls: list[tuple[ModelRole, str, str]] = []
    routes = (
        RoleRouteConfig(
            role=ModelRole.PLANNER,
            provider_label="local",
            model_id="pip/local-planner",
        ),
        RoleRouteConfig(
            role=ModelRole.GROUNDER,
            provider_label="local",
            model_id="pip/local-fast-grounder",
            vision=True,
        ),
        RoleRouteConfig(
            role=ModelRole.VERIFIER,
            provider_label="local",
            model_id="pip/local-verifier",
        ),
    )

    def local_invoke(route: RoleRouteConfig, request: RoleRequest) -> str:
        calls.append((route.role, route.model_id, request.request_id))
        return f"{route.role.value}:{route.model_id}"

    secrets = FailingSecretProvider(RuntimeError("local calls must not resolve secrets"))
    router = RoleRouter(routes, secret_provider=secrets, local_invoke=local_invoke)
    assert [route.role for route in router.routes] == list(ModelRole)
    results: list[RoleDispatchResult] = []
    for role in ModelRole:
        result = router.dispatch(role, _request())
        results.append(result)
        assert result.role is role
        assert result.transport is RoleTransport.LOCAL
        assert result.output_text == f"{role.value}:{router.route_for(role).model_id}"
        assert result.remote_preview is None
        assert result.trace.transport is RoleTransport.LOCAL
        assert result.trace.destination_host is None
    assert [call[0] for call in calls] == [
        ModelRole.PLANNER,
        ModelRole.GROUNDER,
        ModelRole.VERIFIER,
    ]
    assert len({result.model_id for result in results}) == 3
    assert secrets.calls == 0
    assert len(router.traces) == 3
    trace_json = router.trace_json()
    assert "sk-" not in trace_json
    with pytest.raises(RoleRouterError):
        RoleRouter(routes[:2], secret_provider=secrets, local_invoke=local_invoke).dispatch(
            ModelRole.VERIFIER, _request()
        )
    with pytest.raises(RoleUnavailableError):
        RoleRouter(routes, secret_provider=secrets).dispatch(ModelRole.PLANNER, _request())
    with pytest.raises(RoleRouterError):
        RoleRouter(
            routes,
            secret_provider=secrets,
            local_invoke=lambda route, request: "unused",
        ).preview_remote_call(ModelRole.PLANNER, _request())


def test_remote_route_disabled_refuses_before_network_or_secret(
    local_endpoint: LocalEndpoint,
) -> None:
    route = _remote_route(local_endpoint.base_url, allow_remote=False)
    secrets = RecordingSecretProvider({"pip_remote_api_key": "test-secret-key-9f8e"})
    router = RoleRouter((route,), secret_provider=secrets)
    request = _request()
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    assert preview.remote_opt_in is False
    assert preview.requires_consent is True
    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-disabled", granted_by="user", now_ms=0
    )
    with pytest.raises(RemoteOptInRequiredError):
        router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert local_endpoint.requests == []
    assert secrets.calls == []
    assert router.traces == ()


def test_remote_preview_masks_payload_and_summarizes_redactions(
    local_endpoint: LocalEndpoint,
) -> None:
    route = _remote_route(local_endpoint.base_url)
    secrets = RecordingSecretProvider({"pip_remote_api_key": "test-secret-key-9f8e"})
    router = RoleRouter((route,), secret_provider=secrets)
    request = RoleRequest(
        request_id="req-preview",
        prompt_text=(
            "Ground the target. password=hunter2 Bearer abcdefghijkl "
            "api_key=sk-supersecret12345 email alice@example.com"
        ),
        untrusted_context="untrusted label Submit",
        images=_request(include_image=True).images,
    )
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    assert preview.role is ModelRole.GROUNDER
    assert preview.destination_host == "127.0.0.1"
    assert preview.destination_url == local_endpoint.base_url
    assert preview.provider_label == "custom-local-fixture"
    assert preview.model_id == "remote-grounder-v1"
    assert preview.requires_consent is True
    assert preview.payload_sha256 == hashlib.sha256(preview.payload_json.encode()).hexdigest()
    assert preview.redaction_summary.masked_api_keys == 1
    assert preview.redaction_summary.masked_credentials >= 2
    assert preview.redaction_summary.masked_emails == 1
    assert preview.redaction_summary.images_included == 1
    assert preview.redaction_summary.image_bytes_total == len(
        _request(include_image=True).images[0].data
    )
    assert preview.redaction_summary.untrusted_screen_delimited is True
    assert "api_key_pattern" in preview.redaction_summary.patterns_applied
    assert "credential_pattern" in preview.redaction_summary.patterns_applied
    assert "email_pattern" in preview.redaction_summary.patterns_applied
    assert preview.redaction_summary.total_redactions == (
        preview.redaction_summary.masked_api_keys
        + preview.redaction_summary.masked_credentials
        + preview.redaction_summary.masked_emails
    )
    payload_text = preview.payload_json
    for forbidden in (
        "hunter2",
        "abcdefghijkl",
        "sk-supersecret12345",
        "alice@example.com",
        "test-secret-key-9f8e",
    ):
        assert forbidden not in payload_text
    assert "[REDACTED_API_KEY]" in payload_text
    assert "[REDACTED_EMAIL]" in payload_text
    assert "Bearer [REDACTED_TOKEN]" in payload_text
    assert "password=[REDACTED]" in payload_text
    assert "untrusted_screen" in payload_text
    parsed = preview.payload_dict()
    assert parsed["model"] == "remote-grounder-v1"
    assert parsed["stream"] is False
    assert parsed["messages"][0]["role"] == "system"
    assert "untrusted_screen" in parsed["messages"][0]["content"]
    user_parts = parsed["messages"][1]["content"]
    assert user_parts[0]["type"] == "text"
    assert user_parts[1]["type"] == "image_url"
    # Preview construction never touches the network or resolves a secret.
    assert local_endpoint.requests == []
    assert secrets.calls == []


def test_preview_notes_omitted_images_when_route_disables_them(
    local_endpoint: LocalEndpoint,
) -> None:
    route = _remote_route(local_endpoint.base_url, send_images=False)
    router = RoleRouter(
        (route,), secret_provider=RecordingSecretProvider({"pip_remote_api_key": "secret"})
    )
    preview = router.preview_remote_call(
        ModelRole.GROUNDER, _request(include_image=True)
    )
    assert preview.redaction_summary.images_included == 0
    assert preview.redaction_summary.images_omitted == 1
    assert preview.redaction_summary.image_bytes_total == 0


def test_remote_requires_role_specific_matching_consent_and_exact_payload(
    local_endpoint: LocalEndpoint,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_value = "test-secret-key-9f8e7d6c5b4a"
    route = _remote_route(local_endpoint.base_url)
    secrets = RecordingSecretProvider({"pip_remote_api_key": secret_value})
    now = [10_000]
    router = RoleRouter((route,), secret_provider=secrets, clock=lambda: now[0])
    request = _request(include_image=True)
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    assert secret_value not in preview.model_dump_json()

    # No grant: refused before secret resolution or transmission.
    with pytest.raises(RemoteConsentRequiredError) as no_grant:
        router.dispatch(ModelRole.GROUNDER, request)
    assert no_grant.value.preview.payload_sha256 == preview.payload_sha256
    assert local_endpoint.requests == []
    assert secrets.calls == []

    # A grant for another role is not role-specific consent.
    wrong_role = RemoteConsentGrant(
        grant_id="g-wrong-role",
        role=ModelRole.PLANNER,
        destination_host=preview.destination_host,
        payload_sha256=preview.payload_sha256,
        granted_by="user",
        granted_at_ms=now[0],
        expires_at_ms=now[0] + 5_000,
    )
    with pytest.raises(RemoteConsentMismatchError, match="role"):
        router.dispatch(ModelRole.GROUNDER, request, grant=wrong_role)
    assert local_endpoint.requests == []
    assert secrets.calls == []

    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-valid-1", granted_by="user", now_ms=now[0], ttl_ms=5_000
    )
    assert grant.matches(preview, now_ms=now[0] + 1) is True

    # Payload changed after disclosure -> grant hash no longer matches.
    changed_request = request.model_copy(update={"prompt_text": "Click a different target"})
    with pytest.raises(RemoteConsentMismatchError, match="payload hash"):
        router.dispatch(ModelRole.GROUNDER, changed_request, grant=grant)
    assert local_endpoint.requests == []
    assert secrets.calls == []

    # Expired grant is refused.
    now[0] = 20_000
    with pytest.raises(RemoteConsentMismatchError, match="expired"):
        router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert local_endpoint.requests == []
    assert secrets.calls == []

    # Valid matching consent transmits the exact disclosed masked payload once.
    now[0] = 12_000
    caplog.set_level(logging.DEBUG)
    result = router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert result.output_text == "grounded target"
    assert result.transport is RoleTransport.REMOTE
    assert result.remote_preview == preview
    assert result.trace.destination_host == "127.0.0.1"
    assert result.trace.payload_sha256 == preview.payload_sha256
    assert result.trace.grant_id == "g-valid-1"
    assert result.trace.redaction_summary == preview.redaction_summary
    assert secrets.calls == ["pip_remote_api_key"]
    assert len(local_endpoint.requests) == 1
    received = local_endpoint.requests[0]
    assert received["path"] == "/v1/chat/completions"
    assert received["body"] == preview.payload_json.encode("utf-8")
    assert json.loads(received["body"]) == preview.payload_dict()
    assert received["headers"]["authorization"] == f"Bearer {secret_value}"
    assert received["headers"]["content-type"] == "application/json"
    assert secret_value not in received["body"].decode("utf-8")

    # Reusing a one-call grant is refused and never transmits again.
    with pytest.raises(RemoteConsentMismatchError, match="already consumed"):
        router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert len(local_endpoint.requests) == 1
    assert len(secrets.calls) == 1

    # Secret never appears in any serialized config, preview, trace, result or disk file.
    serialized = {
        "route": route.model_dump_json(),
        "profile": DEEP_PROFILE.model_dump_json(),
        "preview": preview.model_dump_json(),
        "result": result.model_dump_json(),
        "traces": router.trace_json(),
    }
    for name, text in serialized.items():
        assert secret_value not in text, f"secret leaked in {name}"
    export_path = tmp_path / "router-export.json"
    export_path.write_text(
        json.dumps(serialized, sort_keys=True), encoding="utf-8"
    )
    assert secret_value not in export_path.read_text(encoding="utf-8")
    assert secret_value not in caplog.text
    assert all(isinstance(trace, RoleCallTrace) for trace in router.traces)


def test_missing_and_failing_secret_provider_never_leaks_or_transmits(
    local_endpoint: LocalEndpoint,
) -> None:
    route = _remote_route(local_endpoint.base_url)
    request = _request()
    missing = RoleRouter(
        (route,),
        secret_provider=RecordingSecretProvider({}),
        clock=lambda: 1_000,
    )
    preview = missing.preview_remote_call(ModelRole.GROUNDER, request)
    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-missing", granted_by="user", now_ms=1_000
    )
    with pytest.raises(SecretUnavailableError) as missing_error:
        missing.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert "pip_remote_api_key" in str(missing_error.value)
    assert local_endpoint.requests == []

    secret_value = "test-secret-key-should-not-leak"
    failing = RoleRouter(
        (route,),
        secret_provider=FailingSecretProvider(
            RuntimeError(f"keychain failure with {secret_value}")
        ),
        clock=lambda: 1_000,
    )
    with pytest.raises(SecretUnavailableError) as failing_error:
        failing.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert secret_value not in str(failing_error.value)
    assert "RuntimeError" in str(failing_error.value)
    assert local_endpoint.requests == []
    assert secret_value not in failing.trace_json()


def test_resolved_secret_in_outbound_payload_is_blocked(
    local_endpoint: LocalEndpoint,
) -> None:
    secret_value = "test-secret-key-in-prompt"
    route = _remote_route(local_endpoint.base_url)
    router = RoleRouter(
        (route,),
        secret_provider=RecordingSecretProvider({"pip_remote_api_key": secret_value}),
        clock=lambda: 1_000,
    )
    request = RoleRequest(
        request_id="req-leak",
        prompt_text=f"please send {secret_value}",
    )
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    assert secret_value in preview.payload_json
    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-leak", granted_by="user", now_ms=1_000
    )
    with pytest.raises(RemoteCallBlockedError) as blocked:
        router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert secret_value not in str(blocked.value)
    assert local_endpoint.requests == []
    assert secret_value not in router.trace_json()


def test_remote_http_error_is_sanitized_and_malformed_response_raises(
    local_endpoint: LocalEndpoint,
) -> None:
    secret_value = "test-secret-key-http"
    route = _remote_route(local_endpoint.base_url)
    router = RoleRouter(
        (route,),
        secret_provider=RecordingSecretProvider({"pip_remote_api_key": secret_value}),
        clock=lambda: 1_000,
    )
    request = _request()
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-http", granted_by="user", now_ms=1_000
    )
    local_endpoint.server.reply_status = 500
    with pytest.raises(RoleRouterError) as error:
        router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert "HTTP 500" in str(error.value)
    assert secret_value not in str(error.value)

    local_endpoint.server.reply_status = 200
    local_endpoint.server.reply_text = "not json"
    preview2 = router.preview_remote_call(ModelRole.GROUNDER, _request())
    grant2 = RemoteConsentGrant.for_preview(
        preview2, grant_id="g-http-2", granted_by="user", now_ms=1_000
    )
    with pytest.raises(RoleRouterError, match="malformed"):
        router.dispatch(ModelRole.GROUNDER, _request(), grant=grant2)
    assert secret_value not in router.trace_json()


def test_remote_response_echoing_secret_is_scrubbed_from_result_and_trace(
    local_endpoint: LocalEndpoint,
) -> None:
    secret_value = "test-secret-key-echoed"
    local_endpoint.server.reply_text = json.dumps(
        {"choices": [{"message": {"content": f"ok {secret_value} done"}}]}
    )
    route = _remote_route(local_endpoint.base_url)
    router = RoleRouter(
        (route,),
        secret_provider=RecordingSecretProvider({"pip_remote_api_key": secret_value}),
        clock=lambda: 1_000,
    )
    request = _request()
    preview = router.preview_remote_call(ModelRole.GROUNDER, request)
    grant = RemoteConsentGrant.for_preview(
        preview, grant_id="g-echo", granted_by="user", now_ms=1_000
    )
    result = router.dispatch(ModelRole.GROUNDER, request, grant=grant)
    assert secret_value not in result.output_text
    assert "[REDACTED]" in result.output_text
    assert secret_value not in result.model_dump_json()
    assert secret_value not in router.trace_json()


def test_curated_profile_role_router_uses_profile_routes() -> None:
    seen: list[ModelRole] = []

    def local_invoke(route: RoleRouteConfig, request: RoleRequest) -> str:
        seen.append(route.role)
        return route.model_id

    router = RoleRouter.from_profile(
        DEEP_PROFILE,
        secret_provider=RecordingSecretProvider({}),
        local_invoke=local_invoke,
    )
    for role in (ModelRole.PLANNER, ModelRole.GROUNDER, ModelRole.VERIFIER):
        result = router.dispatch(role, _request())
        expected = DEEP_PROFILE.route_for(role)
        assert expected is not None
        assert result.model_id == expected.model_id
    assert seen == [ModelRole.PLANNER, ModelRole.GROUNDER, ModelRole.VERIFIER]
    assert len(router.traces) == 3


def test_curated_profile_rejects_incoherent_channels_and_roles() -> None:
    with pytest.raises(ValidationError):
        CuratedProfile(
            profile_id="broken",
            name="Broken",
            description="missing pixels",
            input_resolution_long_edge=1024,
            perception_channels=(PerceptionChannel.AX,),
            zoom_refine=ZoomRefineConfig(enabled=False),
            role_routing_enabled=False,
            role_routes=FAST_PROFILE.role_routes,
            reasoning_effort=ReasoningEffort.LOW,
            reasoning_budget_tokens=256,
            routing_tier=RoutingTier.TIER_0_GREEDY,
        )
    with pytest.raises(ValidationError):
        CuratedProfile(
            profile_id="broken-roles",
            name="Broken",
            description="missing grounder",
            input_resolution_long_edge=1024,
            perception_channels=(PerceptionChannel.PIXELS,),
            zoom_refine=ZoomRefineConfig(enabled=False),
            role_routing_enabled=True,
            role_routes=(FAST_PROFILE.role_routes[0],),
            reasoning_effort=ReasoningEffort.LOW,
            reasoning_budget_tokens=256,
            routing_tier=RoutingTier.TIER_0_GREEDY,
        )


def test_fusion_and_zoom_channel_names_stay_aligned_with_profiles() -> None:
    # Guard the small cross-module vocabulary shared by profiles and fusion.
    assert FusionChannel.PIXELS.value == PerceptionChannel.PIXELS.value
    assert FusionChannel.AX.value == PerceptionChannel.AX.value
    assert FusionChannel.OCR.value == PerceptionChannel.OCR.value
    assert FusionChannel.DOM.value == PerceptionChannel.DOM.value
    assert isinstance(DEEP_PROFILE.route_for(ModelRole.GROUNDER), RoleRouteConfig)
