"""Typed errors for the Pip agentic chat runtime.

Every error carries a stable machine code so the loop, the daemon and the Swift
client can branch on it without parsing prose. Provider failures are sanitized:
an API key (or any caller-supplied secret) is replaced with ``[redacted]`` before
it can reach an exception message, a log line or a JSON payload.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

REDACTED = "[redacted]"


def sanitize_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Replace every non-empty secret occurrence in ``text`` with ``[redacted]``."""

    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, REDACTED)
    return sanitized


class ChatError(Exception):
    """Base class for every typed chat failure."""

    code = "chat_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code

    def to_payload(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class ProviderError(ChatError):
    """A chat-completions request failed after the endpoint accepted the call."""

    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.details = dict(details) if details else None


class ProviderUnavailableError(ProviderError):
    """The provider endpoint could not be reached or returned a non-200 status."""

    code = "provider_unavailable"


class ProviderProtocolError(ProviderError):
    """The provider returned a stream that does not match the OpenAI wire shape."""

    code = "provider_protocol_error"


class RemoteOptInRequiredError(ProviderError):
    """A non-loopback endpoint was configured without explicit remote opt-in."""

    code = "remote_opt_in_required"


class MissingApiKeyError(ProviderError):
    """A remote endpoint was allowed but no API key was supplied for this request."""

    code = "missing_api_key"


class RunCancelled(ChatError):
    """The active run was cancelled by the user or by shutdown."""

    code = "cancelled"


class WorkspacePathError(ChatError):
    """A tool path escaped the workspace root (or resolved through a symlink)."""

    code = "workspace_path_escape"


class ToolNotFoundError(ChatError):
    """The model asked for a tool that is not registered."""

    code = "tool_not_found"


class ToolPolicyError(ChatError):
    """A tool policy value is not one of ``auto | ask | disabled``."""

    code = "tool_policy_error"


class ToolExecutionError(ChatError):
    """A registered tool failed while executing its arguments."""

    code = "tool_execution_error"


class StoreError(ChatError):
    """The conversation store rejected an operation."""

    code = "store_error"


class DaemonError(ChatError):
    """The local chat daemon could not serve a request."""

    code = "daemon_error"
