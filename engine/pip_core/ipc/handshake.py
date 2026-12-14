"""Permission-free IPC handshake fixture.

Run ``python -m pip_core.ipc.handshake`` to spin up an ephemeral engine socket in a
0o700 temporary directory, connect a client, negotiate ``hello``/``capabilities``,
prepare one synthetic dispatch intent, query it, cancel it and exit 0. It needs no
macOS permission, captures no screen and performs no desktop effect: the default
native transport refuses the intent explicitly.
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path

from pip_core.ipc.client import IpcClient
from pip_core.ipc.control import ControlPlane
from pip_core.ipc.errors import ProtocolError
from pip_core.ipc.paths import private_socket_dir
from pip_core.ipc.samples import sample_dispatch_intent
from pip_core.ipc.server import IpcServer

UNKNOWN_DISPATCH_ID = "dsp_unknown_000"


def run_handshake(socket_path: Path) -> int:
    """Exercise the full M0.1 message path against a live local socket."""

    plane = ControlPlane()
    server = IpcServer(socket_path, plane=plane)
    server.start()
    try:
        mode = stat.S_IMODE(socket_path.stat().st_mode)
        print(f"1. private socket bound at {socket_path} (mode {oct(mode)})")
        if mode != 0o600:
            print(f"   FAIL: expected socket mode 0o600, found {oct(mode)}")
            return 1

        client = IpcClient(socket_path)
        client.connect()
        try:
            capabilities = client.hello()
            print(
                "2. hello/capabilities negotiated: "
                f"session={capabilities.session_id} "
                f"schema={capabilities.negotiated_schema_version} "
                f"timebase_offset_ms={capabilities.timebase_offset_ms} "
                f"max_frame_bytes={capabilities.max_frame_bytes}"
            )
            supported = [
                capability.name for capability in capabilities.capabilities if capability.supported
            ]
            refused = [
                capability.name
                for capability in capabilities.capabilities
                if not capability.supported
            ]
            print(f"   supported={supported} refused={refused}")

            intent = sample_dispatch_intent(session_id=capabilities.session_id)
            ack = client.prepare_dispatch(intent)
            print(
                "3. prepare_dispatch recorded and answered: "
                f"dispatch={ack.dispatch_id} status={ack.status.value} "
                f"pre_dispatch_check={ack.pre_dispatch_check}"
            )

            status = client.query_intent(intent.dispatch_id)
            print(
                "4. query_intent: "
                f"status={status.status.value} unresolved={status.unresolved}"
            )

            try:
                client.query_intent(UNKNOWN_DISPATCH_ID)
            except ProtocolError as exc:
                print(f"5. unknown dispatch rejected with typed error: {exc.code.value}")

            cancel_ack = client.cancel(intent.dispatch_id, reason="handshake fixture")
            print(
                "6. cancel acknowledged: "
                f"dispatch={cancel_ack.dispatch_id} status={cancel_ack.status.value}"
            )
        finally:
            client.close()
    finally:
        server.stop()
    print("handshake complete: no OS permission requested, no desktop effect attempted")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m pip_core.ipc.handshake``."""

    argv = [] if argv is None else argv
    if argv and argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    try:
        with private_socket_dir() as directory:
            return run_handshake(directory / "pip-engine.sock")
    except (OSError, ProtocolError) as exc:
        print(f"handshake failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    raise SystemExit(main(sys.argv[1:]))
