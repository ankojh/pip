"""Optional black-box Python reward verifier in a fixed local Docker sandbox.

The observable answer is one JSON value written to stdout. The candidate may
choose how to produce it; no claim is made that a particular function returned
it. Expected values and other cases never enter the container. The trusted host
compares the output and never accepts a candidate-supplied pass flag.
"""

from __future__ import annotations

import json
import os
import pwd
import re
import selectors
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import IO, Any, cast

from pip_workbenches.training.contracts import RewardVerification
from pip_workbenches.training.methods.grpo.local_verifiers import (
    VerifierUnavailableError,
    _json_equal,
    parse_finite_json_float,
)

DOCKER = "/usr/local/bin/docker"
IMAGE = "python@sha256:62dfff558065d2b648ff3cf8e22c3222b92f21d68006d2f3b6e3201260407f14"
IMAGE_ID = "sha256:4a40660ba99cf34ecfa103ce132f70c5b240c60c1254a94276b3ec3cb58d4c91"
TIMEOUT_SECONDS = 2.0
OUTPUT_LIMIT = 8192
_ENV = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "DOCKER_CONFIG": "/nonexistent"}
_WRAPPER = """import json,sys
request=json.load(sys.stdin)
scope={'__name__':'__candidate__'}
exec(compile(request['source'],'<candidate>','exec'),scope)
value=scope['solve'](request['input'])
sys.stdout.write(json.dumps(value,allow_nan=False,separators=(',',':')))
"""
_PROFILE = [
    "--pull=never", "--network=none", "--read-only", "--user=65534:65534",
    "--cap-drop=ALL", "--security-opt=no-new-privileges:true", "--pids-limit=8",
    "--memory=128m", "--memory-swap=128m", "--cpus=0.5", "--ipc=none",
    "--log-driver=none", "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=8m,mode=1777",
    "--workdir=/tmp", "--entrypoint=/usr/local/bin/python", IMAGE, "-I", "-S", "-B", "-c",
]
_TRUSTED_PROBE = """import json,os,socket,sys
from pathlib import Path
p=Path('/tmp/canary'); p.write_text('disposable')
s=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines()
       if ':' in line)
g=Path('/sys/fs/cgroup')
root=next(line.split()[3] for line in Path('/proc/mounts').read_text().splitlines()
          if line.split()[1]=='/')
v=os.statvfs('/tmp')
links={name:int(Path('/sys/class/net',name,'flags').read_text().strip(),16)&1
       for _,name in socket.if_nameindex()}
ipv4=Path('/proc/net/route').read_text().splitlines()[1:]
ipv6=[line.split() for line in Path('/proc/net/ipv6_route').read_text().splitlines()]
print(json.dumps(dict(uid=os.getuid(),up=sorted(n for n,x in links.items() if x),
 ipv4_routes=len(ipv4),non_loopback_ipv6_routes=sum(row[-1]!='lo' for row in ipv6),
 eff_caps=int(s['CapEff'].strip(),16),no_new_privs=int(s['NoNewPrivs']),
 memory=int((g/'memory.max').read_text()),swap=int((g/'memory.swap.max').read_text()),
 pids=int((g/'pids.max').read_text()),cpu=(g/'cpu.max').read_text().strip(),
 root_read_only='ro' in root.split(','),scratch_bytes=v.f_frsize*v.f_blocks,
 canary_absent=not Path(sys.argv[1]).exists(),scratch_write_ok=p.read_text()=='disposable')))
"""
_PROBE_EXPECTED = {
    "uid": 65534, "up": ["lo"], "ipv4_routes": 0, "non_loopback_ipv6_routes": 0,
    "eff_caps": 0, "no_new_privs": 1, "memory": 128 * 1024**2, "swap": 0,
    "pids": 8, "cpu": "50000 100000", "root_read_only": True,
    "scratch_bytes": 8 * 1024**2, "canary_absent": True, "scratch_write_ok": True,
}
_probe_lock = threading.Lock()


def _docker_prefix() -> list[str]:
    socket_path = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".docker/run/docker.sock"
    try:
        if not stat.S_ISSOCK(socket_path.stat().st_mode) or not Path(DOCKER).is_file():
            raise OSError("missing local Docker executable or socket")
    except OSError as exc:
        raise VerifierUnavailableError("local Docker sandbox is unavailable") from exc
    return [DOCKER, "--host", f"unix://{socket_path}"]


def _probe_sandbox(prefix: list[str]) -> bool:
    """Inspect actual container isolation with trusted code and an unmounted canary."""
    name = f"pip-grpo-probe-{uuid.uuid4().hex}"
    created = False
    removed = False
    try:
        with tempfile.TemporaryDirectory(prefix="pip-grpo-probe-") as directory:
            canary = Path(directory) / "host-canary"
            canary.write_text("disposable", encoding="utf-8")

            def call(*args: str) -> subprocess.CompletedProcess[bytes]:
                return subprocess.run(
                    [*prefix, *args], env=_ENV, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=1, check=False,
                )

            # A timed-out create can still complete in the daemon; always attempt
            # removal even when the CLI did not return a container ID.
            created = True
            create = call("create", "--name", name, *_PROFILE, _TRUSTED_PROBE, str(canary))
            if create.returncode != 0:
                return False
            inspection = call("container", "inspect", name)
            if inspection.returncode != 0:
                return False
            details = json.loads(inspection.stdout)[0]
            host = details["HostConfig"]
            if (
                host["NetworkMode"] != "none" or not host["ReadonlyRootfs"]
                or host.get("Binds") or details.get("Mounts")
                or host.get("IpcMode") != "none" or host.get("LogConfig", {}).get("Type") != "none"
            ):
                return False
            result = call("start", "--attach", name)
            return result.returncode == 0 and json.loads(result.stdout) == _PROBE_EXPECTED
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired):
        return False
    finally:
        if created:
            try:
                result = subprocess.run(
                    [*prefix, "rm", "--force", name], env=_ENV, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1, check=False,
                )
                removed = result.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                removed = False
            if not removed:
                raise VerifierUnavailableError("could not confirm sandbox probe teardown")


def python_verifier_available() -> tuple[bool, str]:
    """Check the local endpoint, pinned image and actual isolation, without pulling."""
    with _probe_lock:
        return _check_python_verifier()


def _check_python_verifier() -> tuple[bool, str]:
    try:
        prefix = _docker_prefix()
        result = subprocess.run(
            [*prefix, "image", "inspect", "--format", "{{.Id}}", IMAGE],
            env=_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=1, check=False,
        )
        if result.returncode != 0 or result.stdout.decode("ascii").strip() != IMAGE_ID:
            return False, "pinned local Python sandbox image is unavailable"
        if not _probe_sandbox(prefix):
            return False, "local Python sandbox isolation could not be verified"
        return True, "fixed local Docker sandbox and pinned image available"
    except (OSError, subprocess.TimeoutExpired, UnicodeError, VerifierUnavailableError):
        return False, "fixed local Docker sandbox or pinned image is unavailable"


def validate_python_cases(expected: Any) -> None:
    """Validate trusted black-box cases; the schema cannot supply executable tests."""
    if not isinstance(expected, dict) or set(expected) != {"cases"}:
        raise ValueError("Python verifier requires a cases object")
    cases = expected["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
        raise ValueError("Python verifier requires one to eight cases")
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"input", "expected"}:
            raise ValueError("each Python case requires only input and expected")
        try:
            encoded = json.dumps(case, allow_nan=False, ensure_ascii=True)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Python case values must be finite JSON") from exc
        if len(encoded) > 8192:
            raise ValueError("Python case exceeds size limit")


def _read_output(
    process: subprocess.Popen[bytes], payload: bytes, abort_check: Callable[[], None]
) -> tuple[bytes, bool]:
    """Bound stdin, both output streams and elapsed time without buffering excess."""
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    selector = selectors.DefaultSelector()
    for stream, event in (
        (process.stdin, selectors.EVENT_WRITE),
        (process.stdout, selectors.EVENT_READ),
        (process.stderr, selectors.EVENT_READ),
    ):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, event)
    offset = 0
    out = bytearray()
    err_count = 0
    timed_out = False
    deadline = time.monotonic() + TIMEOUT_SECONDS
    try:
        while selector.get_map():
            abort_check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            for key, _ in selector.select(min(0.05, remaining)):
                selected = cast(IO[bytes], key.fileobj)
                if selected is process.stdin:
                    try:
                        offset += os.write(selected.fileno(), payload[offset:])
                    except BrokenPipeError:
                        offset = len(payload)
                    if offset == len(payload):
                        selector.unregister(selected)
                        selected.close()
                else:
                    chunk = os.read(selected.fileno(), OUTPUT_LIMIT + 1)
                    if not chunk:
                        selector.unregister(selected)
                        selected.close()
                    elif selected is process.stdout:
                        out.extend(chunk)
                        if len(out) > OUTPUT_LIMIT:
                            raise ValueError("candidate output exceeds limit")
                    else:
                        err_count += len(chunk)
                        if err_count > OUTPUT_LIMIT:
                            raise ValueError("candidate diagnostic output exceeds limit")
        return bytes(out), timed_out
    finally:
        selector.close()


def _run_case(
    source: str, case_input: Any, abort_check: Callable[[], None] = lambda: None
) -> tuple[str, Any]:
    available, reason = python_verifier_available()
    if not available:
        raise VerifierUnavailableError(reason)
    abort_check()
    prefix = _docker_prefix()
    name = f"pip-grpo-{uuid.uuid4().hex}"
    create_command = [*prefix, "create", "--name", name, "--interactive", *_PROFILE, _WRAPPER]
    command = [*prefix, "start", "--attach", "--interactive", name]
    payload = json.dumps({"source": source, "input": case_input}, allow_nan=False).encode()
    process: subprocess.Popen[bytes] | None = None
    created = False
    status = "failed"
    output = b""
    try:
        created = True
        try:
            creation = subprocess.run(
                create_command, env=_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=1, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VerifierUnavailableError("could not create isolated container") from exc
        if creation.returncode != 0:
            raise VerifierUnavailableError("could not create isolated container")
        abort_check()
        process = subprocess.Popen(
            command, env=_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
        )
        deadline = time.monotonic() + TIMEOUT_SECONDS
        try:
            output, timed_out = _read_output(process, payload, abort_check)
            if timed_out:
                status = "timeout"
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status = "timeout"
                else:
                    try:
                        status = "ok" if process.wait(timeout=remaining) == 0 else "failed"
                    except subprocess.TimeoutExpired:
                        status = "timeout"
        except ValueError:
            status = "invalid_output"
    except OSError as exc:
        raise VerifierUnavailableError("could not launch local Docker sandbox") from exc
    finally:
        if process is not None:
            try:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=3)
            finally:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
        if created:
            try:
                removed = subprocess.run(
                    [*prefix, "rm", "--force", name], env=_ENV, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise VerifierUnavailableError("could not confirm sandbox teardown") from exc
            if removed.returncode != 0:
                raise VerifierUnavailableError("could not confirm sandbox teardown")
    if status != "ok":
        return status, None

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def invalid_constant(value: str) -> Any:
        raise ValueError("non-finite number")

    try:
        answer = json.loads(
            output, object_pairs_hook=pairs, parse_constant=invalid_constant,
            parse_float=parse_finite_json_float,
        )
    except (ValueError, UnicodeDecodeError, RecursionError):
        return "invalid_output", None
    return "ok", answer


def verify_python_cases(
    completion: str, expected: Any, *, abort_check: Callable[[], None] = lambda: None
) -> RewardVerification:
    """Evaluate observable JSON outputs against private expected case values."""
    validate_python_cases(expected)
    try:
        if len(completion.encode("utf-8")) > 16_384:
            return RewardVerification(reward=0.0, passed=False, detail="candidate source too large")
    except UnicodeEncodeError:
        return RewardVerification(reward=0.0, passed=False, detail="invalid candidate source")
    fenced = re.fullmatch(r"\s*```(?:python)?[ \t]*\n(.*?)\n```\s*", completion, re.DOTALL)
    source = fenced.group(1) if fenced is not None else completion
    for index, case in enumerate(expected["cases"]):
        abort_check()
        status, actual = _run_case(source, case["input"], abort_check)
        if status != "ok":
            return RewardVerification(
                reward=0.0, passed=False, detail=f"case {index + 1}: {status}"
            )
        if not _json_equal(actual, case["expected"]):
            return RewardVerification(
                reward=0.0, passed=False, detail=f"case {index + 1}: mismatch"
            )
    return RewardVerification(reward=1.0, passed=True, detail="all black-box cases matched")
