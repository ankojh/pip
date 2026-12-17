# Pip development entry points. Verified on macOS 27.2 arm64 with Python 3.12 via
# uv; the pre-pivot pip_core milestones were verified on linux-x64 too, while the
# chat engine and `tests/chat/` are unverified there. `swift-test` and
# `app-bundle` are macOS only (Swift 6.4.2).
#
# Pip is an Agentic Chat app: a local LLM + reasoning + tool-calling chat window
# with expandable Reasoning / Tools / Settings / Deep Labs panes. The chat engine
# (`engine/pip_chat/`) is Python and is driven through this Makefile; the window
# is the SwiftPM macOS 14+ package in app/ (macOS only). The historical
# computer-use engine under `engine/pip_core/` stays in the tree and under test,
# but nothing on the default launch path starts it.

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
UV ?= uv

.PHONY: setup test lint typecheck check chat-daemon handshake swift-test app-bundle clean

## setup: create the pinned Python 3.12 environment and install engine + dev deps
setup:
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

## test: full suite (chat engine/store/daemon, schemas, hooks, IPC, Swift parity)
test:
	$(PYTEST) -v

## lint: ruff static checks over engine and tests
lint:
	$(RUFF) check engine tests

## typecheck: strict mypy over the engine package
typecheck:
	$(MYPY) engine

## check: what CI runs
check: lint typecheck test

## chat-daemon: run the loopback-only chat engine on a random port (Ctrl-C to stop)
##   Prints one `PIP_CHAT_READY {json}` line with the port, the per-launch
##   X-Pip-Token and the SQLite path, then serves the chat API on 127.0.0.1 only.
##   Pip.app starts its own copy; run this by hand to drive the API with curl.
chat-daemon:
	$(PYTHON) -m pip_chat.daemon

## handshake: permission-free IPC handshake fixture over a private Unix socket
##   (retired computer-use transport; kept for the pip_core contract suite)
handshake:
	$(PYTHON) -m pip_core.ipc.handshake

## swift-test: macOS 14+ only; linux hosts have no Swift toolchain (unverified there)
swift-test:
	cd app && swift build && swift test

## app-bundle: build macOS Pip.app (Dock app, chat window, zero privacy prompts)
app-bundle:
	app/scripts/build_app_bundle.sh

## clean: remove local build/test artifacts (keeps .venv)
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .build app/.build
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
