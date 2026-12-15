# Pip development entry points. Verified on linux-x64 and macOS 27.2 arm64 with
# Python 3.12 via uv; `swift-test` is verified on macOS only (Swift 6.4.2).
#
# Engine: Python (this Makefile). App: SwiftPM macOS 14+ package in app/ (macOS only).

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
UV ?= uv

.PHONY: setup test lint typecheck check handshake swift-test clean

## setup: create the pinned Python 3.12 environment and install engine + dev deps
setup:
	$(UV) venv --python 3.12 .venv
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

## test: full contract suite (schemas, malformed input, hooks, IPC, Swift parity)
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

## handshake: permission-free IPC handshake fixture over a private Unix socket
handshake:
	$(PYTHON) -m pip_core.ipc.handshake

## swift-test: macOS 14+ only; linux hosts have no Swift toolchain (unverified there)
swift-test:
	cd app && swift build && swift test

## clean: remove local build/test artifacts (keeps .venv)
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .build app/.build
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
