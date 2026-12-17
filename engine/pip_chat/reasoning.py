"""Streaming reasoning extraction.

Two providers exist in the wild and Pip supports both without guessing:

* **Native reasoning** — the server streams ``delta.reasoning`` /
  ``delta.reasoning_content`` (Ollama thinking models, DeepSeek R1/V4,
  OpenRouter, vLLM reasoning parsers). Provenance is ``native``.
* **Inline tags** — the model emits ``think ... /think`` inside ``delta.content``.
  An incremental state machine splits it out even when a tag is cut across
  arbitrary chunk boundaries. Provenance is ``tag_parsed``.

When a model exposes neither, provenance is ``unavailable`` — Pip never invents a
reasoning trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pip_chat.contracts import ReasoningProvenance

SplitKind = Literal["content", "reasoning"]

OPEN_TAG_NAMES: tuple[str, ...] = ("think", "thinking")


@dataclass(frozen=True)
class ReasoningSplit:
    """One contiguous piece of a streamed delta, classified by destination."""

    kind: SplitKind
    text: str


def _content(text: str) -> ReasoningSplit:
    return ReasoningSplit(kind="content", text=text)


def _reasoning(text: str) -> ReasoningSplit:
    return ReasoningSplit(kind="reasoning", text=text)


class ThinkTagSplitter:
    """Incremental ``think`` tag splitter that is safe across chunk boundaries.

    ``feed`` returns only complete, unambiguous pieces; a trailing fragment that
    could still become a tag is held until the next chunk (or ``finish``).
    """

    def __init__(self, tag_names: tuple[str, ...] = OPEN_TAG_NAMES) -> None:
        self._tag_names = tag_names
        self._buffer = ""
        self._in_reasoning = False
        self._saw_reasoning = False

    @property
    def in_reasoning(self) -> bool:
        return self._in_reasoning

    @property
    def saw_reasoning(self) -> bool:
        return self._saw_reasoning

    @property
    def pending(self) -> str:
        """The held-back fragment, exposed for tests and diagnostics."""

        return self._buffer

    def feed(self, text: str) -> list[ReasoningSplit]:
        if not text:
            return []
        self._buffer += text
        out: list[ReasoningSplit] = []
        while self._buffer:
            if self._in_reasoning:
                if not self._consume_reasoning(out):
                    break
            elif not self._consume_content(out):
                break
        return out

    def finish(self) -> list[ReasoningSplit]:
        out: list[ReasoningSplit] = []
        if self._buffer:
            out.append(_reasoning(self._buffer) if self._in_reasoning else _content(self._buffer))
            self._buffer = ""
        return out

    # MARK: - Internal state machine

    def _consume_content(self, out: list[ReasoningSplit]) -> bool:
        """Advance content mode. Returns False when more input is needed."""

        index = self._buffer.find("<")
        if index < 0:
            out.append(_content(self._buffer))
            self._buffer = ""
            return True
        if index > 0:
            out.append(_content(self._buffer[:index]))
            self._buffer = self._buffer[index:]
            return True

        for name in self._tag_names:
            tag = f"<{name}>"
            if self._buffer.startswith(tag):
                self._buffer = self._buffer[len(tag) :]
                self._in_reasoning = True
                self._saw_reasoning = True
                return True
        if self._is_partial_open(self._buffer):
            return False
        out.append(_content("<"))
        self._buffer = self._buffer[1:]
        return True

    def _consume_reasoning(self, out: list[ReasoningSplit]) -> bool:
        """Advance reasoning mode. Returns False when more input is needed."""

        index = self._buffer.find("</")
        if index < 0:
            out.append(_reasoning(self._buffer))
            self._buffer = ""
            return True
        if index > 0:
            out.append(_reasoning(self._buffer[:index]))
            self._buffer = self._buffer[index:]
            return True

        for name in self._tag_names:
            tag = f"</{name}>"
            if self._buffer.startswith(tag):
                self._buffer = self._buffer[len(tag) :]
                self._in_reasoning = False
                return True
        if self._is_partial_close(self._buffer):
            return False
        out.append(_reasoning("<"))
        self._buffer = self._buffer[1:]
        return True

    def _is_partial_open(self, buffer: str) -> bool:
        return any(
            len(buffer) < len(f"<{name}>") and f"<{name}>".startswith(buffer)
            for name in self._tag_names
        )

    def _is_partial_close(self, buffer: str) -> bool:
        return any(
            len(buffer) < len(f"</{name}>") and f"</{name}>".startswith(buffer)
            for name in self._tag_names
        )


class ReasoningAccumulator:
    """Collects native and tag-parsed reasoning with honest provenance."""

    def __init__(self) -> None:
        self._splitter = ThinkTagSplitter()
        self._parts: list[str] = []
        self._native = False
        self._tag_parsed = False

    def add_native(self, text: str) -> None:
        if not text:
            return
        self._native = True
        self._parts.append(text)

    def add_content(self, text: str) -> list[ReasoningSplit]:
        splits = self._splitter.feed(text)
        self._absorb(splits)
        return splits

    def finish(self) -> list[ReasoningSplit]:
        splits = self._splitter.finish()
        self._absorb(splits)
        return splits

    def _absorb(self, splits: list[ReasoningSplit]) -> None:
        for split in splits:
            if split.kind == "reasoning" and split.text:
                self._tag_parsed = True
                self._parts.append(split.text)

    @property
    def text(self) -> str:
        return "".join(self._parts)

    @property
    def provenance(self) -> ReasoningProvenance:
        if self._native:
            return ReasoningProvenance.NATIVE
        if self._tag_parsed:
            return ReasoningProvenance.TAG_PARSED
        return ReasoningProvenance.UNAVAILABLE


def split_reasoning(text: str) -> tuple[str, str, ReasoningProvenance]:
    """Split one complete string into ``(content, reasoning, provenance)``."""

    splitter = ThinkTagSplitter()
    splits = splitter.feed(text) + splitter.finish()
    content = "".join(s.text for s in splits if s.kind == "content")
    reasoning = "".join(s.text for s in splits if s.kind == "reasoning")
    if reasoning:
        return content, reasoning, ReasoningProvenance.TAG_PARSED
    return content, "", ReasoningProvenance.UNAVAILABLE
