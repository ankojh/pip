"""Prompt, chat-template, tokenizer and image-span inspection (M7·1).

Wraps the M5·3 byte tokenizer and chat template without re-implementing them:
raw message arrays, exact token IDs, special-token occurrences, assistant-prefix
spans, image patch span/count metadata (honestly marked caller-declared for the
text-only reference tokenizer) and side-by-side tokenizer comparison.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Final, Protocol, runtime_checkable

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.reference_backend import (
    BYTE_TOKENIZER,
    CHAT_TEMPLATE_DEFINITION,
    CHAT_TEMPLATE_HASH,
    CHAT_TEMPLATE_VERSION,
    ByteTokenizer,
    ChatMessage,
    PromptEncoding,
    encode_chat,
)

TOKENIZER_LAB_API_VERSION: Final = "m7.1.tokenizer-lab.v1"


class RawMessageView(StrictModel):
    """One raw chat message as supplied before template rendering."""

    role: str = Field(min_length=1, max_length=32)
    content: str = Field(max_length=8_000)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_byte_length: int = Field(ge=0)


class SpecialTokenInfo(StrictModel):
    """A named special token declared by the tokenizer."""

    name: str = Field(min_length=1, max_length=32)
    token_id: int = Field(ge=0)
    tokenizer_id: str = Field(min_length=1, max_length=128)


class SpecialTokenOccurrence(StrictModel):
    """One occurrence of a special token in an encoded prompt."""

    name: str = Field(min_length=1, max_length=32)
    token_id: int = Field(ge=0)
    position: int = Field(ge=0)


class ImagePatchSpan(StrictModel):
    """Caller-declared image patch span inside an encoded multimodal prompt."""

    span_id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="image", min_length=1, max_length=120)
    start_position: int = Field(ge=0)
    token_count: int = Field(ge=1)
    patch_count: int = Field(ge=1)
    token_ids: tuple[int, ...] = Field(default_factory=tuple, max_length=16_384)

    @model_validator(mode="after")
    def _token_ids_match_count(self) -> ImagePatchSpan:
        if self.token_ids and len(self.token_ids) != self.token_count:
            raise ValueError(
                "image patch span token_ids length must equal token_count when supplied"
            )
        return self

    @property
    def end_position(self) -> int:
        """Exclusive end position of the span."""

        return self.start_position + self.token_count - 1

    def descriptor(self) -> dict[str, object]:
        return {
            "span_id": self.span_id,
            "label": self.label,
            "start_position": self.start_position,
            "end_position": self.end_position,
            "token_count": self.token_count,
            "patch_count": self.patch_count,
            "token_ids": list(self.token_ids),
        }


class ImagePatchInspection(StrictModel):
    """Image patch spans and counts with an explicit support boundary."""

    spans: tuple[ImagePatchSpan, ...] = Field(default_factory=tuple, max_length=64)
    total_patch_count: int = Field(ge=0)
    total_image_token_count: int = Field(ge=0)
    image_token_support: str = Field(min_length=1, max_length=64)
    supports_image_tokens: bool
    caller_declared: bool
    reason: str = Field(min_length=1, max_length=1_000)

    def descriptor(self) -> dict[str, object]:
        return {
            "spans": [span.descriptor() for span in self.spans],
            "total_patch_count": self.total_patch_count,
            "total_image_token_count": self.total_image_token_count,
            "image_token_support": self.image_token_support,
            "supports_image_tokens": self.supports_image_tokens,
            "caller_declared": self.caller_declared,
            "reason": self.reason,
        }


class PromptInspection(StrictModel):
    """Complete raw-message, template, special-token and token-ID inspection."""

    api_version: str = TOKENIZER_LAB_API_VERSION
    raw_messages: tuple[RawMessageView, ...] = Field(min_length=1, max_length=128)
    template_version: str = CHAT_TEMPLATE_VERSION
    template_definition: str = CHAT_TEMPLATE_DEFINITION
    template_hash: str = CHAT_TEMPLATE_HASH
    rendered_text: str
    assistant_prefix: str | None = None
    assistant_prefix_token_count: int = Field(ge=0)
    assistant_prefix_token_ids: tuple[int, ...] = ()
    assistant_prefix_positions: tuple[int, ...] = ()
    special_token_definitions: tuple[SpecialTokenInfo, ...]
    special_token_occurrences: tuple[SpecialTokenOccurrence, ...]
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=8_192)
    token_count: int = Field(ge=1)
    decoded_text: str
    tokenizer_id: str
    tokenizer_vocab_size: int = Field(ge=1)
    image_patches: ImagePatchInspection
    notes: tuple[str, ...] = (
        "exact token IDs come from the M5·3 chat template encoder; no truncation is applied",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "raw_messages": [message.model_dump(mode="json") for message in self.raw_messages],
            "template_version": self.template_version,
            "template_definition": self.template_definition,
            "template_hash": self.template_hash,
            "rendered_text": self.rendered_text,
            "assistant_prefix": self.assistant_prefix,
            "assistant_prefix_token_count": self.assistant_prefix_token_count,
            "assistant_prefix_token_ids": list(self.assistant_prefix_token_ids),
            "assistant_prefix_positions": list(self.assistant_prefix_positions),
            "special_token_definitions": [
                item.model_dump(mode="json") for item in self.special_token_definitions
            ],
            "special_token_occurrences": [
                item.model_dump(mode="json") for item in self.special_token_occurrences
            ],
            "token_ids": list(self.token_ids),
            "token_count": self.token_count,
            "decoded_text": self.decoded_text,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_vocab_size": self.tokenizer_vocab_size,
            "image_patches": self.image_patches.descriptor(),
            "notes": list(self.notes),
        }


class TokenizerComparisonRow(StrictModel):
    """One aligned side-by-side token row across two tokenizers."""

    position: int = Field(ge=0)
    token_a_id: int | None = None
    token_a_text: str
    token_b_id: int | None = None
    token_b_text: str
    same_token_id: bool

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class TokenizerComparison(StrictModel):
    """Side-by-side comparison of two tokenizers over the same frozen text."""

    api_version: str = TOKENIZER_LAB_API_VERSION
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tokenizer_a_id: str
    tokenizer_b_id: str
    tokenizer_a_vocab_size: int = Field(ge=1)
    tokenizer_b_vocab_size: int = Field(ge=1)
    token_ids_a: tuple[int, ...]
    token_ids_b: tuple[int, ...]
    token_count_a: int = Field(ge=0)
    token_count_b: int = Field(ge=0)
    decoded_a: str
    decoded_b: str
    length_match: bool
    ids_match: bool
    difference_count: int = Field(ge=0)
    rows: tuple[TokenizerComparisonRow, ...] = Field(max_length=8_192)
    notes: tuple[str, ...] = (
        "side-by-side token IDs/text only; a tokenizer comparison never implies "
        "equal model behavior",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "text_sha256": self.text_sha256,
            "tokenizer_a_id": self.tokenizer_a_id,
            "tokenizer_b_id": self.tokenizer_b_id,
            "tokenizer_a_vocab_size": self.tokenizer_a_vocab_size,
            "tokenizer_b_vocab_size": self.tokenizer_b_vocab_size,
            "token_ids_a": list(self.token_ids_a),
            "token_ids_b": list(self.token_ids_b),
            "token_count_a": self.token_count_a,
            "token_count_b": self.token_count_b,
            "decoded_a": self.decoded_a,
            "decoded_b": self.decoded_b,
            "length_match": self.length_match,
            "ids_match": self.ids_match,
            "difference_count": self.difference_count,
            "rows": [row.descriptor() for row in self.rows],
            "notes": list(self.notes),
        }


@runtime_checkable
class SupportsTokenizer(Protocol):
    """Minimal structural tokenizer contract accepted for comparison."""

    tokenizer_id: str
    vocab_size: int

    def encode(self, text: str) -> Sequence[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _raw_message_views(messages: Sequence[ChatMessage]) -> tuple[RawMessageView, ...]:
    return tuple(
        RawMessageView(
            role=message.role,
            content=message.content,
            content_sha256=_sha256_text(message.content),
            content_byte_length=len(message.content.encode("utf-8")),
        )
        for message in messages
    )


def _special_token_map(tokenizer: ByteTokenizer) -> dict[int, str]:
    return {
        tokenizer.bos_token_id: "<bos>",
        tokenizer.eos_token_id: "<eos>",
        tokenizer.user_token_id: "<user>",
        tokenizer.assistant_token_id: "<assistant>",
        tokenizer.end_token_id: "<end>",
        tokenizer.system_token_id: "<system>",
    }


def _special_token_info(tokenizer: ByteTokenizer) -> tuple[SpecialTokenInfo, ...]:
    mapping = _special_token_map(tokenizer)
    return tuple(
        SpecialTokenInfo(
            name=name,
            token_id=token_id,
            tokenizer_id=tokenizer.tokenizer_id,
        )
        for token_id, name in sorted(mapping.items())
    )


class TokenizerLab:
    """Inspect raw prompts, templates, special tokens, image spans and tokenizers."""

    def __init__(self, tokenizer: ByteTokenizer | None = None) -> None:
        self._tokenizer = tokenizer if tokenizer is not None else BYTE_TOKENIZER

    @property
    def tokenizer(self) -> ByteTokenizer:
        return self._tokenizer

    def special_tokens(self) -> tuple[SpecialTokenInfo, ...]:
        """Named special tokens declared by the tokenizer."""

        return _special_token_info(self._tokenizer)

    def encode(
        self,
        messages: Sequence[ChatMessage],
        *,
        assistant_prefix: str | None = None,
    ) -> PromptEncoding:
        """Render exact chat-template token IDs through M5·3 ``encode_chat``."""

        return encode_chat(
            messages,
            assistant_prefix=assistant_prefix,
            tokenizer=self._tokenizer,
        )

    def inspect_prompt(
        self,
        messages: Sequence[ChatMessage],
        *,
        assistant_prefix: str | None = None,
        image_patch_spans: Sequence[ImagePatchSpan] = (),
    ) -> PromptInspection:
        """Inspect messages, template rendering, special tokens, IDs and image spans."""

        if not messages:
            raise ValueError("at least one chat message is required")
        encoded = self.encode(messages, assistant_prefix=assistant_prefix)
        token_ids = tuple(int(token) for token in encoded.token_ids)
        decoded_text = self._tokenizer.decode(token_ids)
        special_map = _special_token_map(self._tokenizer)
        occurrences = tuple(
            SpecialTokenOccurrence(
                name=special_map[token_id],
                token_id=token_id,
                position=position,
            )
            for position, token_id in enumerate(token_ids)
            if token_id in special_map
        )
        prefix_ids = tuple(
            int(token)
            for token in (
                self._tokenizer.encode(assistant_prefix)
                if assistant_prefix is not None
                else ()
            )
        )
        prefix_start = len(token_ids) - len(prefix_ids)
        prefix_positions = (
            tuple(range(prefix_start, len(token_ids))) if prefix_ids else ()
        )
        patches = self._inspect_image_patches(token_ids, image_patch_spans)
        return PromptInspection(
            raw_messages=_raw_message_views(messages),
            rendered_text=decoded_text,
            assistant_prefix=assistant_prefix,
            assistant_prefix_token_count=encoded.assistant_prefix_token_count,
            assistant_prefix_token_ids=prefix_ids,
            assistant_prefix_positions=prefix_positions,
            special_token_definitions=_special_token_info(self._tokenizer),
            special_token_occurrences=occurrences,
            token_ids=token_ids,
            token_count=len(token_ids),
            decoded_text=decoded_text,
            tokenizer_id=encoded.tokenizer_id,
            tokenizer_vocab_size=self._tokenizer.vocab_size,
            image_patches=patches,
        )

    def _inspect_image_patches(
        self,
        token_ids: Sequence[int],
        spans: Sequence[ImagePatchSpan],
    ) -> ImagePatchInspection:
        if not spans:
            return ImagePatchInspection(
                spans=(),
                total_patch_count=0,
                total_image_token_count=0,
                image_token_support="text_only_reference_tokenizer",
                supports_image_tokens=False,
                caller_declared=False,
                reason=(
                    f"{self._tokenizer.tokenizer_id} encodes UTF-8 text bytes only and "
                    "defines no image patch tokens; no image spans are fabricated. "
                    "Declare explicit spans only for a multimodal wrapper that actually "
                    "produces image tokens."
                ),
            )
        validated: list[ImagePatchSpan] = []
        seen_ids: set[str] = set()
        for span in spans:
            if span.span_id in seen_ids:
                raise ValueError(f"duplicate image patch span id {span.span_id!r}")
            seen_ids.add(span.span_id)
            if span.end_position >= len(token_ids):
                raise ValueError(
                    f"image patch span {span.span_id!r} reaches position "
                    f"{span.end_position} beyond token count {len(token_ids)}"
                )
            if span.token_ids:
                actual = tuple(
                    int(token)
                    for token in token_ids[span.start_position : span.end_position + 1]
                )
                if tuple(int(token) for token in span.token_ids) != actual:
                    raise ValueError(
                        f"image patch span {span.span_id!r} token IDs disagree with the "
                        "encoded token IDs at its span"
                    )
            validated.append(span)
        return ImagePatchInspection(
            spans=tuple(validated),
            total_patch_count=sum(span.patch_count for span in validated),
            total_image_token_count=sum(span.token_count for span in validated),
            image_token_support="caller_declared_span",
            supports_image_tokens=False,
            caller_declared=True,
            reason=(
                "image patch spans/counts were declared by the caller for a multimodal "
                f"wrapper; {self._tokenizer.tokenizer_id} itself emits only text byte tokens "
                "and does not tokenize images."
            ),
        )

    def compare_tokenizers(
        self,
        text: str,
        other: SupportsTokenizer,
    ) -> TokenizerComparison:
        """Compare this tokenizer with ``other`` over the same frozen text."""

        return compare_tokenizers(text, self._tokenizer, other)


def compare_tokenizers(
    text: str,
    tokenizer_a: SupportsTokenizer,
    tokenizer_b: SupportsTokenizer,
) -> TokenizerComparison:
    """Side-by-side token IDs and decoded pieces for two tokenizers."""

    ids_a = tuple(int(token) for token in tokenizer_a.encode(text))
    ids_b = tuple(int(token) for token in tokenizer_b.encode(text))
    decoded_a = tokenizer_a.decode(ids_a)
    decoded_b = tokenizer_b.decode(ids_b)
    rows: list[TokenizerComparisonRow] = []
    difference_count = 0
    for position in range(max(len(ids_a), len(ids_b))):
        token_a = ids_a[position] if position < len(ids_a) else None
        token_b = ids_b[position] if position < len(ids_b) else None
        same = token_a is not None and token_b is not None and token_a == token_b
        if not same:
            difference_count += 1
        rows.append(
            TokenizerComparisonRow(
                position=position,
                token_a_id=token_a,
                token_a_text=(
                    tokenizer_a.decode([token_a]) if token_a is not None else ""
                ),
                token_b_id=token_b,
                token_b_text=(
                    tokenizer_b.decode([token_b]) if token_b is not None else ""
                ),
                same_token_id=same,
            )
        )
    return TokenizerComparison(
        text_sha256=_sha256_text(text),
        tokenizer_a_id=str(tokenizer_a.tokenizer_id),
        tokenizer_b_id=str(tokenizer_b.tokenizer_id),
        tokenizer_a_vocab_size=int(tokenizer_a.vocab_size),
        tokenizer_b_vocab_size=int(tokenizer_b.vocab_size),
        token_ids_a=ids_a,
        token_ids_b=ids_b,
        token_count_a=len(ids_a),
        token_count_b=len(ids_b),
        decoded_a=decoded_a,
        decoded_b=decoded_b,
        length_match=len(ids_a) == len(ids_b),
        ids_match=ids_a == ids_b,
        difference_count=difference_count,
        rows=tuple(rows),
    )


def render_chat_template_definition() -> str:
    """Plain-language template definition from M5·3 (for UI display)."""

    return CHAT_TEMPLATE_DEFINITION


__all__ = [
    "TOKENIZER_LAB_API_VERSION",
    "ImagePatchInspection",
    "ImagePatchSpan",
    "PromptInspection",
    "RawMessageView",
    "SpecialTokenInfo",
    "SpecialTokenOccurrence",
    "SupportsTokenizer",
    "TokenizerComparison",
    "TokenizerComparisonRow",
    "TokenizerLab",
    "compare_tokenizers",
    "render_chat_template_definition",
]
