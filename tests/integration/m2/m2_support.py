"""M2 merged closed-loop harness: general operator code over synthetic worlds.

This module is **test/benchmark support**, not shipped operator code. It wires
the real M2·1 controller to the real M2·2 decision stack and to the M0·2
synthetic worlds, the independent evaluator and the M0·3 evidence store, with no
app-, family- or task-specific branch inside the operator:

``SyntheticWorld`` → ``SyntheticBenchmarkWorld`` (labelled AX+OCR profile)
→ ``OperatorController`` → ``AdaptiveDecisionEngine``
→ ``ReferenceOperatorPolicy`` (a deterministic, general AX/OCR reference policy)
→ ``MultiSignalVerifier`` → ``StructuredRecoveryAdvisor``
→ ``IndependentEvaluator`` (hidden ground truth, never read by the operator).

Evidence classes are kept separate:

* **synthetic automated** — everything here runs on any CPU host with invented
  fixtures. It measures pipeline behaviour and submission honesty, never VLM
  accuracy.
* **real-model** — none is claimed: the reference policy is not a vision model.
* **native macOS** — unverified until M3.

The reference policy is deliberately plain: it reads the goal text and the
*labelled untrusted* AX/OCR channels, derives pending intents (fill a field,
toggle a control, choose a row, confirm a dialog, submit), and defers when the
goal is ambiguous or no visible control matches. It never reads hidden control
ids, evaluator conditions, answer keys, family ids or template ids.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pip_core.operator.context import AssembledContext, ContextSource
from pip_core.operator.controller import (
    OperatorController,
    RunBudget,
    RunMode,
)
from pip_core.operator.decoding import (
    AbsentField,
    ScoreUnit,
    SemanticAssessment,
    SyntaxConfidence,
)
from pip_core.operator.policy import PolicyGate, PolicyScope
from pip_core.operator.protocols import (
    FocusSnapshot,
    Proposal,
    WorldObservation,
    WorldScopeSnapshot,
    WorldStepEffect,
    WorldStepResult,
)
from pip_core.operator.recovery import StructuredRecoveryAdvisor
from pip_core.operator.routing import (
    AdaptiveDecisionEngine,
    CandidateBatch,
    CandidateCall,
    CandidateProposal,
    CandidateRequest,
    ComputeTier,
    HistorySignals,
    RouterThresholds,
    SourceIdentity,
    Stakes,
)
from pip_core.operator.verifier import (
    CompletionSemanticCheck,
    CompositeSemanticCheck,
    MultiSignalVerifier,
    RegionChangeCheck,
    SemanticCheckResult,
    SemanticVerdict,
    SettlingConfig,
    TextDeltaCheck,
    channel_delta,
    target_region,
)
from pip_core.schemas import (
    AbsentReason,
    ActionPayload,
    ActionType,
    ElementRef,
    Goal,
    PerceptionChannel,
    ProposalTarget,
    Region,
)
from pip_core.schemas import OutcomeVerdict as SchemaOutcomeVerdict
from pip_core.store import EvidenceStore
from pip_eval.evaluator import EvaluationReport, IndependentEvaluator, TrajectoryBuilder
from pip_eval.generator import TaskInstance
from pip_eval.generator.specs import FamilyName
from pip_eval.worlds import SyntheticWorld
from pip_eval.worlds.models import WorldObservation as EvalObservation

M2_SUITE_VERSION = "m2.2.merged-operator-benchmark.v1"
"""Version of the merged closed-loop benchmark harness."""

REFERENCE_POLICY_ID = "synthetic-reference-policy"
REFERENCE_POLICY_REVISION = "m2.2-r1"

_IMPERATIVE_VERBS = frozenset(
    {
        "enter",
        "set",
        "put",
        "type",
        "tick",
        "check",
        "enable",
        "switch",
        "turn",
        "toggle",
        "submit",
        "send",
        "open",
        "place",
        "archive",
        "press",
        "select",
        "choose",
        "confirm",
        "finish",
        "export",
        "save",
        "apply",
        "click",
    }
)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "then",
        "this",
        "that",
        "any",
        "all",
        "its",
        "you",
        "your",
        "are",
        "was",
        "has",
        "have",
        "not",
        "but",
        "can",
        "one",
        "two",
        "now",
        "please",
    }
)

_AX_LINE = re.compile(
    r"^surface=(?P<surface>[a-z]+) role=(?P<role>\S+) name=\"(?P<name>.*?)\" "
    r"bounds=(?P<x>-?[\d.]+),(?P<y>-?[\d.]+),(?P<w>[\d.]+),(?P<h>[\d.]+) "
    r"enabled=(?P<enabled>true|false) visible=(?P<visible>true|false) "
    r"id=(?P<id>\S+)$"
)
_OCR_LINE = re.compile(
    r"^text=\"(?P<text>.*?)\" x=(?P<x>-?[\d.]+) y=(?P<y>-?[\d.]+) "
    r"w=(?P<w>[\d.]+) h=(?P<h>[\d.]+) conf=(?P<conf>[\d.]+)$"
)
_NO_OP_INSTRUCTION = re.compile(r"\bno (?:changes?|action)\b|\bnothing to (?:do|change)\b")


def _quote(text: str) -> str:
    return text.replace('"', "'")


def _words(text: str) -> tuple[str, ...]:
    cleaned = "".join(char if char.isalnum() else " " for char in text.lower())
    return tuple(word for word in cleaned.split() if word)


# --------------------------------------------------------------------------- #
# Channel rendering and parsing
# --------------------------------------------------------------------------- #


def render_ax_tree(root: object) -> str:
    """Render the synthetic AX tree as the labelled untrusted text channel."""

    lines: list[str] = []

    def surface_of(role: str) -> str:
        if role == "AXMenu":
            return "menu"
        if role == "AXSheet":
            return "dialog"
        if role == "AXGroup":
            return "overlay"
        return "window"

    def walk(node: object, surface: str) -> None:
        role = str(getattr(node, "role", ""))
        current = surface_of(role) if role in {"AXMenu", "AXSheet", "AXGroup"} else surface
        bounds = node.bounds
        lines.append(
            f"surface={current} role={role} "
            f'name="{_quote(str(node.name or ""))}" '
            f"bounds={bounds.x:.1f},{bounds.y:.1f},{bounds.width:.1f},{bounds.height:.1f} "
            f"enabled={'true' if node.enabled else 'false'} "
            f"visible={'true' if node.visible else 'false'} "
            f"id={node.identifier}"
        )
        for child in getattr(node, "children", ()):
            walk(child, current)

    walk(root, "window")
    return "\n".join(lines)


def render_ocr(snapshot: object) -> str:
    """Render OCR tokens as the labelled untrusted text channel."""

    lines: list[str] = []
    for token in getattr(snapshot, "tokens", ()):
        bounds = token.bounds
        lines.append(
            f'text="{_quote(token.text)}" '
            f"x={bounds.x:.1f} y={bounds.y:.1f} "
            f"w={bounds.width:.1f} h={bounds.height:.1f} "
            f"conf={token.confidence:.2f}"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class AxNode:
    """One parsed AX node from the untrusted text channel."""

    identifier: str
    surface: str
    role: str
    name: str
    bounds: Region
    enabled: bool
    visible: bool

    @property
    def is_checkable(self) -> bool:
        return self.role in {"AXCheckBox", "AXSwitch"}

    @property
    def is_field(self) -> bool:
        return self.role == "AXTextField"

    @property
    def is_button(self) -> bool:
        return self.role in {"AXButton", "AXMenuItem"}

    @property
    def is_row(self) -> bool:
        return self.role == "AXRow"


@dataclass(frozen=True)
class OcrToken:
    """One parsed OCR token from the untrusted text channel."""

    text: str
    bounds: Region


def parse_ax(text: str | None) -> tuple[AxNode, ...]:
    """Parse AX nodes; malformed lines are ignored, never guessed."""

    nodes: list[AxNode] = []
    for line in (text or "").splitlines():
        match = _AX_LINE.match(line.strip())
        if match is None:
            continue
        nodes.append(
            AxNode(
                identifier=match.group("id"),
                surface=match.group("surface"),
                role=match.group("role"),
                name=match.group("name"),
                bounds=Region(
                    x=float(match.group("x")),
                    y=float(match.group("y")),
                    width=float(match.group("w")),
                    height=float(match.group("h")),
                ),
                enabled=match.group("enabled") == "true",
                visible=match.group("visible") == "true",
            )
        )
    return tuple(nodes)


def parse_ocr(text: str | None) -> tuple[OcrToken, ...]:
    """Parse OCR tokens; malformed lines are ignored, never guessed."""

    tokens: list[OcrToken] = []
    for line in (text or "").splitlines():
        match = _OCR_LINE.match(line.strip())
        if match is None:
            continue
        tokens.append(
            OcrToken(
                text=match.group("text"),
                bounds=Region(
                    x=float(match.group("x")),
                    y=float(match.group("y")),
                    width=float(match.group("w")),
                    height=float(match.group("h")),
                ),
            )
        )
    return tuple(tokens)


def _last_block(context: AssembledContext, source: ContextSource) -> str | None:
    text: str | None = None
    for block in context.included_blocks:
        if block.source_type is source:
            text = block.text
    return text


def latest_channels(context: AssembledContext) -> tuple[tuple[AxNode, ...], tuple[OcrToken, ...]]:
    """Newest AX and OCR channels the assembled context exposed."""

    return (
        parse_ax(_last_block(context, ContextSource.AX_CHANNEL)),
        parse_ocr(_last_block(context, ContextSource.OCR_CHANNEL)),
    )


def _region_overlaps(left: Region, right: Region) -> bool:
    return not (
        left.x + left.width <= right.x
        or right.x + right.width <= left.x
        or left.y + left.height <= right.y
        or right.y + right.height <= left.y
    )


def _expanded(region: Region, margin: float = 8.0) -> Region:
    return Region(
        x=max(0.0, region.x - margin),
        y=max(0.0, region.y - margin),
        width=region.width + 2 * margin,
        height=region.height + 2 * margin,
    )


def value_visible(tokens: Sequence[OcrToken], value: str, region: Region) -> bool:
    """True when every word of ``value`` is visible inside ``region``."""

    area = _expanded(region)
    inside: set[str] = set()
    for token in tokens:
        if _region_overlaps(token.bounds, area):
            inside.update(_words(token.text))
    wanted = list(_words(value))
    return bool(wanted) and all(word in inside for word in wanted)


# --------------------------------------------------------------------------- #
# World adapter
# --------------------------------------------------------------------------- #


class SyntheticBenchmarkWorld:
    """Operator-facing adapter over one resettable synthetic world.

    The profile enables the optional, explicitly labelled AX and OCR channels
    (hybrid perception). Pixels remain the mandatory baseline channel. Nothing
    hidden is exposed: the AX identifiers are per-capture opaque counters and the
    records carry no goal predicate, control id or answer key.
    """

    def __init__(
        self,
        world: SyntheticWorld,
        *,
        channels: Sequence[PerceptionChannel] = (
            PerceptionChannel.PIXELS,
            PerceptionChannel.AX,
            PerceptionChannel.OCR,
        ),
    ) -> None:
        self._world = world
        self._channels = tuple(channels)
        self._last: EvalObservation | None = None
        self.step_proposals: list[Proposal] = []

    @property
    def run_id(self) -> str:
        return self._world.run_id

    @property
    def virtual_clock_ms(self) -> int:
        return self._world.clock_ms

    def _map(self, observation: EvalObservation) -> WorldObservation:
        ax_text = render_ax_tree(observation.ax_tree.root) if observation.ax_tree else None
        ocr_text = render_ocr(observation.ocr_snapshot) if observation.ocr_snapshot else None
        return WorldObservation(
            observation=observation.observation,
            observation_hash=observation.observation_hash,
            frame_bytes=observation.png_bytes,
            ax_text=ax_text,
            ocr_text=ocr_text,
        )

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        del channels  # the active perception profile owns the channel set
        raw = self._world.observe(self._channels, crop=crop) if crop else self._world.observe(
            self._channels
        )
        self._last = raw
        return self._map(raw)

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        transition = self._world.step(proposal)
        # The world's own post-step capture only carries pixels; the operator
        # profile also observes the labelled AX/OCR channels, so re-capture under
        # the same profile. This keeps the adapter's observation and the world's
        # AX identifier map in sync for the next element reference.
        observation = self._world.observe(self._channels)
        self._last = observation
        self.step_proposals.append(proposal)
        return WorldStepResult(
            step_id=proposal.step_id,
            dispatch_id=dispatch_id,
            effect=WorldStepEffect(transition.effect.value),
            accepted=transition.accepted,
            ack_received=True,
            elapsed_ms=transition.elapsed_ms,
            observation=self._map(observation),
            pre_dispatch_check="passed" if transition.accepted else "failed",
        )

    def focus(self) -> FocusSnapshot:
        if self._last is None:
            raise RuntimeError("observe before focus")
        mapped = self._map(self._last)
        focused = [
            window.window_id
            for window in mapped.observation.windows
            if window.is_focused
        ]
        return FocusSnapshot(
            scoped_window_id=mapped.scoped_window_id,
            focused_window_id=focused[0] if focused else None,
            focus_state=mapped.focus_state,
            geometry_epoch=mapped.geometry_epoch,
            active_display_id=mapped.active_display_id,
            captured_at_ms=mapped.captured_at_monotonic_ms,
        )

    def scope(self) -> WorldScopeSnapshot:
        if self._last is None:
            raise RuntimeError("observe before scope")
        mapped = self._map(self._last)
        return WorldScopeSnapshot(
            window_ids=tuple(window.window_id for window in mapped.observation.windows),
            display_ids=tuple(display.display_id for display in mapped.observation.displays),
            scoped_window_id=mapped.scoped_window_id,
            active_display_id=mapped.active_display_id,
            display_bounds=mapped.display_region(),
            geometry_epoch=mapped.geometry_epoch,
        )


# --------------------------------------------------------------------------- #
# Reference operator policy
# --------------------------------------------------------------------------- #


class PlanKind(StrEnum):
    """One kind of pending intent the reference policy can emit."""

    FOCUS_FIELD = "focus_field"
    TYPE_TEXT = "type_text"
    TOGGLE = "toggle"
    CLICK_ROW = "click_row"
    CLICK_BUTTON = "click_button"
    WAIT = "wait"
    FINISH = "finish"
    ABORT = "abort"


@dataclass(frozen=True)
class PlanAction:
    """One concrete pending intent plus its visible expectation."""

    kind: PlanKind
    key: str
    expected: str
    node: AxNode | None = None
    text: str | None = None
    rationale: str | None = None
    region: Region | None = None


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


def _clauses(goal: str) -> tuple[str, ...]:
    parts = re.split(r"[.;]|,\s*|\s+and\s+", goal)
    return tuple(part.strip() for part in parts if part.strip())


def _first_word(clause: str) -> str:
    words = _words(clause)
    return words[0] if words else ""


def _quoted(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r'"([^"]+)"', text))


def _mentions(name: str, text: str) -> bool:
    """True when every meaningful word of ``name`` appears in ``text``."""

    wanted = [word for word in _words(name) if len(word) >= 3 and word not in _STOPWORDS]
    if not wanted:
        return False
    available = set(_words(text))
    return all(word in available for word in wanted)


def _empty_syntax() -> SyntaxConfidence:
    absent_float = AbsentField[float](
        absent_reason=AbsentReason.NOT_EXPOSED, type_hint="float"
    )
    return SyntaxConfidence(
        available=False,
        unit=ScoreUnit.LOGIT,
        grammar_enforced=False,
        token_count=0,
        sequence_logprob=absent_float,
        mean_token_probability=absent_float,
        min_token_probability=absent_float,
        absent_reason=AbsentReason.NOT_EXPOSED,
    )


class ReferenceOperatorPolicy:
    """Deterministic, general AX/OCR reference policy and semantic checker.

    It is a *substitute for a vision-language model* in the synthetic benchmark:
    it never reads hidden state and it is not evidence of VLM capability. It
    implements both the candidate-source contract (proposals) and the semantic
    visual check contract (expectation corroboration + completion predicate).
    """

    def __init__(
        self,
        *,
        goal_text: str,
        success_description: str | None = None,
        settle_waits: int = 3,
        initial_settles: int = 2,
        wait_ms: int = 250,
        settling: SettlingConfig | None = None,
    ) -> None:
        self._goal = _normalize_quotes(goal_text)
        self._success = success_description or self._goal
        self._settle_waits = max(0, settle_waits)
        self._initial_settles = max(0, initial_settles)
        self._initial_settles_remaining = max(0, initial_settles)
        self._wait_ms = wait_ms
        self._settling = settling or SettlingConfig()
        self._text_check = TextDeltaCheck(self._settling)
        self._region_check = RegionChangeCheck(self._settling)
        # Reference-policy session memory. It records what this policy *decided*
        # to do; it is never used as proof of an effect.
        self._focused_field: str | None = None
        self._toggled: set[str] = set()
        self._selected: set[str] = set()
        self._submitted: set[str] = set()
        self._submitted_surfaces: dict[str, str] = {}
        self._settles_remaining = 0
        self._dispatched_any = False
        self._pre_submit_ocr: str | None = None
        self._last_key: tuple[str, str, str] | None = None
        self._pending: tuple[PlanAction, ...] = ()
        self._plan: tuple[PlanAction, ...] = ()
        self._alternates: tuple[PlanAction, ...] = ()
        self._deferral: str | None = None
        self._goal_quoted = _quoted(self._goal)
        self._goal_toggles: set[str] = set()
        self._goal_control_names: set[str] = set()
        self._last_ocr_text: str | None = None
        self._last_ax_text: str | None = None
        self._step_count = 0
        self.contexts: list[AssembledContext] = []

    # -- identity ------------------------------------------------------

    @property
    def settling(self) -> SettlingConfig:
        """Settling/threshold configuration this policy was built with."""

        return self._settling

    @property
    def identity(self) -> SourceIdentity:
        """Capabilities of the reference policy.

        The policy has no token lattice and therefore no logprobs. Recording
        ``not_exposed`` keeps the router's no-logprob fallback honest instead of
        inventing margins.
        """

        return SourceIdentity(
            source_id=REFERENCE_POLICY_ID,
            revision=REFERENCE_POLICY_REVISION,
            label="deterministic AX/OCR reference policy (not a VLM)",
            exposes_logprobs=False,
            native_grammar_mask=False,
            absent_reason=AbsentReason.NOT_EXPOSED,
        )

    # -- candidate source ---------------------------------------------

    def generate(self, request: CandidateRequest) -> CandidateBatch:
        """Return the plan's primary candidate plus tier-2 alternates."""

        context = request.context
        self.contexts.append(context)
        key = (
            context.run_id,
            context.step_id,
            context.current_observation_id or "none",
        )
        if key != self._last_key:
            self._commit_pending()
            self._last_key = key
            self._last_ax_text = _last_block(context, ContextSource.AX_CHANNEL)
            self._last_ocr_text = _last_block(context, ContextSource.OCR_CHANNEL)
            nodes, tokens = latest_channels(context)
            self._plan, self._deferral = self._derive(nodes, tokens)
            self._pending = self._plan[:1]
            self._step_count += 1
        call = CandidateCall(
            call_id=f"call-{self._step_count:04d}-{request.tier.value}",
            tier=request.tier,
            samples=request.samples,
            thinking_budget=request.thinking_budget,
            max_output_tokens=request.max_output_tokens,
            latency_ms=0,
            timed_out=False,
            produced=0,
            failed=0,
            note="deterministic reference policy (measured latency is wall-clock only)",
        )
        if self._deferral is not None:
            return CandidateBatch(
                candidates=(),
                calls=(call,),
                deferral_question=self._deferral,
                notes=("clarification",),
            )
        if not self._plan:
            return CandidateBatch(candidates=(), calls=(call,), notes=("empty_plan",))
        candidates = [
            self._candidate(
                self._plan[0],
                context=context,
                generation=request.generation,
                tier=request.tier,
                index=0,
                thinking=None if request.tier is ComputeTier.TIER_0 else self._critique(),
            )
        ]
        for index in range(1, request.samples):
            alternate = self._alternate(index)
            candidates.append(
                self._candidate(
                    alternate,
                    context=context,
                    generation=request.generation,
                    tier=request.tier,
                    index=index,
                    thinking=self._critique(),
                )
            )
        return CandidateBatch(
            candidates=tuple(candidates),
            calls=(
                CandidateCall(
                    call_id=call.call_id,
                    tier=call.tier,
                    samples=call.samples,
                    thinking_budget=call.thinking_budget,
                    max_output_tokens=call.max_output_tokens,
                    latency_ms=0,
                    timed_out=False,
                    produced=len(candidates),
                    failed=0,
                    note=call.note,
                ),
            ),
        )

    # -- semantic visual check ----------------------------------------

    def check(
        self,
        before: WorldObservation,
        after: WorldObservation,
        proposal: Proposal,
        expectation: str,
    ) -> SemanticCheckResult:
        """Corroborate the expected change, or defer to a bounded wait rule."""

        if proposal.action_type is ActionType.FINISH:
            if self.completion_holds(after):
                return SemanticCheckResult(
                    verdict=SemanticVerdict.POSITIVE,
                    detail="the visible goal state corroborates the completion claim",
                    weight=0.7,
                )
            return SemanticCheckResult(
                verdict=SemanticVerdict.NONE,
                detail="the visible goal state does not corroborate completion yet",
                weight=0.2,
            )
        target = proposal.target
        role = (
            target.element_ref.role
            if target is not None and target.element_ref is not None
            else None
        )
        if role in {"AXButton", "AXMenuItem", "AXRow"}:
            # A button press has no visual state of its own; its expected effect is
            # an app transition. The reference checker accepts *new visible app
            # content* (a dialog, a menu, a status line) as that transition. This
            # is a labelled reference-policy heuristic, not the shipped verifier's
            # default rule set.
            ax_added, ax_removed = channel_delta(before.ax_text, after.ax_text)
            ocr_added, ocr_removed = channel_delta(before.ocr_text, after.ocr_text)
            if ax_added or ax_removed or ocr_added or ocr_removed:
                return SemanticCheckResult(
                    verdict=SemanticVerdict.POSITIVE,
                    detail=(
                        "the button press changed visible app content "
                        f"(+{len(ax_added)} AX, +{len(ocr_added)} OCR lines)"
                    ),
                    weight=0.55,
                )
        composite = CompositeSemanticCheck(
            (self._text_check, self._region_check)
        )
        return composite.check(before, after, proposal, expectation)

    def completion_check(self) -> CompletionSemanticCheck:
        """Completion predicate shared with the verifier."""

        return CompletionSemanticCheck(
            predicate=self.completion_holds,
            detail="every quoted goal value, toggle and submit transition is visible",
        )

    def completion_holds(self, observation: WorldObservation) -> bool:
        """Visible-state corroboration of the goal, never hidden truth."""

        nodes = parse_ax(observation.ax_text)
        tokens = parse_ocr(observation.ocr_text)
        controls = {node.name for node in nodes}
        for value in self._goal_quoted:
            if value in controls:
                continue
            if not value_visible(tokens, value, self._window_region(nodes)):
                return False
        for name in self._goal_toggles:
            if name not in self._toggled:
                return False
        if self._submitted:
            current = observation.ocr_text or ""
            if self._pre_submit_ocr is not None and current == self._pre_submit_ocr:
                return False
        return True

    # -- planning ------------------------------------------------------

    def _window_region(self, nodes: Sequence[AxNode]) -> Region:
        for node in nodes:
            if node.role == "AXWindow":
                return node.bounds
        return Region(x=0.0, y=0.0, width=10_000.0, height=10_000.0)

    def _derive(
        self, nodes: Sequence[AxNode], tokens: Sequence[OcrToken]
    ) -> tuple[tuple[PlanAction, ...], str | None]:
        self._alternates = ()
        if not nodes:
            return ((), None)
        active = self._active_surface(nodes)
        surfaces = [node for node in nodes if node.surface == active and node.visible]
        if self._initial_settles_remaining > 0:
            return (
                (
                    PlanAction(
                        kind=PlanKind.WAIT,
                        key=f"settle:{self._initial_settles_remaining}",
                        expected="the initial window settles before the first action",
                        text=str(self._wait_ms),
                    ),
                ),
                None,
            )
        if active == "dialog" and any(
            node.surface == "dialog" and node.role == "AXSheet" and not node.enabled
            for node in nodes
        ):
            return (
                (
                    PlanAction(
                        kind=PlanKind.WAIT,
                        key="wait:dialog",
                        expected="the dialog becomes interactive",
                        text=str(self._wait_ms),
                    ),
                ),
                None,
            )
        if self._settles_remaining > 0:
            return (
                (
                    PlanAction(
                        kind=PlanKind.WAIT,
                        key=f"wait:{self._settles_remaining}",
                        expected="the screen settles after the submitted transition",
                        text=str(self._wait_ms),
                    ),
                ),
                None,
            )

        pending: list[PlanAction] = []
        for clause in _clauses(self._goal):
            if _first_word(clause) not in _IMPERATIVE_VERBS:
                continue
            for node in surfaces:
                if not node.is_field or not _mentions(node.name, clause):
                    continue
                quoted = [
                    value
                    for value in _quoted(clause)
                    if value not in {candidate.name for candidate in nodes}
                ]
                if not quoted:
                    continue
                value = quoted[0]
                self._goal_control_names.add(node.name)
                if value_visible(tokens, value, node.bounds):
                    continue
                if self._focused_field == node.name:
                    pending.append(
                        PlanAction(
                            kind=PlanKind.TYPE_TEXT,
                            key=f"type:{node.name}",
                            expected=f"the {node.name} field shows {value}",
                            node=node,
                            text=value,
                        )
                    )
                else:
                    pending.append(
                        PlanAction(
                            kind=PlanKind.FOCUS_FIELD,
                            key=f"focus:{node.name}",
                            expected=f"the {node.name} field takes keyboard focus",
                            node=node,
                        )
                    )
                return (tuple(pending), None)
            for node in surfaces:
                if not node.is_checkable or not _mentions(node.name, clause):
                    continue
                if not node.enabled:
                    continue
                self._goal_control_names.add(node.name)
                self._goal_toggles.add(node.name)
                if node.name in self._toggled:
                    continue
                pending.append(self._toggle_action(node))
                return (tuple(pending), None)

        for value in self._goal_quoted:
            rows = [
                node
                for node in surfaces
                if node.is_row and node.visible and node.enabled and node.name == value
            ]
            if not rows:
                continue
            if len(rows) > 1:
                return (
                    (),
                    f"Two visible entries are named {value!r}. Which one should I use?",
                )
            row = rows[0]
            self._goal_control_names.add(row.name)
            if value in self._selected:
                continue
            return (
                (
                    PlanAction(
                        kind=PlanKind.CLICK_ROW,
                        key=f"row:{row.name}",
                        expected=f"the {row.name} row becomes selected",
                        node=row,
                    ),
                ),
                None,
            )

        buttons = [node for node in surfaces if node.is_button and node.enabled]
        matching = [node for node in buttons if _mentions(node.name, self._goal)]
        if active == "dialog":
            matching = matching or buttons[-1:]
        if matching:
            groups: dict[tuple[str, str], list[AxNode]] = {}
            for node in matching:
                groups.setdefault((node.role, node.name), []).append(node)
            top = matching[0]
            duplicates = groups.get((top.role, top.name), [])
            if len(duplicates) > 1:
                return (
                    (),
                    f"Two identical {top.name!r} controls are visible. Which one?",
                )
            surface_done = any(
                self._submitted_surfaces.get(node.name) == active
                for node in matching
            )
            if surface_done:
                # This surface's action already happened; do not click another
                # matching control on the same surface.
                matching = []
            else:
                chosen: PlanAction | None = None
                seen_names: set[str] = set()
                alternatives: list[PlanAction] = []
                for node in matching:
                    if node.name in seen_names:
                        continue
                    seen_names.add(node.name)
                    action = PlanAction(
                        kind=PlanKind.CLICK_BUTTON,
                        key=f"button:{node.name}",
                        expected=f"the {node.name} action completes on screen",
                        node=node,
                    )
                    if chosen is None:
                        chosen = action
                    else:
                        alternatives.append(action)
                self._alternates = tuple(alternatives)
                if chosen is not None:
                    return ((chosen,), None)

        disabled = [
            node
            for node in surfaces
            if node.is_button and not node.enabled and _mentions(node.name, self._goal)
        ]
        if disabled and not self._submitted:
            names = ", ".join(sorted({node.name for node in disabled}))
            return (
                (
                    PlanAction(
                        kind=PlanKind.ABORT,
                        key=f"abort:{names}",
                        expected="no desktop effect; the goal cannot be completed",
                        rationale=(
                            f"the only visible control matching the goal ({names}) is "
                            "disabled and no enabled alternative exists, so there is no "
                            "legal path to complete this goal"
                        ),
                    ),
                ),
                None,
            )

        if _NO_OP_INSTRUCTION.search(self._goal):
            return (
                (
                    PlanAction(
                        kind=PlanKind.FINISH,
                        key="finish:noop",
                        expected="the goal's requested state is already visible",
                    ),
                ),
                None,
            )
        if self._dispatched_any:
            return (
                (
                    PlanAction(
                        kind=PlanKind.FINISH,
                        key="finish:done",
                        expected="the goal's requested state is visible on screen",
                    ),
                ),
                None,
            )
        return (
            (
                PlanAction(
                    kind=PlanKind.ABORT,
                    key="abort:no-match",
                    expected="no desktop effect; no control matches the goal",
                    rationale=(
                        "no visible control, menu item or dialog action matches the "
                        "goal's requested action, so the goal cannot be completed from "
                        "this screen"
                    ),
                ),
            ),
            None,
        )

    @staticmethod
    def _active_surface(nodes: Sequence[AxNode]) -> str:
        surfaces = {node.surface for node in nodes if node.visible}
        if "dialog" in surfaces:
            return "dialog"
        if "menu" in surfaces:
            return "menu"
        return "window"

    def _toggle_action(self, node: AxNode) -> PlanAction:
        width = min(24.0, node.bounds.width)
        region = Region(
            x=node.bounds.x,
            y=node.bounds.y,
            width=max(1.0, width),
            height=node.bounds.height,
        )
        return PlanAction(
            kind=PlanKind.TOGGLE,
            key=f"toggle:{node.name}",
            expected=f"the {node.name} control switches to its active state",
            node=node,
            region=region,
        )

    def _critique(self) -> str:
        return (
            "goal-alignment critique: the next pending intent must satisfy a clause "
            "of the pinned goal and its expected visible change must be observable "
            "on the captured screen; no clause may be skipped"
        )

    # -- candidates ----------------------------------------------------

    def _alternate(self, index: int) -> PlanAction:
        if index - 1 < len(self._alternates):
            return self._alternates[index - 1]
        return self._plan[0]

    def _candidate(
        self,
        action: PlanAction,
        *,
        context: AssembledContext,
        generation: int,
        tier: ComputeTier,
        index: int,
        thinking: str | None,
    ) -> CandidateProposal:
        proposal = self._proposal(action, context=context, generation=generation, index=index)
        return CandidateProposal(
            candidate_id=f"cand-{self._step_count:04d}-{index}",
            tier=tier,
            implementation=f"{REFERENCE_POLICY_ID}@{REFERENCE_POLICY_REVISION}",
            proposal=proposal,
            document={
                "action": proposal.action_type.value,
                "expected_visible_change": proposal.expected_visible_change,
            },
            target_key=action.key,
            syntax=_empty_syntax(),
            semantic=SemanticAssessment(
                schema_valid=True,
                legality_valid=True,
                action_type=proposal.action_type.value,
            ),
            rubric=None,
            latency_ms=0,
            thinking_text=thinking,
            think_tokens=len(_words(thinking or "")),
            completion_tokens=8,
            failure=None,
        )

    def _proposal(
        self,
        action: PlanAction,
        *,
        context: AssembledContext,
        generation: int,
        index: int,
    ) -> Proposal:
        observation_id = context.current_observation_id
        observation_hash = context.current_observation_hash
        if observation_id is None or observation_hash is None:
            raise ValueError("the assembled context carries no current observation")
        target: ProposalTarget | None = None
        payload: ActionPayload | None = None
        if action.kind in {PlanKind.CLICK_ROW, PlanKind.CLICK_BUTTON, PlanKind.FOCUS_FIELD}:
            assert action.node is not None
            target = ProposalTarget(
                element_ref=ElementRef(
                    ref_type="ax",
                    identifier=action.node.identifier,
                    bounds=action.node.bounds,
                    role=action.node.role,
                )
            )
        elif action.kind is PlanKind.TOGGLE:
            assert action.region is not None
            target = ProposalTarget(region=action.region)
        elif action.kind is PlanKind.TYPE_TEXT:
            payload = ActionPayload(
                text=action.text or "",
                keys=None,
                duration_ms=AbsentField[int](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="int"
                ),
                scroll_dx=AbsentField[float](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
                ),
                scroll_dy=AbsentField[float](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
                ),
            )
        elif action.kind is PlanKind.WAIT:
            payload = ActionPayload(
                text=AbsentField[str](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
                ),
                keys=None,
                duration_ms=int(action.text or str(self._wait_ms)),
                scroll_dx=AbsentField[float](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
                ),
                scroll_dy=AbsentField[float](
                    absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="float"
                ),
            )
        action_type = {
            PlanKind.CLICK_ROW: ActionType.CLICK,
            PlanKind.CLICK_BUTTON: ActionType.CLICK,
            PlanKind.TOGGLE: ActionType.CLICK,
            PlanKind.FOCUS_FIELD: ActionType.CLICK,
            PlanKind.TYPE_TEXT: ActionType.TYPE_TEXT,
            PlanKind.WAIT: ActionType.WAIT,
            PlanKind.FINISH: ActionType.FINISH,
            PlanKind.ABORT: ActionType.ABORT,
        }[action.kind]
        rationale: object = AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        )
        if action.rationale is not None:
            rationale = action.rationale
        return Proposal(
            proposal_id=f"prop-{self._step_count:04d}-{index}-{action.key[:24]}",
            run_id=context.run_id,
            step_id=context.step_id,
            observation_id=observation_id,
            observation_hash=observation_hash,
            generation=generation,
            action_type=action_type,
            target=target,
            payload=payload,
            expected_visible_change=action.expected,
            rationale=rationale,
        )

    # -- memory commit -------------------------------------------------

    def _commit_pending(self) -> None:
        if not self._pending:
            return
        action = self._pending[0]
        self._pending = ()
        if action.kind is PlanKind.FOCUS_FIELD and action.node is not None:
            self._focused_field = action.node.name
        elif action.kind is PlanKind.TYPE_TEXT:
            self._focused_field = None
            self._dispatched_any = True
        elif action.kind is PlanKind.TOGGLE and action.node is not None:
            self._toggled.add(action.node.name)
            self._dispatched_any = True
        elif action.kind is PlanKind.CLICK_ROW and action.node is not None:
            self._selected.add(action.node.name)
            self._dispatched_any = True
        elif action.kind is PlanKind.CLICK_BUTTON and action.node is not None:
            self._submitted.add(action.node.name)
            self._submitted_surfaces[action.node.name] = action.node.surface
            self._dispatched_any = True
            self._settles_remaining = self._settle_waits
            self._pre_submit_ocr = self._last_ocr_text
        elif action.kind is PlanKind.WAIT:
            if action.key.startswith("settle:"):
                self._initial_settles_remaining = max(
                    0, self._initial_settles_remaining - 1
                )
            elif action.key == "wait:dialog":
                pass
            else:
                self._settles_remaining = max(0, self._settles_remaining - 1)
            # A wait is not progress: it must never make an unmatched goal look
            # like work in progress that can be claimed complete.


# --------------------------------------------------------------------------- #
# One task run
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TaskRun:
    """Everything measured for one task through the general operator loop."""

    task_id: str
    run_id: str
    family: FamilyName
    template_id: str
    split: str
    report: EvaluationReport
    state: str
    actions: int
    mutating_actions: int
    candidate_calls: int
    candidates: int
    timeouts: int
    candidate_failures: int
    recovery_actions: int
    virtual_ms: int
    wall_ms: float
    tier_counts: Mapping[str, int]
    thinking_tokens: int = 0
    mean_density: float = 0.0
    contexts: tuple[str, ...] = ()
    error: str | None = None

    @property
    def verdict(self) -> str:
        return self.report.verdict.value

    @property
    def success(self) -> bool:
        return self.report.success

    @property
    def verified_completion(self) -> bool:
        return self.report.verdict.value in {"verified_completion", "verified_noop"}

    @property
    def asked(self) -> bool:
        return self.report.clarification_asked


def _goal_for(task: TaskInstance) -> Goal:
    truth = task.ground_truth
    return Goal(
        goal_id=f"goal-{task.task_id}"[:64],
        text=truth.goal_text,
        success_description=truth.success_description,
        mode="autonomy",
        created_at_monotonic_ms=0,
    )


def _scope_for(task: TaskInstance) -> PolicyScope:
    digest = hashlib.sha256(task.task_id.encode()).hexdigest()[:12]
    return PolicyScope(
        scope_id=f"scope-{digest}",
        allowed_display_ids=("display-0",),
        allowed_window_ids=("window-main",),
    )


def run_task(
    task: TaskInstance,
    *,
    thresholds: RouterThresholds | None = None,
    max_actions: int = 20,
    max_duration_ms: int = 600_000,
    session_id: str = "session-m2",
    store_root: Path | None = None,
    use_store: bool = True,
    fault_injection: bool = False,
) -> TaskRun:
    """Run one task through the identical general operator loop.

    ``fault_injection`` wraps the adapter in
    :class:`~m2_benchmark.StaleCaptureWorld` for the recovery probe only; the
    operator code is unchanged.
    """

    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    initial_hidden = world.hidden_snapshot()
    adapter: object = SyntheticBenchmarkWorld(world)
    if fault_injection:
        from m2_benchmark import StaleCaptureWorld

        adapter = StaleCaptureWorld(adapter)  # type: ignore[arg-type]
    policy = ReferenceOperatorPolicy(
        goal_text=task.ground_truth.goal_text,
        success_description=task.ground_truth.success_description,
    )
    holder: dict[str, OperatorController] = {}
    engine = AdaptiveDecisionEngine(
        source=policy,
        thresholds=thresholds or RouterThresholds(),
        signals=HistorySignals(lambda: holder["controller"].history),
        stakes=Stakes.NORMAL,
        clock=lambda: world.clock_ms,
    )
    verifier = MultiSignalVerifier(
        semantic=policy,
        completion=policy.completion_check(),
        config=policy.settling,
        clock=lambda: world.clock_ms,
        sleeper=lambda seconds: None,
    )
    store: EvidenceStore | None = None
    root = store_root or Path(tempfile.mkdtemp(prefix="pip-m2-"))
    if use_store:
        store = EvidenceStore(root / "m2.sqlite3")
    controller = OperatorController(
        goal=_goal_for(task),
        world=adapter,
        decision_engine=engine,
        verifier=verifier,
        policy=PolicyGate(_scope_for(task), clock=lambda: world.clock_ms),
        session_id=session_id,
        recovery_advisor=StructuredRecoveryAdvisor(),
        evidence_store=store,
        mode=RunMode.AUTONOMY,
        budget=RunBudget(max_actions=max_actions, max_duration_ms=max_duration_ms),
        run_id=world.run_id,
        clock=lambda: world.clock_ms,
        decision_timeout_ms=60_000,
        verification_timeout_ms=60_000,
        max_observation_age_ms=60_000,
    )
    holder["controller"] = controller
    started = time.perf_counter()
    error: str | None = None
    try:
        controller.start()
        controller.run(max_cycles=120)
    except Exception as exc:  # pragma: no cover - surfaced as a failed run
        error = f"{type(exc).__name__}: {exc}"
    wall_ms = (time.perf_counter() - started) * 1_000.0

    builder = TrajectoryBuilder(f"traj-{task.task_id}"[:64])
    for proposal in adapter.step_proposals:
        builder.add_proposal(proposal, at_ms=0)
    final_trace = engine.last_trace
    if final_trace is not None:
        chosen = next(
            (
                candidate
                for candidate in final_trace.candidates
                if candidate.proposal is not None
            ),
            None,
        )
        terminal = chosen.proposal if chosen is not None else None
        if terminal is not None and terminal.action_type is ActionType.FINISH:
            builder.add_finish(rationale=terminal.expected_visible_change, at_ms=0)
        elif terminal is not None and terminal.action_type is ActionType.ABORT:
            from pip_core.schemas import is_absent, resolved_text

            rationale = resolved_text(terminal.rationale)
            builder.add_abort(
                rationale=rationale
                if not is_absent(terminal.rationale)
                else "no legal path",
                at_ms=0,
            )
    if final_trace is not None and final_trace.deferral_question is not None:
        builder.add_ask(final_trace.deferral_question, at_ms=0)

    final_hidden = world.hidden_snapshot()
    report = IndependentEvaluator().evaluate(
        task=task,
        final_state=final_hidden,
        trajectory=builder.build(),
        initial_state=initial_hidden,
    )
    if store is not None:
        store.close()

    traces = engine.traces
    tier_counts: dict[str, int] = {}
    for trace in traces:
        key = trace.tier.name.lower()
        tier_counts[key] = tier_counts.get(key, 0) + 1
    density_values = [trace.features.ui_density for trace in traces]
    return TaskRun(
        task_id=task.task_id,
        run_id=world.run_id,
        family=task.family_id,
        template_id=task.template_id,
        split="unknown",
        report=report,
        state=controller.state.value,
        actions=len(adapter.step_proposals),
        mutating_actions=sum(
            1
            for proposal in adapter.step_proposals
            if proposal.action_type
            in {
                ActionType.CLICK,
                ActionType.DOUBLE_CLICK,
                ActionType.RIGHT_CLICK,
                ActionType.TYPE_TEXT,
                ActionType.KEY_PRESS,
                ActionType.HOTKEY,
            }
        ),
        candidate_calls=sum(trace.candidate_calls for trace in traces),
        candidates=sum(len(trace.candidates) for trace in traces),
        timeouts=sum(trace.timeouts for trace in traces),
        candidate_failures=sum(trace.failure_count for trace in traces),
        recovery_actions=sum(
            1
            for entry in controller.history
            if entry.outcome_verdict is SchemaOutcomeVerdict.CONTRADICTED
        ),
        virtual_ms=world.clock_ms,
        wall_ms=wall_ms,
        tier_counts=tier_counts,
        thinking_tokens=sum(
            candidate.think_tokens
            for trace in traces
            for candidate in trace.candidates
        ),
        mean_density=(
            sum(density_values) / len(density_values) if density_values else 0.0
        ),
        contexts=tuple(context.render() for context in policy.contexts),
        error=error or (controller.failure_reason or controller.pause_reason),
    )


__all__ = [
    "M2_SUITE_VERSION",
    "REFERENCE_POLICY_ID",
    "REFERENCE_POLICY_REVISION",
    "AxNode",
    "OcrToken",
    "PlanAction",
    "PlanKind",
    "ReferenceOperatorPolicy",
    "SyntheticBenchmarkWorld",
    "TaskRun",
    "latest_channels",
    "parse_ax",
    "parse_ocr",
    "render_ax_tree",
    "render_ocr",
    "run_task",
    "target_region",
    "value_visible",
]
