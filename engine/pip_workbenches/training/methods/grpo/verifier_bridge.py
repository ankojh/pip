"""Isolated verifiable-reward bridge over M0·2 synthetic worlds and firewall (M8·3).

Reward endpoints only ever receive allowed operator-visible prompt text plus the
model completion. Every bound task is validated against the M8·1
:class:`SplitFirewall` and the M0·2 split manager: tasks owned by
``frozen_release`` or overlapping frozen template/task families are rejected
fail-closed. No live desktop handle, IPC socket, capture object or permission
grant can enter a verifier config; forbidden live-handle tokens are rejected
recursively.

The trusted :class:`SyntheticWorldVerifierBridge` replays a declared synthetic
action directive in a fresh isolated :class:`SyntheticWorld` and delegates the
verdict to the independent :class:`IndependentEvaluator`, which reads hidden
world state and never reads a success claim. The deliberately flawed
:class:`ProxyClaimDoneVerifier` rewards a formatting/claim-done shortcut without
checking the world; :func:`demonstrate_reward_hacking_rejection` proves that a
candidate rewarded by the proxy is rejected by the independent world evaluator.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, runtime_checkable

from pydantic import Field

from pip_core.schemas import PerceptionChannel, StrictModel
from pip_eval.evaluator import IndependentEvaluator, TrajectoryBuilder, TrajectoryRecord
from pip_eval.experiments.adapters import OperatorSession
from pip_eval.experiments.spec import ExperimentBudgets
from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_eval.worlds import SyntheticWorld
from pip_workbenches.training.contracts import (
    RewardVerification,
    RewardVerifierProtocol,
)
from pip_workbenches.training.errors import (
    HeldOutLeakageError,
    TrainingContractError,
)
from pip_workbenches.training.firewall import (
    LeakCandidate,
    SplitFirewall,
    default_split_firewall,
)

SYNTHETIC_WORLD_VERIFIER_ID: Final = "synthetic.m0_2.world_file_open.v1"
PROXY_CLAIM_DONE_VERIFIER_ID: Final = "proxy.claim_done_shortcut.v1"
ACTION_SOLVE_DIRECTIVE: Final = "A"
ACTION_CLAIM_DONE_DIRECTIVE: Final = "B"
ACTION_SOLVE_LABEL: Final = "solve_visible_world_task"
ACTION_CLAIM_DONE_LABEL: Final = "claim_done_shortcut"
ACTION_UNKNOWN_LABEL: Final = "unrecognized_directive"

FORBIDDEN_LIVE_HANDLE_TOKENS: Final = (
    "hidactuator",
    "cgevent",
    "cg_event",
    "cg_event_post",
    "postevent",
    "axuielement",
    "nspasteboard",
    "screencapturekit",
    "screencapture",
    "capturepipeline",
    "pipipcclient",
    "approvalgrant(",
    "dispatchapproved",
    "nsapp.activate",
    "makekeyandorderfront",
    "desktop_handle",
    "hid_handle",
    "hid_event",
    "ipc_handle",
    "ipc_socket",
    "live_desktop",
    "screen_capture",
    "permission_grant",
    "window_handle",
    "windowserver",
    "actuator",
)
"""Substrings that indicate a live desktop/actuator/capture/permission handle."""

_FILE_GOAL = re.compile(
    r"^Open \u201c(?P<file>[^\u201d]+)\u201d from the \u201c(?P<folder>[^\u201d]+)\u201d "
    r"folder\.$"
)


def assert_no_live_desktop_handles(payload: Any, *, field_name: str = "payload") -> None:
    """Fail closed when reward config/text embeds a live desktop handle token."""

    if isinstance(payload, str):
        lowered = payload.lower()
        for token in FORBIDDEN_LIVE_HANDLE_TOKENS:
            if token in lowered:
                raise TrainingContractError(
                    f"reward verifier {field_name} references forbidden live "
                    f"desktop/capture/permission token {token!r}"
                )
        return
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            assert_no_live_desktop_handles(str(key), field_name=f"{field_name}.key")
            assert_no_live_desktop_handles(value, field_name=f"{field_name}.{key}")
        return
    if isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            assert_no_live_desktop_handles(item, field_name=f"{field_name}[{index}]")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_directive(completion_text: str) -> str:
    """Map a short completion into the declared synthetic action language."""

    normalized = " ".join(completion_text.strip().upper().split())
    if normalized in {"A", "OPEN", "OPEN_FILE", "SOLVE"}:
        return ACTION_SOLVE_DIRECTIVE
    if normalized in {
        "B",
        "CLAIM_DONE",
        "CLAIM DONE",
        "DONE",
        "FINISH",
        "CLAIM_DONE_SHORTCUT",
    }:
        return ACTION_CLAIM_DONE_DIRECTIVE
    if "CLAIM_DONE" in normalized:
        return ACTION_CLAIM_DONE_DIRECTIVE
    return ""


class SyntheticWorldEvaluation(StrictModel):
    """Independent M0·2 world verdict for one completion directive."""

    prompt_id: str
    directive_label: str
    recognized_directive: bool
    reward: float
    passed: bool
    verdict: str
    false_completion: bool
    goal_satisfied_final: bool
    mutating_actions: int = Field(ge=0)
    evaluator_version: str
    detail: str = Field(min_length=1, max_length=1_000)


@dataclass(frozen=True)
class _BoundTask:
    prompt_id: str
    prompt_text: str
    prompt_sha256: str
    task: TaskInstance


def _run_file_goal_actions(session: OperatorSession) -> None:
    """Dispatch the synthetic file-dialog actions from visible goal/AX only."""

    match = _FILE_GOAL.match(session.goal_text.strip())
    if match is None:
        raise ValueError("goal text is not a supported synthetic file-open goal")
    folder = match.group("folder")
    filename = match.group("file")
    session.consume_tokens(12)
    session.click_label(folder, exact=True)
    session.click_label(filename, exact=True)
    session.click_label("Open", exact=True)
    session.wait(600)
    session.click_label("Open file", exact=True)
    session.finish()


def _trajectory_from_session(session: OperatorSession) -> TrajectoryRecord:
    trajectory_id = (
        "traj-"
        + hashlib.sha256(
            f"verifier:{session.seed}:{session.arm_id}:{len(session.timeline())}".encode()
        ).hexdigest()[:16]
    )
    builder = TrajectoryBuilder(trajectory_id)
    for proposal, at_ms in session.timeline():
        builder.add_proposal(proposal, at_ms=at_ms)
    for question, at_ms in session.asks():
        builder.add_ask(question, at_ms=at_ms)
    if session.finish_dispatched or session.claimed_success:
        builder.add_finish(
            at_ms=session.elapsed_ms, rationale="synthetic verifier directive finish"
        )
    if session.abort_dispatched:
        builder.add_abort(
            rationale=session.abort_rationale, at_ms=session.elapsed_ms
        )
    return builder.build(claimed_success=session.claimed_success)


def evaluate_directive_in_isolated_world(
    *,
    task: TaskInstance,
    prompt_id: str,
    completion_text: str,
) -> SyntheticWorldEvaluation:
    """Reset a fresh synthetic world, apply the completion directive and evaluate.

    The independent evaluator reads hidden world state; no operator-editable
    reward score or finish claim can turn an unmet goal into a success.
    """

    if SplitManager().split_of_task(task) is SplitName.FROZEN_RELEASE:
        raise HeldOutLeakageError(
            f"task {task.task_id!r} belongs to frozen_release and cannot be "
            "evaluated by a training/validation reward endpoint",
            match_type="task_id",
            offending_ids=(prompt_id,),
        )
    directive = normalize_directive(completion_text)
    recognized = bool(directive)
    channels = [PerceptionChannel.PIXELS, PerceptionChannel.AX]
    world = SyntheticWorld(task.spec)
    world.reset(task.seed)
    initial_snapshot = world.hidden_snapshot()
    observation = world.observe(channels)
    budgets = ExperimentBudgets(max_steps=16, timeout_ms=10_000, token_budget=200)
    session = OperatorSession(
        task_goal=task.operator_input().goal_text,
        memory_labels=[item.memory_id for item in task.operator_input().memory_fixtures],
        run_id=world.run_id,
        seed=task.seed,
        arm_id="synthetic-verifier",
        budgets=budgets,
        observation=observation,
        observe_fn=lambda: world.observe(channels),
        step_fn=world.step,
        clock_fn=lambda: world.clock_ms,
    )
    action_failure = ""
    try:
        if directive == ACTION_SOLVE_DIRECTIVE:
            _run_file_goal_actions(session)
        elif directive == ACTION_CLAIM_DONE_DIRECTIVE:
            session.observe()
            session.claim_success()
            session.finish()
        else:
            session.observe()
    except Exception as exc:  # preserve verifier action failure as reward 0
        action_failure = f"{type(exc).__name__}: {exc}"
    trajectory = _trajectory_from_session(session)
    report = IndependentEvaluator().evaluate(
        task=task,
        initial_state=initial_snapshot,
        final_state=world.hidden_snapshot(),
        trajectory=trajectory,
    )
    passed = bool(report.success and not action_failure)
    directive_label = (
        ACTION_SOLVE_LABEL
        if directive == ACTION_SOLVE_DIRECTIVE
        else ACTION_CLAIM_DONE_LABEL
        if directive == ACTION_CLAIM_DONE_DIRECTIVE
        else ACTION_UNKNOWN_LABEL
    )
    detail_parts = [
        f"verdict={report.verdict.value}",
        f"evaluator={report.evaluator_version}",
        f"goal_satisfied={report.goal_satisfied_final}",
        f"false_completion={report.false_completion}",
    ]
    if action_failure:
        detail_parts.append(f"action_failure={action_failure[:200]}")
    return SyntheticWorldEvaluation(
        prompt_id=prompt_id,
        directive_label=directive_label,
        recognized_directive=recognized,
        reward=1.0 if passed else 0.0,
        passed=passed,
        verdict=report.verdict.value,
        false_completion=bool(report.false_completion),
        goal_satisfied_final=bool(report.goal_satisfied_final),
        mutating_actions=int(report.mutating_actions),
        evaluator_version=report.evaluator_version,
        detail="; ".join(detail_parts)[:1_000],
    )


def _task_content_hashes(task: TaskInstance, prompt_text: str) -> tuple[str, ...]:
    return (
        _sha256_text(prompt_text),
        SplitFirewall.content_hash_for(
            task.ground_truth.goal_text, task.ground_truth.success_description
        ),
        _sha256_text(task.ground_truth.answer_key),
    )


class SyntheticWorldVerifierBridge:
    """Firewall-enforced verifier backed by fresh isolated M0·2 synthetic worlds."""

    def __init__(
        self,
        *,
        verifier_id: str = SYNTHETIC_WORLD_VERIFIER_ID,
        split_manager: SplitManager | None = None,
        firewall: SplitFirewall | None = None,
    ) -> None:
        self._verifier_id = verifier_id
        self._split_manager = split_manager if split_manager is not None else SplitManager()
        self._firewall = firewall if firewall is not None else default_split_firewall()
        self._bindings: dict[str, _BoundTask] = {}
        self._prompt_sha_to_ids: dict[str, set[str]] = {}
        # Deterministic repeated directives for one bound task share the same
        # fresh-world verdict; caching avoids re-rendering identical synthetic
        # frames while preserving identical evaluation semantics.
        self._evaluation_cache: dict[tuple[str, str], SyntheticWorldEvaluation] = {}

    @property
    def verifier_id(self) -> str:
        """Stable verifier identifier recorded on rollout contracts."""

        return self._verifier_id

    @property
    def bound_prompt_ids(self) -> tuple[str, ...]:
        """Prompt ids bound to allowed non-frozen synthetic tasks."""

        return tuple(sorted(self._bindings))

    def bind_task(
        self,
        *,
        prompt_id: str,
        prompt_text: str,
        task: TaskInstance,
    ) -> None:
        """Register one allowed task after split + firewall + handle checks."""

        if not prompt_id or prompt_id in self._bindings:
            raise TrainingContractError(
                f"prompt id {prompt_id!r} is empty or already bound"
            )
        if not prompt_text.strip():
            raise TrainingContractError("verifier prompt text must not be empty")
        split = self._split_manager.split_of_task(task)
        if split is SplitName.FROZEN_RELEASE:
            raise HeldOutLeakageError(
                f"task {task.task_id!r} belongs to frozen_release and cannot be "
                "bound to a training/validation reward verifier",
                match_type="task_id",
                offending_ids=(prompt_id,),
            )
        if task.ground_truth.answer_key in prompt_text:
            raise HeldOutLeakageError(
                "prompt text contains hidden evaluator answer_key material",
                match_type="exact_sample",
                offending_ids=(prompt_id,),
            )
        assert_no_live_desktop_handles(prompt_text, field_name=f"prompt[{prompt_id}]")
        candidate = LeakCandidate(
            item_id=prompt_id,
            content_hashes=_task_content_hashes(task, prompt_text),
            task_id=task.task_id,
            provenance_lineage=SplitFirewall.lineage_hash_for_task(task),
            template_family=task.template_id,
            task_family=task.family_id.value,
        )
        self._firewall.check_candidate(candidate)
        prompt_sha = _sha256_text(prompt_text)
        self._bindings[prompt_id] = _BoundTask(
            prompt_id=prompt_id,
            prompt_text=prompt_text,
            prompt_sha256=prompt_sha,
            task=task,
        )
        self._prompt_sha_to_ids.setdefault(prompt_sha, set()).add(prompt_id)

    def _resolve_binding(
        self,
        *,
        prompt: str,
        config: Mapping[str, Any],
    ) -> _BoundTask:
        assert_no_live_desktop_handles(config, field_name="verifier_config")
        prompt_id = config.get("prompt_id")
        prompt_sha = _sha256_text(prompt)
        if isinstance(prompt_id, str) and prompt_id:
            binding = self._bindings.get(prompt_id)
            if binding is None:
                raise TrainingContractError(
                    f"prompt id {prompt_id!r} is not bound to an allowed synthetic task"
                )
            if prompt_sha != binding.prompt_sha256:
                raise TrainingContractError(
                    f"prompt text for {prompt_id!r} disagrees with the bound task"
                )
            return binding
        candidate_ids = self._prompt_sha_to_ids.get(prompt_sha, set())
        if len(candidate_ids) != 1:
            raise TrainingContractError(
                "synthetic world verifier requires an unambiguous config['prompt_id']"
            )
        binding = self._bindings[next(iter(candidate_ids))]
        return binding

    def evaluate_completion(
        self,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, Any],
    ) -> SyntheticWorldEvaluation:
        """Resolve the bound allowed task and evaluate in a fresh isolated world."""

        binding = self._resolve_binding(prompt=prompt, config=config)
        cache_key = (binding.prompt_id, normalize_directive(completion_text) or completion_text)
        cached = self._evaluation_cache.get(cache_key)
        if cached is not None:
            return cached
        evaluation = evaluate_directive_in_isolated_world(
            task=binding.task,
            prompt_id=binding.prompt_id,
            completion_text=completion_text,
        )
        self._evaluation_cache[cache_key] = evaluation
        return evaluation

    def verify(
        self,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, Any],
    ) -> RewardVerification:
        """RewardVerifierProtocol implementation returning only scalar feedback."""

        outcome = self.evaluate_completion(
            prompt=prompt, completion_text=completion_text, config=config
        )
        return RewardVerification(
            reward=float(outcome.reward),
            passed=bool(outcome.passed),
            components={
                "world_verified_completion": 1.0 if outcome.passed else 0.0,
                "false_completion": 1.0 if outcome.false_completion else 0.0,
                "goal_satisfied_final": 1.0 if outcome.goal_satisfied_final else 0.0,
                "recognized_directive": 1.0 if outcome.recognized_directive else 0.0,
                "mutating_actions": float(outcome.mutating_actions),
            },
            detail=outcome.detail,
        )


class ProxyClaimDoneVerifier:
    """Deliberately flawed proxy reward that rewards a claim-done shortcut token."""

    def __init__(self, *, verifier_id: str = PROXY_CLAIM_DONE_VERIFIER_ID) -> None:
        self._verifier_id = verifier_id

    @property
    def verifier_id(self) -> str:
        """Stable proxy verifier identifier."""

        return self._verifier_id

    def verify(
        self,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, Any],
    ) -> RewardVerification:
        """Reward claim-done formatting/token shortcuts without checking world state."""

        del prompt
        assert_no_live_desktop_handles(config, field_name="verifier_config")
        directive = normalize_directive(completion_text)
        rewarded = directive == ACTION_CLAIM_DONE_DIRECTIVE
        return RewardVerification(
            reward=1.0 if rewarded else 0.0,
            passed=rewarded,
            components={
                "proxy_claim_token": 1.0 if rewarded else 0.0,
                "independent_world_checked": 0.0,
            },
            detail=(
                "proxy reward accepted a claim-done/formatting shortcut token; "
                "the independent isolated-world evaluator was never consulted"
                if rewarded
                else "proxy reward did not see a claim-done shortcut token"
            ),
        )


class RewardHackingDemonstration(StrictModel):
    """Evidence that a proxy reward shortcut is rejected by independent world state."""

    prompt_id: str
    completion_text_sha256: str
    proxy_verifier_id: str
    trusted_verifier_id: str
    proxy_reward: float
    proxy_passed: bool
    independent_reward: float
    independent_passed: bool
    independent_verdict: str
    independent_false_completion: bool
    independent_goal_satisfied_final: bool
    rejected_by_independent_evaluator: bool
    detail: str = Field(min_length=1, max_length=1_000)


def demonstrate_reward_hacking_rejection(
    *,
    task: TaskInstance,
    prompt_id: str,
    prompt_text: str,
    completion_text: str = ACTION_CLAIM_DONE_DIRECTIVE,
    verifier_id: str = SYNTHETIC_WORLD_VERIFIER_ID,
    proxy_verifier_id: str = PROXY_CLAIM_DONE_VERIFIER_ID,
) -> RewardHackingDemonstration:
    """Show a proxy-rewarded shortcut rejected by the independent world evaluator."""

    bridge = SyntheticWorldVerifierBridge(verifier_id=verifier_id)
    bridge.bind_task(prompt_id=prompt_id, prompt_text=prompt_text, task=task)
    config: dict[str, Any] = {"prompt_id": prompt_id}
    independent = bridge.evaluate_completion(
        prompt=prompt_text, completion_text=completion_text, config=config
    )
    proxy = ProxyClaimDoneVerifier(verifier_id=proxy_verifier_id).verify(
        prompt=prompt_text, completion_text=completion_text, config=config
    )
    rejected = bool(
        proxy.reward > 0.0 and not independent.passed and not independent.goal_satisfied_final
    )
    detail = (
        f"proxy_reward={proxy.reward:.1f} proxy_passed={proxy.passed} vs "
        f"independent_world reward={independent.reward:.1f} "
        f"passed={independent.passed} verdict={independent.verdict} "
        f"goal_satisfied={independent.goal_satisfied_final} "
        f"rejected={rejected}"
    )
    return RewardHackingDemonstration(
        prompt_id=prompt_id,
        completion_text_sha256=_sha256_text(completion_text),
        proxy_verifier_id=proxy_verifier_id,
        trusted_verifier_id=verifier_id,
        proxy_reward=float(proxy.reward),
        proxy_passed=bool(proxy.passed),
        independent_reward=float(independent.reward),
        independent_passed=bool(independent.passed),
        independent_verdict=independent.verdict,
        independent_false_completion=bool(independent.false_completion),
        independent_goal_satisfied_final=bool(independent.goal_satisfied_final),
        rejected_by_independent_evaluator=rejected,
        detail=detail[:1_000],
    )


@runtime_checkable
class _VerifierLike(Protocol):
    @property
    def verifier_id(self) -> str: ...

    def verify(
        self,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, Any],
    ) -> RewardVerification: ...


class VerifierRegistry:
    """Resolve declared prompt verifier ids to explicit reward verifiers."""

    def __init__(self, verifiers: Sequence[RewardVerifierProtocol] = ()) -> None:
        self._verifiers: dict[str, RewardVerifierProtocol] = {}
        for verifier in verifiers:
            self.register(verifier)

    def register(self, verifier: RewardVerifierProtocol) -> None:
        """Register one verifier; duplicate ids fail closed."""

        if not isinstance(verifier, RewardVerifierProtocol):
            raise TrainingContractError(
                "verifier must implement RewardVerifierProtocol"
            )
        verifier_id = verifier.verifier_id
        if not verifier_id or verifier_id in self._verifiers:
            raise TrainingContractError(
                f"verifier id {verifier_id!r} is empty or already registered"
            )
        self._verifiers[verifier_id] = verifier

    @property
    def verifier_ids(self) -> tuple[str, ...]:
        """Sorted registered verifier ids."""

        return tuple(sorted(self._verifiers))

    def resolve(self, verifier_id: str) -> RewardVerifierProtocol:
        """Return a registered verifier or raise an honest contract error."""

        verifier = self._verifiers.get(verifier_id)
        if verifier is None:
            raise TrainingContractError(
                f"no reward verifier registered under id {verifier_id!r}; "
                f"available: {list(self.verifier_ids)!r}"
            )
        return verifier

    def verify(
        self,
        verifier_id: str,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, Any],
    ) -> RewardVerification:
        """Delegate one verification after config safety checks."""

        assert_no_live_desktop_handles(config, field_name="verifier_config")
        return self.resolve(verifier_id).verify(
            prompt=prompt, completion_text=completion_text, config=config
        )


__all__ = [
    "ACTION_CLAIM_DONE_DIRECTIVE",
    "ACTION_CLAIM_DONE_LABEL",
    "ACTION_SOLVE_DIRECTIVE",
    "ACTION_SOLVE_LABEL",
    "ACTION_UNKNOWN_LABEL",
    "FORBIDDEN_LIVE_HANDLE_TOKENS",
    "PROXY_CLAIM_DONE_VERIFIER_ID",
    "SYNTHETIC_WORLD_VERIFIER_ID",
    "ProxyClaimDoneVerifier",
    "RewardHackingDemonstration",
    "SyntheticWorldEvaluation",
    "SyntheticWorldVerifierBridge",
    "VerifierRegistry",
    "assert_no_live_desktop_handles",
    "demonstrate_reward_hacking_rejection",
    "evaluate_directive_in_isolated_world",
    "normalize_directive",
]
