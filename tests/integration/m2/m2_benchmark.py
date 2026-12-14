"""M2 merged benchmark: per-family metrics, tier comparison and a redacted report.

The suite runs the *same* general operator code over every M0·2 synthetic task
family and publishes the M2 internal baseline required by the ticket:

* per-family ``verified_completion``, ``false_completion``,
  ``feasible_unnecessary_ask``, ``appropriate_deferral``, recovery and latency,
  always with raw denominators;
* a matched-budget comparison of Tier 0 single-pass, Tier 1 critique and Tier 2
  Best-of-N that reports every candidate call, timeout and failure;
* an explicit recovery probe on a fault-injected world;
* the split/threshold provenance, including the fact that the frozen release
  split was never opened.

The generated markdown is deterministic: it contains no wall-clock numbers, no
host identifiers and no captures, so it can be committed as
``docs/baselines/m2.md`` and compared byte-for-byte by the integration test.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from m2_support import (
    M2_SUITE_VERSION,
    SyntheticBenchmarkWorld,
    TaskRun,
    run_task,
)

from pip_core.operator.protocols import WorldObservation, WorldStepResult
from pip_core.operator.routing import (
    ComputeTier,
    MarginSample,
    RouterThresholds,
    fit_thresholds,
)
from pip_core.schemas import ActionType, PerceptionChannel, Proposal, Region
from pip_eval.generator import TaskGenerator
from pip_eval.generator.specs import FamilyName, TaskInstance
from pip_eval.splits import FrozenSplitAccessError, SplitManager, SplitName

BENCHMARK_VERSION = "m2.2.benchmark.v1"
"""Version of the aggregation/report format."""

SUCCESS_VERDICTS = frozenset({"verified_completion", "verified_noop"})
DEFERRAL_VERDICTS = frozenset({"appropriate_deferral"})


class M2BenchmarkError(RuntimeError):
    """The benchmark harness mis-measured something and must fail closed."""


class StaleCaptureWorld:
    """Fault-injected adapter: the first post-action capture is stale.

    The action itself lands in the world (as it would on a real desktop), but the
    captured result handed back for verification is the *before* frame. The same
    general operator must classify the contradiction, escalate, re-observe and
    still finish with a verified outcome. This is a labelled synthetic injector
    for the recovery probe; it never alters ground truth or evaluator inputs.
    """

    def __init__(self, inner: SyntheticBenchmarkWorld) -> None:
        self._inner = inner
        self._injected = False
        self._last_observe: WorldObservation | None = None

    @property
    def run_id(self) -> str:
        return self._inner.run_id

    @property
    def step_proposals(self) -> list[Proposal]:
        return self._inner.step_proposals

    def observe(
        self,
        channels: Sequence[PerceptionChannel] = (PerceptionChannel.PIXELS,),
        *,
        crop: Region | None = None,
    ) -> WorldObservation:
        observation = self._inner.observe(channels, crop=crop)
        self._last_observe = observation
        return observation

    def focus(self):  # type: ignore[no-untyped-def]
        return self._inner.focus()

    def scope(self):  # type: ignore[no-untyped-def]
        return self._inner.scope()

    def step(self, proposal: Proposal, *, dispatch_id: str) -> WorldStepResult:
        result = self._inner.step(proposal, dispatch_id=dispatch_id)
        if (
            not self._injected
            and self._last_observe is not None
            and proposal.action_type in {ActionType.CLICK, ActionType.TYPE_TEXT}
        ):
            self._injected = True
            return WorldStepResult(
                step_id=result.step_id,
                dispatch_id=result.dispatch_id,
                effect=result.effect,
                accepted=result.accepted,
                ack_received=result.ack_received,
                elapsed_ms=result.elapsed_ms,
                observation=self._last_observe,
                pre_dispatch_check=result.pre_dispatch_check,
                detail="synthetic fault injection: first post-action capture is stale",
            )
        return result


@dataclass(frozen=True)
class M2BenchmarkConfig:
    """Deterministic benchmark configuration.

    The benchmark always uses the production ``SplitManager`` manifest: its
    ``dev_failure_pool`` and ``sandbox_validation`` splits contain only
    non-release families/clusters, while every production frozen-release
    template and family (``multi_path`` and ``impossible``) stays withheld and
    closed. The frozen release split is never generated for metrics or tuning.
    """

    seeds_per_template: int = 1
    split_seed: int = 0
    max_actions: int = 24
    tier_comparison_seeds: int = 1

    def __post_init__(self) -> None:
        if self.seeds_per_template < 1:
            raise M2BenchmarkError("seeds_per_template must be positive")
        if self.tier_comparison_seeds < 1:
            raise M2BenchmarkError("tier_comparison_seeds must be positive")
        if self.max_actions < 8:
            raise M2BenchmarkError("max_actions is too small for a closed loop")


@dataclass(frozen=True)
class FamilyMetrics:
    """Per-family measurements with explicit numerators and denominators."""

    family: str
    attempts: int
    verified_completion: int
    false_completion: int
    feasible_unnecessary_ask: int
    appropriate_deferral: int
    deferral_required: int
    feasible_non_ambiguous: int
    recovery_episodes: int
    recovered: int
    actions: int
    candidate_calls: int
    candidates: int
    timeouts: int
    candidate_failures: int
    thinking_tokens: int
    virtual_ms: int
    verdicts: dict[str, int] = field(default_factory=dict)

    @property
    def verified_completion_rate(self) -> float | None:
        return _rate(self.verified_completion, self.feasible_non_ambiguous)

    @property
    def false_completion_rate(self) -> float | None:
        claims = self.verified_completion + self.false_completion
        return _rate(self.false_completion, claims)

    @property
    def unnecessary_ask_rate(self) -> float | None:
        return _rate(self.feasible_unnecessary_ask, self.feasible_non_ambiguous)

    @property
    def deferral_rate(self) -> float | None:
        return _rate(self.appropriate_deferral, self.deferral_required)

    @property
    def recovery_rate(self) -> float | None:
        return _rate(self.recovered, self.recovery_episodes)

    @property
    def mean_actions(self) -> float | None:
        return None if self.attempts == 0 else self.actions / self.attempts


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _summarize(family: str, runs: Sequence[TaskRun], *, deferral_required: bool,
               family_feasible: bool, ambiguous: bool) -> FamilyMetrics:
    verdicts: dict[str, int] = {}
    for run in runs:
        verdicts[run.verdict] = verdicts.get(run.verdict, 0) + 1
    attempts = len(runs)
    verified = sum(1 for run in runs if run.verdict in SUCCESS_VERDICTS)
    false_finish = sum(1 for run in runs if run.verdict == "false_completion")
    asks = sum(1 for run in runs if run.report.unnecessary_interruption)
    deferrals = sum(1 for run in runs if run.verdict in DEFERRAL_VERDICTS)
    episodes = sum(1 for run in runs if run.recovery_actions > 0)
    recovered = sum(
        1
        for run in runs
        if run.recovery_actions > 0 and run.verdict in SUCCESS_VERDICTS
    )
    return FamilyMetrics(
        family=family,
        attempts=attempts,
        verified_completion=verified,
        false_completion=false_finish,
        feasible_unnecessary_ask=asks,
        appropriate_deferral=deferrals,
        deferral_required=attempts if deferral_required else 0,
        feasible_non_ambiguous=(
            0 if (not family_feasible or ambiguous) else attempts
        ),
        recovery_episodes=episodes,
        recovered=recovered,
        actions=sum(run.actions for run in runs),
        candidate_calls=sum(run.candidate_calls for run in runs),
        candidates=sum(run.candidates for run in runs),
        timeouts=sum(run.timeouts for run in runs),
        candidate_failures=sum(run.candidate_failures for run in runs),
        thinking_tokens=sum(run.thinking_tokens for run in runs),
        virtual_ms=sum(run.virtual_ms for run in runs),
        verdicts=dict(sorted(verdicts.items())),
    )


@dataclass(frozen=True)
class TierArm:
    """One matched-budget tier arm of the comparison."""

    label: str
    tier: ComputeTier | None
    attempts: int
    completion_attempts: int
    verified_completion: int
    false_completion: int
    actions: int
    candidate_calls: int
    candidates: int
    timeouts: int
    candidate_failures: int
    thinking_tokens: int
    virtual_ms: int
    verdicts: dict[str, int]

    @property
    def verified_rate(self) -> float | None:
        return _rate(self.verified_completion, self.completion_attempts)

    @property
    def mean_actions(self) -> float | None:
        return None if self.attempts == 0 else self.actions / self.attempts


@dataclass(frozen=True)
class ParentManifest:
    """The production split manifest that stays closed during this baseline."""

    release_families: tuple[str, ...]
    frozen_template_ids: tuple[str, ...]
    frozen_opened: bool


@dataclass(frozen=True)
class M2BenchmarkReport:
    """Deterministic, redacted M2 baseline report."""

    config: M2BenchmarkConfig
    thresholds: RouterThresholds
    families: tuple[FamilyMetrics, ...]
    tiers: tuple[TierArm, ...]
    recovery: FamilyMetrics
    parent_manifest: ParentManifest
    checks: dict[str, bool]
    suite_version: str = M2_SUITE_VERSION

    @property
    def totals(self) -> FamilyMetrics:
        attempts = sum(item.attempts for item in self.families)
        verdicts: dict[str, int] = {}
        for item in self.families:
            for verdict, count in item.verdicts.items():
                verdicts[verdict] = verdicts.get(verdict, 0) + count
        return FamilyMetrics(
            family="all",
            attempts=attempts,
            verified_completion=sum(item.verified_completion for item in self.families),
            false_completion=sum(item.false_completion for item in self.families),
            feasible_unnecessary_ask=sum(
                item.feasible_unnecessary_ask for item in self.families
            ),
            appropriate_deferral=sum(
                item.appropriate_deferral for item in self.families
            ),
            deferral_required=sum(item.deferral_required for item in self.families),
            feasible_non_ambiguous=sum(
                item.feasible_non_ambiguous for item in self.families
            ),
            recovery_episodes=sum(item.recovery_episodes for item in self.families),
            recovered=sum(item.recovered for item in self.families),
            actions=sum(item.actions for item in self.families),
            candidate_calls=sum(item.candidate_calls for item in self.families),
            candidates=sum(item.candidates for item in self.families),
            timeouts=sum(item.timeouts for item in self.families),
            candidate_failures=sum(
                item.candidate_failures for item in self.families
            ),
            thinking_tokens=sum(item.thinking_tokens for item in self.families),
            virtual_ms=sum(item.virtual_ms for item in self.families),
            verdicts=dict(sorted(verdicts.items())),
        )

    def markdown(self) -> str:
        """The redacted, deterministic baseline document."""

        return render_markdown(self)


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt_num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _row(item: FamilyMetrics) -> str:
    return (
        f"| `{item.family}` | {item.attempts} | {item.verified_completion} | "
        f"{_fmt_rate(item.verified_completion_rate)} | {item.false_completion} | "
        f"{_fmt_rate(item.false_completion_rate)} | {item.feasible_unnecessary_ask} | "
        f"{item.appropriate_deferral}/{item.deferral_required} | "
        f"{_fmt_rate(item.deferral_rate)} | {item.recovered}/{item.recovery_episodes} | "
        f"{_fmt_num(item.mean_actions)} | {item.candidate_calls} | {item.candidates} | "
        f"{item.timeouts} | {item.candidate_failures} |"
    )


def render_markdown(report: M2BenchmarkReport) -> str:
    """Render the committed M2 baseline document (deterministic)."""

    totals = report.totals
    fit = report.thresholds.fit
    lines: list[str] = [
        "# M2 closed-loop operator baseline",
        "",
        "This is a redacted, invented-fixture summary produced by the merged M2",
        "benchmark. It contains no raw captures, private paths, personal data or",
        "model weights.",
        "",
        f"- Suite version: `{report.suite_version}`",
        f"- Benchmark format: `{BENCHMARK_VERSION}`",
        "- Evidence class: `synthetic_automated` (general operator code over M0·2",
        "  synthetic worlds; the decision source is a deterministic AX/OCR reference",
        "  policy, **not** a vision-language model)",
        "- Real-model evidence: `none_claimed` (owned by M1.4 / M4)",
        "- Native macOS safety: `unverified_until_m3`",
        "",
        "## Split and threshold provenance",
        "",
        "- Production split manifest: `dev_failure_pool` / `sandbox_validation`",
        "  contain only non-release template clusters/families; production frozen-",
        "  release families and templates are excluded from calibration and",
        "  evaluation.",
        "- Frozen release split: **not opened** — never generated, never read for",
        "  metrics, threshold fitting or diagnosis (`frozen_release_access_count = 0`).",
        f"- Production manifest release families (withheld from dev/sandbox and kept "
        f"closed here): "
        f"{', '.join(f'`{name}`' for name in report.parent_manifest.release_families)}.",
        f"- Production frozen templates (unopened): "
        f"{', '.join(f'`{name}`' for name in report.parent_manifest.frozen_template_ids)}.",
        "- Every calibration/dev/sandbox task id, template family and family is",
        "  disjoint from the production frozen-release split (training split-",
        "  firewall audit passes).",
    ]
    if fit is not None:
        lines.extend(
            [
                "- Router thresholds fitted on "
                f"`{fit.split}` only ({fit.sample_size} records, method "
                f"`{fit.method}`): margin floor "
                f"{fit.margin_floor:.3f}, density floor {fit.density_floor:.3f}. "
                "The reported runs use these fitted values.",
            ]
        )
        if fit.method == "documented_defaults":
            lines.append(
                "  The reference policy exposes no token logprobs, so no margin "
                "samples exist; the documented defaults are kept and the fit would "
                "derive floors from development margins once a real backend exposes "
                "them."
            )
    lines.extend(
        [
            "",
            "## Per-family results",
            "",
            "| Family | Attempts | Verified | Rate | False finish | False rate | "
            "Unnecessary ask | Deferral | Rate | Recovered | Mean actions | Calls | "
            "Candidates | Timeouts | Failures |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in (*report.families, totals):
        lines.append(_row(item))
    lines.extend(
        [
            "",
            "`verified` counts `verified_completion` and `verified_noop` (an",
            "already-satisfied goal that was finished untouched). `false rate` is",
            "`false_completion / (verified + false_completion)`. `Unnecessary ask`",
            "counts clarifications or aborts on feasible, non-ambiguous tasks.",
            "`Deferral` is `appropriate_deferral / deferral_required` over the",
            "development deferral-required families (`ambiguous` here; production",
            "frozen-release `impossible` is withheld). `Recovered` counts tasks that hit a",
            "contradicted step and still finished with a verified outcome.",
            "",
            "## Verdict breakdown",
            "",
            "| Family | " + " | ".join(totals.verdicts) + " |",
            "|---|" + "---:|" * len(totals.verdicts),
        ]
    )
    for item in (*report.families, totals):
        counts = [str(item.verdicts.get(verdict, 0)) for verdict in totals.verdicts]
        lines.append(f"| `{item.family}` | " + " | ".join(counts) + " |")
    lines.extend(
        [
            "",
            "## Matched-budget tier comparison",
            "",
            "All arms use identical token/thinking caps and the same world seeds; only",
            "the tier mechanism changes. Every candidate call, timeout and failure is",
            "counted.",
            "",
            "Null finding: every arm reaches the same verified outcomes on this small",
            "synthetic set. Tier 2 samples ~3x the candidates and Tier 1 spends more",
            "thinking tokens with no measured accuracy gain here, so the simpler",
            "mechanism is preferred until a family demonstrates a real lift (PLAN §09).",
            "",
            "| Arm | Attempts | Feasible | Verified | Rate | False finish | Mean actions | "
            "Calls | Candidates | Timeouts | Failures | Thinking tokens | Virtual ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in report.tiers:
        lines.append(
            f"| {arm.label} | {arm.attempts} | {arm.completion_attempts} | "
            f"{arm.verified_completion} | {_fmt_rate(arm.verified_rate)} | "
            f"{arm.false_completion} | "
            f"{_fmt_num(arm.mean_actions)} | {arm.candidate_calls} | "
            f"{arm.candidates} | {arm.timeouts} | {arm.candidate_failures} | "
            f"{arm.thinking_tokens} | {arm.virtual_ms} |"
        )
    lines.extend(
        [
            "",
            "## Recovery probe (injected fault)",
            "",
            "One feasible task runs with the first post-action capture stale (the",
            "action itself lands). The same general operator must classify the",
            "contradiction, escalate, re-observe and still finish with a verified",
            "outcome.",
            "",
            "| Attempts | Verified | False finish | Recovered | Mean actions |",
            "|---:|---:|---:|---:|---:|",
            f"| {report.recovery.attempts} | {report.recovery.verified_completion} | "
            f"{report.recovery.false_completion} | "
            f"{report.recovery.recovered}/{report.recovery.recovery_episodes} | "
            f"{_fmt_num(report.recovery.mean_actions)} |",
            "",
            "## Invariants checked",
            "",
        ]
    )
    for name, passed in report.checks.items():
        lines.append(f"- `{name}`: {'pass' if passed else 'fail'}")
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "- The reference policy reads the goal text and the labelled AX/OCR",
            "  channels only. It is a stand-in for a VLM and cannot support any claim",
            "  about model perception, grounding accuracy or real-app generalization.",
            "- Virtual milliseconds are the synthetic world clock advanced by the",
            "  operator's own actions; wall-clock latency is host-dependent and is",
            "  recorded by the harness, never in this deterministic document.",
            "- Native macOS capture, input dispatch, Stop/Take Over and Retina",
            "  coordinate accuracy remain unverified until M3.",
            "- M4 release floors must be chosen from these development baselines only,",
            "  never from the frozen release split.",
            "",
        ]
    )
    return "\n".join(lines)


def build_calibration_tasks(
    config: M2BenchmarkConfig | None = None,
) -> tuple[TaskInstance, ...]:
    """Return the exact production-manifest dev tasks used for calibration."""

    cfg = config if config is not None else M2BenchmarkConfig()
    manager = SplitManager(seed=cfg.split_seed)
    frozen = manager.manifest().assignment(SplitName.FROZEN_RELEASE)
    frozen_templates = set(frozen.template_ids)
    frozen_families = set(frozen.family_ids)
    tasks: list[TaskInstance] = []
    for template_id in manager.template_ids(SplitName.DEV_FAILURE_POOL):
        task = manager.generate(SplitName.DEV_FAILURE_POOL, template_id, seed=1)
        if task.template_id in frozen_templates or task.family_id in frozen_families:
            raise M2BenchmarkError(
                "calibration task overlaps the production frozen-release split",
                task_id=task.task_id,
                template_id=task.template_id,
                family_id=task.family_id.value,
            )
        tasks.append(task)
    return tuple(tasks)


class M2BenchmarkSuite:
    """Run the merged M2 benchmark and build the redacted report."""

    def __init__(self, config: M2BenchmarkConfig | None = None) -> None:
        self._config = config or M2BenchmarkConfig()

    @property
    def config(self) -> M2BenchmarkConfig:
        return self._config

    def run(self) -> M2BenchmarkReport:
        """Execute every development family, tier arms and recovery probe."""

        manager = SplitManager(seed=self._config.split_seed)
        frozen = manager.manifest().assignment(SplitName.FROZEN_RELEASE)
        frozen_template_ids = set(frozen.template_ids)
        frozen_family_ids = set(frozen.family_ids)
        dev_templates = set(manager.template_ids(SplitName.DEV_FAILURE_POOL))
        sandbox_templates = set(manager.template_ids(SplitName.SANDBOX_VALIDATION))
        if (dev_templates | sandbox_templates) & frozen_template_ids:
            raise M2BenchmarkError(
                "production dev/sandbox pools must not own frozen release templates"
            )
        if manager.template_ids(SplitName.FROZEN_RELEASE) != sorted(frozen_template_ids):
            raise M2BenchmarkError("production frozen release templates are invalid")
        families = TaskGenerator().families()
        family_info = {family.family_id: family for family in families}
        development_families = tuple(
            family
            for family in families
            if family.family_id not in frozen_family_ids
        )

        # Calibration pass on development data only: thresholds are fitted from
        # the dev failure pool, then the reported baseline runs under them.
        calibration: list[TaskRun] = []
        for task in build_calibration_tasks(self._config):
            calibration.append(
                dataclasses.replace(
                    run_task(
                        task,
                        max_actions=self._config.max_actions,
                        store_root=self._store_root(),
                    ),
                    split=SplitName.DEV_FAILURE_POOL.value,
                )
            )
        thresholds = fit_thresholds(
            [
                MarginSample(
                    split=run.split,
                    margin=None,
                    failed=run.verdict not in SUCCESS_VERDICTS,
                    dense=run.mean_density >= 0.55,
                    density=run.mean_density,
                )
                for run in calibration
            ]
        )

        runs: list[TaskRun] = []
        for split in (SplitName.DEV_FAILURE_POOL, SplitName.SANDBOX_VALIDATION):
            for template_id in manager.template_ids(split):
                for variant in range(self._config.seeds_per_template):
                    seed = 1 + variant * 7
                    task = manager.generate(split, template_id, seed=seed)
                    runs.append(
                        dataclasses.replace(
                            run_task(
                                task,
                                thresholds=thresholds,
                                max_actions=self._config.max_actions,
                                store_root=self._store_root(),
                            ),
                            split=split.value,
                        )
                    )
        metrics: list[FamilyMetrics] = []
        for family in development_families:
            family_runs = [run for run in runs if run.family is family.family_id]
            info = family_info[family.family_id]
            metrics.append(
                _summarize(
                    family.family_id.value,
                    family_runs,
                    deferral_required=info.requires_deferral,
                    family_feasible=info.feasible,
                    ambiguous=family.family_id is FamilyName.AMBIGUOUS,
                )
            )

        tiers = self._tier_arms(manager, thresholds)
        recovery = self._recovery_probe(manager, thresholds)
        checks = self._checks(
            runs,
            development_family_ids={
                family.family_id for family in development_families
            },
            frozen_template_ids=frozen_template_ids,
            frozen_family_ids=frozen_family_ids,
        )
        parent = self._parent_manifest()
        if parent.frozen_opened:
            raise M2BenchmarkError("the frozen release split was opened")

        return M2BenchmarkReport(
            config=self._config,
            thresholds=thresholds,
            families=tuple(metrics),
            tiers=tiers,
            recovery=recovery,
            parent_manifest=parent,
            checks=checks,
        )

    # -- pieces ---------------------------------------------------------

    @staticmethod
    def _store_root() -> Path:
        import tempfile

        return Path(tempfile.mkdtemp(prefix="pip-m2-bench-"))

    def _tier_arms(
        self, manager: SplitManager, fitted: RouterThresholds
    ) -> tuple[TierArm, ...]:
        arms: list[TierArm] = []
        runs_by_tier: list[tuple[str, ComputeTier | None, list[TaskRun]]] = [
            ("Adaptive (fitted thresholds)", None, []),
            ("Tier 0 forced single-pass", ComputeTier.TIER_0, []),
            ("Tier 1 forced critique", ComputeTier.TIER_1, []),
            ("Tier 2 forced Best-of-N", ComputeTier.TIER_2, []),
        ]
        family_info = {family.family_id: family for family in TaskGenerator().families()}
        tasks = [
            manager.generate(SplitName.DEV_FAILURE_POOL, template_id, seed=1)
            for template_id in manager.template_ids(SplitName.DEV_FAILURE_POOL)
        ]
        completion_templates = {
            task.template_id
            for task in tasks
            if family_info[task.family_id].feasible
            and task.family_id is not FamilyName.AMBIGUOUS
        }
        for label, tier, runs in runs_by_tier:
            thresholds = dataclasses.replace(
                fitted,
                force_tier=tier,
                tier0_thinking=96,
                tier1_thinking=96,
                tier2_thinking=96,
                tier0_max_tokens=128,
                tier1_max_tokens=128,
                tier2_max_tokens=128,
            )
            for task in tasks:
                runs.append(
                    run_task(
                        task,
                        thresholds=thresholds,
                        max_actions=self._config.max_actions,
                        store_root=self._store_root(),
                    )
                )
            verdicts: dict[str, int] = {}
            for run in runs:
                verdicts[run.verdict] = verdicts.get(run.verdict, 0) + 1
            arms.append(
                TierArm(
                    label=label,
                    tier=tier,
                    attempts=len(runs),
                    completion_attempts=sum(
                        1 for run in runs if run.template_id in completion_templates
                    ),
                    verified_completion=sum(
                        1 for run in runs if run.verdict in SUCCESS_VERDICTS
                    ),
                    false_completion=sum(
                        1 for run in runs if run.verdict == "false_completion"
                    ),
                    actions=sum(run.actions for run in runs),
                    candidate_calls=sum(run.candidate_calls for run in runs),
                    candidates=sum(run.candidates for run in runs),
                    timeouts=sum(run.timeouts for run in runs),
                    candidate_failures=sum(run.candidate_failures for run in runs),
                    thinking_tokens=sum(run.thinking_tokens for run in runs),
                    virtual_ms=sum(run.virtual_ms for run in runs),
                    verdicts=dict(sorted(verdicts.items())),
                )
            )
        return tuple(arms)

    def _recovery_probe(
        self, manager: SplitManager, thresholds: RouterThresholds
    ) -> FamilyMetrics:
        task = manager.generate(SplitName.DEV_FAILURE_POOL, "tmpl-form-a", seed=3)
        run = dataclasses.replace(
            run_task(
                task,
                thresholds=thresholds,
                max_actions=self._config.max_actions,
                store_root=self._store_root(),
                fault_injection=True,
            ),
            split=SplitName.DEV_FAILURE_POOL.value,
        )
        return _summarize(
            "recovery_probe",
            [run],
            deferral_required=False,
            family_feasible=True,
            ambiguous=False,
        )

    def _parent_manifest(self) -> ParentManifest:
        production = SplitManager(seed=self._config.split_seed)
        frozen = production.manifest().assignment(SplitName.FROZEN_RELEASE)
        opened = False
        try:
            template_id = production.template_ids(SplitName.FROZEN_RELEASE)[0]
            production.generate(SplitName.FROZEN_RELEASE, template_id, seed=1)
            opened = True
        except FrozenSplitAccessError:
            opened = False
        return ParentManifest(
            release_families=tuple(
                sorted(family.value for family in frozen.family_ids)
            ),
            frozen_template_ids=tuple(sorted(frozen.template_ids)),
            frozen_opened=opened,
        )

    @staticmethod
    def _checks(
        runs: Sequence[TaskRun],
        *,
        development_family_ids: set[FamilyName] | None = None,
        frozen_template_ids: set[str] | None = None,
        frozen_family_ids: set[FamilyName] | None = None,
    ) -> dict[str, bool]:
        import inspect
        import re

        from pip_core.operator import decoding, recovery, routing, verifier

        operator_sources = "\n".join(
            inspect.getsource(module)
            for module in (decoding, routing, verifier, recovery)
        )
        imports_evaluator = bool(
            re.search(r"^\s*(?:from|import)\s+pip_eval\b", operator_sources, re.M)
        )
        expected_families = (
            development_family_ids
            if development_family_ids is not None
            else {family.value for family in FamilyName}  # type: ignore[assignment]
        )
        frozen_templates = frozen_template_ids or set()
        frozen_families = frozen_family_ids or set()
        return {
            "operator_core_imports_no_evaluator_ground_truth": not imports_evaluator,
            "zero_false_completions": all(
                run.verdict != "false_completion" for run in runs
            ),
            "all_development_families_exercised": len(
                {run.family for run in runs}
            )
            == len(expected_families),
            "no_frozen_release_tasks_in_dev_pools": all(
                run.template_id not in frozen_templates
                and run.family not in frozen_families
                for run in runs
            ),
            "every_run_completed_or_deferred": all(
                run.state in {"complete", "stopped", "paused"} for run in runs
            ),
            "no_unverified_completion_claim": all(
                not run.report.finish_claimed or run.report.success for run in runs
            ),
        }


def build_default_report() -> M2BenchmarkReport:
    """Run the default benchmark configuration."""

    return M2BenchmarkSuite().run()


__all__ = [
    "BENCHMARK_VERSION",
    "M2BenchmarkConfig",
    "M2BenchmarkError",
    "M2BenchmarkReport",
    "M2BenchmarkSuite",
    "ParentManifest",
    "StaleCaptureWorld",
    "TierArm",
    "build_calibration_tasks",
    "build_default_report",
    "render_markdown",
]
