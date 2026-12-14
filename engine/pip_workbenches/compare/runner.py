"""Compare execution delegated entirely to the M0·4 ExperimentRunner (M5·4).

No trial pairing, adapter execution, clustered statistics, bootstrap resampling
or result hashing is duplicated here: :class:`CompareRunner` validates retained
data, calls :class:`pip_eval.experiments.runner.ExperimentRunner`, and wraps
the immutable :class:`~pip_eval.experiments.models.ExperimentResult` together
with the predeclared :class:`CompareSpec` and comparison limits.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_eval.experiments.adapters import AdapterFactory
from pip_eval.experiments.io import export_experiment_manifest
from pip_eval.experiments.models import ExperimentResult
from pip_eval.experiments.runner import ExperimentRunner
from pip_workbenches.compare.retention import (
    HEX_SHA256_PATTERN,
    MissingRetainedDataError,
    RetainedDataCatalog,
)
from pip_workbenches.compare.spec import CompareSpec

COMPARE_RUN_VERSION: Final = "1.0"


class CompareRerunIntegrityError(RuntimeError):
    """A rerun changed the original baseline/input hashes or declaration."""

    code: str = "compare_rerun_integrity_error"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description."""

        return {"error_code": self.code, "message": str(self), **self.details}


class CompareRunResult(StrictModel):
    """Immutable wrapper around one M0·4 result plus its Compare selection."""

    run_version: Literal["1.0"] = COMPARE_RUN_VERSION
    compare_spec: CompareSpec
    result: ExperimentResult
    retained_input_hashes: dict[str, str] = Field(default_factory=dict)
    limits: tuple[str, ...] = Field(min_length=1, max_length=64)
    manifest_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="after")
    def _run_matches_spec_and_retained_data(self) -> Self:
        if self.run_version != COMPARE_RUN_VERSION:
            raise ValueError("unsupported compare run_version")
        self.compare_spec.assert_intact()
        if not self.result.verify_result_hash():
            raise ValueError("CompareRunResult carries a tampered M0·4 result")
        if self.result.declaration_hash != self.compare_spec.experiment_spec.declaration_hash:
            raise ValueError(
                "M0·4 result declaration hash disagrees with the Compare experiment spec"
            )
        for frozen in self.compare_spec.frozen_inputs:
            if not frozen.required:
                continue
            actual = self.retained_input_hashes.get(frozen.input_id)
            if actual != frozen.sha256:
                raise ValueError(
                    f"retained input hash for {frozen.input_id!r} is missing or changed"
                )
        import hashlib

        from pip_core.store import canonical_json

        expected_manifest_hash = hashlib.sha256(
            canonical_json(export_experiment_manifest(self.result))
        ).hexdigest()
        if self.manifest_sha256 != expected_manifest_hash:
            raise ValueError("manifest_sha256 does not match the exported M0·4 manifest")
        if tuple(self.limits) != tuple(self.compare_spec.comparison_limits()):
            raise ValueError("CompareRunResult limits disagree with its CompareSpec")
        return self

    @property
    def compare_id(self) -> str:
        """Compare selection id."""

        return self.compare_spec.compare_id

    @property
    def experiment_id(self) -> str:
        """Underlying M0·4 experiment id."""

        return self.result.experiment_id

    @property
    def declaration_hash(self) -> str:
        """M0·4 predeclared declaration hash."""

        return self.result.declaration_hash

    @property
    def result_hash(self) -> str:
        """M0·4 deterministic result hash."""

        return self.result.result_hash

    @property
    def trial_ids(self) -> tuple[str, ...]:
        """Every immutable paired-trial id in deterministic trial order."""

        return tuple(trial.trial_id for trial in self.result.trials)

    def export_manifest(self) -> dict[str, object]:
        """Delegate to the M0·4 safe, redacted experiment manifest export."""

        self.result.assert_result_intact()
        return export_experiment_manifest(self.result)

    def assert_intact(self) -> None:
        """Re-verify the M0·4 result hash and manifest binding."""

        self.result.assert_result_intact()
        self.compare_spec.assert_intact()


class CompareRunner:
    """Executes a Compare selection by delegating everything to M0·4."""

    def __init__(self, *, experiment_runner: ExperimentRunner | None = None) -> None:
        self._experiment_runner = (
            experiment_runner
            if experiment_runner is not None
            else ExperimentRunner()
        )

    @property
    def experiment_runner(self) -> ExperimentRunner:
        """The M0·4 runner this Compare runner delegates to."""

        return self._experiment_runner

    def run(
        self,
        compare_spec: CompareSpec,
        *,
        retained_data: RetainedDataCatalog,
        adapters: Mapping[str, AdapterFactory] | None = None,
    ) -> CompareRunResult:
        """Verify retained data, run the paired M0·4 experiment and wrap it."""

        compare_spec.assert_intact()
        verified_hashes = retained_data.require(
            compare_spec.frozen_inputs, operation="compare run"
        )
        result = self._experiment_runner.run(
            compare_spec.experiment_spec, adapters=adapters
        )
        result.assert_result_intact()
        return build_compare_run_result(
            compare_spec=compare_spec,
            result=result,
            retained_input_hashes=verified_hashes,
        )

    def rerun(
        self,
        compare_spec: CompareSpec,
        *,
        retained_data: RetainedDataCatalog,
        original_result: CompareRunResult | ExperimentResult | None = None,
        adapters: Mapping[str, AdapterFactory] | None = None,
    ) -> CompareRunResult:
        """Rerun only when all original retained data and hashes are intact.

        Missing snapshots/frames/baseline hashes raise
        :class:`MissingRetainedDataError` before any trial starts. A rerun that
        changes the original declaration, baseline hash or frozen input hash
        fails closed with :class:`CompareRerunIntegrityError`.
        """

        compare_spec.assert_intact()
        verified_hashes = retained_data.require(
            compare_spec.frozen_inputs, operation="compare rerun"
        )
        if original_result is not None:
            if isinstance(original_result, CompareRunResult):
                original_spec = original_result.compare_spec
                if (
                    original_spec.baseline_hash != compare_spec.baseline_hash
                    or original_spec.experiment_spec.declaration_hash
                    != compare_spec.experiment_spec.declaration_hash
                ):
                    raise CompareRerunIntegrityError(
                        "rerun changed the original baseline/declaration hash",
                        details={
                            "original_baseline_hash": original_spec.baseline_hash,
                            "requested_baseline_hash": compare_spec.baseline_hash,
                            "original_declaration_hash": (
                                original_spec.experiment_spec.declaration_hash
                            ),
                            "requested_declaration_hash": (
                                compare_spec.experiment_spec.declaration_hash
                            ),
                        },
                    )
                original_inputs = {
                    item.input_id: item.sha256 for item in original_spec.frozen_inputs
                }
                requested_inputs = {
                    item.input_id: item.sha256 for item in compare_spec.frozen_inputs
                }
                if original_inputs != requested_inputs:
                    raise CompareRerunIntegrityError(
                        "rerun changed the original frozen input hashes",
                        details={
                            "original_inputs": original_inputs,
                            "requested_inputs": requested_inputs,
                        },
                    )
            elif (
                original_result.declaration_hash
                != compare_spec.experiment_spec.declaration_hash
            ):
                raise CompareRerunIntegrityError(
                    "rerun changed the original experiment declaration hash",
                    details={
                        "original_declaration_hash": original_result.declaration_hash,
                        "requested_declaration_hash": (
                            compare_spec.experiment_spec.declaration_hash
                        ),
                    },
                )
        result = self._experiment_runner.run(
            compare_spec.experiment_spec, adapters=adapters
        )
        result.assert_result_intact()
        return build_compare_run_result(
            compare_spec=compare_spec,
            result=result,
            retained_input_hashes=verified_hashes,
        )


def build_compare_run_result(
    *,
    compare_spec: CompareSpec,
    result: ExperimentResult,
    retained_input_hashes: dict[str, str],
) -> CompareRunResult:
    """Bind a completed M0·4 result to its Compare spec and manifest hash."""

    import hashlib

    from pip_core.store import canonical_json

    result.assert_result_intact()
    compare_spec.assert_intact()
    manifest = export_experiment_manifest(result)
    manifest_sha256 = hashlib.sha256(canonical_json(manifest)).hexdigest()
    return CompareRunResult(
        compare_spec=compare_spec,
        result=result,
        retained_input_hashes=dict(retained_input_hashes),
        limits=compare_spec.comparison_limits(),
        manifest_sha256=manifest_sha256,
    )


__all__ = [
    "COMPARE_RUN_VERSION",
    "CompareRerunIntegrityError",
    "CompareRunResult",
    "CompareRunner",
    "MissingRetainedDataError",
    "build_compare_run_result",
]
