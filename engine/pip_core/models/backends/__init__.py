"""Concrete model backends behind the pure prediction contract.

* :class:`~pip_core.models.backends.reference.ReferenceGroundingBackend` — a real,
  deterministic CPU pixel baseline used for contracts, probes, retina transforms,
  error paths and grounding benchmarks on hosts without Apple Silicon runtimes.
* :class:`~pip_core.models.backends.mlx_vlm.MLXVLMBackend` — local MLX-VLM.
* :class:`~pip_core.models.backends.torch_mps.PyTorchMPSBackend` — local PyTorch MPS.
* :class:`~pip_core.models.backends.openai_compatible.OpenAICompatibleRemoteAdapter`
  — strictly opt-in remote provider.
* :class:`~pip_core.models.backends.restricted.CapabilityRestrictedAdapter` —
  disables selected capabilities with explicit reasons.
"""

from __future__ import annotations

from pip_core.models.backends.environment import (
    PlatformProbe,
    WeightProbe,
    detect_platform,
    probe_weights,
)
from pip_core.models.backends.mlx_vlm import MLXVLMBackend, MLXVLMConfig
from pip_core.models.backends.openai_compatible import (
    OpenAICompatibleRemoteAdapter,
    RemoteProviderConfig,
)
from pip_core.models.backends.pixels import (
    AccentProfile,
    PixelRegion,
    find_accent_regions,
)
from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
    ReferenceBehaviour,
    ReferenceClaims,
    ReferenceGroundingBackend,
)
from pip_core.models.backends.restricted import CapabilityRestrictedAdapter
from pip_core.models.backends.torch_mps import PyTorchMPSBackend, PyTorchMPSConfig

__all__ = [
    "AccentProfile",
    "CapabilityRestrictedAdapter",
    "MLXVLMBackend",
    "MLXVLMConfig",
    "OpenAICompatibleRemoteAdapter",
    "PixelRegion",
    "PlatformProbe",
    "PyTorchMPSBackend",
    "PyTorchMPSConfig",
    "ReferenceBackendConfig",
    "ReferenceBehaviour",
    "ReferenceClaims",
    "ReferenceGroundingBackend",
    "RemoteProviderConfig",
    "WeightProbe",
    "detect_platform",
    "find_accent_regions",
    "probe_weights",
]
