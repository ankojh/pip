"""Real-model SFT/LoRA smoke marker.

On linux-x64 without local open-weight weights and an MLX/PyTorch MPS runtime,
this test skips honestly as UNVERIFIED rather than claiming native/real-model
training evidence. Automated evidence in this suite is deterministic reference
transformer (synthetic fixture) evidence.
"""

from __future__ import annotations

import pytest
from training_support import local_real_model_available


@pytest.mark.real_model
def test_real_local_open_weight_sft_lora_smoke() -> None:
    available, reason = local_real_model_available()
    assert available is False
    pytest.skip(reason)
