"""CPU tests for device detection and model profiles."""

from __future__ import annotations

from unittest import mock

import pytest

from zgcm_infer.backends.base import detect_backend
from zgcm_infer.models.base import ModelProfile
from zgcm_infer.models.registry import get_profile, list_profiles, register_profile, resolve_profile_name


def test_hardware_backend_detection():
    sm90 = detect_backend((9, 0))
    assert sm90.name == "cuda_sm90"
    assert sm90.supports_sm90_w4a8 is True

    sm89 = detect_backend((8, 9))
    assert sm89.name == "cuda_generic"
    assert sm89.supports_sm90_w4a8 is False

    with mock.patch("zgcm_infer.backends.base.detect_cuda_capability", return_value=None):
        cpu = detect_backend()
        assert cpu.name == "cpu"
        assert cpu.capability is None


def test_model_profile_registry_and_aliases(monkeypatch):
    profiles = list_profiles()
    assert "qwen38_27b" in profiles

    for alias in ("auto", "qwen38_27b", "zgcm15", "zgcm-1.5", "qwen3.8-27b", "qwen3_5_27b"):
        prof = get_profile(alias)
        assert prof.name == "qwen38_27b"
        assert prof.num_layers == 64
        assert prof.hidden_size == 5120

    monkeypatch.setenv("ZGCM_INFER_MODEL_PROFILE", "zgcm-1.5")
    assert resolve_profile_name() == "qwen38_27b"

    with pytest.raises(ValueError):
        get_profile("nonexistent_model_xyz")


def test_custom_model_profile_registration():
    custom = ModelProfile(
        name="test_future_125b",
        family="qwen3_8",
        num_layers=80,
        hidden_size=8192,
        aliases=("future125b",),
    )
    register_profile(custom)
    assert get_profile("future125b").num_layers == 80
