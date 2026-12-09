"""Model profile registry for multi-model extensibility (ZGCM-1.5/Qwen3.8-27B and future families)."""

from __future__ import annotations

import os

from zgcm_infer.models.base import ModelProfile

_REGISTRY: dict[str, ModelProfile] = {}
_ALIASES: dict[str, str] = {}
_DEFAULT_PROFILE = "qwen38_27b"


def register_profile(profile: ModelProfile) -> ModelProfile:
    """Register a model profile and all of its lowercase aliases."""
    key = profile.name.strip().lower()
    _REGISTRY[key] = profile
    _ALIASES[key] = key
    for alias in profile.aliases:
        _ALIASES[alias.strip().lower()] = key
    return profile


def _ensure_builtin_profiles() -> None:
    if _DEFAULT_PROFILE not in _REGISTRY:
        from zgcm_infer.models.qwen38_27b import QWEN38_27B_PROFILE

        register_profile(QWEN38_27B_PROFILE)


def list_profiles() -> list[str]:
    """Return sorted canonical names of registered model profiles."""
    _ensure_builtin_profiles()
    return sorted(_REGISTRY.keys())


def resolve_profile_name(requested: str | None = None) -> str:
    """Resolve active model profile name from explicit argument or ZGCM_INFER_MODEL_PROFILE."""
    _ensure_builtin_profiles()
    raw = requested if requested is not None else os.environ.get("ZGCM_INFER_MODEL_PROFILE", "auto")
    name = (raw or "auto").strip().lower()
    if name == "auto":
        return _DEFAULT_PROFILE
    canonical = _ALIASES.get(name)
    if canonical is None:
        raise ValueError(
            f"Unknown ZGCM_INFER_MODEL_PROFILE={raw!r}; expected 'auto' or one of {sorted(_REGISTRY.keys())}"
        )
    return canonical


def get_profile(requested: str | None = None) -> ModelProfile:
    """Return the active ModelProfile instance."""
    canonical = resolve_profile_name(requested)
    return _REGISTRY[canonical]
