"""Hardware backend protocol and runtime device detection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareBackend:
    """Describes the active accelerator backend and its kernel capabilities."""

    name: str
    capability: tuple[int, int] | None = None
    supports_sm90_w4a8: bool = False


def detect_cuda_capability() -> tuple[int, int] | None:
    """Return active CUDA compute capability (major, minor), or None if unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return tuple(torch.cuda.get_device_capability())
    except Exception:
        return None


def detect_backend(capability: tuple[int, int] | None = None) -> HardwareBackend:
    """Identify the active hardware backend."""
    cap = detect_cuda_capability() if capability is None else capability
    if cap == (9, 0):
        return HardwareBackend(
            name="cuda_sm90",
            capability=cap,
            supports_sm90_w4a8=True,
        )
    if cap is not None:
        return HardwareBackend(
            name="cuda_generic",
            capability=cap,
            supports_sm90_w4a8=False,
        )
    return HardwareBackend(name="cpu", capability=None)
