"""Hardware backend abstractions (CUDA SM90 Hopper and generic CUDA fallback)."""

from zgcm_infer.backends.base import HardwareBackend, detect_backend

__all__ = ["HardwareBackend", "detect_backend"]
