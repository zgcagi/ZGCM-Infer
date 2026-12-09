"""ZGCM-Infer: modular vLLM plugin for MXFP4/W4A8 quantized serving."""

from zgcm_infer.models.registry import get_profile, list_profiles
from zgcm_infer.plugin import register

__version__ = "0.2.1"
__all__ = ["__version__", "get_profile", "list_profiles", "register"]
