"""vLLM general plugin entry point for ZGCM-Infer.

Automatically discovered by vLLM via the ``vllm.general_plugins`` entry point
after installing ``zgcm-infer`` (zero ``--worker-cls`` or vLLM source patches needed).

Environment variables:
  - ``ZGCM_INFER_DISABLE`` (default ``0``):
      Set to ``1`` to bypass this plugin without uninstalling.
  - ``ZGCM_INFER_MODEL_PROFILE`` (default ``auto``):
      Select model profile (currently ``qwen38_27b`` / ``zgcm15``).
  - ``ZGCM_INFER_MXFP4_MODE`` (fallback ``ZGCM_MXFP4_MODE``, default ``auto``):
      * ``auto``          -> SM90 uses per-token W4A8; other GPUs fall back to W4A16.
      * ``w4a8``          -> Force SM90 MXFP4 x FP8 per-token WGMMA kernel.
      * ``w4a16`` / ``marlin_w4a16`` / ``humming_w4a16`` -> W4A16 MXFP4 kernels.
  - ``ZGCM_INFER_W8_BACKEND`` (fallback ``ZGCM_W8_BACKEND``, default ``auto``):
      * ``auto`` / ``humming`` / ``marlin``.
  - ``ZGCM_INFER_W4A8_SCALE_MODE`` (fallback ``ZGCM_W4A8_SCALE_MODE``, default ``row``):
      * ``row`` / ``group``.
"""

from __future__ import annotations

import logging
import os

from zgcm_infer.backends.base import detect_cuda_capability
from zgcm_infer.backends.cuda_fallback import select_w4a16_fallback
from zgcm_infer.kernels import build_sm90_mxfp4_fp8_kernel, resolve_scale_mode
from zgcm_infer.models.registry import get_profile, resolve_profile_name

VALID_MXFP4_MODES = frozenset({"auto", "w4a8", "w4a16", "marlin_w4a16", "humming_w4a16"})
VALID_W8_BACKENDS = frozenset({"auto", "humming", "marlin"})
_AOT_PARENTS = frozenset({"zgcm-infer-aot-v1", "zgcm-infer-aot-v2", "zgcm-infer-aot-v3", "zgcm-infer-aot-v4", "zgcm-infer-aot-community-v1"})


def isolate_compile_cache(mode: str, w8_backend: str, scale_mode: str) -> str:
    """vLLM 0.31's AOT key does not encode the Python plugin's selected graph."""
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    if mode not in VALID_MXFP4_MODES:
        raise ValueError(f"Unknown ZGCM_INFER_MXFP4_MODE={mode!r}")

    try:
        humming_version = version("humming-kernels")
    except PackageNotFoundError:
        humming_version = "none"
    base = Path(
        os.environ.get("VLLM_CACHE_ROOT")
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vllm"
    )
    if base.parent.name in _AOT_PARENTS:
        base = base.parent.parent
    profile_name = resolve_profile_name()
    parts = [mode, w8_backend, scale_mode, f"h{humming_version}"]
    if profile_name != "qwen38_27b":
        parts.append(f"p-{profile_name}")
    dest = base / "zgcm-infer-aot-community-v1" / "-".join(parts)
    os.environ["VLLM_CACHE_ROOT"] = str(dest)
    return str(dest)


def _get_env(primary: str, legacy: str, default: str) -> str:
    value = os.environ.get(primary)
    if value is None or value.strip() == "":
        value = os.environ.get(legacy)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower()


def _detect_cuda_capability() -> tuple[int, int] | None:
    return detect_cuda_capability()


def patch_humming_device_info_for_dynamo() -> bool:
    """Prevent infinite recursion in humming.device.DeviceInfo.__getattr__ under TorchDynamo."""
    try:
        from humming import device as hdev
    except Exception:
        return False

    device_info_cls = getattr(hdev, "DeviceInfo", None)
    orig_getattr = getattr(device_info_cls, "__getattr__", None)
    if device_info_cls is None or orig_getattr is None:
        return False
    if getattr(orig_getattr, "_zgcm_infer_dynamo_patched", False):
        return True

    def _safe_getattr(self, name: str):
        if name in ("_value", "_index", "__dict__"):
            raise AttributeError(name)
        return orig_getattr(self, name)

    _safe_getattr._zgcm_infer_dynamo_patched = True
    device_info_cls.__getattr__ = _safe_getattr
    return True


def register() -> None:
    """Register ZGCM-Infer MXFP4 and mixed-precision W8A16 kernels in vLLM."""
    if os.environ.get("ZGCM_INFER_DISABLE", "0").strip().lower() in {"1", "true", "yes"}:
        logging.getLogger("vllm").info("ZGCM_INFER_DISABLED via ZGCM_INFER_DISABLE=1")
        return

    mode = _get_env("ZGCM_INFER_MXFP4_MODE", "ZGCM_MXFP4_MODE", "auto")
    w8_backend = _get_env("ZGCM_INFER_W8_BACKEND", "ZGCM_W8_BACKEND", "auto")
    scale_mode = resolve_scale_mode("row")
    profile = get_profile()

    if mode not in VALID_MXFP4_MODES:
        raise ValueError(
            f"Unknown ZGCM_INFER_MXFP4_MODE={mode!r}; expected one of {sorted(VALID_MXFP4_MODES)}"
        )
    if w8_backend not in VALID_W8_BACKENDS:
        raise ValueError(
            f"Unknown ZGCM_INFER_W8_BACKEND={w8_backend!r}; expected one of {sorted(VALID_W8_BACKENDS)}"
        )

    isolate_compile_cache(mode, w8_backend, scale_mode)

    from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp4.marlin import MarlinMxFp4LinearKernel
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w4a4_mxfp4 as mxfp4_scheme,
        compressed_tensors_wNa16 as wna16_scheme,
    )

    try:
        from vllm.model_executor.kernels.linear.mxfp4.humming import HummingMxFp4LinearKernel
    except Exception:
        HummingMxFp4LinearKernel = None

    orig_init_mxfp4 = mxfp4_scheme.init_mxfp4_linear_kernel
    vllm_logger = logging.getLogger("vllm")

    def select_mxfp4(activation_quant_key=None):
        if activation_quant_key is not None:
            if mode == "auto":
                return orig_init_mxfp4(activation_quant_key)
            from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic

            if activation_quant_key != kMxfp4Dynamic:
                return orig_init_mxfp4(activation_quant_key)

        config = MxFp4LinearLayerConfig(activation_quant_key=None)
        if mode in {"w4a16", "marlin_w4a16"}:
            ok, reason = MarlinMxFp4LinearKernel.is_supported()
            if not ok:
                raise RuntimeError(reason)
            return MarlinMxFp4LinearKernel(config)

        if mode == "humming_w4a16":
            if HummingMxFp4LinearKernel is None:
                raise RuntimeError(
                    "humming_w4a16 requires humming-kernels and vLLM Humming MXFP4 support."
                )
            ok, reason = HummingMxFp4LinearKernel.is_supported()
            if not ok:
                raise RuntimeError(reason)
            return HummingMxFp4LinearKernel(config)

        if mode == "w4a8":
            cap = _detect_cuda_capability()
            if cap is not None and cap != (9, 0):
                raise RuntimeError(
                    f"ZGCM_INFER_MXFP4_MODE=w4a8 requires SM90 GPU, got SM{cap[0]}{cap[1]}. "
                    "Use ZGCM_INFER_MXFP4_MODE=auto or w4a16 on non-SM90 GPUs."
                )
            return build_sm90_mxfp4_fp8_kernel(config, scale_mode=scale_mode)

        cap = _detect_cuda_capability()
        if cap == (9, 0):
            try:
                return build_sm90_mxfp4_fp8_kernel(config, scale_mode=scale_mode)
            except ImportError as exc:
                vllm_logger.warning(
                    "ZGCM_INFER: SM90 detected but W4A8 dependencies unavailable (%s); "
                    "falling back to W4A16.",
                    exc,
                )

        return select_w4a16_fallback(
            config,
            humming_cls=HummingMxFp4LinearKernel,
            marlin_cls=MarlinMxFp4LinearKernel,
            orig_init_mxfp4=orig_init_mxfp4,
            activation_quant_key=activation_quant_key,
            capability=cap,
            logger=vllm_logger,
        )

    mxfp4_scheme.init_mxfp4_linear_kernel = select_mxfp4

    active_w8_backend = "marlin"
    if w8_backend in {"auto", "humming"}:
        try:
            from vllm.model_executor.kernels.linear.mixed_precision.humming import HummingLinearKernel
        except Exception as exc:
            if w8_backend == "humming":
                raise RuntimeError(
                    "ZGCM_INFER_W8_BACKEND=humming requested, but HummingLinearKernel is unavailable."
                ) from exc
            HummingLinearKernel = None

        if HummingLinearKernel is not None:
            orig_choose = wna16_scheme.choose_mp_linear_kernel

            def choose_w8_humming(mp_config, *args, **kwargs):
                ok, _ = HummingLinearKernel.can_implement(mp_config)
                if ok and mp_config.weight_type.size_bits == 8:
                    return HummingLinearKernel
                return orig_choose(mp_config, *args, **kwargs)

            wna16_scheme.choose_mp_linear_kernel = choose_w8_humming
            active_w8_backend = "humming"

    patched_dynamo = patch_humming_device_info_for_dynamo()
    vllm_logger.info(
        "ZGCM_INFER_ACTIVE profile=%s mxfp4_mode=%s w8_backend=%s scale_mode=%s dynamo_patch=%s",
        profile.name,
        mode,
        active_w8_backend,
        scale_mode,
        patched_dynamo,
    )
