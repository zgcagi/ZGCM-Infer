"""Non-SM90 CUDA fallback kernel selector (Humming W4A16 -> Marlin W4A16 -> upstream)."""

from __future__ import annotations

import logging


def select_w4a16_fallback(
    config,
    *,
    humming_cls,
    marlin_cls,
    orig_init_mxfp4,
    activation_quant_key,
    capability,
    logger: logging.Logger,
):
    """Select the best available W4A16 MXFP4 kernel on non-SM90 GPUs."""
    if humming_cls is not None:
        ok, _ = humming_cls.is_supported()
        if ok:
            logger.info(
                "ZGCM_INFER: auto selected HummingMxFp4LinearKernel (GPU capability=%s).",
                capability,
            )
            return humming_cls(config)

    ok, _ = marlin_cls.is_supported()
    if ok:
        logger.info(
            "ZGCM_INFER: auto selected MarlinMxFp4LinearKernel (GPU capability=%s).",
            capability,
        )
        return marlin_cls(config)

    return orig_init_mxfp4(activation_quant_key)
