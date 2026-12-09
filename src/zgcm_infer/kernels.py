"""MXFP4 W4A8 kernel integration for SM90 GPUs with lossless row-fused E8M0 scales."""

from __future__ import annotations

import logging
import os

LOGGER = logging.getLogger("zgcm_infer")

MAX_FUSED_E8M0_ROW_SPAN = 11
VALID_SCALE_MODES = frozenset({"row", "group"})


def should_fuse_e8m0_scales(
    exponents,
    scale_mode: str = "row",
    max_row_span: int = MAX_FUSED_E8M0_ROW_SPAN,
) -> bool:
    """Decide whether per-row E8M0 scale fusion is numerically lossless.

    When every output row's E8M0 exponent span (max - min) is within
    ``max_row_span`` (default 11 for FP8 E4M3 WGMMA), group exponents can be
    fused with a per-channel E8M0 scale without precision loss. Otherwise the
    kernel automatically falls back to independent BF16 group-32 scales.
    """
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(
            f"Unknown W4A8 scale mode {scale_mode!r}; expected one of {sorted(VALID_SCALE_MODES)}"
        )
    if scale_mode == "group":
        return False

    min_exp = int(exponents.min())
    max_exp = int(exponents.max())
    if min_exp < 1 or max_exp > 254:
        raise ValueError(
            f"E8M0 exponents out of finite range [1, 254]: min={min_exp}, max={max_exp}"
        )

    row_span = int((exponents.amax(-1) - exponents.amin(-1)).max())
    return row_span <= max_row_span


def resolve_scale_mode(default: str = "row") -> str:
    mode = (
        os.environ.get("ZGCM_INFER_W4A8_SCALE_MODE")
        or os.environ.get("ZGCM_W4A8_SCALE_MODE")
        or default
    ).strip().lower()
    if mode not in VALID_SCALE_MODES:
        raise ValueError(
            f"Unknown W4A8 scale mode {mode!r}; expected one of {sorted(VALID_SCALE_MODES)}"
        )
    return mode


def build_sm90_mxfp4_fp8_kernel(config, scale_mode: str | None = None):
    """Build a Dynamo/CUDA-Graph-safe SM90 MXFP4-weight x FP8-activation kernel."""
    import torch
    from humming import dtypes, ops as humming_ops
    from humming.config import InputQuantizationMode
    from humming.schema import HummingInputSchema, HummingWeightSchema
    from humming.transform import prepare_layer_config, transform_humming_tensors
    from vllm.model_executor.kernels.linear.mxfp4.humming import (
        HummingMxFp4LinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.humming import (
        get_humming_linear_compute_config,
    )

    configured_scale_mode = (
        resolve_scale_mode() if scale_mode is None else scale_mode
    )

    class Sm90Mxfp4Fp8Kernel(HummingMxFp4LinearKernel):
        """Consume packed MXFP4 E2M1 nibbles with SM90 FP8 WGMMA and lossless row-fused E8M0."""

        def process_weights_after_loading(self, layer):
            capability = torch.cuda.get_device_capability(layer.weight.device)
            if capability != (9, 0):
                raise RuntimeError(
                    f"W4A8 FP8-WGMMA profile requires SM90 GPU, got SM{capability[0]}{capability[1]}. "
                    "Use ZGCM_INFER_MXFP4_MODE=auto or w4a16 on non-SM90 GPUs."
                )

            weights = layer.weight
            exponents = layer.weight_scale
            size_n = layer.output_size_per_partition
            size_k = layer.input_size_per_partition
            if (
                layer.params_dtype != torch.bfloat16
                or weights.dtype != torch.uint8
                or exponents.dtype != torch.uint8
                or weights.shape != (size_n, size_k // 2)
                or exponents.shape != (size_n, size_k // 32)
            ):
                raise ValueError(
                    "Expected BF16 layer params with packed uint8 MXFP4 weights "
                    f"(N, K/2)=({size_n}, {size_k // 2}) and uint8 E8M0 group-32 scales "
                    f"(N, K/32)=({size_n}, {size_k // 32})."
                )

            active_scale_mode = resolve_scale_mode(configured_scale_mode)
            min_exp = int(exponents.min())
            max_exp = int(exponents.max())
            if min_exp < 1 or max_exp > 254:
                raise ValueError(
                    f"E8M0 exponents outside finite range [1, 254]: min={min_exp}, max={max_exp}"
                )

            fuse = should_fuse_e8m0_scales(exponents, scale_mode=active_scale_mode)
            if fuse:
                scales = exponents.view(torch.float8_e8m0fnu)
            else:
                scales = (
                    exponents.to(torch.int16)
                    .bitwise_left_shift(7)
                    .view(torch.bfloat16)
                )

            tensors = {
                "weight": weights.contiguous().view(torch.int32),
                "weight_scale": scales,
            }
            bias = getattr(layer, "bias", None)
            if bias is not None:
                tensors["bias"] = bias

            layer.weight_schema = HummingWeightSchema(
                b_dtype=dtypes.float4e2m1,
                bs_dtype=dtypes.float8e8m0 if fuse else dtypes.bfloat16,
                weight_scale_group_size=32,
                weight_scale_type="group",
                weight_scale_2_type="channel" if fuse else None,
            )
            cfg = prepare_layer_config(
                shape_n=size_n,
                shape_k=size_k,
                weight_schema=layer.weight_schema,
                input_schema=HummingInputSchema(
                    a_dtype=dtypes.float8e4m3,
                    input_scale_dtype=dtypes.float32,
                    input_quant_mode=InputQuantizationMode.DynamicToken,
                ),
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                has_bias=bias is not None,
                torch_dtype=torch.bfloat16,
                device=weights.device,
            )
            if (
                cfg.a_dtype != dtypes.float8e4m3
                or cfg.b_dtype != dtypes.float4e2m1
                or cfg.use_fused_e8m0_scale != fuse
                or not cfg.input_quant_mode.should_quantize
            ):
                raise RuntimeError(f"Unexpected W4A8 execution configuration: {cfg}")

            tensors = transform_humming_tensors(cfg, tensors)
            for name, _ in list(layer.named_parameters(recurse=False)):
                delattr(layer, name)
            for name, value in tensors.items():
                setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
            if "bias" in tensors:
                layer.register_buffer("zero_bias", torch.zeros_like(tensors["bias"]))

            self.layer_config = cfg
            self.layer_config_str = cfg.to_str()
            self.compute_config = get_humming_linear_compute_config()
            self.locks = torch.zeros(1024, dtype=torch.int32, device=weights.device)
            self._quant_mode = cfg.input_quant_mode.value
            self._quant_dtype = str(cfg.a_dtype)
            self._group_scale_dtype = str(cfg.as_dtype)

            reported = getattr(build_sm90_mxfp4_fp8_kernel, "_reported", set())
            if fuse not in reported:
                logging.getLogger("vllm").info(
                    "ZGCM_INFER_W4A8_ACTIVE a=%s b=%s group=%s fused_e8m0=%s mma=%s",
                    cfg.a_dtype,
                    cfg.b_dtype,
                    cfg.weight_scale_group_size,
                    cfg.use_fused_e8m0_scale,
                    cfg.mma_type,
                )
                build_sm90_mxfp4_fp8_kernel._reported = reported | {fuse}

        def apply_weights(self, layer, x, bias=None):
            # Call Humming's Dynamo/CUDA-Graph-safe custom ops directly, avoiding
            # DeviceInfo allocation inside helper wrappers during graph capture.
            flat = x.reshape(-1, x.size(-1))
            q_in, _, token_scales = humming_ops.process_input(
                inputs=flat,
                quant_mode=self._quant_mode,
                quant_dtype=self._quant_dtype,
                quant_group_size=None,
                group_scale_dtype=self._group_scale_dtype,
                use_m_major_input_scale=False,
                use_pdl=False,
            )
            out = humming_ops.humming_gemm(
                layer_config=self.layer_config_str,
                compute_config=self.compute_config,
                inputs=q_in,
                weight=layer.weight,
                input_scale=token_scales,
                weight_scale=getattr(layer, "weight_scale", None),
                weight_scale_2=getattr(layer, "weight_scale_2", None),
                bias=getattr(layer, "zero_bias" if bias is None else "bias", None),
                locks=self.locks,
            )
            return out.view(*x.shape[:-1], out.size(-1))

    return Sm90Mxfp4Fp8Kernel(config)
