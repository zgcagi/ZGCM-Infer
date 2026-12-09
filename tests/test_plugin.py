"""Pure-CPU unit tests for zgcm_infer plugin routing, E8M0 fusion rules, and Dynamo patch."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

from zgcm_infer.kernels import should_fuse_e8m0_scales
from zgcm_infer.plugin import patch_humming_device_info_for_dynamo, register


class _FakeScalar:
    def __init__(self, value: int):
        self._value = value

    def __int__(self) -> int:
        return int(self._value)


class _FakeVector:
    def __init__(self, values: list[int]):
        self._values = values

    def __sub__(self, other: _FakeVector) -> _FakeVector:
        return _FakeVector([a - b for a, b in zip(self._values, other._values)])

    def max(self) -> _FakeScalar:
        return _FakeScalar(max(self._values))


class _FakeMatrix:
    """Minimal tensor duck-type supporting min(), max(), amax(-1), amin(-1)."""

    def __init__(self, rows: list[list[int]]):
        self._rows = rows

    def min(self) -> _FakeScalar:
        return _FakeScalar(min(v for row in self._rows for v in row))

    def max(self) -> _FakeScalar:
        return _FakeScalar(max(v for row in self._rows for v in row))

    def amax(self, dim: int = -1) -> _FakeVector:
        assert dim == -1
        return _FakeVector([max(row) for row in self._rows])

    def amin(self, dim: int = -1) -> _FakeVector:
        assert dim == -1
        return _FakeVector([min(row) for row in self._rows])


class TestE8M0FusionDecision(unittest.TestCase):
    def test_row_mode_fuses_within_span_11(self):
        exp = _FakeMatrix([[120, 125, 131], [118, 129, 121]])
        self.assertTrue(should_fuse_e8m0_scales(exp, scale_mode="row"))

    def test_row_mode_falls_back_above_span_11(self):
        exp = _FakeMatrix([[120, 132], [120, 125]])
        self.assertFalse(should_fuse_e8m0_scales(exp, scale_mode="row"))

    def test_group_mode_never_fuses(self):
        exp = _FakeMatrix([[120, 120], [121, 121]])
        self.assertFalse(should_fuse_e8m0_scales(exp, scale_mode="group"))

    def test_rejects_out_of_range_exponents(self):
        with self.assertRaises(ValueError):
            should_fuse_e8m0_scales(_FakeMatrix([[0, 120]]), scale_mode="row")
        with self.assertRaises(ValueError):
            should_fuse_e8m0_scales(_FakeMatrix([[120, 255]]), scale_mode="row")

    def test_rejects_invalid_scale_mode(self):
        with self.assertRaises(ValueError):
            should_fuse_e8m0_scales(_FakeMatrix([[120, 121]]), scale_mode="bogus")


def _install_mock_vllm_and_humming():
    """Create minimal stub modules for vllm and humming in sys.modules."""
    created: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        created[name] = mod
        return mod

    for name in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.kernels",
        "vllm.model_executor.kernels.linear",
        "vllm.model_executor.kernels.linear.mxfp4",
        "vllm.model_executor.kernels.linear.mxfp4.base",
        "vllm.model_executor.kernels.linear.mxfp4.marlin",
        "vllm.model_executor.kernels.linear.mxfp4.humming",
        "vllm.model_executor.kernels.linear.mixed_precision",
        "vllm.model_executor.kernels.linear.mixed_precision.humming",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.compressed_tensors",
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes",
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_mxfp4",
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16",
        "humming",
        "humming.device",
    ):
        _pkg(name)

    class MxFp4LinearLayerConfig:
        def __init__(self, activation_quant_key=None):
            self.activation_quant_key = activation_quant_key

    class MarlinMxFp4LinearKernel:
        def __init__(self, config):
            self.config = config
            self.kind = "marlin_w4a16"

        @classmethod
        def is_supported(cls):
            return True, None

    class HummingMxFp4LinearKernel:
        def __init__(self, config):
            self.config = config
            self.kind = "humming_w4a16"

        @classmethod
        def is_supported(cls):
            return True, None

    class HummingLinearKernel:
        kind = "humming_w8"

        @classmethod
        def can_implement(cls, mp_config):
            return True, None

    class DefaultW8Kernel:
        kind = "marlin_w8"

    class DeviceInfo:
        __slots__ = ("_value", "_index")

        def _get_value(self):
            return self._value

        def __getattr__(self, name: str):
            # Reproduces humming-kernels 0.1.x recursion when __dict__ is probed
            # on an uninitialized slot object.
            return getattr(self._get_value(), name)

    created["vllm.model_executor.kernels.linear.mxfp4.base"].MxFp4LinearLayerConfig = (
        MxFp4LinearLayerConfig
    )
    created["vllm.model_executor.kernels.linear.mxfp4.marlin"].MarlinMxFp4LinearKernel = (
        MarlinMxFp4LinearKernel
    )
    created["vllm.model_executor.kernels.linear.mxfp4.humming"].HummingMxFp4LinearKernel = (
        HummingMxFp4LinearKernel
    )
    created[
        "vllm.model_executor.kernels.linear.mixed_precision.humming"
    ].HummingLinearKernel = HummingLinearKernel

    mxfp4_scheme = created[
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_mxfp4"
    ]
    mxfp4_scheme.init_mxfp4_linear_kernel = lambda activation_quant_key=None: (
        "upstream_default",
        activation_quant_key,
    )

    wna16_scheme = created[
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16"
    ]
    wna16_scheme.choose_mp_linear_kernel = lambda mp_config, *a, **kw: DefaultW8Kernel

    schemes_pkg = created[
        "vllm.model_executor.layers.quantization.compressed_tensors.schemes"
    ]
    schemes_pkg.compressed_tensors_w4a4_mxfp4 = mxfp4_scheme
    schemes_pkg.compressed_tensors_wNa16 = wna16_scheme

    created["humming.device"].DeviceInfo = DeviceInfo
    created["humming"].device = created["humming.device"]

    return created, mxfp4_scheme, wna16_scheme, HummingLinearKernel, DefaultW8Kernel, DeviceInfo


class TestPluginRegistration(unittest.TestCase):
    def _clean_env(self, overrides: dict[str, str]):
        keys = (
            "ZGCM_INFER_DISABLE",
            "ZGCM_INFER_MXFP4_MODE",
            "ZGCM_MXFP4_MODE",
            "ZGCM_INFER_W8_BACKEND",
            "ZGCM_W8_BACKEND",
            "ZGCM_INFER_W4A8_SCALE_MODE",
            "ZGCM_W4A8_SCALE_MODE",
        )
        env = {k: v for k, v in os.environ.items() if k not in keys}
        env.update(overrides)
        return env

    def test_auto_selects_w4a8_on_sm90_and_w8_humming(self):
        mods, mxfp4_scheme, wna16_scheme, HummingLinearKernel, DefaultW8Kernel, _ = (
            _install_mock_vllm_and_humming()
        )
        sentinel = object()
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(os.environ, self._clean_env({}), clear=True),
            mock.patch("zgcm_infer.plugin._detect_cuda_capability", return_value=(9, 0)),
            mock.patch(
                "zgcm_infer.plugin.build_sm90_mxfp4_fp8_kernel", return_value=sentinel
            ) as mock_build,
        ):
            register()
            self.assertIs(mxfp4_scheme.init_mxfp4_linear_kernel(None), sentinel)
            mock_build.assert_called_once()
            # Explicit activation_quant_key preserves upstream dispatch
            self.assertEqual(
                mxfp4_scheme.init_mxfp4_linear_kernel("fp4_static"),
                ("upstream_default", "fp4_static"),
            )
            # 8-bit routes to Humming; 4-bit stays on upstream default
            mp8 = types.SimpleNamespace(weight_type=types.SimpleNamespace(size_bits=8))
            mp4 = types.SimpleNamespace(weight_type=types.SimpleNamespace(size_bits=4))
            self.assertIs(wna16_scheme.choose_mp_linear_kernel(mp8), HummingLinearKernel)
            self.assertIs(wna16_scheme.choose_mp_linear_kernel(mp4), DefaultW8Kernel)

    def test_auto_falls_back_gracefully_on_non_sm90(self):
        mods, mxfp4_scheme, _, _, _, _ = _install_mock_vllm_and_humming()
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(os.environ, self._clean_env({}), clear=True),
            mock.patch("zgcm_infer.plugin._detect_cuda_capability", return_value=(8, 9)),
        ):
            register()
            kernel = mxfp4_scheme.init_mxfp4_linear_kernel(None)
            self.assertEqual(kernel.kind, "humming_w4a16")

    def test_forced_w4a8_rejects_non_sm90(self):
        mods, mxfp4_scheme, _, _, _, _ = _install_mock_vllm_and_humming()
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(
                os.environ,
                self._clean_env({"ZGCM_INFER_MXFP4_MODE": "w4a8"}),
                clear=True,
            ),
            mock.patch("zgcm_infer.plugin._detect_cuda_capability", return_value=(8, 9)),
        ):
            register()
            with self.assertRaises(RuntimeError):
                mxfp4_scheme.init_mxfp4_linear_kernel(None)

    def test_legacy_env_vars_and_disable_flag(self):
        mods, mxfp4_scheme, wna16_scheme, _, DefaultW8Kernel, _ = (
            _install_mock_vllm_and_humming()
        )
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(
                os.environ,
                self._clean_env({"ZGCM_MXFP4_MODE": "w4a16", "ZGCM_W8_BACKEND": "marlin"}),
                clear=True,
            ),
        ):
            register()
            self.assertEqual(mxfp4_scheme.init_mxfp4_linear_kernel(None).kind, "marlin_w4a16")
            mp8 = types.SimpleNamespace(weight_type=types.SimpleNamespace(size_bits=8))
            self.assertIs(wna16_scheme.choose_mp_linear_kernel(mp8), DefaultW8Kernel)

        mods2, mxfp4_scheme2, _, _, _, _ = _install_mock_vllm_and_humming()
        with (
            mock.patch.dict(sys.modules, mods2),
            mock.patch.dict(
                os.environ,
                self._clean_env({"ZGCM_INFER_DISABLE": "1"}),
                clear=True,
            ),
        ):
            register()
            self.assertEqual(
                mxfp4_scheme2.init_mxfp4_linear_kernel(None),
                ("upstream_default", None),
            )

    def test_dynamo_device_info_patch_prevents_recursion_and_is_idempotent(self):
        mods, _, _, _, _, DeviceInfo = _install_mock_vllm_and_humming()
        with mock.patch.dict(sys.modules, mods):
            uninitialized = object.__new__(DeviceInfo)
            with self.assertRaises(RecursionError):
                hasattr(uninitialized, "__dict__")

            self.assertTrue(patch_humming_device_info_for_dynamo())
            first_fn = DeviceInfo.__getattr__
            self.assertTrue(patch_humming_device_info_for_dynamo())
            self.assertIs(DeviceInfo.__getattr__, first_fn)

            self.assertFalse(hasattr(uninitialized, "__dict__"))
            self.assertFalse(hasattr(uninitialized, "_value"))
            self.assertFalse(hasattr(uninitialized, "_index"))


if __name__ == "__main__":
    unittest.main()
