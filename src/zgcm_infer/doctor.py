"""Environment self-check and deployment recommender for ZGCM-Infer.

Run after installation to verify dependencies, vLLM plugin discovery, GPU
architecture, and receive the recommended serving recipe command:

    python -m zgcm_infer.doctor
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, entry_points, version
import json
import os
import re
import sys
from typing import Any

from zgcm_infer import __version__
from zgcm_infer.backends.base import detect_backend
from zgcm_infer.models.registry import list_profiles, resolve_profile_name


def _parse_version_tuple(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return ()
    parts = [int(p) for p in re.findall(r"\d+", raw)[:4]]
    return tuple(parts)


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _check_plugin_registered() -> bool:
    try:
        eps = entry_points(group="vllm.general_plugins")
    except TypeError:
        eps = entry_points().get("vllm.general_plugins", [])
    return any(ep.name == "zgcm_infer" for ep in eps)


def _detect_gpus() -> list[dict[str, Any]]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        gpus = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "capability": [props.major, props.minor],
                    "vram_gib": round(props.total_memory / (1024**3), 1),
                }
            )
        return gpus
    except Exception:
        return []


def recommend_qwen38_27b(gpus: list[dict[str, Any]]) -> dict[str, str]:
    """Return recommended mode and turnkey recipe for Qwen3.8-27B based on detected GPUs."""
    if not gpus:
        return {
            "mode": "none",
            "recipe": "N/A (no CUDA GPU detected)",
            "note": "Install on a CUDA GPU host (24 GB+ VRAM) to serve Qwen3.8-27B MXFP4.",
        }

    count = len(gpus)
    min_vram = min(g["vram_gib"] for g in gpus)
    cap = tuple(gpus[0]["capability"])
    is_hopper = cap == (9, 0)

    if min_vram >= 70.0:
        mode = "w4a8" if is_hopper else "auto (W4A16)"
        return {
            "mode": mode,
            "recipe": "bash recipes/qwen38-27b/serve_1x80g.sh <MODEL_PATH>",
            "note": "Full 256K multimodal serving on one 80 GB GPU"
            + (" (SM90 W4A8)." if is_hopper else " (auto W4A16 fallback on non-SM90)."),
        }

    if min_vram >= 30.0:
        if count >= 2:
            return {
                "mode": "auto (W4A16)",
                "recipe": "bash recipes/qwen38-27b/serve_2x32g.sh <MODEL_PATH>",
                "alt_recipe": "TOPOLOGY=tp2 bash recipes/qwen38-27b/serve_2x32g.sh <MODEL_PATH>",
                "note": "Zero-comm DP2 (64K multimodal, highest throughput); use TOPOLOGY=tp2 for full 256K in native BF16 KV.",
            }
        return {
            "mode": "auto (W4A16)",
            "recipe": "bash recipes/qwen38-27b/serve_1x32g.sh <MODEL_PATH>",
            "note": "Single 32 GB GPU (128K BF16 KV default; use PRESET=64k for additional headroom or try PRESET=256k with FP8 KV).",
        }

    if min_vram >= 22.0:
        if count >= 4:
            return {
                "mode": "auto (W4A16)",
                "recipe": "bash recipes/qwen38-27b/serve_4x24g.sh <MODEL_PATH>",
                "alt_recipe": "TOPOLOGY=dp4 bash recipes/qwen38-27b/serve_4x24g.sh <MODEL_PATH>",
                "note": "TP2xDP2 (128K multimodal); use TOPOLOGY=dp4 for 4 zero-comm replicas (prepend NCCL_P2P_DISABLE=1 if PCIe P2P hangs).",
            }
        if count >= 2:
            return {
                "mode": "auto (W4A16)",
                "recipe": "bash recipes/qwen38-27b/serve_2x24g.sh <MODEL_PATH>",
                "alt_recipe": "TOPOLOGY=dp2 bash recipes/qwen38-27b/serve_2x24g.sh <MODEL_PATH>",
                "note": "TP2 unlocks full Multimodal Vision + 128K context on 2x24 GB; use TOPOLOGY=dp2 for zero-comm dual replicas.",
            }
        return {
            "mode": "auto (W4A16)",
            "recipe": "bash recipes/qwen38-27b/serve_1x24g.sh <MODEL_PATH>",
            "note": "Single 24 GB GPU (PRESET=32k default; PRESET=64k for 64K FP8 KV; PRESET=multimodal for 16K Vision; PRESET=low_vram for WSL2/desktop).",
        }

    return {
        "mode": "insufficient_vram",
        "recipe": "N/A",
        "note": f"Detected {min_vram} GiB VRAM; Qwen3.8-27B MXFP4 requires >= 24 GB VRAM (18.99 GB download).",
    }


def collect_report() -> dict[str, Any]:
    """Gather structured diagnostics about the current ZGCM-Infer runtime environment."""
    vllm_ver = _pkg_version("vllm")
    humming_ver = _pkg_version("humming-kernels")
    plugin_ok = _check_plugin_registered()
    gpus = _detect_gpus()
    cap = tuple(gpus[0]["capability"]) if gpus else None
    backend = detect_backend(cap)

    checks: list[dict[str, str]] = []
    if vllm_ver is None:
        checks.append({"status": "ERROR", "name": "vllm", "detail": "Not installed (requires vllm>=0.31.0)."})
    elif _parse_version_tuple(vllm_ver) < (0, 31):
        checks.append(
            {"status": "WARN", "name": "vllm", "detail": f"Found {vllm_ver}; recommended >= 0.31.0."}
        )
    else:
        checks.append({"status": "OK", "name": "vllm", "detail": vllm_ver})

    if humming_ver is None:
        checks.append(
            {
                "status": "WARN",
                "name": "humming-kernels",
                "detail": "Not installed (requires >=0.1.16 for W4A8).",
            }
        )
    elif _parse_version_tuple(humming_ver) < (0, 1, 16):
        checks.append(
            {
                "status": "WARN",
                "name": "humming-kernels",
                "detail": f"Found {humming_ver}; upgrade to >=0.1.16 for W4A8.",
            }
        )
    else:
        checks.append({"status": "OK", "name": "humming-kernels", "detail": humming_ver})

    checks.append(
        {
            "status": "OK" if plugin_ok else "ERROR",
            "name": "vllm.general_plugins",
            "detail": "zgcm_infer registered"
            if plugin_ok
            else "zgcm_infer entry point not found - run `pip install --no-deps -e .`",
        }
    )

    return {
        "zgcm_infer_version": __version__,
        "python_version": sys.version.split()[0],
        "active_profile": resolve_profile_name(),
        "registered_profiles": list_profiles(),
        "backend": {
            "name": backend.name,
            "capability": list(backend.capability) if backend.capability else None,
            "supports_sm90_w4a8": backend.supports_sm90_w4a8,
        },
        "gpus": gpus,
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(("ZGCM_INFER_", "ZGCM_", "VLLM_PLUGINS", "VLLM_CACHE_ROOT"))
        },
        "checks": checks,
        "recommendation": recommend_qwen38_27b(gpus),
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"ZGCM-Infer Doctor (zgcm-infer {report['zgcm_infer_version']}, Python {report['python_version']})",
        "-" * 72,
    ]
    for item in report["checks"]:
        lines.append(f"[{item['status']:5s}] {item['name']:22s} {item['detail']}")

    lines.append(
        f"[INFO ] {'model_profiles':22s} active={report['active_profile']} "
        f"(available: {', '.join(report['registered_profiles'])})"
    )

    gpus = report["gpus"]
    if gpus:
        summary = ", ".join(
            f"GPU{g['index']}: {g['name']} ({g['vram_gib']} GiB, SM{g['capability'][0]}{g['capability'][1]})"
            for g in gpus
        )
        lines.append(f"[OK   ] {'gpus':22s} {len(gpus)}x detected - {summary}")
    else:
        lines.append(f"[INFO ] {'gpus':22s} No CUDA GPU detected in this environment")

    backend = report["backend"]
    lines.append(
        f"[INFO ] {'backend':22s} {backend['name']} "
        f"(sm90_w4a8={backend['supports_sm90_w4a8']})"
    )

    rec = report["recommendation"]
    lines.append("-" * 72)
    lines.append(f"Recommended mode   : {rec['mode']}")
    lines.append(f"Recommended launch : {rec['recipe']}")
    if "alt_recipe" in rec:
        lines.append(f"Multi-GPU option   : {rec['alt_recipe']}")
    lines.append(f"Notes              : {rec['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print diagnostic report as JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any ERROR check fails",
    )
    args = parser.parse_args(argv)
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    has_error = any(c["status"] == "ERROR" for c in report["checks"])
    return 1 if (args.strict and has_error) else 0


if __name__ == "__main__":
    raise SystemExit(main())
