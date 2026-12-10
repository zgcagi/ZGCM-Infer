"""Pure-CPU unit tests for the ZGCM-Infer doctor CLI and GPU recipe recommender."""

from __future__ import annotations

import json
from unittest import mock

from zgcm_infer.doctor import collect_report, format_report, main, recommend_qwen38_27b


def test_recommend_qwen38_27b_tiers():
    h100_8 = [{"index": i, "name": "NVIDIA H100 80GB HBM3", "capability": [9, 0], "vram_gib": 79.2} for i in range(8)]
    rec = recommend_qwen38_27b(h100_8)
    assert rec["mode"] == "w4a8"
    assert "serve_1x80g.sh" in rec["recipe"]

    h100_1 = h100_8[:1]
    rec1 = recommend_qwen38_27b(h100_1)
    assert rec1["mode"] == "w4a8"
    assert "serve_1x80g.sh" in rec1["recipe"]

    a100_1 = [{"index": 0, "name": "NVIDIA A100-SXM4-80GB", "capability": [8, 0], "vram_gib": 79.2}]
    rec_a100 = recommend_qwen38_27b(a100_1)
    assert "W4A16" in rec_a100["mode"]
    assert "serve_1x80g.sh" in rec_a100["recipe"]

    rtx5090_2 = [{"index": i, "name": "NVIDIA RTX 5090", "capability": [12, 0], "vram_gib": 31.8} for i in range(2)]
    assert "serve_2x32g.sh" in recommend_qwen38_27b(rtx5090_2)["recipe"]
    assert "serve_1x32g.sh" in recommend_qwen38_27b(rtx5090_2[:1])["recipe"]

    rtx4090_4 = [{"index": i, "name": "NVIDIA RTX 4090", "capability": [8, 9], "vram_gib": 23.6} for i in range(4)]
    assert "serve_4x24g.sh" in recommend_qwen38_27b(rtx4090_4)["recipe"]
    assert "serve_2x24g.sh" in recommend_qwen38_27b(rtx4090_4[:2])["recipe"]
    assert "serve_1x24g.sh" in recommend_qwen38_27b(rtx4090_4[:1])["recipe"]

    small = [{"index": 0, "name": "Small GPU", "capability": [8, 6], "vram_gib": 12.0}]
    assert recommend_qwen38_27b(small)["mode"] == "insufficient_vram"

    assert recommend_qwen38_27b([])["mode"] == "none"


def test_doctor_cli_json_and_text_modes(capsys):
    with (
        mock.patch("zgcm_infer.doctor._pkg_version", side_effect=lambda name: {"vllm": "0.31.0", "humming-kernels": "0.1.16"}.get(name)),
        mock.patch("zgcm_infer.doctor._check_plugin_registered", return_value=True),
        mock.patch(
            "zgcm_infer.doctor._detect_gpus",
            return_value=[{"index": 0, "name": "NVIDIA H100 80GB HBM3", "capability": [9, 0], "vram_gib": 79.2}],
        ),
    ):
        rc = main(["--strict"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "ZGCM-Infer Doctor" in out
        assert "w4a8" in out
        assert "serve_1x80g.sh" in out

        rc_json = main(["--json", "--strict"])
        assert rc_json == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["backend"]["name"] == "cuda_sm90"
        assert payload["recommendation"]["mode"] == "w4a8"


def test_doctor_strict_exits_nonzero_when_vllm_missing():
    with (
        mock.patch("zgcm_infer.doctor._pkg_version", return_value=None),
        mock.patch("zgcm_infer.doctor._check_plugin_registered", return_value=False),
        mock.patch("zgcm_infer.doctor._detect_gpus", return_value=[]),
    ):
        report = collect_report()
        assert any(c["status"] == "ERROR" for c in report["checks"])
        assert "Not installed" in format_report(report)
        assert main(["--strict"]) == 1
        assert main([]) == 0
