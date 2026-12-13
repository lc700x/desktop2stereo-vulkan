from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def _matrix_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "run_runtime_acceptance_matrix.py"
    spec = importlib.util.spec_from_file_location("runtime_acceptance_matrix_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_acceptance_resolutions_are_model_specific():
    matrix = _matrix_module()
    assert matrix.MODEL_RESOLUTIONS["DepthPro2-L"] == 512
    assert matrix.MODEL_RESOLUTIONS["Distill-Any-Depth-Large"] == 512
    assert matrix.MODEL_RESOLUTIONS["FlashDepth-L"] == 512
    assert matrix.MODEL_RESOLUTIONS["DA3MONO-LARGE"] == 504
    assert matrix.MODEL_RESOLUTIONS["DA3-LARGE"] == 504


def test_missing_qualification_falls_back_to_fp16_without_silent_quantization():
    matrix = _matrix_module()
    selection = matrix._selection_for([], "amd", "DA3-LARGE")
    assert selection["winner"] == "fp16"
    assert selection["long_edge"] == 504
    assert selection["qualified_precisions"] == []


def test_runtime_command_keeps_requested_precision_and_loopback_flags():
    matrix = _matrix_module()
    args = argparse.Namespace(
        runtime_seconds=90,
        start_position=15,
        openxr_runtime=None,
        openxr_environment="Default",
    )
    command = matrix._runtime_command(
        args=args,
        python=Path("python.exe"),
        platform="nvidia",
        model="DA3-LARGE",
        resolution=504,
        precision="int8",
        mode="rtmp",
        media=Path("sample.mp4"),
        output=Path("result.json"),
        stream_port=19351,
    )
    assert "--precision" in command
    assert command[command.index("--precision") + 1] == "INT8"
    assert "--mode" in command
    assert command[command.index("--mode") + 1] == "rtmp"
    assert "--stream-port" in command


def test_media_runner_exposes_rtmp_and_requires_precision_evidence():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "run_media_acceptance.py"
    source = path.read_text(encoding="utf-8")
    assert '"local", "openxr", "moonlight", "rtmp"' in source
    assert '"precision_verified"' in source
    assert 'provider_report = stereo_runtime.provider_report()' in source
    assert 'rtmp_loopback' in source


def test_report_preserves_failed_runtime_cells(tmp_path):
    matrix = _matrix_module()
    args = argparse.Namespace(
        models=["DA3-LARGE"],
        platforms=["nvidia"],
        modes=["local"],
        openxr_environment="Default",
        benchmark_warmup_seconds=10.0,
        benchmark_duration_seconds=90.0,
        benchmark_repeats=2,
        runtime_warmup_seconds=10.0,
        runtime_seconds=90.0,
    )
    cells = [
        {
            "platform": "nvidia",
            "model": "DA3-LARGE",
            "precision": "fp16",
            "mode": "local",
            "resolution": 504,
            "status": "failed",
            "returncode": 3,
            "error": "no steady presentation",
        }
    ]
    summary = matrix._write_reports(
        args=args,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        selections=[],
        runtime_cells=cells,
    )
    assert summary["all_runtime_cells_passed"] is False
    assert summary["failures"] == cells
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Fail-closed findings" in report
    assert "no steady presentation" in report
    payload = json.loads((tmp_path / "out" / "acceptance_matrix.json").read_text(encoding="utf-8"))
    assert payload["protocol"]["model_resolutions"]["DA3-LARGE"] == 504
