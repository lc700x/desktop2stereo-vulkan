"""Bundled calibration and validation inputs for INT8 depth quantization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "samples"
CALIBRATION_COUNT = 10
VALIDATION_COUNT = 3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def bundled_sample_paths(samples_dir: str | Path | None = None) -> list[Path]:
    root = Path(samples_dir) if samples_dir is not None else DEFAULT_SAMPLES_DIR
    if not root.is_dir():
        return []
    return sorted(
        path for path in root.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )


def split_bundled_samples(
    samples_dir: str | Path | None = None,
) -> tuple[list[Path], list[Path]]:
    """Return deterministic calibration and held-out validation samples."""
    paths = bundled_sample_paths(samples_dir)
    if not paths:
        return [], []
    if len(paths) <= CALIBRATION_COUNT:
        validation = paths[-min(VALIDATION_COUNT, max(1, len(paths) // 4)):]
        calibration = [path for path in paths if path not in validation] or paths[:1]
        return calibration, validation
    return paths[:CALIBRATION_COUNT], paths[-VALIDATION_COUNT:]


def prepare_sample_inputs(
    preprocessor: Any,
    paths: list[Path],
    *,
    height: int,
    width: int,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Load RGB samples and run the model's canonical preprocessing."""
    from .io import load_rgb

    inputs: list[torch.Tensor] = []
    for path in paths:
        rgb = load_rgb(path, device=device)
        inputs.append(preprocessor.prepare(rgb, height=height, width=width).contiguous())
    return inputs
