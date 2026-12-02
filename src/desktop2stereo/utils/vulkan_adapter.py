from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_DRIVER_STORE_GLOBS = (
    "nv_dispsi.inf_amd64_*/nvoglv64.dll",
    "nv_dispi.inf_amd64_*/nvoglv64.dll",
)


def _find_nvidia_vulkan_driver(system_root: Path | None = None) -> Path | None:
    if system_root is None:
        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    candidates = [
        path
        for pattern in _DRIVER_STORE_GLOBS
        for path in (system_root / "System32" / "DriverStore" / "FileRepository").glob(pattern)
    ]
    candidates.append(system_root / "System32" / "nvoglv64.dll")
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime_ns)


def _cuda_device_is_available() -> bool:
    import torch

    return bool(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
    )


def _nvidia_has_active_display() -> bool:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=display_active",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False
    return any(
        value.strip().casefold() in {"enabled", "yes", "true", "1"}
        for value in result.stdout.splitlines()
    )


def pin_vulkan_driver_to_cuda_device() -> Path | None:
    """Restrict Vulkan to the NVIDIA ICD used by the selected CUDA device.

    OpenXR runtimes such as VDXR choose the Vulkan adapter themselves. On a
    mixed-vendor machine that can select the display GPU even when CUDA,
    TensorRT and Triton are running on NVIDIA. Restricting the loader to the
    NVIDIA ICD keeps the entire render/interop chain on one card without
    changing render scale, sampling or visual effects.
    """
    if sys.platform != "win32":
        return None
    mode = os.environ.get("D2S_NVIDIA_VULKAN_ICD", "auto").strip().casefold()
    if mode in {"0", "false", "off", "no", "disabled"}:
        return None
    existing = os.environ.get("VK_DRIVER_FILES") or os.environ.get("VK_ICD_FILENAMES")
    if existing:
        return Path(existing)
    if not _cuda_device_is_available():
        return None
    if mode not in {"1", "true", "force", "yes", "on"} and not _nvidia_has_active_display():
        # VDXR may require the adapter that owns the active headset/display.
        # Do not hide that adapter unless the NVIDIA GPU actually drives a
        # display or the user explicitly forces the single-adapter path.
        return None

    driver = _find_nvidia_vulkan_driver()
    if driver is None:
        return None

    manifest_dir = Path(tempfile.gettempdir()) / "desktop2stereo-vulkan"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "nvidia_icd.json"
    payload = {
        "file_format_version": "1.0.0",
        "ICD": {
            "library_path": str(driver),
            "api_version": "1.4.0",
        },
    }
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    manifest_text = str(manifest)
    os.environ["VK_DRIVER_FILES"] = manifest_text
    # Older Vulkan loaders predate VK_DRIVER_FILES. Keep the legacy name as a
    # compatibility fallback for the bundled runtime.
    os.environ["VK_ICD_FILENAMES"] = manifest_text
    return manifest
