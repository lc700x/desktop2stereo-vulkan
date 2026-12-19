"""Exercise the production GPU JPEG encoder and independent CPU decoders."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "desktop2stereo"))


def main() -> None:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from streaming.vulkan_jpeg_encoder import VulkanJpegEncoder

    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    results = {"device": torch.cuda.get_device_name(device), "hip": torch.version.hip, "cases": []}
    encoder = VulkanJpegEncoder(device=device, quality=90)
    try:
        # Reference downloads below are validation-only, outside production encoding.
        for width, height, kind in [
            (17, 13, "flat"),
            (args.width, args.height, "gradient"),
            (args.width, args.height, "noise"),
            (9, 7, "flat"),
        ]:
            if kind == "flat":
                frame = torch.empty((height, width, 3), dtype=torch.uint8, device=device)
                frame[:] = torch.tensor([32, 96, 224], dtype=torch.uint8, device=device)
            elif kind == "gradient":
                x = torch.linspace(0, 255, width, device=device).expand(height, width)
                y = torch.linspace(0, 255, height, device=device).unsqueeze(1).expand(height, width)
                frame = torch.stack((x, y, (x + y) / 2), -1).to(torch.uint8)
            else:
                frame = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, device=device)
            payload = encoder.encode(frame)
            a = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
            b = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            assert a.shape == (height, width, 3) and b.shape == a.shape
            assert np.max(np.abs(a.astype(float) - b.astype(float))) <= 3
            reference = frame.cpu().numpy().astype(float)
            error = np.mean(np.abs(a.astype(float) - reference))
            assert error < (15 if kind == "noise" else 5), error
            elapsed = []
            for _ in range(args.frames):
                started = time.perf_counter()
                encoder.encode(frame)
                elapsed.append((time.perf_counter() - started) * 1000)
            results["cases"].append(
                {
                    "size": [width, height],
                    "pattern": kind,
                    "bytes": len(payload),
                    "mae": float(error),
                    "ms_p50": float(np.percentile(elapsed, 50)),
                    "ms_p95": float(np.percentile(elapsed, 95)),
                }
            )
    finally:
        encoder.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
