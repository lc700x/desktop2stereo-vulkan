"""Measure real HTTP JPEG arrivals and periodically validate decoder output."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def main() -> None:
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:1303/stream.mjpg")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    deadline = time.perf_counter() + 120
    while True:
        try:
            response = urlopen(args.url, timeout=15)
            break
        except (URLError, TimeoutError):
            if time.perf_counter() >= deadline:
                raise
            time.sleep(1)
    arrivals, sizes, decoded = [], [], []
    pending = bytearray()
    search_from = 0
    started = None
    with response:
        while started is None or time.perf_counter() - started < args.seconds:
            block = response.read(65536)
            if not block:
                raise RuntimeError("MJPEG connection ended during measurement")
            pending.extend(block)
            while True:
                soi = pending.find(b"\xff\xd8")
                eoi = pending.find(b"\xff\xd9", max(search_from, soi + 2))
                if soi < 0 or eoi < 0:
                    search_from = max(0, len(pending) - 1)
                    break
                payload = bytes(pending[soi:eoi + 2])
                del pending[:eoi + 2]
                search_from = 0
                now = time.perf_counter()
                if started is None:
                    started = now
                arrivals.append(now)
                sizes.append(len(payload))
                if len(arrivals) % 30 == 1:
                    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise RuntimeError("Invalid JPEG received")
                    decoded.append({"frame": len(arrivals), "size": list(frame.shape),
                                    "std": float(frame.std()), "mean": float(frame.mean())})
            if len(pending) > 64 * 1024 * 1024:
                raise RuntimeError("MJPEG frame exceeds receiver safety bound")
    elapsed = arrivals[-1] - arrivals[0]
    intervals = np.diff(arrivals) * 1000
    assert len(arrivals) >= 20, "Too few frames received"
    report = {"url": args.url, "seconds": elapsed, "frames": len(arrivals),
              "received_fps": (len(arrivals) - 1) / elapsed,
              "interval_ms_p50": float(np.percentile(intervals, 50)),
              "interval_ms_p95": float(np.percentile(intervals, 95)),
              "bytes_mean": float(np.mean(sizes)), "decoded": decoded}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "decoded"}, indent=2))


if __name__ == "__main__":
    main()
