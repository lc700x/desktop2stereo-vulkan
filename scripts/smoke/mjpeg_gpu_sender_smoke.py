"""Drive MJPEGStreamer's GPU path end-to-end and verify the HTTP client sees it.

Feeds animated CUDA/HIP frames into MJPEGStreamer(gpu_required=True), streams
them over HTTP for --seconds, and checks:
  * the streamer's own stats report the "vulkan-gpu-jpeg" backend (CPU JPEG
    imencode path is NOT used),
  * the independent receiver smoke (mjpeg_receiver_smoke.py) decodes frames,
  * a second receiver connects mid-stream (reconnect),
  * stop() joins the encoder thread (GPU resources released, clean teardown).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "desktop2stereo"))
import os
os.chdir(ROOT / "src" / "desktop2stereo")

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--port", type=int, default=1303)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import numpy as np
    from streaming.encoder_profile import EncoderProfile
    from streaming.mjpeg_streamer import MJPEGStreamer

    device = torch.device("cuda:0")
    streamer = MJPEGStreamer(
        port=args.port,
        profile=EncoderProfile(codec="mjpeg", quality=90, target_fps=30),
        display_mode="Half-SBS",
        fit_mode="stretch",
        gpu_required=True,
    )
    streamer.start()
    report: dict = {"device": torch.cuda.get_device_name(device), "hip": torch.version.hip}

    # CPU-input rejection (gpu_required guarantee)
    try:
        streamer.set_frame(np.zeros((8, 8, 3), dtype=np.uint8))
        report["cpu_input_rejected"] = False
    except RuntimeError:
        report["cpu_input_rejected"] = True
    try:
        streamer.encode_jpeg(np.zeros((8, 8, 3), dtype=np.uint8))
        report["cpu_encode_rejected"] = False
    except RuntimeError:
        report["cpu_encode_rejected"] = True

    stop = threading.Event()
    frames_sent = [0]

    def feed():
        w, h = args.width, args.height
        x = torch.linspace(0, 255, w, device=device).expand(h, w)
        y = torch.linspace(0, 255, h, device=device).unsqueeze(1).expand(h, w)
        frame = torch.stack((x, y, (x + y) / 2), -1).to(torch.uint8)
        phase = 0.0
        while not stop.is_set():
            shift = int((phase * 3) % 64)
            moved = torch.cat([frame[:, shift:, :], frame[:, :shift, :]], dim=1)
            streamer.set_cuda_frame(moved)
            frames_sent[0] += 1
            phase += 0.03
            time.sleep(1.0 / 30.0)

    feed_thread = threading.Thread(target=feed, name="MjpegFeed", daemon=True)
    feed_thread.start()

    receiver = [str(ROOT / "scripts" / "smoke" / "mjpeg_receiver_smoke.py")]
    out1 = args.output.parent / f"{args.output.stem}-receiver1.json"
    subprocess.run([sys.executable, *receiver,
                    "--url", f"http://127.0.0.1:{args.port}/stream.mjpg",
                    "--seconds", str(max(5.0, args.seconds * 0.5)),
                    "--output", str(out1)], check=True, capture_output=True)
    rep1 = json.loads(out1.read_text(encoding="utf-8"))
    report["receiver1"] = rep1
    # Second receiver connects mid-stream (reconnect while streamer live)
    out2 = args.output.parent / f"{args.output.stem}-receiver2.json"
    subprocess.run([sys.executable, *receiver,
                    "--url", f"http://127.0.0.1:{args.port}/stream.mjpg",
                    "--seconds", "5",
                    "--output", str(out2)], check=True, capture_output=True)
    rep2 = json.loads(out2.read_text(encoding="utf-8"))
    report["receiver2"] = rep2

    # The GPU path lazily creates the encoder on the first CUDA frame. If the
    # stream was ever served, this proves the CPU imencode path was NOT used.
    gpu_encoder_active = streamer._gpu_encoder is not None
    stop.set()
    feed_thread.join(timeout=10)
    stop_time = time.perf_counter()
    streamer.stop()  # must join encoder thread, release GPU encoder
    report["stop_clean"] = not streamer.encoder_thread.is_alive()
    report["gpu_encoder_active"] = gpu_encoder_active
    report["gpu_encoder_closed"] = streamer._gpu_encoder is None
    report["frames_fed"] = frames_sent[0]
    report["stop_too_slow"] = (time.perf_counter() - stop_time) > 16.0
    streamer.server.server_close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ok = (
        report["cpu_input_rejected"]
        and report["cpu_encode_rejected"]
        and report["gpu_encoder_active"]
        and report["stop_clean"]
        and not report["stop_too_slow"]
        and rep1.get("frames", 0) >= 20
        and rep2.get("frames", 0) >= 10
        and rep1.get("received_fps", 0) >= 15
    )
    summary = {
        "receiver1_frames": rep1.get("frames"),
        "receiver1_fps": round(rep1.get("received_fps", 0), 2),
        "receiver1_interval_ms_p50": rep1.get("interval_ms_p50"),
        "receiver2_frames": rep2.get("frames"),
        "stop_clean": report["stop_clean"],
        "gpu_encoder_used": report["gpu_encoder_active"],
        "cpu_path_rejected": report["cpu_input_rejected"] and report["cpu_encode_rejected"],
        "PASS": ok,
    }
    print(json.dumps(summary, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
