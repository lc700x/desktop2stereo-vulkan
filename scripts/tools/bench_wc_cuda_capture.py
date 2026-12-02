from __future__ import annotations

import argparse
import inspect
import json
import statistics
import threading
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool", choices=["wc_cuda", "wc_rocm"], default="wc_cuda")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--reuse-output-buffer", action="store_true")
    parser.add_argument("--output-buffer-count", type=int, default=6)
    parser.add_argument("--minimum-update-interval", type=int, default=0)
    parser.add_argument("--clone", action="store_true")
    parser.add_argument("--timings", action="store_true")
    args = parser.parse_args()

    capture_module = __import__(args.tool)
    timings = {}
    if args.timings:
        native_type = capture_module._NativeWcCapture

        class TimedNativeCapture:
            def __init__(self, *values, **kwargs):
                self.inner = native_type(*values, **kwargs)

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def get_frame(self, *values, **kwargs):
                started = time.perf_counter()
                result = self.inner.get_frame(*values, **kwargs)
                timings.setdefault("native_wait", []).append((time.perf_counter() - started) * 1000)
                return result

        capture_module._NativeWcCapture = TimedNativeCapture
        bridge_type = getattr(
            capture_module,
            "_DX11ToPyTorchBridge",
            getattr(capture_module, "_HipD3D11Bridge", None),
        )
        if bridge_type is not None:
            for name in ("update", "_acquire_target_tensor"):
                original = getattr(bridge_type, name, None)
                if original is None:
                    continue

                def timed(self, *values, _original=original, _name=name, **kwargs):
                    started = time.perf_counter()
                    result = _original(self, *values, **kwargs)
                    timings.setdefault(_name, []).append((time.perf_counter() - started) * 1000)
                    return result

                setattr(bridge_type, name, timed)
        semaphore_type = getattr(capture_module, "_HipExternalSemaphore", None)
        if semaphore_type is not None:
            original_semaphore_wait = semaphore_type.wait

            def semaphore_wait(self, *values, **kwargs):
                started = time.perf_counter()
                result = original_semaphore_wait(self, *values, **kwargs)
                timings.setdefault("fence_wait", []).append((time.perf_counter() - started) * 1000)
                return result

            semaphore_type.wait = semaphore_wait
        import torch

        original_wait_stream = torch.cuda.Stream.wait_stream

        def wait_stream(self, stream):
            started = time.perf_counter()
            result = original_wait_stream(self, stream)
            timings.setdefault("stream_handoff", []).append((time.perf_counter() - started) * 1000)
            return result

        torch.cuda.Stream.wait_stream = wait_stream
    kwargs = {
        "monitor_index": args.monitor,
        "minimum_update_interval": args.minimum_update_interval or None,
        "reuse_output_buffer": args.reuse_output_buffer,
        "output_buffer_count": args.output_buffer_count,
    }
    supported = inspect.signature(capture_module.WindowsCapture).parameters
    cap = capture_module.WindowsCapture(**{key: value for key, value in kwargs.items() if key in supported})
    count = 0
    first_ts = None
    last_ts = None
    previous_callback_ts = None
    callback_intervals = []

    @cap.event
    def on_frame_arrived(frame, control):
        nonlocal count, first_ts, last_ts, previous_callback_ts
        now = time.perf_counter()
        if first_ts is None:
            first_ts = now
        if previous_callback_ts is not None:
            callback_intervals.append((now - previous_callback_ts) * 1000)
        previous_callback_ts = now
        last_ts = now
        if args.clone:
            frame.frame_buffer.clone()
        count += 1

    @cap.event
    def on_closed():
        pass

    timer = threading.Timer(args.seconds, cap.stop)
    timer.start()
    try:
        cap.start()
    finally:
        timer.cancel()

    elapsed = max((last_ts or time.perf_counter()) - (first_ts or time.perf_counter()), 1e-6)
    print(
        f"direct_wc_cuda monitor={args.monitor} frames={count} "
        f"tool={args.tool} "
        f"elapsed={elapsed:.3f}s fps={count / elapsed:.1f} "
        f"reuse_output_buffer={args.reuse_output_buffer} "
        f"output_buffer_count={args.output_buffer_count} "
        f"minimum_update_interval={args.minimum_update_interval} clone={args.clone}",
        flush=True,
    )
    if timings:
        timings["callback_interval"] = callback_intervals
        print(json.dumps({name: {
            "samples": len(values), "p50_ms": statistics.median(values),
            "p95_ms": sorted(values)[int((len(values) - 1) * .95)],
            "max_ms": max(values),
        } for name, values in timings.items() if values}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
