"""RTMP config-lifecycle probe: drive live settings edits through the hot reloader.

The stock RTMP probes (outputs/.../rtmp_probe*.py) *disable* the hot reloader, so
they never exercise the pipeline-rebuild / controlled-restart path this task
repairs. This probe keeps the reloader live and edits the watched settings file
on a fixed timeline while an RTMP stream is running:

  phase "edits"   -- first start + edit during startup + consecutive edits +
                      in-place depth-provider rebuild + clean stop
  phase "restart" -- a second, fresh start from the final settings state; the
                      stream must come online again and stop cleanly

Edits are scheduled by wall-clock time (not gated on stream-online) because a
real RTMP bring-up can take 30-50 s, and "edit during startup" is itself an
acceptance item. Stream online-ness is observed and reported, not required
before the edits land. Passes assert: rc=0, no uncaught traceback, no
fallback=true, the consecutive hot-reload edits applied with the newer receipt
winning, the rebuild field took effect in the live backend status, and the
stream went online at least once.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "desktop2stereo"
sys.path[:0] = [str(ROOT / "src"), str(APP)]

RTMP_DIR = APP / "streaming" / "rtmp"
FFPROBE = RTMP_DIR / "ffmpeg" / "bin" / "ffprobe.exe"
RTMP_URL = "rtmp://127.0.0.1:1122/live"


def _ffprobe_online(timeout: float = 8.0) -> tuple[bool, dict]:
    try:
        proc = subprocess.run(
            [str(FFPROBE), "-v", "error", "-rtmp_live", "live", "-show_entries",
             "stream=codec_name,width,height,avg_frame_rate", "-of", "json", RTMP_URL],
            capture_output=True, text=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, {"probe_error": f"{type(exc).__name__}"}
    if proc.returncode != 0:
        return False, {"rc": proc.returncode, "stderr": proc.stderr.strip()[:300]}
    try:
        return True, json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return True, {"raw": proc.stdout[:300]}


def _write_settings(path: Path, settings: dict) -> None:
    import yaml
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_settings_file(path: Path) -> dict:
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return data or {}


def _torch_gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "n/a"


def run_once(args, phase: str, out_json: Path) -> dict:
    os.chdir(APP)
    is_rocm = args.backend == "rocm"
    rebuild_backend = "pytorch_rocm" if is_rocm else "pytorch_cuda"

    watched = out_json.parent / "lifecycle.settings.yaml"
    if phase == "edits":
        watched.unlink(missing_ok=True)
    os.environ["D2S_SETTINGS_READ_PATH"] = str(watched)
    os.environ["D2S_SETTINGS_WRITE_PATH"] = str(watched)
    os.environ["D2S_MEDIA_STATE_PATH"] = str(out_json.with_suffix(".state.json"))
    os.environ["D2S_MEDIA_SESSION_ID"] = out_json.stem
    os.environ["D2S_STREAMING_RUNTIME_DIR"] = str(RTMP_DIR)
    os.environ.pop("D2S_TEST_DISABLE_MEDIA_PRESENTATION_SYNC", None)
    os.environ["D2S_MEDIA_RESUME_POSITION"] = "0"
    os.environ["D2S_HOT_RELOAD_ASYNC_STAT"] = "0"  # synchronous mtime for deterministic edits
    os.environ["D2S_FPS_BREAKDOWN"] = "1"
    os.environ["D2S_FPS_BREAKDOWN_INTERVAL"] = "5"
    os.environ["D2S_FPS_BREAKDOWN_LIMIT"] = "0"
    os.environ["D2S_DEBUG"] = "1"  # make the hot-reload value log lines visible

    import utils
    from gui.capture_sources import get_primary_monitor_index
    from gui.config import DEFAULTS

    settings = dict(DEFAULTS)
    settings["Monitor Index"] = int(get_primary_monitor_index())
    settings.update({
        "Run Mode": "RTMP Streamer",
        "Capture Mode": "File",
        "Media Path": str(args.media.resolve(strict=True)),
        "Stream Protocol": "RTMP",
        "Streamer Port": 1122,
        "Stream Key": "live",
        "Stream Quality": 100,
        "Use Stream Calibration": False,
        "Depth Model": args.model,
        "Depth Resolution": args.resolution,
        "Computing Device": 0,
        "Parallel Inference": False,
        "Parallel Inference Workers": 1,
        "Target FPS": 0,
        "VSync": False,
        "Render Scale": "100%",
        "Stereo Quality": "quality_4k",
        "Display Mode": "Half-SBS",
        "Hole Fill Mode": "none",
        "OpenVINO": False,
        "CoreML": False,
        "TensorRT": not is_rocm,
        "MIGraphX": is_rocm,
        "Depth Backend": "migraphx_rocm" if is_rocm else "tensorrt_native",
        "Video Encoder Backend": "auto",
    })
    utils._settings = settings
    utils._runtime_exports = None
    if phase == "edits":
        _write_settings(watched, dict(settings))
    elif phase == "restart":
        # A restart inherits the *final* settings state written by the edits
        # phase (or a prior GUI save), not the DEFAULTS above. Load that back
        # so the fresh start reflects what a real "stop and start again" sees.
        final = _read_settings_file(watched)
        if final:
            settings = final
            utils._settings = settings
            utils._runtime_exports = None

    log_lines: list[str] = []
    log_lock = threading.Lock()
    _stdout = sys.stdout

    class _Tee:
        def __init__(self, inner):
            self._inner = inner
        def write(self, data):
            with log_lock:
                log_lines.append(data)
            self._inner.write(data)
        def flush(self):
            self._inner.flush()

    sys.stdout = _Tee(_stdout)
    events: list[dict] = []

    def mark(label: str, payload: dict | None = None) -> None:
        events.append({"t": round(time.perf_counter() - started, 3), "label": label, **(payload or {})})
        print(f"[LIFECYCLE:{phase}] {label} {json.dumps(payload or {}, sort_keys=True)}", flush=True)

    started = time.perf_counter()
    online_at: dict = {"t": None, "detail": None}
    edits_done = [False]

    def online_watcher() -> None:
        while online_at["t"] is None and time.perf_counter() - started < args.seconds:
            # 8s: after the t=18s in-place rebuild the inference pipeline is
            # warming up (~1 fps), so a live RTMP read can legitimately need
            # more than the default 4s to observe its first packets.
            ok, detail = _ffprobe_online(timeout=8.0)
            if ok:
                online_at["t"] = time.perf_counter() - started
                online_at["detail"] = detail
                mark("stream_online", {"detail": detail})
                return
            time.sleep(2.0)

    def editor() -> None:
        # Fixed timeline: t=8s lands during startup ("edit during start"),
        # t=13s two rapid consecutive edits, t=18s the in-place rebuild.
        if phase != "edits":
            return
        time.sleep(8.0)
        base = _read_settings_file(watched)
        base["Convergence"] = 0.62
        _write_settings(watched, base)
        mark("edit_during_startup", {"convergence": 0.62})
        time.sleep(5.0)
        base["Convergence"] = 0.70
        base["Depth Strength"] = 0.55
        _write_settings(watched, base)
        mark("edit_consecutive", {"convergence": 0.70, "depth_strength": 0.55})
        time.sleep(5.0)
        base["TensorRT"] = False
        base["MIGraphX"] = False
        base["ONNX"] = False
        base["Depth Backend"] = rebuild_backend
        _write_settings(watched, base)
        mark("edit_rebuild_backend", {"depth_backend": rebuild_backend})
        edits_done[0] = True

    watcher = threading.Thread(target=online_watcher, name="RtmpOnlineWatcher", daemon=True)
    editor_thread = threading.Thread(target=editor, name="RtmpEditDriver", daemon=True)
    watcher.start()
    editor_thread.start()

    rc = None
    error = None
    from app_runtime.runtime_entry import run_processing_runtime
    try:
        rc = int(run_processing_runtime(max_seconds=args.seconds) or 0)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout = _stdout
        editor_thread.join(timeout=5)

    log_text = "".join(log_lines)
    uncaught = re.findall(r"Traceback \(most recent call last\)", log_text)
    controlled_restart = "Settings require a controlled restart" in log_text
    sbs_fps_seen = "SBS FPS" in log_text or "[DirectSbsStream]" in log_text
    backend_status = re.findall(r"D2S_BACKEND_STATUS[^\n]*", log_text)
    fallback_flags = [ln for ln in backend_status if '"fallback": true' in ln]
    hot_reload_lines = re.findall(r"Stereo hot reload: depth_strength=([0-9.]+) convergence=([0-9.]+)", log_text)
    backends_seen = [ln.split('"depth_backend": "')[1].split('"')[0]
                     for ln in backend_status if '"depth_backend": "' in ln]
    final_backend = backends_seen[-1] if backends_seen else None
    # D2S_BACKEND_STATUS is emitted once at startup (guarded by
    # _backend_status_emitted in pipeline.py); an in-place depth-provider
    # rebuild never re-emits it, so it can carry the pre-rebuild backend.
    # FPSBreakdown samples the live runtime_depth_backend every interval; the
    # last sample after the t=18s rebuild is the authoritative value.
    rt_backends = [m for m in re.findall(r"rt_depth_backend=([a-z0-9_]+)", log_text)
                   if m not in {"unknown", "n/a"}]
    live_backend = rt_backends[-1] if rt_backends else final_backend

    # The newer hot-reload receipt must win: last recorded value set.
    last_reload_ok = bool(hot_reload_lines) and hot_reload_lines[-1] == ("0.550", "0.700")

    summary = {
        "phase": phase,
        "backend": args.backend,
        "gpu": _torch_gpu_name(),
        "model": args.model,
        "resolution": args.resolution,
        "rc": rc,
        "error": error,
        "edits_applied": edits_done[0],
        "stream_online": online_at["t"] is not None,
        "stream_online_at_s": round(online_at["t"], 2) if online_at["t"] else None,
        "hot_reload_applied_count": len(hot_reload_lines),
        "last_hot_reload_values": list(hot_reload_lines[-1]) if hot_reload_lines else None,
        "consecutive_edit_newer_receipt_won": last_reload_ok,
        "rebuild_backend": rebuild_backend if phase == "edits" else None,
        "final_backend_status": final_backend,
        "live_depth_backend": live_backend,
        "inplace_rebuild_applied": (phase != "edits") or (live_backend == rebuild_backend),
        "uncaught_traceback_count": len(uncaught),
        "controlled_restart_observed": controlled_restart,
        "sbs_fps_logged": sbs_fps_seen,
        "fallback_true_lines": len(fallback_flags),
        "elapsed_s": round(time.perf_counter() - started, 2),
        "events": events,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    clean_stop = rc == 0 and error is None and not uncaught
    if phase == "edits":
        # Hot-reload log lines can be coalesced when a newer edit supersedes an
        # older unapplied one (the receipt behavior this task validates), so do
        # not count lines. Assert on what actually took effect instead.
        passed = (
            clean_stop
            and edits_done[0]
            and last_reload_ok
            and live_backend == rebuild_backend
            and online_at["t"] is not None
            and not fallback_flags
        )
    else:
        passed = clean_stop and online_at["t"] is not None and not fallback_flags

    print(f"[LIFECYCLE:{phase}] {'PASS' if passed else 'FAIL'} rc={rc} online_at={summary['stream_online_at_s']} "
          f"hot_reload={len(hot_reload_lines)} last={summary['last_hot_reload_values']} "
          f"live_backend={live_backend} (status={final_backend}) fallback_lines={len(fallback_flags)} tracebacks={len(uncaught)}")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["rocm", "cuda"], required=True)
    parser.add_argument("--model", default="DepthPro2-L")
    parser.add_argument("--resolution", type=int, default=352)
    parser.add_argument("--media", type=Path, default=Path(r"D:\123pan\Downloads\beach.5x5.mp4"))
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--restart-seconds", type=float, default=90.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["edits", "restart", "both"], default="both")
    args = parser.parse_args()

    if not args.output.is_absolute():
        args.output = ROOT / args.output
    edits_json = args.output
    restart_json = edits_json.parent / (edits_json.stem + "-restart.json")

    if args.phase == "edits":
        return run_once(args, "edits", edits_json)
    if args.phase == "restart":
        sub = argparse.Namespace(backend=args.backend, model=args.model, resolution=args.resolution,
                                media=args.media, seconds=args.restart_seconds, output=restart_json)
        return run_once(sub, "restart", restart_json)

    # phase "both": edits in this process, then a genuine stop-and-restart in a
    # fresh subprocess (a real relaunch must not inherit this process's globals).
    rc = run_once(args, "edits", edits_json)
    if rc != 0:
        return rc
    cmd = [sys.executable, str(Path(__file__).resolve()),
           "--backend", args.backend, "--model", args.model,
           "--resolution", str(args.resolution), "--media", str(args.media),
           "--phase", "restart", "--restart-seconds", str(args.restart_seconds),
           "--output", str(edits_json)]
    print(f"[LIFECYCLE] stop, relaunch fresh process: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
