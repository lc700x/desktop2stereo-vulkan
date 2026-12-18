# 28. Release Regression Test Procedure

Reusable checklist for the desktop2stereo-vulkan release matrix (NVIDIA TensorRT and AMD MIGraphX).
The 2026-12-16 baseline used the 9 production Large models, FP16 precision, and 4K media.

## 0. Check for new updates before testing (mandatory)

Every run starts by checking what changed since the previous test record. Do not reuse stale reports.

```powershell
git fetch origin --prune
git log --oneline HEAD..origin/main
git diff --stat HEAD..origin/main
```

- If `origin/main` moved, inspect the changed files before running anything.
- Re-read `docs/gpu-precision-production-policy.md` and
  `src/desktop2stereo/stereo_runtime/gpu_precision_validation.json`.
- Re-check the model registry, GUI model list, and precision menu. If a model, resolution,
  backend, precision, or mode changed, update the matrix below and rerun affected rows; do not
  carry forward the previous report as evidence.
- Work from a fresh branch if the run will change repository files:
  `git switch -c codex/release-regression-<date> origin/main`.
- Never overwrite a user's `src/desktop2stereo/settings.yaml` while testing. Use
  `--gui-reset-defaults` or an isolated settings path.

## 1. Model and mode matrix

Current Large model set (verify against the GUI and registry after each update):

| Model | Depth resolution | Family |
|---|---:|---|
| DepthPro2-L | 512 | depth-pro-2 |
| Distill-Any-Depth-Large | 518 | distill-any-depth |
| DA3-LARGE | 518 | depth-anything-3 |
| DA3METRIC-LARGE | 518 | depth-anything-3-metric |
| DA3MONO-LARGE | 518 | depth-anything-3-mono |
| Depth-Anything-V2-Large | 518 | depth-anything-v2 |
| Video-Depth-Anything-Large | 518 | video-depth-anything |
| FlashDepth-L | 518 | flashdepth (no Base in the registry) |
| InfiniDepth-Large | 518 | infinidepth |

Modes to cover for every model:

1. Local Viewer (file media playback)
2. Local Viewer 4K same-monitor fullscreen SBS (`--local-fullscreen`)
3. Local Viewer monitor capture (same-monitor `Capture Mode=Monitor`, called `local-screen`)
4. OpenXR Link
5. Moonlight Streamer (synthetic client is sufficient for host acceptance)
6. RTMP Streamer

Precision: use FP16 as the baseline for every model. Only exercise quantized precision options
that are present in the production GUI/registry (the current production policy decides which
modes ship). Every run must stay GPU-only: TensorRT for NVIDIA, MIGraphX for AMD; CPU fallback
is a failure, not a lower-priority result.

## 2. Environment and monitoring

- Verify the GPU before starting. `nvidia-smi` must list the 5070 Ti (or `rocm-smi` the RX 9060 XT).
  If `GPU is lost` appears, stop and reboot; do not test on a lost device.
- Start the GPU/driver/black-screen monitor in a separate terminal *before* the first GPU test:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tools/monitor_gpu_run.ps1 `
  -OutputDirectory outputs/release-<date>/monitor `
  -StopFile outputs/release-<date>/monitor/stop.flag
```

  The monitor records `nvidia-smi` every 2.5 s, primary-screen luma/near-black ratio, and Windows
  `System`/`Application` events such as `LiveKernelEvent 141/117`, `BlueScreen`,
  `WDDM TDR`, `nvlddmkm`, `amdkmdag`, and WER fault buckets. Create `stop.flag` to stop it; the
  script also supports `-DurationSeconds N -IntervalMs 2500`.
- If the monitor logs `ALERT_GPU_LOST` or `ALERT_SCREEN_BLACK`, or Windows records
  `LiveKernelEvent`/`BlueScreen`, stop the matrix immediately. Record the time, model, mode,
  elapsed test count, and the last test log. A black screen during this test with
  `nvidia-smi: GPU is lost` is a driver/device loss, not a depth-map failure. Reboot, then rerun
  that single case on a healthy GPU. Only treat it as a model bug if it reproduces after reboot.
- Close stale test capture/encoder processes (`ffmpeg`, MediaMTX, old viewer windows). A
  user-installed Sunshine on default port 47989 is not a test failure: D2S picks the next free
  Sunshine port family and logs it. Stop the other Sunshine only if auto-discovery testing is
  required; otherwise use the pairing URL printed by D2S / add the host manually.
- Use a 3840x2160 test clip and a 4K display for fullscreen 4K checks. On a 1440p monitor the
  swapchain will be the monitor size even though the internal SBS remains 3840x2160.
- Provision the Python environment for the target backend (CUDA environment for TensorRT,
  ROCm environment for MIGraphX). Do not run the NVIDIA environment against an AMD adapter.

## 3. Depth preflight and accuracy gate

Run the depth precision matrix first (use the exact model CSV from the current registry; the
example below is the NVIDIA FP16 baseline):

```powershell
<python> scripts/benchmark/bench_depth_precision_matrix.py `
  --platform nvidia --models "DepthPro2-L,Distill-Any-Depth-Large,DA3-LARGE,DA3METRIC-LARGE,DA3MONO-LARGE,Depth-Anything-V2-Large,Video-Depth-Anything-Large,FlashDepth-L,InfiniDepth-Large" `
  --precisions fp16 --out-dir <out-dir>
```

For AMD use `--platform amd` and the ROCm Python environment. For a quantized mode, add its
precision token (for example `--precisions fp16,int8`) only if that precision is enabled in the
production precision menu.

Every model/precision row must pass all of these gates:

- `gpu_only=true` and `fallback_reason` empty
- `executed_precision` equals the requested precision
- `NaN/Inf = 0`, `zero_count = 0`, depth is not constant
- depth resolution is 512 (DepthPro2-L) or 518 for the other models
- inspect the saved 512/518 depth sample images; a finite but unusable map is still rejected

If any model fails, remove it from that precision row and record the bug instead of continuing
as if it passed.

## 4. Mode acceptance commands

### Local Viewer (file playback, windowed)

```powershell
<python> scripts/benchmark/run_media_acceptance.py `
  --gui-reset-defaults --backend cuda --mode local `
  --model DepthPro2-L --resolution 512 `
  --media <4k-media> --start-position 0 --seconds 25 `
  --output <abs-out-dir>/local.json
```

Use `--backend rocm` for AMD. Always pass absolute paths for `--media` and `--output`; the
benchmark script changes into the application directory. `--gui-reset-defaults` avoids reading
or writing the user's saved settings.

### Local Viewer 4K same-monitor fullscreen SBS

Add `--local-fullscreen` and leave/set the headset model to the production default:

```powershell
<python> scripts/benchmark/run_media_acceptance.py `
  --gui-reset-defaults --backend cuda --mode local --local-fullscreen `
  --xr-headset-model "PICO 4 / 4 Ultra" `
  --model DepthPro2-L --resolution 512 `
  --media <4k-media> --start-position 0 --seconds 20 `
  --output <abs-out-dir>/local_4k.json
```

`--local-fullscreen` sets `Stereo Output` to the captured monitor. Windowed Local Viewer uses
a 1280x720 window and is not 4K fullscreen evidence. Expected log lines on a 4K display:

```text
[VulkanLocalViewer] First-frame presentation geometry: ... sbs_source=3840x2160 swapchain_extent=3840x2160 ...
[D2S_BACKEND_STATUS] ... "fallback": false, "fallback_reasons": [], "zero_copy": true, "zero_copy_ready": true ...
```

Local Viewer must ignore `XR Headset Model` for output resolution: 4K input, `Stereo Quality=quality_4k`,
and `Render Scale=100%` still produce `sbs_source=3840x2160` even if a Quest 2 headset preset is
selected. A 1920x1080 `sbs_source` on a 4K input is a regression.

### OpenXR Link

```powershell
<python> scripts/benchmark/run_media_acceptance.py `
  --gui-reset-defaults --backend cuda --mode openxr `
  --xr-runtime <openxr-runtime.json> `
  --model DepthPro2-L --resolution 512 `
  --media <4k-media> --start-position 0 --seconds 20 `
  --output <abs-out-dir>/openxr.json
```

Verify `[OpenXRViewer] screen resolution source_left=3840x2160 ...`, `xr_present_fps` around 30,
finite depth, GPU-only execution, and no fallback attempt.

### Moonlight Streamer (synthetic host client)

```powershell
<python> scripts/benchmark/run_media_acceptance.py `
  --gui-reset-defaults --backend cuda --mode moonlight --synthetic-moonlight-client `
  --model DepthPro2-L --resolution 512 `
  --media <4k-media> --start-position 0 --seconds 20 `
  --output <abs-out-dir>/moonlight.json
```

- Verify `moonlight_host_only.sustained_host_run=true`, a growing `submission_count`, and
  `encoded_bytes_drained` during the run.
- Media must keep playing after the first frame; if playback stops, check that RTMP/Moonlight
  did not inherit `media_presentation_sync` from the viewer runtime contract.
- `[DirectSbsStream]`/`[FPSBreakdown]` should sustain the media cadence (about 30 FPS for a
  30 FPS 4K clip) without a growing queue.
- If Sunshine port 47989 is occupied, the startup warning now includes the chosen D2S base port
  (for example `48089`) and the pairing URL (`port + 1`). Real Moonlight clients must add the
  host manually for the alternate port.

### Local-screen (monitor capture, same-monitor fullscreen)

Configure the application or an isolated test profile with:

- `Run Mode=Local Viewer`, `Capture Mode=Monitor`
- `Monitor Index` = the capture display, `Stereo Output` = the same display
- `XR Headset Model="PICO 4 / 4 Ultra"`, `Stereo Quality=quality_4k`, `Render Scale=100%`
- `Display Mode=Half-SBS`, `Target FPS=0`, `VSync=false`

Run for 30-40 s and verify the log:

- `First-frame presentation geometry ... sbs_source=3840x2160 swapchain_extent=3840x2160`
  on a 4K display
- `[D2S_BACKEND_STATUS]` has `fallback=false`, `fallback_reasons=[]`, `zero_copy=true`,
  `zero_copy_ready=true`, and a GPU depth backend
- `[D2S_METRICS]` reports steady `present_fps` and `content_fps`, and latency p50/p95
- per-frame depth checks show `depth_nonfinite=0`, zero-valued depth count 0, and non-constant
  depth; no CPU fallback

The status line is emitted once capture telemetry is available; if a local-screen run still
reports `fallback=true`/`zero_copy=false`, capture the `[D2S_BACKEND_STATUS]` payload and log as a
telemetry/capture bug.

### RTMP Streamer

Run `Run Mode=RTMP Streamer`, `Capture Mode=File`, `Stream Protocol=RTMP`, default streamer port
1122, key `live`, `Video Encoder Backend=auto`, and 4K media. Wait at least 25 seconds for large
models before judging the stream: InfiniDepth-Large can take roughly 8-15 s for startup and
encoder bring-up, so a 15 s run with an early verifier window can end before the stream is on air.

Verify:

- MediaMTX log: `[path live] stream is available and online, 2 tracks (H264, Opus)`
- Bundled `ffprobe` (`src/desktop2stereo/streaming/rtmp/ffmpeg/bin/ffprobe.exe` on Windows):
  `codec_name=h264`, `width=3840`, `height=2160`, `avg_frame_rate=25/1` (default encoder policy)
- Decode one frame with bundled `ffmpeg`; non-black fraction should be > 0.99 and the image
  should not be all black/zero
- `[DirectSbsStream] SBS FPS` around 30 with queue p95 under the control budget
- no `[media] audio output stopped` / `FFmpeg audio decoder exited` messages; GPU-only depth
- WASAPI loopback silence can be an environment issue if the selected Realtek endpoint is not
  the active playback endpoint in a headless/VM desktop; check the endpoint/volume before
  blaming the streamer. Video must still pass.

## 5. Acceptance gates (all modes)

A row passes only when all of the following hold:

- process exit code 0 and no scenario/probe error
- depth: `finite_count == elements`, `nonfinite_count == 0`, `zero_count == 0`, not constant,
  `gpu_only == true`, `executed_precision` equals requested precision, backend is TensorRT or
  MIGraphX as configured
- presentation: expected resolution and format in the log/JSON; 4K fullscreen local rows must
  show `sbs_source=3840x2160` and `swapchain_extent=3840x2160` on a 4K display
- stream rows: successful client/host verification (Moonlight `sustained_host_run`, RTMP
  ffprobe + non-black frame)
- no `fallback=true` unless a real fallback occurred (a direct Triton SBS path must not be
  mislabeled because `stereo_compute_backend_reason` is `not_resolved`)
- GPU monitor log has zero `ALERT_` lines and zero GPU/driver loss events for the run
- record fps, latency p50/p95, queue latency, error fields, and the exact commit/branch tested

## 6. Known driver-loss diagnosis

Observed on 2026-12-16 at the end of a 44-run stress matrix (NVIDIA RTX 5070 Ti, driver 621.47):

```text
torch ... cudaGetDeviceCount ... Error 1: invalid argument
nvidia-smi: GPU is lost. Reboot the system to recover this GPU
Windows Application log: LiveKernelEvent 141 (GPU hang/TDR), Windows Error Reporting BlueScreen
```

After reboot the same InfiniDepth-Large RTMP case passed at 3840x2160/H.264/25 FPS with finite
GPU-only depth when given 25 s. Treat GPU loss as an infrastructure condition first; rerun the
single case after reboot before attributing it to a model or streamer mode.

## 7. Evidence retention and cleanup

Keep for each release run:

- `summary.json` / `report.md` (mode matrix, depth preflight, known findings, failures)
- depth preflight JSONs and a small set of 512/518 depth-map images
- GPU monitor `gpu_monitor.log` and `gpu_events.log`
- the failing log if any row fails

After the user confirms testing is complete, remove test-generated caches and artifacts:
model cache folders downloaded/exported solely for the test (`models--*`), `.onnx`, `.trt`,
`.mgx`, `__pycache__`, crash dumps, and temporary probe scripts. Do not delete user media,
`src/desktop2stereo/settings.yaml`, or checked-in documentation/evidence that is still needed
for the report.

## 8. Recent fixes to verify on the next run

- Cached TensorRT `.trt` / MIGraphX `.mgx` plans are reused when `TensorRT`/`MIGraphX` is
  enabled as a build-if-missing permission; only `Recompile TensorRT`/`Recompile MIGraphX` or a
  missing/stale artifact rebuilds the plan.
- Moonlight, RTMP, and MJPEG streamer modes no longer inherit `media_presentation_sync=true`
  from the canonical `Viewer` runtime contract, so media playback no longer stalls after the
  first frame waiting for `on_media_presented()`.
- Local Viewer output quality is disabled for Local Viewer (including `3D Monitor` alias), so
  the selected XR headset tier cannot downsample or upscale a desktop viewer frame.
- Direct Windows Graphics Capture GPU tensors report `zero_copy_ready=true`; the backend status
  waits for capture telemetry and does not count a successfully selected direct SBS backend as
  `not_resolved` fallback.
- `run_media_acceptance.py` supports `--local-fullscreen`, `--xr-headset-model`, and drains the
  synthetic Moonlight client continuously so TCP backpressure does not distort FPS.