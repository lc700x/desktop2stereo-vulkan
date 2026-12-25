# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The rules above cover layout, style, testing and XR validation. The sections below add what they do not.

## Python environment

Always use the bundled interpreter, not system Python: `./src/python3/bin/python` on macOS and Linux, `src\python3\python.exe` on Windows. On the Windows dev machine `src\python3` is the AMD ROCm environment and `src\python3_cuda` is for NVIDIA tests (see `CONTEXT.md`).

## Commands

```bash
./src/python3/bin/python -m pytest -q                                    # full suite
./src/python3/bin/python -m pytest -q tests/test_pipeline.py             # one file
./src/python3/bin/python -m pytest -q tests/test_pipeline.py -k <expr>   # one test
./src/python3/bin/python -m ruff check <changed files>

./src/python3/bin/python src/desktop2stereo/main.py                      # GUI
./src/python3/bin/python src/desktop2stereo/main.py --runtime --runtime-seconds 30
./src/python3/bin/python src/desktop2stereo/main.py --probe              # capability JSON

./src/python3/bin/python src/tools/check_compliance.py                   # docs/requirements-matrix.md paths and statuses
./src/python3/bin/python src/tools/validate_shader_manifest.py
```

- The tree is not lint-clean (thousands of existing findings), so lint only the files you change.
- The suite is not fully green on macOS: on 2026-12-25 it gave 12 failures, 2934 passed, 277 skipped. Compare against a baseline run before blaming your change. Vulkan messages printed at exit can push the pytest summary out of view, so search the output for `passed`.
- `tests/conftest.py` drops `test_xr_*` and `test_openxr_*` from collection when `import xr` fails, so a passing run does not prove they ran.
- `.githooks/pre-commit` runs the viewer UI tests when `media_ui.py` or a local viewer file is staged.
- The CI compliance workflow is manual (`workflow_dispatch`), so do not count on CI to catch a regression.
- After editing GLSL in `src/desktop2stereo/shaders/`, rebuild with `scripts/compile_shaders.ps1` and commit the source and `.spv` together. The app loads the `.spv`.
- After a GUI change, launch the app and check the affected screen; unit tests alone do not count.

## Architecture

### Processes

`main.py` → `app_runtime/bootstrap.py`. With no flags it starts the Flet GUI (`gui/`). The GUI writes `settings.yaml` and launches `main.py --runtime` as a child process, which runs `app_runtime/runtime_entry.py:run_processing_runtime`. Only one runtime can hold the instance lock: a second one exits with code 0 without processing anything. Fatal errors are appended to `runtime-crash.log` in `D2S_CRASH_LOG_DIR` or the working directory.

`src/desktop2stereo` is the import root (`from capture import ...`, `from utils import ...`).

### Frame pipeline

The runtime is a chain of threads joined by queues, assembled in `runtime_entry.py`:

```
capture/ (CaptureSessionLoop) → stereo_runtime/pipeline.py (RuntimePipelineLoop: depth + stereo synthesis)
  → [stereo_runtime/nvfruc_stage.py, optional frame generation]
  → app_runtime/runtime_output.py (VulkanRuntimeOutputConsumer + GpuProducerAdapter)
  → viewer/ (local window) | xr_viewer/ (OpenXR headset) | streaming/ (MJPEG, RTMP, Moonlight)
```

- `app_runtime/runtime_context.py` and `runtime_callbacks.py` hold the shared state and the callbacks that connect the stages. `stereo_runtime/hot_reload.py` applies settings changes while running.
- Vendor differences are handled behind two seams: depth backends in `stereo_runtime/providers/{nvidia,amd,apple,intel}` (selected through `depth_provider.py`), and GPU-to-Vulkan hand-off in `GpuProducerAdapter` (`app_runtime/gpu_producer.py`; CUDA, ROCm and host adapters). The presenter should only see Vulkan resources and synchronization metadata.
- Frames stay on the GPU. Do not add a per-frame CPU NumPy/PIL round trip.
- On macOS the local viewer owns the process main thread and defaults to the Metal viewer (`D2S_MAC_VIEWER=vulkan` selects the Vulkan one). Elsewhere it runs on its own thread.

### Run modes and settings

- The user-facing `Run Mode` is translated by `utils/run_mode.py`: `Local Viewer` becomes `Viewer`, the streamer modes become `Viewer` plus a `stream_mode`, and `OpenXR Link` becomes `OpenXR`. It also maps legacy saved names.
- `utils/__init__.py` exposes settings-derived constants (`RUN_MODE`, `DEVICE`, ...) lazily, so importing one of them reads `settings.yaml` and may initialize the device.
- `src/desktop2stereo/settings.yaml` is tracked in git but rewritten by the app. Leave local changes to it out of commits. For test runs, `D2S_SETTINGS_READ_PATH` points the runtime at another file.

### Large files

`xr_viewer/core_openxr_vulkan.py` (over 20,000 lines, the OpenXR presenter), `stereo_runtime/runtime.py`, `stereo_runtime/pipeline.py`, `app_runtime/runtime_output.py` and `depth_provider.py` are very large. Search for the symbol and read that range.

## Other documentation

- `CONTEXT.md`: Windows portable build and release records.
- `AGENT_NOTES.md`: debugging history, mainly AMD ROCm zero-copy and streaming pitfalls. Read the relevant part before changing those paths.
- `docs/gpu-precision-production-policy.md`: how `Auto` precision is gated.
- `docs/28-release-regression-test-procedure.md`: release test matrix.
- `README.md` (Chinese) describes early migration phases and is partly out of date; trust the code.
