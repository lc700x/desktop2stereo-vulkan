# Project Context

## 2026-12-20 · v3.0beta4 current-main portable release

- Built the full Windows portable set in `dist/windows-portable/v3.0beta4-full-current-main-bat-pythonw/` from app source identical to current `main` commit `d44979e73cc4f3a437aa371f73510e84931973ec`. Packaging/dependency commit: `989f4ccff40eaa2e795ae2b0611ad68c4b971d5d`; the in-app `VERSION` remains `3.0beta`.
- Reused the existing `src/python3` ROCm and `src/python3_cuda` CUDA environments, plus the beta3 RDNA Python environment. Public requirements and both local test environments now use `setuptools==81.0.0`; the package wheel versions are `windows-capture==2.0.0`, `wc-rocm==0.1.4`, and `wc-cuda==0.1.4`. No WGC native rebuild was performed.
- All three archives use 7-Zip LZMA2 Ultra (`-mx=9 -ms=on -mmt=on`). The only package launcher is `Launch Desktop2Stereo.bat`, which starts bundled `pythonw.exe`; no VBS file is included. Archive SHA256 values and byte sizes are in `SHA256SUMS.txt`; complete package checks are in `validation-report.json`.
- Actual GPU checks: RTX 5070 Ti / CUDA 12.8 Torch compile passed; RX 9060 XT / ROCm gfx1200 Torch compile passed. The RDNA1–3 package's compile check skipped on the gfx1200 host because that architecture is outside that package's target set. WGC monitor capture received 214 CUDA frames (~28.3 FPS) and 265 ROCm frames (~34.7 FPS) on monitor 1. Full local evidence is in `hardware-smoke.txt` beside the archives.
- GUI Local Viewer capture and H.264 playback passed on the RX 9060 XT. RTX 5070 Ti Local Viewer/H.264 returned rc=0 with 451 captures and 424 presents using NVDEC. CUDA Moonlight synthetic-client validation submitted 2,683 frames and received 165,316,557 bytes at about 30 FPS with zero dropped frames; the ROCm run submitted 1,042 frames and received 61,654,282 bytes. Real headset pairing/playback remains unverified. OpenXR-Simulator Vulkan smoke submitted 1,798 frames on the RX 9060 XT with no runtime errors or warnings. The actual-app simulator run reported `screen_quad_requested=1`, `screen_quad_active=0`, `projection_layout=per_eye`, and two eye swapchains; the simulator used the Projection path, while VDXR Quad activation remains unverified.
- Full test suite: 4,054 passed, 99 skipped, with two existing `mss.mss` deprecation warnings. Per-file beta3→beta4 hash comparison is in `SOURCE_DIFF-v3.0beta3-to-v3.0beta4.md` and `.json` (per variant: 1,144 unchanged, 52 added, 130 changed, 19 removed).
- Earlier trial artifacts are marked `SUPERSEDED.txt`; use only the BAT/pythonw release directory above. The local `settings.yaml` and `.security/` workspace state were left untouched. No public release was uploaded.

## Functional Changes Since 2026-10-17

Compared with commit `a5eaa747`, the product changes through `322a05208` include:

- Added Windows/macOS Moonlight streaming through bundled Sunshine, with PIN pairing/settings and native GPU/video encoders.
- Stabilized AMD AMF streaming, improved macOS streaming throughput/reconnect pacing, and added a Windows cross-adapter CUDA→D3D12 output bridge for OpenXR.
- OpenXR now prefers the active ALVR runtime and smooths real-time depth adjustment; Vulkan Glow uses an asynchronous compute queue.
- Windows Graphics Capture callbacks run outside the GIL to reduce capture-thread contention.
- Replaced the broad `rocm-device-all` package with a dedicated RDNA1–3 variant.

The user-facing log is in `changelog.md`.

## Local Runtime Environment

Use `./src/python3` as this workspace's project Python environment. On macOS,
run project commands with `./src/python3/bin/python`; do not use the system
Python for project checks or application commands.

## Windows Portable Builds

Builds use the Python 3.12.10 x64 archive at
`C:\Users\zjuli\Downloads\python3.7z`. The Windows builder is
[`scripts/tools/build_windows_portable.py`](scripts/tools/build_windows_portable.py);
it requires 7-Zip and the Visual C++ runtime redistributable files on the build
machine. Run it with the bundled Python:

```powershell
src\python3\python.exe scripts\tools\build_windows_portable.py --variants rocm-rdna1-3
```

`--variants` accepts one or more package slugs. Use `rocm-rdna1-3` by itself to
build only the new RDNA1–3 package, leaving the existing CUDA and gfx1200/gfx1201
archives untouched. The builder's full variant set is `rocm-gfx1200-gfx1201`,
`rocm-rdna1-3`, and `cuda`; the former `rocm-device-all` variant is removed.
Build outputs go under `dist/windows-portable/<date>-<source-sha>/`; staging and
relocation checks use separate temporary directories.

The RDNA1–3 ROCm package installs exactly these device extras:

```text
gfx1152 gfx1151 gfx1150 gfx1103 gfx1102 gfx1101 gfx1100
gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
gfx1010 gfx1011 gfx1012
```

The builder starts from `src/env_install/requirements-rocm7.txt`, then writes a
staged copy with each `device-all` extra replaced by the explicit list above.
Never edit the repository `requirements*.txt` files to select portable package
architectures. This keeps the development dependencies unchanged.

The builder uses isolated pip with explicit official sources: PyPI, AMD's ROCm
nightly index, PyTorch's CUDA wheel index, NVIDIA's package index, and the
direct MIGraphX GitHub release URL when applicable. It strips inherited index
options from the staged copies and ignores machine-level pip configuration.
ROCm uses SDK/Torch `10.1.0a20260822` and `triton-windows==3.8.0.post29`; CUDA
uses Torch `2.11.0+cu128`, TensorRT `10.14.1.48.post1`, and
`triton-windows==3.6.0.post26`.

### Existing RTX 2070 CUDA test environment

Use `src/python3_cuda/python.exe` for RTX 2070 tests. Verified Python 3.12.10,
Torch `2.11.0+cu128`, CUDA 12.8, and `NVIDIA GeForce RTX 2070`. The default
`src/python3/python.exe` is ROCm 10.1 and exposes the AMD RX 9060 XT; do not use
it for RTX inference. Reuse `src/python3_cuda` instead of creating a duplicate
CUDA environment.

A Quest 2 / VDXR OpenXR run on 2026-11-03 using this environment selected
TensorRT CUDA on the RTX 2070, matched the Vulkan adapter LUID, and enabled
CUDA/Vulkan semaphore interop. Warmed-up output reached about 71.7 XR presents/s
with `xr_projection_p95` around 2.3 ms; the XR frame-time p95 was about 15.3 ms
against a 72 Hz target. The earlier ROCm RX 9060 XT → Vulkan RTX 2070 run used
host-eye staging and measured about 1.5–1.6 XR presents/s with roughly 665 ms
projection p95. The comparison changes both adapter and inference backend, so
it supports the RTX configuration but does not isolate the adapter effect or
test `D2S_PRESENT_ASAP`. That patch only affects the Local Viewer loop; OpenXR
uses `xrWaitFrame` pacing and a separate latest-output handoff. The Perfetto
trace `quest2-vdxr-openxr-baseline` targets `VirtualDesktop.Android` and has no
D2S app-frame interval markers, so it is not an input-to-photon measurement.

A windowed RTX 2070 Local Viewer A/B on 2026-11-03 (VSync on, 1280x720,
CUDA/TensorRT) compared the existing loop with `D2S_PRESENT_ASAP=1`. Across
sample-window medians, latency p50/p95 moved from about 29/60 ms to 21/42 ms,
`viewer_queue_ms_p95` from 16 to 5 ms, and `present_call_ms_p95` from 24 to 7 ms.
Present FPS was about 52 vs 49; content FPS rose from about 44 to 46, and reuse
fell from 15% to 7%. The full `test_vulkan_local_viewer.py` module passed (64
checks). This measures the desktop viewer path, not headset photon timing. The
patch belongs only in `run_vulkan_local_viewer` (Windows Local Viewer/3D
Monitor and macOS's default Vulkan viewer); OpenXR and direct stream outputs
have separate pacing paths.

All packages include Python, application dependencies, runtime libraries, and
the offline Distill-Any-Depth-Base snapshot. GPU drivers remain supplied by the
target machine. The build emits dependency/source manifests, SHA256 sums,
English and Chinese usage notes, and relocation validation results alongside
the `.7z` archives.

Latest local release: `v3.0beta3`, built from clean commit `956a7b820ee3791b5ac7f9466a6e667fbc5c7913` into `dist/windows-portable/v3.0beta3/` with CUDA 12.8, ROCm RDNA1–3, and ROCm gfx1200/gfx1201. A later repack replaced the WGC native extension with one that supports `cursor_capture` and added the app-level legacy binding fallback. Archives use `Desktop2Stereo-v3.0beta3-<variant>.7z`; overlay patches use `Desktop2Stereo-v3.0beta3-<variant>-no-python.7z`. The user-facing announcement is `docs/release-notes-v3.0beta3.md` and the same summary is prepended to `changelog.md`. The app version constant remains `3.0beta`; `v3.0beta3` is the release label only. This release is local-only; no GitHub Release or upload was created.

Latest local update: `v3.0beta4` is a targeted delta over the existing beta3 packages,
built from tested `src/python3` and `src/python3_cuda` Windows Capture environments.
It updates the ROCm/CUDA native capture packages to `wc-rocm==0.1.4` /
`wc-cuda==0.1.4` and copies the matching official requirements and resolved
dependency list. The shared `windows-capture==2.0.0` package is identical in both
test environments and the beta3 archive. The delta adds a hidden-CMD VBS launcher,
keeps BAT files for console diagnostics, and uses 7-Zip LZMA2 Ultra (`-mx=9`,
`-ms=on`). Build it with `scripts/tools/build_windows_capture_incremental.py`;
artifacts, manifests, hashes, apply/rollback scripts, and validation notes are in
`dist/windows-portable/v3.0beta4/`. The update builder commit is
`56861fc9a6e9198d98efbee71077a8856dbbcad1`; archive hashes are in
`dist/windows-portable/v3.0beta4/UPDATE_SHA256SUMS.txt`. The app `VERSION` remains
`3.0beta`; `v3.0beta4` is the update label. This update is local-only and was not
uploaded.

Default-profile acceptance on RX 9060 XT used `ZipDepth-Small` at resolution 512.
GUI Local Viewer screen capture produced SBS frames and reported ROCm/MIGraphX
with zero CPU readback. Local H.264 video playback advanced in the SBS viewer;
the D3D11VA attempt fell back to FFmpeg. Moonlight GUI startup launched Sunshine
on alternate port 48089 because another local Sunshine service owns the default
port. The synthetic Moonlight client negotiated H.264 and received 61,654,282
encoded bytes across 1,042 submissions; real headset-side discovery and playback
still need device confirmation.

The beta3 RDNA1–3 full archive was also extracted to a temporary validation copy;
after applying the beta4 update, its bundled Python imported `windows-capture`
2.0.0 and `wc-rocm` 0.1.4, and `main.py --probe` exited 0. The patch was rolled
back afterward and the old package metadata was restored.

Small incremental cursor-capture hotfix patches also exist: `Desktop2Stereo-v3.0beta3-cursor-hotfix-<variant>.7z` replaces only the capture backend and the matching native WGC module; `apply-hotfix-<variant>.bat` verifies SHA256 and backs up overwritten files before applying them.

No-Python overlay patches are built from the same staging tree by `scripts/tools/build_windows_portable_overlay.py`. Each variant gets a `.7z` containing every staged file except `src/python3`, runtime caches, logs, and Python bytecode, plus `apply-overlay-<variant>.bat`, `apply-overlay.ps1`, `update-dependencies-<variant>.bat`, `overlay-files-<variant>.txt`, bundled 7-Zip tools, an `OVERLAY_MANIFEST-*.json`, and SHA256 files. The script verifies the archive hash, snapshots `pip freeze`, backs up overwritten files into `rollback/`, extracts in place, and installs changed dependencies with the portable Python from official indexes.

Previous verified Windows portable release: commit `322a05208696fc8fd36113717e565fa8b40e8ff0`, with ROCm gfx1200/gfx1201, ROCm RDNA1–3, and CUDA 12.8. Compared with 2026-10-17's `rocm-device-all` build, RDNA1–3 is now an explicit 17-architecture set while gfx1200/gfx1201 and CUDA remain separate variants. The user moved the validated archives out of `dist/windows-portable/2026-11-01-322a052-moonlight-complete/`; the SHA256 sums, per-package manifests, and validation report remain there.

Those three packages passed relocated extraction, dependency checks, application probes, and Moonlight checks. Each contains the same 130-file Sunshine payload (Moonlight asset SHA256 `0a595c0918ad6ae2c8941ca76642df75b615554d2fef2502901a895bebccd54c`), PyNvVideoCodec 2.2.0, Sunshine `2026.914.233613`, zlib, and the D2S AMD encoder (reported ABI 4; minimum supported ABI is 2). Sunshine's source `config` directory and macOS host binaries are excluded. Torch compilation passed for gfx1200 and CUDA; the RDNA1–3 check skipped on the gfx1200 build host because that architecture is outside the package set.

The user moved the validated `.7z` archives out of the workspace; their new location is not recorded here. Two interrupted CUDA repack attempts also created partial files, but no `.7z` files remain in either workspace output folder. Only accept a relocated archive if its SHA256 matches `SHA256SUMS.txt` and its extraction validation passed.

### Portable build cache cleanup

Use `scripts/tools/cleanup_windows_portable.py` only after a complete release exists. It verifies the three archive hashes and validation records before removing the selected staging and relocation-verification directories. It defaults to a dry run; add `--apply` to remove them. If the user has moved the archives, add `--archives-moved`; the tool then checks recorded hashes and validation reports and leaves release files untouched. It never removes earlier staging directories. Example for the verified release:

```powershell
src\python3\python.exe scripts\tools\cleanup_windows_portable.py `
  --release-root "dist\windows-portable\2026-11-01-322a052-moonlight-complete" `
  --staging-root ".portable-build\2026-11-01-322a052-moonlight" `
  --verification-root "C:\Temp\Desktop2Stereo Portable 验证\2026-11-01-322a052-moonlight" `
  --archives-moved --apply
```

## GUI verification

After every GUI modification, launch Desktop2Stereo and verify the affected
screen and interaction in the running app. Pair this with focused automated
checks; unit tests alone do not count as GUI verification.
