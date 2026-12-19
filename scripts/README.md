# Scripts Layout

On Windows, use `src\run_windows.vbs` (or `src\run_windows_cuda.vbs`) for the
default hidden-CMD launch. The matching `.bat` files remain available for visible
console diagnostics.

This directory keeps runnable helper scripts grouped by purpose.

| Directory | Purpose |
|---|---|
| `benchmark/` | Performance benchmarks and profiling entry points. |
| `examples/` | Small demos and preview generators. |
| `smoke/` | Fast smoke checks for the public API and host integration examples. |
| `tools/` | Model export, depth generation, comparison, and consistency utilities. |
| `windows/` | Visible Windows launcher scripts for manual testing. |
| `dev/` | Low-level development probes for TensorRT/Triton kernels. |

Scripts under subdirectories should resolve the project root with:

```python
ROOT = Path(__file__).resolve().parents[2]
```

On Windows, `scripts/tools/build_windows_portable.py` builds bundled Python
packages for ROCm gfx1200/gfx1201, the explicit RDNA1–3 device set, and CUDA
from `%USERPROFILE%\Downloads\python3.7z`. Run:

    src\python3\python.exe scripts\tools\build_windows_portable.py

Build only the new RDNA1–3 package without rebuilding CUDA or gfx1200/gfx1201:

    src\python3\python.exe scripts\tools\build_windows_portable.py --variants rocm-rdna1-3

Pass `--release-label v3.0beta4` to use a version label instead of the default
`YYYY-MM-DD-<commit>` build ID; it becomes the output directory name and the
prefix of every full-package archive.

The RDNA1–3 package contains device packages for gfx1152, gfx1151, gfx1150,
gfx1103, gfx1102, gfx1101, gfx1100, gfx1030, gfx1031, gfx1032, gfx1033,
gfx1034, gfx1035, gfx1036, gfx1010, gfx1011, and gfx1012. The builder removes
the device-all variant and writes these architecture extras only to its staged
requirements copy; do not edit the repository requirements files for packaging.

The builder requires 7-Zip and the Visual Studio x64 C runtime redistributable
files available on the build machine. It stages each runtime separately and
writes archives, dependency/source manifests, and relocation validation
results under `dist\windows-portable\<date>-<source-sha>\`. Archives use 7-Zip
LZMA2 Ultra settings (`-mx=9 -ms=on`). It does not modify the development Python
environments.

Package installation uses the official PyPI, AMD ROCm, PyTorch CUDA, and NVIDIA
indexes as applicable. It ignores machine pip configuration and does not read
`requirements-pip-options.txt`; the repository requirements files are left
untouched. The MIGraphX wheel is fetched from its direct GitHub Releases URL.
After all archives and relocation checks pass, `scripts/tools/cleanup_windows_portable.py`
can remove only the matching build staging and verification caches. It verifies
the release manifests and archive SHA256 values before cleanup and defaults to
a dry run. Add `--archives-moved` when archives have been moved out of the release
directory; it then relies on the recorded SHA256 and validation reports. Add
`--apply` to remove the two cache roots:

```powershell
src\python3\python.exe scripts\tools\cleanup_windows_portable.py `
    --release-root "dist\windows-portable\<release-folder>" `
    --staging-root ".portable-build\<build-id>-moonlight" `
    --verification-root "C:\Temp\Desktop2Stereo Portable 验证\<build-id>-moonlight" --archives-moved --apply
```

No-Python overlay patches are built from the completed staging tree:

```powershell
src\python3\python.exe scripts\tools\build_windows_portable_overlay.py `
    --staging-root ".portable-build\<build-id>" `
    --output-root "dist\windows-portable\<release-folder>"
```

Each overlay archive contains every staged file except `src/python3`, runtime
caches, logs, and bytecode. The generated `.bat`/`.ps1` scripts verify the
archive SHA256, back up overwritten files and `pip freeze`, extract in place,
and update dependencies with the portable Python from official indexes. Copy
the scripts, `tools/7z`, file list, checksum file, and archive into an existing
portable package root before running `apply-overlay-<variant>.bat`.

The package workflow, current build scope, and verified release record are in
the repository root `CONTEXT.md`.

### Beta3 to beta4 Windows Capture update

`scripts/tools/build_windows_capture_incremental.py` reuses the existing local
beta3 package records and the installed test environments (`src/python3` and
`src/python3_cuda`) to build only the WGC runtime and launcher updates:

```powershell
src\python3\python.exe scripts\tools\build_windows_capture_incremental.py
```

The update copies `wc-rocm==0.1.4` or `wc-cuda==0.1.4` into the matching
portable package and replaces its official requirements and resolved dependency
list. The shared `windows-capture==2.0.0` package is identical in both test
environments and already matches the beta3 package. It emits three variant
`.7z` updates in `dist\windows-portable\v3.0beta4\` using LZMA2 Ultra
(`-mx=9 -ms=on`), with SHA256 manifests, apply wrappers, and rollback support.
Copy the matching update files into the root of an extracted v3.0beta3 package,
close Desktop2Stereo, then run `apply-wgc-update-<variant>.bat`. The tool does
not rebuild or replace the complete beta3 archives.

Keep root-level `scripts/` empty except for this README and category folders.
