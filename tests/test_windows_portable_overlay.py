from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import build_windows_capture_incremental as capture_update
import build_windows_portable as portable
import build_windows_portable_overlay as overlay


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_clean_environment_keeps_cargo_on_path(monkeypatch, tmp_path: Path) -> None:
    cargo_bin = Path(r"C:\tools\cargo\bin")
    monkeypatch.setattr(
        portable.shutil,
        "which",
        lambda name: str(cargo_bin / "cargo.exe") if name == "cargo" else None,
    )

    env = portable.clean_environment(tmp_path / "runtime", profile="cuda", slug="cuda")

    assert str(cargo_bin) in env["PATH"].split(os.pathsep)


def test_portable_builder_accepts_release_label(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["build_windows_portable.py", "--release-label", "v3.0beta3"])

    assert portable.parse_args().release_label == "v3.0beta3"


def test_portable_builder_accepts_reusable_environment_sources(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_windows_portable.py",
            "--reuse-python-env",
            r"cuda=src\python3_cuda",
            "--reuse-python-env",
            r"rocm-gfx1200-gfx1201=src\python3",
        ],
    )

    assert portable.parse_args().reuse_python_env == [
        r"cuda=src\python3_cuda",
        r"rocm-gfx1200-gfx1201=src\python3",
    ]


def test_portable_variants_pin_current_windows_capture_packages() -> None:
    assert portable.VARIANTS["cuda"]["constraints"]["wc-cuda"] == "==0.1.4"
    assert portable.VARIANTS["rocm-rdna1-3"]["constraints"]["wc-rocm"] == "==0.1.4"
    assert portable.VARIANTS["rocm-gfx1200-gfx1201"]["constraints"]["wc-rocm"] == "==0.1.4"


def test_cuda_build_tools_match_modelopt_setuptools_constraint() -> None:
    assert "setuptools==81.0.0" in portable.CUDA_BUILD_TOOL_PINS


def test_portable_builder_accepts_reusable_python_environment(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_windows_portable.py", "--reuse-python-env", "cuda=src/python3_cuda"],
    )

    assert portable.parse_args().reuse_python_env == ["cuda=src/python3_cuda"]


def test_portable_stages_native_capture_build_inputs() -> None:
    assert "wc_capture_build.py" in portable.PATCH_SCRIPTS
    assert set(portable.NATIVE_PATCH_CRATES) >= {
        "wc_cuda",
        "wc_rocm",
        "windows_capture_exclusion",
    }
    assert set(portable.NATIVE_SHARED_CAPTURE_FILES) >= {
        "wgc_capture_exclusion.cpp",
        "wgc_exclusion_control.rs",
    }


def test_all_windows_archives_use_maximum_7z_compression() -> None:
    expected = ("-m0=LZMA2", "-mx=9", "-mmt=on", "-ms=on")

    assert portable.ARCHIVE_COMPRESSION_ARGS == expected
    assert overlay.ARCHIVE_COMPRESSION_ARGS == expected
    assert capture_update.ARCHIVE_COMPRESSION_ARGS == expected


def test_portable_launchers_keep_single_crlf_and_vbs_continuation() -> None:
    batch = portable.launcher_text("cuda", "cuda")
    vbs = portable.launcher_vbs_text()

    assert "\r\r\n" not in batch + vbs
    assert "\r\n\r\n" not in batch + vbs
    assert "MsgBox \"Desktop2Stereo could not start. Check src\\desktop2stereo\\logs\\launcher_stderr.log.\", _\r\n" in vbs
    assert "        vbExclamation, \"Desktop2Stereo startup\"" in vbs


def test_capture_runtime_requirements_match_test_environment_versions() -> None:
    install = ROOT / "src" / "env_install"

    assert capture_update.requirement_pin(install / "requirements.txt", "setuptools") == "81.0.0"
    assert capture_update.requirement_pin(install / "requirements.txt", "windows-capture") == "2.0.0"
    assert capture_update.requirement_pin(install / "requirements-cuda.txt", "wc-cuda") == "0.1.4"
    assert capture_update.requirement_pin(install / "requirements-rocm7.txt", "wc-rocm") == "0.1.4"


def test_capture_update_scripts_clean_old_metadata_and_support_rollback() -> None:
    apply_script = capture_update.update_apply_script()
    rollback_script = capture_update.rollback_script()

    assert "site-packages" in apply_script
    assert "$obsoleteDirs" in apply_script
    assert "Remove-Item -LiteralPath $cacheDir -Recurse -Force" in apply_script
    assert "all-files.txt" in apply_script
    assert "-Encoding UTF8" in apply_script
    assert "absent-before.txt" in rollback_script
    assert "-Encoding UTF8" in rollback_script


def test_reused_wgc_package_copies_wheel_payload_and_removes_old_metadata(tmp_path: Path) -> None:
    source = tmp_path / "tested-python"
    source_site = source / "Lib" / "site-packages"
    _write(source_site / "wc_rocm" / "__init__.py", "wheel-runtime")
    (source_site / "wc_rocm" / "_wc_rocm.pyd").write_bytes(b"tested extension")
    _write(source_site / "wc_rocm" / "__pycache__" / "module.pyc", "bytecode")
    _write(source_site / "wc_rocm" / "_wc_rocm.pyd.new", "temporary")
    _write(source_site / "wc_rocm-0.1.4.dist-info" / "METADATA", "Name: wc_rocm\nVersion: 0.1.4\n\n")
    _write(source_site / "wc_rocm-0.1.4.dist-info" / "RECORD", "wc_rocm/__init__.py,,\n")

    target_runtime = tmp_path / "package-runtime"
    target_site = target_runtime / "Lib" / "site-packages"
    _write(target_site / "wc_rocm" / "old.py", "old")
    _write(target_site / "wc_rocm-0.1.3.post1.dist-info" / "METADATA", "Name: wc_rocm\nVersion: 0.1.3.post1\n\n")

    manifest = portable.copy_reused_wgc_runtime(target_runtime, "rocm", source_environment=source)

    assert manifest["distribution"] == "wc-rocm"
    assert manifest["version"] == "0.1.4"
    assert manifest["source"] == "tested-environment:tested-python"
    assert (target_site / "wc_rocm" / "_wc_rocm.pyd").read_bytes() == b"tested extension"
    assert not (target_site / "wc_rocm" / "old.py").exists()
    assert not (target_site / "wc_rocm" / "_wc_rocm.pyd.new").exists()
    assert not (target_site / "wc_rocm-0.1.3.post1.dist-info").exists()


def test_portable_app_source_ignores_untracked_diagnostics() -> None:
    ignored = portable.app_ignore(str(portable.APP_SOURCE), [
        "runtime-diagnostics",
        "src",
        "main.py",
        ".tmp",
        ".scratch",
        "outputs",
        "__pycache__",
    ])

    assert ignored == {"runtime-diagnostics", "src", ".tmp", ".scratch", "outputs", "__pycache__"}


def test_portable_sanitizer_removes_workspace_validation_files(tmp_path: Path) -> None:
    app_root = tmp_path / "desktop2stereo"
    _write(app_root / "main.py", "tracked application source")
    _write(app_root / ".tmp" / "probe.json", "local probe")
    _write(app_root / "outputs" / "validation.json", "local output")
    _write(app_root / "viewer" / "__pycache__" / "module.cpython-312.pyc", "bytecode")
    _write(app_root / "logs" / "run.log", "runtime log")

    portable.sanitize_staged_application(app_root)

    assert (app_root / "main.py").is_file()
    assert not (app_root / ".tmp").exists()
    assert not (app_root / "outputs").exists()
    assert not (app_root / "viewer" / "__pycache__").exists()
    assert not (app_root / "logs" / "run.log").exists()


def test_overlay_files_exclude_python_environment_and_caches(tmp_path: Path) -> None:
    stage = tmp_path / "cuda"
    _write(stage / "src" / "desktop2stereo" / "main.py")
    _write(stage / "src" / "desktop2stereo" / "viewer" / "shaders" / "d2s.spv")
    _write(stage / "src" / "desktop2stereo" / "streaming" / "moonlight_server" / "sunshine.exe")
    _write(stage / "dependencies" / "requirements-resolved.txt")
    _write(stage / "PORTABLE_MANIFEST.json", "{}")
    _write(stage / "src" / "python3" / "python.exe")
    _write(stage / "src" / "python3" / "Lib" / "site-packages" / "torch" / "__init__.py")
    _write(stage / "native" / "wc_rocm" / "target" / "debug" / "artifact.dll")
    _write(stage / "runtime-cache" / "inductor" / "cache.json")
    _write(stage / "logs" / "run.log")
    _write(stage / "src" / "desktop2stereo" / "__pycache__" / "main.pyc")

    files = overlay.overlay_files(stage)

    assert "src/desktop2stereo/main.py" in files
    assert "src/desktop2stereo/viewer/shaders/d2s.spv" in files
    assert "src/desktop2stereo/streaming/moonlight_server/sunshine.exe" in files
    assert "dependencies/requirements-resolved.txt" in files
    assert "PORTABLE_MANIFEST.json" in files
    assert not any(path.startswith("src/python3/") for path in files)
    assert not any("/target/" in path or path.startswith("target/") for path in files)
    assert not any(path.startswith("runtime-cache/") for path in files)
    assert not any(path.startswith("logs/") for path in files)
    assert not any("__pycache__" in path or path.endswith(".pyc") for path in files)


def test_overlay_scripts_reference_variant_archive_and_official_indexes() -> None:
    archive = "Desktop2Stereo-v3.0beta3-cuda-no-python.7z"
    wrapper = overlay.apply_wrapper_text("v3.0beta3", "cuda", archive)

    assert "powershell.exe" in wrapper
    assert archive in wrapper
    assert '-Variant "cuda"' in wrapper
    assert '-Version "v3.0beta3"' in wrapper

    script = overlay.apply_script_text()
    assert "[System.Security.Cryptography.SHA256]::Create()" in script
    assert "pip freeze" in script
    assert "New-Item -ItemType Directory -Force -Path $backupRoot" in script
    assert "tools\\7z\\7z.exe" in script
    assert "update-dependencies-$Variant.bat" in script

    cuda_deps = overlay.dependency_wrapper_text("v3.0beta3", "cuda")
    assert "--index-url https://pypi.org/simple" in cuda_deps
    assert "https://download.pytorch.org/whl/cu128" in cuda_deps
    assert "https://pypi.nvidia.com" in cuda_deps
    assert "requirements-cuda.txt" in cuda_deps
    assert "--no-build-isolation" in cuda_deps

    rocm_deps = overlay.dependency_wrapper_text("v3.0beta3", "rocm-rdna1-3")
    assert "https://rocm.nightlies.amd.com/whl-multi-arch/" in rocm_deps
    assert "requirements-rocm7.txt" in rocm_deps
    assert "--no-build-isolation" not in rocm_deps
