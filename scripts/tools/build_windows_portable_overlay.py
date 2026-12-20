from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ARCHIVE_COMPRESSION_ARGS = ("-m0=LZMA2", "-mx=9", "-mmt=on", "-ms=on")
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VERSION = "v3.0beta3"
VARIANTS = ("rocm-gfx1200-gfx1201", "rocm-rdna1-3", "cuda")
BACKEND_REQUIREMENTS = {
    "rocm-gfx1200-gfx1201": "requirements-rocm7-9000.txt",
    "rocm-rdna1-3": "requirements-rocm7.txt",
    "cuda": "requirements-cuda.txt",
}
EXCLUDED_TOP_LEVEL = {"runtime-cache", "logs"}
EXCLUDED_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "target",
}
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".log")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_7z(explicit: str | None) -> Path:
    candidates = [
        Path(explicit).expanduser() if explicit else None,
        Path(shutil.which("7z") or "") if shutil.which("7z") else None,
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip" / "7z.exe",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("7-Zip was not found. Pass --7z with the path to 7z.exe.")


def run(command: list[str], *, cwd: Path) -> None:
    printable = subprocess.list2cmdline(command)
    print(f"\n> {printable}", flush=True)
    subprocess.run(command, cwd=cwd, text=True, check=True)


def is_excluded(relative: Path) -> bool:
    parts = relative.parts
    if parts[0] == "src" and len(parts) > 1 and parts[1] == "python3":
        return True
    if parts[0] in EXCLUDED_TOP_LEVEL:
        return True
    if any(part in EXCLUDED_NAMES for part in parts):
        return True
    return relative.name.endswith(EXCLUDED_SUFFIXES)


def overlay_files(stage: Path) -> list[str]:
    if not stage.is_dir():
        raise FileNotFoundError(f"Overlay staging directory is missing: {stage}")
    return sorted(
        path.relative_to(stage).as_posix()
        for path in stage.rglob("*")
        if path.is_file() and not path.is_symlink() and not is_excluded(path.relative_to(stage))
    )


def apply_wrapper_text(version: str, slug: str, archive_name: str) -> str:
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        'set "ROOT=%~sdp0"',
        'set "PS=%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"',
        f'if not exist "%ROOT%{archive_name}" (',
        f'    echo Overlay archive not found: "%ROOT%{archive_name}"',
        "    pause",
        "    exit /b 1",
        ")",
        (
            '"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%ROOT%apply-overlay.ps1" '
            f'-OverlayArchive "%ROOT%{archive_name}" -Variant "{slug}" -Version "{version}"'
        ),
        "exit /b %errorlevel%",
        "",
    ]
    return "\r\n".join(lines)


def apply_script_text() -> str:
    lines = [
        "param(",
        '    [Parameter(Mandatory = $true)][string]$OverlayArchive,',
        '    [Parameter(Mandatory = $true)][string]$Variant,',
        '    [string]$Version = "v3.0beta3"',
        ")",
        "$ErrorActionPreference = 'Stop'",
        "$overlayRoot = $PSScriptRoot",
        "$root = (Resolve-Path -LiteralPath (Split-Path -Parent $OverlayArchive)).Path",
        "$pythonExe = Join-Path $root 'src\\python3\\python.exe'",
        "$manifest = Join-Path $root 'PORTABLE_MANIFEST.json'",
        "if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {",
        '    throw "No portable Python environment under $root; this overlay upgrades an existing package."',
        "}",
        "if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {",
        '    throw "PORTABLE_MANIFEST.json is missing under $root."',
        "}",
        "$sumFile = \"$OverlayArchive.sha256\"",
        "$expected = ((Get-Content -LiteralPath $sumFile -TotalCount 1) -split '\\s+')[0].ToLowerInvariant()",
        "$sha = [System.Security.Cryptography.SHA256]::Create()",
        "$stream = [System.IO.File]::OpenRead($OverlayArchive)",
        "try { $actual = -join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) } finally { $stream.Dispose(); $sha.Dispose() }",
        "if ($actual -ne $expected) {",
        '    throw "Overlay SHA256 mismatch: expected $expected, got $actual."',
        "}",
        "$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'",
        "$backupRoot = Join-Path $root (\"rollback\\$Version-$Variant-$stamp\")",
        "New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null",
        "$freeze = Join-Path $backupRoot 'pip-freeze-before.txt'",
        "& $pythonExe -m pip freeze | Out-File -LiteralPath $freeze -Encoding utf8",
        "$listPath = Join-Path $overlayRoot (\"overlay-files-$Variant.txt\")",
        "if (-not (Test-Path -LiteralPath $listPath -PathType Leaf)) {",
        '    throw "Missing overlay file list: $listPath"',
        "}",
        "foreach ($relative in (Get-Content -LiteralPath $listPath)) {",
        "    if ([string]::IsNullOrWhiteSpace($relative)) { continue }",
        "    $target = Join-Path $root $relative",
        "    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { continue }",
        "    $backup = Join-Path $backupRoot $relative",
        "    $parent = Split-Path -Parent $backup",
        "    if (-not (Test-Path -LiteralPath $parent)) {",
        "        New-Item -ItemType Directory -Force -Path $parent | Out-Null",
        "    }",
        "    Copy-Item -LiteralPath $target -Destination $backup -Force",
        "}",
        "$sevenZip = Join-Path $overlayRoot 'tools\\7z\\7z.exe'",
        "if (-not (Test-Path -LiteralPath $sevenZip -PathType Leaf)) {",
        "    $found = Get-Command 7z.exe -ErrorAction Stop",
        "    $sevenZip = $found.Source",
        "}",
        "& $sevenZip x $OverlayArchive \"-o$root\" -y",
        "if ($LASTEXITCODE -ne 0) {",
        '    throw "Overlay extraction failed with exit code $LASTEXITCODE."',
        "}",
        "$updater = Join-Path $overlayRoot (\"update-dependencies-$Variant.bat\")",
        "& $updater",
        "if ($LASTEXITCODE -ne 0) {",
        '    throw "Dependency update failed; restore files from $backupRoot."',
        "}",
        'Write-Host "Overlay applied. Backup: $backupRoot"',
        "",
    ]
    return "\n".join(lines)


def dependency_wrapper_text(version: str, slug: str) -> str:
    backend = BACKEND_REQUIREMENTS[slug]
    extra = "https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.nvidia.com"
    if slug.startswith("rocm-"):
        extra = "https://rocm.nightlies.amd.com/whl-multi-arch/"
    no_build_isolation = " --no-build-isolation" if slug == "cuda" else ""
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        'set "ROOT=%~sdp0"',
        'set "PY=%ROOT%src\\python3\\python.exe"',
        'set "REQS=%ROOT%dependencies\\official-requirements"',
        'set "CONSTRAINTS=%ROOT%dependencies\\portable-constraints.txt"',
        'set "LOGDIR=%ROOT%logs"',
        'if not exist "%LOGDIR%" mkdir "%LOGDIR%"',
        f'set "LOG=%LOGDIR%\\dependency-update-{version}-{slug}.log"',
        'echo Dependencies for ' + slug + ' > "%LOG%"',
        (
            '"%PY%" -m pip --isolated install --no-cache-dir --prefer-binary --no-warn-script-location '
            '--disable-pip-version-check --upgrade '
            f'--index-url https://pypi.org/simple --extra-index-url {extra} '
            f'-c "%CONSTRAINTS%" -r "%REQS%\\{backend}" >> "%LOG%" 2>&1'
        ),
        "if errorlevel 1 goto :failed",
        (
            '"%PY%" -m pip --isolated install --no-cache-dir --prefer-binary --no-warn-script-location '
            '--disable-pip-version-check --upgrade '
            f'--index-url https://pypi.org/simple --extra-index-url {extra}'
            f'{no_build_isolation} '
            '-c "%CONSTRAINTS%" -r "%REQS%\\requirements.txt" >> "%LOG%" 2>&1'
        ),
        "if errorlevel 1 goto :failed",
        (
            '"%PY%" -c "import flet, timm, yaml, win32api, torch; '
            'print(\'Dependency import check passed\')" >> "%LOG%" 2>&1'
        ),
        "if errorlevel 1 goto :failed",
        'echo Dependency update complete: %LOG%',
        "exit /b 0",
        ":failed",
        'echo Dependency update failed; see %LOG% 1>&2',
        "exit /b 1",
        "",
    ]
    return "\r\n".join(lines)


def readme_text(version: str, variants: list[str]) -> str:
    lines = [
        "Desktop2Stereo Windows Portable 覆盖升级补丁",
        "",
        f"版本：{version}",
        "内容：除 src/python3 之外的全部发行文件；不包含 Python 环境和 GPU 运行时。",
        "",
        "用法：",
        "1. 将本目录全部文件复制到现有 Desktop2Stereo 便携版根目录（含 PORTABLE_MANIFEST.json 的目录）。",
        "2. 运行对应 GPU 变体的 apply-overlay-<变体>.bat。",
        "3. 脚本会先校验 SHA256、备份将被覆盖的文件和 pip freeze，再解压覆盖并更新依赖。",
        "4. 若失败，从 rollback\\<版本>-<变体>-<时间> 目录恢复。",
        "",
        "变体：",
    ]
    lines.extend(f"- {slug}" for slug in variants)
    lines.extend(
        [
            "",
            "每个变体的 .7z 都有同名 .sha256 校验文件；overlay-files-<变体>.txt 列出被覆盖的文件。",
            "tools/7z 中附带 7-Zip 可执行文件及许可证；系统 PATH 中存在 7z.exe 时也可直接使用。",
            "依赖更新使用便携包内置 pip 和官方包源，日志写入 logs/dependency-update-*.log。",
            "",
        ]
    )
    return "\n".join(lines)


def copy_7z_tools(output_root: Path, seven_zip: Path) -> None:
    tools = output_root / "tools" / "7z"
    tools.mkdir(parents=True, exist_ok=True)
    for name in ("7z.exe", "7z.dll", "License.txt", "readme.txt"):
        source = seven_zip.parent / name
        if not source.is_file():
            raise FileNotFoundError(f"7-Zip component is missing: {source}")
        shutil.copy2(source, tools / name)


def build_overlay_variant(
    *,
    slug: str,
    version: str,
    stage: Path,
    output_root: Path,
    work_root: Path,
    seven_zip: Path,
) -> dict[str, Any]:
    source_manifest = json.loads((stage / "PORTABLE_MANIFEST.json").read_text(encoding="utf-8"))
    files = overlay_files(stage)
    archive_name = f"Desktop2Stereo-{version}-{slug}-no-python.7z"
    archive = output_root / archive_name
    archive.unlink(missing_ok=True)

    overlay_stage = work_root / slug
    overlay_stage.mkdir(parents=True, exist_ok=True)
    for relative in files:
        destination = overlay_stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage / relative, destination)

    file_hashes = {relative: sha256_file(stage / relative) for relative in files}
    list_path = work_root / f"overlay-list-{slug}.txt"
    list_path.write_text("\n".join(files) + "\n", encoding="utf-8")
    shutil.copy2(list_path, output_root / f"overlay-files-{slug}.txt")
    run(
        [
            str(seven_zip),
            "a",
            "-t7z",
            str(archive),
            f"@{list_path}",
            *ARCHIVE_COMPRESSION_ARGS,
        ],
        cwd=overlay_stage,
    )
    archive_digest = sha256_file(archive)
    (output_root / f"{archive_name}.sha256").write_text(
        f"{archive_digest}  {archive_name}\n", encoding="utf-8"
    )
    manifest = {
        "product": "Desktop2Stereo Windows Portable no-Python overlay",
        "version": version,
        "build_id": source_manifest["build_id"],
        "source_commit": source_manifest["source_commit"],
        "variant": slug,
        "archive": archive_name,
        "archive_sha256": archive_digest,
        "python_environment": "excluded",
        "excluded_paths": ["src/python3/**", "runtime-cache/**", "logs/**"],
        "file_count": len(files),
        "files": file_hashes,
    }
    (output_root / f"OVERLAY_MANIFEST-{slug}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "slug": slug,
        "archive": archive_name,
        "sha256": archive_digest,
        "size_bytes": archive.stat().st_size,
        "file_count": len(files),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build no-Python overlay patches for Windows Portable packages.")
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--7z", dest="seven_zip")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    return parser.parse_args()


def main() -> int:
    if os.name != "nt":
        raise SystemExit("This builder is only supported on Windows.")
    args = parse_args()
    staging_root = args.staging_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    seven_zip = find_7z(args.seven_zip)
    copy_7z_tools(output_root, seven_zip)
    (output_root / "apply-overlay.ps1").write_text(apply_script_text(), encoding="utf-8")
    (output_root / "README-覆盖补丁.txt").write_text(
        readme_text(args.version, args.variants), encoding="utf-8"
    )

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="d2s-overlay-") as temporary:
        work_root = Path(temporary)
        for slug in args.variants:
            results.append(
                build_overlay_variant(
                    slug=slug,
                    version=args.version,
                    stage=staging_root / slug,
                    output_root=output_root,
                    work_root=work_root,
                    seven_zip=seven_zip,
                )
            )
            (output_root / f"apply-overlay-{slug}.bat").write_text(
                apply_wrapper_text(args.version, slug, results[-1]["archive"]), encoding="utf-8"
            )
            (output_root / f"update-dependencies-{slug}.bat").write_text(
                dependency_wrapper_text(args.version, slug), encoding="utf-8"
            )
    sums = [f'{result["sha256"]}  {result["archive"]}' for result in results]
    (output_root / "OVERLAY_SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print("\nNo-Python overlay patches created:", flush=True)
    for result in results:
        print(
            f'  {result["archive"]} ({result["size_bytes"]:,} bytes, '
            f'{result["file_count"]} files, sha256 {result["sha256"]})',
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
