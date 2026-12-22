"""Build a Windows Portable incremental ZIP hotfix from committed app changes.

The patch contains only files under ``src/desktop2stereo`` that differ between
the beta4 base commit and the selected HEAD commit. Machine-specific files
(``settings.yaml``, logs, caches, Python environments) are never included.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_COMMIT = "989f4ccff40eaa2e795ae2b0611ad68c4b971d5d"
DEFAULT_VERSION = "v3.0beta4-vertical-curve-hotfix"
SOURCE_PREFIX = "src/desktop2stereo"
EXCLUDED_RELATIVE = {
    f"{SOURCE_PREFIX}/settings.yaml",
}
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", "logs", "runtime-cache"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def changed_files(base_commit: str, head_commit: str) -> tuple[list[str], list[str]]:
    lines = git(
        "diff", "--name-status", base_commit, head_commit, "--", SOURCE_PREFIX
    ).splitlines()
    added_or_modified: list[str] = []
    deleted: list[str] = []
    for line in lines:
        status, relative = line.split("\t", 1)
        relative = relative.replace("\\", "/")
        if relative in EXCLUDED_RELATIVE or any(part in EXCLUDED_PARTS for part in relative.split("/")):
            continue
        if status.startswith("D"):
            deleted.append(relative)
        elif status.startswith(("A", "M", "R", "C", "T")):
            added_or_modified.append(relative)
    return sorted(set(added_or_modified)), sorted(set(deleted))


def read_head_bytes(commit: str, relative: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"{commit}:{relative}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout


def apply_script_text(version: str, archive_name: str) -> str:
    lines = [
        "param(",
        f'    [string]$Version = "{version}"',
        ")",
        "$ErrorActionPreference = 'Stop'",
        "$overlayRoot = $PSScriptRoot",
        "$root = (Resolve-Path -LiteralPath (Split-Path -Parent $overlayRoot)).Path",
        f'$zip = Join-Path $overlayRoot "{archive_name}"',
        "$sumFile = \"$zip.sha256\"",
        "$expected = ((Get-Content -LiteralPath $sumFile -TotalCount 1) -split '\\s+')[0].ToLowerInvariant()",
        "$sha = [System.Security.Cryptography.SHA256]::Create()",
        "$stream = [System.IO.File]::OpenRead($zip)",
        "try { $actual = -join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) } finally { $stream.Dispose(); $sha.Dispose() }",
        "if ($actual -ne $expected) {",
        '    throw "Hotfix ZIP SHA256 mismatch: expected $expected, got $actual."',
        "}",
        "$manifest = Get-Content -LiteralPath (Join-Path $overlayRoot 'PATCH_MANIFEST.json') -Raw | ConvertFrom-Json",
        "$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'",
        "$backupRoot = Join-Path $root (\"rollback\\$Version-$stamp\")",
        "New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null",
        "$pythonExe = Join-Path $root 'src\\python3\\python.exe'",
        "if (Test-Path -LiteralPath $pythonExe -PathType Leaf) {",
        "    & $pythonExe -m pip freeze | Out-File -LiteralPath (Join-Path $backupRoot 'pip-freeze-before.txt') -Encoding utf8",
        "}",
        "$listPath = Join-Path $overlayRoot 'patch-files.txt'",
        "foreach ($relative in (Get-Content -LiteralPath $listPath)) {",
        "    if ([string]::IsNullOrWhiteSpace($relative)) { continue }",
        "    $target = Join-Path $root $relative",
        "    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { continue }",
        "    $backup = Join-Path $backupRoot $relative",
        "    $parent = Split-Path -Parent $backup",
        "    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }",
        "    Copy-Item -LiteralPath $target -Destination $backup -Force",
        "}",
        "Expand-Archive -LiteralPath $zip -DestinationPath $root -Force",
        "foreach ($relative in @($manifest.removed_files)) {",
        "    if ([string]::IsNullOrWhiteSpace($relative)) { continue }",
        "    $target = Join-Path $root $relative",
        "    if (Test-Path -LiteralPath $target -PathType Leaf) { Remove-Item -LiteralPath $target -Force }",
        "}",
        "foreach ($property in $manifest.files.PSObject.Properties) {",
        "    $target = Join-Path $root $property.Name",
        "    $actualFile = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()",
        "    if ($actualFile -ne $property.Value.ToLowerInvariant()) {",
        '        throw "Patched file hash mismatch for $($property.Name); restore from $backupRoot."',
        "    }",
        "}",
        'Write-Host "Hotfix applied. Backup: $backupRoot"',
        "",
    ]
    return "\r\n".join(lines)


def wrapper_text(version: str) -> str:
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0apply-hotfix.ps1" -Version "{version}"',
        "exit /b %errorlevel%",
        "",
    ]
    return "\r\n".join(lines)


def readme_text(version: str, base_commit: str, head_commit: str, file_count: int) -> str:
    return "\n".join([
        "Desktop2Stereo Windows 便携版增量补丁（ZIP）",
        "",
        f"版本：{version}",
        f"基线提交：{base_commit}",
        f"补丁提交：{head_commit}",
        f"应用文件数：{file_count}",
        "适用变体：CUDA / ROCm RDNA1–3 / ROCm gfx1200–gfx1201（共用应用文件，不含 Python 环境和 settings.yaml）",
        "",
        "用法：",
        "1. 将本目录全部文件复制到现有 v3.0beta4 便携版根目录（含 PORTABLE_MANIFEST.json 的目录）。",
        "2. 运行 apply-hotfix.bat（或 PowerShell 执行 apply-hotfix.ps1）。",
        "3. 脚本先校验 ZIP 的 SHA256，备份将被替换的文件与 pip freeze，再用 Expand-Archive 覆盖并逐文件校验哈希。",
        "4. 失败时从 rollback\\<版本>-<时间> 目录恢复。",
        "",
        "补丁包含竖向曲面开关、Veil 边缘颜色与侧壁直线修复、Quad/Cylinder 分离渲染及快速切换防设备丢失修复。",
        "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", default=DEFAULT_BASE_COMMIT)
    parser.add_argument("--head-commit", default="HEAD")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--output-root", type=Path, default=ROOT / "dist" / "windows-portable" / DEFAULT_VERSION)
    args = parser.parse_args()
    head_commit = git("rev-parse", args.head_commit)
    files, removed = changed_files(args.base_commit, head_commit)
    if not files and not removed:
        raise SystemExit("No application files changed; nothing to patch.")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    archive_name = f"Desktop2Stereo-{args.version}.zip"
    archive = output_root / archive_name
    file_hashes: dict[str, str] = {}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for relative in files:
            data = read_head_bytes(head_commit, relative)
            info = zipfile.ZipInfo(relative, date_time=(2026, 12, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, data)
            file_hashes[relative] = hashlib.sha256(data).hexdigest()

    archive_sha256 = sha256_file(archive)
    (output_root / f"{archive_name}.sha256").write_text(
        f"{archive_sha256}  {archive_name}\n", encoding="utf-8"
    )
    manifest = {
        "product": "Desktop2Stereo Windows Portable incremental ZIP hotfix",
        "version": args.version,
        "base_version": "v3.0beta4",
        "base_source_commit": args.base_commit,
        "patch_source_commit": head_commit,
        "archive": archive_name,
        "archive_sha256": archive_sha256,
        "excluded_paths": [
            "src/python3/**",
            "src/desktop2stereo/settings.yaml",
            "src/desktop2stereo/logs/**",
            "**/__pycache__/**",
        ],
        "file_count": len(files),
        "files": file_hashes,
        "removed_files": removed,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_root / "PATCH_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_root / "patch-files.txt").write_text("\n".join([*files, *removed]) + "\n", encoding="utf-8")
    (output_root / "apply-hotfix.ps1").write_text(apply_script_text(args.version, archive_name), encoding="utf-8")
    (output_root / "apply-hotfix.bat").write_text(wrapper_text(args.version), encoding="utf-8", newline="")
    (output_root / "README-增量补丁.txt").write_text(
        readme_text(args.version, args.base_commit, head_commit, len(files)), encoding="utf-8"
    )
    (output_root / "PATCH_SHA256SUMS.txt").write_text(
        "\n".join(f"{digest}  {path}" for path, digest in sorted(file_hashes.items())) + "\n",
        encoding="utf-8",
    )

    release_zip = output_root / f"Desktop2Stereo-{args.version}-package.zip"
    release_files = [
        archive_name,
        f"{archive_name}.sha256",
        "PATCH_MANIFEST.json",
        "PATCH_SHA256SUMS.txt",
        "patch-files.txt",
        "apply-hotfix.ps1",
        "apply-hotfix.bat",
        "README-增量补丁.txt",
    ]
    with zipfile.ZipFile(release_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name in release_files:
            bundle.write(output_root / name, arcname=name)

    print(json.dumps({
        "version": args.version,
        "base_commit": args.base_commit,
        "patch_commit": head_commit,
        "file_count": len(files),
        "removed_count": len(removed),
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha256,
        "package_zip": release_zip.name,
        "package_bytes": release_zip.stat().st_size,
        "package_sha256": sha256_file(release_zip),
        "output_root": str(output_root),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
