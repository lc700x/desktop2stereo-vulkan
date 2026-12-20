"""Build beta4 Windows Capture runtime updates from the tested Python environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import build_windows_portable as portable

ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = ROOT / "dist" / "windows-portable" / "v3.0beta3"
OUTPUT_ROOT = ROOT / "dist" / "windows-portable" / "v3.0beta4"
BASE_COMMIT = "956a7b820ee3791b5ac7f9466a6e667fbc5c7913"
VERSION = "v3.0beta4"
ARCHIVE_COMPRESSION_ARGS = ("-m0=LZMA2", "-mx=9", "-mmt=on", "-ms=on")
VARIANTS = {
    "cuda": {
        "profile": "cuda",
        "python": ROOT / "src" / "python3_cuda",
        "package": "wc_cuda",
        "requirements": "requirements-cuda.txt",
        "resolved": "cuda",
        "required_version": "0.1.4",
        "old_dist_info": "wc_cuda-0.1.3.dist-info",
    },
    "rocm-rdna1-3": {
        "profile": "rocm",
        "python": ROOT / "src" / "python3",
        "package": "wc_rocm",
        "requirements": "requirements-rocm7.txt",
        "resolved": "rocm-rdna1-3",
        "required_version": "0.1.4",
        "old_dist_info": "wc_rocm-0.1.3.post1.dist-info",
        "expected_arches": [
            "gfx1152", "gfx1151", "gfx1150", "gfx1103", "gfx1102", "gfx1101", "gfx1100",
            "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
            "gfx1010", "gfx1011", "gfx1012",
        ],
    },
    "rocm-gfx1200-gfx1201": {
        "profile": "rocm",
        "python": ROOT / "src" / "python3",
        "package": "wc_rocm",
        "requirements": "requirements-rocm7.txt",
        "resolved": "rocm-gfx1200-gfx1201",
        "required_version": "0.1.4",
        "old_dist_info": "wc_rocm-0.1.3.post1.dist-info",
        "expected_arches": ["gfx1200", "gfx1201"],
    },
}


def canonical_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def dist_info(site_packages: Path, package: str) -> tuple[Path, str]:
    wanted = canonical_name(package)
    candidates = []
    for path in site_packages.glob("*.dist-info"):
        metadata = path / "METADATA"
        if not metadata.is_file():
            continue
        headers = {}
        for line in metadata.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line:
                break
            if ": " in line:
                key, value = line.split(": ", 1)
                headers[key.lower()] = value
        if canonical_name(headers.get("name", "")) == wanted:
            candidates.append((path, headers.get("version", "")))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one {package} dist-info under {site_packages}, found {len(candidates)}")
    return candidates[0]


def requirement_pin(path: Path, package: str) -> str:
    wanted = canonical_name(package)
    matches = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].partition(";")[0].strip()
        match = re.match(r"([A-Za-z0-9_.-]+)\s*==\s*([^\s]+)", line)
        if match and canonical_name(match.group(1)) == wanted:
            matches.append(match.group(2))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one pinned {package} requirement in {path}, found {len(matches)}")
    return matches[0]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def package_files(site_packages: Path, package: str) -> list[Path]:
    package_dir = site_packages / package
    if not package_dir.is_dir():
        raise FileNotFoundError(f"Test environment package is missing: {package_dir}")
    dist_dir, _version = dist_info(site_packages, package.replace("_", "-"))
    result = []
    for directory in (package_dir, dist_dir):
        for path in directory.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix.lower() == ".pyc":
                continue
            if path.name.endswith(".new"):
                continue
            result.append(path)
    return sorted(result)


def copy_payload(source: Path, stage: Path, relative: str) -> None:
    target = stage / Path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_package(site_packages: Path, package: str, stage: Path) -> list[str]:
    dist_dir, version = dist_info(site_packages, package.replace("_", "-"))
    if version != "0.1.4":
        raise RuntimeError(f"Expected tested {package}==0.1.4, found {version}")
    source_package = site_packages / package
    result = []
    for source in package_files(site_packages, package):
        relative_inside = source.relative_to(source_package) if source.is_relative_to(source_package) else source.relative_to(dist_dir)
        root_name = package if source.is_relative_to(source_package) else dist_dir.name
        relative = Path("src/python3/Lib/site-packages") / root_name / relative_inside
        copy_payload(source, stage, relative.as_posix())
        result.append(relative.as_posix())
    return sorted(result)


def copy_file(source: Path, stage: Path, relative: str) -> str:
    copy_payload(source, stage, relative)
    return relative


def update_apply_script() -> str:
    return r'''param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][ValidateSet("cuda", "rocm-rdna1-3", "rocm-gfx1200-gfx1201")][string]$Variant
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Split-Path -Parent $Archive)).Path
$baseManifest = Get-Content -LiteralPath (Join-Path $root 'PORTABLE_MANIFEST.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($baseManifest.source_commit -ne '956a7b820ee3791b5ac7f9466a6e667fbc5c7913') { throw 'This update requires the v3.0beta3 base package.' }
if ($baseManifest.variant -ne $Variant) { throw "Variant mismatch: package is $($baseManifest.variant), update is $Variant." }
$hashPath = "$Archive.sha256"
if (-not (Test-Path -LiteralPath $hashPath -PathType Leaf)) { throw "SHA256 file is missing: $hashPath" }
$expectedHash = ((Get-Content -LiteralPath $hashPath -TotalCount 1) -split '\s+')[0].ToLowerInvariant()
$actualHash = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) { throw "Update SHA256 mismatch: expected $expectedHash, got $actualHash" }
$manifestPath = Join-Path $PSScriptRoot "UPDATE_MANIFEST-$Variant.json"
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.version -ne 'v3.0beta4' -or $manifest.base_source_commit -ne $baseManifest.source_commit) { throw 'Update manifest does not match this base package.' }
if (Test-Path -LiteralPath (Join-Path $root "beta4-update\UPDATE_MANIFEST-$Variant.json")) { throw 'This beta4 update is already applied.' }
$files = Get-Content -LiteralPath (Join-Path $PSScriptRoot "hotfix-files-$Variant.txt") -Encoding UTF8 | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
$backend = if ($Variant -eq 'cuda') { 'wc_cuda' } else { 'wc_rocm' }
$site = Join-Path $root 'src\python3\Lib\site-packages'
$obsoleteDirs = @(Get-ChildItem -LiteralPath $site -Directory -Filter "$backend-*.dist-info" | Where-Object { $_.Name -ne "$backend-0.1.4.dist-info" })
$cacheDir = Join-Path $site "$backend\__pycache__"
$backupFiles = [System.Collections.Generic.List[string]]::new()
foreach ($relative in $files) { $backupFiles.Add($relative) }
foreach ($directory in $obsoleteDirs) {
    Get-ChildItem -LiteralPath $directory.FullName -File -Recurse | ForEach-Object {
        $backupFiles.Add($_.FullName.Substring($root.Length + 1).Replace('\', '/'))
    }
}
if (Test-Path -LiteralPath $cacheDir -PathType Container) {
    Get-ChildItem -LiteralPath $cacheDir -File -Recurse | ForEach-Object {
        $backupFiles.Add($_.FullName.Substring($root.Length + 1).Replace('\', '/'))
    }
}
$backupFiles = @($backupFiles | Sort-Object -Unique)
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path $root "rollback\beta4-wgc-$Variant-$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$missing = @()
foreach ($relative in $backupFiles) {
    $target = Join-Path $root $relative
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        $copy = Join-Path $backup $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $copy) | Out-Null
        Copy-Item -LiteralPath $target -Destination $copy -Force
    } else { $missing += $relative }
}
$backupFiles | Set-Content -LiteralPath (Join-Path $backup 'all-files.txt') -Encoding UTF8
$missing | Set-Content -LiteralPath (Join-Path $backup 'absent-before.txt') -Encoding UTF8
$sevenZip = Join-Path $PSScriptRoot 'tools\7z\7z.exe'
if (-not (Test-Path -LiteralPath $sevenZip -PathType Leaf)) { $sevenZip = (Get-Command 7z.exe -ErrorAction Stop).Source }
& $sevenZip x $Archive "-o$root" -y
if ($LASTEXITCODE -ne 0) { throw "Update extraction failed. Backup: $backup" }
foreach ($directory in $obsoleteDirs) { Remove-Item -LiteralPath $directory.FullName -Recurse -Force }
if (Test-Path -LiteralPath $cacheDir -PathType Container) { Remove-Item -LiteralPath $cacheDir -Recurse -Force }
foreach ($property in $manifest.files.PSObject.Properties) {
    $target = Join-Path $root $property.Name
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { throw "Updated file is missing: $($property.Name). Backup: $backup" }
    $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $property.Value) { throw "Updated file hash mismatch: $($property.Name). Backup: $backup" }
}
Write-Host "Windows Capture update applied. Rollback files: $backup"
'''


def rollback_script() -> str:
    return r'''param([Parameter(Mandatory = $true)][string]$RollbackDirectory, [Parameter(Mandatory = $true)][string]$Variant)
$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath($PSScriptRoot)
$backup = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $RollbackDirectory).Path)
$rollbackRoot = [System.IO.Path]::GetFullPath((Join-Path $root 'rollback')) + [System.IO.Path]::DirectorySeparatorChar
if (-not $backup.StartsWith($rollbackRoot, [System.StringComparison]::OrdinalIgnoreCase)) { throw 'Rollback directory must be under this package root.' }
$files = Get-Content -LiteralPath (Join-Path $backup 'all-files.txt') -Encoding UTF8 | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
$absentPath = Join-Path $backup 'absent-before.txt'
$absent = @()
if (Test-Path -LiteralPath $absentPath) { $absent = Get-Content -LiteralPath $absentPath -Encoding UTF8 }
foreach ($relative in $files) {
    $saved = Join-Path $backup $relative
    $target = Join-Path $root $relative
    if (Test-Path -LiteralPath $saved -PathType Leaf) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $saved -Destination $target -Force
    } elseif ($absent -contains $relative) {
        if (Test-Path -LiteralPath $target -PathType Leaf) { Remove-Item -LiteralPath $target -Force }
    } else { throw "No saved copy for $relative in $backup" }
}
Write-Host "Windows Capture update rolled back from $backup"
'''


def wrapper_text(variant: str, archive_name: str) -> str:
    return "\r\n".join(
        [
            "@echo off",
            "setlocal DisableDelayedExpansion",
            'set "ROOT=%~dp0"',
            'set "PS=%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"',
            f'"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%ROOT%apply-wgc-update.ps1" -Archive "%ROOT%{archive_name}" -Variant "{variant}"',
            "exit /b %errorlevel%",
            "",
        ]
    )


def build_variant(slug: str, spec: dict, args, seven_zip: Path, work_root: Path) -> dict:
    site = spec["python"] / "Lib" / "site-packages"
    package = spec["package"]
    _package_info, package_version = dist_info(site, package.replace("_", "-"))
    if package_version != spec["required_version"]:
        raise RuntimeError(f"{spec['python']} has {package}=={package_version}, expected {spec['required_version']}")
    req_path = ROOT / "src" / "env_install" / spec["requirements"]
    if requirement_pin(req_path, package.replace("_", "-")) != package_version:
        raise RuntimeError(f"{req_path} does not pin {package}=={package_version}")
    common_site = ROOT / "src" / "python3" / "Lib" / "site-packages"
    _common_info, common_version = dist_info(common_site, "windows-capture")
    cuda_common_site = ROOT / "src" / "python3_cuda" / "Lib" / "site-packages"
    _cuda_common_info, cuda_common_version = dist_info(cuda_common_site, "windows-capture")
    common_req = ROOT / "src" / "env_install" / "requirements.txt"
    if common_version != "2.0.0" or cuda_common_version != common_version:
        raise RuntimeError("The tested Python environments must both provide windows-capture==2.0.0")
    if requirement_pin(common_req, "windows-capture") != common_version:
        raise RuntimeError("requirements.txt does not match the tested windows-capture version")

    stage = work_root / slug
    stage.mkdir(parents=True)
    target_files = copy_package(site, package, stage)
    target_files.append(copy_file(common_req, stage, "dependencies/official-requirements/requirements.txt"))
    target_files.append(copy_file(req_path, stage, f"dependencies/official-requirements/{req_path.name}"))
    resolved = BASE_ROOT / "dependencies" / spec["resolved"] / "requirements-resolved.txt"
    if resolved.is_file():
        resolved_version = requirement_pin(resolved, package.replace("_", "-"))
        if resolved_version != package_version:
            raise RuntimeError(f"Existing resolved dependencies disagree with tested {package}: {resolved_version}")
        target_files.append(copy_file(resolved, stage, "dependencies/requirements-resolved.txt"))

    portable_manifest_path = BASE_ROOT / f"PORTABLE_MANIFEST-{slug}.json"
    portable_manifest = json.loads(portable_manifest_path.read_text(encoding="utf-8"))
    if portable_manifest.get("source_commit") != BASE_COMMIT:
        raise RuntimeError(f"Unexpected beta3 source commit in {portable_manifest_path}")
    variant = {"profile": spec["profile"], "expected_arches": spec.get("expected_arches", [])}
    readme_en, readme_zh = portable.readme_text(
        slug,
        variant,
        portable_manifest["model"],
        portable_manifest.get("vc_runtime_dlls", []),
    )
    target_files.append(copy_file(ROOT / "LICENSE", stage, "LICENSE"))
    for name, text in (("README.txt", readme_en), ("使用说明.txt", readme_zh)):
        path = stage / name
        path.write_text(text, encoding="utf-8")
        target_files.append(name)
    for name, text in (
        ("Launch Desktop2Stereo.bat", portable.launcher_text(slug, spec["profile"])),
        ("Launch Desktop2Stereo.vbs", portable.launcher_vbs_text()),
    ):
        path = stage / name
        path.write_text(text, encoding="utf-8", newline="")
        target_files.append(name)

    target_files = sorted(set(target_files))
    file_hashes = {relative: file_hash(stage / Path(relative)) for relative in target_files}
    archive_name = f"Desktop2Stereo-{VERSION}-{slug}-wgc-update.7z"
    manifest = {
        "product": "Desktop2Stereo Windows Capture incremental update",
        "version": VERSION,
        "base_version": "v3.0beta3",
        "base_source_commit": BASE_COMMIT,
        "update_builder_commit": current_commit(),
        "variant": slug,
        "runtime_versions": {
            "windows-capture": common_version,
            package.replace("_", "-"): package_version,
        },
        "base_backend_dist_info": spec["old_dist_info"],
        "tested_python": str(spec["python"].relative_to(ROOT)),
        "requirements_files": ["src/env_install/requirements.txt", f"src/env_install/{spec['requirements']}"],
        "files": file_hashes,
    }
    manifest_name = f"UPDATE_MANIFEST-{slug}.json"
    manifest_path = args.output_root / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_manifest_inside = stage / "beta4-update" / manifest_name
    update_manifest_inside.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_path, update_manifest_inside)
    files_path = args.output_root / f"hotfix-files-{slug}.txt"
    backup_files = sorted([*target_files, f"beta4-update/{manifest_name}"])
    files_path.write_text("\n".join(backup_files) + "\n", encoding="utf-8")
    archive = args.output_root / archive_name
    subprocess.run(
        [str(seven_zip), "a", "-t7z", str(archive), ".", *ARCHIVE_COMPRESSION_ARGS],
        cwd=stage,
        check=True,
    )
    subprocess.run([str(seven_zip), "t", str(archive)], check=True)
    digest = file_hash(archive)
    (args.output_root / f"{archive_name}.sha256").write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
    wrapper = args.output_root / f"apply-wgc-update-{slug}.bat"
    wrapper.write_text(wrapper_text(slug, archive_name), encoding="utf-8", newline="")
    return {
        "variant": slug,
        "archive": archive_name,
        "size_bytes": archive.stat().st_size,
        "sha256": digest,
        "file_count": len(target_files),
        "runtime_versions": manifest["runtime_versions"],
        "manifest": manifest_name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, default=BASE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--7z", dest="seven_zip", type=Path, default=Path(r"C:\Program Files\7-Zip\7z.exe"))
    parser.add_argument("--replace", action="store_true", help="Replace only generated beta4 update artifacts in the output root")
    args = parser.parse_args()
    if args.base_root.resolve() != BASE_ROOT.resolve():
        raise SystemExit("Only the validated v3.0beta3 base root is supported.")
    if not args.seven_zip.is_file():
        raise FileNotFoundError(f"7-Zip not found: {args.seven_zip}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    generated = []
    for slug in VARIANTS:
        archive_name = f"Desktop2Stereo-{VERSION}-{slug}-wgc-update.7z"
        generated.extend(
            (
                archive_name,
                f"{archive_name}.sha256",
                f"UPDATE_MANIFEST-{slug}.json",
                f"hotfix-files-{slug}.txt",
                f"apply-wgc-update-{slug}.bat",
            )
        )
    generated.extend(("README-update.txt", "UPDATE_SHA256SUMS.txt"))
    if any((args.output_root / name).exists() for name in generated):
        if not args.replace:
            raise FileExistsError("A beta4 update archive already exists; pass --replace to replace generated update files.")
        if args.output_root.resolve() != OUTPUT_ROOT.resolve():
            raise SystemExit("--replace is allowed only in the default beta4 output directory.")
        for name in generated:
            (args.output_root / name).unlink(missing_ok=True)
    helper_root = args.output_root / "tools" / "7z"
    helper_root.mkdir(parents=True, exist_ok=True)
    bundled_tools = BASE_ROOT / "tools" / "7z"
    for name in ("7z.exe", "7z.dll", "License.txt", "readme.txt"):
        source = bundled_tools / name
        if not source.is_file():
            raise FileNotFoundError(f"Reusable 7-Zip file is missing: {source}")
        shutil.copy2(source, helper_root / name)
    (args.output_root / "apply-wgc-update.ps1").write_text(update_apply_script(), encoding="utf-8")
    (args.output_root / "rollback-wgc-update.ps1").write_text(rollback_script(), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix=".beta4-wgc-", dir=args.output_root) as temp:
        results = [build_variant(slug, spec, args, args.seven_zip, Path(temp)) for slug, spec in VARIANTS.items()]
    readme = [
        "Desktop2Stereo v3.0beta4 incremental update",
        "",
        "Apply one variant's update files to the root of an extracted v3.0beta3 portable package.",
        "The update brings wc-cuda / wc-rocm to 0.1.4 from the tested python3_cuda / python3 environments.",
        "windows-capture remains 2.0.0; both test environments contain identical files, and requirements.txt already pins 2.0.0.",
        "The CUDA and ROCm requirements files already pin the matching 0.1.4 packages; the current copies are included in the patch.",
        "Run Launch Desktop2Stereo.vbs after applying. Launch Desktop2Stereo.bat remains for console diagnostics.",
        "To apply, copy apply-wgc-update.ps1, rollback-wgc-update.ps1, hotfix-files-<variant>.txt, UPDATE_MANIFEST-<variant>.json, the matching .7z and .sha256, apply-wgc-update-<variant>.bat, and tools/7z into the package root.",
        "A timestamped rollback folder is created before files are replaced.",
        "",
        "Build artifacts:",
        *[
            f"- {item['archive']} | {item['size_bytes']} bytes | SHA256 {item['sha256']} | {item['file_count']} files"
            for item in results
        ],
        "",
    ]
    (args.output_root / "README-update.txt").write_text("\n".join(readme), encoding="utf-8")
    (args.output_root / "UPDATE_SHA256SUMS.txt").write_text(
        "\n".join(f"{item['sha256']}  {item['archive']}" for item in results) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
