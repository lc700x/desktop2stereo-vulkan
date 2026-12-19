from __future__ import annotations

import yaml

from stereo_runtime.hot_reload import StereoHotReloader
from utils.settings import load_settings, read_yaml, resolve_settings_path


def test_missing_settings_file_returns_defaults(tmp_path) -> None:
    missing = tmp_path / "settings.yaml"

    assert read_yaml(str(missing)) == {}
    assert load_settings(str(missing)) == {}


def test_settings_read_override_is_used_for_runtime_settings_only(tmp_path, monkeypatch) -> None:
    runtime_settings = tmp_path / "runtime-settings.yaml"
    runtime_settings.write_text(yaml.safe_dump({"Depth Model": "DepthPro2-L"}), encoding="utf-8")
    explicit_settings = tmp_path / "other.yaml"
    explicit_settings.write_text(yaml.safe_dump({"Depth Model": "ZipDepth-Small"}), encoding="utf-8")
    monkeypatch.setenv("D2S_SETTINGS_READ_PATH", str(runtime_settings))

    assert load_settings("settings.yaml")["Depth Model"] == "DepthPro2-L"
    assert read_yaml(str(tmp_path / "settings.yaml"))["Depth Model"] == "DepthPro2-L"
    assert load_settings(str(explicit_settings))["Depth Model"] == "ZipDepth-Small"
    assert resolve_settings_path("settings.yaml") == str(runtime_settings.resolve())

    monkeypatch.setenv("D2S_HOT_RELOAD_ASYNC_STAT", "0")
    reloader = StereoHotReloader(settings_path=str(tmp_path / "settings.yaml"))
    assert reloader.settings_path == str(runtime_settings.resolve())
