from __future__ import annotations

import yaml

from scripts.tools.update_portable_default_settings import update_settings


def test_update_settings_overwrites_only_the_three_portable_defaults(tmp_path) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        "Depth Model: ZipDepth-Small\n"
        "Depth Resolution: 336\n"
        "XR Preview Window: true\n"
        "Capture Mode: Window\n",
        encoding="utf-8",
    )

    assert update_settings(settings)
    values = yaml.safe_load(settings.read_text(encoding="utf-8"))
    assert values["Depth Model"] == "Distill-Any-Depth-Base"
    assert values["Depth Resolution"] == 518
    assert values["XR Preview Window"] is False
    assert values["Capture Mode"] == "Window"
    assert not update_settings(settings)
