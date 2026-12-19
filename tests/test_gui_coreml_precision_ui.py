"""Core ML Precision dropdown consistency with the GPU Precision selector.

The GPU "Precision" dropdown (builders.precision_dd) defines the anatomy the
Core ML selector must mirror: CompactDropdown(width=S(130), tooltip,
on_select handler), an emoji status dot (green available / yellow
experimental / red disabled), persistence through _collect_config, and the
shared option vocabulary from gui.config.
"""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

import gui.handlers as handlers
from gui.builders import GUIBuilderMixin
from gui.config import (
    COREML_PRECISION_OPTIONS,
    COREML_PRECISION_TO_SETTING,
    COREML_SETTING_TO_DISPLAY,
    DEFAULTS,
)
from gui.config_mgr import GUIConfigMixin
from gui.handlers import GUIHandlerMixin
from gui.localization import UI_MESSAGES


def test_coreml_precision_defaults_and_shared_vocabulary():
    assert DEFAULTS["Core ML Precision"] == "Auto"
    assert COREML_PRECISION_OPTIONS == ["Auto", "FP32", "INT8", "INT8 Weights"]
    assert COREML_PRECISION_TO_SETTING["FP32"] == "fp32"
    assert COREML_PRECISION_TO_SETTING["INT8"] == "int8"
    assert COREML_PRECISION_TO_SETTING["INT8 Weights"] == "int8-weights"
    assert COREML_SETTING_TO_DISPLAY["off"] == "FP32"
    assert COREML_SETTING_TO_DISPLAY["w8a8"] == "INT8"


def test_coreml_builder_mirrors_precision_dropdown_anatomy():
    build_source = inspect.getsource(GUIBuilderMixin.build_ui)
    precision_source = inspect.getsource(GUIBuilderMixin.build_ui)

    assert "options=COREML_PRECISION_OPTIONS" in build_source
    assert "on_select=self.on_coreml_precision_change" in build_source
    assert "self.coreml_precision_status_dot" in build_source
    assert re.search(
        r"self\.coreml_precision_dd = CompactDropdown\(.*?width=S\(130\),",
        build_source,
        re.DOTALL,
    )
    # The status dot shares the GPU precision dot's color vocabulary.
    assert "green = available, yellow = testing/experimental, red = disabled" in (
        precision_source
    )
    # Regression guard: row4c must actually be mounted in the depth group
    # column — a visible widget that is absent from the layout never renders
    # (this exact omission hid the Core ML Precision row on macOS).
    assert re.search(
        r"self\.row4a,.*?self\.row4b,.*?self\.row4c,.*?"
        r"self\.row4d[,\]].*?\], spacing=ROW_GAP",
        build_source,
        re.DOTALL,
    )


def test_coreml_precision_change_persists_and_updates_status_dot():
    handler_source = inspect.getsource(GUIHandlerMixin.on_coreml_precision_change)
    indicator_source = inspect.getsource(
        GUIHandlerMixin._update_coreml_precision_status_indicator
    )

    assert 'config["Core ML Precision"] = setting' in handler_source
    assert "COREML_PRECISION_TO_SETTING.get" in handler_source
    assert "self._update_coreml_precision_status_indicator(setting)" in handler_source
    assert '"🟢 Available · Baseline"' in indicator_source
    assert '"🟡 Experimental · Quality-gated"' in indicator_source
    assert '"🔴 Disabled"' in indicator_source


def test_coreml_precision_status_indicator_reacts_to_coreml_toggle():
    toggle_source = inspect.getsource(GUIHandlerMixin._on_coreml_toggle)
    visibility_source = inspect.getsource(
        GUIHandlerMixin.update_coreml_visibility_based_on_model
    )

    assert "self.coreml_precision_status_dot.visible" in toggle_source
    assert "self._update_coreml_precision_status_indicator(setting)" in toggle_source
    assert "self.coreml_precision_status_dot.visible" in visibility_source


def test_coreml_precision_restore_uses_shared_vocabulary():
    collect_source = inspect.getsource(GUIConfigMixin._collect_config)

    assert "COREML_PRECISION_TO_SETTING.get" in collect_source


def test_mac_precision_rows_are_hidden_by_default(monkeypatch):
    monkeypatch.setattr(handlers, "OS_NAME", "Darwin")
    precision_row = SimpleNamespace(visible=True)
    coreml_toggle_row = SimpleNamespace(visible=False)
    coreml_precision_row = SimpleNamespace(visible=True)
    gui = SimpleNamespace(
        advanced_stereo_cb=SimpleNamespace(value=False),
        precision_row=precision_row,
        precision_label=SimpleNamespace(visible=False),
        row4b=coreml_toggle_row,
        row4c=coreml_precision_row,
        _advanced_stereo_rows=[precision_row, coreml_toggle_row, coreml_precision_row],
    )

    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert coreml_toggle_row.visible is True
    assert coreml_precision_row.visible is False
    assert precision_row.visible is False

    gui.advanced_stereo_cb.value = True
    gui.precision_label.visible = True
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert coreml_precision_row.visible is True
    assert precision_row.visible is True
    assert UI_MESSAGES["EN"]["Core ML Precision:"] == "Precision:"
    assert UI_MESSAGES["CN"]["Core ML Precision:"] == "精度:"
