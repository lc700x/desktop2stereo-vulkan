from __future__ import annotations

import inspect

from gui.builders import GUIBuilderMixin
from gui.config import DEFAULTS
from gui.config_mgr import GUIConfigMixin
from gui.handlers import GUIHandlerMixin


def test_precision_defaults_to_fp16():
    assert DEFAULTS["Precision"] == "FP16"
    assert DEFAULTS["FP16"] is True


def test_gui_builder_uses_precision_dropdown_instead_of_fp16_checkbox():
    source = inspect.getsource(GUIBuilderMixin.build_ui)

    assert 'options=["FP32", "FP16", "FP8", "INT8"]' in source
    assert "self.precision_dd" in source
    assert "on_select=self.on_precision_change" in source
    assert "self.fp16_cb" not in source


def test_gui_persists_precision_and_legacy_fp16_mirror():
    source = inspect.getsource(GUIConfigMixin._collect_config)

    assert '"Precision": precision_value' in source
    assert '"FP16": fp16_value' in source


def test_gui_localizes_precision_label():
    source = inspect.getsource(GUIHandlerMixin.update_ui_texts)

    assert 'self.precision_label.value = t["Precision:"]' in source


def test_int8_precision_prefers_platform_accelerator():
    source = inspect.getsource(GUIHandlerMixin.on_precision_change)

    assert 'precision in {"FP8", "INT8"}' in source
    assert "self.migraphx_cb if devices_module.IS_ROCM else self.tensorrt_cb" in source
