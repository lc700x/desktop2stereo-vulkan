from __future__ import annotations

import inspect
import re

from gui.builders import GUIBuilderMixin
from gui.config import DEFAULTS
from gui.config_mgr import GUIConfigMixin
from gui.handlers import GUIHandlerMixin


def test_precision_defaults_to_fp16():
    assert DEFAULTS["Precision"] == "FP16"
    assert DEFAULTS["FP16"] is True


def test_gui_builder_uses_precision_dropdown_instead_of_fp16_checkbox():
    source = inspect.getsource(GUIBuilderMixin.build_ui)

    assert 'options=["FP16", "FP32"]' in source
    assert "self.precision_dd" in source
    assert "on_select=self.on_precision_change" in source
    assert "self.fp16_cb" not in source
    assert "precision_row = ft.Row([self.precision_label_cell, self.precision_dd]" in source
    assert "stereo_row4, precision_row, self.row4a" in source


def test_precision_dropdown_left_aligns_with_parallel_inference_dropdown():
    source = inspect.getsource(GUIBuilderMixin.build_ui)

    assert re.search(
        r"self\.precision_label_cell = ft\.Container\(.*?width=S\(180\),\s*\)",
        source,
        re.DOTALL,
    )
    assert re.search(
        r"self\.parallel_inference_label_cell = ft\.Container\(.*?width=S\(180\),\s*\)",
        source,
        re.DOTALL,
    )
    assert re.search(
        r"self\.precision_dd = CompactDropdown\(.*?width=S\(130\),",
        source,
        re.DOTALL,
    )
    assert re.search(
        r"self\.parallel_inference_dd = CompactDropdown\(.*?width=S\(130\),",
        source,
        re.DOTALL,
    )
    assert "precision_row = ft.Row([self.precision_label_cell, self.precision_dd], spacing=1)" in source


def test_gui_persists_precision_and_legacy_fp16_mirror():
    source = inspect.getsource(GUIConfigMixin._collect_config)

    assert '"Precision": precision_value' in source
    assert '"FP16": fp16_value' in source


def test_gui_localizes_precision_label():
    source = inspect.getsource(GUIHandlerMixin.update_ui_texts)

    assert 'self.precision_label.value = t["Precision:"]' in source


def test_quantized_precision_prefers_platform_accelerator():
    source = inspect.getsource(GUIHandlerMixin.on_precision_change)

    assert "QUANTIZED_PRECISIONS" in source
    assert "self.migraphx_cb if devices_module.IS_ROCM else self.tensorrt_cb" in source


def test_precision_menu_is_capability_driven():
    source = inspect.getsource(GUIHandlerMixin._refresh_precision_options)

    assert "detect_gpu_profile" in source
    assert "precision_capabilities" in source
    assert "cap.available" in source
    assert "long_edge=long_edge" in source
    assert "cap.classification" in source
    assert "self.precision_dd.options = options" in source
