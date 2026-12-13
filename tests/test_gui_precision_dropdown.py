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
    assert "self.precision_label, self.precision_dd" in source
    assert "self.precision_status_dot" in source
    assert "stereo_row4, precision_row, self.row4a" in source


def test_precision_and_parallel_dropdowns_share_aligned_label_layout():
    build_source = inspect.getsource(GUIBuilderMixin.build_ui)
    align_source = inspect.getsource(GUIBuilderMixin._auto_align_labels)

    assert "precision_label_cell" not in build_source
    assert "parallel_inference_label_cell" not in build_source
    assert "self.parallel_inference_label, self.parallel_inference_dd" in build_source
    assert "self.precision_label, self.precision_dd" in build_source
    assert "self.precision_status_dot" in build_source
    assert "self.depth_separation_label, self.parallel_inference_label," in align_source
    assert "self.precision_label," in align_source
    assert re.search(
        r"self\.precision_dd = CompactDropdown\(.*?width=S\(130\),",
        build_source,
        re.DOTALL,
    )
    assert re.search(
        r"self\.parallel_inference_dd = CompactDropdown\(.*?width=S\(130\),",
        build_source,
        re.DOTALL,
    )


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
    compute_source = inspect.getsource(GUIHandlerMixin._compute_precision_options)
    apply_source = inspect.getsource(GUIHandlerMixin._apply_precision_options)

    assert "detect_gpu_profile" in compute_source
    assert "precision_capabilities" in compute_source
    assert "long_edge=long_edge" in compute_source
    assert "allow_experimental=True" in compute_source
    assert "cap.available" in apply_source
    assert "cap.classification" in apply_source
    assert "self.precision_dd.options = options" in apply_source


def test_precision_refresh_is_deferred_until_after_startup():
    refresh_source = inspect.getsource(GUIHandlerMixin._refresh_precision_options)
    async_source = inspect.getsource(GUIHandlerMixin._refresh_precision_options_async)

    assert "_startup_defer_precision" in refresh_source
    assert "create_task" in refresh_source
    assert "asyncio.to_thread" in async_source


def test_precision_status_indicator_uses_available_testing_disabled_colors():
    source = inspect.getsource(GUIHandlerMixin._update_precision_status_indicator)

    assert 'dot.value = "🟢"' in source
    assert 'dot.value = "🟡"' in source
    assert 'dot.value = "🔴"' in source
    assert 'capability.classification == "Experimental"' in source
