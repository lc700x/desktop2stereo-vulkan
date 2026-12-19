from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

from gui.builders import GUIBuilderMixin
from gui.config import DEFAULTS
from gui.config_mgr import GUIConfigMixin
from gui.handlers import GUIHandlerMixin


def test_precision_defaults_to_auto():
    assert DEFAULTS["Precision"] == "Auto"
    assert DEFAULTS["FP16"] is True


def test_gui_builder_uses_precision_dropdown_instead_of_fp16_checkbox():
    source = inspect.getsource(GUIBuilderMixin.build_ui)

    assert 'options=[PRECISION_AUTO_OPTION, "FP16", "FP32"]' in source
    assert "value=PRECISION_AUTO_OPTION" in source
    assert "self.precision_dd" in source
    assert "on_select=self.on_precision_change" in source
    assert "self.fp16_cb" not in source
    assert "self.precision_label, self.precision_dd" in source
    assert "self.precision_status_dot" in source
    assert source.index("advanced_stereo_row,") < source.index(
        "stereo_row4, precision_row, self.row4a"
    )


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
    assert "devices_module.is_gpu_device_label(self.device_dd.value)" in source
    assert "devices_module.is_rocm_device_label(self.device_dd.value)" in source
    assert "self._update_precision_status_indicator(precision)" in source
    assert "_safe_update(self.precision_status_dot)" in source
    assert 'config["Precision"] = precision' in source
    assert 'config["FP16"] = precision in {"FP16", PRECISION_AUTO_OPTION}' in source


def test_precision_menu_is_capability_driven():
    from gui.precision_probe import main as probe_main

    compute_source = inspect.getsource(GUIHandlerMixin._compute_precision_options)
    probe_source = inspect.getsource(probe_main)
    apply_source = inspect.getsource(GUIHandlerMixin._apply_precision_options)

    assert "subprocess.run" in compute_source
    assert "detect_gpu_profile" in probe_source
    assert "precision_capabilities" in probe_source
    assert 'long_edge=request["long_edge"]' in probe_source
    assert "allow_experimental" not in compute_source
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

    assert "🟢 Recommended" in source
    assert "🟡 Experimental" in source
    assert "🔴 Disabled" in source
    assert "capability.classification == \"Experimental\"" in source
    assert "_precision_speed_hint" in source


def test_precision_status_indicator_reacts_to_selected_capability():
    class FakeGui:
        _update_precision_status_indicator = GUIHandlerMixin._update_precision_status_indicator
        _precision_backend_for_device = GUIHandlerMixin._precision_backend_for_device
        _precision_speed_hint = staticmethod(GUIHandlerMixin._precision_speed_hint)
        _precision_accuracy_hint = staticmethod(GUIHandlerMixin._precision_accuracy_hint)

        def __init__(self):
            self.device_dd = SimpleNamespace(value="CUDA 0: NVIDIA GeForce RTX 5070 Ti")
            self.precision_status_dot = SimpleNamespace(value="", tooltip="")
            self.precision_dd = SimpleNamespace(options=["NVFP4", "FP16", "FP32"])
            self._precision_capability_map = {
                "NVFP4": SimpleNamespace(
                    available=True,
                    classification="Experimental",
                    reason="FPS ratio 0.60 is below 1.10x; normalized MAE 0.0500 exceeds 0.050",
                ),
                "FP16": SimpleNamespace(
                    available=True,
                    classification="Recommended",
                    reason="FP16 is the default production precision.",
                ),
            }

    gui = FakeGui()
    GUIHandlerMixin._update_precision_status_indicator(gui, "NVFP4")
    assert gui.precision_status_dot.value == "🟡 Experimental · 0.60x · 95.00%"

    GUIHandlerMixin._update_precision_status_indicator(gui, "FP16")
    assert gui.precision_status_dot.value == "🟢 Recommended · Baseline"

    GUIHandlerMixin._update_precision_status_indicator(gui, "UNKNOWN")
    assert gui.precision_status_dot.value == "🔴 Disabled"


def test_precision_change_updates_status_dot_immediately():
    class FakeGui:
        _update_precision_status_indicator = GUIHandlerMixin._update_precision_status_indicator
        _precision_backend_for_device = GUIHandlerMixin._precision_backend_for_device
        _precision_speed_hint = staticmethod(GUIHandlerMixin._precision_speed_hint)
        _precision_accuracy_hint = staticmethod(GUIHandlerMixin._precision_accuracy_hint)

        def __init__(self):
            self.precision_dd = SimpleNamespace(value="NVFP4")
            self.device_dd = SimpleNamespace(value="CUDA 0: NVIDIA GeForce RTX 5070 Ti")
            self.tensorrt_cb = SimpleNamespace(visible=False, disabled=False)
            self.precision_status_dot = SimpleNamespace(value="🟢 Recommended", tooltip="")
            self._precision_capability_map = {
                "NVFP4": SimpleNamespace(
                    available=True,
                    classification="Experimental",
                    reason="FPS ratio 0.60 is below 1.10x; normalized MAE 0.0500 exceeds 0.050",
                ),
            }
            self.hot_param_updates = 0

        def _safe_update(self, *_controls):
            return None

        def on_stereo_hot_param_change(self, _event):
            self.hot_param_updates += 1

    gui = FakeGui()
    GUIHandlerMixin.on_precision_change(gui, None)

    assert gui.precision_status_dot.value == "🟡 Experimental · 0.60x · 95.00%"
    assert gui.hot_param_updates == 1


def test_precision_speed_hint_reads_pass_and_failure_reasons():
    passed = SimpleNamespace(reason="FP8 recommended pass: 1.96x FP16 FPS, P95 1.02x, NMAE 0.0004")
    failed = SimpleNamespace(reason="NVFP4 production gate failed: FPS ratio 0.60 is below 1.10x; normalized MAE 0.0500 exceeds 0.050")

    assert GUIHandlerMixin._precision_speed_hint(passed) == " · 1.96x"
    assert GUIHandlerMixin._precision_speed_hint(failed) == " · 0.60x"
    assert GUIHandlerMixin._precision_accuracy_hint(passed) == " · 99.96%"
    assert GUIHandlerMixin._precision_accuracy_hint(failed) == " · 95.00%"
