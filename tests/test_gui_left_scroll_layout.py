import ast
import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace

import flet as ft
import gui.handlers as gui_handlers
from gui import controls
from gui.builders import ACTION_GAP, COMPONENT_GAP, GUIBuilderMixin
from gui.config import DEFAULTS
from gui.controls import CompactDisplayField, CompactDropdown, S
from gui.handlers import GUIHandlerMixin
from gui.theme import color
from path_config import APP_ROOT

ROOT = Path(__file__).resolve().parents[1]
BUILDERS_SOURCE = APP_ROOT / "gui" / "builders.py"
HANDLERS_SOURCE = APP_ROOT / "gui" / "handlers.py"
GUI_SOURCE = APP_ROOT / "gui" / "gui.py"


def test_left_settings_area_uses_a_bounded_scroll_viewport() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    scroll_start = source.index("self._scroll_area = ft.Column([")
    scroll_end = source.index("self.log_level_dd", scroll_start)
    scroll_source = source[scroll_start:scroll_end]

    assert "scroll=ft.ScrollMode.AUTO" in scroll_source
    # The device group fills the leftover height below the bounded scroll area.
    device_start = source.index("device_group = ft.Container(")
    device_end = source.index("self.device_group = device_group", device_start)
    assert "expand=True" in source[device_start:device_end]


def test_compact_dropdown_setters_tolerate_unattached_flet_controls() -> None:
    dropdown = CompactDropdown(options=["Local Viewer"], value="Local Viewer")

    def fail_update():
        raise AssertionError("Control must be added to the page first")

    dropdown.update = fail_update
    dropdown.value = "RTMP Streamer"
    dropdown.options = ["RTMP Streamer", "Local Viewer"]
    dropdown.set_tooltip("Run mode")

    assert dropdown.value == "RTMP Streamer"
    assert dropdown.options == ["RTMP Streamer", "Local Viewer"]


def test_compact_dropdown_material_highlight_uses_rounded_surface() -> None:
    dropdown = CompactDropdown(options=["Local Viewer"], value="Local Viewer")
    button = dropdown.content
    trigger = button.content

    assert isinstance(button, ft.PopupMenuButton)
    assert button.tooltip == ""
    assert button.theme.hover_color == ft.Colors.TRANSPARENT
    assert button.theme.splash_color == ft.Colors.TRANSPARENT
    assert button.theme.highlight_color == ft.Colors.TRANSPARENT
    assert button.theme.focus_color == ft.Colors.TRANSPARENT
    assert button.clip_behavior == ft.ClipBehavior.HARD_EDGE
    # Older Flet builds rely on the rounded shape and clipped trigger below.
    if "border_radius" in inspect.signature(ft.PopupMenuButton.__init__).parameters:
        assert button.border_radius == dropdown._CORNER_RADIUS
    assert isinstance(button.shape, ft.RoundedRectangleBorder)
    assert button.shape.radius == dropdown._CORNER_RADIUS
    assert isinstance(button.style, ft.ButtonStyle)
    assert isinstance(button.style.shape, ft.RoundedRectangleBorder)
    assert button.style.shape.radius == dropdown._CORNER_RADIUS
    assert button.style.bgcolor == ft.Colors.TRANSPARENT
    assert button.splash_radius == 0
    assert all(
        button.style.overlay_color[state] == ft.Colors.TRANSPARENT
        for state in ft.ControlState
    )
    assert trigger.border_radius == dropdown._CORNER_RADIUS
    assert trigger.clip_behavior == ft.ClipBehavior.HARD_EDGE
    assert trigger.on_hover is not None
    assert trigger.tooltip is None
    assert dropdown.border_radius == dropdown._CORNER_RADIUS
    assert dropdown.bgcolor == ft.Colors.TRANSPARENT
    assert dropdown.clip_behavior == ft.ClipBehavior.HARD_EDGE

    trigger.on_hover(SimpleNamespace(data="true"))
    assert trigger.bgcolor == color("primary_hover_container")
    trigger.on_hover(SimpleNamespace(data="false"))
    assert trigger.bgcolor == color("surface_container_high")

    assert button.menu_padding == S(4)
    option = button.items[0]
    option_surface = option.content
    assert option.height == S(36)
    assert option_surface.border_radius == S(10)
    option_surface.on_hover(SimpleNamespace(data="true"))
    assert option_surface.bgcolor == color("primary_container")
    option_surface.on_hover(SimpleNamespace(data="false"))
    assert option_surface.bgcolor == ft.Colors.TRANSPARENT


def test_compact_dropdown_supports_flet_without_popup_border_radius(monkeypatch) -> None:
    popup_menu_button = ft.PopupMenuButton

    class LegacyPopupMenuButton:
        def __new__(cls, **kwargs):
            if "border_radius" in kwargs:
                raise TypeError("unexpected keyword argument 'border_radius'")
            return popup_menu_button(**kwargs)

    monkeypatch.setattr(controls.ft, "PopupMenuButton", LegacyPopupMenuButton)
    dropdown = CompactDropdown(options=["Local Viewer"], value="Local Viewer")
    button = dropdown.content

    assert isinstance(button, popup_menu_button)
    assert getattr(button, "border_radius", None) is None
    assert button.shape.radius == dropdown._CORNER_RADIUS
    assert button.style.shape.radius == dropdown._CORNER_RADIUS
    assert all(
        button.style.overlay_color[state] == ft.Colors.TRANSPARENT
        for state in ft.ControlState
    )
    assert button.content.border_radius == dropdown._CORNER_RADIUS
    assert button.content.clip_behavior == ft.ClipBehavior.HARD_EDGE


def test_compact_dropdown_update_is_safe_before_page_mount() -> None:
    dropdown = CompactDropdown(options=["Local Viewer"], value="Local Viewer")
    # Flet raises AssertionError for the inherited update() before mounting.
    dropdown.update()


def test_native_window_uses_a_visible_compact_startup_surface() -> None:
    source = GUI_SOURCE.read_text(encoding="utf-8")
    async_main_start = source.index("async def _async_main(page: ft.Page):")
    app_start = source.index("app = Desktop2StereoGUI(page)", async_main_start)
    bootstrap = source[async_main_start:app_start]

    assert "page.window.visible = False" not in bootstrap
    assert "page.window.width = S(520)" in bootstrap
    assert "page.window.height = S(300)" in bootstrap
    assert "ft.ProgressRing" in bootstrap
    assert "Desktop2Stereo is starting..." in bootstrap
    assert "page.update()" in bootstrap
    assert "await asyncio.sleep(0.1)" in bootstrap
    assert bootstrap.index("await asyncio.sleep(0.1)") < bootstrap.index(
        "_write_gui_ready_flag()"
    )


def test_startup_audio_detection_is_deferred_until_after_window_show() -> None:
    source = GUI_SOURCE.read_text(encoding="utf-8")
    setup_start = source.index("async def setup(self):")
    setup_end = source.index("def _signal_gui_ready", setup_start)
    setup_source = source[setup_start:setup_end]

    show_index = setup_source.index("self.page.window.visible = True")
    audio_index = setup_source.index("self.populate_audio_devices_after_startup()")
    assert show_index < audio_index

    handlers = HANDLERS_SOURCE.read_text(encoding="utf-8")
    async_start = handlers.index("async def populate_audio_devices_after_startup")
    async_end = handlers.index("def _populate_audio_generic", async_start)
    assert "await asyncio.to_thread" in handlers[async_start:async_end]


def test_torch_device_detection_is_deferred_until_after_window_show() -> None:
    source = GUI_SOURCE.read_text(encoding="utf-8")
    setup_start = source.index("async def setup(self):")
    setup_end = source.index("def _signal_gui_ready", setup_start)
    setup_source = source[setup_start:setup_end]

    assert "self.populate_devices()" not in setup_source
    show_index = setup_source.index("self.page.window.visible = True")
    device_index = setup_source.index("self.populate_devices_after_startup()")
    assert show_index < device_index

    builders = BUILDERS_SOURCE.read_text(encoding="utf-8")
    build_start = builders.index("def build_ui(self):")
    build_end = builders.index("def _build_streamer_rows", build_start)
    assert "DEVICES.values()" not in builders[build_start:build_end]
    assert 'options=["Detecting compute devices..."]' in builders[build_start:build_end]
    assert "async def populate_devices_after_startup" in builders


def test_action_footer_stays_outside_the_scroll_area() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")

    # Buttons float below the scrollable content instead of scrolling with it.
    assert "scroll_area.controls.append(footer)" not in source
    btn_start = source.index("self._btn_container = ft.Container(")
    btn_end = source.index("self._status_bar_contain", btn_start)
    assert "content=self._btn_bar" in source[btn_start:btn_end]
    column_start = source.index("self._content_with_buttons = ft.Column(")
    column_end = source.index("page.add(self._content_with_buttons)", column_start)
    assert "self._btn_container" in source[column_start:column_end]


def test_action_buttons_use_the_shared_gap_and_right_alignment() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    row_start = source.index("btn_row = ft.Row(")
    row_end = source.index("self._btn_bar =", row_start)

    row_source = source[row_start:row_end]
    assert "spacing=ACTION_GAP" in row_source

    container_start = source.index("self._btn_container = ft.Container(")
    container_end = source.index("self._content_with_buttons", container_start)
    container_source = source[container_start:container_end]
    assert "padding=ft.Padding(S(4), S(1), S(4), S(1))" in container_source
    assert "alignment=ft.alignment.Alignment(1, 0)" in container_source


def test_stop_and_run_buttons_have_matching_widths() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    controls_start = source.index("self.stop_btn = ft.Button(")
    controls_end = source.index("lang_row =", controls_start)
    controls_source = source[controls_start:controls_end]

    assert controls_source.count("width=S(110)") == 2


def test_main_panels_stretch_to_the_page_height() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    root_start = source.index("self._root_row = ft.Row(")
    root_end = source.index("self._status_bar_contain = ft.Container(", root_start)
    root_source = source[root_start:root_end]

    assert "vertical_alignment=ft.CrossAxisAlignment.STRETCH" in root_source


def test_startup_fit_is_not_cancelled_by_an_early_resize_event(monkeypatch) -> None:
    class WindowHarness:
        def __init__(self):
            self.width = 0
            self.update_calls = 0

        def update(self):
            self.update_calls += 1

    class PageHarness:
        def __init__(self):
            self.window = WindowHarness()

    class StartupFitHarness(GUIBuilderMixin):
        def __init__(self):
            self._closed = False
            self._startup_fit_armed = True
            self.fit_calls = 0
            self.page = PageHarness()
            self.run_mode_key = "RTMP Streamer"
            self.log_panel = None

        def _estimate_main_panel_width(self):
            return 513

        def _estimate_window_width(self, main_width=None):
            return 568

        async def _resize_window_after_log_visibility_change(self):
            self.fit_calls += 1
            self.page.window.width = 568

    async def no_wait(_delay):
        return None

    monkeypatch.setattr("gui.builders.asyncio.sleep", no_wait)
    gui = StartupFitHarness()

    asyncio.run(gui._apply_startup_fit())

    assert gui.fit_calls == 2
    assert gui.page.window.update_calls == 1
    assert gui.page.window.width == 568
    assert gui._startup_fit_armed is False


def test_stream_calibration_uses_the_shared_label_and_control_widths() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    align_start = source.index("left_labels = [")
    align_end = source.index("right_labels = [", align_start)
    row_start = source.index("self.stream_calibration_mode_dd = CompactDropdown(")
    row_end = source.index("self.crf_label =", row_start)

    assert "self.stream_calibration_label" in source[align_start:align_end]
    assert source[row_start:row_end].count("width=S(130)") == 2
    row_controls_start = source.index("self.stream_calibration_row = ft.Row(")
    row_controls_end = source.index("self.crf_label =", row_controls_start)
    row_controls = source[row_controls_start:row_controls_end]
    assert row_controls.index("self.stream_calibration_mode_dd") < row_controls.index(
        "self.stream_calibration_btn"
    )
    between = row_controls[
        row_controls.index("self.stream_calibration_mode_dd"):
        row_controls.index("self.stream_calibration_btn")
    ]
    assert "ft.Container(width=S(10))" in between
    assert "self.stream_calibration_status" not in row_controls

    warning_row_start = source.index("self.stream_calibration_warning_row = ft.Row(")
    warning_row_end = source.index("self.stream_calibration_result = ft.Text(", warning_row_start)
    warning_row = source[warning_row_start:warning_row_end]
    assert "[self.stream_calibration_warning]" in warning_row
    assert "ft.Container" not in warning_row

    result_row_start = source.index("self.stream_calibration_result_row = ft.Row(")
    result_row_end = source.index("self.stream_calibration_row = ft.Row(", result_row_start)
    result_row = source[result_row_start:result_row_end]
    assert "[self.stream_calibration_result]" in result_row
    assert "ft.Container" not in result_row


def test_stream_url_field_has_a_bounded_width() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    field_start = source.index("self.stream_url_tf = CompactDisplayField(")
    field_end = source.index("self.preview_btn =", field_start)
    field_source = source[field_start:field_end]

    assert "min_width=S(130)" in field_source
    assert "max_width=S(230)" in field_source


def test_stream_url_updates_while_stream_settings_are_collapsed() -> None:
    source = HANDLERS_SOURCE.read_text(encoding="utf-8")
    start = source.index("def update_stream_url")
    end = source.index("def _on_stream_protocol_change", start)
    handler = source[start:end]

    assert "if not self.stream_container.visible" not in handler
    assert 'self.run_mode_key not in {"MJPEG Streamer", "RTMP Streamer"}' in handler
    assert "self.stream_url_tf.value = self._format_stream_url" in handler


def test_advanced_streaming_exposes_shared_calibration_rows() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    start = source.index("def _get_streamer_row_map")
    end = source.index("\n    # ── data population ──", start)
    row_map = source[start:end]

    assert '"RTMP Streamer": [0, 1, 2, 3, 4, 5, 6, 8]' in row_map
    assert '"MJPEG Streamer": [0]' in row_map
    assert '"GPU Streamer"' not in row_map


def test_manual_stream_bitrate_controls_are_bilingual_and_runtime_bound() -> None:
    builders = BUILDERS_SOURCE.read_text(encoding="utf-8")
    handlers = HANDLERS_SOURCE.read_text(encoding="utf-8")
    process = (APP_ROOT / "gui" / "process.py").read_text(encoding="utf-8")
    runtime = (APP_ROOT / "app_runtime" / "runtime_entry.py").read_text(encoding="utf-8")
    localization = (APP_ROOT / "gui" / "localization.py").read_text(encoding="utf-8")

    assert "self.stream_target_bitrate_slider = ft.Slider(" in builders
    assert "self.stream_peak_bitrate_value = ft.Text(" in builders
    assert "on_select=self._on_stream_calibration_mode_change" in builders
    assert '"Stream Target Bitrate:":' in localization
    assert '"Stream Peak Bitrate:":' in localization
    assert '"tooltip_stream_target_bitrate":' in localization
    assert '"tooltip_stream_peak_bitrate":' in localization
    assert '(self.stream_target_bitrate_slider, "tooltip_stream_target_bitrate")' in handlers
    assert '(self.stream_peak_bitrate_value, "tooltip_stream_peak_bitrate")' in handlers
    config_mgr = (APP_ROOT / "gui" / "config_mgr.py").read_text(encoding="utf-8")
    assert '"Stream Target Bitrate Mbps": stream_target_bitrate,' in config_mgr
    assert "self.stream_target_bitrate_slider.value" in config_mgr
    assert "min(35, int(round(float(self.stream_target_bitrate_slider.value))))" in config_mgr
    assert "automatic_peak_bitrate_mbps(" in config_mgr
    assert 'target_bitrate_mbps=stream_config.target_bitrate_mbps' in runtime
    assert 'peak_bitrate_mbps=stream_config.peak_bitrate_mbps' in runtime
    assert "5 <= target_bitrate <= 35" in process


def test_compact_display_field_adapts_between_minimum_and_maximum_widths() -> None:
    field = CompactDisplayField("short", min_width=S(130), max_width=S(230))
    assert field.width == S(130)

    field.value = "https://example.test/" + "stream/" * 100
    assert field.width == S(230)
    estimator = object.__new__(GUIBuilderMixin)
    assert estimator._estimate_control_width(field) == S(230)


def test_window_height_reserves_the_complete_action_footer() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    estimator_start = source.index("def _estimate_window_height")
    estimator_end = source.index("# ── label alignment", estimator_start)
    estimator_source = source[estimator_start:estimator_end]

    assert "footer_height = S(40)" in estimator_source
    assert "safety_margin = S(0)" in estimator_source
    assert "max_height = S(1040)" in estimator_source


def test_group_height_counts_dynamic_calibration_result_row() -> None:
    estimator = object.__new__(GUIBuilderMixin)
    primary_row = ft.Row([ft.Text("Transmission Profile")])
    result_row = ft.Row([ft.Text("Calibration result")], visible=False)
    group = ft.Container(ft.Column([primary_row, result_row], spacing=S(8)), visible=True)

    height_without_result = estimator._estimate_group_height(group, include_margin=False)
    result_row.visible = True
    height_with_result = estimator._estimate_group_height(group, include_margin=False)

    assert height_with_result - height_without_result == S(34) + S(8)


def test_precision_row_is_above_the_inference_acceleration_rows() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    group_start = source.index("ft.Column([self._depth_stereo_group_heading, row0")
    group_end = source.index("self._build_streamer_rows()", group_start)
    group_source = source[group_start:group_end]

    assert "stereo_row4, precision_row, self.row4a" in group_source
    assert group_source.index("advanced_stereo_row") < group_source.index("precision_row")


def test_depth_group_has_no_reserved_popup_clearance_spacer() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    assert "precision_popup_clearance" not in source
    assert "DROPDOWN_POPUP_CLEARANCE" not in source


def test_sync_advanced_stereo_hides_empty_acceleration_rows(monkeypatch) -> None:
    monkeypatch.setattr(gui_handlers, "OS_NAME", "Windows")
    precision_label = ft.Text("Precision", visible=True)
    precision_row = ft.Row([precision_label, ft.Text("Auto", visible=True)])
    torch_compile = ft.Checkbox(label="torch.compile", visible=True)
    row4a = ft.Row([
        ft.Text("Acceleration:", visible=True),
        ft.Row([torch_compile, ft.Checkbox(label="TensorRT", visible=False)]),
    ])
    row4b = ft.Row([
        ft.Container(width=0),
        ft.Row([
            ft.Checkbox(label="CoreML", visible=False),
            ft.Checkbox(label="OpenVINO", visible=False),
        ]),
    ])
    row4c = ft.Row([
        ft.Text("Core ML Precision", visible=False),
        ft.Text("Auto", visible=False),
    ])
    migraphx = ft.Checkbox(label="MIGraphX", visible=True)
    row4d = ft.Row([
        ft.Container(width=0),
        ft.Row([migraphx, ft.Checkbox(label="Recompile MIGraphX", visible=False)]),
    ])
    gui = SimpleNamespace(
        advanced_stereo_cb=SimpleNamespace(value=True),
        precision_row=precision_row,
        precision_label=precision_label,
        row4a=row4a,
        row4b=row4b,
        row4c=row4c,
        row4d=row4d,
        _advanced_stereo_rows=[precision_row, row4a, row4b, row4c, row4d],
    )

    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)

    assert precision_row.visible is True
    assert row4a.visible is True
    assert row4b.visible is False
    assert row4c.visible is False
    assert row4d.visible is True

    gui.advanced_stereo_cb.value = False
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)
    assert not any(row.visible for row in gui._advanced_stereo_rows)


def test_coreml_rows_follow_advanced_stereo_on_darwin(monkeypatch) -> None:
    monkeypatch.setattr(gui_handlers, "OS_NAME", "Darwin")
    coreml_label = ft.Text("Precision", visible=True)
    coreml_dd = ft.Text("Auto", visible=True)
    coreml_row = ft.Row([coreml_label, coreml_dd])
    toggle_row = ft.Row([ft.Checkbox(label="CoreML", visible=True)])
    hidden_migraphx_row = ft.Row([ft.Checkbox(label="MIGraphX", visible=False)])
    gpu_precision_row = ft.Row([ft.Text("GPU Precision", visible=False)])
    gpu_precision_label = ft.Text("GPU Precision", visible=False)
    gui = SimpleNamespace(
        advanced_stereo_cb=SimpleNamespace(value=True),
        precision_row=gpu_precision_row,
        precision_label=gpu_precision_label,
        row4a=ft.Row([ft.Checkbox(label="torch.compile", visible=False)]),
        row4b=toggle_row,
        row4c=coreml_row,
        row4d=hidden_migraphx_row,
        _advanced_stereo_rows=[gpu_precision_row, toggle_row, coreml_row, hidden_migraphx_row],
    )

    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)

    assert coreml_row.visible is True
    assert hidden_migraphx_row.visible is False

    coreml_label.visible = False
    coreml_dd.visible = False
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)

    assert coreml_row.visible is False

    coreml_label.visible = True
    coreml_dd.visible = True
    gui.advanced_stereo_cb.value = False
    GUIHandlerMixin._sync_advanced_stereo_visibility(gui)

    assert toggle_row.visible is True
    assert coreml_row.visible is False
    assert gpu_precision_row.visible is False


def test_calibration_messages_are_kept_on_one_line() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    warning_start = source.index("self.stream_calibration_warning = ft.Text(")
    result_end = source.index("self.stream_calibration_result_row = ft.Row(", warning_start)
    message_controls = source[warning_start:result_end]

    assert message_controls.count("no_wrap=True") == 2


def test_window_preview_is_an_independent_advanced_checkbox_after_vsync() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    row_start = source.index("self.row6b = ft.Row(")
    row_end = source.index("self.render_policy_label", row_start)
    row_source = source[row_start:row_end]

    assert "self.local_vsync_cb" in row_source
    assert "self.window_preview_cb" in row_source
    assert row_source.index("self.local_vsync_cb") < row_source.index("self.window_preview_cb")


def test_reset_defaults_ship_unified_depth_antialiasing() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")

    # Depth AA defaults to 2 since the unified depth AA presentation work.
    assert DEFAULTS["Anti-aliasing"] == 2
    assert DEFAULTS["Depth Antialias Strength"] == 2.0
    assert DEFAULTS["CRF"] == 23
    assert DEFAULTS["Stream Protocol"] == "WebRTC"
    assert 'options=[v for v in aa_options], value="0"' in source


def test_crf_tooltip_includes_the_recommended_range() -> None:
    source = (APP_ROOT / "gui" / "localization.py").read_text(encoding="utf-8")

    assert '30 Mbps or higher -> CRF 20' in source
    assert '25-29 Mbps -> CRF 23' in source
    assert '30 Mbps 及以上建议 CRF 20' in source
    assert '25-29 Mbps 建议 CRF 23' in source
    assert '低于 19 Mbps 不建议继续提高 CRF' in source


def test_every_stream_parameter_control_has_an_explanatory_tooltip() -> None:
    localization = (APP_ROOT / "gui" / "localization.py").read_text(encoding="utf-8")
    handlers = HANDLERS_SOURCE.read_text(encoding="utf-8")
    tooltip_bindings = {
        "stream_url_tf": "tooltip_stream_url",
        "preview_btn": "tooltip_stream_preview",
        "stream_port_tf": "tooltip_stream_port",
        "render_scale_dd": "tooltip_render_scale",
        "stream_display_fit_dd": "tooltip_stream_fit",
        "stream_proto_dd": "tooltip_stream_proto",
        "stream_key_tf": "tooltip_stream_key",
        "crf_tf": "tooltip_crf",
        "audio_delay_tf": "tooltip_audio_delay",
        "audio_dd": "tooltip_audio",
        "video_backend_dd": "tooltip_video_backend",
        "stream_calibration_mode_dd": "tooltip_stream_calibration_mode",
        "stream_calibration_btn": "tooltip_stream_calibration_start",
        "stream_target_bitrate_slider": "tooltip_stream_target_bitrate",
        "stream_peak_bitrate_value": "tooltip_stream_peak_bitrate",
    }

    for control, tooltip_key in tooltip_bindings.items():
        assert f'(self.{control}, "{tooltip_key}")' in handlers
        assert localization.count(f'"{tooltip_key}":') == 2

    assert "高级网络推流使用 CRF 和码率控制" in localization
    assert "WebRTC 推荐用于低延迟头显浏览器" in localization
    assert "正数延后音频，负数提前音频" in localization


def test_model_and_mode_tooltips_explain_recommendations_and_tradeoffs() -> None:
    localization = (APP_ROOT / "gui" / "localization.py").read_text(encoding="utf-8")

    assert "ZipDepth-Small is the Moonlight XR reference model" in localization
    assert "Other model families remain available" in localization
    assert "ZipDepth-Small 是 Moonlight XR 对齐基准" in localization
    assert "其他模型仍可使用" in localization
    assert "Monitor captures the selected full display" in localization
    assert "屏幕模式捕获选定显示器的完整画面" in localization
    assert "Advanced Network Streaming publishes compressed H.264/H.265" in localization
    assert "高级网络推流：通过 WebRTC/RTSP/RTMP 发布 H.264/H.265" in localization
    assert "Half-SBS packs left/right views" in localization
    assert "Half-SBS：左右眼并排" in localization


def test_run_mode_change_refits_native_window_height() -> None:
    source = HANDLERS_SOURCE.read_text(encoding="utf-8")
    start = source.index("def on_run_mode_change")
    end = source.index("def on_advanced_device_change", start)
    handler = source[start:end]

    assert "self._fit_window_to_content(update=True, resize_window=True)" in handler


def test_advanced_sections_refit_native_window_height() -> None:
    source = HANDLERS_SOURCE.read_text(encoding="utf-8")
    device_start = source.index("def on_advanced_device_change")
    device_end = source.index("def on_render_policy_change", device_start)
    stereo_start = source.index("def on_advanced_stereo_change")
    stereo_end = source.index("def _sync_advanced_stereo_visibility", stereo_start)

    expected = "self._fit_window_to_content(update=True, resize_window=True)"
    assert expected in source[device_start:device_end]
    assert expected in source[stereo_start:stereo_end]


def test_stream_parameters_show_automatically_for_streaming_modes() -> None:
    builders = BUILDERS_SOURCE.read_text(encoding="utf-8")
    handlers = HANDLERS_SOURCE.read_text(encoding="utf-8")
    visibility_start = handlers.index("def _sync_visibility(self):")
    visibility_end = handlers.index("def ", visibility_start + 4)
    visibility = handlers[visibility_start:visibility_end]
    row_map_start = builders.index("def _get_streamer_row_map")
    row_map_end = builders.index("# ── data population ──", row_map_start)
    row_map = builders[row_map_start:row_map_end]

    assert "stream_settings_cb" not in builders
    assert "stream_settings_cb" not in handlers
    assert "on_stream_settings_change" not in handlers
    assert "row_indices = row_map.get(mode, []) if is_streamer else []" in visibility
    assert "self._show_streamer_rows(*row_indices)" in visibility
    assert '"Moonlight Streamer": []' in row_map


def test_reset_defaults_refits_window_to_left_gui_content() -> None:
    source = (APP_ROOT / "gui" / "process.py").read_text(encoding="utf-8")
    reset_start = source.index("def reset_defaults")
    reset_end = source.index("# ── URL actions ──", reset_start)
    reset_source = source[reset_start:reset_end]

    assert "self._fit_window_to_content(update=True, resize_window=True)" in reset_source


def test_display_mode_is_to_the_right_of_headset_model() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    run_row_start = source.index("self.row7a = ft.Row(")
    headset_row_start = source.index("self.xr_headset_row = ft.Row(")
    headset_row_end = source.index("self.row7b = ft.Row(", headset_row_start)
    content_start = source.index("device_content = ft.Column([")
    content_end = source.index("device_group = ft.Container(", content_start)
    content = source[content_start:content_end]

    run_row = source[run_row_start:headset_row_start]
    headset_row = source[headset_row_start:headset_row_end]
    assert "self.display_mode_label" not in run_row
    assert headset_row.index("self.xr_headset_label") < headset_row.index("self.display_mode_label")
    assert headset_row.index("self.xr_headset_dd") < headset_row.index("self.display_mode_dd")
    assert content.index("self.row7a") < content.index("self.xr_headset_row")
    assert content.index("self.xr_headset_row") < content.index("self.row7b")


def test_headset_model_selector_is_only_visible_in_openxr_mode() -> None:
    source = HANDLERS_SOURCE.read_text(encoding="utf-8")
    start = source.index("def _sync_visibility(self):")
    end = source.index("def ", start + 4)
    visibility = source[start:end]

    assert "is_openxr = mode == \"OpenXR Link\"" in visibility
    assert "self.xr_headset_label.visible = is_openxr" in visibility
    assert "self.xr_headset_dd.visible = is_openxr" in visibility
    assert "headset_row_gap.visible = is_openxr" in visibility
    assert "display_mode_gap.visible = is_openxr" in visibility


def test_refresh_button_follows_the_capture_source_dropdown() -> None:
    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    row_start = source.index("row8 = ft.Row(")
    row_end = source.index("# Row 10:", row_start)
    row_source = source[row_start:row_end]

    assert "ft.Container(expand=True)" not in row_source
    assert row_source.index("self.monitor_dd") < row_source.index("self.refresh_btn")
    assert row_source.index("self.window_dd") < row_source.index("self.refresh_btn")


def test_stereo_output_menu_includes_the_captured_display():
    gui = SimpleNamespace(
        monitor_label_to_index={"Input": 1, "Output": 2},
        monitor_dd=SimpleNamespace(value="Input"),
        stereo_monitor_dd=SimpleNamespace(
            value="Input", options=[], update=lambda: None
        ),
        _missing_stereo_output_identity=False,
    )

    GUIBuilderMixin.update_stereo_monitor_menu(gui)

    assert gui.stereo_monitor_dd.options == ["Input", "Output"]
    assert gui.stereo_monitor_dd.value == "Input"


def test_saved_stereo_output_can_match_the_captured_display():
    gui = SimpleNamespace(
        _get_monitor_count=lambda: 2,
        _missing_stereo_output_identity=False,
        monitor_label_to_index={"Input": 1, "Output": 2},
        monitor_dd=SimpleNamespace(value="Input"),
        stereo_monitor_dd=SimpleNamespace(value=""),
        run_mode_key="Local Viewer",
        capture_mode_key="Monitor",
    )

    GUIBuilderMixin._apply_stereo_output(gui, {"Stereo Output": 1})

    assert gui.stereo_monitor_dd.value == "Input"


def test_media_timeline_has_its_own_row_and_volume_shares_transport_row():
    builders = BUILDERS_SOURCE.read_text(encoding="utf-8")
    handlers = HANDLERS_SOURCE.read_text(encoding="utf-8")

    slider_start = builders.index("self.media_seek_slider = make_semantic_slider(")
    position_start = builders.index("self.media_position_text = ft.Text(", slider_start)
    seek_slider = builders[slider_start:position_start]
    seek_start = builders.index("self.media_seek_row = ft.Row(")
    transport_start = builders.index("self.media_transport_row = ft.Row(", seek_start)
    controls_start = builders.index("self.media_controls_row = ft.Container(", transport_start)
    row10_start = builders.index("# Row 10:", controls_start)
    seek = builders[seek_start:transport_start]
    transport = builders[transport_start:controls_start]
    controls = builders[controls_start:row10_start]

    assert "media_position_text" in seek and "media_seek_slider" in seek
    assert "media_seek_slider" not in transport
    assert "media_status_text" in transport and "media_play_btn" in transport
    assert "media_mute_btn" in transport and "media_volume_slider" in transport
    assert "expand=1" in seek_slider and "width=" not in seek_slider
    assert "width=S(110)" in builders[builders.index("self.media_position_text = ft.Text("):seek_start]
    assert "text_align=ft.TextAlign.LEFT" in builders[builders.index("self.media_position_text = ft.Text("):seek_start]
    volume_start = builders.index("self.media_volume_slider = make_semantic_slider(")
    volume_end = builders.index("self.media_status_text = ft.Text(", volume_start)
    volume_slider = builders[volume_start:volume_end]
    assert '"volume"' in volume_slider
    assert 'make_semantic_slider(' in volume_slider
    open_group = builders[
        builders.index("self.media_open_file_btn = ft.Button("):
        builders.index("self.media_open_group = ft.Row(")
    ]
    assert "width=S(170)" in open_group
    assert "self.media_open_folder_btn = ft.Button(" in open_group
    assert "width=S(145)" in open_group
    media_source_group = builders[
        builders.index("self.media_input_file_btn = ft.Button("):
        builders.index("row8 = ft.Row(")
    ]
    assert "width=S(150)" in media_source_group
    assert "width=S(172)" in media_source_group
    assert "ft.Container(width=S(1))" in media_source_group
    assert "spacing=ACTION_GAP" in media_source_group
    assert "media_volume_slider" in transport
    assert 'bgcolor=color("surface")' in controls
    assert 'border_radius=S(ui_radius("control"))' in controls
    assert controls.index("self.media_seek_row") < controls.index("self.media_transport_row")
    assert "media_volume_row" not in builders

    visibility_start = handlers.index("def _sync_capture_mode_visibility(self):")
    visibility_end = handlers.index("def on_capture_mode_change", visibility_start)
    visibility = handlers[visibility_start:visibility_end]
    assert '("media_seek_row", video_controls_visible)' in visibility
    assert '("media_volume_row", video_controls_visible)' not in visibility


def test_capture_source_refresh_gap_preserves_label_alignment_and_mode_visibility() -> None:
    tree = ast.parse(BUILDERS_SOURCE.read_text(encoding="utf-8"))
    assignment = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "row8" for target in node.targets)
    )
    gui = SimpleNamespace(
        capture_mode_dd=CompactDropdown(options=["输入屏幕"], value="输入屏幕", width=S(130)),
        media_input_row=ft.Row([]),
        _capture_mode_spacer=ft.Container(width=S(110)),
        monitor_dd=CompactDropdown(options=["1: D270H 3840x2160"], value="1: D270H 3840x2160"),
        window_dd=CompactDropdown(),
        refresh_btn=ft.Button(content="刷新", width=S(130)),
    )
    gui.window_dd.visible = False
    scope = {
        "self": gui,
        "ft": ft,
        "S": S,
        "ACTION_GAP": ACTION_GAP,
        "COMPONENT_GAP": COMPONENT_GAP,
    }
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(BUILDERS_SOURCE), "exec"), scope)
    row = scope["row8"]
    source_group = row.controls[-1]
    assert row.controls[:-1] == [gui.capture_mode_dd, gui.media_input_row, gui._capture_mode_spacer]
    assert row.spacing == 1
    assert source_group.controls == [gui.monitor_dd, gui.window_dd, gui.refresh_btn]
    assert source_group.spacing == ACTION_GAP
    assert source_group.vertical_alignment == ft.CrossAxisAlignment.CENTER
    assert gui.refresh_btn.width == S(130)
    for monitor_visible, window_visible in ((True, False), (False, True)):
        gui.monitor_dd.visible = monitor_visible
        gui.window_dd.visible = window_visible
        visible_controls = [control for control in source_group.controls if control.visible]
        assert visible_controls[-1] is gui.refresh_btn
        assert len(visible_controls) == 2
    gui.window_dd.visible = gui.refresh_btn.visible = False
    assert not any(control.visible for control in source_group.controls)



def test_media_file_row_sits_between_media_source_and_stereo_output() -> None:
    builders = BUILDERS_SOURCE.read_text(encoding="utf-8")

    assert builders.index("self.row7b, row8, self.media_file_row") < builders.index(
        "self.media_controls_row, self.row6c, self.row9"
    )
    assert "self.media_file_label," in builders
    assert "self.media_path_text," in builders


def test_headset_model_dropdown_auto_sizes_within_a_safe_range() -> None:
    dropdown = CompactDropdown(
        options=["PICO 4 / PICO 4", "Pimax Crystal Super"],
        value="PICO 4 / PICO 4",
        min_width=S(130),
        max_width=S(300),
    )
    compact_width = dropdown._calc_auto_width()
    assert dropdown.width is None
    assert compact_width >= S(130)

    dropdown.value = "Pimax Crystal Super"
    assert dropdown._calc_auto_width() > compact_width
    assert dropdown._calc_auto_width() <= S(300)
    assert dropdown.width is None

    source = BUILDERS_SOURCE.read_text(encoding="utf-8")
    start = source.index("self.xr_headset_dd = CompactDropdown(")
    end = source.index("self.openxr_controls_button =", start)
    headset_source = source[start:end]
    assert "min_width=S(130)" in headset_source
    assert "max_width=S(300)" in headset_source
    row_start = source.index("self.xr_headset_row = ft.Row(")
    row_end = source.index("self.row7b = ft.Row(", row_start)
    row_source = source[row_start:row_end]
    assert row_source.index("self.xr_headset_dd") < row_source.index(
        "self.openxr_controls_button"
    )


def test_capture_mode_dropdown_is_compact_and_keeps_source_group_aligned():
    tree = ast.parse(BUILDERS_SOURCE.read_text(encoding="utf-8"))
    constructor = next(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "capture_mode_dd" for target in node.targets)
    )
    assert not any(keyword.arg == "width" for keyword in constructor.keywords)
    dynamic_width = next(keyword.value for keyword in constructor.keywords if keyword.arg == "dyna_width")
    assert isinstance(dynamic_width, ast.Constant)
    assert dynamic_width.value is True
    assert any(keyword.arg == "dyna_width_gap" for keyword in constructor.keywords)

    align_source = inspect.getsource(GUIBuilderMixin._auto_align_labels)
    assert "self._capture_mode_spacer.width = max(0, target_offset - source_width - 1)" in align_source
    assert "self._safe_update(self._capture_mode_spacer)" in align_source
