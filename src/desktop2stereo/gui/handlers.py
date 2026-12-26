"""GUI Handler Mixin — event handlers, visibility sync, i18n, audio, refresh."""
import os
import asyncio
import json
import logging
import re
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
import flet as ft
from utils import (
    OS_NAME, DEFAULT_PORT, STEREO_MIX_NAMES,
    DISABLE_TRT_KEYWORDS, DISABLE_COREML_KEYWORDS, DISABLE_OPENVINO_KEYWORDS,
    DISABLE_MIGRAPHX_KEYWORDS,
    get_local_ip,
)
from streaming.audio import (
    find_loopback_audio_devices,
    query_ffmpeg_dshow_audio_devices,
    query_ffmpeg_wasapi_audio_devices,
)
from stereo_runtime.render_size import _normalize_render_scale_tier
from stereo_runtime.gpu_capabilities import (
    BACKEND_MIGRAPHX,
    BACKEND_TENSORRT,
    GpuComputeProfile,
    PrecisionCapability,
    recommended_precision_capability,
)
from stereo_runtime.precision import (
    PRECISION_AUTO_OPTION,
    QUANTIZED_PRECISIONS,
    is_auto_precision,
    precision_setting,
)
from streaming.stream_calibration import automatic_peak_bitrate_mbps
from streaming.wasapi_audio import query_soundcard_loopback_devices
from capture.media_browser import is_disc_directory
from utils.run_mode import target_fps_setting_key
from utils.xr_headset_presets import display_to_xr_headset, xr_headset_options, xr_headset_to_display
from xr_viewer.settings_menu import OPENXR_RENDER_SCALE_MAX, OPENXR_RENDER_SCALE_MIN
from . import devices as devices_module
from .capture_sources import (
    get_capture_tool_options, list_windows,
)
from .config import (
    COREML_PRECISION_TO_SETTING,
    DEFAULTS, FAMILY_SIZE_TO_MODEL, FAMILY_TO_SIZES,
    environment_display_label, environment_key_from_label, save_gui_yaml as save_yaml,
    get_environment_model_options, load_environment_display_names,
)
from .controls import FONT_SIZE, S
from .localization import UI_MESSAGES, is_supported_locale
from .theme import build_app_theme
from .paths import BASE_DIR

logger = logging.getLogger(__name__)

_MEDIA_VIDEO_EXTENSIONS = (
    ".avi", ".m2ts", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".mts",
    ".ts", ".vob", ".webm", ".iso",
)
_MEDIA_IMAGE_EXTENSIONS = (
    ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
)


def _control_has_visible_content(ctrl):
    if ctrl is None or getattr(ctrl, "visible", True) is False:
        return False
    if hasattr(ctrl, "content"):
        content = getattr(ctrl, "content", None)
        if content is None:
            return False
        return _control_has_visible_content(content)
    controls = getattr(ctrl, "controls", None)
    if controls is not None:
        return any(_control_has_visible_content(child) for child in controls)
    return True


def _row_has_visible_content(row):
    controls = getattr(row, "controls", None)
    if controls is None:
        return True
    return any(_control_has_visible_content(child) for child in controls)

# A hidden PowerShell process does not naturally own the foreground window.
# PowerShell writes in the console code page (936 on Chinese Windows) while the
# launcher runs Python in UTF-8 mode: a non-ASCII path then failed to decode and
# left stdout as None.
_WINDOWS_PICKER_UTF8_OUTPUT = (
    "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; "
)

# Give common dialogs a tiny transparent top-most owner so Windows activates
# Explorer in front of the Flet GUI instead of behind it.
_WINDOWS_PICKER_OWNER_SETUP = (
    "$owner = New-Object System.Windows.Forms.Form; "
    "$owner.ShowInTaskbar = $false; "
    "$owner.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None; "
    "$owner.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen; "
    "$owner.Size = [System.Drawing.Size]::new(1, 1); "
    "$owner.Opacity = 0; "
    "$owner.TopMost = $true; "
    "$owner.Show(); "
    "$owner.Activate(); "
)


def _apple_script_quote(value: str) -> str:
    escaped = str(value or "").replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _native_media_picker(
    *,
    directory: bool,
    title: str,
    initial_directory: str | None = None,
) -> str | None:
    """Open the operating system file browser without starting another GUI toolkit."""
    initial = str(initial_directory or "").strip()
    if initial and not os.path.isdir(initial):
        initial = os.path.dirname(initial)
    if initial and not os.path.isdir(initial):
        initial = ""

    if OS_NAME == "Darwin" and shutil.which("osascript"):
        chooser = "choose folder" if directory else "choose file"
        location = (
            f" default location POSIX file {_apple_script_quote(initial)}"
            if initial
            else ""
        )
        script = (
            f"POSIX path of ({chooser} with prompt "
            f"{_apple_script_quote(title)}{location})"
        )
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or None

    if OS_NAME == "Windows" and shutil.which("powershell.exe"):
        env = os.environ.copy()
        env["D2S_PICKER_TITLE"] = title
        env["D2S_PICKER_INITIAL_DIRECTORY"] = initial
        if directory:
            script = (
                _WINDOWS_PICKER_UTF8_OUTPUT
                + "Add-Type -AssemblyName System.Windows.Forms; "
                "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$dialog.Description = $env:D2S_PICKER_TITLE; "
                "if ($env:D2S_PICKER_INITIAL_DIRECTORY) { "
                "$dialog.SelectedPath = $env:D2S_PICKER_INITIAL_DIRECTORY }; "
                + _WINDOWS_PICKER_OWNER_SETUP
                + "try { $result = $dialog.ShowDialog($owner); "
                "if ($result -eq [System.Windows.Forms.DialogResult]::OK) { "
                "[Console]::Out.Write($dialog.SelectedPath) } } "
                "finally { $owner.Close(); $owner.Dispose() }"
            )
        else:
            script = (
                _WINDOWS_PICKER_UTF8_OUTPUT
                + "Add-Type -AssemblyName System.Windows.Forms; "
                "$dialog = New-Object System.Windows.Forms.OpenFileDialog; "
                "$dialog.Title = $env:D2S_PICKER_TITLE; "
                "$dialog.Filter = 'Media files|*.*'; "
                "if ($env:D2S_PICKER_INITIAL_DIRECTORY) { "
                "$dialog.InitialDirectory = $env:D2S_PICKER_INITIAL_DIRECTORY }; "
                + _WINDOWS_PICKER_OWNER_SETUP
                + "try { $result = $dialog.ShowDialog($owner); "
                "if ($result -eq [System.Windows.Forms.DialogResult]::OK) { "
                "[Console]::Out.Write($dialog.FileName) } } "
                "finally { $owner.Close(); $owner.Dispose() }"
            )
        result = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-STA",
                "-WindowStyle", "Hidden", "-Command", script,
            ],
            capture_output=True,
            encoding="utf-8",
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
        )
        return result.stdout.strip() or None

    if shutil.which("zenity"):
        command = ["zenity", "--file-selection", "--title", title]
        if directory:
            command.append("--directory")
        if initial:
            command.extend(["--filename", initial + os.sep])
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        return result.stdout.strip() or None

    if shutil.which("kdialog"):
        command = ["kdialog"]
        if directory:
            command.extend(["--getexistingdirectory", initial or os.path.expanduser("~")])
        else:
            command.extend(["--getopenfilename", initial or os.path.expanduser("~")])
        command.extend(["--title", title])
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        return result.stdout.strip() or None
    return None


class GUIHandlerMixin:
    """Mixin providing event handlers, visibility sync, and i18n for Desktop2StereoGUI."""

    # ── locale-dependent converters ──

    def _upscaler_display_options(self):
        t = UI_MESSAGES[self.locale]
        return [t.get("Auto", "Auto"), t.get("Off", "Off")]

    def _upscaler_to_display(self, value):
        value_l = str(value or "").strip().lower()
        if value_l in ("auto", "自动"):
            return UI_MESSAGES[self.locale].get("Off", "Off")
        return UI_MESSAGES[self.locale].get("Off", "Off")

    def _target_fps_to_display(self, value):
        fps = self._parse_int(value, DEFAULTS["Target FPS"])
        if fps <= 0:
            return UI_MESSAGES[self.locale].get("Auto", "Auto")
        return str(fps)

    def _depth_quick_to_display(self, value):
        return UI_MESSAGES[self.locale].get(value, value)

    def _render_policy_options(self):
        t = UI_MESSAGES[self.locale]
        return [t["Native"], t["Scaled"], t["Fixed"], t["Dynamic"]]

    def _render_scale_options(self):
        return ["100%", "85%", "75%", "50%"]

    def _openxr_render_resolution_options(self):
        return ["Auto (Headset)", "50%", "75%", "100%", "124%", "125%", "150%", "175%", "200%", "250%", "300%", "350%", "400%"]

    def _openxr_render_resolution_to_display(self, value):
        if str(value or "").strip().lower() in {
            "auto", "auto (headset)", "headset optimized",
        }:
            return "Auto (Headset)"
        try:
            raw = str(value).strip()
            multiplier = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(value)
        except (TypeError, ValueError):
            multiplier = DEFAULTS["XR Render"]
        percent = int(round(
            max(OPENXR_RENDER_SCALE_MIN, min(OPENXR_RENDER_SCALE_MAX, multiplier))
            * 100.0
        ))
        options = [
            item for item in self._openxr_render_resolution_options()
            if item.endswith("%")
        ]
        return min(options, key=lambda item: abs(int(item[:-1]) - percent))

    def _openxr_render_resolution_is_auto(self, value):
        return str(value or "").strip().lower() in {
            "auto", "auto (headset)", "headset optimized",
        }

    def _display_to_openxr_render_resolution(self, value):
        try:
            return max(
                OPENXR_RENDER_SCALE_MIN,
                min(
                    OPENXR_RENDER_SCALE_MAX,
                    float(str(value).rstrip("%")) / 100.0,
                ),
            )
        except (TypeError, ValueError):
            return DEFAULTS["XR Render"]

    def _render_scale_to_display(self, value):
        return self._normalize_render_scale_tier(value)

    def _display_to_render_scale(self, value):
        return self._normalize_render_scale_tier(value)

    def _normalize_render_scale_tier(self, value):
        return _normalize_render_scale_tier(value)

    def _render_policy_to_display(self, value):
        return UI_MESSAGES[self.locale].get("Scaled", "Scaled")

    def _display_to_render_policy(self, value):
        return "scaled"

    def _update_render_size_control_visibility(self, show_render_size):
        self.row6d.visible = show_render_size
        self.row6e.visible = False
        self.row6f.visible = False
        self.row6g.visible = False
        for ctrl in [self.render_policy_label, self.render_policy_dd]:
            ctrl.visible = False
        for ctrl in [self.render_scale_label, self.render_scale_dd]:
            ctrl.visible = show_render_size
        for ctrl in [self.render_fixed_label, self.render_fixed_dd]:
            ctrl.visible = False
        for ctrl in [self.render_max_pixels_label, self.render_max_pixels_dd]:
            ctrl.visible = False
        for ctrl in [self.render_min_dimension_label, self.render_min_dimension_dd]:
            ctrl.visible = False
        for ctrl in [self.render_align_label, self.render_align_dd]:
            ctrl.visible = show_render_size
        self.openxr_render_resolution_label.visible = False
        self.openxr_render_resolution_dd.visible = False

    def _preset_to_display(self, value):
        mapping = {
            "auto": "Cinema", "cinema": "Cinema",
            "traditional_fastest": "Traditional / Fastest",
            "game_low_latency": "Game / Low Latency",
            "still_image_hq": "Image  / High Quality",
            "debug_export": "Cinema",
        }
        key = mapping.get(str(value or "cinema").strip().lower(), "Cinema")
        return UI_MESSAGES[self.locale].get(key, key) if hasattr(self, "locale") else key

    # ── model handlers ──

    def on_model_family_change(self, e):
        family = e.control.value
        sizes = FAMILY_TO_SIZES.get(family, [])
        self.model_size_dd.options = [s for s in sizes]
        self.model_size_dd.value = sizes[0] if sizes else ""
        self.model_size_dd.update()
        self._on_model_changed()

    def on_model_size_change(self, e):
        self._on_model_changed()

    @property
    def current_model_name(self):
        family = self.depth_model_dd.value
        size = self.model_size_dd.value
        return FAMILY_SIZE_TO_MODEL.get((family, size), family if not size else f"{family}-{size}")

    def _on_model_changed(self):
        model = self.current_model_name
        self._config["Depth Model"] = model
        self._last_applied_model_name = model
        self.update_depth_resolution_options(model)
        self._config["Depth Resolution"] = self._parse_int(
            getattr(getattr(self, "depth_res_dd", None), "value", None),
            DEFAULTS["Depth Resolution"],
        )
        self.auto_enable_optimizers_based_on_device()
        if devices_module.is_gpu_device_label(self.device_dd.value):
            if devices_module.is_rocm_device_label(self.device_dd.value):
                self.update_migraphx_visibility_based_on_model(model)
            else:
                self.update_tensorrt_visibility_based_on_model(model)
        elif "MPS" in self.device_dd.value:
            self.update_coreml_visibility_based_on_model(model)
        elif "XPU" in self.device_dd.value:
            self.update_openvino_visibility_based_on_model(model)
        self._refresh_precision_options()
        self._fit_window_to_content()
        if (
            not getattr(self, "_startup_defer_devices", False)
            and hasattr(self, "_schedule_stereo_hot_save")
        ):
            self._schedule_stereo_hot_save()

    def on_depth_resolution_change(self, e=None):
        self._config["Depth Resolution"] = self._parse_int(
            getattr(getattr(self, "depth_res_dd", None), "value", None),
            DEFAULTS["Depth Resolution"],
        )
        self._refresh_precision_options()
        if hasattr(self, "_schedule_stereo_hot_save"):
            self._schedule_stereo_hot_save()

    def on_download_model(self, e=None):
        """Download the selected model without starting the pipeline."""
        t = UI_MESSAGES[self.locale]
        if getattr(self, "_model_download_running", False):
            self.set_status(t["A model download is already in progress"])
            return
        if self._starting or (self.process and self.process.returncode is None):
            self.set_status(t["Stop the running pipeline before downloading a model"])
            return
        model = self.current_model_name
        self._begin_model_download(model)

    def _begin_model_download(self, model, token=None):
        t = UI_MESSAGES[self.locale]
        self._model_download_running = True
        self.download_model_btn.disabled = True
        self.download_model_btn.content.value = t["Downloading"]
        self.run_btn.disabled = True
        self._set_log_panel_visible(True)
        self._update_download_progress({
            "desc": f"{t['Downloading model']}: {model}",
            "percent": None,
            "downloaded": "",
            "size": "",
            "speed": "",
            "eta": "",
        })
        self.set_status(f"{t['Downloading model']}: {model}")
        self._safe_update(
            self.download_model_btn,
            self.run_btn,
            self.download_progress_panel,
        )
        self._model_download_task = asyncio.create_task(
            self._download_model_async(model, token=token)
        )

    async def _download_model_async(self, model, *, token=None):
        from .model_download import download_model_to_gui_cache, resolve_model_spec

        t = UI_MESSAGES[self.locale]
        spec = None
        try:
            spec = resolve_model_spec(model)
            path = await asyncio.to_thread(
                download_model_to_gui_cache,
                model,
                token=token,
            )
            logger.info("Model download complete: %s -> %s", model, path)
            self.set_status(f"{t['Model download complete']}: {model}")
            self._update_download_progress({
                "desc": f"{t['Model download complete']}: {model}",
                "percent": 100.0,
                "downloaded": "",
                "size": "",
                "speed": "",
                "eta": "",
            })
            self._safe_update(self.download_progress_panel)
        except Exception as exc:
            needs_token = token is None and (
                bool(spec and spec.research_only)
                or self._looks_like_hf_authorization_error(exc)
            )
            if needs_token:
                logger.warning("Hugging Face authorization required for %s", model)
            else:
                logger.exception("Model download failed for %s", model)
            self.set_status(f"{t['Model download failed']}: {model}")
            self._update_download_progress({
                "desc": f"{t['Model download failed']}: {model}",
                "percent": 0.0,
                "downloaded": "",
                "size": "",
                "speed": "",
                "eta": "",
                "state": "failed",
            })
            self._safe_update(self.download_progress_panel)
            if needs_token:
                self._prompt_model_download_token(model)
            else:
                self._show_model_download_error(model, exc)
        finally:
            self._model_download_running = False
            self._model_download_task = None
            self.download_model_btn.disabled = False
            self.download_model_btn.content.value = t["Download Model"]
            self.run_btn.disabled = bool(
                self._starting or (self.process and self.process.returncode is None)
            )
            self._safe_update(self.download_model_btn, self.run_btn)

    @staticmethod
    def _looks_like_hf_authorization_error(exc):
        text = str(exc).casefold()
        return any(
            marker in text
            for marker in (
                "401",
                "403",
                "gated",
                "authentication",
                "authorization",
                "forbidden",
                "token",
                "unauthorized",
            )
        )

    def _prompt_model_download_token(self, model):
        from .model_download import resolve_model_spec

        t = UI_MESSAGES[self.locale]
        spec = resolve_model_spec(model)
        token_field = ft.TextField(
            label=t["Hugging Face token"],
            password=True,
            can_reveal_password=True,
            autofocus=True,
            width=S(460),
        )
        validation_text = ft.Text("", color=ft.Colors.RED, size=11)

        def open_model_page(_event):
            webbrowser.open(f"https://huggingface.co/{spec.model_id}")

        def submit(_event):
            token = str(token_field.value or "").strip()
            if not token:
                validation_text.value = t["Enter a Hugging Face token or cancel"]
                self._safe_update(validation_text)
                return
            self.page.pop_dialog()
            self._begin_model_download(model, token=token)

        def dismiss(_event):
            self.page.pop_dialog()
            self.set_status(t["Model download canceled"])

        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(t["Hugging Face access required"]),
            content=ft.Column(
                [
                    ft.Text(
                        t["This model is gated. Enter a token approved by the repository owner."]
                    ),
                    ft.Text(
                        t["The token is used only for this download and is not saved."],
                        size=11,
                        color=ft.Colors.GREY,
                    ),
                    token_field,
                    validation_text,
                ],
                tight=True,
                spacing=8,
            ),
            actions=[
                ft.TextButton(t["Open model page"], on_click=open_model_page),
                ft.TextButton(t["Cancel"], on_click=dismiss),
                ft.Button(t["Use token and download"], on_click=submit),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dialog)

    def _show_model_download_error(self, model, exc):
        t = UI_MESSAGES[self.locale]
        detail = str(exc).strip()
        if len(detail) > 900:
            detail = detail[:897] + "..."
        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(t["Model download failed"]),
            content=ft.Text(f"{model}\n\n{detail}" if detail else model, selectable=True),
            actions=[
                ft.Button(
                    t["Close"],
                    on_click=lambda _event: self.page.pop_dialog(),
                ),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dialog)

    # ── device / accelerator handlers ──

    def on_device_change(self, e):
        if getattr(self, "_startup_defer_devices", False):
            return
        device_label = e.control.value if e else self.device_dd.value
        self._config["Computing Device"] = self.device_label_to_index.get(device_label, 0)
        if OS_NAME in ("Windows", "Darwin"):
            new_opts = get_capture_tool_options(device_label)
            self.capture_tool_dd.options = [o for o in new_opts]
            saved_capture_tool = self._config.get(
                "Capture Tool", DEFAULTS["Capture Tool"]
            )
            if saved_capture_tool in new_opts:
                self.capture_tool_dd.value = saved_capture_tool
            elif saved_capture_tool in ("", "none", None):
                # Auto selection follows the detected device-specific order.
                self.capture_tool_dd.value = new_opts[0]
            elif self.capture_tool_dd.value not in new_opts:
                self.capture_tool_dd.value = new_opts[0]
            self.capture_tool_dd.update()
        self._update_accelerator_visibility(device_label)
        self._sync_moonlight_encoder_options()
        self._sync_nvfruc_visibility(device_label)
        self._sync_lsfg_visibility()
        self.auto_enable_optimizers_based_on_device()
        self._refresh_precision_options()
        self._fit_window_to_content()

    def _sync_nvfruc_visibility(self, device_label=None):
        device_label = device_label if device_label is not None else self.device_dd.value
        is_nvidia_cuda = (
            OS_NAME == "Windows"
            and devices_module.is_gpu_device_label(device_label)
            and not devices_module.is_rocm_device_label(device_label)
        )
        self.lossless_cb.visible = is_nvidia_cuda
        self.lossless_cb.disabled = not is_nvidia_cuda

    def _sync_lsfg_visibility(self):
        self.lsfg_cb.visible = (
            OS_NAME in {"Windows", "Darwin"}
            and self.run_mode_key == "Local Viewer"
        )
        self.lsfg_cb.disabled = False
        tooltip_key = "tooltip_lsfg_macos" if OS_NAME == "Darwin" else "tooltip_lsfg"
        self.lsfg_cb.tooltip = UI_MESSAGES[self.locale].get(
            tooltip_key, UI_MESSAGES[self.locale]["tooltip_lsfg"]
        )

    def _update_accelerator_visibility(self, device_label):
        cuda = devices_module.is_gpu_device_label(device_label)
        rocm = devices_module.is_rocm_device_label(device_label)
        dml = "DirectML" in device_label
        mps = "MPS" in device_label
        xpu = "XPU" in device_label
        other = not (cuda or dml or mps or xpu)
        self.torch_compile_cb.visible = cuda
        self.tensorrt_cb.visible = cuda and not rocm
        self.tensorrt_cb.disabled = False
        self.recompile_trt_cb.visible = self.tensorrt_cb.value if self.tensorrt_cb.visible else False
        self.migraphx_cb.visible = rocm
        self.migraphx_cb.disabled = False
        self.recompile_migraphx_cb.visible = self.migraphx_cb.value if self.migraphx_cb.visible else False
        self.coreml_cb.visible = mps
        self.coreml_cb.disabled = False
        self.recompile_coreml_cb.visible = self.coreml_cb.value if self.coreml_cb.visible else False
        self.openvino_cb.visible = xpu
        self.openvino_cb.disabled = False
        self.recompile_openvino_cb.visible = self.openvino_cb.value if self.openvino_cb.visible else False
        precision_visible = cuda or xpu
        self.precision_label.visible = precision_visible
        if hasattr(self, "precision_label_cell"):
            self.precision_label_cell.visible = precision_visible
        self.precision_dd.visible = precision_visible
        if hasattr(self, "precision_status_dot"):
            # The GPU Precision selector is CUDA/XPU-only; on MPS the dot must
            # hide with its dropdown instead of lingering as an orphan.
            self.precision_status_dot.visible = precision_visible
        if hasattr(self, "precision_row"):
            # The GPU Precision row is available only with Advanced Stereo
            # enabled and a device that supports the GPU precision selector.
            advanced = bool(
                getattr(self, "advanced_stereo_cb", None)
                and self.advanced_stereo_cb.value
            )
            self.precision_row.visible = precision_visible and advanced
        self.acceleration_label.visible = not (dml or other)
        is_windows_or_mac = OS_NAME in ("Windows", "Darwin")
        capture_tool_visible = (
            is_windows_or_mac
            and str(getattr(self, "capture_mode_key", "")) != "File"
        )
        self.capture_tool_label.visible = capture_tool_visible
        self.capture_tool_dd.visible = capture_tool_visible
        if dml or other:
            self.torch_compile_cb.visible = False
            self.tensorrt_cb.visible = False
            self.recompile_trt_cb.visible = False
            self.migraphx_cb.visible = False
            self.recompile_migraphx_cb.visible = False
            self.coreml_cb.visible = False
            self.recompile_coreml_cb.visible = False
            self.openvino_cb.visible = False
            self.recompile_openvino_cb.visible = False
        current_model = self.current_model_name
        if cuda:
            if rocm:
                self.update_migraphx_visibility_based_on_model(current_model)
            else:
                self.update_tensorrt_visibility_based_on_model(current_model)
        if mps:
            self.update_coreml_visibility_based_on_model(current_model)
        if xpu:
            self.update_openvino_visibility_based_on_model(current_model)
        self._sync_advanced_stereo_visibility()

    def on_precision_change(self, e):
        raw = str(self.precision_dd.value or "").strip()
        auto = is_auto_precision(raw)
        precision = PRECISION_AUTO_OPTION if auto else raw.upper()
        config = getattr(self, "_config", None)
        if isinstance(config, dict):
            config["Precision"] = precision
            # Auto falls back to the FP16 production default on legacy
            # runtimes that do not understand the Auto keyword.
            config["FP16"] = precision in {"FP16", PRECISION_AUTO_OPTION}
        quantized_settings = {
            precision_setting(mode) for mode in QUANTIZED_PRECISIONS
        }
        resolved_precision = (
            str(getattr(self, "_precision_recommended_setting", "") or "").upper()
            if auto
            else precision
        )
        if resolved_precision in quantized_settings and devices_module.is_gpu_device_label(self.device_dd.value):
            active_cb = self.migraphx_cb if devices_module.is_rocm_device_label(self.device_dd.value) else self.tensorrt_cb
            if active_cb.visible and not active_cb.disabled:
                active_cb.value = True
                if devices_module.is_rocm_device_label(self.device_dd.value):
                    self._on_migraphx_toggle(None)
                else:
                    self._on_trt_toggle(None)
        self._update_precision_status_indicator(precision)
        self._safe_update(self.precision_status_dot)
        self.on_stereo_hot_param_change(e)

    def _precision_backend_for_device(self, device_label=None):
        device_label = device_label or self.device_dd.value or ""
        if not devices_module.is_gpu_device_label(device_label):
            return None
        if devices_module.is_rocm_device_label(device_label):
            return BACKEND_MIGRAPHX
        return BACKEND_TENSORRT

    def _precision_request_key(self):
        device_label = self.device_dd.value or ""
        backend = self._precision_backend_for_device(device_label)
        device_index = self.device_label_to_index.get(device_label, 0)
        device_info = devices_module.DEVICES.get(device_index) or {}
        device = device_info.get("Computing Device")
        try:
            long_edge = int(str(getattr(self, "depth_res_dd", None).value or "").strip())
        except (TypeError, ValueError, AttributeError):
            long_edge = None
        return (device_label, device_index, device, backend, self.current_model_name, long_edge)

    def _refresh_precision_options(self):
        """Refresh precision capabilities without blocking the Flet event loop."""
        if not hasattr(self, "precision_dd"):
            return
        if getattr(self, "_startup_defer_precision", False):
            return
        if getattr(self, "_startup_defer_devices", False):
            return
        loop = getattr(self, "_loop", None)
        if loop is None or loop.is_closed():
            return
        self._precision_requested_key = self._precision_request_key()
        task = getattr(self, "_precision_refresh_task", None)
        if task is not None and not task.done():
            return
        self._precision_refresh_task = loop.create_task(
            self._refresh_precision_options_async()
        )

    async def _refresh_precision_options_async(self):
        try:
            while True:
                request = self._precision_requested_key
                if request is None:
                    return
                cached = self._precision_refresh_cache.get(request)
                if cached is None:
                    # Let the first frame and window fit settle before importing
                    # TensorRT/ModelOpt and probing optional accelerator runtimes.
                    await asyncio.sleep(0.05)
                    cached = await asyncio.to_thread(
                        self._compute_precision_options,
                        request,
                    )
                    self._precision_refresh_cache[request] = cached
                if request != self._precision_requested_key:
                    continue
                self._apply_precision_options(cached)
                return
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - surface probe failures without killing the GUI
            if getattr(self, "_closed", False):
                return
            self._apply_precision_options((None, None, f"{type(exc).__name__}: {exc}"))
        finally:
            self._precision_refresh_task = None

    def _compute_precision_options(self, request):
        _device_label, device_index, device, backend, model_name, long_edge = request
        try:
            # Native accelerator imports may hold the GIL even on a worker
            # thread. Keep them out of the process handling Flet events.
            payload = json.dumps({
                "device": str(device) if device is not None else None,
                "device_index": device_index,
                "backend": backend,
                "model_name": model_name,
                "long_edge": long_edge,
            })
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("precision_probe.py")), payload],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if OS_NAME == "Windows" else 0,
            )
            result = json.loads(completed.stdout)
            profile_data = result["profile"]
            profile_data["hardware_precisions"] = tuple(profile_data["hardware_precisions"])
            profile_data["notes"] = tuple(profile_data["notes"])
            profile = GpuComputeProfile(**profile_data)
            capabilities = tuple(PrecisionCapability(**cap) for cap in result["capabilities"])
            return profile, capabilities, None
        except Exception as exc:  # noqa: BLE001 - probe failures are reported to the UI
            return None, None, f"{type(exc).__name__}: {exc}"

    def _apply_precision_options(self, result):
        if getattr(self, "_closed", False) or not hasattr(self, "precision_dd"):
            return
        profile, capabilities, error = result
        if error or capabilities is None:
            options = [PRECISION_AUTO_OPTION, "FP16", "FP32"]
            available = [
                f"{PRECISION_AUTO_OPTION} [Recommended -> FP16]",
                "FP16 [Recommended]",
                "FP32 [Compatibility]",
            ]
            hidden = [f"capability probe failed: {error or 'unknown error'}"]
            self._gpu_compute_profile = None
            self._precision_capability_map = {}
            self._precision_recommended_setting = "FP16"
        else:
            recommended = recommended_precision_capability(capabilities)
            recommended_setting = (
                recommended.setting if recommended is not None else "FP16"
            )
            options = [
                PRECISION_AUTO_OPTION,
                *[cap.setting for cap in capabilities if cap.available],
            ]
            if len(options) == 1:
                options.append("FP16")
            available = [
                f"{PRECISION_AUTO_OPTION} [Recommended -> {recommended_setting}]"
            ] + [
                f"{cap.setting} [{cap.classification}]"
                for cap in capabilities
                if cap.available
            ]
            hidden = [
                f"{cap.setting}: {cap.reason}"
                for cap in capabilities
                if not cap.available and cap.mode != "fp32"
            ]
            self._gpu_compute_profile = profile
            self._precision_capability_map = {
                cap.setting: cap for cap in capabilities
            }
            self._precision_recommended_setting = recommended_setting
        raw_current = str(self.precision_dd.value or "").strip()
        current = (
            PRECISION_AUTO_OPTION if is_auto_precision(raw_current) else raw_current.upper()
        )
        if current not in options:
            if "FP16" in options:
                current = "FP16"
            elif "FP32" in options:
                current = "FP32"
            else:
                current = options[0]
        tooltip_parts = []
        if profile is not None:
            tooltip_parts.append(
                f"GPU: {profile.vendor.upper()} {profile.architecture} ({profile.arch_token})"
            )
            tooltip_parts.append(f"Backend: {self._precision_backend_for_device() or 'GPU'}")
        tooltip_parts.append(
            f"{PRECISION_AUTO_OPTION}: {getattr(self, '_precision_recommended_setting', 'FP16')} is the "
            "recommended production precision for this GPU, model, runtime, and depth resolution."
        )
        tooltip_parts.append("Available: " + ", ".join(available))
        tooltip_parts.append(
            "Production policy: Auto selects the recommended mode and FP16 is the safe "
            "fallback; only modes that pass the measured quality, finite/zero, GPU-only, "
            "and speed gates are listed."
        )
        if hidden:
            tooltip_parts.append("Hidden: " + " | ".join(hidden))
        tooltip = "; ".join(tooltip_parts)
        self.precision_dd.options = options
        self.precision_dd.value = current
        # Do not attach the multi-line capability tooltip to the dropdown
        # control itself: on the desktop client it renders as an overlay that
        # covers the just-opened Auto/FP16/FP32 options, so clicking an option
        # hits the tooltip instead. The label and status dot keep the same text.
        self.precision_label.tooltip = tooltip
        self._update_precision_status_indicator(current)
        self._safe_update(self.precision_dd, self.precision_label, self.precision_status_dot)

    def _update_precision_status_indicator(self, current):
        dot = getattr(self, "precision_status_dot", None)
        if dot is None:
            return
        raw = str(current or "").strip()
        if is_auto_precision(raw):
            recommended_setting = str(
                getattr(self, "_precision_recommended_setting", "") or "FP16"
            ).upper()
            capability = getattr(self, "_precision_capability_map", {}).get(
                recommended_setting
            )
            runtime_detail = (
                self._precision_speed_hint(capability)
                + self._precision_accuracy_hint(capability)
            )
            classification = str(
                getattr(capability, "classification", "Recommended") or "Recommended"
            )
            if classification == "Experimental":
                dot.value = f"🟡 {PRECISION_AUTO_OPTION} → {recommended_setting}{runtime_detail}"
            else:
                dot.value = (
                    f"🟢 {classification} · {PRECISION_AUTO_OPTION} → "
                    f"{recommended_setting}{runtime_detail}"
                )
            dot.tooltip = (
                f"{PRECISION_AUTO_OPTION} selects the recommended production precision "
                f"for this GPU, model, runtime, and depth resolution: {recommended_setting}."
            )
            reason = str(getattr(capability, "reason", "") or "").strip()
            if reason:
                dot.tooltip = f"{dot.tooltip} {reason}"
            elif recommended_setting == "FP16":
                dot.tooltip = (
                    f"{dot.tooltip} FP16 is the safe fallback when no measured "
                    "quantized mode is recommended."
                )
            return
        current = raw.upper()
        capability = getattr(self, "_precision_capability_map", {}).get(current)
        performance_hint = self._precision_speed_hint(capability)
        accuracy_hint = self._precision_accuracy_hint(capability)
        runtime_detail = performance_hint + accuracy_hint
        if not runtime_detail and current in {"FP16", "FP32"}:
            runtime_detail = " · Baseline"
        if capability is not None and capability.available:
            if capability.classification == "Experimental":
                dot.value = f"🟡 Experimental{runtime_detail}"
                dot.tooltip = (
                    f"{current} is measured and quality-valid, but remains in testing "
                    "because it does not meet the strict production gate."
                )
            elif capability.classification == "Recommended":
                dot.value = f"🟢 Recommended{runtime_detail}"
                dot.tooltip = (
                    f"{current} is recommended for this GPU, model, runtime, "
                    "and depth resolution."
                )
            else:
                dot.value = f"🟢 {capability.classification}{runtime_detail}"
                dot.tooltip = (
                    f"{current} is available for this GPU, model, runtime, "
                    "and depth resolution."
                )
            return
        if current in {"FP16", "FP32"} and current in (self.precision_dd.options or []):
            dot.value = "🟢 Available · Baseline"
            dot.tooltip = f"{current} is available as a GPU baseline."
            return
        dot.value = "🔴 Disabled"
        dot.tooltip = f"{current or 'This precision'} is disabled for the current GPU/model/runtime."

    @staticmethod
    def _precision_speed_hint(capability):
        reason = str(getattr(capability, "reason", "") or "")
        match = re.search(
            r"pass:\s+([0-9]+(?:\.[0-9]+)?)x|FPS ratio\s+([0-9]+(?:\.[0-9]+)?)",
            reason,
        )
        if not match:
            return ""
        return f" · {float(match.group(1) or match.group(2)):.2f}x"

    @staticmethod
    def _precision_accuracy_hint(capability):
        accuracy_percent = getattr(capability, "accuracy_percent", None)
        if isinstance(accuracy_percent, (int, float)):
            return f" · {max(0.0, min(100.0, float(accuracy_percent))):.2f}%"
        reason = str(getattr(capability, "reason", "") or "")
        match = re.search(
            r"(?:NMAE|normalized MAE)\s+([0-9]+(?:\.[0-9]+)?)",
            reason,
        )
        if not match:
            return ""
        accuracy = max(0.0, min(100.0, (1.0 - float(match.group(1))) * 100.0))
        return f" · {accuracy:.2f}%"

    def _gpu_inference_allowed(self):
        label = self.device_dd.value or ""
        return devices_module.is_gpu_device_label(label) or any(
            token in label for token in ("DirectML", "XPU", "MPS")
        )

    def _on_trt_toggle(self, e):
        if e is not None:
            self._config["TensorRT"] = bool(self.tensorrt_cb.value)
        self.recompile_trt_cb.visible = self.tensorrt_cb.value
        self._sync_advanced_stereo_visibility()
        self._fit_window_to_content()

    def on_coreml_precision_change(self, e):
        display = str(self.coreml_precision_dd.value or "Auto")
        setting = COREML_PRECISION_TO_SETTING.get(display, "auto")
        config = getattr(self, "_config", None)
        if isinstance(config, dict):
            config["Core ML Precision"] = setting
        self._update_coreml_precision_status_indicator(setting)
        self._safe_update(
            self.coreml_precision_dd,
            self.coreml_precision_label,
            self.coreml_precision_status_dot,
        )

    def _update_coreml_precision_status_indicator(self, setting):
        """Mirror the GPU Precision status dot for the Core ML selector."""
        dot = getattr(self, "coreml_precision_status_dot", None)
        if dot is None:
            return
        setting = str(setting or "auto").strip().casefold()
        coreml_cb = getattr(self, "coreml_cb", None)
        coreml_enabled = bool(coreml_cb is not None and coreml_cb.value)
        if not coreml_enabled:
            dot.value = "🔴 Disabled"
            dot.tooltip = "Core ML is disabled for this device or model."
            return
        if setting in {"int8", "int8-weights", "w8a8"}:
            dot.value = "🟡 Experimental · Quality-gated"
            dot.tooltip = (
                "INT8 runs the measured quality, finite/zero, and speed gates when "
                "the model recompiles on the next start; modes that fail the gates "
                "fall back to FP32."
            )
        elif setting == "fp32":
            dot.value = "🟢 Available · Baseline"
            dot.tooltip = "FP32 keeps the native float Core ML model; no quantization gates run."
        else:
            dot.value = "🟢 Recommended · Quality-gated"
            dot.tooltip = (
                "Auto follows the default quality-gated candidate order for this "
                "Apple Silicon Mac."
            )

    def _on_coreml_toggle(self, e):
        if e is not None:
            self._config["CoreML"] = bool(self.coreml_cb.value)
        self.recompile_coreml_cb.visible = self.coreml_cb.value
        coreml_precision_visible = self.coreml_cb.value
        self.coreml_precision_dd.visible = coreml_precision_visible
        self.coreml_precision_label.visible = coreml_precision_visible
        self.coreml_precision_status_dot.visible = coreml_precision_visible
        setting = COREML_PRECISION_TO_SETTING.get(
            str(self.coreml_precision_dd.value or "Auto"), "auto"
        )
        self._update_coreml_precision_status_indicator(setting)
        self._sync_advanced_stereo_visibility()
        self._fit_window_to_content()

    def _on_openvino_toggle(self, e):
        if e is not None:
            self._config["OpenVINO"] = bool(self.openvino_cb.value)
        self.recompile_openvino_cb.visible = self.openvino_cb.value
        self._sync_advanced_stereo_visibility()
        self._fit_window_to_content()

    def _on_migraphx_toggle(self, e):
        if e is not None:
            self._config["MIGraphX"] = bool(self.migraphx_cb.value)
        self.recompile_migraphx_cb.visible = self.migraphx_cb.value
        self._sync_advanced_stereo_visibility()
        self._fit_window_to_content()

    def _platform_accelerator_values(self, device_label=None, use_control_values=True):
        device_label = device_label or self.device_dd.value or ""
        model_lower = (self.current_model_name or "").lower()
        values = {
            "TensorRT": None,
            "CoreML": None,
            "OpenVINO": None,
            "MIGraphX": None,
        }
        recompile_values = {
            "Recompile TensorRT": False,
            "Recompile CoreML": False,
            "Recompile OpenVINO": False,
            "Recompile MIGraphX": False,
        }

        active_key = None
        recompile_key = None
        active_cb = None
        recompile_cb = None
        disabled_by_model = False

        if devices_module.is_rocm_device_label(device_label):
            active_key = "MIGraphX"
            recompile_key = "Recompile MIGraphX"
            active_cb = self.migraphx_cb
            recompile_cb = self.recompile_migraphx_cb
            disabled_by_model = any(kw in model_lower for kw in DISABLE_MIGRAPHX_KEYWORDS)
        elif devices_module.is_gpu_device_label(device_label):
            active_key = "TensorRT"
            recompile_key = "Recompile TensorRT"
            active_cb = self.tensorrt_cb
            recompile_cb = self.recompile_trt_cb
            disabled_by_model = any(kw in model_lower for kw in DISABLE_TRT_KEYWORDS)
        elif "MPS" in device_label:
            active_key = "CoreML"
            recompile_key = "Recompile CoreML"
            active_cb = self.coreml_cb
            recompile_cb = self.recompile_coreml_cb
            disabled_by_model = any(kw in model_lower for kw in DISABLE_COREML_KEYWORDS)
        elif "XPU" in device_label:
            active_key = "OpenVINO"
            recompile_key = "Recompile OpenVINO"
            active_cb = self.openvino_cb
            recompile_cb = self.recompile_openvino_cb
            disabled_by_model = any(kw in model_lower for kw in DISABLE_OPENVINO_KEYWORDS)

        if active_key is not None:
            if disabled_by_model:
                enabled = False
            elif use_control_values:
                enabled = bool(active_cb.value)
            else:
                saved_value = self._config.get(active_key)
                enabled = (saved_value is None) or bool(saved_value)

            values[active_key] = enabled
            if enabled:
                recompile_values[recompile_key] = bool(recompile_cb.value)

        return values, recompile_values

    def _apply_platform_accelerator_policy(self, update_controls=True):
        values, recompile_values = self._platform_accelerator_values(use_control_values=False)
        self._config.update(values)
        self._config.update(recompile_values)

        if update_controls:
            self.tensorrt_cb.value = bool(values["TensorRT"])
            self.coreml_cb.value = bool(values["CoreML"])
            self.openvino_cb.value = bool(values["OpenVINO"])
            self.migraphx_cb.value = bool(values["MIGraphX"])
            self.recompile_trt_cb.value = recompile_values["Recompile TensorRT"]
            self.recompile_coreml_cb.value = recompile_values["Recompile CoreML"]
            self.recompile_openvino_cb.value = recompile_values["Recompile OpenVINO"]
            self.recompile_migraphx_cb.value = recompile_values["Recompile MIGraphX"]

        self._on_trt_toggle(None)
        self._on_coreml_toggle(None)
        self._on_openvino_toggle(None)
        self._on_migraphx_toggle(None)

    def auto_enable_optimizers_based_on_device(self):
        if getattr(self, "_startup_defer_devices", False):
            return
        if (
            devices_module.is_gpu_device_label(self.device_dd.value)
            and not devices_module.is_rocm_device_label(self.device_dd.value)
            and self._config.get("torch.compile") is None
        ):
            self.torch_compile_cb.value = True
        self._apply_platform_accelerator_policy()

    def update_tensorrt_visibility_based_on_model(self, model_name):
        if not model_name:
            return
        if (
            devices_module.is_gpu_device_label(self.device_dd.value)
            and not devices_module.is_rocm_device_label(self.device_dd.value)
        ):
            should_disable = any(kw in model_name.lower() for kw in DISABLE_TRT_KEYWORDS)
            if should_disable:
                self.tensorrt_cb.value = False
                self.tensorrt_cb.disabled = True
                self.recompile_trt_cb.visible = False
            else:
                self.tensorrt_cb.disabled = False

    def update_migraphx_visibility_based_on_model(self, model_name):
        if not model_name:
            return
        if devices_module.is_rocm_device_label(self.device_dd.value):
            should_disable = any(kw in model_name.lower() for kw in DISABLE_MIGRAPHX_KEYWORDS)
            if should_disable:
                self.migraphx_cb.value = False
                self.migraphx_cb.disabled = True
                self.recompile_migraphx_cb.visible = False
            else:
                self.migraphx_cb.disabled = False
                self.recompile_migraphx_cb.visible = self.migraphx_cb.value

    def update_coreml_visibility_based_on_model(self, model_name):
        if not model_name:
            return
        if "MPS" in self.device_dd.value:
            should_disable = any(kw in model_name.lower() for kw in DISABLE_COREML_KEYWORDS)
            if should_disable:
                self.coreml_cb.value = False
                self.coreml_cb.disabled = True
                self.recompile_coreml_cb.visible = False
                self.coreml_precision_dd.visible = False
                self.coreml_precision_label.visible = False
                self.coreml_precision_status_dot.visible = False
            else:
                self.coreml_cb.disabled = False
                coreml_precision_visible = bool(self.coreml_cb.value)
                self.coreml_precision_dd.visible = coreml_precision_visible
                self.coreml_precision_label.visible = coreml_precision_visible
                self.coreml_precision_status_dot.visible = coreml_precision_visible
                if coreml_precision_visible:
                    setting = COREML_PRECISION_TO_SETTING.get(
                        str(self.coreml_precision_dd.value or "Auto"), "auto"
                    )
                    self._update_coreml_precision_status_indicator(setting)

    def update_openvino_visibility_based_on_model(self, model_name):
        if not model_name:
            return
        if "XPU" in self.device_dd.value:
            should_disable = any(kw in model_name.lower() for kw in DISABLE_OPENVINO_KEYWORDS)
            if should_disable:
                self.openvino_cb.value = False
                self.openvino_cb.disabled = True
                self.recompile_openvino_cb.visible = False
            else:
                self.openvino_cb.disabled = False

    # ── capture tool / mode handlers ──

    def on_capture_tool_change(self, e):
        process = getattr(self, "process", None)
        self.capture_mode_dd.disabled = bool(
            process is not None and getattr(process, "returncode", None) is None
        )
        self.set_status("", key="")
        self.capture_mode_dd.update()
        self._sync_capture_mode_visibility()

    def _media_source_readiness(self):
        texts = UI_MESSAGES[getattr(self, "locale", "EN")]
        if getattr(self, "capture_mode_key", "Monitor") != "File":
            return True, ""
        media_path = str(
            getattr(self, "media_path", "")
            or getattr(self, "_media_path", "")
            or ""
        ).strip()
        if not media_path:
            return False, texts["Select a media file before starting the runtime"]
        expanded = os.path.abspath(os.path.expanduser(media_path))
        if not os.path.exists(expanded):
            return False, texts["Media source does not exist: {}"].format(expanded)
        if os.path.isdir(expanded):
            if is_disc_directory(expanded):
                return True, ""
            return False, texts["Select a media file before starting the runtime"]
        extension = os.path.splitext(expanded)[1].casefold()
        supported = set(_MEDIA_VIDEO_EXTENSIONS) | set(_MEDIA_IMAGE_EXTENSIONS)
        if extension not in supported:
            return False, texts["Could not open media: {}"].format(
                "Unsupported media type"
            )
        return True, ""

    def _refresh_media_file_display(self):
        row = getattr(self, "media_file_row", None)
        text = getattr(self, "media_path_text", None)
        label = getattr(self, "media_file_label", None)
        locale_messages = UI_MESSAGES[getattr(self, "locale", "EN")]
        if label is not None:
            label.value = locale_messages.get(
                "Opened media:", "Opened media:"
            )
        media_path = str(
            getattr(self, "media_path", "")
            or getattr(self, "_media_path", "")
            or ""
        ).strip()
        source_ready = False
        if media_path and getattr(self, "capture_mode_key", "Monitor") == "File":
            source_ready, _reason = self._media_source_readiness()
        display_name = (
            os.path.basename(os.path.normpath(media_path)) if source_ready else ""
        )
        if text is not None:
            text.value = display_name
            text.tooltip = media_path if display_name else None
            text.visible = bool(display_name)
        if row is not None:
            row.visible = bool(display_name)

    def _sync_run_button_state(self, *, running=None):
        button = getattr(self, "run_btn", None)
        if button is None:
            return False
        if running is None:
            process = getattr(self, "process", None)
            running = bool(getattr(self, "_starting", False)) or bool(
                process is not None and getattr(process, "returncode", None) is None
            )
        source_ready, reason = self._media_source_readiness()
        startup_ready = not bool(getattr(self, "_startup_defer_devices", False))
        disabled = bool(running or not startup_ready or not source_ready)
        tooltip = (
            reason
            if not source_ready
            else UI_MESSAGES[getattr(self, "locale", "EN")].get("Run", "Run")
        )
        previous_tooltip = getattr(button, "tooltip", None)
        changed = bool(button.disabled != disabled or previous_tooltip != tooltip)
        button.disabled = disabled
        if hasattr(button, "tooltip"):
            button.tooltip = tooltip
        return changed

    def _sync_capture_mode_visibility(self):
        mode = getattr(self, "capture_mode_key", "Monitor")
        is_media_player = mode == "File"
        # Streamers have no local output overlay for playback controls.
        gui_media_controls_visible = is_media_player and getattr(self, "run_mode_key", "") in {
            "MJPEG Streamer", "RTMP Streamer", "Moonlight Streamer",
        }
        video_controls_visible = gui_media_controls_visible
        self.monitor_dd.visible = mode == "Monitor"
        self.window_dd.visible = mode == "Window"
        capture_tool_visible = OS_NAME in {"Windows", "Darwin"} and not is_media_player
        process = getattr(self, "process", None)
        process_running = bool(getattr(self, "_starting", False)) or bool(
            process is not None and getattr(process, "returncode", None) is None
        )
        run_button_changed = self._sync_run_button_state(running=process_running)
        self.capture_tool_label.visible = capture_tool_visible
        self.capture_tool_dd.visible = capture_tool_visible
        self.capture_tool_dd.disabled = is_media_player or process_running
        controls = [
            self.monitor_dd,
            self.window_dd,
            self.capture_tool_label,
            self.capture_tool_dd,
        ]
        if run_button_changed and hasattr(self, "run_btn"):
            controls.append(self.run_btn)
        spacer = getattr(self, "_row8_spacer", None)
        if spacer is not None:
            spacer.visible = not is_media_player
            controls.append(spacer)
        for attr, visible in (
            ("media_controls_row", gui_media_controls_visible),
            ("media_transport_row", gui_media_controls_visible),
            ("media_seek_row", video_controls_visible),
            ("media_open_group", False),
            ("media_open_file_label", False),
            ("media_open_file_btn", False),
            ("media_open_disc_label", False),
            ("media_open_folder_btn", False),
            ("refresh_btn", not is_media_player),
            ("media_rewind_btn", video_controls_visible),
            ("media_play_btn", video_controls_visible),
            ("media_forward_btn", video_controls_visible),
            ("media_seek_slider", video_controls_visible),
            ("media_position_text", video_controls_visible),
            ("media_mute_btn", video_controls_visible),
            ("media_volume_label", video_controls_visible),
            ("media_volume_slider", video_controls_visible),
            ("media_status_text", gui_media_controls_visible),
            ("media_input_row", is_media_player),
        ):
            control = getattr(self, attr, None)
            if control is not None:
                control.visible = visible
                controls.append(control)
        for name in ("media_input_file_btn", "media_input_folder_btn"):
            control = getattr(self, name, None)
            if control is not None:
                control.disabled = process_running
                controls.append(control)
        self._refresh_media_file_display()
        for name in ("media_file_row", "media_file_label", "media_path_text"):
            control = getattr(self, name, None)
            if control is not None:
                controls.append(control)
        self._safe_update(*controls)
        self._fit_window_to_content()

    def on_capture_mode_change(self, e):
        texts = UI_MESSAGES[self.locale]
        mode = getattr(getattr(e, "control", None), "value", self.capture_mode_dd.value)
        source_modes = ("Monitor", "Window", "File")
        label_keys = {
            "Monitor": "Input Screen",
            "Window": "Input Window",
            "File": "Media Player",
        }
        reverse_map = {texts[label_keys[key]]: key for key in source_modes}
        reverse_map.update({key: key for key in source_modes})
        reverse_map.update({
            "Monitor": "Monitor",
            "Window": "Window",
            "Video": "File",
            "Image": "File",
            "Input File": "File",
            "输入文件": "File",
        })
        self.capture_mode_key = reverse_map.get(mode, "Monitor")
        self.capture_mode_dd.value = texts[label_keys[self.capture_mode_key]]
        if getattr(self, "_config", None) is not None:
            self._config["Capture Mode"] = self.capture_mode_key
        self._sync_capture_mode_visibility()
        if self.capture_mode_key == "Window":
            self.refresh_window_list()
        self._sync_visibility()

    # Builder controls are optional; media_seek_slider uses seconds and volume uses 0..1.
    # The process mixin owns _media_state_path polling and exposes _media_runtime_state;
    # this mixin only writes revisioned commands to _media_control_path.
    def _media_initial_directory(self):
        media_path = str(
            getattr(self, "media_path", "")
            or getattr(self, "_media_display_path", "")
            or ""
        ).strip()
        if media_path and os.path.isdir(media_path):
            return media_path
        if media_path:
            return os.path.dirname(os.path.abspath(media_path))
        return None

    def _set_media_source(self, path):
        selected_path = os.path.abspath(os.path.expanduser(str(path or "").strip()))
        texts = UI_MESSAGES[self.locale]
        if not os.path.exists(selected_path):
            self.set_status(texts["Media source does not exist: {}"].format(selected_path))
            return False

        is_directory = os.path.isdir(selected_path)
        extension = os.path.splitext(selected_path)[1].casefold()
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return False
        media_extensions = (
            set(_MEDIA_VIDEO_EXTENSIONS)
            | set(_MEDIA_IMAGE_EXTENSIONS)
            | {".iso"}
        )
        if not is_directory and extension not in media_extensions:
            self.set_status(
                texts["Could not open media: {}"].format("Unsupported media type")
            )
            return False

        current_path = str(getattr(self, "media_path", "") or "").strip()
        # A normal directory is a browser starting location. Disc folders
        # remain direct video sources so existing ISO/Blu-ray playback keeps
        # working through the same selector.
        media_path = selected_path
        browser_directory = (
            selected_path if is_directory else os.path.dirname(selected_path)
        )
        if is_directory and not is_disc_directory(selected_path):
            # Selecting a browser location is not selecting a playable source.
            # Keep the last file and its resume position intact so returning to
            # Media Player still starts the previous item safely.
            try:
                current_position = max(
                    0.0, float(getattr(self, "media_resume_position", 0.0) or 0.0)
                )
            except (TypeError, ValueError):
                current_position = 0.0
            if getattr(self, "_config", None) is not None:
                self._config["Media Browser Directory"] = selected_path
            self._persist_media_state(
                media_path=current_path,
                position=current_position,
                browser_directory=selected_path,
            )
            self._refresh_media_file_display()
            self._sync_run_button_state()
            if not current_path:
                self.set_status(texts["Select a media file before starting the runtime"])
            self._fit_window_to_content()
            return False
        same_video = (
            current_path
            and not is_directory
            and extension in _MEDIA_VIDEO_EXTENSIONS
            and os.path.normcase(os.path.abspath(os.path.expanduser(current_path)))
            == os.path.normcase(selected_path)
        )
        try:
            position = max(
                0.0,
                float(getattr(self, "media_resume_position", 0.0))
                if same_video else 0.0,
            )
        except (TypeError, ValueError):
            position = 0.0

        self.media_path = media_path
        self._media_path = media_path
        self._media_display_path = selected_path
        self.media_resume_position = position
        self._media_resume_position = position
        if getattr(self, "_config", None) is not None:
            self._config["Media Path"] = media_path
            self._config["Media Playback Position"] = position
            if browser_directory:
                self._config["Media Browser Directory"] = browser_directory
        self._persist_media_state(media_path=media_path, position=position)
        self._refresh_media_file_display()
        self._sync_run_button_state()
        if getattr(self, "_media_session_id", None):
            self._write_media_command(
                "open",
                {
                    "path": media_path,
                    "mode": "File",
                    "position": position,
                },
            )
        self._fit_window_to_content()
        return True

    async def on_media_open_file(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        if not getattr(self, "_media_session_id", None):
            texts = UI_MESSAGES[self.locale]
            selected_path = await asyncio.to_thread(
                _native_media_picker,
                directory=False,
                title=texts.get("Select Video", "Select Video"),
                initial_directory=self._media_initial_directory(),
            )
            if selected_path and self._set_media_source(selected_path):
                self.save_and_run(None)
            return
        state = self._read_media_state()
        self._write_media_command(
            "browse",
            {"mode": "file", "path": self._media_initial_directory() or ""},
            state=state,
        )

    async def on_media_open_folder(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        if not getattr(self, "_media_session_id", None):
            texts = UI_MESSAGES[self.locale]
            selected_path = await asyncio.to_thread(
                _native_media_picker,
                directory=True,
                title=texts.get("Select Directory", "Select Directory"),
                initial_directory=self._media_initial_directory(),
            )
            if selected_path and self._set_media_source(selected_path):
                self.save_and_run(None)
            return
        state = self._read_media_state()
        self._write_media_command("browse", {"mode": "disc"}, state=state)

    def _media_state_matches_selected_path(self, state):
        state_path = str(state.get("path") or "").strip()
        selected_path = str(getattr(self, "media_path", "") or "").strip()
        if not state_path or not selected_path:
            return False
        state_path = os.path.normcase(os.path.abspath(os.path.expanduser(state_path)))
        selected_path = os.path.normcase(os.path.abspath(os.path.expanduser(selected_path)))
        return state_path == selected_path

    def _read_media_state(self):
        state = getattr(self, "_media_runtime_state", None)
        return state if isinstance(state, dict) else {}

    def _write_media_command(self, action, value=None, state=None):
        state = self._read_media_state() if state is None else state
        browse_actions = {
            "browse", "browse_up", "browse_refresh", "browse_close", "browse_open",
            "browser_sort",
            "playlist_next", "playlist_previous", "playlist_select",
            "playlist_clear", "playlist_remove", "playlist_sort",
        }
        if action == "open" or action in browse_actions:
            session = str(getattr(self, "_media_session_id", "") or "")
            if not session:
                return False
        else:
            if not self._media_state_matches_selected_path(state):
                return False
            session = str(
                getattr(self, "_media_session_id", "") or state.get("session") or ""
            )
        control_path = str(getattr(self, "_media_control_path", "") or "").strip()
        if not control_path:
            return False
        previous_session = getattr(self, "_media_command_session", None)
        if previous_session == session:
            revision = int(getattr(self, "_media_command_revision", -1)) + 1
        else:
            revision = 0
        command = {"session": session, "revision": revision, "action": action}
        if value is not None:
            command["value"] = value

        control_path = os.path.abspath(os.path.expanduser(control_path))
        temporary_path = f"{control_path}.{os.getpid()}.{revision}.tmp"
        try:
            os.makedirs(os.path.dirname(control_path), exist_ok=True)
            with open(temporary_path, "w", encoding="utf-8") as stream:
                json.dump(command, stream, ensure_ascii=False)
            os.replace(temporary_path, control_path)
        except OSError as exc:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
            logger.warning("Could not write media command: %s", exc)
            self.set_status(UI_MESSAGES[self.locale]["Could not open media: {}"].format(exc))
            return False
        self._media_command_session = session
        self._media_command_revision = revision
        if action in {"pause", "seek"}:
            self._persist_media_state(position=value if action == "seek" else None)
        return True

    def on_media_rewind(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        state = self._read_media_state()
        return self._write_media_command("seek_relative", -10.0, state=state)

    def on_media_forward(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        state = self._read_media_state()
        return self._write_media_command("seek_relative", 10.0, state=state)

    def on_media_play_pause(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        self._poll_media_state()
        state = self._read_media_state()
        if (
            str(state.get("mode", "Video")).casefold() in {"image", "browser"}
            or not self._media_state_matches_selected_path(state)
        ):
            return
        action = "pause" if bool(state.get("playing", False)) else "play"
        return self._write_media_command(action, state=state)

    def on_media_seek(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        control = getattr(e, "control", None) if e is not None else None
        if control is None:
            control = getattr(self, "media_seek_slider", None)
        try:
            position = float(getattr(control, "value", None))
        except (TypeError, ValueError):
            return
        state = self._read_media_state()
        if not self._media_state_matches_selected_path(state):
            return
        try:
            duration = max(0.0, float(state.get("duration", 0.0)))
        except (TypeError, ValueError):
            duration = 0.0
        position = max(0.0, min(position, duration)) if duration > 0.0 else max(0.0, position)
        self.media_resume_position = position
        self._media_resume_position = position
        if getattr(self, "_config", None) is not None:
            self._config["Media Playback Position"] = position
        return self._write_media_command("seek", position, state=state)

    def on_media_volume(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        control = getattr(e, "control", None) if e is not None else None
        if control is None:
            control = getattr(self, "media_volume_slider", None)
        try:
            volume = float(getattr(control, "value", None))
        except (TypeError, ValueError):
            return
        volume = max(0.0, min(1.0, volume))
        state = self._read_media_state()
        return self._write_media_command("volume", volume, state=state)

    def on_media_mute(self, e=None):
        if self.capture_mode_key not in {"File", "Video", "Image"}:
            return
        state = self._read_media_state()
        if not self._media_state_matches_selected_path(state):
            return
        control = getattr(e, "control", None) if e is not None else None
        requested_value = getattr(control, "value", None)
        muted = (
            bool(requested_value)
            if isinstance(requested_value, bool)
            else not bool(state.get("muted", False))
        )
        return self._write_media_command("mute", muted, state=state)

    def on_window_selected(self, e):
        label = e.control.value if e else self.window_dd.value
        if not label:
            self.selected_window_name = ""
            self.selected_window_handle = None
            self.selected_window_rect = None
            self._fit_window_to_content()
            return
        m = re.search(r'\[h:(\d+)\]$', label)
        target_handle = int(m.group(1)) if m else None
        display_title = re.sub(r'\s*\[h:\d+\]$', '', label).strip()
        self.selected_window_name = display_title
        for win in self._window_objects:
            wh = win.get("handle") or 0
            if target_handle is not None and wh == target_handle:
                self.selected_window_handle = win.get("handle")
                self.selected_window_rect = win.get("rect")
                break
            elif target_handle is None and win["title"] == display_title:
                self.selected_window_handle = win.get("handle")
                self.selected_window_rect = win.get("rect")
                break
        self._fit_window_to_content()

    def _on_monitor_change(self, e):
        self._missing_monitor_identity = False
        self._sync_visibility()
        self.set_status(f"{UI_MESSAGES[self.locale]['Selected input monitor:']} {e.control.value}")

    def _on_stereo_monitor_change(self, _e):
        self._missing_stereo_output_identity = False
        self._sync_visibility()

    # ── run mode / visibility handlers ──

    def on_xr_headset_change(self, e):
        value = e.control.value if e else self.xr_headset_dd.value
        self._config["XR Headset Model"] = display_to_xr_headset(value)

    def on_env_change(self, e):
        label = e.control.value if e else self.env_model_dd.value
        self.env_key = environment_key_from_label(
            label,
            self.locale,
            getattr(self, "env_model_keys", None),
            getattr(self, "env_model_display_names", None),
        )
        self._config["Environment Model"] = self.env_key

    def _refresh_environment_options(self):
        self.env_model_keys = get_environment_model_options(return_keys=True)
        self.env_model_display_names = load_environment_display_names(self.env_model_keys)
        if getattr(self, "env_key", None) not in self.env_model_keys:
            self.env_key = self.env_model_keys[0] if self.env_model_keys else "None"
        self.env_model_dd.options = [
            environment_display_label(key, self.locale, self.env_model_display_names)
            for key in self.env_model_keys
        ]
        self.env_model_dd.value = environment_display_label(
            self.env_key,
            self.locale,
            self.env_model_display_names,
        )

    def on_run_mode_change(self, e):
        previous_mode = getattr(self, "run_mode_key", "Local Viewer")
        previous_fps_key = target_fps_setting_key(previous_mode)
        self._config[previous_fps_key] = self._target_fps_from_display(
            self.target_fps_dd.value
        )
        label = e.control.value
        texts = UI_MESSAGES[self.locale]
        mode_map = {
            texts.get("Local Viewer", "Local Viewer"): "Local Viewer",
            texts.get("OpenXR Link", "OpenXR Link"): "OpenXR Link",
            texts.get("RTMP Streamer", "RTMP Streamer"): "RTMP Streamer",
            texts.get("Moonlight Streamer", "Moonlight Streamer"): "Moonlight Streamer",
            texts.get("MJPEG Streamer", "MJPEG Streamer"): "MJPEG Streamer",
        }
        self.run_mode_key = mode_map.get(label, "Local Viewer")
        self._config["Run Mode"] = self.run_mode_key
        fps_key = target_fps_setting_key(self.run_mode_key)
        fps_default = DEFAULTS.get(fps_key, DEFAULTS["Target FPS"])
        fps = self._config.get(fps_key, self._config.get("Target FPS", fps_default))
        self.target_fps_dd.value = self._target_fps_to_display(fps)
        if self.run_mode_key == "RTMP Streamer":
            # Collect every GUI control after changing mode.  The calibration
            # fingerprint must be built from the same values that will be
            # written at run time, otherwise an old local-mode snapshot can
            # prevent a valid network profile from being restored.
            self._collect_config()
            # A completed auto-calibration profile is scoped to the network
            # streamer. Apply it immediately when entering this mode so the
            # visible CRF/bitrate controls cannot retain stale local-mode
            # values (for example CRF=26 after a 38 Mbps calibration).
            self._persist_current_stream_calibration_profile()
        self._sync_visibility()
        self._fit_window_to_content(update=True, resize_window=True)

    def _sync_moonlight_button_state(self):
        process = getattr(self, "process", None)
        enabled = bool(
            self.run_mode_key == "Moonlight Streamer"
            and process is not None
            and getattr(process, "returncode", None) is None
        )
        for name in ("moonlight_pairing_btn", "moonlight_pair_btn"):
            button = getattr(self, name, None)
            if button is not None:
                button.disabled = not enabled

    def _sync_moonlight_macos_help(self):
        help_button = getattr(self, "moonlight_macos_help", None)
        if help_button is None:
            return
        help_button.tooltip = UI_MESSAGES[self.locale].get(
            "tooltip_moonlight_macos_setup", ""
        )
        help_button.visible = (
            OS_NAME == "Darwin" and self.run_mode_key == "Moonlight Streamer"
        )

    def _sync_moonlight_encoder_options(self):
        dropdown = getattr(self, "video_backend_dd", None)
        if dropdown is None:
            return

        if self.run_mode_key == "Moonlight Streamer":
            if OS_NAME == "Darwin":
                options = ["Auto", "Apple VideoToolbox"]
            elif devices_module.is_rocm_device_label(getattr(self.device_dd, "value", "")):
                options = ["Auto", "AMD AMF"]
            elif devices_module.is_gpu_device_label(getattr(self.device_dd, "value", "")):
                options = ["Auto", "PyNvVideoCodec"]
            else:
                options = ["Auto"]
            if dropdown.value not in options:
                dropdown.value = "Auto"
                self.set_status(
                    UI_MESSAGES[self.locale].get(
                        "moonlight_encoder_fallback",
                        "Moonlight uses the native platform encoder; unsupported selection reset to Auto.",
                    )
                )
        else:
            options = [
                "Auto",
                "Intel QSV (D3D11)",
                "FFmpeg",
                "Vulkan Video",
                "PyNvVideoCodec",
                "AMD AMF",
            ]
            if dropdown.value not in options:
                dropdown.value = "Auto"

        if list(dropdown.options) != options:
            dropdown.options = options
            self._safe_update(dropdown)

    async def open_moonlight_pairing(self, e=None):
        del e
        import json
        from streaming.moonlight_paths import moonlight_state_directory

        state_dir = moonlight_state_directory()
        messages = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        self.set_status(messages.get("sunshine_settings_loading", "Loading Sunshine settings..."))
        try:
            from streaming.moonlight_output import (
                read_sunshine_base_port,
                request_sunshine_api,
            )

            config = await asyncio.to_thread(
                request_sunshine_api, state_dir, "GET", "/api/config"
            )
            if config.get("status") is not True:
                raise RuntimeError("Sunshine did not return its configuration.")
            paired_devices = await asyncio.to_thread(
                request_sunshine_api,
                state_dir,
                "GET",
                "/api/clients/list",
            )
            if paired_devices.get("status") is not True:
                raise RuntimeError("Sunshine did not return its paired-device list.")
            paired_clients = paired_devices.get("named_certs", [])
            if not isinstance(paired_clients, list):
                raise RuntimeError("Sunshine returned an invalid paired-device list.")
            account = json.loads(
                (state_dir / "web_account.json").read_text(encoding="utf-8")
            )
            self._show_sunshine_settings_dialog(
                state_dir,
                read_sunshine_base_port(state_dir / "sunshine.conf") + 1,
                config,
                account,
                paired_clients,
            )
            self.set_status("")
        except (AttributeError, OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
            logger.exception("Could not load Sunshine settings")
            self.set_status(
                messages.get(
                    "sunshine_settings_load_failed",
                    "Could not load Sunshine settings: {}",
                ).format(exc)
            )

    def _show_sunshine_settings_dialog(
        self, state_dir, web_port, config, account, paired_clients=None
    ):
        import json
        import math
        from pathlib import Path

        messages = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        state_dir = Path(state_dir)
        username = str(account.get("username") or "")
        password = str(account.get("password") or "")
        managed_keys = {
            "port",
            "sunshine_name",
            "pkey",
            "cert",
            "file_state",
            "credentials_file",
            "file_apps",
            "log_path",
        }
        settings = {
            key: value
            for key, value in config.items()
            if key not in {"status", "platform", "version"}
        }
        fields = {}
        rows = []
        for key in sorted(settings):
            value = settings[key]
            read_only = key in managed_keys
            label = key.replace("_", " ")
            if isinstance(value, bool):
                control = ft.Switch(
                    label=label,
                    value=value,
                    disabled=read_only,
                    tooltip=key,
                )
            elif value is None:
                control = ft.Text(
                    f"{label}: null",
                    tooltip=key,
                )
            else:
                field_value = (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else str(value)
                )
                control = ft.TextField(
                    label=label,
                    value=field_value,
                    read_only=read_only,
                    tooltip=key,
                    multiline=isinstance(value, (dict, list)),
                    min_lines=1,
                    max_lines=3 if isinstance(value, (dict, list)) else 1,
                )
            fields[key] = (value, control)
            rows.append(control)

        status = ft.Text()
        editor = ft.ListView(
            controls=rows,
            expand=True,
            spacing=8,
            padding=4,
        )
        paired_devices = ft.ListView(
            controls=[],
            height=128,
            spacing=4,
            padding=4,
        )
        browser_url = f"https://localhost:{web_port}"

        def set_paired_device_rows(clients):
            rows = []
            seen_uuids = set()
            for client in clients if isinstance(clients, list) else []:
                if not isinstance(client, dict):
                    continue
                uuid = str(client.get("uuid") or "").strip()
                if not uuid or uuid in seen_uuids:
                    continue
                seen_uuids.add(uuid)
                name = str(client.get("name") or "Moonlight device").strip()
                enabled = bool(client.get("enabled", True))

                def make_enabled_handler(client_uuid, previous_enabled):
                    async def set_enabled(event):
                        control = event.control
                        control.disabled = True
                        dialog.update()
                        try:
                            from streaming.moonlight_output import request_sunshine_api

                            result = await asyncio.to_thread(
                                request_sunshine_api,
                                state_dir,
                                "POST",
                                "/api/clients/update",
                                {
                                    "uuid": client_uuid,
                                    "enabled": bool(control.value),
                                },
                            )
                            if result.get("status") is not True:
                                raise RuntimeError("Sunshine could not update this device.")
                            refreshed = await fetch_paired_clients()
                            set_paired_device_rows(refreshed)
                            status.value = messages.get(
                                "sunshine_device_saved",
                                "Paired-device change saved.",
                            )
                        except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
                            control.value = previous_enabled
                            status.value = messages.get(
                                "sunshine_device_save_failed",
                                "Could not update the paired device: {}",
                            ).format(exc)
                        finally:
                            control.disabled = False
                            dialog.update()

                    return set_enabled

                def make_unpair_handler(client_uuid):
                    async def unpair(_event):
                        try:
                            from streaming.moonlight_output import request_sunshine_api

                            result = await asyncio.to_thread(
                                request_sunshine_api,
                                state_dir,
                                "POST",
                                "/api/clients/unpair",
                                {"uuid": client_uuid},
                            )
                            if result.get("status") is not True:
                                raise RuntimeError("Sunshine could not unpair this device.")
                            refreshed = await fetch_paired_clients()
                            set_paired_device_rows(refreshed)
                            status.value = messages.get(
                                "sunshine_device_removed",
                                "Device unpaired.",
                            )
                        except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
                            status.value = messages.get(
                                "sunshine_device_remove_failed",
                                "Could not unpair the device: {}",
                            ).format(exc)
                        finally:
                            dialog.update()

                    return unpair

                rows.append(
                    ft.Row(
                        controls=[
                            ft.Container(content=ft.Text(name), expand=True),
                            ft.Switch(
                                label=messages.get(
                                    "sunshine_client_enabled",
                                    "Allow connection",
                                ),
                                value=enabled,
                                on_change=make_enabled_handler(uuid, enabled),
                            ),
                            ft.TextButton(
                                content=messages.get(
                                    "sunshine_unpair_device",
                                    "Unpair",
                                ),
                                on_click=make_unpair_handler(uuid),
                            ),
                        ],
                        spacing=8,
                    )
                )
            if not rows:
                rows.append(
                    ft.Text(
                        messages.get(
                            "sunshine_no_paired_devices",
                            "No paired devices yet.",
                        )
                    )
                )
            paired_devices.controls = rows

        async def fetch_paired_clients():
            from streaming.moonlight_output import request_sunshine_api

            result = await asyncio.to_thread(
                request_sunshine_api,
                state_dir,
                "GET",
                "/api/clients/list",
            )
            if result.get("status") is not True:
                raise RuntimeError("Sunshine could not load its paired-device list.")
            clients = result.get("named_certs", [])
            if not isinstance(clients, list):
                raise RuntimeError("Sunshine returned an invalid paired-device list.")
            return clients

        async def refresh_paired_clients(_event=None):
            refresh_button.disabled = True
            try:
                set_paired_device_rows(await fetch_paired_clients())
                status.value = ""
            except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
                status.value = messages.get(
                    "sunshine_devices_load_failed",
                    "Could not load paired devices: {}",
                ).format(exc)
            finally:
                refresh_button.disabled = False
                dialog.update()

        async def save_settings(_event):
            payload = {}
            invalid_key = None
            try:
                for key, (original, control) in fields.items():
                    invalid_key = key
                    if original is None:
                        payload[key] = None
                    elif isinstance(original, bool):
                        payload[key] = bool(control.value)
                    elif isinstance(original, int):
                        payload[key] = int(str(control.value).strip())
                    elif isinstance(original, float):
                        value = float(str(control.value).strip())
                        if not math.isfinite(value):
                            raise ValueError(key)
                        payload[key] = value
                    elif isinstance(original, (list, dict)):
                        payload[key] = json.loads(str(control.value or ""))
                    else:
                        value = str(control.value or "")
                        if any(character in value for character in "\r\n\0"):
                            raise ValueError(key)
                        payload[key] = value
            except (TypeError, ValueError, OverflowError):
                status.value = messages.get(
                    "sunshine_settings_invalid_value",
                    "Invalid value for {}.",
                ).format(invalid_key)
                status.update()
                return

            save_button.disabled = True
            status.value = messages.get(
                "sunshine_settings_saving",
                "Saving Sunshine settings...",
            )
            dialog.update()
            try:
                from streaming.moonlight_output import request_sunshine_api

                result = await asyncio.to_thread(
                    request_sunshine_api,
                    state_dir,
                    "POST",
                    "/api/config",
                    payload,
                )
                if result.get("status") is not True:
                    raise RuntimeError("Sunshine rejected the configuration.")
                status.value = messages.get(
                    "sunshine_settings_saved",
                    "Saved. Restart Moonlight Streaming to apply changes.",
                )
            except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
                status.value = messages.get(
                    "sunshine_settings_save_failed",
                    "Could not save Sunshine settings: {}",
                ).format(exc)
            finally:
                save_button.disabled = False
                dialog.update()

        async def open_browser(_event):
            error = None
            launcher = ft.UrlLauncher()
            try:
                if await launcher.can_launch_url(browser_url):
                    await launcher.launch_url(
                        browser_url,
                        mode=ft.LaunchMode.EXTERNAL_APPLICATION,
                    )
                    return
            except Exception as exc:  # noqa: BLE001 - Flet URL errors vary by platform.
                error = exc
            try:
                if webbrowser.open(browser_url):
                    return
            except Exception as exc:  # noqa: BLE001 - fallback browser launch is platform-specific.
                error = exc
            status.value = messages.get(
                "sunshine_settings_browser_open_failed",
                "Could not open Sunshine in the browser: {}",
            ).format(error or "No browser handler was available.")
            dialog.update()

        def close_dialog(_event):
            self.page.pop_dialog()

        account_panel = ft.Column(
            controls=[
                ft.Text(
                    messages.get(
                        "sunshine_settings_signed_in",
                        "Signed in as: {}",
                    ).format(username)
                ),
                ft.Text(
                    messages.get("sunshine_settings_password", "Password: {}").format(
                        password
                    ),
                    selectable=True,
                ),
                ft.Text(
                    messages.get(
                        "sunshine_settings_browser_note",
                        "Use the account shown here in the browser. "
                        "The browser may still show its certificate warning.",
                    ),
                    size=12,
                ),
            ],
            spacing=4,
        )
        save_button = ft.Button(
            content=messages.get("sunshine_settings_save", "Save settings"),
            on_click=save_settings,
        )
        refresh_button = ft.TextButton(
            content=messages.get("sunshine_refresh_devices", "Refresh"),
            on_click=refresh_paired_clients,
        )
        set_paired_device_rows(paired_clients or [])
        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(messages.get("Open Moonlight pairing", "Sunshine Settings")),
            content=ft.Container(
                width=900,
                height=620,
                content=ft.Column(
                    controls=[
                        account_panel,
                        ft.Divider(),
                        ft.Text(
                            messages.get(
                                "sunshine_settings_managed_note",
                                "D2S-managed host identity, ports, certificates, and paths are read-only.",
                            ),
                            size=12,
                        ),
                        ft.Row(
                            controls=[
                                ft.Text(
                                    messages.get(
                                        "sunshine_paired_devices",
                                        "Paired devices",
                                    ),
                                    weight=ft.FontWeight.BOLD,
                                ),
                                ft.Container(expand=True),
                                refresh_button,
                            ],
                        ),
                        ft.Text(
                            messages.get(
                                "sunshine_pairing_persist_note",
                                "Pairings and device changes are saved automatically.",
                            ),
                            size=12,
                        ),
                        paired_devices,
                        ft.Divider(),
                        editor,
                        status,
                    ],
                    expand=True,
                    spacing=8,
                ),
            ),
            actions=[
                ft.TextButton(
                    content=messages.get(
                        "sunshine_settings_browser",
                        "Open in browser",
                    ),
                    on_click=open_browser,
                ),
                ft.TextButton(
                    content=messages.get("Close", "Close"),
                    on_click=close_dialog,
                ),
                save_button,
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        self.page.show_dialog(dialog)

    async def _watch_moonlight_pairing_requests(self, process):
        import http.client
        from streaming.moonlight_output import request_sunshine_api
        from streaming.moonlight_paths import moonlight_state_directory

        state_dir = moonlight_state_directory()
        announced_ids = set()
        while process.returncode is None and not getattr(self, "_closed", False):
            try:
                result = await asyncio.to_thread(
                    request_sunshine_api,
                    state_dir,
                    "GET",
                    "/api/pin",
                    timeout=2.0,
                )
                pairings = result.get("pairings", [])
                current = {
                    str(item.get("id")): item
                    for item in pairings
                    if isinstance(item, dict) and item.get("id")
                } if isinstance(pairings, list) else {}
                announced_ids.intersection_update(current)
                if getattr(self, "_moonlight_pair_dialog_open", False):
                    if current and not getattr(
                        self, "_moonlight_selected_pairing_id", None
                    ):
                        pairing_id, pairing = next(iter(current.items()))
                        self._moonlight_selected_pairing_id = pairing_id
                        announced_ids.add(pairing_id)
                        self._set_moonlight_pairing_device_text(pairing)
                else:
                    next_pairing = next(
                        (
                            (pairing_id, pairing)
                            for pairing_id, pairing in current.items()
                            if pairing_id not in announced_ids
                        ),
                        None,
                    )
                    if next_pairing is not None:
                        pairing_id, pairing = next_pairing
                        announced_ids.add(pairing_id)
                        self.open_moonlight_pairing_pin_dialog(pairing=pairing)
            except (
                OSError,
                RuntimeError,
                TimeoutError,
                TypeError,
                ValueError,
                http.client.HTTPException,
            ):
                pass
            await asyncio.sleep(2.0)

    def _set_moonlight_pairing_device_text(self, pairing):
        text = getattr(self, "_moonlight_pairing_device_text", None)
        if text is None:
            return
        messages = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        name = str(pairing.get("name") or "Moonlight client").strip()
        address = str(pairing.get("address") or "").strip()
        details = f" ({address})" if address else ""
        text.value = messages.get(
            "moonlight_pair_pending",
            "Waiting device: {}{}",
        ).format(name, details)
        self._safe_update(text)

    def open_moonlight_pairing_pin_dialog(self, e=None, pairing=None):
        del e
        messages = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        if getattr(self, "_moonlight_pair_dialog_open", False):
            return
        self.moonlight_pin_tf.value = ""
        self.moonlight_pin_tf.on_submit = self.submit_moonlight_pairing
        self._moonlight_pair_submission_pending = False
        self._moonlight_selected_pairing_id = (
            str(pairing.get("id")) if isinstance(pairing, dict) and pairing.get("id") else None
        )
        device_text = ft.Text()
        self._moonlight_pairing_device_text = device_text
        if isinstance(pairing, dict):
            self._set_moonlight_pairing_device_text(pairing)

        def on_dismiss(_event=None):
            self._moonlight_pair_dialog_open = False
            self._moonlight_selected_pairing_id = None
            self._moonlight_pairing_device_text = None

        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text(
                messages.get(
                    "moonlight_pair_dialog_title",
                    "Pair Moonlight device",
                )
            ),
            content=ft.Column(
                controls=[
                    ft.Text(
                        messages.get(
                            "moonlight_pair_dialog_help",
                            "Enter the 4-digit PIN shown by the Moonlight client.",
                        )
                    ),
                    device_text,
                    self.moonlight_pin_tf,
                ],
                tight=True,
                spacing=12,
                width=360,
            ),
            actions=[
                ft.TextButton(
                    content=messages.get("Close", "Close"),
                    on_click=lambda _event: self.page.pop_dialog(),
                ),
                ft.Button(
                    content=messages.get("Pair Moonlight Client", "Pair device"),
                    on_click=self.submit_moonlight_pairing,
                ),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
            on_dismiss=on_dismiss,
        )
        self._moonlight_pair_dialog_open = True
        self.page.show_dialog(dialog)

    def submit_moonlight_pairing(self, e=None):
        del e
        import json
        from pathlib import Path

        if getattr(self, "_moonlight_pair_submission_pending", False):
            return
        t = UI_MESSAGES.get(self.locale, UI_MESSAGES["EN"])
        pin = str(getattr(self.moonlight_pin_tf, "value", "") or "").strip()
        if len(pin) != 4 or not pin.isascii() or not pin.isdigit():
            self.set_status(t.get("moonlight_pair_pin_invalid", "Enter the 4-digit PIN."))
            return
        process = getattr(self, "process", None)
        request_path = getattr(self, "_moonlight_pairing_request_path", None)
        if process is None or process.returncode is not None or not request_path:
            self.set_status(
                t.get("moonlight_pair_not_running", "Start Moonlight Streaming before pairing.")
            )
            return
        try:
            target = Path(request_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            request = {"request_id": os.urandom(16).hex(), "pin": pin}
            pairing_id = getattr(self, "_moonlight_selected_pairing_id", None)
            if pairing_id:
                request["pairing_id"] = pairing_id
            target.write_text(
                json.dumps(request) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            self.set_status(
                t.get("moonlight_pair_submit_error", "Could not submit pairing PIN: {}").format(exc)
            )
            return
        self._moonlight_pair_submission_pending = True
        self.moonlight_pin_tf.value = ""
        self._safe_update(self.moonlight_pin_tf)
        self.page.pop_dialog()
        self.set_status(
            t.get(
                "moonlight_pair_request_sent",
                "PIN sent to Sunshine; complete pairing on the Moonlight client.",
            )
        )

    def on_advanced_device_change(self, e):
        self._sync_visibility()
        self._fit_window_to_content(update=True, resize_window=True)
        self._safe_update(self.page)

    def on_render_policy_change(self, e):
        self._sync_visibility()
        self._fit_window_to_content()
        self._safe_update(self.page)

    def _sync_device_advanced_visibility(self, mode):
        advanced = bool(getattr(self, "advanced_device_cb", None) and self.advanced_device_cb.value)
        for row in getattr(self, "_advanced_device_rows", []):
            row.visible = advanced
        show_timing = advanced and mode in ["Local Viewer", "OpenXR Link"]
        show_enhance = False
        self.row6b.visible = show_timing
        self.row6c.visible = show_enhance
        show_render_size = advanced and mode in {
            "Local Viewer", "OpenXR Link", "MJPEG Streamer", "RTMP Streamer", "Moonlight Streamer",
        }
        self._update_render_size_control_visibility(show_render_size)
        show_openxr_resolution = advanced and mode == "OpenXR Link"
        self.row6g.visible = show_openxr_resolution
        self.openxr_render_resolution_label.visible = show_openxr_resolution
        self.openxr_render_resolution_dd.visible = show_openxr_resolution
        self.xr_refresh_label.visible = show_openxr_resolution
        self.xr_refresh_dd.visible = show_openxr_resolution
        self.target_fps_label.visible = show_timing
        self.target_fps_dd.visible = show_timing
        self.xr_preview_cb.visible = advanced and mode == "OpenXR Link"
        self.local_vsync_cb.visible = advanced and mode == "Local Viewer"
        self.window_preview_cb.visible = advanced and mode == "Local Viewer"
        self.upscaler_label.visible = show_enhance
        self.upscaler_dd.visible = show_enhance
        self.upscaler_sharpness_label.visible = show_enhance
        self.upscaler_sharpness_dd.visible = show_enhance

    def _sync_visibility(self):
        mode = self.run_mode_key
        texts = UI_MESSAGES[self.locale]
        mode_reverse = {
            "Local Viewer": texts["Local Viewer"], "OpenXR Link": texts["OpenXR Link"],
            "RTMP Streamer": texts["RTMP Streamer"], "MJPEG Streamer": texts["MJPEG Streamer"],
            "Moonlight Streamer": texts.get("Moonlight Streamer", "Moonlight Streamer"),
        }
        self.run_mode_dd.value = mode_reverse.get(mode, texts["Local Viewer"])
        streamer_modes = {"MJPEG Streamer", "RTMP Streamer", "Moonlight Streamer"}
        is_streamer = mode in streamer_modes
        if hasattr(self, "stream_url_row"):
            self.stream_url_row.visible = is_streamer and mode != "Moonlight Streamer"
        if hasattr(self, "stream_url_container"):
            self.stream_url_container.visible = is_streamer and mode != "Moonlight Streamer"
        is_openxr = mode == "OpenXR Link"
        self.display_mode_label.visible = not is_openxr
        self.display_mode_dd.visible = not is_openxr
        # The target headset preset only drives OpenXR projection targeting
        # (headset-optimized render scale, screen size, controls). Local Viewer
        # and streamers own their final display/encoder canvas, so a headset
        # selector there would be misleading and is hidden.
        self.xr_headset_label.visible = is_openxr
        self.xr_headset_dd.visible = is_openxr
        # The fixed left-column gaps only make sense with the headset controls.
        # Hiding them keeps Display Mode left-aligned in Local Viewer/stream
        # modes instead of leaving an empty indent.
        headset_row_gap = getattr(self, "_xr_headset_row_gap", None)
        if headset_row_gap is not None:
            headset_row_gap.visible = is_openxr
        display_mode_gap = getattr(self, "_xr_headset_display_mode_gap", None)
        if display_mode_gap is not None:
            display_mode_gap.visible = is_openxr
        self._sync_device_advanced_visibility(mode)
        openxr_controls_button = getattr(self, "openxr_controls_button", None)
        floating_widget_cb = getattr(self, "openxr_floating_widget_cb", None)
        if floating_widget_cb is not None:
            floating_widget_cb.visible = is_openxr
        if openxr_controls_button is not None:
            openxr_controls_button.visible = is_openxr
            refresh_controls_button = getattr(
                self, "_refresh_openxr_controls_button", None
            )
            if callable(refresh_controls_button):
                refresh_controls_button()
        self.row7b.visible = is_openxr
        display_fit_visible = mode == "Local Viewer"
        if is_openxr:
            self.showfps_cb.visible = False
        else:
            self.showfps_cb.visible = True
        self.display_fit_dd.visible = display_fit_visible
        mon_count = self._get_monitor_count()
        self.display_mode_dd.options = [
            "Half-SBS", "Full-SBS", "Half-TAB", "Full-TAB",
            "Depth Map", "Anaglyph", "Interleaved", "Mono", "Leia",
        ]
        # Keep the output selector available for Local Viewer even when the
        # input and output are the same display. The same-monitor path now
        # supports one-display setups, so hiding this row makes that setting
        # impossible to inspect or change.
        stereo_full = mode == "Local Viewer" and mon_count > 0
        self.stereo_output_label.visible = stereo_full
        self.stereo_monitor_dd.visible = stereo_full
        if hasattr(self, '_stereo_spacer'):
            self._stereo_spacer.visible = stereo_full
        self._sync_nvfruc_visibility()
        self._sync_lsfg_visibility()
        self.row9.visible = (not is_openxr) and (
            stereo_full or display_fit_visible
        )
        self.moonlight_controls_row.visible = mode == "Moonlight Streamer"
        self._sync_moonlight_macos_help()
        self._sync_moonlight_button_state()
        self._sync_moonlight_encoder_options()
        row_map = self._get_streamer_row_map()
        row_indices = row_map.get(mode, []) if is_streamer else []
        self._show_streamer_rows(*row_indices)
        self._sync_manual_bitrate_visibility()
        self.update_stereo_monitor_menu()
        self._fit_window_to_content()
        if mode == "Local Viewer":
            self._auto_select_stereo_monitor()
        if mode == "RTMP Streamer":
            if getattr(self, "_startup_defer_audio", False):
                # The slow SoundCard/WASAPI scan runs after the window is shown.
                self.audio_dd.options = []
                self.audio_dd.value = ""
            elif not self.audio_devices:
                self.populate_audio_devices()
                self.auto_select_stereo_mix()
            else:
                self._ensure_audio_device_selected()
        self.update_stream_url()
        self._fit_window_to_content()
        self.page.update()

    def _sync_manual_bitrate_visibility(self):
        """Keep manual bitrate controls limited to advanced streaming mode."""
        row = getattr(self, "stream_bitrate_row", None)
        button = getattr(self, "stream_calibration_btn", None)
        if row is None:
            return
        manual = (
            self.run_mode_key == "RTMP Streamer"
            and not self._stream_calibration_auto_enabled()
        )
        row.visible = manual
        if button is not None:
            button.visible = not manual
        container = getattr(self, "stream_container", None)
        if container is not None:
            content = getattr(container, "content", None)
            rows = getattr(content, "controls", []) or []
            container.visible = any(
                getattr(control, "visible", True) for control in rows
            )
        self._safe_update(row, button, container)

    def _set_stream_bitrate_controls(self, target_mbps, peak_mbps=None):
        try:
            target = int(round(float(target_mbps)))
        except (TypeError, ValueError):
            target = 30
        target = max(5, min(35, target))
        if peak_mbps is None:
            peak = automatic_peak_bitrate_mbps(target, maximum_mbps=35)
        else:
            try:
                peak = max(target, int(round(float(peak_mbps))))
            except (TypeError, ValueError):
                peak = automatic_peak_bitrate_mbps(target, maximum_mbps=35)
        self.stream_target_bitrate_slider.value = target
        self.stream_target_bitrate_value.value = f"{target} Mbps"
        self.stream_peak_bitrate_value.value = f"{peak} Mbps"
        return target, peak

    def _on_stream_target_bitrate_change(self, event):
        target, peak = self._set_stream_bitrate_controls(event.control.value)
        self._config["Stream Target Bitrate Mbps"] = target
        self._config["Stream Peak Bitrate Mbps"] = peak
        self._safe_update(
            self.stream_target_bitrate_value,
            self.stream_peak_bitrate_value,
        )

    def _auto_select_stereo_monitor(self):
        import platform

        if getattr(self, "_missing_stereo_output_identity", False):
            # Keep a disconnected output; only the menu may resolve it again.
            self.update_stereo_monitor_menu()
            return

        same_monitor_local_viewer = (
            platform.system() in {"Windows", "Darwin"}
            and str(getattr(self, "run_mode_key", "")).strip().casefold()
            in {"local viewer", "3d monitor"}
            and str(getattr(self, "capture_mode_key", "")).strip().casefold()
            == "monitor"
        )
        if same_monitor_local_viewer:
            if self.stereo_monitor_dd.value not in self.monitor_label_to_index:
                self.stereo_monitor_dd.value = (
                    self.monitor_dd.value
                    if self.monitor_dd.value in self.monitor_label_to_index
                    else ""
                )
            return
        mon_count = self._get_monitor_count()
        if mon_count <= 1:
            self.stereo_monitor_dd.value = ""
            return
        self.update_stereo_monitor_menu()

    # ── theme / language ──

    def on_theme_change(self, e):
        color = e.control.value
        cn_map = {"系统": "system", "蓝色": "blue", "绿色": "green", "红色": "red",
                  "紫色": "purple", "橙色": "orange", "青色": "teal", "粉色": "pink", "灰色": "grey"}
        color = cn_map.get(color, color.lower())
        if OS_NAME == "Windows":
            font = "Microsoft YaHei"
        elif OS_NAME == "Darwin":
            font = "PingFang SC"
        else:
            font = "Noto Sans SC"
        theme_color = "blue" if color == "system" else color
        self.page.theme = build_app_theme(font, theme_color)
        self.page.dark_theme = build_app_theme(font, theme_color)
        # The application surface system is intentionally dark. Following a
        # light OS scheme produced dark labels on the dark panel background.
        self.page.theme_mode = ft.ThemeMode.DARK
        self.page.update()

    def on_language_change(self, e):
        lang_display = e.control.value
        _LANG_MAP = {"English": "EN", "简体中文": "CN"}
        lang = _LANG_MAP.get(lang_display, "EN")
        if is_supported_locale(lang):
            self.locale = lang
            os.environ["DESKTOP2STEREO_LOCALE"] = self.locale
            self._config["Language"] = lang
            # OpenXR runs in the child runtime process. Persist the locale so
            # its hot-reloader can publish the change to the Flet mirror and
            # in-headset menu without restarting the session.
            ok, error = save_yaml(os.path.join(BASE_DIR, "settings.yaml"), self._config)
            if not ok:
                logger.warning("Failed to save language change: %s", error)
            self.update_ui_texts()
            self._sync_visibility()
            # Refresh backend status display if visible
            self._refresh_backend_status_display()
            self._refresh_status_display()
            progress = getattr(self, "_download_progress_payload", None)
            if progress is not None:
                self._update_download_progress(progress)
            t = UI_MESSAGES[self.locale]
            cur = self.theme_dd.value
            cn_map = {"系统": "system", "蓝色": "blue", "绿色": "green", "红色": "red",
                      "紫色": "purple", "橙色": "orange", "青色": "teal", "粉色": "pink", "灰色": "grey"}
            key = cn_map.get(cur, cur.lower() if cur else "system")
            self.theme_dd.value = t.get(key, key) if self.locale == "CN" else key.capitalize()
            self._fit_window_to_content(resize_window=True)
            self.page.update()

    # ── i18n text update ──

    def _update_media_control_texts(self):
        messages = UI_MESSAGES[self.locale]
        for name, key in (
            ("media_input_file_label", "Select Video"),
            ("media_input_folder_label", "Select Directory"),
        ):
            control = getattr(self, name, None)
            if control is not None:
                control.value = messages.get(key, key)
        open_file_label = getattr(self, "media_open_file_label", None)
        if open_file_label is not None:
            open_file_label.value = messages.get("Open File", "Open File")

        open_disc_label = getattr(self, "media_open_disc_label", None)
        if open_disc_label is not None:
            open_disc_label.value = messages.get("Open Disc", "Open Disc")
        open_disc_button = getattr(self, "media_open_folder_btn", None)
        if open_disc_button is not None:
            open_disc_button.tooltip = messages.get(
                "Open Disc Folder", "Open Disc Folder"
            )

        for name, key in (
            ("media_rewind_btn", "Rewind 10 seconds"),
            ("media_forward_btn", "Forward 10 seconds"),
        ):
            control = getattr(self, name, None)
            if control is not None:
                control.tooltip = messages.get(key, key)

        runtime_state = getattr(self, "_media_runtime_state", None)
        if isinstance(runtime_state, dict) and runtime_state:
            has_error = any(
                runtime_state.get(key)
                for key in ("error", "decode_fallback_reason", "audio_error")
            )
            status_key = None if has_error else str(
                runtime_state.get("status") or "No media loaded"
            )
            play_key = "Pause" if runtime_state.get("playing") else "Play"
            mute_key = "Unmute" if runtime_state.get("muted") else "Mute"
        else:
            status_key = "No media loaded"
            play_key = "Play/Pause"
            mute_key = "Mute"

        status_text = getattr(self, "media_status_text", None)
        if status_text is not None and status_key is not None:
            status_text.value = messages.get(status_key, status_key)

        play_button = getattr(self, "media_play_btn", None)
        if play_button is not None:
            play_button.tooltip = messages.get(play_key, play_key)

        mute_button = getattr(self, "media_mute_btn", None)
        if mute_button is not None:
            mute_button.tooltip = messages.get(mute_key, mute_key)

        volume_label = getattr(self, "media_volume_label", None)
        if volume_label is not None:
            volume_label.value = messages.get("Volume", "Volume")

    def update_ui_texts(self):
        t = UI_MESSAGES[self.locale]
        self._update_media_control_texts()
        self.video_backend_label.value = t["Video Encoder:"]
        self.video_backend_label.width = S(110 if self.locale == "CN" else 130)
        self.depth_model_label.value = t["Depth Model:"]
        if getattr(self, "download_model_btn", None) is not None:
            self.download_model_btn.content.value = (
                t["Downloading"]
                if getattr(self, "_model_download_running", False)
                else t["Download Model"]
            )
            self.download_model_btn.tooltip = t["tooltip_download_model"]
        self.precision_label.value = t["Precision:"]
        precision_tooltip = t.get("tooltip_precision")
        if precision_tooltip:
            self.precision_label.tooltip = precision_tooltip
            self.precision_dd.set_tooltip(precision_tooltip)
        self.depth_resolution_label.value = t["Depth Resolution:"]
        self.convergence_label.value = t["Convergence:"]
        self.dynamic_convergence_label.value = t["Dynamic Convergence:"]
        self.depth_strength_label.value = t["Depth Strength:"]
        self.depth_quick_label.value = t["Depth Quick:"]
        depth_quick_key = self._display_to_depth_quick(self.depth_quick_dd.value)
        self.depth_quick_dd.options = [t["Soft"], t["Standard"], t["Enhanced"]]
        self.depth_quick_dd.value = self._depth_quick_to_display(depth_quick_key)
        self.depth_pop_label.value = t["Depth Pop:"]
        self.foreground_pop_label.value = t["Foreground Pop:"]
        self.midground_pop_label.value = t["Midground Pop:"]
        self.background_pop_label.value = t["Background Pop:"]
        self.antialiasing_label.value = t["Anti-aliasing:"]
        self.stereo_preset_label.value = t["Stereo Mode:"]
        preset_key = self._display_to_preset(self.stereo_preset_dd.value)
        self.stereo_preset_dd.options = [t["Traditional / Fastest"], t["Cinema"], t["Game / Low Latency"], t["Image  / High Quality"]]
        self.stereo_preset_dd.value = self._preset_to_display(preset_key)
        self.stereo_quality_label.value = t["Synthetic View:"]
        self.stereo_quality_label.visible = False
        self.stereo_quality_dd.options = self._stereo_quality_options()
        self.stereo_quality_dd.value = self._stereo_quality_to_display(
            self._stereo_quality_for_preset(preset_key))
        self.stereo_quality_dd.visible = False
        self.parallax_budget_label.value = t["Parallax Budget:"]
        parallax_budget_key = self._display_to_parallax_budget(self.parallax_budget_dd.value)
        self.parallax_budget_dd.options = self._parallax_budget_options()
        self.parallax_budget_dd.value = self._parallax_budget_to_display(parallax_budget_key)
        self.depth_separation_label.value = t["Depth Separation:"]
        depth_separation_key = self._display_to_depth_separation(self.depth_separation_dd.value)
        self.depth_separation_dd.options = self._depth_separation_options()
        self.depth_separation_dd.value = self._depth_separation_to_display(depth_separation_key)
        self.temporal_strength_label.value = t["Temporal Strength:"]
        self.scene_reset_label.value = t["Scene Threshold:"]
        self.edge_dilation_label.value = t["Edge Dilation:"]
        self.mask_feather_label.value = t["Mask Feather:"]
        self.edge_threshold_label.value = t["Edge Threshold:"]
        self.hole_fill_mode_label.value = t["Hole Fill Mode:"]
        hole_fill_mode_key = self._display_to_hole_fill_mode(self.hole_fill_mode_dd.value)
        self.hole_fill_mode_dd.options = self._hole_fill_mode_options()
        self.hole_fill_mode_dd.value = self._hole_fill_mode_to_display(hole_fill_mode_key)
        self.anaglyph_label.value = t["Anaglyph:"]
        self.color_brightness_label.value = t["Color Brightness:"]
        self.color_contrast_label.value = t["Color Contrast:"]
        self.color_saturation_label.value = t["Color Saturation:"]
        self.color_gamma_label.value = t["Color Gamma:"]
        self.color_temperature_label.value = t["Color Temperature:"]
        self.color_tint_label.value = t["Color Tint:"]
        self.projection_min_lod_label.value = t["Projection Min LOD:"]
        self.projection_max_lod_label.value = t["Projection Max LOD:"]
        self.projection_mip_lod_bias_label.value = t["Projection MIP Bias:"]
        self.projection_rcas_sharpness_label.value = t["Projection RCAS:"]
        self.projection_screen_oversample_label.value = t["Projection Screen SS:"]
        projection_tooltips = (
            (self.projection_min_lod_label, self.projection_min_lod_dd, t["Projection Min LOD tooltip"]),
            (self.projection_max_lod_label, self.projection_max_lod_dd, t["Projection Max LOD tooltip"]),
            (self.projection_mip_lod_bias_label, self.projection_mip_lod_bias_dd, t["Projection MIP Bias tooltip"]),
            (self.projection_rcas_sharpness_label, self.projection_rcas_sharpness_dd, t["Projection RCAS tooltip"]),
            (
                self.projection_screen_oversample_label,
                self.projection_screen_oversample_dd,
                t["Projection Screen SS tooltip"],
            ),
        )
        for label, dropdown, tooltip in projection_tooltips:
            label.tooltip = tooltip
            dropdown.set_tooltip(tooltip)
        self.cross_eyed_cb.label = t["Cross Eyed"]
        self.advanced_stereo_cb.label = t["Advanced Stereo"]
        self.acceleration_label.value = t["Inference Acceleration:"]
        self.torch_compile_cb.label = t["torch.compile"]
        self.tensorrt_cb.label = t["TensorRT"]
        parallel_workers = self._display_to_parallel_inference_workers(
            self.parallel_inference_dd.value
        )
        self.parallel_inference_label.value = t.get("Parallel Inference", "Parallel Inference") + ":"
        self.parallel_inference_dd.options = self._parallel_inference_options()
        self.parallel_inference_dd.value = self._parallel_inference_to_display(parallel_workers)
        self.coreml_cb.label = t["CoreML"]
        self.coreml_precision_label.value = t["Core ML Precision:"]
        self.coreml_precision_label.width = S(110 if self.locale == "CN" else 130)
        self.openvino_cb.label = t["OpenVINO"]
        self.recompile_trt_cb.label = t["Recompile TensorRT"]
        self.recompile_coreml_cb.label = t["Recompile CoreML"]
        self.recompile_openvino_cb.label = t["Recompile OpenVINO"]
        self.computing_device_label.value = t["Computing Device:"]
        self.advanced_device_cb.label = t["Advanced Device Options"]
        self.showfps_cb.label = t["Show FPS"]
        self.showfps_cb.tooltip = t["tooltip_show_fps"]
        self.capture_tool_label.value = t["Capture Tool:"]
        self.run_mode_label.value = t["Run Mode:"]
        self.display_mode_label.value = t["Display Mode:"]
        self.xr_headset_label.value = t.get("Headset Model:", "Headset Model:")
        headset_key = display_to_xr_headset(self.xr_headset_dd.value)
        self.xr_headset_dd.options = xr_headset_options(self.locale)
        self.xr_headset_dd.value = xr_headset_to_display(headset_key, self.locale)
        self.xr_preview_cb.label = t["XR Preview Window"]
        self.local_vsync_cb.label = t.get("VSync", "VSync")
        self.window_preview_cb.label = t.get("Window Preview", "Window Preview")
        self.target_fps_label.value = t.get("Capture FPS:", "Capture FPS:")
        target_fps_value = self._target_fps_from_display(self.target_fps_dd.value)
        self.target_fps_dd.options = [t["Auto"]] + [str(fps) for fps in range(5, 95, 5)]
        self.target_fps_dd.value = self._target_fps_to_display(target_fps_value)
        self.render_policy_label.value = t["Render Policy:"]
        self.render_policy_dd.options = ["Scaled"]
        self.render_policy_dd.value = "Scaled"
        self.render_scale_label.value = t["Render Scale:"]
        render_scale = self._display_to_render_scale(self.render_scale_dd.value)
        self.render_scale_dd.options = self._render_scale_options()
        self.render_scale_dd.value = self._render_scale_to_display(render_scale)
        self.openxr_render_resolution_label.value = t.get(
            "XR Render:", "XR Render:"
        )
        openxr_resolution_value = self.openxr_render_resolution_dd.value
        openxr_resolution = self._display_to_openxr_render_resolution(
            openxr_resolution_value
        )
        self.openxr_render_resolution_dd.options = self._openxr_render_resolution_options()
        self.openxr_render_resolution_dd.value = (
            "Auto (Headset)"
            if self._openxr_render_resolution_is_auto(openxr_resolution_value)
            else self._openxr_render_resolution_to_display(openxr_resolution)
        )
        self.xr_refresh_label.value = t.get("XR Refresh:", "XR Refresh:")
        self.xr_refresh_dd.options = ["Auto", "90 Hz", "72 Hz", "60 Hz"]
        self.render_fixed_label.value = t["Render Fixed Size:"]
        self.render_max_pixels_label.value = t["Render Pixel Cap:"]
        self.render_min_dimension_label.value = t["Render Min Side:"]
        self.render_align_label.value = t["Render Align:"]
        self.upscaler_label.value = t.get("Upscaler:", "Upscaler:")
        self.upscaler_sharpness_label.value = t.get("Upscaler Sharpness:", "Sharpness:")
        self.upscaler_dd.options = self._upscaler_display_options()
        self.upscaler_dd.value = self._upscaler_to_display("Off")
        self.upscaler_sharpness_dd.value = "0.00"
        self.stereo_output_label.value = t["Stereo Output:"]
        self.update_stereo_monitor_menu()
        self.theme_label.value = t["Theme:"]
        theme_display = ["System", "Blue", "Green", "Red", "Purple", "Orange", "Teal", "Pink", "Grey"]
        self.theme_dd.options = [t.get(k.lower(), k) for k in theme_display]
        cur = self.theme_dd.value
        cn_map = {"系统": "system", "蓝色": "blue", "绿色": "green", "红色": "red",
                  "紫色": "purple", "橙色": "orange", "青色": "teal", "粉色": "pink", "灰色": "grey"}
        key = cn_map.get(cur, cur.lower() if cur else "system")
        self.theme_dd.value = t.get(key, key) if self.locale == "CN" else key.capitalize()
        display_fit_mode = self._display_to_display_fit(self.display_fit_dd.value)
        self.display_fit_dd.options = self._display_fit_options()
        self.display_fit_dd.value = self._display_fit_to_display(display_fit_mode)
        self.display_fit_dd.set_tooltip(t["tooltip_display_fit"])
        if hasattr(self, "stream_display_fit_label"):
            self.stream_display_fit_label.value = t.get("Stream Fit:", "Stream Fit:")
            self.stream_display_fit_label.tooltip = t["tooltip_stream_fit"]
        self.lossless_cb.label = t["Lossless Scaling Support"]
        self.lossless_cb.tooltip = t["tooltip_nvfruc"]
        self.lsfg_cb.label = t["LSFG Support"]
        lsfg_tooltip = "tooltip_lsfg_macos" if OS_NAME == "Darwin" else "tooltip_lsfg"
        self.lsfg_cb.tooltip = t.get(lsfg_tooltip, t["tooltip_lsfg"])
        self.controller_label.value = t["Controller:"]
        self.environment_label.value = t["Environment:"]
        self._refresh_environment_options()
        self.lang_label.value = t["Set Language:"]
        self._appearance_group_heading.value = t["Appearance & Language"]
        self._depth_stereo_group_heading.value = t["Depth & Stereo"]
        self._devices_output_group_heading.value = t["Devices & Output"]
        run_mode_texts = {}
        if OS_NAME == "Darwin":
            run_mode_texts = {
                "Local Viewer": t["Local Viewer"],
                "Moonlight Streamer": t.get("Moonlight Streamer", "Moonlight Streamer"),
                "RTMP Streamer": t["RTMP Streamer"],
                "MJPEG Streamer": t["MJPEG Streamer"],
            }
        elif OS_NAME == "Windows":
            run_mode_texts = {
                "Local Viewer": t["Local Viewer"],
                "OpenXR Link": t["OpenXR Link"],
                "Moonlight Streamer": t.get("Moonlight Streamer", "Moonlight Streamer"),
                "RTMP Streamer": t["RTMP Streamer"],
                "MJPEG Streamer": t["MJPEG Streamer"],
            }
        else:
            run_mode_texts = {
                "Local Viewer": t["Local Viewer"], "OpenXR Link": t["OpenXR Link"],
                "RTMP Streamer": t["RTMP Streamer"], "MJPEG Streamer": t["MJPEG Streamer"],
            }
        self.run_mode_dd.options = [v for v in run_mode_texts.values()]
        source_modes = ("Monitor", "Window", "File")
        label_keys = {
            "Monitor": "Input Screen",
            "Window": "Input Window",
            "File": "Media Player",
        }
        self.capture_mode_dd.options = [t[label_keys[mode]] for mode in source_modes]
        if self.capture_mode_key not in source_modes:
            self.capture_mode_key = "Monitor"
        self.capture_mode_dd.value = t[label_keys[self.capture_mode_key]]
        self.capture_mode_dd.reapply_width()
        if hasattr(self, "media_file_label"):
            self.media_file_label.value = t.get(
                "Opened media:", "Opened media:"
            )
        self.stream_url_label.value = t["Streamer URL"]
        self.stream_port_label.value = t["Streamer Port:"]
        self.stream_proto_label.value = t["Stream Protocol:"]
        self.stream_key_label.value = t["Stream Key"]
        self.moonlight_pairing_btn.content = ft.Text(
            t.get("Open Moonlight pairing", "Sunshine Settings"),
            size=FONT_SIZE,
            max_lines=1,
            no_wrap=True,
        )
        self.moonlight_pairing_btn.width = S(145 if self.locale == "CN" else 170)
        self.moonlight_pin_tf.label = t.get("Moonlight Pairing PIN", "Pairing PIN:")
        self.moonlight_pair_btn.content = ft.Text(
            t.get("Pair Moonlight Client", "Pair device"),
            size=FONT_SIZE,
            max_lines=1,
            no_wrap=True,
        )
        self.moonlight_pair_btn.width = S(95 if self.locale == "CN" else 120)
        calibration_auto = self._stream_calibration_auto_enabled()
        self.stream_calibration_label.value = t.get(
            "Transmission Profile:", "Transmission Profile:"
        )
        self.stream_calibration_mode_dd.options = [
            t.get("Auto Calibration", "Auto Calibration"),
            t.get("Manual", "Manual"),
        ]
        self.stream_calibration_mode_dd.value = self.stream_calibration_mode_dd.options[
            0 if calibration_auto else 1
        ]
        self.stream_calibration_btn.content.value = t.get(
            "Calibrate", "Calibrate"
        )
        self.stream_target_bitrate_label.value = t.get(
            "Stream Target Bitrate:", "Target Bitrate (Mbps):"
        )
        self.stream_peak_bitrate_label.value = t.get(
            "Stream Peak Bitrate:", "Peak (auto):"
        )
        self.audio_label.value = t["Stereo Mix"]
        self.crf_label.value = t["CRF"]
        self.audio_delay_label.value = t["Audio Delay"]
        self.preview_btn.content.value = t["Preview"]
        self.refresh_btn.content.value = t["Refresh"]
        self.reset_btn.content.value = t["Reset"]
        self.stop_btn.content.value = self._stop_button_text()
        self.run_btn.content.value = t["Run"]
        openxr_controls_button = getattr(self, "openxr_controls_button", None)
        if openxr_controls_button is not None:
            openxr_controls_button.content.value = t.get(
                "OpenXR Controls", "OpenXR Controls"
            )
        floating_widget_cb = getattr(self, "openxr_floating_widget_cb", None)
        if floating_widget_cb is not None:
            floating_widget_cb.label = t.get("Floating Widget", "Floating Widget")
        self.report_issue_btn.content.value = t.get("Report issue", "Report bug")
        self.open_log_file_btn.content.value = t.get("Open log file", "Open log folder")
        for button in (self.report_issue_btn, self.open_log_file_btn):
            button.content.max_lines = 1
            button.content.no_wrap = True
        self.open_log_file_btn.width = S(170)
        self._sync_log_visibility_link()

        def _set_tooltip(ctrl, text):
            if hasattr(ctrl, "set_tooltip"):
                ctrl.set_tooltip(text)
            else:
                try:
                    ctrl.tooltip = text
                except Exception:
                    pass

        _set_tooltip(self.window_dd, t["tooltip_window"])
        if floating_widget_cb is not None:
            _set_tooltip(
                floating_widget_cb,
                t.get(
                    "tooltip_openxr_floating_widget",
                    "Show or hide the floating XR settings panel.",
                ),
            )
        if openxr_controls_button is not None:
            _set_tooltip(
                openxr_controls_button,
                t.get("tooltip_openxr_controls", "Open the OpenXR controls window."),
            )
        for ctrl, key in [
            (self.depth_model_dd, "tooltip_depth_model"),
            (self.model_size_dd, "tooltip_model_size"),
            (self.depth_res_dd, "tooltip_depth_res"),
            (self.convergence_dd, "tooltip_convergence"),
            (self.dynamic_convergence_strength_dd, "tooltip_dynamic_convergence_strength"),
            (self.depth_strength_dd, "tooltip_depth_strength"),
            (self.depth_quick_dd, "tooltip_depth_quick"),
            (self.stereo_preset_dd, "tooltip_stereo_preset"),
            (self.parallax_budget_dd, "tooltip_parallax_budget"),
            (self.depth_separation_dd, "tooltip_depth_separation"),
            (self.temporal_strength_dd, "tooltip_temporal_strength"),
            (self.scene_reset_dd, "tooltip_scene_reset"),
            (self.edge_dilation_dd, "tooltip_edge_dilation"),
            (self.mask_feather_dd, "tooltip_mask_feather"),
            (self.edge_threshold_dd, "tooltip_edge_threshold"),
            (self.hole_fill_mode_dd, "tooltip_hole_fill_mode"),
            (self.anaglyph_dd, "tooltip_anaglyph"),
            (self.parallel_inference_label, "tooltip_parallel_inference"),
            (self.parallel_inference_dd, "tooltip_parallel_inference"),
            (self.cross_eyed_cb, "tooltip_cross_eyed"),
            (self.advanced_stereo_cb, "tooltip_advanced_stereo"),
            (self.depth_pop_dd, "tooltip_depth_pop"),
            (self.foreground_pop_dd, "tooltip_foreground_pop"),
            (self.midground_pop_dd, "tooltip_midground_pop"),
            (self.background_pop_dd, "tooltip_background_pop"),
            (self.antialiasing_dd, "tooltip_antialiasing"),
            (self.device_dd, "tooltip_device"),
            (self.advanced_device_cb, "tooltip_advanced_device_options"),
            (self.capture_tool_dd, "tooltip_capture_tool"),
            (self.run_mode_dd, "tooltip_run_mode"),
            (self.display_mode_dd, "tooltip_display_mode"),
            (self.xr_headset_dd, "tooltip_xr_headset"),
            (self.local_vsync_cb, "tooltip_vsync"),
            (self.window_preview_cb, "tooltip_window_preview"),
            (self.target_fps_dd, "tooltip_target_fps"),
            (self.xr_preview_cb, "tooltip_xr_preview"),
            (self.render_policy_dd, "tooltip_render_policy"),
            (self.render_scale_dd, "tooltip_render_scale"),
            (self.openxr_render_resolution_dd, "tooltip_openxr_render_resolution"),
            (self.render_fixed_dd, "tooltip_render_fixed_size"),
            (self.render_max_pixels_dd, "tooltip_render_max_pixels"),
            (self.render_min_dimension_dd, "tooltip_render_min_dimension"),
            (self.render_align_dd, "tooltip_render_align"),
            (self.ctrl_model_dd, "tooltip_ctrl_model"),
            (self.env_model_dd, "tooltip_env_model"),
            (self.capture_mode_dd, "tooltip_capture_mode"),
            (self.monitor_dd, "tooltip_monitor"),
            (self.stereo_monitor_dd, "tooltip_stereo_monitor"),
            (self.lang_dd, "tooltip_lang"),
            (self.theme_dd, "tooltip_theme"),
            (self.stream_url_tf, "tooltip_stream_url"),
            (self.preview_btn, "tooltip_stream_preview"),
            (self.stream_display_fit_dd, "tooltip_stream_fit"),
            (self.stream_proto_dd, "tooltip_stream_proto"),
            (self.audio_dd, "tooltip_audio"),
            (self.stream_port_tf, "tooltip_stream_port"),
            (self.stream_key_tf, "tooltip_stream_key"),
            (self.crf_tf, "tooltip_crf"),
            (self.audio_delay_tf, "tooltip_audio_delay"),
            (self.video_backend_dd, "tooltip_video_backend"),
            (self.coreml_precision_dd, "tooltip_coreml_quant"),
            (self.stream_calibration_mode_dd, "tooltip_stream_calibration_mode"),
            (self.stream_calibration_btn, "tooltip_stream_calibration_start"),
            (self.stream_target_bitrate_slider, "tooltip_stream_target_bitrate"),
            (self.stream_peak_bitrate_value, "tooltip_stream_peak_bitrate"),
        ]:
            _set_tooltip(ctrl, t.get(key, UI_MESSAGES["EN"].get(key, key)))
        self._refresh_stream_calibration_status()
        self._sync_manual_bitrate_visibility()
        self._auto_align_labels(force=True)

    def _safe_update(self, *controls):
        for c in controls:
            if c is None:
                continue
            try:
                c.update()
            except RuntimeError:
                pass
            except Exception as e:
                logger.warning("_safe_update failed: %s", e)

    # ── stream URL ──

    def _format_stream_url(self, local_ip, protocol, port, stream_key):
        if self.run_mode_key == "MJPEG Streamer":
            return f"http://{local_ip}:{port}/"
        templates = {
            "RTMP": f"rtmp://{local_ip}:{port}/{stream_key}",
            "RTSP": f"rtsp://{local_ip}:{port}/{stream_key}",
            "HLS": f"http://{local_ip}:{port}/{stream_key}/",
            "HLS M3U8": f"http://{local_ip}:{port}/{stream_key}/index.m3u8",
            "WebRTC": f"http://{local_ip}:{port}/{stream_key}/",
        }
        return templates.get(protocol, f"http://{local_ip}:{port}/{stream_key}/")

    async def _refresh_local_ip_async(self):
        try:
            local_ip = await asyncio.to_thread(get_local_ip)
        except Exception:
            local_ip = "127.0.0.1"
        if local_ip and local_ip != getattr(self, "_local_ip_cache", None):
            self._local_ip_cache = local_ip
            self.update_stream_url(resolve_ip=False)
        self._local_ip_task = None

    def _schedule_local_ip_refresh(self):
        task = getattr(self, "_local_ip_task", None)
        if task is not None and not task.done():
            return
        try:
            self._local_ip_task = asyncio.create_task(self._refresh_local_ip_async())
        except RuntimeError:
            self._local_ip_cache = get_local_ip()

    def update_stream_url(self, e=None, resolve_ip=True):
        if self.run_mode_key not in {"MJPEG Streamer", "RTMP Streamer"}:
            return
        protocol = self.stream_proto_dd.value
        port = self.stream_port_tf.value or str(DEFAULT_PORT)
        stream_key = self.stream_key_tf.value or "live"
        local_ip = getattr(self, "_local_ip_cache", "127.0.0.1")
        self.stream_url_tf.value = self._format_stream_url(local_ip, protocol, port, stream_key)
        self._safe_update(self.stream_url_tf)
        self.preview_btn.visible = protocol not in ["RTMP", "RTSP"]
        self._safe_update(self.preview_btn)
        if resolve_ip:
            self._schedule_local_ip_refresh()

    def _on_stream_protocol_change(self, e):
        self.stream_protocol_key = e.control.value
        self._config["Stream Protocol"] = self.stream_protocol_key
        self.update_stream_url()
        self._fit_window_to_content()

    def _on_stream_calibration_mode_change(self, e):
        """Apply the profile mode immediately and expose manual rate controls."""
        if e is not None and getattr(e, "control", None) is not None:
            self.stream_calibration_mode_dd.value = e.control.value
        if not self._stream_calibration_auto_enabled():
            configured_target = self._parse_int(
                self._config.get("Stream Target Bitrate Mbps", 0), 0
            )
            target_value = (
                configured_target if 5 <= configured_target <= 35 else 30
            )
            target, peak = self._set_stream_bitrate_controls(
                target_value
            )
            self._config["Stream Target Bitrate Mbps"] = target
            self._config["Stream Peak Bitrate Mbps"] = peak
        self._config["Use Stream Calibration"] = self._stream_calibration_auto_enabled()
        self._sync_manual_bitrate_visibility()
        self._collect_config()
        self._fit_window_to_content(update=True, resize_window=True)
        self.page.update()

    def on_audio_device_change(self, e):
        # Persist an explicit Stereo Mix selection on macOS only (v2.5.0
        # parity: the configured device name is captured by the runtime).
        # Windows/Linux resolve the default output device on every start and
        # must not save a stale name. Placeholder labels are never saved.
        if OS_NAME != "Darwin":
            return
        value = str(getattr(e, "control", None) and e.control.value or "").strip()
        if not value:
            return
        placeholders = (
            "no stereo mix device found",
            "sounddevice not available",
            "no audio capture devices found",
            "no audio devices found",
            "no audio sources found",
            "pacmd not available",
        )
        if value.casefold() in placeholders:
            self._config.pop("Stereo Mix", None)
            return
        self._config["Stereo Mix"] = value

    def _on_stream_key_change(self, e):
        val = e.control.value or ""
        if not re.match(r'^[A-Za-z0-9_-]*$', val) or len(val) > 64:
            self.set_status(UI_MESSAGES[self.locale]["err_stream_key"])
        self._config["Stream Key"] = val
        self.update_stream_url()

    # ── audio ──

    def populate_audio_devices(self):
        if OS_NAME == "Linux":
            self._populate_audio_linux()
        else:
            self._populate_audio_generic()
        self._apply_audio_devices_to_dropdown()

    def _saved_audio_device(self):
        """Return the persisted Stereo Mix device when it is still present.

        The runtime (and the old GUI) may store a bare device name or a
        "soundcard:"/"wasapi:"-prefixed label; match case-insensitively
        against the currently discovered devices so the dropdown reflects the
        saved choice instead of defaulting to the first discovered device.
        """
        saved = str((getattr(self, "_config", None) or {}).get("Stereo Mix", "") or "").strip()
        if not saved:
            return None
        for prefix in ("soundcard:", "wasapi:"):
            if saved.casefold().startswith(prefix):
                saved = saved.split(":", 1)[1].strip()
                break
        if not saved:
            return None
        for device in self.audio_devices or []:
            if str(device).casefold() == saved.casefold():
                return device
        return None

    def _apply_audio_devices_to_dropdown(self):
        if self.audio_devices:
            self.audio_dd.options = [d for d in self.audio_devices]
            # Prefer the persisted Stereo Mix device so the dropdown reflects
            # what the stream will actually capture (macOS persists the
            # selection; Windows/Linux keep the auto-resolved default).
            self.audio_dd.value = self._saved_audio_device() or self.audio_devices[0]
            self.audio_dd.update()
            if self.audio_devices[0] in ["No Stereo Mix device found", "sounddevice not available"]:
                self.set_status(self.audio_devices[0])

    async def populate_audio_devices_after_startup(self):
        """Discover slow audio backends without delaying the first GUI frame."""
        try:
            if OS_NAME == "Linux":
                await asyncio.to_thread(self._populate_audio_linux)
            else:
                await asyncio.to_thread(self._populate_audio_generic)
            if getattr(self, "_closed", False):
                return
            self._apply_audio_devices_to_dropdown()
            self.auto_select_stereo_mix()
            self._fit_window_to_content(update=True, resize_window=True)
        except (asyncio.CancelledError, RuntimeError):
            return

    def _populate_audio_generic(self):
        self.audio_devices = []
        if OS_NAME == "Windows":
            ffmpeg_path = os.path.join(
                BASE_DIR,
                "streaming",
                "rtmp",
                "ffmpeg",
                "bin",
                "ffmpeg.exe",
            )

            def append_virtual_audio_capture(devices):
                for device in devices or []:
                    if (
                        "virtual-audio-capturer" in str(device).casefold()
                        and device not in self.audio_devices
                    ):
                        self.audio_devices.append(device)

            soundcard_devices = query_soundcard_loopback_devices()
            if soundcard_devices:
                self.audio_devices = [f"soundcard:{name}" for name in soundcard_devices]
                append_virtual_audio_capture(
                    query_ffmpeg_dshow_audio_devices(ffmpeg_path)
                )
                logger.info(
                    "Using SoundCard WASAPI loopback audio devices: %s",
                    self.audio_devices,
                )
                return
            wasapi_devices = query_ffmpeg_wasapi_audio_devices(ffmpeg_path)
            if wasapi_devices:
                self.audio_devices = [f"wasapi:{name}" for name in wasapi_devices]
                append_virtual_audio_capture(
                    query_ffmpeg_dshow_audio_devices(ffmpeg_path)
                )
                logger.info(
                    "Using Windows WASAPI loopback audio devices: %s",
                    self.audio_devices,
                )
                return
            dshow_devices = query_ffmpeg_dshow_audio_devices(ffmpeg_path)
            if dshow_devices is not None:
                self.audio_devices = find_loopback_audio_devices(dshow_devices)
                if not self.audio_devices:
                    self.audio_devices = ["virtual-audio-capturer"]
                return
        try:
            import sounddevice as sd

            all_devices = sd.query_devices()
            eligible_names = [
                dev.get("name")
                for dev in all_devices
                if (
                    dev.get("max_input_channels", 0) > 0
                    or dev.get("max_output_channels", 0) > 0
                )
            ]
            found = find_loopback_audio_devices(eligible_names)
            if not found and OS_NAME == "Darwin":
                logger.info("No audio capture devices found on MacOS. Recommended tools: BlackHole, Virtual Desktop Streamer, Loopback")
                self.audio_devices = ["No audio capture devices found"]
            elif not found and OS_NAME == "Windows":
                self.audio_devices = ["virtual-audio-capturer"]
            else:
                self.audio_devices = found or ["No Stereo Mix device found"]
        except ImportError:
            self.audio_devices = ["sounddevice not available"]
        except Exception as e:
            self.audio_devices = [f"Error: {e}"]

    def _populate_audio_linux(self):
        self.audio_devices = []
        try:
            result = subprocess.run(["pacmd", "list-sources"], capture_output=True, text=True, check=True)
            sources = []
            for block in result.stdout.split("index:")[1:]:
                m = re.search(r"name:\s*<(.+?)>", block)
                if m:
                    sources.append(m.group(1))
            self.audio_devices = sources or ["No audio sources found"]
        except Exception:
            self.audio_devices = ["pacmd not available"]

    def auto_select_stereo_mix(self):
        if not self.audio_devices:
            return
        # A persisted macOS selection wins over the first-discovered loopback
        # (e.g. a silent BlackHole); Windows/Linux keep their auto behavior.
        saved = self._saved_audio_device()
        if saved is not None:
            self.audio_dd.value = saved
            self.audio_dd.update()
            return
        for dev in self.audio_devices:
            dl = dev.lower()
            if dl.startswith(("soundcard:", "wasapi:")):
                self.audio_dd.value = dev
                self.audio_dd.update()
                return
            for mix in STEREO_MIX_NAMES:
                if mix in dl and "audio stereo input" not in dl:
                    self.audio_dd.value = dev
                    self.audio_dd.update()
                    return
        for dev in self.audio_devices:
            if "virtual-audio-capturer" in dev.lower():
                self.audio_dd.value = dev
                self.audio_dd.update()
                return
        self.audio_dd.value = "No Stereo Mix device found"
        self.audio_dd.update()

    def _ensure_audio_device_selected(self):
        if not self.audio_devices:
            return
        self.audio_dd.options = [device for device in self.audio_devices]
        if self.audio_dd.value in self.audio_devices:
            return
        self.auto_select_stereo_mix()

    # ── refresh ──

    def refresh_monitor_and_window(self, e=None):
        self.populate_monitors()
        if self.capture_mode_key == "Window":
            self.refresh_window_list()
        if self.run_mode_key == "RTMP Streamer":
            self.populate_audio_devices()
            self.auto_select_stereo_mix()
        self.update_stereo_monitor_menu()
        self._sync_visibility()
        self._fit_window_to_content()
        if self.capture_mode_key == "Monitor" and self.monitor_dd.value:
            self.set_status(f"{UI_MESSAGES[self.locale]['Selected input monitor:']} {self.monitor_dd.value}")
        elif self.capture_mode_key == "Window" and self.selected_window_name:
            self.set_status(f"{UI_MESSAGES[self.locale]['Selected input window:']} {self.selected_window_name}")

    def refresh_window_list(self):
        try:
            windows = list_windows()
            if not windows:
                self.window_dd.options = []
                self.window_dd.update()
                return
            self._window_objects = windows
            win_labels = [f"{w['title']} [h:{w['handle'] or 0}]" for w in windows]
            self.window_dd.options = win_labels
            if self.selected_window_name:
                labels_by_title = [lbl for lbl in win_labels if lbl.startswith(self.selected_window_name + " [")]
                selected_handle_str = f"[h:{self.selected_window_handle or 0}]"
                match = next((lbl for lbl in labels_by_title if selected_handle_str in lbl), None)
                if match:
                    self.window_dd.value = match
                elif labels_by_title:
                    self.window_dd.value = labels_by_title[0]
                    self.on_window_selected(None)
                else:
                    self.window_dd.value = win_labels[0] if windows else ""
                    self.on_window_selected(None)
            elif windows:
                self.window_dd.value = win_labels[0]
                self.on_window_selected(None)
            self.window_dd.update()
        except Exception as e:
            self.set_status(UI_MESSAGES[self.locale].get("err_refresh_window", "Failed to refresh window list: {}").format(e))

    # ── stereo preset / advanced stereo ──

    def on_stereo_preset_change(self, e=None):
        preset = self._display_to_preset(self.stereo_preset_dd.value)
        if self._apply_stereo_preset_values(preset):
            self._schedule_stereo_hot_save()
        else:
            self.on_stereo_hot_param_change(e)

    def _apply_stereo_preset_values(self, preset):
        values = self._stereo_preset_gui_values(preset)
        if not values:
            return False
        self.stereo_quality_dd.value = self._stereo_quality_to_display(values["quality"])
        self.parallax_budget_dd.value = self._parallax_budget_to_display(values["parallax_budget"])
        self.depth_strength_dd.value = f"{values['depth_strength']:.2f}"
        self.depth_quick_dd.value = self._depth_quick_to_display(values["depth_quick"])
        self.convergence_dd.value = f"{values['convergence']:.2f}"
        self.dynamic_convergence_strength_dd.value = f"{values.get('dynamic_convergence_strength', 0.0):.2f}"
        self.temporal_strength_dd.value = f"{values['temporal_strength']:.2f}"
        self.scene_reset_dd.value = f"{values['scene_reset_threshold']:.2f}"
        self.depth_pop_dd.value = f"{values['depth_pop']:.1f}"
        self.depth_separation_dd.value = self._depth_separation_to_display(values["depth_separation"])
        self.foreground_pop_dd.value = f"{values['foreground_pop']:.2f}"
        self.midground_pop_dd.value = f"{values['midground_pop']:.2f}"
        self.background_pop_dd.value = f"{values['background_pop']:.2f}"
        self.antialiasing_dd.value = str(values["antialiasing"])
        self.edge_dilation_dd.value = str(values["edge_dilation"])
        self.mask_feather_dd.value = str(values["mask_feather_radius"])
        self.hole_fill_mode_dd.value = self._hole_fill_mode_to_display(values["hole_fill_mode"])
        self.edge_threshold_dd.value = f"{values['edge_threshold']:.2f}"
        self.cross_eyed_cb.value = bool(values.get("cross_eyed", False))
        self.color_brightness_dd.value = f"{values.get('color_brightness', 1.0):.1f}"
        self.color_contrast_dd.value = f"{values.get('color_contrast', 1.0):.1f}"
        self.color_saturation_dd.value = f"{values.get('color_saturation', 1.0):.1f}"
        self.color_gamma_dd.value = f"{values.get('color_gamma', 1.0):.1f}"
        self.color_temperature_dd.value = str(int(values.get('color_temperature', 0.0)))
        self.color_tint_dd.value = str(int(values.get('color_tint', 0.0)))
        for ctrl in (
            self.stereo_quality_dd, self.parallax_budget_dd, self.depth_strength_dd, self.depth_quick_dd,
            self.convergence_dd, self.dynamic_convergence_strength_dd, self.temporal_strength_dd,
            self.scene_reset_dd, self.depth_pop_dd, self.depth_separation_dd, self.foreground_pop_dd,
            self.midground_pop_dd, self.background_pop_dd, self.antialiasing_dd, self.edge_dilation_dd,
            self.mask_feather_dd, self.edge_threshold_dd, self.hole_fill_mode_dd, self.cross_eyed_cb,
            self.color_brightness_dd, self.color_contrast_dd, self.color_saturation_dd, self.color_gamma_dd,
            self.color_temperature_dd, self.color_tint_dd,
        ):
            self._safe_update(ctrl)
        return True

    def on_depth_separation_change(self, e=None):
        key = self._display_to_depth_separation(self.depth_separation_dd.value)
        foreground, midground, background = self._depth_separation_values(key)
        self.foreground_pop_dd.value = f"{foreground:.2f}"
        self.midground_pop_dd.value = f"{midground:.2f}"
        self.background_pop_dd.value = f"{background:.2f}"
        self._safe_update(self.foreground_pop_dd, self.midground_pop_dd, self.background_pop_dd)
        self._schedule_stereo_hot_save()

    def on_advanced_stereo_change(self, e):
        self._sync_advanced_stereo_visibility()
        self._fit_window_to_content(update=True, resize_window=True)
        self._safe_update(self.page)

    def _sync_advanced_stereo_visibility(self):
        visible = bool(getattr(self, "advanced_stereo_cb", None) and self.advanced_stereo_cb.value)
        # On Darwin the CoreML toggle stays visible, while its Precision row
        # follows the same Advanced Stereo visibility as the GPU Precision row.
        coreml_toggle_row = getattr(self, "row4b", None) if OS_NAME == "Darwin" else None
        precision_row = getattr(self, "precision_row", None)
        precision_label = getattr(self, "precision_label", None)
        precision_visible = bool(
            precision_label is not None and getattr(precision_label, "visible", False)
        )
        for row in getattr(self, "_advanced_stereo_rows", []):
            has_content = _row_has_visible_content(row)
            if row is coreml_toggle_row:
                row.visible = has_content
            elif precision_row is not None and row is precision_row:
                row.visible = visible and precision_visible and has_content
            else:
                row.visible = visible and has_content

    def on_depth_quick_change(self, value):
        quick = value if isinstance(value, str) else getattr(getattr(value, "control", None), "value", self.depth_quick_dd.value)
        strength = self._depth_strength_for_quick(self._display_to_depth_quick(quick))
        self.depth_strength_dd.value = f"{strength:.2f}"
        self._safe_update(self.depth_strength_dd)
        self._schedule_stereo_hot_save()
